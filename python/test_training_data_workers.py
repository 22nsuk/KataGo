#!/usr/bin/env python3
"""Check worker limits using an Eigen engine, real SGF conversion, and NPZ output."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess

from test_fox_sgf_filter import MOVE_COUNT, run_case, sgf


def check_capacity(log: str, expected: int):
    assert re.findall(r'Training buffer capacity per writer: (\d+) rows', log) == [str(expected)], log


def allocation_counts(log: str) -> tuple[int, int]:
    counts = re.findall(r'Worker allocations \(searches=(\d+), buffers=(\d+)\)', log)
    assert len(counts) == 1, log
    return tuple(map(int, counts[0]))


def check_buffer_boundaries(engine: Path, model: Path, root: Path, record: str):
    # Legal, alternating, capture-heavy 9x9 game with 161 non-pass moves.
    # The next legal move is over the SGF length limit and must be rejected.
    long_record = (Path(__file__).parent / 'testdata' / 'training_data' / 'max_length_9x9.sgf').read_text(encoding='utf-8')
    overlong = long_record.rstrip().removesuffix(')') + ';W[dc])\n'
    for name, records, threshold, capacity, rows, rejected in (
        ('input-limited-long-game', [long_record], 10000, 207, 161, 0),
        ('threshold-minus-one-long-game', [record, long_record, overlong], MOVE_COUNT + 1, 237, 191, 1),
    ):
        expected = {'Used': len(records) - rejected}
        if rejected:
            expected['MovesTooManyMoves'] = rejected
        observed = run_case(engine, model, root, name, 'fox', records, expected, rows,
                            workers=1, max_rows=threshold, ordered_files=True)
        log = (root / name / 'data' / 'log.log').read_text(encoding='utf-8')
        check_capacity(log, capacity)
        assert allocation_counts(log) == (0, 1), log
        # Neither the long game nor the accumulated 30+161 rows may be split.
        assert observed['npz_files'] == 1, observed
        yield {**observed, 'workers': 1, 'searches': 0, 'buffers': 1}


def run_tsan_parallel(engine: Path, model: Path, root: Path):
    # This mode is intentionally separate from normal scheduling-independent CI.
    # Reject an ordinary (uninstrumented) Linux build rather than claiming a TSan pass.
    symbols = subprocess.run(['nm', '-D', str(engine)], check=True, capture_output=True, text=True).stdout
    for symbol in ('__tsan_init', '__tsan_func_entry'):
        assert re.search(r'\b' + symbol + r'\b', symbols), f'Not a TSan-instrumented engine: {symbol} missing'
    os.environ['TSAN_OPTIONS'] = 'halt_on_error=1:exitcode=66'
    root.mkdir(parents=True, exist_ok=False)
    scored = sgf('0', '6.5', 'Japanese', result='B+1.5')
    attempts = []
    # Use a cheap model and no output rows to isolate concurrent lazy Search
    # initialization. Require evidence that distinct workers actually took this
    # path. Retry only insufficient participation, never a sanitizer/process failure.
    for attempt in range(1, 4):
        name = f'parallel-search-init-{attempt}'
        observed = run_case(engine, model, root, name, 'fox', [scored] * 8,
                            {'Used': 8}, 0, workers=8, keep_prob=0, ordered_files=True,
                            extra_config='nnRandomize = false\n')
        log = (root / name / 'data' / 'log.log').read_text(encoding='utf-8')
        process_log = (root / name / 'process.log').read_text(encoding='utf-8', errors='replace')
        assert 'ThreadSanitizer:' not in process_log, process_log
        searches, buffers = allocation_counts(log)
        assert 1 <= searches <= 8 and buffers == 0, (searches, buffers)
        attempts.append({**observed, 'searches': searches, 'buffers': buffers})
        if searches >= 2:
            break
    covered = attempts[-1]['searches'] >= 2
    (root / 'result.json').write_text(json.dumps(
        {'status': 'PASS' if covered else 'INSUFFICIENT_PARTICIPATION',
         'attempts': attempts}, indent=2) + '\n', encoding='utf-8')
    assert covered, f'Need at least two actual Search allocations across workers: {attempts}'
    print(f'TSan parallel search initialization: PASS ({attempts[-1]["searches"]} workers)')


def run(engine: Path, model: Path, root: Path):
    root.mkdir(parents=True, exist_ok=False)
    record = sgf('0', '6.5', 'Japanese')
    # Expected counts are explicit so all three bounds are exercised independently.
    cases = (
        # name, input files, configured workers, file limit, processed files, workers
        ('default-single', 1, None, None, 1, 1),
        ('one-worker', 3, 1, None, 3, 1),
        ('two-workers', 4, 2, None, 4, 2),
        ('more-workers-than-files', 2, 8, None, 2, 2),
        ('maximum-worker-setting', 1, 1024, None, 1, 1),
        ('file-limit', 4, 8, 1, 1, 1),
        ('empty-input', 0, None, None, 0, 0),
        ('zero-file-limit', 3, 2, 0, 0, 0),
    )
    results = []
    for name, count, workers, limit, processed, active in cases:
        # No work must succeed without even opening a model, not merely discard output.
        case_model = model if processed else root / 'must-not-open-model.bin.gz'
        observed = run_case(
            engine, case_model, root, name, 'fox', [record] * count,
            {'Used': processed} if processed else {}, MOVE_COUNT * processed,
            workers=workers, max_files=limit)
        log = (root / name / 'data' / 'log.log').read_text(encoding='utf-8')
        # With Eigen's default server-thread selection, actual NN concurrency must
        # not exceed the effective file-worker count (even if nnMaxBatchSize is set).
        nn_threads = {int(i) for i in re.findall(r'Eigen \(CPU\) backend thread ([0-9]+):', log)}
        if processed:
            assert nn_threads and nn_threads <= set(range(active)), (name, active, nn_threads)
        else:
            assert not nn_threads, (name, nn_threads)
        configured = 64 if workers is None else workers
        assert f'Processing {processed} files with {active} worker threads (configured limit {configured})' in log, log
        initialized = re.findall(r'Initialized ([0-9]+) training workers', log)
        assert initialized == ([str(active)] if processed else []), (name, initialized)
        if processed:
            assert 'Loaded neural net' in log
            # 9x9 allows up to 161 SGF moves and 46 extra cleanup moves.
            # A buffer can hold 31 rows before starting the next game.
            capacity = 207 if processed == 1 else 31 + 207
            check_capacity(log, capacity)
        else:
            assert 'Loaded neural net' not in log
            assert 'skipping neural net and worker initialization' in log
        if limit is not None and processed:
            assert f'Done {processed} / {processed} sgfs' in log
        assert 'All done' in log
        results.append({**observed, 'workers': active})

    rejected = sgf('1', '6.5', 'Japanese')
    scored = sgf('0', '6.5', 'Japanese', result='B+1.5')
    # One accepted game among many forces exactly one writer regardless of scheduling.
    # With one worker, the third game after a threshold flush must still be saved.
    allocation_cases = (
        # name, records, workers, keep probability, flush threshold, searches, buffers, archives
        ('all-filtered', [rejected] * 8, 8, 1, 32, 0, 0, 0),
        ('one-writer', [rejected] * 7 + [record], 8, 1, 10000, 0, 1, 1),
        ('search-only', [scored] * 2, 1, 0, 32, 1, 0, 0),
        # The ordinary check must pass for every valid dynamic work assignment.
        ('parallel-scored', [scored] * 8, 8, 1, 1, None, None, 8),
        ('reuse-after-flush', [record, scored, scored], 1, 1, MOVE_COUNT + 1, 1, 1, 2),
        ('flush-every-game', [record] * 2, 1, 1, 1, 0, 1, 2),
    )
    for name, records, workers, keep, threshold, searches, buffers, archives in allocation_cases:
        excluded = records.count(rejected)
        used = len(records) - excluded
        expected = {'Used': used} if used else {}
        if excluded:
            expected['GameHandicap1MismatchKomi'] = excluded
        observed = run_case(
            engine, model, root, name, 'fox', records, expected, MOVE_COUNT * used * keep,
            workers=workers, keep_prob=keep, max_rows=threshold, ordered_files=True,
            extra_config='nnRandomize = false\n')
        log = (root / name / 'data' / 'log.log').read_text(encoding='utf-8')
        if searches is None:
            # Work is assigned dynamically. Each worker processing a scored game needs both resources.
            searches, buffers = allocation_counts(log)
            assert 1 <= searches == buffers <= workers, (searches, buffers)
        else:
            assert f'Worker allocations (searches={searches}, buffers={buffers})' in log, log
        assert observed['npz_files'] == archives, observed
        results.append({**observed, 'workers': workers, 'searches': searches, 'buffers': buffers})

    results.extend(check_buffer_boundaries(engine, model, root, record))

    for invalid in (0, -1, 1025, 'not-an-integer'):
        name = f'invalid-{invalid}'
        try:
            run_case(engine, model, root, name, 'fox', [], {}, 0, workers=invalid)
        except subprocess.CalledProcessError as error:
            assert error.returncode == 1, (name, error.returncode)
            log = (root / name / 'process.log').read_text(encoding='utf-8')
            assert 'numWorkerThreads' in log, log
            assert 'Loaded neural net' not in log, log
            assert not list((root / name / 'data').glob('*.npz'))
        else:
            raise AssertionError(f'Invalid worker setting accepted: {invalid}')

    (root / 'result.json').write_text(json.dumps(
        {'status': 'PASS', 'cases': results, 'invalidSettingsRejected': 4}, indent=2) + '\n',
        encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='New evidence directory; must not exist')
    parser.add_argument('--tsan-parallel', action='store_true', help='Require a TSan build and multiple participating searches')
    args = parser.parse_args()
    engine, model, root = args.engine.resolve(strict=True), args.model.resolve(strict=True), args.output.resolve()
    if args.tsan_parallel:
        run_tsan_parallel(engine, model, root)
    else:
        run(engine, model, root)
        print('Training data workers: PASS (16 conversion cases and 4 invalid settings)')
