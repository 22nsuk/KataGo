#!/usr/bin/env python3
"""Check samplesgfs error isolation, source filenames, and saved positions with a real engine."""

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess


if not __debug__:
    raise RuntimeError('Run the verifier without -O, -OO, or PYTHONOPTIMIZE; its checks require assertions.')


VALID_A = '(;GM[1]FF[4]SZ[9];B[aa];W[bb])'
VALID_B = '(;GM[1]FF[4]SZ[9];B[cc];W[dd])'
INVALID = '(;GM[1]FF[4]SZ[9];B[aa];W[aa])'


def run_case(engine: Path, root: Path, name: str, files: dict[str, list[str]],
             bad_files: list[str], threads: int, tolerate: bool = True) -> dict:
    directory = root / f'{name}-{threads}-threads'
    inputs = directory / 'input'
    output = directory / 'output'
    inputs.mkdir(parents=True, exist_ok=False)
    for filename, records in files.items():
        (inputs / filename).write_text('\n'.join(records) + '\n', encoding='utf-8')
    command = [str(engine), 'samplesgfs', '-sgfsdir', str(inputs), '-outdir', str(output),
               '-sample-prob', '1', '-turn-weight-lambda', '0',
               '-num-threads', str(threads), '-for-testing']
    if tolerate:
        command.append('-tolerate-illegal-moves')
    with (directory / 'process.log').open('w', encoding='utf-8') as log:
        process = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=30)
    result = {'case': name, 'threads': threads, 'command': command, 'returncode': process.returncode}
    (directory / 'process.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    log = (directory / 'process.log').read_text(encoding='utf-8')

    if bad_files and not tolerate:
        assert process.returncode != 0, (directory, 'Illegal move was silently accepted')
        assert 'Illegal move in ' in log and 'move A9' in log, (directory, log)
        assert str(inputs / bad_files[0]) in log, (directory, log)
        assert 'All done' not in log, (directory, log)
        return result

    assert process.returncode == 0, (directory, process.returncode, log)
    assert 'All done' in log, (directory, log)
    # Check the outer error label: the exception text also contains the correct
    # filename, so merely finding that filename anywhere would miss mislabeling.
    errors = []
    for line in log.splitlines():
        if 'Bad sgf in SGFS' in line:
            errors.append(line.split('Bad sgf in SGFS', 1)[1].split(': ', 1)[0].strip())
            assert 'Illegal move in ' in line and 'move A9' in line, (directory, line)
    expected_errors = Counter(str(inputs / filename) for filename in bad_files)
    assert Counter(errors) == expected_errors, (directory, errors, expected_errors)

    positions = []
    for path in output.glob('*.startposes.txt'):
        positions.extend(json.loads(line) for line in path.read_text(encoding='utf-8').splitlines())
    # The bad game's legal prefix is shared with A. Preserve that existing
    # behavior while requiring both complete valid games and deduplication.
    expected_moves = Counter([(), ('A9',), ('A9', 'B8'), ('C7',), ('C7', 'D6')])
    observed_moves = Counter(tuple(position['moveLocs']) for position in positions)
    assert observed_moves == expected_moves, (directory, observed_moves, expected_moves)
    for position in positions:
        assert position['xSize'] == 9 and position['ySize'] == 9, (directory, position)
        assert position['board'] == ('........./' * 9), (directory, position)
        assert position['movePlas'] == ['B', 'W'][:len(position['moveLocs'])], (directory, position)
    assert 'Kept 5 start positions' in log, (directory, log)
    return {**result, 'positions': len(positions), 'error_files': errors}


def run(engine: Path, root: Path):
    root.mkdir(parents=True, exist_ok=False)
    cases = [
        ('valid-strict', {'games.sgfs': [VALID_A, VALID_B]}, [], False),
        ('valid-tolerant', {'games.sgfs': [VALID_A, VALID_B]}, [], True),
        ('bad-first', {'games.sgfs': [INVALID, VALID_A, VALID_B]}, ['games.sgfs'], True),
        ('bad-middle', {'games.sgfs': [VALID_A, INVALID, VALID_B]}, ['games.sgfs'], True),
        ('bad-last', {'games.sgfs': [VALID_A, VALID_B, INVALID]}, ['games.sgfs'], True),
        ('first-file-error', {'00-first.sgfs': [VALID_A, INVALID, VALID_B],
                              '01-second.sgfs': [VALID_A, VALID_B]}, ['00-first.sgfs'], True),
        ('second-file-error', {'00-first.sgfs': [VALID_A, VALID_B],
                               '01-second.sgfs': [INVALID, VALID_A, VALID_B]}, ['01-second.sgfs'], True),
        ('invalid-strict', {'games.sgfs': [VALID_A, INVALID, VALID_B]}, ['games.sgfs'], False),
    ]
    results = []
    for threads in (1, 4):
        for name, files, bad_files, tolerate in cases:
            results.append(run_case(engine, root, name, files, bad_files, threads, tolerate))
    (root / 'result.json').write_text(json.dumps(
        {'status': 'PASS', 'cases': results}, indent=2) + '\n', encoding='utf-8')
    print(f'Samplesgfs: PASS ({len(results)} cases, including strict rejection and 1/4 workers)')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='New evidence directory; must not exist')
    args = parser.parse_args()
    run(args.engine.resolve(strict=True), args.output.resolve())
