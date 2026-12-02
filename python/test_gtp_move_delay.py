#!/usr/bin/env python3
"""Check move-delay cancellation with a real Eigen engine and Linux procfs sleep observations."""

import argparse
import json
from pathlib import Path
import re
import sys
import time

from probe_kg_root_reuse import Probe, file_sha256
from test_gtp_friendly_pass import SearchLog


DELAY_SECONDS = 3.0
LOG_ROUNDING_SECONDS = 0.0001
MIN_DELAY_SECONDS = DELAY_SECONDS - LOG_ROUNDING_SECONDS
MAX_DELAY_SECONDS = DELAY_SECONDS + 1.0  # Allow a late wakeup on a busy runner.
CANCEL_LIMIT = 1.0  # Generous scheduling allowance, well below the configured delay.
CASES = tuple(f'cancel-{mode}-{trigger}' for mode in ('search', 'analyze')
              for trigger in ('newline', 'command', 'quit', 'eof')) + (
    'complete-search', 'complete-analyze', 'complete-genmove', 'complete-genmove-analyze',
)


def send(probe, command):
    probe.serial += 1
    probe.log(f'> {probe.serial} {command}')
    probe.process.stdin.write(f'{probe.serial} {command}\n')
    probe.process.stdin.flush()
    return probe.serial


def response(probe, serial, *, started=False):
    deadline = time.monotonic() + 15
    lines = []
    first_payload_at = None
    while True:
        line, received_at = probe.timed_line(deadline)
        if line.startswith('info '):
            continue
        if not started:
            assert line == f'={serial}' or line.startswith(f'={serial} '), (serial, line)
            started = True
            line = line[len(str(serial)) + 1:].strip()
        elif not line:
            return '\n'.join(lines), first_payload_at, received_at
        if line:
            if not lines:
                first_payload_at = received_at
            lines.append(line)


def wait_for_delay(probe, cancellable):
    # The normal Eigen GTP path uses futex waits elsewhere. With periodic
    # analysis reports disabled, nanosleep identifies the artificial move delay.
    # Synchronous genmove sleeps on the main thread; cancellable search does not.
    tasks = Path(f'/proc/{probe.process.pid}/task')
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        probe.check_readers()
        assert probe.process.poll() is None, probe.stderr_tail()
        assert 'ERROR' not in probe.stderr_tail(), probe.stderr_tail()
        for path in tasks.glob('*/wchan'):
            try:
                wait_channel = path.read_text(encoding='utf-8').strip()
            except FileNotFoundError:
                continue  # A finished search worker may have exited during enumeration.
            tid = int(path.parent.name)
            if wait_channel == 'hrtimer_nanosleep' and (tid != probe.process.pid) == cancellable:
                return {'thread': tid, 'waitChannel': wait_channel, 'observedAt': time.monotonic()}
        time.sleep(0.001)
    raise AssertionError('Did not observe the real move-delay sleep\n' + probe.stderr_tail())


def run_attempt(engine, model, config, directory, name):
    directory.mkdir(exist_ok=False)
    cancel = name.startswith('cancel-')
    analyzing = 'analyze' in name
    playing = 'genmove' in name
    cancellable = not playing
    trigger = name.rsplit('-', 1)[1] if cancel else ('command' if playing else None)
    if playing:
        command = 'kata-genmove_analyze' if analyzing else 'genmove'
    else:
        command = 'kata-search_analyze_cancellable' if analyzing else 'kata-search_cancellable'
    command += ' B'
    if analyzing:
        # This interval disables the periodic reporting thread, leaving only the
        # final report immediately before the move-result callback.
        command += ' interval 1000000000 rootInfo true'

    result = {'case': name, 'command': command, 'trigger': trigger}
    with ((directory / 'gtp.log').open('x', encoding='utf-8') as transcript,
          (directory / 'stderr.log').open('x', encoding='utf-8') as stderr):
        log = SearchLog(stderr)
        probe = Probe(engine, model, config, 'B', False, transcript=transcript, stderr_log=log)
        exited_by_request = False
        status = 'FAIL'
        try:
            result['version'] = probe.command('version')
            probe.command('boardsize 9')
            board = probe.command('showboard')
            before = float(probe.command('cputime'))
            started = time.monotonic()
            serial = send(probe, command)
            if analyzing:
                deadline = time.monotonic() + 15
                assert probe.line(deadline).strip() == f'={serial}'
                assert probe.line(deadline).startswith('info ')
                assert probe.last is not None and probe.last['visits'] >= 2, probe.last
            result['sleep'] = wait_for_delay(probe, cancellable)

            next_serial = None
            if trigger is not None:
                interrupted = time.monotonic()
                if trigger == 'newline':
                    probe.log('> [cancellation newline]')
                    probe.process.stdin.write('\n')
                    probe.process.stdin.flush()
                elif trigger == 'eof':
                    probe.log('> [stdin EOF]')
                    probe.process.stdin.close()
                else:
                    next_serial = send(probe, 'quit' if trigger == 'quit' else 'name')
            result['response'], move_received_at, finished = response(probe, serial, started=analyzing)
            result['responseSeconds'] = finished - started
            if not cancel:
                assert move_received_at is not None, result
                result['moveReceivedSeconds'] = move_received_at - started
                result['sleepToResponseSeconds'] = finished - result['sleep']['observedAt']
            if next_serial is not None:
                next_response, _, _ = response(probe, next_serial)
                assert next_response == ('' if trigger == 'quit' else 'KataGo'), next_response
            elif trigger != 'eof':
                assert probe.command('name').strip() == 'KataGo'

            if trigger in ('quit', 'eof'):
                assert probe.process.wait(timeout=5) == 0
                exited_by_request = True
            if trigger is not None:
                result['afterInputSeconds'] = time.monotonic() - interrupted

            record = log.record(0, {'rootVisits', 'moveDelaySeconds'})
            result['mainSeconds'] = record['mainSeconds']
            result['moveDelaySeconds'] = record['moveDelaySeconds']
            if not exited_by_request:
                after = float(probe.command('cputime'))
                result['reportedSeconds'] = after - before
                tolerance = 1e-5 * (1 + abs(before) + abs(after) + abs(record['mainSeconds']))
                assert result['reportedSeconds'] + tolerance >= record['mainSeconds'] > 0, result
                # Both aliases observe the same completed request, with no new search.
                assert float(probe.command('gomill-cpu_time')) == after, result
                if playing:
                    probe.command('undo')
                assert probe.command('showboard') == board, ('Board was not preserved', result)

            move_pattern = ('play ' if analyzing else '') + r'(?:[A-HJ][1-9]|pass)'
            if cancel:
                assert result['afterInputSeconds'] < CANCEL_LIMIT, ('Move delay blocked cancellation', result)
                cancelled = 'play cancelled' if analyzing else 'cancelled'
                assert result['moveDelaySeconds'] > 0, result
                if result['moveDelaySeconds'] >= MIN_DELAY_SECONDS:
                    # A prompt response at the natural deadline does not prove interruption.
                    # The move itself can also win this race with the late input.
                    assert interrupted - started >= MIN_DELAY_SECONDS - CANCEL_LIMIT, result
                    assert result['response'] == cancelled or re.fullmatch(move_pattern, result['response']), result
                    status = 'INCONCLUSIVE'
                else:
                    assert result['response'] == cancelled, result
                    status = 'PASS'
            else:
                assert re.fullmatch(move_pattern, result['response']), result
                # The seeded first Gamma sample reaches this cap even at policy
                # probability 1.0. A queued command must not cancel normal genmove.
                assert MIN_DELAY_SECONDS <= result['moveDelaySeconds'] <= MAX_DELAY_SECONDS, (
                    'Unexpected elapsed move delay', result)
                # The engine's main timer starts after dispatch and includes the delay.
                # The move line must arrive after both, even if read from the queue later.
                earliest_move = max(MIN_DELAY_SECONDS, record['mainSeconds'] - LOG_ROUNDING_SECONDS)
                assert result['moveReceivedSeconds'] >= earliest_move, (
                    'GTP move was delivered before the delay elapsed', result)
                # procfs may first see the sleep midway through. Only bound the
                # remaining time to the GTP response from above.
                assert result['sleepToResponseSeconds'] <= MAX_DELAY_SECONDS, ('Late GTP move response', result)
                # The engine's reported search time must include the delay too.
                assert record['mainSeconds'] >= MIN_DELAY_SECONDS, result
                status = 'PASS'
        finally:
            clean_exit = probe.close()
            if exited_by_request:
                # close() reports False for an already-exited process but still
                # owns pipe/reader cleanup. Verify that intentional exit separately.
                clean_exit = (probe.process.returncode == 0 and not probe.reader.is_alive()
                              and not probe.err_reader.is_alive()
                              and all(stream.closed for stream in
                                      (probe.process.stdin, probe.process.stdout, probe.process.stderr)))
            result['cleanExit'] = clean_exit
            result['status'] = status if clean_exit else 'FAIL'
            (directory / 'result.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
        assert clean_exit, result
    return result


def run_case(engine, model, config, output, name):
    directory = output / name
    result = run_attempt(engine, model, config, directory, name)
    if result['status'] == 'INCONCLUSIVE':
        directory.rename(output / (name + '-late-input'))
        result = run_attempt(engine, model, config, directory, name)
        assert result['status'] == 'PASS', ('Could not demonstrate cancellation before the delay expired', result)
    return result


def run(engine, model, output, cases):
    if sys.platform != 'linux' or not Path('/proc/self/task').is_dir():
        raise RuntimeError('This verifier requires Linux procfs to observe actual move-delay sleep.')
    output.mkdir(parents=True, exist_ok=False)
    config = output / 'gtp.cfg'
    config.write_text(
        # Artificial pacing must survive an exhausted search-time budget.
        'rules = chinese\nnumSearchThreads = 1\nmaxVisits = 2\nmaxPlayouts = 2\nmaxTime = 0\n'
        'allowResignation = false\nfriendlyPass = false\ncleanupBeforePass = false\n'
        'resignThreshold = -0.95\nresignConsecTurns = 3\n'
        'chosenMoveTemperature = 0\nchosenMoveTemperatureEarly = 0\n'
        'nnRandomize = false\nnnRandSeed = move-delay\nsearchRandSeed = move-delay\n'
        'forDeterministicTesting = true\nlogToStderr = true\nlogSearchInfo = true\n'
        'logAllGTPCommunication = false\nnnCacheSizePowerOfTwo = 16\n'
        f'delayMoveScale = 10000\ndelayMoveMax = {DELAY_SECONDS}\n', encoding='utf-8')
    results = [run_case(engine, model, config, output, name) for name in cases]
    (output / 'result.json').write_text(json.dumps(
        {'status': 'PASS', 'engineSha256': file_sha256(engine), 'modelSha256': file_sha256(model),
         'configSha256': file_sha256(config), 'cases': results}, indent=2) + '\n', encoding='utf-8')
    print(f'GTP move delay: PASS ({len(results)} real-process cases)')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--case', action='append', choices=CASES, help='Run selected cases (default: all).')
    args = parser.parse_args()
    run(args.engine.resolve(strict=True), args.model.resolve(strict=True), args.output.resolve(), args.case or CASES)
