#!/usr/bin/env python3
"""Check friendly-pass time and cancellation through a real Eigen GTP engine."""

import argparse
import json
import math
from pathlib import Path
import re
import threading
import time

from probe_kg_root_reuse import Probe, file_sha256


# The established friendly-pass fixture in testsearchv8.cpp. G4 is a legal
# protective fill; the existing unrestricted test accepts passing instead.
POSITION = (
    '.........',
    '....x.x..',
    '.x.xox...',
    '...x..xxx',
    'xxxxxxooo',
    'xooooo...',
    'o....xo..',
    '.o...o.o.',
    '.........',
)


class SearchLog:
    """Read per-request timing and visit counts from the engine's search log."""

    def __init__(self, stream):
        self.stream = stream
        self.condition = threading.Condition()
        self.records = []
        self.cancel_probe = None

    def write(self, text):
        self.stream.write(text)
        with self.condition:
            match = re.search(r'^Time taken: (\S+)', text)
            if match:
                record = {'mainSeconds': float(match[1]), 'observedAt': time.monotonic()}
                self.records.append(record)
                if self.cancel_probe is not None:
                    # The engine logged its main-search snapshot. Delivery to
                    # this stderr reader may lag completion of postprocessing.
                    probe = self.cancel_probe
                    self.cancel_probe = None
                    probe.log('> [cancellation newline after main-search log]')
                    assert probe.process.stdin is not None
                    probe.process.stdin.write('\n')
                    probe.process.stdin.flush()
                    record['cancelSentAt'] = time.monotonic()
            match = re.search(r'^Root visits: (\d+)', text)
            if match and self.records:
                self.records[-1]['rootVisits'] = int(match[1])
            match = re.match(r'^Move delay seconds: (\S+)', text)
            if match and self.records:
                self.records[-1]['moveDelaySeconds'] = float(match[1])
            match = re.search(r'Friendly pass replaced (\S+) \(request seconds ([\d.]+) to ([\d.]+)\)', text)
            if match and self.records:
                self.records[-1]['replacedMove'] = match[1]
                self.records[-1]['friendlyPassStart'] = float(match[2])
                self.records[-1]['friendlyPassEnd'] = float(match[3])
            match = re.search(r'Friendly pass observed cancellation: (yes|no)$', text)
            if match and self.records:
                self.records[-1]['friendlyPassSawCancellation'] = match[1] == 'yes'
            self.condition.notify_all()
        return len(text)

    def flush(self):
        self.stream.flush()

    def count(self):
        with self.condition:
            return len(self.records)

    def record(self, index, required_fields):
        with self.condition:
            ready = self.condition.wait_for(
                lambda: len(self.records) > index and required_fields <= self.records[index].keys(),
                timeout=10,
            )
            assert ready, ('Incomplete search log', index, self.records)
            return dict(self.records[index])

    def cancel_after_main_search(self, probe):
        with self.condition:
            assert self.cancel_probe is None
            self.cancel_probe = probe


def setup(probe):
    probe.command('boardsize 9')
    probe.command('komi 4')
    stones = []
    for row, cells in enumerate(POSITION):
        for column, cell in zip('ABCDEFGHJ', cells, strict=True):
            if cell != '.':
                stones.append(f'{"B" if cell == "x" else "W"} {column}{9 - row}')
    probe.command('set_position ' + ' '.join(stones))
    probe.command('play B pass')
    # Each case starts cold so an earlier ample-budget control cannot make the
    # later cancellation window disappear by caching all auxiliary evaluations.
    probe.command('clear_cache')
    return probe.command('showboard')


def search(probe, log, command, *, expect_friendly_pass=False):
    before = float(probe.command('cputime'))
    index = log.count()
    probe.last = None
    started = time.monotonic()
    response = probe.command(command).strip()
    finished = time.monotonic()
    required_fields = {'rootVisits'}
    if expect_friendly_pass and response == 'play pass':
        required_fields.add('friendlyPassEnd')
    if response in ('cancelled', 'play cancelled'):
        required_fields.add('friendlyPassSawCancellation')
    record = log.record(index, required_fields)
    after = float(probe.command('cputime'))
    reported = after - before
    assert math.isfinite(reported) and reported >= 0, reported
    return {
        'command': command,
        'response': response,
        'rootVisits': record['rootVisits'],
        'mainSeconds': record['mainSeconds'],
        'reportedSeconds': reported,
        'replacedMove': record.get('replacedMove'),
        'friendlyPassStart': record.get('friendlyPassStart'),
        'friendlyPassEnd': record.get('friendlyPassEnd'),
        'roundingTolerance': 1e-5 * (1 + abs(before) + abs(after) + abs(record['mainSeconds'])),
        'wallSeconds': finished - started,
        'afterMainLogSeconds': max(0.0, finished - record['observedAt']),
        'cancelSent': 'cancelSentAt' in record,
        'friendlyPassSawCancellation': record.get('friendlyPassSawCancellation'),
    }


# Permit both the protective fill and its friendly-pass replacement at the root.
ROOT_ALLOW = 'allow W G4,pass 1'
CONSTRAINED_SEARCH = (
    'kata-search_analyze W interval 1000000000 rootInfo true '
    f'reuseRootTree true {ROOT_ALLOW}'
)


def check_exhausted(probe, log, name):
    board = setup(probe)
    params = {'maxTime': 0 if name == 'max-time' else 1000000000,
              'maxVisits': 1000, 'maxPlayouts': 4}
    if name == 'scaled-byoyomi':
        # Ten seconds scales to at most 10 microseconds after the opponent passes.
        # Keep enough scaled visits for the next request to demonstrate root reuse.
        params.update(searchFactorAfterOnePass=1e-6, maxVisits=10000000, maxPlayouts=4000000,
                      delayMoveScale=1, delayMoveMax=0.0001)
    probe.command('kata-set-params ' + json.dumps(params))
    controls = {
        'max-time': 'none',
        'absolute': 'absolute 0',
        'byoyomi': 'byoyomi 0 0 1',
        'scaled-byoyomi': 'byoyomi 0 10 1',
        'fischer-cap': 'fischer-capped 100 1 100 0',
    }
    probe.command('kata-time_settings ' + controls[name])
    results = [search(probe, log, CONSTRAINED_SEARCH) for _ in range(2)]
    if name == 'scaled-byoyomi':
        # The configured move delay guarantees that the scaled deadline has passed.
        assert all(result['mainSeconds'] >= 0.00001 for result in results), results
        probe.command('kata-set-params ' + json.dumps(
            {'searchFactorAfterOnePass': 1, 'delayMoveScale': 0, 'delayMoveMax': 1000000}))
    assert all(result['response'] == 'play G4' for result in results), (name, results)
    # An exhausted request must not start the ownership/comparison searches.
    # Their setPosition/clearSearch would discard this retained root. Observing
    # visits on the next identical request tests that boundary without a timer.
    assert results[1]['rootVisits'] > results[0]['rootVisits'], (
        name, 'Friendly-pass work discarded the exhausted request root', results)
    assert probe.command('showboard') == board, (name, 'Search changed the board')
    return results


def check_ample(probe, log):
    board = setup(probe)
    probe.command('kata-time_settings none')
    probe.command('kata-set-params ' + json.dumps(
        {'maxTime': 1000000000, 'maxVisits': 1000, 'maxPlayouts': 400}))
    result = search(probe, log, CONSTRAINED_SEARCH, expect_friendly_pass=True)
    assert (result['replacedMove'], result['response']) == ('G4', 'play pass'), (
        'Expected friendly pass to replace the main search move G4', result)
    assert probe.command('showboard') == board, 'Friendly-pass search changed the board'
    # Both endpoints use the engine's request clock. Require enough work to distinguish
    # accounting before vs. after friendly pass even with rounded cputime responses.
    assert result['friendlyPassEnd'] - result['friendlyPassStart'] > 2 * result['roundingTolerance'], result
    assert result['reportedSeconds'] + result['roundingTolerance'] >= result['friendlyPassEnd'], (
        'cputime omitted friendly-pass postprocessing', result)
    return [result]


def check_cancel(probe, log, analyzing):
    probe.command('kata-time_settings none')
    probe.command('kata-set-params ' + json.dumps(
        {'maxTime': 1000000000, 'maxVisits': 1000, 'maxPlayouts': 400}))
    command = (
        f'kata-search_analyze_cancellable W interval 1000000000 rootInfo true {ROOT_ALLOW}'
        if analyzing else 'kata-search_cancellable W'
    )
    expected = 'play cancelled' if analyzing else 'cancelled'
    results = []
    for attempt in range(1, 4):
        board = setup(probe)
        log.cancel_after_main_search(probe)
        result = search(probe, log, command)
        result['attempt'] = attempt
        results.append(result)
        assert result['cancelSent'], ('Cancellation log marker not observed', results)
        # Acknowledged next command is the protocol barrier: the previous search
        # and its callback must be finished before the unchanged board is observed.
        assert probe.command('name').strip() == 'KataGo'
        assert probe.command('showboard') == board, ('Cancelled search changed the board', results)
        if result['response'] == expected:
            assert result['mainSeconds'] > result['roundingTolerance'], result
            assert result['reportedSeconds'] + result['roundingTolerance'] >= result['mainSeconds'], (
                'cputime omitted the cancelled search', result)
            if result['friendlyPassSawCancellation']:
                assert result['replacedMove'] is None, ('Cancelled friendly pass replaced the move', result)
                return results
            # The final ID check alone can return cancelled after friendly pass finishes.
            continue
        # A later cancellation can also race with publication of the move.
        move_response = r'play (?:G4|pass)' if analyzing else r'(?:[A-HJ][1-9]|pass)'
        assert re.fullmatch(move_response, result['response']), ('Unexpected GTP response', results)
    raise AssertionError(('Friendly pass did not observe GTP cancellation in any attempt', results))


EXHAUSTED_CASES = ('max-time', 'absolute', 'byoyomi', 'fischer-cap', 'scaled-byoyomi')
CASES = (*EXHAUSTED_CASES, 'ample', 'cancel-search', 'cancel-analyze')


def run(engine: Path, model: Path, output: Path, cases):
    output.mkdir(parents=True, exist_ok=False)
    config = output / 'gtp.cfg'
    config.write_text(
        'rules = chinese\nnumSearchThreads = 1\nmaxVisits = 1000\n'
        'maxPlayouts = 4\nmaxTime = 1000000000\nallowResignation = false\n'
        'resignThreshold = -0.95\nresignConsecTurns = 3\n'
        'friendlyPass = true\ncleanupBeforePass = false\n'
        'playoutDoublingAdvantage = 0\nchosenMoveTemperature = 0\n'
        'chosenMoveTemperatureEarly = 0\nnnRandomize = false\n'
        'nnRandSeed = friendly-pass\nsearchRandSeed = friendly-pass\n'
        'reportAnalysisWinratesAs = WHITE\nanalysisPVLen = 8\n'
        'nnCacheSizePowerOfTwo = 16\nlogToStderr = true\n'
        'logAllGTPCommunication = false\nlogSearchInfo = true\n', encoding='utf-8')
    identity = {'engineSha256': file_sha256(engine), 'modelSha256': file_sha256(model),
                'configSha256': file_sha256(config)}
    results = []
    with ((output / 'gtp.log').open('x', encoding='utf-8', newline='\n') as transcript,
          (output / 'stderr.log').open('x', encoding='utf-8', newline='\n') as stderr):
        log = SearchLog(stderr)
        probe = Probe(engine, model, config, 'W', False, transcript=transcript, stderr_log=log)
        try:
            version = probe.command('version')
            for name in cases:
                if name in EXHAUSTED_CASES:
                    searches = check_exhausted(probe, log, name)
                elif name == 'ample':
                    searches = check_ample(probe, log)
                else:
                    searches = check_cancel(probe, log, name == 'cancel-analyze')
                results.append({'case': name, 'searches': searches})
        finally:
            clean_exit = probe.close()
        assert clean_exit, f'KataGo did not exit cleanly: {probe.process.returncode}'
    (output / 'result.json').write_text(json.dumps(
        {'status': 'PASS', 'version': version, **identity, 'cases': results}, indent=2) + '\n',
        encoding='utf-8')
    return len(results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--case', action='append', choices=CASES,
                        help='Run selected cases, for focused baseline comparisons (default: all).')
    args = parser.parse_args()
    count = run(args.engine, args.model, args.output, args.case or CASES)
    print(f'GTP friendly-pass time and cancellation: PASS ({count} cases)')
