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
    """Observe existing main-search logs without adding an engine test hook."""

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
                    # The callback runs in Probe's stderr reader. Main search has
                    # finished, but its postprocessing has not produced a response.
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
            self.condition.notify_all()
        return len(text)

    def flush(self):
        self.stream.flush()

    def count(self):
        with self.condition:
            return len(self.records)

    def record(self, index):
        with self.condition:
            ready = self.condition.wait_for(
                lambda: len(self.records) > index and 'rootVisits' in self.records[index],
                timeout=10,
            )
            assert ready, ('Missing main-search log', index, self.records)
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


def search(probe, log, command):
    before = float(probe.command('cputime'))
    index = log.count()
    probe.last = None
    started = time.monotonic()
    response = probe.command(command).strip()
    finished = time.monotonic()
    record = log.record(index)
    after = float(probe.command('cputime'))
    reported = after - before
    assert math.isfinite(reported) and reported >= 0, reported
    return {
        'command': command,
        'response': response,
        'rootVisits': record['rootVisits'],
        'mainSeconds': record['mainSeconds'],
        'reportedSeconds': reported,
        'wallSeconds': finished - started,
        'afterMainLogSeconds': max(0.0, finished - record['observedAt']),
        'cancelSent': 'cancelSentAt' in record,
    }


CONSTRAINED_SEARCH = (
    'kata-search_analyze W interval 1000000000 rootInfo true '
    'reuseRootTree true allow W G4 1'
)


def check_exhausted(probe, log, name):
    board = setup(probe)
    probe.command('kata-set-params ' + json.dumps(
        {'maxTime': 0 if name == 'max-time' else 1000000000,
         'maxVisits': 1000, 'maxPlayouts': 4}))
    controls = {
        'max-time': 'none',
        'absolute': 'absolute 0',
        'byoyomi': 'byoyomi 0 0 1',
        'fischer-cap': 'fischer-capped 100 1 100 0',
    }
    probe.command('kata-time_settings ' + controls[name])
    results = [search(probe, log, CONSTRAINED_SEARCH) for _ in range(2)]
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
    result = search(probe, log, CONSTRAINED_SEARCH)
    assert result['response'] == 'play pass', ('Friendly-pass control did not apply', result)
    assert probe.command('showboard') == board, 'Friendly-pass search changed the board'
    # The existing log is a main-search snapshot; cputime must additionally
    # include the computation after that snapshot. Reader/pipe scheduling can
    # shorten the observed suffix, so require only half of its elapsed time.
    suffix = result['afterMainLogSeconds']
    assert suffix > 0.01, ('Fixture did not expose measurable postprocessing', result)
    assert result['reportedSeconds'] - result['mainSeconds'] >= suffix / 2, (
        'cputime omitted friendly-pass postprocessing', result)
    # Allow ordinary process scheduling and pipe overhead, not another search.
    tolerance = max(0.1, result['wallSeconds'] * 0.1)
    assert abs(result['reportedSeconds'] - result['wallSeconds']) <= tolerance, (
        'cputime disagrees with complete request duration', result)
    return [result]


def check_cancel(probe, log, analyzing):
    board = setup(probe)
    probe.command('kata-time_settings none')
    probe.command('kata-set-params ' + json.dumps(
        {'maxTime': 1000000000, 'maxVisits': 1000, 'maxPlayouts': 400}))
    command = (
        'kata-search_analyze_cancellable W interval 1000000000 rootInfo true allow W G4 1'
        if analyzing else 'kata-search_cancellable W'
    )
    log.cancel_after_main_search(probe)
    result = search(probe, log, command)
    assert result['cancelSent'], ('Cancellation log marker not observed', result)
    expected = 'play cancelled' if analyzing else 'cancelled'
    assert result['response'] == expected, ('Postprocessing ignored cancellation', result)
    # Acknowledged next command is the protocol barrier: the previous search
    # and its callback must be finished before the unchanged board is observed.
    assert probe.command('name').strip() == 'KataGo'
    assert probe.command('showboard') == board, 'Cancelled search changed the board'
    return [result]


CASES = ('max-time', 'absolute', 'byoyomi', 'fischer-cap', 'ample', 'cancel-search', 'cancel-analyze')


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
                if name in CASES[:4]:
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
