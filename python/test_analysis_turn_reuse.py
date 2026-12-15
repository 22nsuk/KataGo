#!/usr/bin/env python3
"""Exercise JSON turn grouping and scheduling with the real analysis engine."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
from threading import Timer

from probe_kg_root_reuse import file_sha256


def query(name, **changes):
    # The g170-b6c96 test model explores E5 on the empty board and F3 after E5/G5.
    request = dict(id=name, moves=[['B', 'E5'], ['W', 'G5'], ['B', 'F3']],
                   rules='chinese', boardXSize=9, boardYSize=9, analyzeTurns=[0, 1, 2, 3],
                   overrideSettings={'ignorePreRootHistory': False}, reuseTurnGroupSize=2)
    return {**request, **changes}


def config(output, workers, threads):
    path = output / f'analysis-{workers}x{threads}.cfg'
    path.write_text(f'numAnalysisThreads = {workers}\nnumSearchThreadsPerAnalysisThread = {threads}\n'
                    'nnMaxBatchSize = 8\nnnCacheSizePowerOfTwo = 14\nnnRandomize = false\n'
                    'forDeterministicTesting = true\nnnRandSeed = group-test\nmaxVisits = 32\n'
                    'wideRootNoise = 0\nrootSymmetryPruning = false\nlogToStderr = true\n',
                    encoding='utf-8')
    return path


def analyze(engine, model, output, name, requests, workers=1, threads=1, on_row=None):
    """Drive action tests from observed reports rather than sleeps. Drain stdout through EOF."""
    cmd = [engine, 'analysis', '-model', model, '-config', config(output, workers, threads)]
    rows = []
    with (output / f'{name}.err').open('x') as err, (output / f'{name}.jsonl').open('x') as log, \
            subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err,
                             text=True, encoding='utf-8') as proc:
        def send(request):
            print(json.dumps(request), file=proc.stdin, flush=True)

        timeout = Timer(60, proc.kill)
        timeout.start()
        try:
            for request in requests:
                send(request)
            if not on_row:
                proc.stdin.close()
            for line in proc.stdout:
                log.write(line)
                row = json.loads(line)
                rows.append(row)
                if on_row and not proc.stdin.closed and on_row(row, send):
                    proc.stdin.close()
            assert proc.wait() == 0, (name, proc.returncode)
        finally:
            timeout.cancel()
            if proc.poll() is None:
                proc.kill()
    return rows


def check_turns(run):
    plain = query('group')
    del plain['reuseTurnGroupSize']
    original = run('implicit', [plain])
    assert original == run('explicit', [query('group', reuseTurnGroupSize=1)])
    assert all('retainedVisits' not in r['rootInfo'] and 'newPlayouts' not in r['rootInfo']
               for r in original)
    grouped = run('grouped', [query('group', includeOwnership=True)])
    assert [r['turnNumber'] for r in grouped] == [0, 1, 2, 3]
    for i, row in enumerate(grouped):
        info = row['rootInfo']
        previous = original[i]['rootInfo']
        assert not row['isDuringSearch'] and len(row['ownership']) == 81
        assert (info['thisHash'], info['currentPlayer']) == (previous['thisHash'], previous['currentPlayer'])
        assert info['retainedVisits'] + info['newPlayouts'] == info['visits'] == 32
        assert info['newPlayouts'] >= 8
        if i % 2 == 0:
            assert info['retainedVisits'] == 0
        else:
            played = plain['moves'][i-1][1]
            child = next(m for m in grouped[i-1]['moveInfos'] if m['move'] == played)
            assert info['retainedVisits'] == child['visits'] > 0, row
    # Two input lines with the same public id must never form a chain.
    separate = run('separate', [query('same', analyzeTurns=[0]), query('same', analyzeTurns=[1])])
    assert [r['turnNumber'] for r in separate] == [0, 1]
    assert all(r['rootInfo']['retainedVisits'] == 0 for r in separate)
    limited = run('limits', [query('limits', analyzeTurns=[0, 1], maxVisits=100,
                                   overrideSettings={'ignorePreRootHistory': False, 'maxPlayouts': 32})])
    assert [r['rootInfo']['newPlayouts'] for r in limited] == [32, 32]
    assert limited[1]['rootInfo']['retainedVisits'] > 0 and limited[1]['rootInfo']['visits'] > 32
    # A well explored continuation must not use up nearly all of the next turn's visit budget.
    cap = run('cap', [query('cap', analyzeTurns=[3, 4],
                            moves=[['B', 'E5'], ['W', 'D4'], ['B', 'C6'], ['W', 'F3']])])
    assert next(m['visits'] for m in cap[0]['moveInfos'] if m['move'] == 'F3') > 24
    assert cap[1]['rootInfo']['newPlayouts'] == 32 and cap[1]['rootInfo']['retainedVisits'] == 0
    return [r['rootInfo']['retainedVisits'] for r in grouped]


def check_boundaries(run):
    requests = [
        query('default-history', overrideSettings={}),
        query('avoid', avoidMoves=[dict(player='B', moves=['A1'], untilDepth=2)]),
        query('pda', overrideSettings={'ignorePreRootHistory': False, 'playoutDoublingAdvantage': 0.5}),
        query('gap', analyzeTurns=[0, 2]),
        query('early', analyzeTurns=[0, 1], overrideSettings={'ignorePreRootHistory': False, 'maxTime': 0}),
        query('priorities', priorities=[0, 3, 2, 1]),
        query('pass', moves=[['B', 'pass']], analyzeTurns=[0, 1]),
        query('player', initialPlayer='W', moves=[['B', 'E5']], analyzeTurns=[0, 1]),
        # Tolerated by JSON replay, but the immediate recapture isn't legal in search.
        query('ko', rules='japanese', moves=[['B', 'E4'], ['W', 'D4']], analyzeTurns=[1, 2],
              initialStones=[['W', 'D4'], ['B', 'C4'], ['B', 'D3'], ['B', 'D5'],
                             ['W', 'E3'], ['W', 'E5'], ['W', 'F4']]),
    ]
    rows = run('boundaries', requests)
    assert Counter(r['id'] for r in rows if 'warning' in r) == Counter(['default-history', 'avoid', 'pda'])
    finals = [r for r in rows if 'warning' not in r]
    assert Counter((r['id'], r['turnNumber']) for r in finals) == Counter(
        (q['id'], turn) for q in requests for turn in q['analyzeTurns'])
    assert all(not r['isDuringSearch'] and r['rootInfo']['retainedVisits'] == 0 for r in finals)
    invalid = [query(str(i), reuseTurnGroupSize=s) for i, s in enumerate([0, 9, 2.5, True, '2'])]
    errors = run('invalid', invalid)
    assert len(errors) == len(invalid) and all('error' in r and r['field'] == 'reuseTurnGroupSize' for r in errors)


def eligible_child(row, move, max_visits):
    # A zero or oversized child would force a reset even without the event under test.
    visits = next((m['visits'] for m in row['moveInfos'] if m['move'] == move), 0)
    assert 0 < visits <= max_visits * 3 // 4, (row['id'], row['turnNumber'], move, visits)
    return visits


def check_long_groups(run):
    # The model visits all eight played children, including both sides of each boundary.
    moves = [[p, loc] for p, loc in zip('BWBWBWBW', 'E5 G5 F3 C5 D6 G7 C6 C3'.split())]
    for size in (4, 8):
        turns = list(range(len(moves) + 1))
        rows = run(f'chain-{size}', [query('chain', moves=moves, analyzeTurns=turns, reuseTurnGroupSize=size)])
        assert [r['turnNumber'] for r in rows] == turns
        assert rows[0]['rootInfo']['retainedVisits'] == 0
        for i, (_, move) in enumerate(moves, 1):
            child = eligible_child(rows[i-1], move, 32)
            info = rows[i]['rootInfo']
            assert info['retainedVisits'] == (child if i % size else 0), (size, i, info)
            assert info['retainedVisits'] + info['newPlayouts'] == info['visits'] == 32
    # ignoreAllHistory alone must work even though the default ignores pre-root history.
    rows = run('no-history', [query('no-history', analyzeTurns=[0, 1, 2], reuseTurnGroupSize=4,
                                    overrideSettings={'ignoreAllHistory': True})])
    assert [r['turnNumber'] for r in rows] == [0, 1, 2]
    assert all(r['rootInfo']['retainedVisits'] > 0 for r in rows[1:])


def check_active_cancel(run):
    # Cancel only after the second turn is actually running on a promoted tree.
    def cancel(row, send):
        if row.get('isDuringSearch') and row['turnNumber'] == 1:
            send(dict(id='stop', action='terminate', terminateId='middle', turnNumbers=[1]))
            return True

    group = query('middle', maxVisits=192, reuseTurnGroupSize=8, reportDuringSearchEvery=0.01)
    rows = run('active-cancel', [group], threads=2, on_row=cancel)
    assert [r['action'] for r in rows if 'action' in r] == ['terminate']
    finals = [r for r in rows if r.get('isDuringSearch') is False]
    assert [r['turnNumber'] for r in finals] == [0, 1, 2, 3]
    eligible_child(finals[1], group['moves'][1][1], group['maxVisits'])
    info = [r['rootInfo'] for r in finals]
    # Multiple search threads may finish in-flight playouts beyond the nominal limit.
    assert all(x['visits'] == x['retainedVisits'] + x['newPlayouts'] for x in info)
    assert [x['retainedVisits'] > 0 for x in info] == [False, True, False, True], info
    assert [x['visits'] >= group['maxVisits'] for x in info] == [True, False, True, True], info


def check_priority_yield(run, workers, threads):
    # The urgent request starts at the same E5 child: forgetting to drop the tree
    # on exchange can leak visits into that request, not just the resumed group.
    interval = 0.1 if threads == 4 else 0.01  # bound the volume of reports under TSan
    pair = query('pair', analyzeTurns=[0, 1], maxVisits=192, reportDuringSearchEvery=interval)
    urgent = query('urgent', analyzeTurns=[1], maxVisits=pair['maxVisits'], priority=100)
    blocker = query('blocker', analyzeTurns=[0], maxVisits=10000000, reportDuringSearchEvery=interval)
    started = set()

    def schedule(row, send):
        if row.get('isDuringSearch') and row['id'] not in started:
            started.add(row['id'])
            if row['id'] == 'blocker':
                # Reserve the other worker until the resumed pair has finished.
                send(pair)
            elif row['id'] == 'pair':
                assert row['turnNumber'] == 0
                send(urgent)
                # A response to the following action proves the input loop queued urgent.
                if workers == 1:
                    send(dict(id='accepted', action='query_version'))
                    return True  # exercise the priority exchange while draining after EOF
                send(dict(id='accepted', action='set_focus', targetId='blocker',
                          focusMoves=['A1'], focusProb=0.5))
        if row['id'] == 'pair' and row['turnNumber'] == 1 and not row['isDuringSearch']:
            send(dict(id='stop', action='terminate', terminateId='blocker'))
            return True

    rows = run(f'yield-{workers}x{threads}', [pair if workers == 1 else blocker],
               workers=workers, threads=threads, on_row=schedule)
    finals = [r for r in rows if r.get('isDuringSearch') is False]
    expected = [('pair', 0), ('urgent', 1), ('pair', 1)]
    if workers == 2:
        expected.append(('blocker', 0))
    assert [(r['id'], r['turnNumber']) for r in finals] == expected
    if workers == 2:
        assert any(m['move'] == 'A1' and m['visits'] > 0 for m in finals[-1]['moveInfos'])
    actions = [r for r in rows if 'action' in r]
    assert [r['action'] for r in actions] == (['query_version'] if workers == 1 else ['set_focus', 'terminate'])
    assert rows.index(actions[0]) < rows.index(finals[0])
    eligible_child(finals[0], 'E5', pair['maxVisits'])
    for row in finals[:3]:
        info = row['rootInfo']
        assert info['retainedVisits'] == 0, (row['id'], row['turnNumber'], info)
        assert info['newPlayouts'] == info['visits'] >= pair['maxVisits']


def check_queued_focus(run):
    # Occupy the only worker until the successor's live focus change has been accepted.
    def enqueue(row, send):
        if not row.get('isDuringSearch'):
            return
        send(query('focused', analyzeTurns=[0, 1]))
        send(dict(id='change', action='set_focus', targetId='focused', turnNumbers=[1],
                  focusMoves=['A1'], focusProb=0.2))
        send(dict(id='stop', action='terminate', terminateId='blocker'))
        return True

    blocker = query('blocker', analyzeTurns=[0], maxVisits=10000000, reportDuringSearchEvery=0.02)
    rows = run('focus', [blocker], on_row=enqueue)
    assert [r['action'] for r in rows if 'action' in r] == ['set_focus', 'terminate']
    focused = [r for r in rows if r['id'] == 'focused']
    assert [r['turnNumber'] for r in focused] == [0, 1]
    assert any(m['move'] == 'E5' and m['visits'] > 0 for m in focused[0]['moveInfos'])
    assert focused[1]['rootInfo']['retainedVisits'] == 0


def check_actions(run, workers):
    started = set()

    def on_report(row, send):
        if not row.get('isDuringSearch'):
            return
        turn = row['turnNumber']
        if turn in started:
            return
        started.add(turn)
        if workers == 1 and turn == 0:
            # When the active turn ends, higher priority must win over its waiting successor.
            send(query('urgent', priority=100, analyzeTurns=[0]))
            send(dict(id='stop', action='terminate', terminateId='long', turnNumbers=[0, 2]))
        if (workers == 1 and turn == 1) or (workers == 2 and started == {0, 2}):
            send(dict(id='end', action='terminate_all'))
            # The engine still owes every accepted turn exactly one final reply.
            # Signal EOF only after the action; the watchdog bounds hangs.
            return True

    long = query('long', maxVisits=10000000, reportDuringSearchEvery=0.02)
    rows = run(f'actions-{workers}', [long], workers=workers, on_row=on_report)
    finals = [r for r in rows if r.get('isDuringSearch') is False]
    expected = [('long', turn) for turn in range(4)]
    if workers == 1:
        expected += [('urgent', 0)]
        assert started == {0, 1}
        assert next(i for i, r in enumerate(rows) if r['id'] == 'urgent') < next(
            i for i, r in enumerate(rows) if r.get('turnNumber') == 1)
    else:
        assert started == {0, 2}
    assert Counter((r['id'], r['turnNumber']) for r in finals) == Counter(expected)
    assert {r['turnNumber'] for r in finals if r.get('noResults')} == set(range(4)) - started
    assert all(r['rootInfo']['retainedVisits'] == 0 for r in finals if 'rootInfo' in r)
    assert Counter(r['action'] for r in rows if 'action' in r) == Counter(
        ['terminate', 'terminate_all'] if workers == 1 else ['terminate_all'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--tsan-parallel', action='store_true', help='Run only the 2x4 TSan scheduling probe')
    args = parser.parse_args()
    if not __debug__:
        parser.error('This test requires Python assertions')
    args.output.mkdir(parents=True, exist_ok=False)

    def run(*pos, **kwargs):
        return analyze(args.engine.resolve(), args.model.resolve(), args.output, *pos, **kwargs)

    if args.tsan_parallel:
        symbols = subprocess.check_output(['nm', '-D', args.engine], text=True).split()
        if not {'__tsan_init', '__tsan_func_entry'}.issubset(symbols):
            raise SystemExit('Expected a ThreadSanitizer-instrumented Linux engine')
        os.environ['TSAN_OPTIONS'] = 'halt_on_error=1:exitcode=66'
        check_priority_yield(run, workers=2, threads=4)
        log = (args.output / 'yield-2x4.err').read_text(encoding='utf-8', errors='replace')
        assert 'ThreadSanitizer:' not in log, log
        evidence = {'tsanParallel': '2x4'}
    else:
        evidence = {'retainedVisits': check_turns(run)}
        check_long_groups(run)
        check_active_cancel(run)
        check_priority_yield(run, workers=1, threads=1)
        check_priority_yield(run, workers=2, threads=2)
        check_boundaries(run)
        check_queued_focus(run)
        for workers in (1, 2):
            check_actions(run, workers)
    result = dict(status='PASS', engineSha256=file_sha256(args.engine), modelSha256=file_sha256(args.model),
                  **evidence)
    (args.output / 'result.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print('JSON turn reuse: PASS', evidence)


if __name__ == '__main__':
    main()
