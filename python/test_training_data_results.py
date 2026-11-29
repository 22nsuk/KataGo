#!/usr/bin/env python3
"""Check incomplete and scored SGF conversion with an Eigen engine and actual training targets."""

import argparse
from collections import Counter
import json
from pathlib import Path
import struct
import zipfile

from test_fox_sgf_filter import MOVE_COUNT, npy_header, run_case, sgf


def target_rows(directory: Path):
    for path in sorted(directory.glob('*.npz')):
        with zipfile.ZipFile(path) as archive, archive.open('globalTargetsNC') as data:
            header = npy_header(data)
            shape = header['shape']
            assert len(shape) == 2 and shape[0] > 0 and shape[1] == 80, (path, header)
            assert header['descr'] == '<f4' and not header['fortran_order'], (path, header)
            payload = data.read()
            assert len(payload) == shape[0] * 80 * 4, (path, len(payload), shape)
            for row in struct.iter_unpack('<80f', payload):
                yield path, row


def check_winner_targets(directory: Path, winner: str) -> int:
    turns = []
    for path, row in target_rows(directory):
        # Channel 51 records the turn. The fixture alternates from Black,
        # while channels 0:3 encode win/loss/no-result for the player to move.
        turn = int(row[51])
        assert row[51] == turn and 0 <= turn < MOVE_COUNT, (path, row[51])
        player = 'B' if turn % 2 == 0 else 'W'
        expected = (1.0, 0.0, 0.0) if player == winner else (0.0, 1.0, 0.0)
        assert row[:3] == expected, (path, turn, player, winner, row[:3], expected)
        # Incomplete records still train the result with positive weight,
        # but must not claim a known final ownership map.
        assert 0.0 <= row[35] < 1.0, (path, turn, 'value weight', 1.0 - row[35])
        assert row[27] == 0.0, (path, turn, 'ownership weight', row[27])
        turns.append(turn)
    assert sorted(turns) == list(range(MOVE_COUNT)), (directory, turns)
    return len(turns)


def check_scored_batch_targets(directory: Path, scored_turns: int) -> int:
    observed = Counter()
    for path, row in target_rows(directory):
        turn = int(row[51])
        assert row[51] == turn and 0 <= turn < scored_turns, (path, row[51])
        assert row[25] == row[26] == 1.0, (path, turn, 'row and policy weights', row[25:27])
        assert row[27] == 0.0, (path, turn, 'ownership weight', row[27])
        if row[35] == 1.0:
            # An unfinished position with a numeric result keeps its human moves,
            # without inventing trusted value, TD, lead or ownership targets.
            assert row[24] == 1.0 and row[29] == 0.0, (path, turn, row[24], row[29])
            kind = 'scored'
        else:
            assert 0.0 <= row[35] < 1.0, (path, turn, 'value weight', row[35])
            assert row[:3] in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)), (path, turn, row[:3])
            player = 'B' if turn % 2 == 0 else 'W'
            kind = player if row[0] == 1.0 else ('W' if player == 'B' else 'B')
        observed[kind, turn] += 1
    expected = Counter({(winner, turn): 1 for winner in ('B', 'W') for turn in range(MOVE_COUNT)})
    expected.update({('scored', turn): 1 for turn in range(scored_turns)})
    assert observed == expected, (directory, observed, expected)
    return sum(observed.values())


SCORED_CASES = (
    # name, RE value, appended moves, policy turns after removing trailing passes
    ('scored-next-black', 'B+1.5', '', MOVE_COUNT),
    ('scored-next-white-after-passes', 'W+1.5', ';B[bg];W[];B[]', MOVE_COUNT + 1),
)


def check_scored_case(engine: Path, model: Path, root: Path, name: str,
                      result: str, extra_moves: str, scored_turns: int) -> dict:
    record = sgf('0', '6.5', 'Japanese', result=result)
    assert record.endswith(')\n'), record
    record = record[:-2] + extra_moves + ')\n'
    # The same unfinished board is evaluated with both colors. Even/odd histories
    # exercise both search initializations; the odd case also restores the history
    # after trailing passes. The added Black move at bg has liberties and joins its group.
    records = [sgf('0', '6.5', 'Japanese', result='B+'), record,
               sgf('0', '6.5', 'Japanese', result='W+')]
    observed = run_case(engine, model, root, name, 'fox', records, {'Used': 3},
                        2 * MOVE_COUNT + scored_turns, workers=1, ordered_files=True, max_rows=128)
    directory = root / name / 'data'
    checked = check_scored_batch_targets(directory, scored_turns)
    log = (directory / 'log.log').read_text(encoding='utf-8')
    assert any('01.sgf' in line and 'ended with score but is not near ending position' in line
               for line in log.splitlines()), (name, log)
    assert 'All done' in log, (name, log)
    # All rows are buffered until the batch ends. Both neighboring records must survive.
    assert observed['npz_files'] == 1, observed
    return {**observed, 'result': result, 'nextPlayer': 'B' if scored_turns % 2 == 0 else 'W',
            'scoredTargetRows': scored_turns, 'checkedTargetRows': checked}


def run(engine: Path, model: Path, root: Path):
    root.mkdir(parents=True, exist_ok=False)
    cases = (
        # name, source, RE value, winner
        ('fox-black', 'fox', 'B+', 'B'),
        ('fox-white', 'fox', 'W+', 'W'),
        ('ogs-black', 'ogs', 'B+', 'B'),
        ('ogs-white', 'ogs', 'W+', 'W'),
        ('black-normalized', 'fox', ' b+ ', 'B'),
        ('white-normalized', 'fox', ' w+ ', 'W'),
        ('black-incomplete', 'fox', 'B+ further moves not recorded', 'B'),
        ('white-incomplete', 'fox', 'W+ further moves not recorded', 'W'),
    )
    results = []
    for name, source, result, winner in cases:
        record = sgf('0', '6.5', 'Japanese', app=source == 'fox', result=result)
        observed = run_case(engine, model, root, name, source, [record], {'Used': 1}, MOVE_COUNT, workers=1)
        checked = check_winner_targets(root / name / 'data', winner)
        results.append({**observed, 'result': result, 'winner': winner, 'checkedTargetRows': checked})

    for case in SCORED_CASES:
        results.append(check_scored_case(engine, model, root, *case))

    (root / 'result.json').write_text(json.dumps(
        {'status': 'PASS', 'cases': results}, indent=2) + '\n', encoding='utf-8')
    print(f'Training data results: PASS ({len(results)} cases, {sum(c["checkedTargetRows"] for c in results)} target rows)')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='New evidence directory; must not exist')
    args = parser.parse_args()
    run(args.engine.resolve(strict=True), args.model.resolve(strict=True), args.output.resolve())
