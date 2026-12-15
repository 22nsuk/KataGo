#!/usr/bin/env python3
"""Check incomplete and scored SGF conversion with an Eigen engine and actual training targets."""

import argparse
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


def check_incomplete_result(path: Path, row, turn: int, winner: str):
    player = 'B' if turn % 2 == 0 else 'W'
    expected = (1.0, 0.0, 0.0) if player == winner else (0.0, 1.0, 0.0)
    assert row[:3] == expected, (path, turn, player, winner, row[:3], expected)
    # Incomplete records train the result with positive weight.
    assert 0.0 <= row[35] < 1.0, (path, winner, turn, 'value weight', 1.0 - row[35])


def check_winner_targets(directory: Path, winner: str) -> int:
    turns = []
    for path, row in target_rows(directory):
        turn = int(row[51])
        assert row[51] == turn and 0 <= turn < MOVE_COUNT, (path, row[51])
        check_incomplete_result(path, row, turn, winner)
        assert row[27] == 0.0, (path, turn, 'ownership weight', row[27])
        turns.append(turn)
    assert sorted(turns) == list(range(MOVE_COUNT)), (directory, turns)
    return len(turns)


def check_scored_batch_targets(directory: Path, scored_turns: int) -> int:
    # One worker appends these three files in order to a single archive.
    games = (('B', MOVE_COUNT), ('scored', scored_turns), ('W', MOVE_COUNT))
    expected_rows = ((kind, turn) for kind, length in games for turn in range(length))
    for (path, row), (kind, turn) in zip(target_rows(directory), expected_rows, strict=True):
        assert row[51] == turn, (path, kind, turn, row[51])
        assert row[25] == row[26] == 1.0, (path, turn, 'row and policy weights', row[25:27])
        assert row[27] == 0.0, (path, turn, 'ownership weight', row[27])
        if kind == 'scored':
            # An unfinished position with a numeric result keeps its human moves,
            # without inventing trusted value, TD, lead or ownership targets.
            assert row[35] == row[24] == 1.0 and row[29] == 0.0, (path, turn, row[35], row[24], row[29])
        else:
            check_incomplete_result(path, row, turn, kind)
    return sum(length for _, length in games)


SCORED_CASES = (
    # name, RE value, appended moves, policy turns after removing trailing passes
    ('scored-next-black', 'B+1.5', '', MOVE_COUNT),
    ('scored-next-white-after-passes', 'W+1.5', ';B[bg];W[];B[]', MOVE_COUNT + 1),
)


def check_scored_case(engine: Path, model: Path, root: Path, name: str, source: str,
                      record: str, scored_turns: int) -> dict:
    records = [sgf('0', '6.5', 'Japanese', result='B+', app=source == 'fox'), record,
               sgf('0', '6.5', 'Japanese', result='W+', app=source == 'fox')]
    observed = run_case(engine, model, root, name, source, records, {'Used': 3},
                        2 * MOVE_COUNT + scored_turns, workers=1, ordered_files=True, max_rows=128)
    directory = root / name / 'data'
    checked = check_scored_batch_targets(directory, scored_turns)
    log = (directory / 'log.log').read_text(encoding='utf-8')
    assert any('01.sgf' in line and 'ended with score but is not near ending position' in line
               for line in log.splitlines()), (name, log)
    assert 'All done' in log, (name, log)
    # All rows are buffered until the batch ends. Both neighboring records must survive.
    assert observed['npz_files'] == 1, observed
    return {**observed, 'scoredTargetRows': scored_turns, 'checkedTargetRows': checked}


def check_handicap_openings(engine: Path, model: Path, root: Path):
    record = sgf('2', '0.5', 'Chinese', app=False, result='W+1.5')
    # All spellings start actual play with White at ia after two black setup stones.
    openings = (
        ('ab', 'AB[cc][aa]'),
        ('moves', ';B[cc];B[aa]'),
        ('mixed', 'AB[cc];B[aa]'),
        ('moves-pass', ';B[cc];W[];B[aa]'),
        ('mixed-pass', 'AB[cc];W[];B[aa]'),
        ('untagged', ';B[cc];B[aa]'),
        ('ab-empty', 'AB[cc][aa]AE[ee]'),
        ('moves-empty', 'AE[ee];B[cc];B[aa]'),
        ('mixed-empty', 'AB[cc]AE[aa];B[aa]'),
    )
    reference = None
    for kind, opening in openings:
        name = 'handicap-opening-' + kind
        game = record.replace(';B[aa]', opening, 1)
        if kind == 'untagged':
            game = game.replace('HA[2]', '')
        observed = check_scored_case(engine, model, root, name, 'ogs', game, MOVE_COUNT - 1)
        directory = root / name / 'data'
        rows = [row for _, row in target_rows(directory)][MOVE_COUNT:2 * MOVE_COUNT - 1]
        for turn, row in enumerate(rows):
            # White handicap bonus, empty play history, two handicap stones and two stones on the initial board.
            assert row[47] == (2.5 if turn % 2 == 0 else -2.5), (name, turn, row[47])
            assert (row[53], row[54], row[56]) == (0, 2, 2), (name, turn, row[53:57])
        archive_path, = directory.glob('*.npz')
        with zipfile.ZipFile(archive_path) as archive:
            inputs_and_policy = [archive.read(key) for key in ('binaryInputNCHWPacked', 'globalInputNC', 'policyTargetsNCMove')]
        if reference is None:
            reference = inputs_and_policy
        else:
            assert inputs_and_policy == reference, name
        yield observed

    # Once both handicap stones are placed, either player's pass and its reply are ordinary play.
    for kind, opening, turns in (
        ('pass-then-play', ';B[cc];W[];B[aa];W[];B[ee]', MOVE_COUNT - 1),
        ('root-black-pass', 'AB[cc][aa];B[]', MOVE_COUNT - 2),
        ('mixed-black-pass', 'AB[cc];B[aa];B[]', MOVE_COUNT - 2),
    ):
        name = 'handicap-opening-' + kind
        game = record.replace(';B[aa]', opening, 1)
        observed = run_case(engine, model, root, name, 'ogs', [game], {'Used': 1}, turns, workers=1)
        for _, row in target_rows(root / name / 'data'):
            # The early-pass filter keeps the pass and reply in the starting history.
            assert (row[53], row[54], row[56]) == (2, 2, 2), (name, row[53:57])
        yield {**observed, 'checkedTargetRows': turns}

    # Invalid setups and repeated moves during play must only reject their own record.
    name = 'invalid-handicap-opening'
    repeated = record.replace(';B[aa]', ';B[cc];B[aa]', 1)
    mixed_mismatch = record.replace('HA[2]', 'HA[3]').replace(';B[aa]', 'AB[cc];B[aa]', 1)
    root_setup = record.replace(';B[aa]', 'AB[cc][aa]', 1)
    records = [sgf('0', '6.5', 'Japanese', app=False, result='B+'),
               repeated.replace('HA[2]', 'HA[3]'), repeated.replace(';B[cc]', ';B[aa]'),
               mixed_mismatch,
               root_setup.replace('HA[2]', 'HA[3]'), root_setup.replace('AB[cc][aa]', 'AB[cc][aa][ee]'),
               record.replace(';B[aa]', 'AB[cc];B[]', 1),
               record.replace(';B[aa]', 'AB[cc][aa][ee];B[]', 1),
               mixed_mismatch.replace(';B[aa]', ';W[];B[aa]', 1),
               repeated.replace(';B[ab]', ';B[ee];B[ab]', 1),
               # After skipping the opening pass and its reply, replay expects Black.
               root_setup.replace(';W[ia];B[ab]', ';B[];W[ia];W[ab]', 1),
               sgf('0', '6.5', 'Japanese', app=False, result='W+')]
    observed = run_case(engine, model, root, name, 'ogs', records,
                        {'Used': 2, 'BadInitialSetup': 8, 'MovesNonAlternating': 2},
                        2 * MOVE_COUNT, workers=1, ordered_files=True, max_rows=128)
    for i, (path, row) in enumerate(target_rows(root / name / 'data')):
        turn = i % MOVE_COUNT
        assert row[51] == turn, (path, i, row[51])
        check_incomplete_result(path, row, turn, 'B' if i < MOVE_COUNT else 'W')
    yield {**observed, 'checkedTargetRows': 2 * MOVE_COUNT}


def check_kgs_handicap(engine: Path, model: Path, root: Path):
    name = 'kgs-inferred-handicap'
    even_game = sgf(None, '0.5', 'Chinese', app=False, result='W+1.5')
    game = even_game.replace(';B[aa]', ';B[cc];B[aa]', 1)
    prefix = '2024/01/01/filter-test-white-filter-test-black'
    # Each filename is paired with its CSV handicap and SGF.
    cases = {
        prefix + '-1.sgf': (2, game),
        prefix + '-2.sgf': (3, game),
        prefix + '-3.sgf': (3, game.replace(';B[cc]', ';B[ee];B[cc]', 1)),
        # Keep a Windows-style archive suffix in the parser input even on POSIX.
        r'2024\01\01\filter-test-white-filter-test-black-4.sgf': (3, game),
        # One root stone plus one Black play is ambiguous without HA.
        prefix + '-5.sgf': (2, even_game.replace(';B[aa]', 'AB[cc];B[aa]', 1)),
        prefix + '-6.sgf': (2, even_game),
        prefix + '-7.sgf': (0, even_game),
        prefix + '-8.sgf': (1, even_game),
    }
    # KGS indexes games between the same players on a date starting at zero in the CSV.
    csv = root / 'kgs.csv'
    csv.write_text(''.join(
        f'2024-01-01,filter-test-white,1d,filter-test-black,1d,{index},ranked,9,{handicap},0.5,,-1.5\n'
        for index, (handicap, _) in enumerate(cases.values())
    ), encoding='utf-8')
    turns = MOVE_COUNT - 1
    expected_rows = 2 * turns + 2 * MOVE_COUNT
    records = {filename: record for filename, (_, record) in cases.items()}
    observed = run_case(engine, model, root, name, 'kgs', records, {'Used': 4, 'GameBadHandicap': 4},
                        expected_rows, workers=1, ordered_files=True, max_rows=128, kgs_csv=csv)
    games = ((2, turns), (3, turns), (0, MOVE_COUNT), (0, MOVE_COUNT))
    expected = ((stones, turn) for stones, length in games for turn in range(length))
    for (path, row), (stones, turn) in zip(target_rows(root / name / 'data'), expected, strict=True):
        assert (row[51], row[54], row[56]) == (turn, stones, stones), (path, turn, row[51:57])
        komi = 0.5 + stones
        white_to_play = turn % 2 == (0 if stones else 1)
        assert row[47] == (komi if white_to_play else -komi), (path, turn, row[47])
    return {**observed, 'checkedTargetRows': expected_rows}


def check_cleanup_cases(engine: Path, model: Path, root: Path):
    fixtures = Path(__file__).parent / 'testdata' / 'training_data'
    # Keep the NN orientation fixed for these model-based near-end decisions.
    config = 'nnRandomize = false\n'
    name = 'single-visit-cleanup'
    records = [sgf('0', '6.5', 'Japanese', app=False, result='W+'),
               (fixtures / 'near_end_aga.sgf').read_text(encoding='utf-8')]
    # The first record has 30 moves and the second 70. Budget for a variable number
    # of cleanup moves (the 9x9 converter allows up to 46). The first game leaves
    # exactly threshold - 1 rows, so the second game must fit including cleanup.
    human_rows = MOVE_COUNT + 70
    observed = run_case(engine, model, root, name, 'ogs', records, {'Used': 2},
                        range(human_rows + 2, human_rows + 47), workers=1, ordered_files=True,
                        max_rows=MOVE_COUNT + 1, max_visits=1, extra_config=config)
    directory = root / name / 'data'
    rows = [row for _, row in target_rows(directory)]
    for turn, row in enumerate(rows[:MOVE_COUNT]):
        assert row[51] == turn, (turn, row[51])
        check_incomplete_result(directory, row, turn, 'W')
    assert [row[51] for row in rows[MOVE_COUNT:]] == list(range(len(rows) - MOVE_COUNT))
    archive_path, = directory.glob('*.npz')
    assert 'Training buffer capacity per writer: 237 rows' in (directory / 'log.log').read_text(encoding='utf-8')
    with zipfile.ZipFile(archive_path) as archive, archive.open('policyTargetsNCMove') as data:
        header = npy_header(data)
        assert header['shape'] == (len(rows), 2, 82) and header['descr'] == '<i2', header
        policies = list(struct.iter_unpack('<164h', data.read()))
        for row, policy in zip(rows[human_rows:], policies[human_rows:], strict=True):
            # Channel 0 is the policy for the current cleanup move.
            assert row[26] == 1.0 and max(policy[:82]) > 0, (row[51], policy[:82])
    yield {**observed, 'checkedTargetRows': len(rows)}

    name = 'claimed-aga-button'
    record = (fixtures / 'claimed_button.sgf').read_text(encoding='utf-8')
    # White claims the button, then play continues. This position is near the end
    # with the half point awarded. Sixty-eight human rows survive pass filtering.
    observed = run_case(engine, model, root, name, 'ogs', [record], {'Used': 1},
                        range(70, 115), workers=1, max_rows=128, extra_config=config)
    rows = [row for _, row in target_rows(root / name / 'data')]
    for row in rows:
        assert row[35] == row[24] == 0.0 and row[27] == 1.0, (row[51], row[35], row[24], row[27])
    yield {**observed, 'checkedTargetRows': len(rows)}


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

    for name, result, extra_moves, scored_turns in SCORED_CASES:
        record = sgf('0', '6.5', 'Japanese', result=result)
        record = record.removesuffix(')\n') + extra_moves + ')\n'
        observed = check_scored_case(engine, model, root, name, 'fox', record, scored_turns)
        results.append({**observed, 'result': result, 'nextPlayer': 'B' if scored_turns % 2 == 0 else 'W'})

    # Move the fixture's first black stone into setup and finish on a black move.
    # White is next; the alternate black search must keep the four-point handicap bonus.
    record = sgf('4', '0.5', 'Chinese', app=False, result='W+1.5', placements='AB[aa][cc][gc][cg]')
    record = record.replace(';B[aa]', '', 1).removesuffix(')\n') + ';B[bg])\n'
    observed = check_scored_case(engine, model, root, 'scored-chinese-handicap', 'ogs', record, MOVE_COUNT)
    results.append({**observed, 'result': 'W+1.5', 'nextPlayer': 'W'})

    results.extend(check_handicap_openings(engine, model, root))
    results.append(check_kgs_handicap(engine, model, root))
    results.extend(check_cleanup_cases(engine, model, root))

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
