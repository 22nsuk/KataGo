#!/usr/bin/env python3
"""Check GTP resignation history through a real Eigen engine and the g170-b6c96 test model.

Most cases start with one side far behind on a 9x9 board with stones of both colors.
This avoids the handicap-game resignation delay, without depending on extreme
komi or on the model's choice of a particular move.

The win/loss history belongs to the GTP game record, one result for each turn. Only a
search for the side to move in the record is kept: a search for the other player, such
as after consecutive moves by one color, is not comparable with the others and does not
count toward resignation (upstream 24eb2edf).
"""

import argparse
import json
from pathlib import Path
import re

from probe_kg_root_reuse import Probe, file_sha256


class ResignationCase:
    def __init__(self, probe, player, name):
        self.probe = probe
        self.player = player
        self.opponent = 'W' if player == 'B' else 'B'
        self.name = name
        self.searches = []

    def setup(self):
        self.probe.command('komi 7.5')
        # The winner has a large connected group with two eyes. The loser's
        # corner group has plenty of liberties, as do the scripted C8--F8 moves.
        # Including white setup stones makes this a non-handicap position.
        stones = [f'{self.opponent} {column}{row}'
                  for row in range(1, 5) for column in 'ABCDEFGHJ'
                  if f'{column}{row}' not in ('B2', 'H2')]
        stones += [f'{self.player} {move}' for move in ('A8', 'B8', 'A9', 'B9')]
        self.probe.command('set_position ' + ' '.join(stones))
        # set_position leaves Black to move. Name the losing player instead, so that its
        # searches are for the side to move and count toward resignation.
        self.probe.command(f'kg-set-player-to-move {self.player}')

    def search(self, resigned=False, *, player=None, command='kata-search_analyze', winning=False):
        player = player or self.player
        analyzing = command.endswith('_analyze')
        text = f'{command} {player}'
        if analyzing:
            text += ' interval 1 rootInfo true'
        self.probe.last = None
        response = self.probe.command(text).strip()
        if analyzing:
            assert response.startswith('play '), (self.name, response)
            move = response[5:]
            assert self.probe.last is not None, (self.name, 'Missing root analysis')
            root = self.probe.last['root']
            # Analysis is configured from White's perspective. Check a wide
            # margin so a changed fixture cannot silently mask the history tests.
            loser = self.opponent if winning else self.player
            losing_winrate = root['winrate'] if loser == 'W' else 1 - root['winrate']
            losing_lead = root['scoreLead'] if loser == 'W' else -root['scoreLead']
            assert losing_winrate < 0.05 and losing_lead < -10, (
                self.name, 'Expected a clearly losing position for', loser, root)
        else:
            move = response
            root = None
        assert move == 'resign' or move == 'pass' or re.fullmatch(r'[A-HJ][1-9]', move), (
            self.name, response)
        self.searches.append({'command': text, 'response': response, 'root': root})
        assert (move == 'resign') == resigned, (
            self.name, self.player, len(self.searches), text, response,
            'expected resignation' if resigned else 'unexpected resignation')

    def play(self, move, *, player=None):
        self.probe.command(f'play {player or self.player} {move}')

    def turn(self, move, reply):
        # The losing player's move and the other player's reply, after which the losing
        # player is to move again.
        self.play(move)
        self.play(reply, player=self.opponent)


def check_same_color_turns(case):
    # Consecutive moves by one color restart Search's history, while the GTP record keeps
    # the game and its move count. The searches after C8 and D8 are for the player not to
    # move, so they are not recorded, and the third losing search does not resign.
    case.search()
    case.play('C8')
    case.search()
    case.play('D8')
    case.search()
    # Back on the losing player's turn, the first search above is the only earlier result.
    case.play('J9', player=case.opponent)
    case.search()
    case.turn('E8', 'H9')
    case.search(resigned=True)


def check_alternating_genmove(case):
    for own_turn in range(3):
        case.search(resigned=own_turn == 2, command='genmove')
        if own_turn < 2:
            case.search(player=case.opponent, command='genmove')


def check_mixed_evaluations(case):
    # Two groups share their last liberty at E5. Passing up the capture turns
    # a winning position into a loss without clearing the evaluation history.
    stones = []
    for row in range(1, 10):
        for column in 'ABCDEFGHJ':
            if (column, row) == ('E', 5):
                continue
            side = case.player if row < 5 or (row == 5 and column < 'E') else case.opponent
            stones.append(f'{side} {column}{row}')
    case.probe.command('set_position ' + ' '.join(stones))
    case.probe.command(f'kg-set-player-to-move {case.player}')
    case.search(winning=True)
    case.play('pass')
    case.play('E5', player=case.opponent)
    case.search()
    case.play('C2')
    case.play('J2', player=case.opponent)
    case.search()
    case.play('D2')
    case.play('J3', player=case.opponent)
    case.search(resigned=True)


def check_interleaved_searches(case):
    case.search()
    case.play('C8')
    case.search(player=case.opponent)
    case.play('J9', player=case.opponent)
    case.search()
    case.play('D8')
    case.search(player=case.opponent)
    case.play('H9', player=case.opponent)
    case.search(resigned=True)


def check_same_position(case):
    # Reach the minimum move count first, so it cannot hide duplicate entries.
    case.turn('A7', 'J9')
    for command in ('kata-search', 'kata-search_analyze') * 3:
        case.search(command=command)
    case.turn('C8', 'H9')
    for command in ('kata-search_analyze', 'kata-search', 'kata-search_analyze'):
        case.search(command=command)
    case.turn('D8', 'G9')
    case.search(resigned=True)


def check_opposite_color_not_recorded(case):
    case.search()
    # A search for the other color at the same position is for the player not to move.
    # It is not recorded, so the losing side's result stays and still counts.
    case.search(player=case.opponent)
    case.turn('C8', 'J9')
    case.search()
    case.turn('D8', 'H9')
    case.search(resigned=True)


def check_same_komi(case):
    case.search()
    case.turn('C8', 'J9')
    case.probe.command('komi 7.5')
    case.search()
    case.turn('D8', 'H9')
    case.probe.command('komi 7.50')
    case.search(resigned=True)


def check_changed_komi(case):
    case.search()
    case.turn('C8', 'J9')
    case.search()
    case.turn('D8', 'H9')
    case.probe.command('komi 8.5')
    assert float(case.probe.command('get_komi')) == 8.5
    # With the old komi this would be the third losing result.
    case.search()
    # Advance distinct positions while preserving the clearly losing fixture.
    case.turn('E8', 'G9')
    case.search()
    case.turn('F8', 'J8')
    case.search(resigned=True)


def check_rejected_komi(case):
    case.search()
    case.turn('C8', 'J9')
    case.search()
    case.turn('D8', 'H9')
    for argument in ('nan', 'inf', '0.25', 'invalid', '10000000', '7.5 extra'):
        text = f'komi {argument}'
        try:
            case.probe.command(text)
        except AssertionError as error:
            assert str(error).startswith(text + ': ?'), (case.name, error)
        else:
            raise AssertionError(f'Expected a GTP error: {text}')
        assert float(case.probe.command('get_komi')) == 7.5
    case.search(resigned=True)


def check_undo(case):
    case.search()
    case.turn('C8', 'J9')
    case.search()
    case.turn('D8', 'H9')
    case.probe.command('undo')
    case.probe.command('undo')
    # Undo keeps the results of the turns still in the game. Back at the second search's
    # position, a new search replaces its result.
    case.search()
    case.turn('D8', 'H9')
    case.search(resigned=True)


def check_set_position(case):
    case.search()
    case.turn('C8', 'J9')
    case.search()
    # A new position starts a new record. Results kept from the old game would make
    # the search after J9 in check_same_color_turns the third losing one.
    case.setup()
    check_same_color_turns(case)


def check_handicap_after_color_switch(case, *, handicap_as_moves):
    case.probe.command('clear_board')
    case.probe.command('kata-set-rules japanese')
    case.probe.command('komi 0.5')
    stones = 'C3 G3 C7 G7 E5'
    if handicap_as_moves:
        for stone in stones.split():
            case.play(stone, player='B')
    else:
        case.probe.command('set_free_handicap ' + stones)

    for white, black in zip('A9 B9 B8 A8 C9 D9 C8'.split(), 'C4 D3 E3 F3 G4 H3 F5'.split(), strict=True):
        case.play(white)
        case.play(black, player='B')
    case.search()
    case.play('D8')
    case.play('E4', player='B')
    case.search()
    case.play('E9')
    case.play('H4', player='B')
    case.search(player='B', command='kata-search')
    # The third losing White search is past the minimum turn. Its deficit is
    # enough to resign without handicap stones, but within the five-stone allowance.
    case.search(command='kata-genmove_analyze')
    lead = case.searches[-1]['root']['scoreLead']
    assert -62 < lead < -15, (case.name, 'Expected a deficit between the two resignation thresholds', lead)

    # Later in the same game the handicap allowance shrinks and White should resign.
    case.play('A6', player='B')
    for black in 'F7 F6 D7 D6 D5 C5 B5 B6'.split():
        case.play('pass')
        case.play(black, player='B')
    case.search(resigned=True)


CASES = (
    ('same-color-turns', check_same_color_turns),
    ('alternating-genmove', check_alternating_genmove),
    ('mixed-evaluations', check_mixed_evaluations),
    ('interleaved-searches', check_interleaved_searches),
    ('same-position', check_same_position),
    ('opposite-color-not-recorded', check_opposite_color_not_recorded),
    ('same-komi', check_same_komi),
    ('changed-komi', check_changed_komi),
    ('rejected-komi', check_rejected_komi),
    ('undo', check_undo),
    ('set-position', check_set_position),
)


def run(engine: Path, model: Path, output: Path):
    output.mkdir(parents=True, exist_ok=False)
    config = output / 'gtp.cfg'
    config.write_text(
        'rules = chinese\nnumSearchThreads = 1\nmaxVisits = 8\n'
        'allowResignation = true\nresignThreshold = -0.8\nresignConsecTurns = 3\n'
        # Two played moves on 9x9, including consecutive moves by the same side.
        'resignMinMovesPerBoardArea = 0.025\nresignMinScoreDifference = 0\n'
        'playoutDoublingAdvantage = 0\nchosenMoveTemperature = 0\n'
        'chosenMoveTemperatureEarly = 0\nnnRandomize = false\n'
        'nnRandSeed = resignation\nsearchRandSeed = resignation\n'
        'reportAnalysisWinratesAs = WHITE\nanalysisPVLen = 8\n'
        'nnCacheSizePowerOfTwo = 16\nlogToStderr = true\n'
        'logAllGTPCommunication = false\nlogSearchInfo = false\nogsChatToStderr = true\n',
        encoding='utf-8')
    identity = {'engineSha256': file_sha256(engine), 'modelSha256': file_sha256(model),
                'configSha256': file_sha256(config)}
    results = []
    with ((output / 'gtp.log').open('x', encoding='utf-8', newline='\n') as transcript,
          (output / 'stderr.log').open('x', encoding='utf-8', newline='\n') as stderr):
        probe = Probe(engine, model, config, 'B', False, transcript=transcript, stderr_log=stderr)
        try:
            version = probe.command('version')
            probe.command('boardsize 9')
            for player in ('B', 'W'):
                for name, check in CASES:
                    case = ResignationCase(probe, player, name)
                    case.setup()
                    check(case)
                    results.append({'player': player, 'case': name, 'searches': case.searches})
            for name, as_moves in [('handicap-setup-color-switch', False), ('handicap-moves-color-switch', True)]:
                case = ResignationCase(probe, 'W', name)
                check_handicap_after_color_switch(case, handicap_as_moves=as_moves)
                results.append({'player': 'W', 'case': name, 'searches': case.searches})
        finally:
            clean_exit = probe.close()
        assert clean_exit, f'KataGo did not exit cleanly: {probe.process.returncode}'
    # Preserve logs on failure, and publish PASS only after all cases and shutdown.
    (output / 'result.json').write_text(json.dumps(
        {'status': 'PASS', 'version': version, **identity, 'cases': results}, indent=2) + '\n',
        encoding='utf-8')
    return len(results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    count = run(args.engine, args.model, args.output)
    print(f'GTP resignation history: PASS ({count} color/case combinations)')
