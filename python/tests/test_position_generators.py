import io
import json
import random
from unittest.mock import Mock

import genclumpyposes
import genrandomposes
from katago.game.board import Board


def read_position(output):
    record = json.loads(output.getvalue())
    assert (record["xSize"], record["ySize"]) == (19, 19)
    rows = record["board"].split("/")
    assert rows.pop() == ""
    assert len(rows) == 19
    assert all(len(row) == 19 and set(row) <= {".", "X", "O"} for row in rows)
    assert record["initialTurnNumber"] == sum(row.count("X") + row.count("O") for row in rows)
    return record, rows


def test_random_position_matches_engine_query(monkeypatch):
    monkeypatch.setattr(genrandomposes, "random", random.Random(13))
    engine = Mock()
    engine.query_raw.return_value = {"rootInfo": {"winrate": 0.5, "scoreLead": 0.0}}
    output = io.StringIO()
    assert genrandomposes.maybe_generate_one_pos(engine, 0, output)

    record, rows = read_position(output)
    query, = engine.query_raw.call_args.args
    assert (query["boardXSize"], query["boardYSize"]) == (record["xSize"], record["ySize"])
    assert query["initialPlayer"] == record["nextPla"]
    stones = {
        ("B" if cell == "X" else "W", column + str(rank))
        for rank, row in enumerate(reversed(rows), start=1)
        for column, cell in zip("ABCDEFGHJKLMNOPQRST", row)
        if cell != "."
    }
    assert stones
    assert set(query["initialStones"]) == stones


def test_random_query_uses_board_height_for_ranks():
    board = Board((10, 5))
    board.play(Board.BLACK, board.loc(0, 0))
    board.play(Board.WHITE, board.loc(8, 4))
    engine = Mock()
    engine.query_raw.return_value = {"rootInfo": {"winrate": 0.5, "scoreLead": 0.0}}
    assert genrandomposes.is_fair_enough_pos(board, engine, Board.WHITE, 0)
    engine.print_line.assert_called_once_with(0.5, 0.0)

    query, = engine.query_raw.call_args.args
    assert (query["boardXSize"], query["boardYSize"]) == (10, 5)
    assert set(query["initialStones"]) == {("B", "A5"), ("W", "J1")}


def test_clumpy_position_writes_training_record(monkeypatch):
    monkeypatch.setattr(genclumpyposes, "random", random.Random(13))
    output = io.StringIO()
    assert genclumpyposes.maybe_generate_one_pos(
        output, training_weight=0.75, max_lopsidedness=361, soft_filter_large_group_scale=361
    )
    record, _ = read_position(output)
    assert record["trainingWeight"] == 0.75
