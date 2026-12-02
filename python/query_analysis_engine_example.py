"""
This is a simple python program that demonstrates how to run KataGo's
analysis engine as a subprocess and send it a query. It queries the
result of playing the 4-4 point on an empty board and prints out
the json response.

Use the client as a context manager to finish pending queries and reap the
engine. Diagnostics go directly to the process's stderr in the engine's
original encoding. Board displays and query results go to stdout.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import ExitStack
import errno
import json
import os
import subprocess
import sys
from threading import current_thread, main_thread
import sgfmill
import sgfmill.boards
import sgfmill.ascii_boards
from typing import Tuple, List, Optional, Union, Literal, Any, Dict

Color = Union[Literal["b"],Literal["w"]]
Move = Union[None,Literal["pass"],Tuple[int,int]]

def sgfmill_to_str(move: Move) -> str:
    if move is None:
        return "pass"
    if move == "pass":
        return "pass"
    (y,x) = move
    return "ABCDEFGHJKLMNOPQRSTUVWXYZ"[x] + str(y+1)

class KataGo:

    def __init__(self, katago_path: str, config_path: str, model_path: str, additional_args: List[str] = []):
        self.query_counter = 0
        self.katago = subprocess.Popen(
            [katago_path, "analysis", "-config", config_path, "-model", model_path, *additional_args],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        if isinstance(exc, KeyboardInterrupt):
            self.katago.kill()
        self.close()

    def _finish(self):
        try:
            self.katago.stdin.close()
        except BrokenPipeError:
            pass  # The engine may already have exited after a failed query.
        except OSError as error:
            # Windows also reports EINVAL when flushing a closed child pipe.
            if sys.platform != "win32" or error.errno != errno.EINVAL:
                raise
        # stdin EOF lets the engine finish queued analyses. Drain stdout
        # without retaining the remaining responses in memory.
        if not self.katago.stdout.closed:
            while self.katago.stdout.read(65536):
                pass
        self.katago.wait()

    def close(self):
        """Finish pending analyses and release the process and its pipes."""
        if self.katago.stdin.closed and self.katago.stdout.closed and self.katago.returncode is not None:
            return
        with ExitStack() as cleanup:
            cleanup.callback(self.katago.stdout.close)
            try:
                # Only the Windows main thread needs a timed wait to deliver
                # Ctrl+C while pipe I/O is blocked.
                if os.name == "nt" and current_thread() is main_thread():
                    pool = cleanup.enter_context(ThreadPoolExecutor(max_workers=1))
                    try:
                        finished = pool.submit(self._finish)
                    except RuntimeError:
                        # Shutdown can prevent starting a worker (e.g. atexit).
                        # The caller can still send EOF and drain the engine.
                        pass
                    else:
                        while not wait([finished], timeout=0.1).done:
                            pass
                        finished.result()
                        return
                self._finish()
            except BaseException:
                # Unblock any pending read before the executor joins its worker.
                self.katago.kill()
                self.katago.wait()
                raise

    def query(self, initial_board: sgfmill.boards.Board, moves: List[Tuple[Color,Move]], komi: float, max_visits=None):
        query = {}

        query["id"] = str(self.query_counter)
        self.query_counter += 1

        query["moves"] = [(color,sgfmill_to_str(move)) for color, move in moves]
        query["initialStones"] = []
        for y in range(initial_board.side):
            for x in range(initial_board.side):
                color = initial_board.get(y,x)
                if color:
                    query["initialStones"].append((color,sgfmill_to_str((y,x))))
        query["rules"] = "Chinese"
        query["komi"] = komi
        query["boardXSize"] = initial_board.side
        query["boardYSize"] = initial_board.side
        query["includePolicy"] = True
        if max_visits is not None:
            query["maxVisits"] = max_visits
        return self.query_raw(query)

    def query_raw(self, query: Dict[str,Any]):
        self.katago.stdin.write((json.dumps(query) + "\n").encode())
        self.katago.stdin.flush()

        # print(json.dumps(query))

        line = ""
        while line == "":
            line = self.katago.stdout.readline()
            if not line:
                raise RuntimeError(f"KataGo closed stdout before returning a response (exit status: {self.katago.poll()})")
            line = line.decode().strip()
            # print("Got: " + line)
        response = json.loads(line)

        # print(response)
        return response

if __name__ == "__main__":
    description = """
    Example script showing how to run KataGo analysis engine and query it from python.
    """
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "-katago-path",
        help="Path to katago executable",
        required=True,
    )
    parser.add_argument(
        "-config-path",
        help="Path to KataGo analysis config (e.g. cpp/configs/analysis_example.cfg in KataGo repo)",
        required=True,
    )
    parser.add_argument(
        "-model-path",
        help="Path to neural network .bin.gz file",
        required=True,
    )
    args = vars(parser.parse_args())
    print(args, flush=True)

    with KataGo(args["katago_path"], args["config_path"], args["model_path"]) as katago:
        board = sgfmill.boards.Board(19)
        komi = 6.5
        moves = [("b",(3,3))]

        displayboard = board.copy()
        for color, move in moves:
            if move != "pass":
                row,col = move
                displayboard.play(row,col,color)
        print(sgfmill.ascii_boards.render_board(displayboard), flush=True)
        result = katago.query(board, moves, komi)

    print("Query result: ")
    print(result)
