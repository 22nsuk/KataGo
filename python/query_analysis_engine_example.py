"""
This is a simple python program that demonstrates how to run KataGo's
analysis engine as a subprocess and send it a query. It queries the
result of playing the 4-4 point on an empty board and prints out
the json response.

Use contextlib.closing so the engine is also cleaned up if a query or its
caller raises. Closing waits for queued analyses and the engine to finish.
"""

import argparse
from contextlib import closing
import errno
import json
import subprocess
import sys
from threading import Event, Thread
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

def _print_diagnostic(data):
    line = "KataGo:  " + data.decode(errors="replace")
    try:
        print(line, end="")
    except UnicodeEncodeError as error:
        # Redirected stdout may not support every diagnostic character.
        print(line.encode(error.encoding, "backslashreplace").decode(error.encoding), end="")


def _drain(stream):
    while stream.read(65536):
        pass


class KataGo:

    def __init__(self, katago_path: str, config_path: str, model_path: str, additional_args: List[str] = []):
        self.query_counter = 0
        katago = subprocess.Popen(
            [katago_path, "analysis", "-config", config_path, "-model", model_path, *additional_args],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        self.katago = katago
        self._stderr_done = Event()
        self.stderrthread = Thread(target=self._forward_stderr)
        self.stderrthread.start()

    def _forward_stderr(self):
        try:
            for data in self.katago.stderr:
                try:
                    _print_diagnostic(data)
                except (OSError, ValueError):
                    # Even if the output destination closes, the engine must
                    # still be able to write its remaining diagnostics.
                    _drain(self.katago.stderr)
                    break
        finally:
            self._stderr_done.set()

    def _join_stderr(self):
        interrupt = None
        while True:
            try:
                if interrupt is not None:
                    # An interrupted join can mark a still-running thread as
                    # stopped on CPython. Wait for the reader itself to finish.
                    self._stderr_done.wait()
                self.stderrthread.join()
                break
            except KeyboardInterrupt as error:
                interrupt = error
        if interrupt is not None:
            raise interrupt

    def close(self):
        """Finish pending analyses and release the process, reader, and pipes."""
        try:
            try:
                self.katago.stdin.close()
            except BrokenPipeError:
                pass  # The engine may already have exited after a failed query.
            except OSError as error:
                # Windows also reports EINVAL when flushing a closed child pipe.
                if sys.platform != "win32" or error.errno != errno.EINVAL:
                    raise
            # EOF lets the engine finish queued analyses. Drain their remaining
            # output so a full pipe cannot prevent it from exiting.
            if not self.katago.stdout.closed:
                _drain(self.katago.stdout)
            self.katago.wait()
        except BaseException:
            # A failed or interrupted drain must not leave the engine blocked
            # on its output while we join the stderr reader.
            self.katago.kill()
            self.katago.wait()
            raise
        finally:
            try:
                self._join_stderr()
            finally:
                self.katago.stdout.close()
                self.katago.stderr.close()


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
    print(args)

    with closing(KataGo(args["katago_path"], args["config_path"], args["model_path"])) as katago:
        board = sgfmill.boards.Board(19)
        komi = 6.5
        moves = [("b",(3,3))]

        displayboard = board.copy()
        for color, move in moves:
            if move != "pass":
                row,col = move
                displayboard.play(row,col,color)
        print(sgfmill.ascii_boards.render_board(displayboard))

        print("Query result: ")
        print(katago.query(board, moves, komi))
