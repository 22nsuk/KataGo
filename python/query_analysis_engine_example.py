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
import json
import os
import subprocess
import time
import sgfmill
import sgfmill.boards
import sgfmill.ascii_boards
from typing import Tuple, List, Optional, Union, Literal, Any, Dict

if os.name == "nt":
    import _winapi
    import msvcrt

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

        if os.name == "nt":
            # A buffered flush on close can block the main thread during atexit.
            # Submit each query before waiting for its response.
            self.katago.stdin = self.katago.stdin.detach()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        if isinstance(exc, KeyboardInterrupt):
            self.katago.kill()
        self.close()

    def _drain_stdout(self):
        stdout = self.katago.stdout
        if stdout.closed:
            return
        if os.name == "nt":
            # Windows synchronous pipe reads can defer Python interrupts until
            # EOF. Peek at the OS pipe so each read can finish immediately,
            # even when Python can no longer start threads during atexit.
            handle = msvcrt.get_osfhandle(stdout.fileno())
            while True:
                try:
                    available, _ = _winapi.PeekNamedPipe(handle, 0)
                except BrokenPipeError:
                    return  # Any bytes prefetched by stdout are already drained.
                if available:
                    stdout.read(min(available, 65536))
                else:
                    time.sleep(0.01)
        else:
            while stdout.read(65536):
                pass

    def close(self):
        """Finish pending analyses and release the process and its pipes."""
        try:
            try:
                self.katago.stdin.close()
            except BrokenPipeError:
                pass  # The engine may already have exited after a failed query.
            # stdin EOF lets the engine finish queued analyses. Drain stdout
            # without retaining the remaining responses in memory.
            self._drain_stdout()
            # stdout can reach EOF while the engine is still running.
            # Windows also needs a bounded wait for the process itself.
            timeout = 0.1 if os.name == "nt" else None
            while self.katago.returncode is None:
                try:
                    self.katago.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    pass
        except BaseException:
            self.katago.kill()
            self.katago.wait()
            raise
        finally:
            self.katago.stdout.close()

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
        request = memoryview((json.dumps(query) + "\n").encode())
        while request:
            written = self.katago.stdin.write(request)
            if not written:
                raise BrokenPipeError("KataGo stdin accepted no query bytes")
            request = request[written:]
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
