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
import io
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

    _PIPE_NOWAIT = 1

Color = Union[Literal["b"],Literal["w"]]
Move = Union[None,Literal["pass"],Tuple[int,int]]

def sgfmill_to_str(move: Move) -> str:
    if move is None:
        return "pass"
    if move == "pass":
        return "pass"
    (y,x) = move
    return "ABCDEFGHJKLMNOPQRSTUVWXYZ"[x] + str(y+1)

class _WindowsPipe(io.FileIO):
    """Let Python handle pending interrupts while waiting for pipe capacity."""

    def __init__(self, pipe):
        # FileIO owns the duplicate. Popen gave us a fresh, unused stream.
        super().__init__(os.dup(pipe.fileno()), pipe.mode)
        if self.writable():
            # PIPE_NOWAIT on the parent's write handle only.
            _winapi.SetNamedPipeHandleState(msvcrt.get_osfhandle(self.fileno()), _PIPE_NOWAIT, None, None)
        pipe.close()

    def readinto(self, buffer):
        handle = msvcrt.get_osfhandle(self.fileno())
        while buffer:
            try:
                available, _ = _winapi.PeekNamedPipe(handle, 0)
            except BrokenPipeError:
                break
            if available:
                return super().readinto(memoryview(buffer)[:available])
            time.sleep(0.001)
        return 0

    def write(self, data):
        handle = msvcrt.get_osfhandle(self.fileno())
        # A full byte pipe accepts zero bytes in NOWAIT mode. A closed pipe
        # raises. Small chunks let writes progress as the reader makes room.
        remaining = memoryview(data).cast("B")
        size = len(remaining)
        while remaining:
            written, _ = _winapi.WriteFile(handle, remaining[:4096], False)
            if written:
                remaining = remaining[written:]
            else:
                time.sleep(0.001)
        return size


class KataGo:

    def __init__(self, katago_path: str, config_path: str, model_path: str, additional_args: List[str] = []):
        self.query_counter = 0
        self.katago = subprocess.Popen(
            [katago_path, "analysis", "-config", config_path, "-model", model_path, *additional_args],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            # Inherit Python's SIGPIPE disposition so a disconnected diagnostic
            # reader does not kill an engine that can still return its response.
            restore_signals=False,
        )

        if os.name == "nt":
            try:
                self.katago.stdin = _WindowsPipe(self.katago.stdin)
                self.katago.stdout = io.BufferedReader(_WindowsPipe(self.katago.stdout))
            except BaseException:
                with self.katago:
                    self.katago.kill()
                raise

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        if isinstance(exc, KeyboardInterrupt):
            self._abort()
        else:
            self.close()

    def _abort(self):
        self.katago.kill()
        self.close()

    def close(self):
        """Finish pending analyses and release the process and its pipes."""
        try:
            try:
                self.katago.stdin.close()
            except BrokenPipeError:
                pass  # The engine may already have exited after a failed query.
            # stdin EOF lets the engine finish queued analyses. Drain stdout
            # without retaining the remaining responses in memory.
            if not self.katago.stdout.closed:
                while self.katago.stdout.read(65536):
                    pass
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
        try:
            while request:
                written = self.katago.stdin.write(request)
                if not written:
                    raise BrokenPipeError("KataGo stdin accepted no query bytes")
                request = request[written:]
            self.katago.stdin.flush()

            while True:
                line = self.katago.stdout.readline()
                if not line:
                    raise RuntimeError(f"KataGo closed stdout before returning a response (exit status: {self.katago.poll()})")
                text = line.decode().strip()
                if text:
                    return json.loads(text)
        except KeyboardInterrupt:
            # A partial request or unread response cannot be reused safely.
            self._abort()
            raise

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
