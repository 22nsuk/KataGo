"""
This is a simple python program that demonstrates how to run KataGo's
analysis engine as a subprocess and send it a query. It queries the
result of playing the 4-4 point on an empty board and prints out
the json response.

Use contextlib.closing so the engine is also cleaned up if a query or its
caller raises. Closing waits for queued analyses and the engine to finish.
Interrupting close can discard diagnostics still waiting for a stdout pipe.
"""

import argparse
from contextlib import ExitStack, closing
import errno
import io
import json
import os
import stat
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

def _print_diagnostic(data, output):
    line = "KataGo:  " + data.decode(errors="replace")
    try:
        print(line, end="", file=output)
    except UnicodeEncodeError:
        # Redirected stdout may not support every diagnostic character.
        encoding = getattr(output, "encoding", None) or "ascii"
        print(line.encode(encoding, "backslashreplace").decode(encoding), end="", file=output)


def _pipe_relay(output):
    if type(output) is not io.TextIOWrapper or output.closed:
        return None
    # A custom wrapper may transform bytes before they reach its descriptor.
    buffer = output.buffer
    raw = buffer.raw if type(buffer) is io.BufferedWriter else buffer
    if type(raw) is not io.FileIO:
        return None
    try:
        if not stat.S_ISFIFO(os.fstat(output.fileno()).st_mode):
            return None
    except (OSError, ValueError):
        return None
    # A thread blocked in the receiver's pipe cannot be cancelled portably.
    # Only the relay writes that pipe; killing it releases our writer.
    copy_bytes = (
        "import sys\n"
        "while chunk := sys.stdin.buffer.read1(65536):\n"
        "    sys.stdout.buffer.write(chunk)\n"
        "    sys.stdout.buffer.flush()\n"
    )
    # A Windows venv launcher would outlive or orphan the actual writer.
    executable = sys._base_executable if sys.platform == "win32" else sys.executable
    return subprocess.Popen(
        [executable, "-I", "-S", "-c", copy_bytes],
        stdin=subprocess.PIPE, stdout=output, stderr=subprocess.DEVNULL,
        encoding=output.encoding, errors=output.errors, bufsize=1,
        start_new_session=os.name == "posix",
        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0,
    )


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
        self._cancel_pipe_output = Event()
        self._relay_start_error = None
        self.stderrthread = Thread(target=self._forward_stderr)
        self._relay = None
        self.stderrthread.start()

    def _forward_stderr(self):
        destination = None
        try:
            with ExitStack() as writers:
                for data in self.katago.stderr:
                    output = sys.stdout
                    if output is not destination:
                        writers.close()
                        destination = output
                        try:
                            self._relay = _pipe_relay(output)
                        except OSError as error:
                            # Surface launch failures from close() after freeing
                            # the engine to finish, even if it has more logs.
                            self._relay_start_error = error
                            _drain(self.katago.stderr)
                            return
                        if self._relay is not None:
                            # Close stdin and reap the writer before switching outputs.
                            writers.callback(self._relay.communicate)
                            if self._cancel_pipe_output.is_set():
                                self._relay.kill()
                    try:
                        _print_diagnostic(data, self._relay.stdin if self._relay is not None else output)
                    except (OSError, ValueError):
                        # The destination closed; let the engine finish writing.
                        _drain(self.katago.stderr)
                        break
        finally:
            self._stderr_done.set()

    def _cancel_pipe_write(self):
        self._cancel_pipe_output.set()
        relay = self._relay
        if relay is not None:
            relay.kill()

    def _join_stderr(self):
        interrupt = None
        # An interrupted join can mark a running thread stopped on CPython.
        # Wait for the reader's own completion signal first. Windows needs a
        # bounded lock wait to dispatch Ctrl+C on the main thread.
        timeout = 0.1 if os.name == "nt" else None
        while True:
            try:
                if self._stderr_done.wait(timeout):
                    self.stderrthread.join()
                    break
            except KeyboardInterrupt as error:
                interrupt = error
                self._cancel_pipe_write()
        if interrupt is not None:
            raise interrupt
        if self._relay_start_error is not None:
            raise self._relay_start_error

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
            self._cancel_pipe_write()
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
