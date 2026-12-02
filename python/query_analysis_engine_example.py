"""
This is a simple python program that demonstrates how to run KataGo's
analysis engine as a subprocess and send it a query. It queries the
result of playing the 4-4 point on an empty board and prints out
the json response.

Use contextlib.closing so the engine is also cleaned up if a query or its
caller raises. Closing waits for queued analyses and the engine to finish.
Print results after close, or use print_line() for output interleaved with live
diagnostics. Interrupting close can discard output waiting for a pipe or socket.
"""

import argparse
from contextlib import closing
import errno
import io
import json
import os
import socket
import stat
import subprocess
import sys
from threading import Event, Lock, Thread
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
    if type(raw) not in (io.FileIO, socket.SocketIO):
        return None
    try:
        mode = os.fstat(output.fileno()).st_mode
        if not (stat.S_ISFIFO(mode) or stat.S_ISSOCK(mode)):
            return None
    except (OSError, ValueError):
        return None
    # A thread blocked in the receiver's pipe cannot be cancelled portably.
    # The client sends complete lines through one relay for this destination.
    # Stay in the POSIX job's group for SIGTERM; the client handles Ctrl+C.
    copy_bytes = (
        "import signal, sys\n"
        "signal.signal(signal.SIGINT, signal.SIG_IGN)\n"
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
        self._destination = None
        self._output_lock = Lock()
        self.stderrthread.start()

    def _finish_output(self):
        if self._relay is not None:
            self._relay.communicate()
            self._relay = None
        self._destination = None

    def _output_stream(self):
        # Called under _output_lock. Finish the previous stream before following
        # a redirection, so buffered lines are delivered in order.
        destination = sys.stdout
        if self._destination is not destination:
            self._finish_output()
            self._relay = _pipe_relay(destination)
            self._destination = destination
            if self._relay is not None and self._cancel_pipe_output.is_set():
                self._relay.kill()
        return self._relay.stdin if self._relay is not None else destination

    def print_line(self, *values):
        """Write a caller's line to stdout alongside this client's diagnostics."""
        try:
            with self._output_lock:
                if sys.stdout is not self._destination:
                    self._finish_output()
                stream = self._relay.stdin if self._relay is not None else sys.stdout
                print(*values, file=stream, flush=True)
        except KeyboardInterrupt:
            self._cancel_pipe_write()
            raise

    def _forward_stderr(self):
        try:
            for data in self.katago.stderr:
                with self._output_lock:
                    try:
                        output = self._output_stream()
                    except OSError as error:
                        self._relay_start_error = error
                        break
                    try:
                        _print_diagnostic(data, output)
                    except (OSError, ValueError):
                        break
            else:
                return
            # Output failed; keep reading so the engine can finish.
            _drain(self.katago.stderr)
        finally:
            try:
                with self._output_lock:
                    self._finish_output()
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
    print(args, flush=True)

    with closing(KataGo(args["katago_path"], args["config_path"], args["model_path"])) as katago:
        board = sgfmill.boards.Board(19)
        komi = 6.5
        moves = [("b",(3,3))]

        displayboard = board.copy()
        for color, move in moves:
            if move != "pass":
                row,col = move
                displayboard.play(row,col,color)
        katago.print_line(sgfmill.ascii_boards.render_board(displayboard))
        result = katago.query(board, moves, komi)

    print("Query result: ")
    print(result)
