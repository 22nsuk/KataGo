"""
This is a simple python program that demonstrates how to run KataGo's
analysis engine as a subprocess and send it a query. It queries the
result of playing the 4-4 point on an empty board and prints out
the json response.

Use the client as a context manager to finish pending queries and reap the
engine. Diagnostics go directly to the process's stderr in the engine's
original encoding. Board displays and query results go to stdout.
An interrupted query terminates the engine's Windows job or POSIX process
group. POSIX launch scripts should keep the engine in their process group.
"""

import argparse
import io
import json
import os
import signal
import subprocess
import time
import sgfmill
import sgfmill.boards
import sgfmill.ascii_boards
from typing import Tuple, List, Optional, Union, Literal, Any, Dict

if os.name == "nt":
    import _winapi
    import ctypes
    from ctypes import wintypes
    from contextlib import contextmanager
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
        self._closed = False
        command = [katago_path, "analysis", "-config", config_path, "-model", model_path, *additional_args]
        # Keep stdin unbuffered so cancellation never flushes a partial query.
        pipes = dict(stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
        if os.name == "nt":
            self._job = _WindowsJob()
            try:
                self.katago = self._job.launch(command, **pipes)
            except BaseException:
                self._job.close()
                raise
        else:
            self.katago = subprocess.Popen(command, start_new_session=True, **pipes)

        try:
            if os.name == "nt":
                self.katago.stdin = _WindowsPipe(self.katago.stdin)
                self.katago.stdout = _WindowsPipe(self.katago.stdout)
            self.katago.stdout = io.BufferedReader(self.katago.stdout)
        except BaseException:
            self._abort()
            raise

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        if isinstance(exc, KeyboardInterrupt):
            self._abort()
        else:
            self.close()

    def _abort(self):
        if self._closed:
            return
        try:
            # The launcher may already have exited while its engine is still running.
            with self.katago:
                if os.name == "nt":
                    self._job.terminate()
                else:
                    try:
                        os.killpg(self.katago.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass  # All members already exited.
        finally:
            self._release_group()

    def _release_group(self):
        self._closed = True
        if os.name == "nt":
            self._job.close()

    def _exit_status(self):
        if os.name == "nt" or self.katago.returncode is not None:
            return self.katago.poll()
        # Reaping a POSIX launcher releases its PID for reuse once its group is
        # empty. Reserve that ID until close/abort is done using it as the PGID.
        if hasattr(os, "waitid") and hasattr(os, "WNOWAIT"):
            try:
                info = os.waitid(os.P_PID, self.katago.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
            except ChildProcessError:
                return None
            if info is not None:
                return info.si_status if info.si_code == os.CLD_EXITED else -info.si_status
        return None

    def close(self):
        """Finish pending analyses and release the process and its pipes."""
        if self._closed:
            return
        try:
            self.katago.stdin.close()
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
            self._abort()
            raise
        finally:
            self.katago.stdout.close()
            self._release_group()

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
            while True:
                line = self.katago.stdout.readline()
                if not line:
                    raise RuntimeError(f"KataGo closed stdout before returning a response (exit status: {self._exit_status()})")
                text = line.decode().strip()
                if text:
                    return json.loads(text)
        except KeyboardInterrupt:
            # A partial request or unread response cannot be reused safely.
            self._abort()
            raise

if os.name == "nt":
    _kernel = ctypes.WinDLL("kernel32", use_last_error=True)


    def _function(name, result, *arguments):
        fn = getattr(_kernel, name)
        fn.restype = result
        fn.argtypes = arguments
        return fn


    class _ThreadEntry(ctypes.Structure):
        # THREADENTRY32 from tlhelp32.h
        _fields_ = [
            ("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD),
            ("th32ThreadID", wintypes.DWORD), ("th32OwnerProcessID", wintypes.DWORD),
            ("tpBasePri", wintypes.LONG), ("tpDeltaPri", wintypes.LONG), ("dwFlags", wintypes.DWORD),
        ]


    _create_job = _function("CreateJobObjectW", wintypes.HANDLE, wintypes.LPVOID, wintypes.LPCWSTR)
    _assign_job = _function("AssignProcessToJobObject", wintypes.BOOL, wintypes.HANDLE, wintypes.HANDLE)
    _terminate_job = _function("TerminateJobObject", wintypes.BOOL, wintypes.HANDLE, wintypes.UINT)
    _snapshot = _function("CreateToolhelp32Snapshot", wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD)
    _first_thread = _function("Thread32First", wintypes.BOOL, wintypes.HANDLE, ctypes.POINTER(_ThreadEntry))
    _next_thread = _function("Thread32Next", wintypes.BOOL, wintypes.HANDLE, ctypes.POINTER(_ThreadEntry))
    _open_thread = _function("OpenThread", wintypes.HANDLE, wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    _resume_thread = _function("ResumeThread", wintypes.DWORD, wintypes.HANDLE)


    @contextmanager
    def _owned_handle(handle):
        if not handle or handle == wintypes.HANDLE(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            yield handle
        finally:
            _winapi.CloseHandle(handle)


    def _resume_primary_thread(pid):
        # Popen closes the primary thread handle returned by CreateProcess. The
        # suspended process has not run any user code and has its initial thread.
        with _owned_handle(_snapshot(0x4, 0)) as snapshot:  # TH32CS_SNAPTHREAD
            entry = _ThreadEntry()
            entry.dwSize = ctypes.sizeof(entry)
            primary_id = None
            found = _first_thread(snapshot, ctypes.byref(entry))
            while found:
                if entry.th32OwnerProcessID == pid:
                    if primary_id is not None:
                        raise OSError("Cannot identify the primary thread of the suspended engine launcher")
                    primary_id = entry.th32ThreadID
                entry.dwSize = ctypes.sizeof(entry)
                found = _next_thread(snapshot, ctypes.byref(entry))
            if ctypes.get_last_error() != 18:  # ERROR_NO_MORE_FILES
                raise ctypes.WinError(ctypes.get_last_error())
        if primary_id is None:
            raise OSError("Suspended engine launcher has no primary thread")
        with _owned_handle(_open_thread(0x2, False, primary_id)) as thread:  # THREAD_SUSPEND_RESUME
            if _resume_thread(thread) == 0xFFFFFFFF:
                raise ctypes.WinError(ctypes.get_last_error())


    class _WindowsJob:
        def __init__(self):
            handle = _create_job(None, None)
            if not handle:
                raise ctypes.WinError(ctypes.get_last_error())
            self._handle = subprocess.Handle(handle)

        def launch(self, command, **options):
            # Assign before the launcher can create a child, even if it exits immediately.
            process = subprocess.Popen(command, creationflags=0x4, **options)  # CREATE_SUSPENDED
            try:
                if not _assign_job(self._handle, process._handle):
                    raise ctypes.WinError(ctypes.get_last_error())
                _resume_primary_thread(process.pid)
                return process
            except BaseException:
                with process:
                    process.kill()
                    self.terminate()
                raise

        def terminate(self):
            if not _terminate_job(self._handle, 1):
                raise ctypes.WinError(ctypes.get_last_error())

        def close(self):
            self._handle.Close()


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
