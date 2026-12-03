"""
This is a simple python program that demonstrates how to run KataGo's
analysis engine as a subprocess and send it a query. It queries the
result of playing the 4-4 point on an empty board and prints out
the json response.

Use the client as a context manager to finish pending queries and reap the
engine. Diagnostics go to the process's stderr in the engine's
original encoding. Board displays and query results go to stdout.
By default, an interrupted query terminates the engine's Windows job or POSIX
process group. On POSIX a guard stops that group if the client process dies.
Launch scripts should keep the engine in their process group. Job termination,
interrupt, suspend and resume signals reach the engine with the client. A forked
Python worker that needs an engine should open its own client.

A terminal read from the default isolated POSIX group fails with EIO. For a
launcher that prompts on /dev/tty, pass share_terminal=True (or -share-terminal
on the command line) to join the caller's terminal job.
Cancellation stops the directly launched process. Have the launcher exec the
engine after prompting. In shared mode, abrupt owner death closes the protocol
pipes and cleanup of any surviving process is up to the terminal job.
"""

import argparse
import io
import json
import os
import signal
import stat
import subprocess
import sys
import time
from contextlib import ExitStack, contextmanager


def _observe_job(control, group, job_signals):
    import select
    import socket

    # One event stream for signals delivered to the shell job and SIGCHLD
    # notifications of the relay's actual stop/continue transitions.
    events, notify = socket.socketpair()
    notify.setblocking(False)
    signal.set_wakeup_fd(notify.fileno())
    for signum in job_signals | {signal.SIGCHLD}:
        signal.signal(signum, lambda *_: None)
    relay = os.fork()
    if relay == 0:
        events.close()
        # The kernel applies the default SIGTSTP disposition, including the
        # orphaned-job exception. SIGSTOP is always observable by our parent.
        signal.pthread_sigmask(signal.SIG_UNBLOCK, job_signals | {signal.SIGTSTP})
        control.recv(1)  # EOF when the guard is finished.
        os._exit(0)

    try:
        # Parenting the relay from another group in the shell's session would
        # change whether its job is orphaned. Leave the session before launch.
        os.setsid()
        signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGCHLD})
        control.sendall(b"R")
        poller = select.poll()
        poller.register(control, select.POLLIN)
        poller.register(events, select.POLLIN)
        stopped = False
        while control.fileno() not in dict(poller.poll()):
            signals = events.recv(4096)
            # CONT may reach this queue before SIGCHLD. Read the current
            # child state before deciding whether to forward a resume.
            while True:
                child, status = os.waitpid(relay, os.WNOHANG | os.WUNTRACED | os.WCONTINUED)
                if not child:
                    break
                if os.WIFEXITED(status) or os.WIFSIGNALED(status):
                    relay = None
                    return
                stopped = os.WIFSTOPPED(status)
                if stopped:
                    signum = os.WSTOPSIG(status)
                    os.killpg(group, signum)
                    if signum == signal.SIGSTOP:
                        # Only the guard must run to handle owner death.
                        os.kill(group, signal.SIGCONT)
            for signum in signals:
                if signum in job_signals and (signum != signal.SIGCONT or not stopped):
                    os.killpg(group, signum)
    finally:
        if relay is not None:
            try:
                os.kill(relay, signal.SIGKILL)  # It may still be stopped.
            except ProcessLookupError:
                pass
            os.waitpid(relay, 0)


def _forward_posix_diagnostics(source, finish):
    import array
    import fcntl
    import select
    import termios

    deliver = True

    def forward(size):
        nonlocal deliver
        data = os.read(source, size)
        pending = memoryview(data)
        while deliver and pending:
            try:
                pending = pending[os.write(2, pending):]
            except BlockingIOError:
                select.select([], [2], [])
            except OSError:
                # Older engines can die of SIGPIPE if we stop reading here.
                deliver = False
        return len(data)

    poller = select.poll()
    poller.register(source, select.POLLIN)
    poller.register(finish, select.POLLIN)
    while finish not in dict(poller.poll()):
        if not forward(65536):
            break
    else:
        # The launcher exited and stdout reached EOF. A detached descendant
        # may retain stderr. Only bytes already queued belong to this flush.
        queued = array.array("i", [0])
        fcntl.ioctl(source, termios.FIONREAD, queued)
        remaining = queued[0]
        while remaining:
            remaining -= forward(min(remaining, 65536))

    # POLLHUP on this pipe means all writers are gone. Drain any last bytes
    # before acknowledging EOF; only a live writer needs a tail forwarder.
    eof = bool(dict(poller.poll(0)).get(source, 0) & select.POLLHUP)
    if eof:
        while forward(65536):
            pass
    try:
        os.write(1, b"F" if eof else b"T")
    except BrokenPipeError:
        return  # Owner died or cancelled; the guard will stop the group.
    os.close(1)
    if not eof:
        # A surviving tail reader only needs its log stream and sink. On early
        # EOF leave finish open until exit so the guard can reap this process.
        os.close(finish)
        while forward(65536):
            pass


def _guard_posix_group(diagnostic_fd):
    """Own the group until the client finishes or its control pipe disappears."""
    import socket

    job_signals = {signal.SIGHUP, signal.SIGINT, signal.SIGQUIT, signal.SIGTERM, signal.SIGCONT}
    blocked = job_signals | {signal.SIGCHLD, signal.SIGTSTP, signal.SIGTTIN}
    signal.pthread_sigmask(signal.SIG_BLOCK, blocked)
    for signum in blocked:
        signal.signal(signum, signal.SIG_DFL)
    control, child_control = socket.socketpair()
    group = os.getpid()
    observer = os.fork()
    if observer == 0:
        control.close()
        os.closerange(0, 3)
        if diagnostic_fd >= 3:
            os.close(diagnostic_fd)
        if child_control.recv(1):
            _observe_job(child_control, group, job_signals)
        os._exit(0)
    child_control.close()
    os.setpgid(0, 0)
    control.sendall(b"G")  # The target group exists before the observer relays signals.
    if not control.recv(1):
        os.waitpid(observer, 0)
        raise RuntimeError("Could not start analysis job observer")

    forwarder = None
    if diagnostic_fd >= 0:
        wake_read, wake_write = os.pipe()
        forwarder = os.fork()
        if forwarder == 0:
            control.close()
            os.close(0)
            os.close(wake_write)
            _forward_posix_diagnostics(diagnostic_fd, wake_read)
            return
        os.close(wake_read)
    release = b""
    try:
        # Until this handshake, the owner still holds the diagnostic writer
        # and cannot launch the engine or request the flush.
        os.write(1, f"{os.getpgrp()}\n".encode())
        if diagnostic_fd >= 0:
            import select
            os.close(1)  # Only the forwarder can acknowledge delivery.
            # Keep a reader until group cancellation so killing the forwarder
            # cannot give an engine writing stderr an intervening SIGPIPE.
            # Its wake pipe also tells us if it exited before the owner flushes.
            poller = select.poll()
            poller.register(0, select.POLLIN)
            poller.register(wake_write, 0)  # Only reader closure interests us.
            if wake_write in dict(poller.poll()):
                os.close(diagnostic_fd)
                os.waitpid(forwarder, 0)
                forwarder = None
            if os.read(0, 1) != b"D":
                return
            os.close(wake_write)
        # Keep watching for owner death even if diagnostic delivery is blocked.
        release = os.read(0, 1)
    finally:
        cancelled = release not in (b"F", b"T")
        try:
            if forwarder is not None and release != b"T":
                if cancelled:
                    try:
                        os.kill(forwarder, signal.SIGKILL)  # The log sink may be blocked.
                    except ProcessLookupError:
                        pass
                os.waitpid(forwarder, 0)
        finally:
            control.close()
            os.waitpid(observer, 0)
            if cancelled:
                # This kills the guard too. Reap its helpers first.
                os.killpg(0, signal.SIGKILL)


def _exec_in_group(pgid, error_fd, command):
    # Report exec failures to the constructor just as Popen normally does.
    os.set_inheritable(error_fd, False)
    try:
        os.setpgid(0, pgid)
        for name in ("SIGPIPE", "SIGXFZ", "SIGXFSZ"):
            if hasattr(signal, name):
                signal.signal(getattr(signal, name), signal.SIG_DFL)
        os.execvp(command[0], command)
    except OSError as error:
        os.write(error_fd, str(error.errno).encode())
        os._exit(127)


def _posix_helper(mode):
    return [sys.executable, "-I", "-S", os.path.abspath(__file__), mode]


# Internal subprocesses need only the standard library.
if __name__ == "__main__" and os.name == "posix":
    if sys.argv[1:2] == ["--guard-posix-group"]:
        _guard_posix_group(int(sys.argv[2]))
        sys.exit(0)
    if sys.argv[1:2] == ["--exec-in-group"]:
        _exec_in_group(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4:])

def _launch_in_windows_job(channel_handle):
    from multiprocessing.connection import PipeConnection

    # Before assignment, owner death closes the only writer to this gate. Once
    # released, this process and every child it starts belong to the owner's job.
    with PipeConnection(channel_handle) as channel:
        try:
            command = channel.recv_bytes().decode("utf-16-le", "surrogatepass")
        except EOFError:
            return
        try:
            engine = subprocess.Popen(command, stdin=0, stdout=1)
        except OSError as error:
            channel.send_bytes(str(-error.winerror).encode("ascii"))
            return
        channel.send_bytes(str(engine.pid).encode("ascii"))
        # Keep this process handle (and PID) alive until the owner opens its own.
        try:
            channel.recv_bytes()
        except EOFError:
            pass


if __name__ == "__main__" and os.name == "nt" and sys.argv[1:2] == ["--launch-in-job"]:
    _launch_in_windows_job(int(sys.argv[2]))
    sys.exit(0)


import sgfmill
import sgfmill.boards
import sgfmill.ascii_boards
from threading import current_thread, main_thread
from typing import Tuple, List, Optional, Union, Literal, Any, Dict

if os.name == "nt":
    import _winapi
    import ctypes
    from ctypes import wintypes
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


if os.name == "posix":
    import fcntl
    from threading import RLock
    from weakref import WeakSet

    # CLOEXEC only closes descriptors on exec. A fork-only worker must also
    # drop the owner's endpoints, including those of a launch in progress.
    _fork_lock = RLock()
    _open_pipes = WeakSet()

    def _detach_in_child():
        try:
            for pipe in list(_open_pipes):
                pipe.close()
        finally:
            _fork_lock.release()

    os.register_at_fork(before=_fork_lock.acquire, after_in_parent=_fork_lock.release,
                        after_in_child=_detach_in_child)


class _PosixPipe(io.FileIO):
    """Unbuffered, process-local endpoint. Always leave stdio fds to the caller."""

    def __init__(self, fd, mode):
        if fd < 3:
            with io.FileIO(fd, mode) as low_fd:
                fd = fcntl.fcntl(low_fd, fcntl.F_DUPFD_CLOEXEC, 3)
        super().__init__(fd, mode)
        _open_pipes.add(self)

    def close(self):
        # Synchronize descriptor release with fork, not reads or process waits.
        with _fork_lock:
            super().close()
            _open_pipes.discard(self)


def _private_pipe(readers, writers):
    with _fork_lock:
        read_fd, write_fd = os.pipe()
        try:
            reader = readers.enter_context(_PosixPipe(read_fd, "rb"))
        except BaseException:
            os.close(write_fd)
            raise
        return reader, writers.enter_context(_PosixPipe(write_fd, "wb"))


def _popen_posix(command, pgid=None, **options):
    # Give Popen the child ends explicitly so its parent ends obey the same
    # fork and stdio rules as the diagnostic and startup-status pipes.
    with ExitStack() as child, ExitStack() as parent:
        options["stdin"], stdin = _private_pipe(child, parent)
        stdout, options["stdout"] = _private_pipe(parent, child)
        if pgid is None:
            process = subprocess.Popen(command, **options)
        else:
            process = _popen_in_group(command, pgid, **options)
        process.stdin, process.stdout = stdin, stdout
        parent.pop_all()
        return process


@contextmanager
def _defer_launch_sigint():
    # Acquire the child and its pipes before handling a pending Ctrl+C.
    handler = signal.getsignal(signal.SIGINT)
    if current_thread() is not main_thread() or not callable(handler):
        yield
        return
    pending = []
    try:
        signal.signal(signal.SIGINT, lambda signum, frame: pending.append((signum, frame)))
        yield
    finally:
        signal.signal(signal.SIGINT, handler)
        for signum, frame in pending:
            handler(signum, frame)


class _PosixGroup:
    def __init__(self, share_terminal):
        self.guard = None
        self.share_terminal = share_terminal
        self.direct_process = None

    def launch(self, command):
        # The guard runs separately from the engine launcher. Its
        # control pipe survives the launcher's exit and closes on owner death.
        with ExitStack() as setup:
            read_fd = -1
            options = {}
            try:
                mode = os.fstat(2).st_mode
            except OSError:
                mode = 0  # stderr was closed before launch
            if stat.S_ISFIFO(mode) or stat.S_ISSOCK(mode):
                diagnostics, options["stderr"] = _private_pipe(setup, setup)
                read_fd = diagnostics.fileno()

            self.forwarding_diagnostics = read_fd >= 0
            if not self.share_terminal or self.forwarding_diagnostics:
                self.guard = _popen_posix(
                    [*_posix_helper("--guard-posix-group"), str(read_fd)],
                    pass_fds=(read_fd,) if read_fd >= 0 else (),
                )
                group = self.guard.stdout.readline()
                if not group:
                    raise RuntimeError("Could not start the analysis process group")
            if self.share_terminal:
                with _defer_launch_sigint():
                    self.direct_process = _popen_posix(command, **options)
                return self.direct_process

            # A private background group can't read the controlling terminal.
            # Let such a read fail with EIO rather than suspending the engine.
            blocked = {signal.SIGTTIN}
            if os.isatty(2):
                blocked.add(signal.SIGTTOU)  # Allow diagnostics even with TOSTOP.
            mask = signal.pthread_sigmask(signal.SIG_BLOCK, blocked)
            setup.callback(signal.pthread_sigmask, signal.SIG_SETMASK, mask)
            return _popen_posix(command, int(group), **options)

    def terminate(self):
        if self.direct_process is not None:
            self.direct_process.kill()
        if self.guard is not None:
            self.guard.stdin.close()

    def flush_diagnostics(self):
        if not self.forwarding_diagnostics:
            return b"F"
        self.guard.stdin.write(b"D")
        # The reader reports whether it finished or must follow a tail writer.
        release = self.guard.stdout.read(1)
        if release not in (b"F", b"T"):
            raise RuntimeError("Analysis diagnostic forwarding stopped unexpectedly")
        return release

    def finish(self):
        if self.guard is not None:
            self.guard.stdin.write(self.flush_diagnostics())

    def close(self):
        if self.direct_process is not None and self.direct_process.returncode is None:
            # Construction may have unwound before the owner acquired Popen.
            with self.direct_process:
                self.direct_process.kill()
        if self.guard is not None:
            with self.guard:
                self.guard.stdin.close()


def _popen_in_group(command, pgid, **options):
    if sys.version_info >= (3, 11):
        return subprocess.Popen(command, process_group=pgid, **options)
    # Older Popen has no process_group option. Do the pre-exec setup in a
    # fresh interpreter, never a Python preexec_fn in a multithreaded parent.
    with ExitStack() as reader:
        with ExitStack() as writer:
            errors, report = _private_pipe(reader, writer)
            fd = report.fileno()
            process = subprocess.Popen(
                [*_posix_helper("--exec-in-group"), str(pgid), str(fd), *command],
                pass_fds=(fd,), **options,
            )
        error = errors.read()
        if error:
            with process:
                number = int(error)
                raise OSError(number, os.strerror(number), command[0])
        return process


class KataGo:

    def __init__(self, katago_path: str, config_path: str, model_path: str, additional_args: List[str] = [],
                 *, share_terminal: bool = False):
        if share_terminal and os.name != "posix":
            raise ValueError("share_terminal requires POSIX terminal job control")
        self.query_counter = 0
        self._owner_pid = os.getpid()
        self._closed = False
        command = [katago_path, "analysis", "-config", config_path, "-model", model_path, *additional_args]
        self._group = _WindowsJob() if os.name == "nt" else _PosixGroup(share_terminal)
        try:
            self.katago = self._group.launch(command)
            if os.name == "nt":
                self.katago.stdin = _WindowsPipe(self.katago.stdin)
                self.katago.stdout = _WindowsPipe(self.katago.stdout)
            self.katago.stdout = io.BufferedReader(self.katago.stdout)
        except BaseException:
            if hasattr(self, "katago"):
                self._abort()
            else:
                self._group.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        if isinstance(exc, KeyboardInterrupt):
            self._abort()
        else:
            self.close()

    def _abort(self):
        if self._closed or self._owner_pid != os.getpid():
            return
        try:
            # The launcher may already have exited while its engine is still running.
            with self.katago:
                self._group.terminate()
                # Keep stdin open until termination so EOF cannot race the kill.
                self.katago.wait()
        finally:
            self._release_group()

    def _release_group(self):
        self._closed = True
        self._group.close()

    def close(self):
        """Finish pending analyses and release the process and its pipes."""
        if self._closed or self._owner_pid != os.getpid():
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
            self._group.finish()
        except BaseException:
            self._abort()
            raise
        else:
            try:
                self.katago.stdout.close()
            finally:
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
                    break
                text = line.decode().strip()
                if text:
                    break
        except BaseException as error:
            try:
                # EPIPE may follow a startup error. Flush queued diagnostics
                # before cancelling the group, without waiting for stdout EOF.
                if isinstance(error, BrokenPipeError) and os.name == "posix":
                    self._group.flush_diagnostics()
            finally:
                # A partial request or unread response cannot be reused safely.
                self._abort()
            raise
        if not line:
            raise RuntimeError(f"KataGo closed stdout before returning a response (exit status: {self.katago.poll()})")
        return json.loads(text)

if os.name == "nt":
    _kernel = ctypes.WinDLL("kernel32", use_last_error=True)


    def _function(name, result, *arguments):
        fn = getattr(_kernel, name)
        fn.restype = result
        fn.argtypes = arguments
        return fn


    class _BasicLimits(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]


    class _ExtendedLimits(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _BasicLimits), ("IoInfo", ctypes.c_uint64 * 6),
            ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]


    _create_job = _function("CreateJobObjectW", wintypes.HANDLE, wintypes.LPVOID, wintypes.LPCWSTR)
    _set_job = _function("SetInformationJobObject", wintypes.BOOL, wintypes.HANDLE, ctypes.c_int,
                         ctypes.POINTER(_ExtendedLimits), wintypes.DWORD)
    _assign_job = _function("AssignProcessToJobObject", wintypes.BOOL, wintypes.HANDLE, wintypes.HANDLE)
    _terminate_job = _function("TerminateJobObject", wintypes.BOOL, wintypes.HANDLE, wintypes.UINT)


    class _WindowsJob:
        def __init__(self):
            handle = _create_job(None, None)
            if not handle:
                raise ctypes.WinError(ctypes.get_last_error())
            self._handle = subprocess.Handle(handle)
            try:
                self._set_kill_on_close(True)
            except BaseException:
                self.close()
                raise

        def _set_kill_on_close(self, enabled):
            limits = _ExtendedLimits()
            if enabled:
                limits.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            if not _set_job(self._handle, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
                raise ctypes.WinError(ctypes.get_last_error())

        def finish(self):
            # A successful graceful close lets detached descendants finish tail
            # work after they have closed both ends of the analysis protocol.
            self._set_kill_on_close(False)

        def launch(self, command):
            from multiprocessing.connection import Pipe

            # Send the target command separately so the bootstrap path never
            # consumes part of CreateProcessW's command-line length limit.
            command_line = subprocess.list2cmdline(command)
            if "\0" in command_line:
                raise ValueError("embedded null character")
            owner, child = Pipe()
            with owner, child:
                handle = child.fileno()
                os.set_handle_inheritable(handle, True)
                startup = subprocess.STARTUPINFO(lpAttributeList={"handle_list": [handle]})
                process = None
                try:
                    with _defer_launch_sigint():
                        process = subprocess.Popen(
                            [sys._base_executable, "-I", "-S", os.path.abspath(__file__),
                             "--launch-in-job", str(handle)], startupinfo=startup,
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0,
                        )
                    child.close()
                    if not _assign_job(self._handle, process._handle):
                        raise ctypes.WinError(ctypes.get_last_error())
                    owner.send_bytes(command_line.encode("utf-16-le", "surrogatepass"))
                    pid = int(owner.recv_bytes())
                    if pid < 0:
                        raise ctypes.WinError(-pid)
                    # The helper retains the launcher handle until owner.close().
                    access = 0x100000 | 0x1000 | 0x0001  # SYNCHRONIZE, QUERY_LIMITED_INFORMATION, TERMINATE
                    engine = subprocess.Handle(_winapi.OpenProcess(access, False, pid))
                    owner.close()
                    process.wait()
                except BaseException:
                    self.terminate()
                    if process is not None:
                        with process:
                            process.kill()  # Assignment itself may have failed.
                    raise

            # Popen owns the protocol streams. Hand its wait/poll/kill operations
            # the real launcher's handle before exposing it to any caller.
            process._handle.Close()
            process._handle = engine
            process.pid = pid
            process.args = command
            process.returncode = None
            return process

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
    if os.name == "posix":
        parser.add_argument(
            "-share-terminal", action="store_true",
            help="Let the launcher read /dev/tty. Cancellation stops the directly launched process. "
                 "A launcher script should exec the engine after prompting.",
        )
    args = vars(parser.parse_args())
    print(args, flush=True)

    with KataGo(args["katago_path"], args["config_path"], args["model_path"],
                share_terminal=args.get("share_terminal", False)) as katago:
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