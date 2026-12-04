"""
This is a simple python program that demonstrates how to run KataGo's
analysis engine as a subprocess and send it a query. It queries the
result of playing the 4-4 point on an empty board and prints out
the json response.

Use the client as a context manager to finish pending queries and reap the
engine. Diagnostics go to the process's stderr in the engine's
original encoding. On POSIX, a closed or close-on-exec stderr gives the
launcher /dev/null. Board displays and query results go to stdout.
By default, an interrupted query terminates the engine's Windows job or POSIX
process group. On POSIX a guard stops that group if the client process dies.
Launch scripts should keep the engine in their process group. Job termination,
interrupt, suspend and resume signals reach the engine with the client, as do
SIGUSR1 and SIGUSR2 on POSIX. A forked Python worker that needs an engine
should open its own client.

When stderr is the controlling terminal, the isolated POSIX engine writes diagnostics to
a pipe. Its signal relay writes them to the terminal from the caller's job
so that stty tostop applies. A terminal read from the isolated group fails
with EIO. For a launcher that needs a terminal on stderr or prompts on
/dev/tty, pass share_terminal=True (or -share-terminal on the command line).
Cancellation stops the directly launched process. Have the launcher exec the
engine after prompting. In shared mode, abrupt owner death closes the protocol
pipes and cleanup of any surviving process is up to the terminal job.
"""

import argparse
import errno
import io
import json
import os
import signal
import stat
import subprocess
import sys
import time
from contextlib import ExitStack, contextmanager
from threading import Condition, RLock, Thread, current_thread, local, main_thread

if os.name == "posix":
    _TERMINAL_STOPS = {signal.SIGTSTP, signal.SIGTTIN, signal.SIGTTOU}


def _signal_child(pid, signum):
    # Only used for children we still own and have not yet reaped.
    try:
        os.kill(pid, signum)
    except ProcessLookupError:
        pass


def _start_job_member(events, notify, diagnostic_fd, *, relay_signals=(), terminal_flush=None):
    import select

    pid = os.fork()
    if pid:
        return pid
    try:
        events.close()
        if relay_signals:
            signal.set_wakeup_fd(notify.fileno())
            signal.pthread_sigmask(signal.SIG_UNBLOCK, relay_signals)
        if terminal_flush is None:
            os.closerange(0, 3)
            if diagnostic_fd >= 3:
                os.close(diagnostic_fd)
        else:
            os.close(0)
            finish, wake = terminal_flush
            os.close(wake)
            # Write from the caller's terminal job so the kernel can enforce
            # TOSTOP at the actual write, including after shell fg/bg changes.
            def acknowledge(release):
                with io.FileIO(1, "wb") as status:
                    status.write(release)

            _forward_posix_diagnostics(diagnostic_fd, finish, acknowledge)
            os.close(diagnostic_fd)
            os.close(finish)
            os.close(2)
        # EOF if the guard exits. Only the relay handles job signals.
        select.select([notify], [], [])
    finally:
        os._exit(0)


def _forward_job_signals(relay, group, signals, job_signals, stopped):
    # CONT can reach the queue before SIGCHLD. Observe the actual job state
    # first, including the default kernel disposition for orphaned jobs.
    while True:
        child, status = os.waitpid(relay, os.WNOHANG | os.WUNTRACED | os.WCONTINUED)
        if not child:
            break
        if os.WIFEXITED(status) or os.WIFSIGNALED(status):
            return None  # Relay exited and was reaped.
        stopped = os.WIFSTOPPED(status)
        if stopped:
            # Mirror the stopped state even when the isolated engine masks
            # the terminal I/O signal that stopped the caller's job.
            os.killpg(group, signal.SIGSTOP)
    for signum in signals:
        if signum in job_signals and (signum != signal.SIGCONT or not stopped):
            os.killpg(group, signum)
    return stopped


def _forward_posix_diagnostics(source, finish, acknowledge):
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
        # A protocol failure or a detached descendant can leave stderr open.
        # Only bytes already queued belong to this flush.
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
        acknowledge(b"F" if eof else b"T")
    except BrokenPipeError:
        return  # Owner died or cancelled; the guard will stop the group.
    if not eof:
        while forward(65536):
            pass


def _run_diagnostic_forwarder(source, finish, status):
    try:
        _forward_posix_diagnostics(source, finish, status.write)
    except BaseException:
        status.close()  # Unblock a client waiting for the flush acknowledgement.
        raise
    finally:
        os.close(source)
        os.close(finish)


def _guard_posix_group(diagnostic_fd, handled_stops):
    """Own the group until the client finishes or its control pipe disappears."""
    import select
    import socket

    job_signals = {signal.SIGHUP, signal.SIGINT, signal.SIGQUIT, signal.SIGTERM,
                   signal.SIGUSR1, signal.SIGUSR2, signal.SIGCONT}
    relay_signals = job_signals | _TERMINAL_STOPS
    inherited_mask = signal.pthread_sigmask(signal.SIG_BLOCK, relay_signals | {signal.SIGCHLD})
    terminal_writer = diagnostic_fd >= 0 and os.isatty(2)
    if terminal_writer and (signal.SIGTTOU in inherited_mask or signal.getsignal(signal.SIGTTOU) == signal.SIG_IGN):
        relay_signals.discard(signal.SIGTTOU)
    # Mirror a kernel stop only for default, unblocked terminal signals.
    # Otherwise pass the original signal for the engine to handle itself.
    job_signals.update(handled_stops, _TERMINAL_STOPS & inherited_mask)
    for signum in job_signals | {signal.SIGCHLD}:
        signal.signal(signum, lambda *_: None)

    events, notify = socket.socketpair()
    notify.setblocking(False)
    group = None
    relay = None
    forwarder = None
    wake_write = None
    release = b""
    status = io.FileIO(1, "wb")
    try:
        # Owning the group leader pins its PID until cleanup even if the
        # relay dies. Only the owner's control pipe decides release or cancel.
        group = _start_job_member(events, notify, diagnostic_fd)
        os.setpgid(group, group)
        flush_pipe = os.pipe() if terminal_writer else None
        if flush_pipe is not None:
            wake_read, wake_write = flush_pipe
        relay = _start_job_member(events, notify, diagnostic_fd, relay_signals=relay_signals,
                                  terminal_flush=flush_pipe)
        # Supervise stopped groups without changing shell-job orphan semantics.
        os.setsid()
        poller = select.poll()
        poller.register(0, select.POLLIN)
        if terminal_writer:
            os.close(wake_read)
            os.close(diagnostic_fd)
        elif diagnostic_fd >= 0:
            wake_read, wake_write = os.pipe()
            forwarder = Thread(target=_run_diagnostic_forwarder, args=(diagnostic_fd, wake_read, status), daemon=True)
            forwarder.start()
        signal.set_wakeup_fd(notify.fileno())
        signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGCHLD})
        # The owner still holds the diagnostic writer and starts the engine
        # only after reading this line, so no flush ack can precede it.
        status.write(f"{group}\n".encode())
        poller.register(events, select.POLLIN)
        stopped = False
        while True:
            ready = dict(poller.poll())
            if 0 in ready:
                command = os.read(0, 1)
                if command != b"D" or wake_write is None:
                    release = command
                    break
                os.close(wake_write)
                wake_write = None
            if events.fileno() in ready:
                signals = events.recv(4096)
                if relay is not None:
                    stopped = _forward_job_signals(relay, group, signals, job_signals, stopped)
                    if stopped is None:
                        relay = None
                        if terminal_writer:
                            status.close()  # No writer remains to acknowledge a flush.
    finally:
        cancelled = release not in (b"F", b"T")
        if cancelled and group is not None:
            # Kill the engine before closing its diagnostic reader. Successful
            # release only retires the holder and lets detached work finish.
            try:
                os.killpg(group, signal.SIGKILL)
            except ProcessLookupError:
                pass
        tail_relay = terminal_writer and release == b"T"
        for member in (None if tail_relay else relay, group):
            if member is not None:
                _signal_child(member, signal.SIGKILL)
                os.waitpid(member, 0)
        # Status EOF confirms group retirement even when a tail writer remains.
        signal.set_wakeup_fd(-1)
        notify.close()
        events.close()
        status.close()
        os.close(0)
        if tail_relay and relay is not None:
            os.waitpid(relay, 0)
        if not cancelled and forwarder is not None:
            forwarder.join()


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
        _guard_posix_group(int(sys.argv[2]), map(int, sys.argv[3:]))
        # Cancellation also stops a forwarder blocked in a stderr write.
        os._exit(0)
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
from concurrent.futures import Future, wait
from enum import Enum, IntEnum, auto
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
    import select
    from functools import partial
    from weakref import WeakSet

    # CLOEXEC only closes descriptors on exec. A fork-only worker must also
    # drop the owner's endpoints, including those of a launch in progress.
    _fork_lock = RLock()
    _private_files = WeakSet()

    def _detach_in_child():
        try:
            for file in list(_private_files):
                file.close()
        finally:
            _fork_lock.release()

    os.register_at_fork(before=_fork_lock.acquire, after_in_parent=_fork_lock.release,
                        after_in_child=_detach_in_child)


class _PosixFile(io.FileIO):
    """Unbuffered, process-local endpoint. Always leave stdio fds to the caller."""

    def __init__(self, fd, mode):
        if fd < 3:
            with io.FileIO(fd, mode) as low_fd:
                fd = fcntl.fcntl(low_fd, fcntl.F_DUPFD_CLOEXEC, 3)
        super().__init__(fd, mode)
        _private_files.add(self)

    def close(self):
        # Synchronize descriptor release with fork, not reads or process waits.
        with _fork_lock:
            super().close()
            _private_files.discard(self)


class _SharedTerminalPipe(_PosixFile):
    """Wake the protocol owner on cancellation even if a descendant holds the other end."""

    def __init__(self, fd, mode, *, cancelled):
        super().__init__(fd, mode)
        self._cancelled = cancelled
        self._poller = select.poll()
        self._poller.register(cancelled, select.POLLIN)
        self._poller.register(self, select.POLLIN if self.readable() else select.POLLOUT)
        if self.writable():
            # Only the parent end is nonblocking. A large request may fill it
            # again before write finishes; return progress to the protocol loop.
            os.set_blocking(self.fileno(), False)

    def _ready(self):
        if self.closed:
            raise ValueError("I/O operation on closed file")
        return self._cancelled.fileno() not in dict(self._poller.poll())

    def readinto(self, buffer):
        # BufferedReader serializes reads. No other reader can consume the
        # available data between poll and this read.
        return super().readinto(buffer) if len(buffer) == 0 or self._ready() else 0

    def write(self, data):
        while len(data) == 0 or self._ready():
            written = super().write(data)
            if written is not None:
                return written
        raise BrokenPipeError("Analysis client cancelled")


def _private_pipe(readers, writers, *, read_end=_PosixFile, write_end=_PosixFile):
    with _defer_sigint(), _fork_lock:
        read_fd, write_fd = os.pipe()
        try:
            reader = readers.enter_context(read_end(read_fd, "rb"))
        except BaseException:
            os.close(write_fd)
            raise
        return reader, writers.enter_context(write_end(write_fd, "wb"))


def _popen_posix(command, *, protocol_end=_PosixFile, **options):
    # Give Popen the child ends explicitly so its parent ends obey the same
    # fork and stdio rules as the diagnostic and startup-status pipes.
    with ExitStack() as child, ExitStack() as parent:
        options["stdin"], stdin = _private_pipe(child, parent, write_end=protocol_end)
        stdout, options["stdout"] = _private_pipe(parent, child, read_end=protocol_end)
        process = subprocess.Popen(command, **options)
        process.stdin, process.stdout = stdin, stdout
        parent.pop_all()
        return process


@contextmanager
def _defer_sigint():
    # Complete a resource ownership transfer before handling a pending Ctrl+C.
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


def _diagnostic_sink(setup):
    # Snapshot the destination once for every process in this launch. A closed
    # or close-on-exec fd must not become an empty standard slot in a child.
    with _defer_sigint(), _fork_lock:
        fd = None
        try:
            if os.get_inheritable(2):
                fd = fcntl.fcntl(2, fcntl.F_DUPFD_CLOEXEC, 3)
        except OSError as error:
            if error.errno != errno.EBADF:
                raise
        if fd is None:
            fd = os.open(os.devnull, os.O_WRONLY)
        return setup.enter_context(_PosixFile(fd, "wb"))


def _needs_diagnostic_pipe(sink, share_terminal):
    mode = os.fstat(sink.fileno()).st_mode
    if stat.S_ISFIFO(mode) or stat.S_ISSOCK(mode):
        return True  # Shield the engine if the downstream reader disappears.
    if not share_terminal and stat.S_ISCHR(mode):
        try:
            os.tcgetpgrp(sink.fileno())
        except OSError:
            return False  # A device outside the caller's terminal job.
        return True
    return False


class _PosixGroup:
    def __init__(self, share_terminal):
        self.guard = None
        self.control = None
        self.guard_waiter = None
        self.tail = False
        self.cancel_pipe = ExitStack()
        self.cancel_writer = None
        self.share_terminal = share_terminal
        self.process = None

    def launch(self, command):
        # The guard runs separately from the engine launcher. Its
        # control pipe survives the launcher's exit and closes on owner death.
        with ExitStack() as setup:
            read_fd = -1
            sink = _diagnostic_sink(setup)
            options = {"stderr": sink}
            if _needs_diagnostic_pipe(sink, self.share_terminal):
                diagnostics, options["stderr"] = _private_pipe(setup, setup)
                read_fd = diagnostics.fileno()

            self.forwarding_diagnostics = read_fd >= 0
            if not self.share_terminal or self.forwarding_diagnostics:
                # exec discards caught signal handlers. Give the relay the
                # launcher's stop dispositions before starting its interpreter.
                handled_stops = [str(int(sig)) for sig in _TERMINAL_STOPS
                                 if signal.getsignal(sig) != signal.SIG_DFL]
                with _defer_sigint():
                    self.guard = _popen_posix(
                        [*_posix_helper("--guard-posix-group"), str(read_fd), *handled_stops],
                        stderr=sink, pass_fds=(read_fd,) if read_fd >= 0 else (),
                    )
                    self.control = self.guard.stdin
                    # Reaping belongs to the guard's lifetime, even if a caller
                    # abandons close() or a detached stderr writer outlives it.
                    # The waiter must not retain the owner's control writer.
                    self.guard.stdin = None
                    waiter = Thread(target=self.guard.wait, daemon=True)
                    try:
                        waiter.start()
                    except RuntimeError:
                        # Late interpreter shutdown can prohibit new threads.
                        # Without a diagnostic tail we can still reap in close().
                        if self.forwarding_diagnostics:
                            raise
                    else:
                        self.guard_waiter = waiter
                group = self.guard.stdout.readline()
                if not group:
                    raise RuntimeError("Could not start the analysis process group")
            errors = None
            executable = command[0]
            if not self.share_terminal:
                # Background terminal reads should fail with EIO rather than
                # suspending the engine. Permit diagnostics even with TOSTOP.
                blocked = {signal.SIGTTIN, signal.SIGTTOU}
                mask = signal.pthread_sigmask(signal.SIG_BLOCK, blocked)
                setup.callback(signal.pthread_sigmask, signal.SIG_SETMASK, mask)
                if sys.version_info >= (3, 11):
                    options["process_group"] = int(group)
                else:
                    # Set the group in a fresh interpreter, never a Python
                    # preexec_fn in a potentially multithreaded owner.
                    errors, report = _private_pipe(setup, setup)
                    fd = report.fileno()
                    options["pass_fds"] = (fd,)
                    command = [*_posix_helper("--exec-in-group"), str(int(group)), str(fd), *command]

            with _defer_sigint():
                protocol_end = _PosixFile
                if self.share_terminal:
                    cancelled, self.cancel_writer = _private_pipe(self.cancel_pipe, self.cancel_pipe)
                    protocol_end = partial(_SharedTerminalPipe, cancelled=cancelled)
                self.process = _popen_posix(command, protocol_end=protocol_end, **options)
            if errors is not None:
                report.close()
                error = errors.read()  # Interruptible now that we own the child.
                if error:
                    number = int(error)
                    raise OSError(number, os.strerror(number), executable)
            return self.process

    def terminate(self):
        if self.cancel_writer is not None:
            self.cancel_writer.close()
        if self.share_terminal and self.process is not None:
            self.process.kill()
        if self.control is not None:
            self.control.close()

    def request_diagnostic_flush(self):
        if self.forwarding_diagnostics:
            self.control.write(b"D")
            return self.guard.stdout

    def finish(self, release):
        if self.guard is not None:
            if self.forwarding_diagnostics and release not in (b"F", b"T"):
                raise RuntimeError("Analysis diagnostic forwarding stopped unexpectedly")
            self.control.write(release or b"F")
            self.tail = release == b"T"

    def close(self):
        try:
            if self.guard is not None:
                self.control.close()
                if self.tail and not self.guard.stdout.closed:
                    # Retain the status pipe until group retirement is confirmed.
                    # The waiter then owns the remaining diagnostic tail.
                    self.guard.stdout.read(1)
                self.guard.stdout.close()
                if not self.tail:
                    if self.guard_waiter is not None:
                        self.guard_waiter.join()
                    # The process status also covers an interrupted thread
                    # join, a partial launch, or a synchronous late shutdown.
                    if self.guard.returncode is None:
                        self.guard.wait()
        finally:
            try:
                if self.process is not None:
                    with self.process:
                        if self.process.returncode is None:
                            # Includes a launch interrupted before handoff. Keep
                            # stdin open until termination so EOF cannot race it.
                            self.process.kill()
                            self.process.wait()
            finally:
                with _defer_sigint():
                    self.cancel_pipe.close()


class _ResponseEOF(RuntimeError):
    """The engine closed stdout with a request outstanding."""


# Later requests may escalate shutdown but cannot discard an earlier failure.
class _Shutdown(IntEnum):
    OPEN = 0
    DRAIN = 1
    FLUSH_ERROR = 2
    ABORT = 3


class _GroupPhase(Enum):
    MANAGED = auto()   # The client can still finish or terminate the group.
    REAPING = auto()   # Disposition is committed. Only resource cleanup may run.
    CLOSED = auto()    # Cleanup succeeded, including any diagnostic-tail handoff.


# Untimed waits in older Windows CPython can postpone main-thread SIGINT
# until a worker or process exits. POSIX waits are interruptible directly.
_WAIT_INTERVAL = 0.1 if os.name == "nt" else None


class KataGo:

    def __init__(self, katago_path: str, config_path: str, model_path: str, additional_args: List[str] = [],
                 *, share_terminal: bool = False):
        if share_terminal and os.name != "posix":
            raise ValueError("share_terminal requires POSIX terminal job control")
        self.query_counter = 0
        self._owner_pid = os.getpid()
        self._lifecycle = Condition()
        self._exchange_owner = None
        self._querying = local()
        self._awaiting_response = False
        self._shutdown_mode = _Shutdown.OPEN
        # Concurrent callers share the result until the owner has reaped the
        # engine and closed its pipes. Cancellation can preempt a pending drain.
        self._closing = None
        self._group_phase = _GroupPhase.MANAGED
        command = [katago_path, "analysis", "-config", config_path, "-model", model_path, *additional_args]
        self._group = _WindowsJob() if os.name == "nt" else _PosixGroup(share_terminal)
        try:
            self.katago = self._group.launch(command)
            if os.name == "nt":
                self.katago.stdin = _WindowsPipe(self.katago.stdin)
                self.katago.stdout = _WindowsPipe(self.katago.stdout)
            self.katago.stdout = io.BufferedReader(self.katago.stdout)
        except BaseException:
            self._shutdown(_Shutdown.ABORT)
            raise

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        if isinstance(exc, KeyboardInterrupt):
            self._shutdown(_Shutdown.ABORT)
        else:
            self.close()

    def close(self):
        """Finish pending analyses and release the process and its pipes.

        When called by a signal handler inside a query, that query completes
        shutdown after receiving its response. If final resource cleanup raises,
        calling close() again resumes the remaining cleanup.
        """
        self._shutdown(_Shutdown.DRAIN)

    def _cancel_locked(self):
        if self._group_phase == _GroupPhase.MANAGED:
            self._group.terminate()
            self._group_phase = _GroupPhase.REAPING

    def _publish_close_result(self, exc_type, error, traceback):
        with _defer_sigint(), self._lifecycle:
            _, result = self._closing
            self._closing = None
            if error is None:
                result.set_result(None)
            else:
                result.set_exception(error)

    def _release_group(self):
        try:
            with _defer_sigint(), self._lifecycle:
                # An incomplete graceful release, including an interrupted
                # drain or diagnostic flush, must terminate the whole group.
                self._cancel_locked()
        finally:
            # The awakened exchange must leave its raw descriptors before
            # close releases them for reuse.
            with self._lifecycle:
                self._wait_for_exchange()
            self._group.close()
            # A disposition (finish or terminate) ends control over the group.
            # Mark completion only after the platform has released its resources.
            with self._lifecycle:
                self._group_phase = _GroupPhase.CLOSED

    def _wait_for_close(self, result):
        try:
            if os.name == "nt":
                # Let the main thread handle Ctrl+C even if a worker is closing.
                while not result.done():
                    wait((result,), timeout=_WAIT_INTERVAL)
            result.result()
        except KeyboardInterrupt:
            with self._lifecycle:
                self._cancel_locked()
            wait((result,))
            raise

    def _request_shutdown_locked(self, mode):
        if mode > self._shutdown_mode:
            self._shutdown_mode = mode

    def _shutdown(self, mode=_Shutdown.OPEN):
        if self._owner_pid != os.getpid():
            return
        with ExitStack() as cleanup:
            with _defer_sigint(), self._lifecycle:
                self._request_shutdown_locked(mode)
                if mode == _Shutdown.DRAIN:
                    if self._awaiting_response:
                        self.katago.stdin.close()
                    if hasattr(self._querying, "finish_close"):
                        self._querying.finish_close = True
                        return
                pending = self._closing
                if pending is None:
                    if self._group_phase == _GroupPhase.CLOSED:
                        return
                    self._closing = (current_thread(), Future())
                    cleanup.push(self._publish_close_result)
                    cleanup.callback(self._release_group)
                elif self._shutdown_mode == _Shutdown.ABORT:
                    # Unblock the owner before waiting for it to reap the group.
                    self._cancel_locked()
            if pending is not None:
                owner, result = pending
                # A signal handler can re-enter close() on the owner itself.
                if owner is not current_thread():
                    self._wait_for_close(result)
                return
            if self._group_phase != _GroupPhase.MANAGED or self._shutdown_mode == _Shutdown.ABORT:
                return  # The cleanup owner only has outstanding resources to reap.
            self._drain()
            ack = None
            with self._lifecycle:
                if self._group_phase == _GroupPhase.MANAGED and self._shutdown_mode != _Shutdown.ABORT and os.name == "posix":
                    ack = self._group.request_diagnostic_flush()
            # A stalled diagnostic sink must not hold the cancellation lock.
            release = ack.read(1) if ack is not None else None
            with _defer_sigint(), self._lifecycle:
                if self._group_phase == _GroupPhase.MANAGED and self._shutdown_mode == _Shutdown.DRAIN:
                    self._group.finish(release)
                    self._group_phase = _GroupPhase.REAPING

    def _wait_for_exchange(self):
        # Called under the condition. Waiting releases it so another thread
        # can publish the exchange outcome or cancel a blocked engine.
        while self._exchange_owner is not None:
            self._lifecycle.wait(_WAIT_INTERVAL)

    def _drain(self):
        # close() has ended admission. Let an accepted request consume its
        # response before draining the rest of the protocol to EOF.
        with self._lifecycle:
            self._wait_for_exchange()
            if self._shutdown_mode != _Shutdown.DRAIN:
                return  # A failed protocol may never produce EOF or exit.
            self.katago.stdin.close()
        if not self.katago.stdout.closed:
            while self.katago.stdout.read(65536):
                pass
        # stdout can close before the process exits. Keep Windows waits interruptible.
        while self.katago.returncode is None:
            try:
                self.katago.wait(timeout=_WAIT_INTERVAL)
            except subprocess.TimeoutExpired:
                pass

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

    def _exchange(self, request):
        while request:
            written = self.katago.stdin.write(request)
            if not written:
                raise BrokenPipeError("KataGo stdin accepted no query bytes")
            request = request[written:]
        with self._lifecycle:
            self._awaiting_response = True
            if self._shutdown_mode != _Shutdown.OPEN:
                self.katago.stdin.close()
        while line := self.katago.stdout.readline():
            text = line.decode().strip()
            if text:
                return text
        raise _ResponseEOF(f"KataGo closed stdout before returning a response (exit status: {self.katago.poll()})")

    def _end_exchange(self, owner, mode):
        # Publish failure before handing the pipes to a queued query or closer.
        with self._lifecycle:
            self._request_shutdown_locked(mode)
            if self._exchange_owner is owner:
                self._awaiting_response = False
                self._exchange_owner = None
            self._lifecycle.notify_all()

    def query_raw(self, query: Dict[str,Any]):
        if hasattr(self._querying, "finish_close"):
            raise RuntimeError("Cannot start a second query inside an active query on this thread")
        request = memoryview((json.dumps(query) + "\n").encode())
        owner = current_thread()
        try:
            self._querying.finish_close = False
            with self._lifecycle:
                self._wait_for_exchange()
                admitted = self._shutdown_mode == _Shutdown.OPEN
                if admitted:
                    self._exchange_owner = owner
            text = None
            if admitted:
                text = self._exchange(request)
                self._end_exchange(owner, _Shutdown.OPEN)
        except BaseException as error:
            mode = _Shutdown.FLUSH_ERROR if isinstance(error, (_ResponseEOF, BrokenPipeError)) else _Shutdown.ABORT
            self._end_exchange(owner, mode)
            self._shutdown()
            raise
        finally:
            finish_close = vars(self._querying).pop("finish_close", False)
        if finish_close:
            self._shutdown()
        if text is None:
            raise ValueError("Query on closed analysis client")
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
            self.process = None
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

        def finish(self, _release):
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
                engine = None
                try:
                    with _defer_sigint():
                        self.process = process = subprocess.Popen(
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
                    with _defer_sigint():
                        engine = subprocess.Handle(_winapi.OpenProcess(access, False, pid))
                    owner.close()
                    process.wait()
                    # Transfer the real engine to the Popen that owns its pipes.
                    with _defer_sigint():
                        process._handle.Close()
                        process._handle = engine
                        engine = None
                        process.pid = pid
                        process.args = command
                        process.returncode = None
                    return process
                except BaseException:
                    if engine is not None:
                        engine.Close()
                    if self.process is not None:
                        self.process.kill()  # Assignment itself may have failed.
                    raise

        def terminate(self):
            if not _terminate_job(self._handle, 1):
                raise ctypes.WinError(ctypes.get_last_error())

        def close(self):
            with _defer_sigint():
                self._handle.Close()
            if self.process is not None:
                # Also finish a launch that unwound before the client acquired
                # its Popen. Cache the exit status before releasing the handle.
                with self.process:
                    self.process.wait()
                with _defer_sigint():
                    self.process._handle.Close()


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
