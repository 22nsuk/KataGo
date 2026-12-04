"""Exercise client lifecycle with real child processes, without a neural network.

Each case runs in its own bounded controller. The controller also bounds product
calls and owns child cleanup, so a pre-fix EOF loop cannot leak a test process.
"""

import atexit
import errno
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from contextlib import ExitStack, contextmanager, redirect_stdout
import io
import json
import os
from pathlib import Path
import random
import runpy
import signal
import socket
import subprocess
import sys
from _thread import interrupt_main
from threading import Event, Thread, enumerate as threads, main_thread
from unittest.mock import patch

import pytest
import sgfmill.boards

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    if sys.argv[1:2] == ["blocked-suspend"]:
        # Set the mask before numerical libraries start their worker threads.
        signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTSTP})

import genrandomposes
import query_analysis_engine_example as analysis


if not __debug__:
    raise RuntimeError("Run the lifecycle verifier without Python optimization; its checks require assertions.")


FIXTURE_START = b"--- start engine fixture ---\n"

CASES = (
    "round-trip", "eof-zero", "eof-nonzero", "stdout-eof-alive",
    "stderr-eof-alive", "buffered-response", "drain-and-close", "concurrent-close", "cancel-during-close", "worker-shutdown",
    "broken-stdin", "malformed-json", "cleanup-read-error",
    "cleanup-interrupt", "retry-final-cleanup", "closed-stdout", "output-utf-8", "output-utf-8-sig", "output-utf-16",
    "interrupt-full-pipe", "interrupt-during-use", "atexit-interrupt", "atexit-interrupt-after-stdout-eof",
    pytest.param("interrupt-full-socket", marks=pytest.mark.skipif(os.name != "posix", reason="POSIX socket stderr")),
    "interrupt-query-read", "interrupt-query-write", "interrupt-query-worker", "interrupt-wrapper-read", "interrupt-wrapper-write",
    "interrupt-wrapper-exited",
    *(pytest.param(case, marks=pytest.mark.skipif(os.name != "posix", reason="POSIX descriptors and fork"))
      for case in ("no-fd-0", "no-fd-1", "no-fd-01", "no-fd-2", "no-fd-02", "no-fd-12", "no-fd-012",
                   "stderr-cloexec", "fork-close", "fork-interrupt")),
    *(pytest.param(case, marks=pytest.mark.skipif(os.name != "posix", reason="POSIX terminal jobs"))
      for case in ("terminal-job-control", "terminal-forced-stop", "terminal-stopped-owner-death", "terminal-worker-interrupt", "terminal-orphan-suspend",
                   "terminal-background-read", "terminal-background-write", "terminal-background-engine-write", "terminal-shared-input",
                   "terminal-isolated-input", "terminal-redirected-output", "terminal-shared-worker-interrupt")),
    *(pytest.param(case, marks=pytest.mark.skipif(os.name != "posix", reason="POSIX signal and pipe lifecycle"))
      for case in ("query-timeout", "signal-close-response", "startup-error-backpressure", "startup-error-interrupt", "startup-error-after-request",
                   "startup-error-during-close", "startup-error-close-live",
                   "inherited-stderr", "inherited-stderr-interrupt", "interrupt-wrapper-shared-exited", "interrupt-wrapper-shared-close-exited")),
    *(pytest.param(case, marks=pytest.mark.skipif(sys.platform != "linux", reason="Linux subreaper"))
      for case in ("reap-diagnostics", "reap-cancelled-diagnostics", "interrupt-guard-creation",
                   "interrupt-engine-creation", "interrupt-final-reap", "lost-relay")),
    *(pytest.param(case, marks=pytest.mark.skipif(os.name != "posix", reason="POSIX process groups"))
      for case in ("group-termination", "stopped-engine-cancel", "stopped-engine-owner-death",
                   "handled-SIGTERM", "handled-SIGHUP", "handled-SIGQUIT", "handled-SIGUSR1", "handled-SIGUSR2", "handled-SIGTSTP",
                   "ignored-suspend", "blocked-suspend")),
    pytest.param("legacy-closed-stderr", marks=pytest.mark.skipif(os.name != "posix", reason="POSIX SIGPIPE")),
    pytest.param("legacy-broken-pipe", marks=pytest.mark.skipif(os.name != "posix", reason="POSIX SIGPIPE")),
    pytest.param("file-size-limit", marks=pytest.mark.skipif(not hasattr(signal, "SIGXFSZ"), reason="requires SIGXFSZ")),
    "example-result", "live-result",
    "example-error", "generator-error",
)


def bounded(call):
    result = []

    def invoke():
        try:
            result.append((True, call()))
        except BaseException as error:
            result.append((False, error))

    worker = Thread(target=invoke, daemon=True)
    worker.start()
    worker.join(timeout=5)
    assert not worker.is_alive(), "Client call did not finish"
    success, value = result[0]
    if not success:
        raise value
    return value


@contextmanager
def engine_program(program, stderr=None):
    """Replace only the launch command; keep actual pipes, reads, waits and threads."""
    popen = subprocess.Popen
    children = []
    prior_threads = set(threads())

    def fixture_command(command):
        if "test-engine" not in command:
            return command
        engine_index = command.index("test-engine")
        assert command[engine_index + 1] == "analysis"
        # The Windows venv launcher holds the pipes open after the child closes
        # them. Start the stdlib-only engine fixture directly so it owns EOF.
        executable = sys._base_executable if sys.platform == "win32" else sys.executable
        return [*command[:engine_index], executable, "-u", "-c", program]

    def launch(command, **kwargs):
        if "test-engine" not in command and "--launch-in-job" not in command:
            return popen(command, **kwargs)
        if stderr is not None and os.name == "nt":
            assert kwargs.get("stderr") is None, "Engine must inherit diagnostics"
            kwargs["stderr"] = stderr
        child = popen(fixture_command(command), **kwargs)
        children.append(child)
        return child

    try:
        with ExitStack() as stack:
            if os.name == "nt":
                # Windows sends the target command down the launch gate.
                quote = subprocess.list2cmdline
                stack.enter_context(patch.object(subprocess, "list2cmdline", lambda args: quote(fixture_command(args))))
            if stderr is not None and os.name == "posix":
                saved = os.dup(2)
                stack.callback(os.close, saved)
                stack.callback(os.dup2, saved, 2)
                os.dup2(stderr.fileno(), 2)
            stack.enter_context(patch.object(subprocess, "Popen", side_effect=launch))
            yield children
    finally:
        # This is test cleanup after assertions, never evidence of product cleanup.
        for child in children:
            if child.poll() is None:
                child.kill()
            child.wait(timeout=5)
            for stream in (child.stdin, child.stdout, child.stderr):
                if stream is None:
                    continue
                try:
                    stream.close()
                except BrokenPipeError:
                    pass
        for thread in set(threads()) - prior_threads:
            thread.join(timeout=5)
            assert not thread.is_alive(), "Test-owned thread did not stop"


def become_child_subreaper():
    import ctypes

    # Run in the isolated controller. Orphaned helpers would be adopted
    # here instead of being reaped by init and concealing the leak.
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(36, 1, 0, 0, 0) != 0:  # PR_SET_CHILD_SUBREAPER
        raise OSError(ctypes.get_errno(), "could not become a child subreaper")


def new_client():
    return analysis.KataGo("test-engine", "test-config", "test-model")


def assert_closed(client):
    assert client.katago.returncode is not None, "Child was not reaped"
    assert client.katago.stdin.closed and client.katago.stdout.closed
    assert client.katago.stderr is None, "Client unexpectedly owns a diagnostic pipe"
    group = client._group
    if os.name == "posix":
        if group.cancel_writer is not None:
            assert group.cancel_writer.closed
        if group.guard is not None:
            assert group.control.closed and group.guard.stdout.closed
            # poll()/wait() here could reap a leaked child and hide the bug.
            if not group.tail:
                assert group.guard.returncode is not None, "Close abandoned the guard"
    elif os.name == "nt":
        assert group._handle.closed, "Closed client retained the Windows Job handle"
        assert client.katago._handle.closed, "Closed client retained the engine process handle"
        assert client.katago.wait(timeout=0) == client.katago.returncode


class StreamProxy:
    def __init__(self, stream):
        self.stream = stream

    def __getattr__(self, name):
        return getattr(self.stream, name)


@contextmanager
def output_connection(name):
    if name == "interrupt-full-socket":
        receiver, sender = socket.socketpair()
        with receiver, sender, receiver.makefile("rb") as reader, sender.makefile("w", buffering=1) as sink:
            yield reader, sink
    else:
        read_fd, write_fd = os.pipe()
        with os.fdopen(read_fd, "rb") as reader, os.fdopen(write_fd, "w", buffering=1) as sink:
            yield reader, sink


@contextmanager
def idle_fork_worker():
    # Stay alive without using the client until its owner has finished closing it.
    read_fd, write_fd = os.pipe()
    pid = os.fork()
    if pid == 0:
        try:
            os.close(write_fd)
            os.read(read_fd, 1)
        finally:
            os._exit(0)
    os.close(read_fd)
    try:
        yield
    finally:
        os.close(write_fd)
        os.waitpid(pid, 0)


def exercise(name, directory):
    if name.startswith("no-fd-"):
        with ExitStack() as stack:
            missing = list(map(int, name.removeprefix("no-fd-")))
            for fd in missing:
                saved = os.dup(fd)
                stack.callback(os.close, saved)
                stack.callback(os.dup2, saved, fd)
            for fd in missing:
                os.close(fd)
            result = directory / "result"
            program = f"""
import os, sys
sys.stdin.readline()
with open({str(result)!r}, "wb") as output:
    os.write(2, b"engine diagnostic\\n")
    output.write(b"result\\n")
print("{{}}")
"""
            with engine_program(program):
                client = new_client()
                try:
                    for fd in missing:
                        with pytest.raises(OSError) as closed:
                            os.fstat(fd)
                        assert closed.value.errno == errno.EBADF
                    assert client.query_raw({}) == {}
                finally:
                    bounded(client.close)
                assert_closed(client)
                assert result.read_bytes() == b"result\n"
            # The pre-3.11 exec helper reports errors on another private pipe.
            with pytest.raises(FileNotFoundError):
                analysis.KataGo(str(directory / "missing-engine"), "", "")
        return

    if name == "stderr-cloexec":
        # The parent deliberately does not pass this fd through an arbitrary
        # exec. The launcher needs a valid stderr without access to the file.
        log = directory / "diagnostics"
        launcher = directory / "engine"
        launcher.write_text("#!/bin/sh\nset -e\necho starting >&2\nread -r request\necho '{}'\n")
        launcher.chmod(0o755)
        saved = os.dup(2)
        try:
            with log.open("wb") as sink:
                os.dup2(sink.fileno(), 2, inheritable=False)
            for shared in (False, True):
                with analysis.KataGo(str(launcher), "", "", share_terminal=shared) as client:
                    assert client.query_raw({}) == {}
                assert not os.get_inheritable(2)
        finally:
            os.dup2(saved, 2)
            os.close(saved)
        assert log.read_bytes() == b""
        return

    if name in ("fork-close", "fork-interrupt"):
        with engine_program("import sys; sys.stdin.readline(); print('{}', flush=True); sys.stdin.read()"):
            client = new_client()
            with idle_fork_worker():
                def finish():
                    with client:
                        assert client.query_raw({}) == {}
                        if name == "fork-interrupt":
                            raise KeyboardInterrupt
                if name == "fork-interrupt":
                    with pytest.raises(KeyboardInterrupt):
                        bounded(finish)
                    assert client.katago.returncode == -signal.SIGKILL
                else:
                    bounded(finish)
                    assert client.katago.returncode == 0
                assert_closed(client)
        return

    if name.startswith("terminal-"):
        import select
        import shlex
        import time

        background = name.startswith("terminal-background-")
        # An interactive shell assigns the client its own job.
        # The engine reports its identity only after the query is in progress.
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            listener.settimeout(5)
            engine = directory / "engine.py"
            if name.endswith("-input"):
                exchange = """
    with open('/dev/tty', 'rb', buffering=0) as tty:
        try:
            gate.sendall(tty.readline())
        except OSError as err:
            gate.sendall(f'errno={err.errno}\\n'.encode())
    print('{}', flush=True)
    if sys.stdin.readline():
        gate.sendall(b'C')
        gate.recv(1)  # Keep the second query pending for parent-only cancellation.
"""
            elif name == "terminal-redirected-output":
                exchange = """
    with open('/dev/tty', 'wb', buffering=0) as tty:
        tty.write(b'engine progress\\n')
    print('{"done":true}', flush=True)
"""
            else:
                exchange = """
    while gate.recv(1) == b'?':
        gate.sendall(b'!')
    print('{}', flush=True)
    gate.sendall(b'R')
"""
                if background:
                    if name == "terminal-background-engine-write":
                        exchange = "    os.write(2, b'engine stderr marker\\n')\n" + exchange
                    # Complete a warmup query so terminal access occurs only
                    # once the engine is running. Wait for a query after fg.
                    exchange = "    print('{}', flush=True)\n    assert sys.stdin.readline()\n" + exchange
            engine.write_text(
                "import os, socket, sys\nsys.stdin.readline()\n"
                f"with socket.create_connection({listener.getsockname()!r}) as gate:\n"
                "    gate.sendall(f'{os.getppid()} {os.getpid()}\\n'.encode())\n"
                + exchange
            )
            launcher = directory / "katago"
            launcher.write_text('#!/bin/sh\nexec "$3" "$5"\n')
            launcher.chmod(0o755)
            options = ", share_terminal=True" if name.startswith("terminal-shared-") else ""
            program = (
                "import sys; sys.path.insert(0, sys.argv[1]); "
                "from query_analysis_engine_example import KataGo; "
                f"client = KataGo(sys.argv[2], sys.executable, sys.argv[3]{options}); "
            )
            if name == "terminal-shared-input":
                # Both clients and their owner can use the same shell job's
                # controlling terminal while their protocol pipes stay open.
                program += (
                    "import signal, socket; second = KataGo(sys.argv[2], sys.executable, sys.argv[3], share_terminal=True); "
                    "client.query_raw({}); "
                    f"gate = socket.create_connection({listener.getsockname()!r}); "
                    "gate.sendall(b'owner\\n'); "
                    "gate.sendall(open('/dev/tty', 'rb', buffering=0).readline()); gate.close()\n"
                    "try:\n    client.query_raw({})\n"
                    "except KeyboardInterrupt:\n    assert client.katago.returncode == -signal.SIGKILL\n"
                    "else:\n    raise AssertionError('query was not cancelled')\n"
                    "second.query_raw({}); second.close(); client.close()"
                )
            elif name == "terminal-redirected-output":
                program += "assert client.query_raw({}) == {'done': True}; client.close()"
            elif background:
                program += "client.query_raw({}); "
                if name == "terminal-background-read":
                    program += "assert open('/dev/tty', 'rb', buffering=0).readline() == b'resume\\n'; "
                elif name == "terminal-background-write":
                    program += "import os; os.write(2, b'background output\\n'); "
                program += "client.query_raw({}); client.close()"
            elif name.endswith("worker-interrupt"):
                # Only the main thread gets KeyboardInterrupt. Interpreter shutdown
                # waits for the query worker, which needs the engine's stdout to close.
                program += (
                    "import signal, threading; "
                    "threading.Thread(target=client.query_raw, args=({},), daemon=False).start(); "
                    "signal.pause()"
                )
            else:
                program += "client.query_raw({}); client.close()"
            owner_script = directory / "owner.py"
            owner_script.write_text(program)
            command = [sys.executable, str(owner_script), str(Path(analysis.__file__).parent), str(launcher), str(engine)]
            shell, terminal = os.forkpty()
            if shell == 0:
                if name == "terminal-orphan-suspend":
                    # No shell ancestor in this session can resume the job.
                    os.execv(command[0], command)
                os.execl("/bin/sh", "sh", "-i")
            owner = None
            try:
                if name != "terminal-orphan-suspend":
                    line = shlex.join(command)
                    if name == "terminal-redirected-output":
                        line = "stty tostop; " + line + " 2>" + shlex.quote(str(directory / "stderr"))
                    if background:
                        line += " &"
                        if name.endswith("-write"):
                            line = "stty tostop; " + line
                    os.write(terminal, (line + "\n").encode())
                with listener.accept()[0] as gate, gate.makefile("rb") as events:
                    gate.settimeout(5)
                    owner, engine_pid = map(int, events.readline().split())
                    if name == "terminal-shared-input":
                        os.write(terminal, b"first\n")
                        assert events.readline() == b"first\n"
                        with listener.accept()[0] as host, host.makefile("rb") as inputs:
                            host.settimeout(5)
                            assert inputs.readline() == b"owner\n"
                            os.write(terminal, b"owner\n")
                            assert inputs.readline() == b"owner\n"
                        assert events.read(1) == b"C"
                        os.kill(owner, signal.SIGINT)
                        assert events.read(1) == b"", "The directly launched engine survived cancellation"
                        with listener.accept()[0] as second, second.makefile("rb") as inputs:
                            second.settimeout(5)
                            inputs.readline()  # The second launcher is ready to read.
                            os.write(terminal, b"second\n")
                            assert inputs.readline() == b"second\n"
                    elif name == "terminal-isolated-input":
                        assert events.readline() == f"errno={errno.EIO}\n".encode()
                    elif name == "terminal-redirected-output":
                        assert events.read(1) == b"", "Launcher did not finish its terminal write"
                        output = b""
                        while b"engine progress" not in output:
                            assert select.select([terminal], [], [], 5)[0], "Missing terminal diagnostic"
                            output += os.read(terminal, 4096)
                    elif name.endswith("worker-interrupt"):
                        os.write(terminal, b"\x03")  # Ctrl+C
                        assert events.read(1) == b"", "Engine survived Ctrl+C"
                    elif name == "terminal-orphan-suspend":
                        # Ctrl+Z is discarded by the default disposition in
                        # this foreground job. Keep querying after delivery so
                        # a delayed suspension cannot race the engine's exit.
                        for _ in range(20):
                            os.write(terminal, b"\x1a")
                            gate.sendall(b"?")
                            assert events.read(1) == b"!", "Engine stopped in an orphaned foreground job"
                        gate.sendall(b"R")
                        assert events.read(1) == b"R"
                    else:
                        if name == "terminal-job-control":
                            os.write(terminal, b"\x1a")  # Ctrl+Z
                        elif not background:
                            os.killpg(owner, signal.SIGSTOP)
                        deadline = time.monotonic() + 3
                        while True:
                            states = subprocess.check_output(["ps", "-o", "stat=", "-p", f"{owner},{engine_pid}"]).split()
                            if len(states) == 2 and all(state.startswith(b"T") for state in states):
                                break
                            assert time.monotonic() < deadline, f"Client and engine did not both stop: {states}"
                            time.sleep(0.01)
                        if name == "terminal-background-engine-write":
                            output = b""
                            while select.select([terminal], [], [], 0)[0]:
                                output += os.read(terminal, 4096)
                            assert b"engine stderr marker" not in output
                        if name == "terminal-stopped-owner-death":
                            os.kill(owner, signal.SIGKILL)
                            assert events.read(1) == b"", "Stopped engine survived owner death"
                        else:
                            os.write(terminal, b"fg\n")
                            if name == "terminal-background-read":
                                os.write(terminal, b"resume\n")
                            gate.sendall(b"R")
                            assert events.read(1) == b"R", "Engine did not resume"
                            if name == "terminal-background-engine-write":
                                while b"engine stderr marker" not in output:
                                    assert select.select([terminal], [], [], 5)[0], "Missing resumed diagnostic"
                                    output += os.read(terminal, 4096)
                if name == "terminal-stopped-owner-death":
                    # An interactive shell can warn once about its stopped job.
                    os.write(terminal, b"exit 0\nexit 0\n")
                elif name != "terminal-orphan-suspend":
                    os.write(terminal, b"exit\n")
                deadline = time.monotonic() + 5
                while True:
                    done, status = os.waitpid(shell, os.WNOHANG)
                    if done:
                        shell = None
                        break
                    assert time.monotonic() < deadline, "Shell still waiting for foreground client"
                    time.sleep(0.01)
                assert os.WIFEXITED(status)
                if name.endswith("worker-interrupt"):
                    assert os.WEXITSTATUS(status) > 0
                else:
                    assert status == 0
            finally:
                os.close(terminal)
                if shell is not None:
                    if owner is not None:
                        try:
                            os.killpg(owner, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                    os.kill(shell, signal.SIGKILL)
                    os.waitpid(shell, 0)
        return

    if name == "signal-close-response":
        with engine_program("""
import os, signal, sys
request = sys.stdin.readline()
os.kill(os.getppid(), signal.SIGTERM)
assert sys.stdin.read() == ""
sys.stdout.write(request)
"""):
            client = new_client()
            previous = signal.signal(signal.SIGTERM, lambda *_: client.close())
            try:
                assert client.query_raw({"id": "accepted"}) == {"id": "accepted"}
                assert_closed(client)
                assert client.katago.returncode == 0
            finally:
                signal.signal(signal.SIGTERM, previous)
                client.close()
        return

    if name == "query-timeout":
        def deadline(signum, frame):
            raise TimeoutError("request deadline")

        previous = signal.signal(signal.SIGALRM, deadline)
        try:
            with engine_program("""
import json, os, signal, sys
first = json.loads(sys.stdin.readline())
os.kill(os.getppid(), signal.SIGALRM)
# Delay the original response until the caller retries or closes the session.
if sys.stdin.readline():
    print(json.dumps(first), flush=True)
"""):
                client = new_client()
                try:
                    with pytest.raises(TypeError):
                        client.query_raw({"invalid": object()})
                    shutdown = client._shutdown

                    def retry_before_cleanup():
                        # Schedule a waiting caller as soon as the failed
                        # exchange gives up the protocol, before cleanup.
                        with pytest.raises(ValueError, match="closed"):
                            bounded(lambda: client.query_raw({"id": "retry"}))
                        shutdown()

                    with patch.object(client, "_shutdown", side_effect=retry_before_cleanup):
                        with pytest.raises(TimeoutError, match="request deadline"):
                            client.query_raw({"id": "first"})
                    with pytest.raises(ValueError, match="closed"):
                        client.query_raw({"id": "second"})
                    assert_closed(client)
                finally:
                    client.close()
        finally:
            signal.signal(signal.SIGALRM, previous)
        return

    if name in ("interrupt-guard-creation", "interrupt-engine-creation"):
        import select

        become_child_subreaper()

        # Interrupt the real return to the caller, before STORE_ATTR can
        # register its Popen. Wait for readiness without consuming the PID.
        launched = []

        def at_return(frame, event, result):
            if event == "return" and frame.f_code is analysis._popen_posix.__code__ and result is not None:
                guard = "--guard-posix-group" in result.args
                if guard == (name == "interrupt-guard-creation"):
                    launched.append((result, result.stdin, result.stdout))
                    if guard:
                        assert select.select([result.stdout], [], [], 5)[0]
                    os.kill(os.getpid(), signal.SIGINT)
            return at_return

        previous = sys.gettrace()
        with engine_program("import sys; sys.stdin.read()"):
            try:
                sys.settrace(at_return)
                with pytest.raises(KeyboardInterrupt):
                    new_client()
            finally:
                sys.settrace(previous)
            # A retained Popen cannot reap itself via garbage collection.
            (child, stdin, stdout), = launched
            assert child.returncode is not None
            assert stdin.closed and stdout.closed
            with pytest.raises(ChildProcessError):
                os.waitpid(-1, os.WNOHANG)
        return

    if name == "retry-final-cleanup":
        # Interrupt after successful engine exit but before platform handles
        # are released. Retrying close must finish that same disposition.
        with engine_program("import sys; sys.stdin.read()"):
            client = new_client()

            def interrupt_cleanup():
                assert client.katago.returncode == 0
                signal.raise_signal(signal.SIGINT)

            with patch.object(client._group, "close", side_effect=interrupt_cleanup):
                with pytest.raises(KeyboardInterrupt):
                    client.close()
            assert not client.katago.stdout.closed
            client.close()
            assert_closed(client)
            client.close()
        return

    if name == "interrupt-final-reap":
        # Stop the guard itself to hold the final OS wait after the engine
        # exits. A cleanup interrupt must leave the guard with a live reaper.
        become_child_subreaper()
        with open(os.devnull, "wb") as sink, engine_program("import sys; sys.stdin.read()", stderr=sink):
            client = new_client()
            group = client._group
            guard = group.guard
            os.kill(guard.pid, signal.SIGSTOP)
            os.waitid(os.P_PID, guard.pid, os.WSTOPPED)
            finalizing, interrupted = Event(), Event()
            close_group = group.close

            def observe_close():
                finalizing.set()
                close_group()

            def interrupt_reap():
                try:
                    assert finalizing.wait(5)
                    os.kill(os.getpid(), signal.SIGINT)
                    return interrupted.wait(5)
                finally:
                    os.kill(guard.pid, signal.SIGCONT)

            with ThreadPoolExecutor(1) as worker:
                sender = worker.submit(interrupt_reap)
                with patch.object(group, "close", side_effect=observe_close):
                    with pytest.raises(KeyboardInterrupt):
                        client.close()
                interrupted.set()
                assert sender.result(timeout=6), "close waited for the stopped guard after SIGINT"
            # The caller may never retry. Observe reaping before another
            # close could collect the guard and obscure a missing owner.
            import time
            deadline = time.monotonic() + 5
            while guard.returncode is None:
                assert time.monotonic() < deadline, "Interrupted close abandoned its guard"
                time.sleep(0.01)
            client.close()
            assert_closed(client)
            assert guard.returncode == 0
            with pytest.raises(ChildProcessError):
                os.waitid(os.P_ALL, 0, os.WEXITED | os.WNOHANG | os.WNOWAIT)
            client.close()
        return

    if name == "lost-relay":
        import time

        become_child_subreaper()
        with engine_program("import sys\nfor line in sys.stdin: print(line, end='', flush=True)"):
            for cancel in (False, True):
                client = new_client()
                try:
                    assert client.query_raw({}) == {}
                    guard = client._group.guard.pid
                    children = Path(f"/proc/{guard}/task/{guard}/children").read_text().split()
                    relay, = (int(pid) for pid in children if os.getpgid(int(pid)) == os.getpgrp())
                    os.kill(relay, signal.SIGKILL)
                    deadline = time.monotonic() + 3
                    while Path(f"/proc/{relay}").exists():
                        assert time.monotonic() < deadline, "Guard did not reap the relay"
                        time.sleep(0.01)
                    assert client.query_raw({"id": 2}) == {"id": 2}
                    if cancel:
                        with pytest.raises(KeyboardInterrupt), client:
                            raise KeyboardInterrupt
                finally:
                    client.close()
                assert_closed(client)
                assert client.katago.returncode == (-signal.SIGKILL if cancel else 0)
                with pytest.raises(ChildProcessError):
                    os.waitpid(-1, os.WNOHANG)
        return

    if name in ("reap-diagnostics", "reap-cancelled-diagnostics"):
        become_child_subreaper()
        with engine_program("import sys; sys.stdin.readline(); print('{}', flush=True); sys.stdin.read()"):
            for _ in range(12):
                if name == "reap-cancelled-diagnostics":
                    with pytest.raises(KeyboardInterrupt), new_client() as client:
                        assert client.query_raw({}) == {}
                        raise KeyboardInterrupt
                    assert client.katago.returncode == -signal.SIGKILL
                else:
                    with new_client() as client:
                        assert client.query_raw({}) == {}
                assert_closed(client)
                with pytest.raises(ChildProcessError):
                    os.waitpid(-1, os.WNOHANG)
        return

    if name in ("inherited-stderr", "inherited-stderr-interrupt"):
        import time

        if sys.platform == "linux":
            become_child_subreaper()
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            listener.settimeout(5)
            tail = (
                "import os, socket; "
                f"gate = socket.create_connection({listener.getsockname()!r}); "
                "gate.sendall(os.getpid().to_bytes(8, 'big')); gate.settimeout(10); data = gate.recv(1); "
                "os.write(2, b'tail diagnostic'); gate.sendall(data)"
            )
            with engine_program(f"""
import subprocess, sys
subprocess.Popen([sys.executable, "-c", {tail!r}], stdin=subprocess.DEVNULL,
                 stdout=subprocess.DEVNULL, start_new_session=True)
sys.stdin.read()
sys.stderr.buffer.write(b'final engine diagnostic')
"""):
                client = new_client()
                with listener.accept()[0] as gate:
                    gate.settimeout(5)
                    tail_pid = int.from_bytes(gate.recv(8, socket.MSG_WAITALL), "big")
                    if name.endswith("-interrupt"):
                        group = client._group
                        status = group.guard.stdout

                        class InterruptRetirement(StreamProxy):
                            def read(self, *args):
                                if group.tail:
                                    signal.raise_signal(signal.SIGINT)
                                return self.stream.read(*args)

                        with patch.object(group.guard, "stdout", InterruptRetirement(status)):
                            with pytest.raises(KeyboardInterrupt):
                                client.close()
                        assert not status.closed, "Lost the pending group retirement acknowledgement"
                    bounded(client.close)
                    assert_closed(client)
                    assert client.katago.returncode == 0
                    os.write(2, b"|close returned|")
                    gate.sendall(b"R")
                    assert gate.recv(1) == b"R", "Detached tail must survive graceful close"
                    if sys.platform == "linux":
                        assert os.waitpid(tail_pid, 0) == (tail_pid, 0)
                        # Allow asynchronous reaping, but never reap an internal
                        # helper in the test and thereby hide a library leak.
                        deadline = time.monotonic() + 3
                        while True:
                            try:
                                os.waitid(os.P_ALL, 0, os.WEXITED | os.WNOHANG | os.WNOWAIT)
                            except ChildProcessError:
                                break
                            assert time.monotonic() < deadline, "Unreaped diagnostic helper"
                            time.sleep(0.01)
        return

    if name == "legacy-closed-stderr":
        engine = directory / "engine"
        engine.write_text("#!/bin/sh\nread -r request\nprintf diagnostic >&2\nprintf '{}\\n'\n")
        engine.chmod(0o755)
        read_fd, write_fd = os.pipe()
        os.close(read_fd)
        saved = os.dup(2)
        try:
            os.dup2(write_fd, 2)
            with analysis.KataGo(str(engine), "", "") as client:
                assert client.query_raw({}) == {}
            assert client.katago.returncode == 0
        finally:
            os.dup2(saved, 2)
            os.close(saved)
            os.close(write_fd)
        return

    if name in ("ignored-suspend", "blocked-suspend"):
        os.setpgid(0, 0)
        if name == "ignored-suspend":
            signal.signal(signal.SIGTSTP, signal.SIG_IGN)

        def timed_out(sig, frame):
            raise TimeoutError("Engine stopped while the owner kept running")

        signal.signal(signal.SIGALRM, timed_out)
        with engine_program("import sys\nfor line in sys.stdin: print(line, end='', flush=True)"):
            with new_client() as client:
                assert client.query_raw({}) == {}
                signal.alarm(3)
                try:
                    for i in range(50):
                        os.killpg(os.getpgrp(), signal.SIGTSTP)
                        assert client.query_raw({"id": i}) == {"id": i}
                finally:
                    signal.alarm(0)
        return

    if name.startswith("handled-"):
        # Only this controller and its job receive the signal. Recording it in
        # the owner keeps the query alive until the engine itself handles it.
        os.setpgid(0, 0)
        signum = getattr(signal, name.removeprefix("handled-"))
        received = []
        signal.signal(signum, lambda sig, frame: received.append(sig))
        with engine_program(f"""
import os, signal, sys
def finish(sig, frame):
    print(sig, flush=True)
    sys.exit(0)

# Keep the launcher alive until its engine exits. Signalling the launcher
# alone would leave the active query waiting in its child.
signal.signal({int(signum)}, signal.SIG_IGN)
engine = os.fork()
if engine:
    sys.exit(os.waitpid(engine, 0)[1] != 0)
signal.signal({int(signum)}, finish)
sys.stdin.readline()
signal.alarm(4)  # Bound failure if the isolated engine misses the signal.
os.killpg({os.getpgrp()}, {int(signum)})
signal.pause()
"""):
            with new_client() as client:
                assert client.query_raw({}) == signum
                assert received == [signum]
            assert_closed(client)
            assert client.katago.returncode == 0
        return

    if name in ("group-termination", "stopped-engine-cancel", "stopped-engine-owner-death"):
        import time

        if name == "stopped-engine-owner-death" and sys.platform == "linux":
            # A service manager can adopt the children in the same session.
            # Their group then stays non-orphaned and gets no implicit SIGCONT.
            become_child_subreaper()

        # The connection stays open for as long as the launcher-created engine
        # lives, even after the owner and its protocol reader have disappeared.
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            listener.settimeout(8)
            engine = directory / "engine"
            engine.write_text(
                "import os, socket, sys\nsys.stdin.readline()\n"
                f"with socket.create_connection({listener.getsockname()!r}) as gate:\n"
                "    gate.sendall(f'{os.getpid()}\\n'.encode())\n"
                "    gate.recv(1)\n"
            )
            launcher = directory / "katago"
            launcher.write_text('#!/bin/sh\n"$3" "$5"\n')
            launcher.chmod(0o755)
            program = (
                "import sys; sys.path.insert(0, sys.argv[1]); "
                "from query_analysis_engine_example import KataGo; "
                "client = KataGo(sys.argv[2], sys.executable, sys.argv[3])\n"
                "try: client.query_raw({})\n"
                "except KeyboardInterrupt:\n"
                "    assert client.katago.returncode < 0\n"
                "    assert client.katago.stdin.closed and client.katago.stdout.closed\n"
            )
            with subprocess.Popen(
                [sys.executable, "-c", program, str(Path(analysis.__file__).parent), str(launcher), str(engine)],
                start_new_session=name == "group-termination",
            ) as owner:
                try:
                    with listener.accept()[0] as gate, gate.makefile("rb") as events:
                        gate.settimeout(5)
                        engine_pid = int(events.readline())
                        if name == "group-termination":
                            os.killpg(owner.pid, signal.SIGTERM)
                            assert owner.wait(timeout=5) == -signal.SIGTERM
                            assert events.read(1) == b"", "Engine survived termination of the owner group"
                        else:
                            group = os.getpgid(engine_pid)
                            assert group != os.getpgid(owner.pid)
                            os.killpg(group, signal.SIGSTOP)
                            try:
                                deadline = time.monotonic() + 5
                                while not subprocess.check_output(
                                    ["ps", "-o", "stat=", "-p", str(engine_pid)]
                                ).strip().startswith(b"T"):
                                    assert time.monotonic() < deadline, "Engine did not stop"
                                    time.sleep(0.01)
                                cancel = name == "stopped-engine-cancel"
                                os.kill(owner.pid, signal.SIGINT if cancel else signal.SIGKILL)
                                assert owner.wait(timeout=5) == (0 if cancel else -signal.SIGKILL)
                                assert events.read(1) == b"", "Stopped engine survived cleanup"
                            except BaseException:
                                # Rescue a pre-fix guard so test failure cannot leak the group.
                                try:
                                    os.killpg(group, signal.SIGCONT)
                                except ProcessLookupError:
                                    pass
                                raise
                finally:
                    owner.kill()
        return

    if name.startswith("interrupt-wrapper-"):
        shared = name.startswith("interrupt-wrapper-shared-")
        concurrent_close = name == "interrupt-wrapper-shared-close-exited"
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            listener.settimeout(10)
            engine = directory / "engine.py"
            engine.write_text(
                "import socket, sys\n"
                "sys.stdin.buffer.read(1)\n"
                f"with socket.create_connection({listener.getsockname()!r}, timeout=10) as gate:\n"
                "    gate.settimeout(None)\n"
                "    if gate.recv(1): gate.sendall(b'R')\n"  # Hold stdout until released or killed.
            )
            if os.name == "nt":
                wrapper = directory / "katago.cmd"
                wrapper.write_text('@start "" /b %3 %5\n' if name.endswith("-exited") else "@%3 %5\n")
            else:
                wrapper = directory / "katago"
                command = 'exec 3<&0\n"$3" "$5" <&3 &' if name.endswith("-exited") else '"$3" "$5"'
                wrapper.write_text(f'#!/bin/sh\n{command}\nexit $?\n')
                wrapper.chmod(0o755)

            cancelled = Event()
            rescued = Event()
            engine_gone = Event()
            engine_released = Event()

            launcher_exited = Event()
            waiting_for_close = Event()

            def interrupt_when_engine_has_request():
                with listener.accept()[0] as gate:
                    if name.endswith("-exited"):
                        client.katago.wait(timeout=5)
                    if concurrent_close:
                        launcher_exited.set()
                        assert waiting_for_close.wait(5)
                    if os.name == "nt":
                        interrupt_main()
                    else:
                        os.kill(os.getpid(), signal.SIGINT)
                    if not cancelled.wait(5):
                        rescued.set()
                    elif shared:
                        # A launcher in the shared job may already have exited.
                        # Its descendant can still hold stdout during cancellation.
                        gate.settimeout(3)
                        gate.sendall(b'R')
                        if gate.recv(1) == b'R':
                            engine_released.set()
                    else:
                        # The engine is blocked in recv(). Keep our end open until
                        # its death closes the connection independently of test cleanup.
                        gate.settimeout(3)
                        try:
                            if not gate.recv(1):
                                engine_gone.set()
                        except ConnectionResetError:
                            engine_gone.set()
                        except socket.timeout:
                            pass

            # Pass the fixture interpreter and script in the -config/-model slots.
            with analysis.KataGo(str(wrapper), sys._base_executable, str(engine), share_terminal=shared) as client:
                sender = Thread(target=interrupt_when_engine_has_request)
                sender.start()
                try:
                    with pytest.raises(KeyboardInterrupt):
                        if concurrent_close:
                            # Only the worker closes stdin, releasing the engine's
                            # first read. Interrupt the main thread inside its wait.
                            wait_result = analysis.Future.result

                            def wait_for_owner(result):
                                waiting_for_close.set()
                                return wait_result(result)

                            worker = Thread(target=client.close)
                            worker.start()
                            assert launcher_exited.wait(5)
                            with patch.object(analysis.Future, "result", wait_for_owner):
                                client.close()
                        else:
                            payload = "x" * (2 * 1024 * 1024) if name.endswith("-write") else "small"
                            client.query_raw({"payload": payload})
                    if concurrent_close:
                        worker.join(timeout=5)
                        assert not worker.is_alive()
                    assert_closed(client)
                    if not name.endswith("-exited"):
                        assert client.katago.returncode != 0
                finally:
                    cancelled.set()
                    sender.join()
            assert not rescued.is_set(), "Cancellation waited for the wrapper's child to close stdout"
            if shared:
                assert engine_released.is_set(), "Cancellation reached a descendant in the shared shell job"
            else:
                assert engine_gone.is_set(), "The engine survived cancellation of its wrapper"
        return

    if name in ("example-result", "live-result"):
        # logAllResponses emits the same large response to stderr before stdout.
        with engine_program("""
import json, sys
sys.stdin.readline()
response = json.dumps({"payload": "x" * 131072})
print("Response: " + response, file=sys.stderr, flush=True)
print(response, flush=True)
sys.stdin.read()
"""):
            if name == "live-result":
                client = new_client()
                try:
                    print(client.query_raw({}), flush=True)
                finally:
                    bounded(client.close)
                assert_closed(client)
            else:
                argv = [str(Path(analysis.__file__)), "-katago-path", "test-engine",
                        "-config-path", "test-config", "-model-path", "test-model"]
                with patch.object(sys, "argv", argv):
                    runpy.run_path(analysis.__file__, run_name="__main__")
        return

    if name.startswith("output-"):
        print("start")  # Leave the first record in stdout's buffer.
        with engine_program("import os; os.write(2, b'diagnostic \\xff\\n')"):
            with new_client():
                pass
        print("result", flush=True)
        return

    if name == "interrupt-during-use":
        program = "import sys; sys.stderr.buffer.write(b'x' * 2097152)"
        if os.name == "posix":
            # Native engines may use the default SIGPIPE disposition on stderr.
            program = "import signal; signal.signal(signal.SIGPIPE, signal.SIG_DFL); " + program
        with output_connection(name) as (reader, sink), engine_program(program, stderr=sink):
            with pytest.raises(KeyboardInterrupt):
                with new_client() as client:
                    assert reader.read(1) == b"x"
                    print("score", flush=True)
                    raise KeyboardInterrupt
            assert_closed(client)
            if os.name == "posix":
                assert client.katago.returncode == -signal.SIGKILL
            else:
                assert client.katago.returncode != 0
        return

    if name.startswith(("interrupt-full-", "atexit-interrupt", "interrupt-query-")):
        # Stall diagnostics after the operation under test has started.
        if name == "interrupt-query-worker":
            # Acknowledge the request. The interrupt follows stdin EOF from
            # main-thread close(), while the worker still owns the response.
            program = "import os, sys; sys.stdin.readline(); os.write(2, b'q'); sys.stdin.read(); "
        elif name == "interrupt-query-read":
            program = "import sys; sys.stdin.readline(); sys.stdout.write('{'); sys.stdout.flush(); "
        elif name == "interrupt-query-write":
            program = "import sys; sys.stdin.buffer.read(1); "
        else:
            program = "import os, sys; sys.stdin.read(); "
            if name == "atexit-interrupt-after-stdout-eof":
                program += "os.close(1); "
        program += "sys.stderr.buffer.write(b'x' * 2097152)"
        with ExitStack() as fixtures:
            reader, sink = fixtures.enter_context(output_connection(name))
            fixtures.enter_context(engine_program(program, stderr=sink))
            client = new_client()
            closed = Event()
            rescued = Event()

            def interrupt_close():
                assert reader.read(1) == b"x"
                if os.name == "posix":
                    os.kill(os.getpid(), signal.SIGINT)
                else:
                    interrupt_main()
                if not closed.wait(5):
                    rescued.set()
                    client.katago.kill()

            if name == "interrupt-query-worker":
                workers = fixtures.enter_context(ThreadPoolExecutor(1))
                query = workers.submit(client.query_raw, {})
                assert reader.read(1) == b"q"
            sender = Thread(target=interrupt_close, daemon=True)
            sender.start()

            def verify_interrupt():
                try:
                    with pytest.raises(KeyboardInterrupt):
                        if name == "interrupt-query-worker":
                            client.close()
                        elif name.startswith("interrupt-query-"):
                            client.query_raw({"payload": "x" * (2 * 1024 * 1024)})
                        else:
                            client.close()
                    assert_closed(client)
                    assert client.katago.returncode != 0
                    if name == "interrupt-query-worker":
                        assert isinstance(query.exception(timeout=5), (RuntimeError, KeyboardInterrupt, OSError))
                    assert not rescued.is_set(), "Only the watchdog ended the wait"
                    print("interrupted and closed", flush=True)
                finally:
                    closed.set()
                    sender.join(timeout=5)

            if name.startswith("atexit-"):
                atexit.register(fixtures.pop_all().close)
                atexit.register(verify_interrupt)
            else:
                verify_interrupt()
        return

    if name == "round-trip":
        with engine_program("""
import json, sys
for line in sys.stdin:
    print('  ', flush=True)
    print(json.dumps({'request': json.loads(line)}), flush=True)
sys.stderr.buffer.write(b'diagnostic \\xff\\n')
sys.stderr.write('final diagnostic without newline')
"""):
            client = new_client()
            class ShortWrite(StreamProxy):
                def write(self, data):
                    return self.stream.write(data[:17])

            client.katago.stdin = ShortWrite(client.katago.stdin)
            board = sgfmill.boards.Board(9)
            board.play(0, 0, "b")
            result = bounded(lambda: client.query(board, [("w", None)], 6.5, max_visits=2))
            assert result["request"] == {
                "id": "0", "moves": [["w", "pass"]], "initialStones": [["b", "A1"]],
                "rules": "Chinese", "komi": 6.5, "boardXSize": 9, "boardYSize": 9,
                "includePolicy": True, "maxVisits": 2,
            }
            assert bounded(lambda: client.query_raw({"id": "second"})) == {"request": {"id": "second"}}
            bounded(client.close)
            assert_closed(client)
        return

    if name in ("eof-zero", "eof-nonzero", "stdout-eof-alive"):
        ending = ("os.close(1); sys.stdin.read(); import time; time.sleep(60)" if name == "stdout-eof-alive"
                  else f"sys.exit({7 if name == 'eof-nonzero' else 0})")
        with engine_program("import os, sys\nsys.stdin.readline()\n" + ending):
            client = new_client()

            def query_in_context():
                with client:
                    client.query_raw({"id": "eof"})

            with pytest.raises(RuntimeError, match="KataGo closed stdout before returning a response"):
                bounded(query_in_context)
            if name == "stdout-eof-alive":
                assert client.katago.returncode != 0, "Failed query left the engine running"
            assert_closed(client)
        return

    if name == "stderr-eof-alive":
        with engine_program("""
import os, sys
os.close(2)
for line in sys.stdin:
    print('{"id": "ok"}', flush=True)
"""):
            client = new_client()
            assert bounded(lambda: client.query_raw({})) == {"id": "ok"}
            assert client.katago.poll() is None
            bounded(client.close)
            assert_closed(client)
        return

    if name == "buffered-response":
        with engine_program("import sys\nsys.stdin.readline()\nprint('{\"id\": \"buffered\"}', flush=True)\nsys.exit(7)"):
            client = new_client()

            class WaitAfterWrite(StreamProxy):
                def write(self, data):
                    written = self.stream.write(data)
                    assert client.katago.wait(timeout=5) == 7
                    return written

            # A real response is buffered before the client inspects process state.
            client.katago.stdin = WaitAfterWrite(client.katago.stdin)
            assert bounded(lambda: client.query_raw({})) == {"id": "buffered"}
            bounded(client.close)
            assert_closed(client)
        return

    if name == "worker-shutdown":
        ready = Event()
        marker = directory / "queued-result"
        program = f"""
import pathlib, sys
sys.stdin.readline()
print('{{"id": "ok"}}', flush=True)
sys.stdin.read()
sys.stdout.buffer.write(b'x' * (2 * 1024 * 1024))
sys.stdout.buffer.flush()
pathlib.Path({str(marker)!r}).write_text("done")
"""

        def finish_after_main():
            with engine_program(program):
                with new_client() as client:
                    ready.set()
                    main_thread().join(timeout=5)
                    assert not main_thread().is_alive()
                    assert client.query_raw({}) == {"id": "ok"}
                assert_closed(client)
                assert client.katago.returncode == 0
                print("closed", flush=True)

        Thread(target=finish_after_main).start()
        assert ready.wait(5)
        return  # Interpreter shutdown waits for the non-daemon worker.

    if name in ("concurrent-close", "cancel-during-close"):
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            listener.settimeout(5)
            connect = f"socket.create_connection({listener.getsockname()!r}, timeout=10)"
            tail = f"import socket; gate = {connect}; gate.sendall(gate.recv(1))"
            with engine_program(f"""
import socket, subprocess, sys
subprocess.Popen([sys.executable, "-c", {tail!r}], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
sys.stdin.read()
with {connect} as gate:
    gate.recv(1)  # Keep graceful shutdown pending until released or cancelled.
"""):
                client = new_client()
                with listener.accept()[0] as descendant, ThreadPoolExecutor(2) as workers:
                    descendant.settimeout(5)
                    worker_close = workers.submit(client.close)
                    with listener.accept()[0] as engine:
                        entered = Event()

                        def exit_context():
                            with client:
                                entered.set()
                                if name == "cancel-during-close":
                                    raise KeyboardInterrupt

                        context_exit = workers.submit(exit_context)
                        assert entered.wait(5)
                        if name == "concurrent-close":
                            # Neither caller can finish before the engine is released.
                            try:
                                with pytest.raises(FutureTimeout):
                                    context_exit.result(timeout=0.1)
                            finally:
                                engine.sendall(b"F")
                            context_exit.result(timeout=5)
                        else:
                            with pytest.raises(KeyboardInterrupt):
                                context_exit.result(timeout=5)
                    worker_close.result(timeout=5)
                    assert_closed(client)
                    if name == "concurrent-close":
                        descendant.sendall(b"R")
                        assert descendant.recv(1) == b"R", "Graceful close killed the same-group descendant"
                    else:
                        try:
                            assert descendant.recv(1) == b"", "Descendant survived cancellation"
                        except ConnectionResetError:
                            pass  # Windows reports a reset when the job is killed.
        return

    if name == "drain-and-close":
        marker = directory / "finished"
        with engine_program(f"""
import pathlib, sys
sys.stdin.readline()
print('{{"id": "ok"}}', flush=True)
sys.stdin.read()
# Exceed a pipe buffer after stdin EOF; close must drain this queued output.
sys.stdout.write('x' * (2 * 1024 * 1024))
sys.stdout.flush()
sys.stderr.buffer.write(b'diagnostic \\xff\\n')
# Exceed a pipe buffer and preserve diagnostics following the invalid byte.
sys.stderr.buffer.write(b'x' * (256 * 1024) + b'\\n')
sys.stderr.write('queued work completed\\n')
pathlib.Path({str(marker)!r}).write_text('done')
"""):
            client = new_client()
            assert bounded(lambda: client.query_raw({})) == {"id": "ok"}
            bounded(client.close)
            assert_closed(client)
            assert client.katago.returncode == 0
            assert marker.read_text() == "done"
            bounded(client.close)
            assert_closed(client)
        return

    if name in ("legacy-broken-pipe", "file-size-limit"):
        # A native child keeps the signal dispositions established at exec.
        engine = directory / "engine"
        write_result = "printf response" if name == "legacy-broken-pipe" else 'printf log > "$3"'
        engine.write_text("#!/bin/sh\nIFS= read -r request || exit 1\n" + write_result + "\n")
        engine.chmod(0o755)
        if name == "file-size-limit":
            import resource
            _, hard_limit = resource.getrlimit(resource.RLIMIT_FSIZE)
            resource.setrlimit(resource.RLIMIT_FSIZE, (0, hard_limit))
        with analysis.KataGo(str(engine), str(directory / "log"), "") as client:
            if name == "legacy-broken-pipe":
                client.katago.stdout.close()
            client.katago.stdin.write(b"request\n")
            client.katago.stdin.flush()
            expected = signal.SIGPIPE if name == "legacy-broken-pipe" else signal.SIGXFSZ
            assert client.katago.wait(timeout=5) == -expected
        assert_closed(client)
        return

    if name == "closed-stdout":
        read_fd, write_fd = os.pipe()
        os.close(read_fd)
        with io.TextIOWrapper(os.fdopen(write_fd, "wb", buffering=0),
                              encoding="cp949", write_through=True) as sink:
            with redirect_stdout(sink):
                exercise("drain-and-close", directory)
        return

    if name.startswith("startup-error-"):
        # Fill the actual stderr sink before launch. Once the engine exits its
        # diagnostic is queued in the forwarder, but cannot reach the caller.
        from threading import Timer
        with output_connection(name) as (reader, sink):
            fd = sink.fileno()
            os.set_blocking(fd, False)
            padding = 0
            try:
                for chunk in (b"x" * 4096, b"x"):
                    try:
                        while True:
                            padding += os.write(fd, chunk)
                    except BlockingIOError:
                        pass
            finally:
                os.set_blocking(fd, True)
            error = b"cannot load model\n"
            during_close = name in ("startup-error-during-close", "startup-error-close-live")
            after_request = name == "startup-error-after-request" or during_close
            program = ("import sys; sys.stdin.buffer.readline(); " if after_request else "")
            if during_close:
                program += "sys.stdin.read(); "
            program += f"import os; os.write(2, {error!r}); "
            program += "os.close(1); import time; time.sleep(60)" if name.endswith("-live") else "os._exit(7)"
            with engine_program(program, stderr=sink):
                client = new_client()
                if not after_request:
                    assert client.katago.wait(timeout=5) == 7
                if name == "startup-error-interrupt":
                    # An unavailable log consumer must not prevent Ctrl+C.
                    sender = Timer(0.1, os.kill, args=(os.getpid(), signal.SIGINT))
                    sender.start()
                    try:
                        with pytest.raises(KeyboardInterrupt):
                            client.query_raw({})
                    finally:
                        sender.join()
                else:
                    # Release the full sink only once the flush is in flight.
                    # The independent guard must deliver the queued diagnostic.
                    request_flush = client._group.request_diagnostic_flush

                    def start_flush():
                        ack = request_flush()
                        assert reader.read(padding) == b"x" * padding
                        return ack

                    def failing_query():
                        with pytest.raises(RuntimeError if after_request else BrokenPipeError) as failure:
                            client.query_raw({})
                        if after_request:
                            assert "closed stdout before returning a response" in str(failure.value)

                    with patch.object(client._group, "request_diagnostic_flush", side_effect=start_flush) as flush:
                        if during_close:
                            # Start close once the entire request is on the pipe.
                            # The engine reports its error only after stdin EOF.
                            reading = Event()

                            class ResponseReader(StreamProxy):
                                def readline(self):
                                    reading.set()
                                    return self.stream.readline()

                            client.katago.stdout = ResponseReader(client.katago.stdout)
                            with ThreadPoolExecutor(1) as workers:
                                query = workers.submit(failing_query)
                                assert reading.wait(5)
                                client.close()
                                query.result(timeout=5)
                        else:
                            failing_query()
                    if not flush.called:
                        assert reader.read(padding) == b"x" * padding
                assert_closed(client)
                if name.endswith("-live"):
                    assert client.katago.returncode == -signal.SIGKILL
                else:
                    assert client.katago.returncode == 7
            sink.close()
            if name != "startup-error-interrupt":
                assert reader.read() == error
        return

    if name == "broken-stdin":
        with engine_program("import sys\nsys.stdin.readline()\nsys.exit(0)"):
            client = new_client()
            client.katago.stdin.write(b"first\n")
            client.katago.stdin.flush()
            client.katago.wait(timeout=5)
            with pytest.raises(OSError) as raised:
                client.katago.stdin.write(b"unread")
            assert raised.value.errno in (errno.EPIPE, errno.EINVAL)
            bounded(client.close)
            assert_closed(client)
        return

    if name in ("cleanup-read-error", "cleanup-interrupt"):
        with engine_program("import sys\nsys.stdin.read()\nsys.stdout.write('x' * (2 * 1024 * 1024))\nsys.stdout.flush()"):
            client = new_client()
            failure = OSError("read failed") if name == "cleanup-read-error" else KeyboardInterrupt()

            class FailingRead(StreamProxy):
                def read(self, *args):
                    raise failure

            client.katago.stdout = FailingRead(client.katago.stdout)
            with pytest.raises(type(failure)) as raised:
                bounded(client.close)
            assert raised.value is failure
            assert_closed(client)
            assert client.katago.returncode != 0, "Failed drain must stop the blocked child"
        return

    if name in ("malformed-json", "example-error", "generator-error"):
        with engine_program("import sys\nfor line in sys.stdin:\n    print('not json', flush=True)") as children:
            with pytest.raises(json.JSONDecodeError):
                if name == "example-error":
                    argv = [str(Path(analysis.__file__)), "-katago-path", "test-engine",
                            "-config-path", "test-config", "-model-path", "test-model"]
                    with patch.object(sys, "argv", argv):
                        bounded(lambda: runpy.run_path(analysis.__file__, run_name="__main__"))
                elif name == "generator-error":
                    with patch.object(genrandomposes, "random", random.Random(13)):
                        bounded(lambda: genrandomposes.main(
                            "test-engine", "test-config", "test-model", 0, 1, str(directory / "positions")))
                else:
                    client = new_client()
                    try:
                        bounded(lambda: client.query_raw({}))
                    finally:
                        bounded(client.close)
            assert len(children) == 1
            assert children[0].returncode == 0, "Caller did not wait for graceful shutdown"
            assert children[0].stdin.closed and children[0].stdout.closed
            if name == "malformed-json":
                assert_closed(client)
            assert len(threads()) == 1, "Caller left a worker running"
        return

    raise AssertionError(name)


@pytest.mark.parametrize("case", CASES)
def test_analysis_client_lifecycle(case, tmp_path):
    encoding = case.removeprefix("output-") if case.startswith("output-") else "utf-8"
    completed = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), case, str(tmp_path)],
        env={**os.environ, "PYTHONIOENCODING": encoding + ":strict"},
        capture_output=True, timeout=25,
    )
    assert completed.returncode == 0, completed.stderr.decode(errors="replace")
    _, marker, diagnostics = completed.stderr.partition(FIXTURE_START)
    assert marker
    stdout = completed.stdout.decode(encoding)
    if case.startswith("no-fd-"):
        assert diagnostics.splitlines() == ([] if "2" in case else [b"engine diagnostic"])
    if case in ("inherited-stderr", "inherited-stderr-interrupt"):
        assert diagnostics == b"final engine diagnostic|close returned|tail diagnostic"
    if case.startswith(("interrupt-full-", "atexit-interrupt", "interrupt-query-")):
        # Python reports atexit callback failures without changing its exit code.
        assert stdout.splitlines() == ["interrupted and closed"], diagnostics.decode(errors="replace")
    if case == "worker-shutdown":
        assert stdout.splitlines() == ["closed"], diagnostics.decode(errors="replace")
        assert (tmp_path / "queued-result").read_text() == "done"
    if case == "interrupt-during-use":
        assert stdout.splitlines() == ["score"]
    if case.startswith("output-"):
        assert stdout.splitlines() == ["start", "result"]
        assert diagnostics == b"diagnostic \xff\n"
    if case in ("example-result", "live-result"):
        response = {"payload": "x" * 131072}
        assert diagnostics.decode().splitlines() == ["Response: " + json.dumps(response)]
        assert str(response) in stdout.splitlines()
        if case == "example-result":
            assert stdout.splitlines()[-2:] == ["Query result: ", str(response)]
    if case == "round-trip":
        assert diagnostics.splitlines() == [b"diagnostic \xff", b"final diagnostic without newline"]
    if case in ("drain-and-close", "closed-stdout"):
        assert diagnostics.splitlines() == [
            b"diagnostic \xff", b"x" * (256 * 1024), b"queued work completed",
        ]


def test_interrupt_during_process_creation():
    with engine_program("import time; time.sleep(60)") as children:
        popen = subprocess.Popen

        def interrupt_before_return(*args, **kwargs):
            child = popen(*args, **kwargs)
            # Process creation has succeeded, but the client has no Popen result yet.
            if "--launch-in-job" in args[0] or "test-engine" in args[0]:
                interrupt_main()
            return child

        with patch.object(subprocess, "Popen", side_effect=interrupt_before_return):
            with pytest.raises(KeyboardInterrupt):
                analysis.KataGo("test-engine", "", "", share_terminal=os.name == "posix")
        child, = children
        assert child.wait(timeout=2) != 0
        assert child.stdin.closed and child.stdout.closed


@pytest.mark.skipif(os.name == "posix", reason="POSIX supports shared terminal jobs")
def test_reject_shared_terminal():
    with pytest.raises(ValueError, match="share_terminal requires POSIX"):
        analysis.KataGo("test-engine", "", "", share_terminal=True)


@pytest.mark.skipif(os.name != "nt", reason="Windows engine handle handoff")
def test_interrupt_after_opening_engine_handle():
    import _winapi

    open_process = _winapi.OpenProcess
    opened = []

    def interrupt_after_open(*args):
        handle = open_process(*args)
        opened.append(handle)
        interrupt_main()
        return handle

    with engine_program("import sys; sys.stdin.read()") as children:
        with patch.object(_winapi, "OpenProcess", side_effect=interrupt_after_open):
            with pytest.raises(KeyboardInterrupt) as interrupted:
                new_client()
        # Keep the exception (including the launch frame) and Popen alive.
        assert interrupted.value is not None
        child, = children
        assert child._handle.closed and child.returncode is not None
        engine, = opened
        with pytest.raises(OSError) as invalid:
            os.get_handle_inheritable(engine)
        assert invalid.value.winerror == 6  # ERROR_INVALID_HANDLE


def windows_owner_at_launch(stage):
    def pause(pid):
        print(pid, flush=True)
        sys.stdin.buffer.read(1)
        raise RuntimeError("Test controller released the owner")

    with engine_program("import time; time.sleep(60)") as children:
        assign = analysis._assign_job

        def assign_at_boundary(job, process):
            if stage == "created":
                pause(children[0].pid)
            assigned = assign(job, process)
            if assigned and stage == "assigned":
                pause(children[0].pid)
            return assigned

        with patch.object(analysis, "_assign_job", side_effect=assign_at_boundary), new_client() as client:
            pause(client.katago.pid)


@pytest.mark.skipif(os.name != "nt", reason="Windows job and process handles")
@pytest.mark.parametrize("stage", ["created", "assigned", "running"])
def test_windows_owner_death_during_launch(stage):
    import _winapi
    # Keep an independent process handle open across the owner's death. This
    # also lets the test rescue a leaked suspended launcher on a broken build.
    # A Windows venv python.exe is itself a launcher. Start the interpreter
    # directly so even a failure before the rendezvous can clean up the owner.
    with subprocess.Popen(
        [sys._base_executable, str(Path(__file__).resolve()), "--windows-owner", stage],
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
    ) as owner:
        try:
            child_pid = int(bounded(owner.stdout.readline))
            access = _winapi.SYNCHRONIZE | 1  # PROCESS_TERMINATE
            child = _winapi.OpenProcess(access, False, child_pid)
            try:
                assert _winapi.WaitForSingleObject(child, 0) == _winapi.WAIT_TIMEOUT
                owner.kill()
                owner.wait(timeout=5)
                assert _winapi.WaitForSingleObject(child, 5000) == _winapi.WAIT_OBJECT_0, (
                    f"Child survived forceful owner termination at {stage}"
                )
            finally:
                if _winapi.WaitForSingleObject(child, 0) == _winapi.WAIT_TIMEOUT:
                    _winapi.TerminateProcess(child, 1)
                _winapi.CloseHandle(child)
        finally:
            owner.kill()


if __name__ == "__main__":
    if sys.argv[1] == "--windows-owner":
        windows_owner_at_launch(sys.argv[2])
        sys.exit(0)
    # Import-time warnings from dependencies also use the controller's stderr.
    sys.stderr.buffer.write(FIXTURE_START)
    sys.stderr.buffer.flush()
    exercise(sys.argv[1], Path(sys.argv[2]))
