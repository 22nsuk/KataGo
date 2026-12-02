"""Exercise client lifecycle with real child processes, without a neural network.

Each case runs in its own bounded controller. The controller also bounds product
calls and owns child cleanup, so a pre-fix EOF loop cannot leak a test process.
"""

from contextlib import contextmanager, redirect_stdout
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
from threading import Event, Thread, enumerate as threads
from unittest.mock import patch

import pytest
import sgfmill.boards

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import genrandomposes
import query_analysis_engine_example as analysis


if not __debug__:
    raise RuntimeError("Run the lifecycle verifier without Python optimization; its checks require assertions.")


CASES = (
    "round-trip", "eof-zero", "eof-nonzero", "stdout-eof-alive",
    "stderr-eof-alive", "buffered-response", "drain-and-close",
    "broken-stdin", "malformed-json", "cleanup-read-error",
    "cleanup-interrupt", "closed-log-pipe", "interrupt-reader-join",
    "interrupt-full-pipe",
    pytest.param("interrupt-full-socket", marks=pytest.mark.skipif(os.name != "posix", reason="POSIX socket stdout")),
    "example-result", "live-result", "log-cp1250", "log-cp1251",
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
def engine_program(program):
    """Replace only the launch command; keep actual pipes, reads, waits and threads."""
    popen = subprocess.Popen
    children = []
    prior_threads = set(threads())

    def launch(command, **kwargs):
        if command[0] != "test-engine":
            return popen(command, **kwargs)
        assert command[1] == "analysis"
        # The Windows venv launcher holds the pipes open after the child closes
        # them. Start the stdlib-only engine fixture directly so it owns EOF.
        executable = sys._base_executable if sys.platform == "win32" else sys.executable
        child = popen([executable, "-u", "-c", program], **kwargs)
        children.append(child)
        return child

    try:
        with patch.object(subprocess, "Popen", side_effect=launch):
            yield children
    finally:
        # This is test cleanup after assertions, never evidence of product cleanup.
        for child in children:
            if child.poll() is None:
                child.kill()
            child.wait(timeout=5)
            for stream in (child.stdin, child.stdout, child.stderr):
                try:
                    stream.close()
                except BrokenPipeError:
                    pass
        for thread in set(threads()) - prior_threads:
            thread.join(timeout=5)
            assert not thread.is_alive(), "Test-owned thread did not stop"


def new_client():
    return analysis.KataGo("test-engine", "test-config", "test-model")


def assert_closed(client):
    assert client.katago.returncode is not None, "Child was not reaped"
    assert not client.stderrthread.is_alive(), "Diagnostic reader is still alive"
    assert all(stream.closed for stream in
               (client.katago.stdin, client.katago.stdout, client.katago.stderr))
    assert client._relay is None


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


def exercise(name, directory):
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
                    client.print_line(client.query_raw({}))
                finally:
                    bounded(client.close)
                assert_closed(client)
            else:
                argv = [str(Path(analysis.__file__)), "-katago-path", "test-engine",
                        "-config-path", "test-config", "-model-path", "test-model"]
                with patch.object(sys, "argv", argv):
                    runpy.run_path(analysis.__file__, run_name="__main__")
        return

    if name.startswith("log-cp"):
        with engine_program("import sys; sys.stderr.buffer.write('model: mod\\u00e8le-\\u20ac.bin.gz\\n"
                            "fatal: failed to open model\\n'.encode('utf-8'))"):
            client = new_client()
            bounded(client.close)
            assert_closed(client)
        return

    if name.startswith("interrupt-full-"):
        with output_connection(name) as (reader, sink):
            with redirect_stdout(sink), engine_program("import sys; sys.stderr.write('x' * 2097152 + '\\n')"):
                client = new_client()
                try:
                    assert reader.read(1) == b"K"
                    assert client.katago.wait(timeout=5) == 0
                    relay = client._relay
                    if os.name == "posix":
                        assert os.getpgid(relay.pid) == os.getpgrp(), "Relay escaped the job's process group"
                    # The receiver stays open and stops reading. Deliver the interrupt
                    # only when close reaches the wait for diagnostic delivery.
                    waiting = Event()
                    wait = client._stderr_done.wait

                    def wait_for_delivery(timeout):
                        waiting.set()
                        return wait(timeout)

                    def interrupt_close():
                        assert waiting.wait(5)
                        if os.name == "posix":
                            os.kill(os.getpid(), signal.SIGINT)
                        else:
                            interrupt_main()

                    sender = Thread(target=interrupt_close)
                    sender.start()
                    with patch.object(client._stderr_done, "wait", side_effect=wait_for_delivery):
                        with pytest.raises(KeyboardInterrupt):
                            client.close()
                    sender.join()
                    assert_closed(client)
                    assert relay.returncode is not None and relay.stdin.closed
                finally:
                    reader.close()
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
        ending = ("os.close(1); sys.stdin.read()" if name == "stdout-eof-alive"
                  else f"sys.exit({7 if name == 'eof-nonzero' else 0})")
        with engine_program("import os, sys\nsys.stdin.readline()\n" + ending):
            client = new_client()
            with pytest.raises(Exception, match="(?i)katago"):
                bounded(lambda: client.query_raw({"id": "eof"}))
            if name == "stdout-eof-alive":
                assert client.katago.poll() is None
            bounded(client.close)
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
            client.stderrthread.join(timeout=2)
            assert not client.stderrthread.is_alive(), "stderr EOF must stop its reader"
            assert client.katago.poll() is None
            bounded(client.close)
            assert_closed(client)
        return

    if name == "buffered-response":
        with engine_program("import sys\nsys.stdin.readline()\nprint('{\"id\": \"buffered\"}', flush=True)\nsys.exit(7)"):
            client = new_client()

            class WaitAfterFlush(StreamProxy):
                def flush(self):
                    self.stream.flush()
                    assert client.katago.wait(timeout=5) == 7

            # A real response is buffered before the client inspects process state.
            client.katago.stdin = WaitAfterFlush(client.katago.stdin)
            assert bounded(lambda: client.query_raw({})) == {"id": "buffered"}
            bounded(client.close)
            assert_closed(client)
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
# A diagnostic reader that stops on the line above leaves this pipe full.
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

    if name == "closed-log-pipe":
        read_fd, write_fd = os.pipe()
        os.close(read_fd)
        with io.TextIOWrapper(os.fdopen(write_fd, "wb", buffering=0),
                              encoding="cp949", write_through=True) as sink:
            with redirect_stdout(sink):
                exercise("drain-and-close", directory)
        return

    if name == "interrupt-reader-join":
        writing, release = Event(), Event()

        class SlowOutput(io.StringIO):
            def write(self, text):
                writing.set()
                assert release.wait(5), "Diagnostic output was never released"
                return super().write(text)

        with engine_program("import sys; sys.stderr.write('first\\nlast\\n')"), redirect_stdout(SlowOutput()) as sink:
            client = new_client()
            try:
                assert writing.wait(5)
                assert client.katago.wait(timeout=5) == 0
                wait = client._stderr_done.wait
                interrupt = KeyboardInterrupt()

                def interrupt_once(timeout):
                    if not release.is_set():
                        release.set()
                        raise interrupt
                    return wait(timeout)

                with patch.object(client._stderr_done, "wait", side_effect=interrupt_once):
                    with pytest.raises(KeyboardInterrupt) as raised:
                        client.close()
                assert raised.value is interrupt
                assert_closed(client)
                assert sink.getvalue().splitlines() == ["KataGo:  first", "KataGo:  last"]
            finally:
                release.set()
        return

    if name == "broken-stdin":
        with engine_program("import sys\nsys.stdin.readline()\nsys.exit(0)"):
            client = new_client()
            client.katago.stdin.write(b"first\n")
            client.katago.stdin.flush()
            client.katago.wait(timeout=5)
            # Buffer data locally after the reader exits, so close performs the
            # real failing flush rather than a mocked BrokenPipeError.
            client.katago.stdin.write(b"unread")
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
            assert all(stream.closed for stream in
                       (children[0].stdin, children[0].stdout, children[0].stderr))
            if name == "malformed-json":
                assert_closed(client)
            assert len(threads()) == 1, "Caller left a diagnostic reader running"
        return

    raise AssertionError(name)


@pytest.mark.parametrize("case", CASES)
def test_analysis_client_lifecycle(case, tmp_path):
    encoding = "cp949" if case == "drain-and-close" else "utf-8"
    if case.startswith("log-cp"):
        encoding = case.removeprefix("log-")
    completed = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), case, str(tmp_path)],
        env={**os.environ, "PYTHONIOENCODING": encoding + ":strict"},
        capture_output=True, encoding=encoding, timeout=25,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    if case in ("example-result", "live-result"):
        response = {"payload": "x" * 131072}
        lines = completed.stdout.splitlines()
        assert "KataGo:  Response: " + json.dumps(response) in lines
        assert str(response) in lines
        if case == "example-result":
            assert lines[-2:] == ["Query result: ", str(response)]
    if case.startswith("log-cp"):
        assert completed.stdout.splitlines() == [
            r"KataGo:  model: mod\xe8le-€.bin.gz", "KataGo:  fatal: failed to open model",
        ]
    if case == "round-trip":
        assert "KataGo:  diagnostic \ufffd" in completed.stdout
        assert "KataGo:  final diagnostic without newline" in completed.stdout
    if case == "drain-and-close":
        assert r"KataGo:  diagnostic \ufffd" in completed.stdout
        assert "KataGo:  " + "x" * (256 * 1024) in completed.stdout.splitlines()
        assert "KataGo:  queued work completed" in completed.stdout


if __name__ == "__main__":
    exercise(sys.argv[1], Path(sys.argv[2]))
