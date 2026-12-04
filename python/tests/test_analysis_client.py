"""Exercise client lifecycle with real child processes, without a neural network.

Each case runs in its own bounded controller. The controller also bounds product
calls and owns child cleanup, so a pre-fix EOF loop cannot leak a test process.
"""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import random
import runpy
import subprocess
import sys
from threading import Thread, enumerate as threads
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
    "buffered-response", "drain-and-close", "pipelined-batch",
    "broken-stdin", "malformed-json", "cleanup-read-error",
    "cleanup-interrupt", "example-result", "example-error", "generator-result", "generator-error",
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
            for stream in (child.stdin, child.stdout):
                try:
                    stream.close()
                except BrokenPipeError:
                    pass
        for thread in set(threads()) - prior_threads:
            thread.join(timeout=5)
            assert not thread.is_alive(), "Test-owned thread did not stop"


def new_client():
    return analysis.KataGo("test-engine", "test-config", "test-model")


def assert_closed(process):
    assert process.returncode is not None, "Child was not reaped"
    assert process.stdin.closed and process.stdout.closed
    assert process.stderr is None, "Diagnostics must go straight to the caller's stderr"


class StreamProxy:
    def __init__(self, stream):
        self.stream = stream

    def __getattr__(self, name):
        return getattr(self.stream, name)


def exercise(name, directory):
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
            assert_closed(client.katago)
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
            assert_closed(client.katago)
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
            assert_closed(client.katago)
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
pathlib.Path({str(marker)!r}).write_text('done')
"""):
            client = new_client()
            assert bounded(lambda: client.query_raw({})) == {"id": "ok"}
            bounded(client.close)
            assert_closed(client.katago)
            assert client.katago.returncode == 0
            assert marker.read_text() == "done"
            bounded(client.close)
            assert_closed(client.katago)
        return

    if name == "pipelined-batch":
        with engine_program("""
import json, sys
for line in sys.stdin:
    query_id = json.loads(line)["id"]
    if query_id == "1":
        line = json.dumps({"id": query_id, "error": "rejected"}) + "\\n"
    elif query_id == "2":
        sys.stdout.write('{"warning": "unused field"}\\n')
    # Answer each query before reading the next, so a client that wrote the
    # whole batch before reading would block once both pipes fill.
    sys.stdout.write(line)
    sys.stdout.flush()
"""):
            client = new_client()
            # genrandomposes writes each batch from a second thread while reading
            # responses directly from the client's buffered pipes.
            queries = [{"id": str(i), "padding": "x" * 4096} for i in range(200)]
            results = bounded(lambda: genrandomposes.query_batch(client, queries))
            assert results == {query["id"]: None if query["id"] == "1" else query for query in queries}
            bounded(client.close)
            assert_closed(client.katago)
            assert client.katago.returncode == 0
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
            assert_closed(client.katago)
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
            assert_closed(client.katago)
            assert client.katago.returncode != 0, "Failed drain must stop the blocked child"
        return

    if name == "example-result":
        with engine_program("import json, sys\nfor line in sys.stdin:\n    print(json.dumps({'id': json.loads(line)['id']}), flush=True)") as children:
            argv = [str(Path(analysis.__file__)), "-katago-path", "test-engine",
                    "-config-path", "test-config", "-model-path", "test-model"]
            with patch.object(sys, "argv", argv):
                bounded(lambda: runpy.run_path(analysis.__file__, run_name="__main__"))
            assert len(children) == 1
            assert children[0].returncode == 0
            assert_closed(children[0])
        return

    if name == "generator-result":
        with engine_program("""
import json, sys
for line in sys.stdin:
    query_id = json.loads(line)["id"]
    print(json.dumps({"id": query_id, "rootInfo": {"winrate": 0.5, "scoreLead": 0.0}}), flush=True)
""") as children:
            positions = directory / "positions"
            with patch.object(genrandomposes, "random", random.Random(13)):
                # Two batches: the second stops as soon as the third position is kept.
                bounded(lambda: genrandomposes.main(
                    "test-engine", "test-config", "test-model", 0, 3, str(positions), 400, 2))
            assert len(positions.read_text().splitlines()) == 3
            assert len(children) == 1
            assert children[0].returncode == 0
            assert_closed(children[0])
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
                            "test-engine", "test-config", "test-model", 0, 1, str(directory / "positions"), 400, 1))
                else:
                    client = new_client()
                    try:
                        bounded(lambda: client.query_raw({}))
                    finally:
                        bounded(client.close)
            assert len(children) == 1
            assert children[0].returncode == 0, "Caller did not wait for graceful shutdown"
            assert_closed(children[0])
        return

    raise AssertionError(name)


@pytest.mark.parametrize("case", CASES)
def test_analysis_client_lifecycle(case, tmp_path):
    completed = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), case, str(tmp_path)],
        capture_output=True, timeout=25,
    )
    assert completed.returncode == 0, (completed.stdout + completed.stderr).decode(errors="replace")
    if case == "round-trip":
        # Diagnostics reach the caller's stderr byte for byte, without a reader thread.
        assert b"diagnostic \xff\n" in completed.stderr
        assert b"final diagnostic without newline" in completed.stderr
    if case == "example-result":
        assert b"Query result: " in completed.stdout
        assert b"{'id': '0'}" in completed.stdout


if __name__ == "__main__":
    exercise(sys.argv[1], Path(sys.argv[2]))
