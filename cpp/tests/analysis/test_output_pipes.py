"""Exercise the analysis response writer with the Python client's POSIX signal policy."""

import json
import os
from pathlib import Path
import select
import subprocess
import sys


def check_output_pipes(engine):
    cpp = Path(__file__).resolve().parents[2]
    command = [
        engine, "analysis", "-config", cpp / "configs/analysis_example.cfg",
        "-model", cpp / "tests/models/g170-b6c96-s175395328-d26788732.bin.gz",
        "-override-config", "logDir=,logToStderr=true,numAnalysisThreads=1,numSearchThreadsPerAnalysisThread=1",
    ]
    read_fd, write_fd = os.pipe()
    os.close(read_fd)
    with os.fdopen(write_fd, "wb") as diagnostics, subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=diagnostics, restore_signals=False
    ) as engine_process:
        try:
            request = b'{"id":"alive","action":"query_version"}\n'
            engine_process.stdin.write(request)
            engine_process.stdin.flush()
            if not select.select([engine_process.stdout], [], [], 30)[0]:
                raise TimeoutError("No response after stderr disconnected")
            response = json.loads(engine_process.stdout.readline())
            if response["id"] != "alive" or response["action"] != "query_version":
                raise AssertionError(f"Unexpected version response: {response}")

            engine_process.stdout.close()
            engine_process.stdin.write(request)
            engine_process.stdin.flush()
            # Keep stdin open: loss of the response channel alone must stop the engine.
            if engine_process.wait(timeout=5) == 0:
                raise AssertionError("Engine reported success after losing its response pipe")
        finally:
            engine_process.kill()


if __name__ == "__main__":
    check_output_pipes(sys.argv[1])
