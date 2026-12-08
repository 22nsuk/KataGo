#!/usr/bin/env python3
"""Run every python/test_*.py, found by name, so a new test needs no workflow step to run in CI.

    python3 python/kg_python_tests.py unit
    python3 python/kg_python_tests.py engine --engine build/katago --model MODEL --output DIR
    python3 python/kg_python_tests.py --list

unit    modules that define a unittest.TestCase. They need no engine and run before the build.
engine  scripts that take --engine and --output, and --model when they accept it. Each writes its
        evidence to DIR/<file name without .py>, which must not exist yet.

A file that is both or neither stops the run instead of being skipped. Each file runs in its own
process from the repository root, every result is reported, and the run fails if any file failed
or no file was found.
"""
import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

PYTHON = Path(__file__).resolve().parent
UNIT = re.compile(r"\bunittest\.TestCase\b")
ENGINE = re.compile(r"""add_argument\(\s*['"]--engine['"]""")
MODEL = re.compile(r"""add_argument\(\s*['"]--model['"]""")
ACTIONS = os.environ.get("GITHUB_ACTIONS") == "true"


def kind(path):
    """'unit', 'engine', or None when the file is both or neither."""
    text = path.read_text(encoding="utf-8")
    unit, engine = bool(UNIT.search(text)), bool(ENGINE.search(text))
    if unit == engine:
        return None
    return "unit" if unit else "engine"


def discover(root=PYTHON):
    found = {"unit": [], "engine": [], "unknown": []}
    for path in sorted(root.glob("test_*.py")):
        found[kind(path) or "unknown"].append(path)
    return found


def command(path, mode, args):
    if mode == "unit":
        return [sys.executable, "-m", "unittest", "discover", "-s", str(path.parent), "-p", path.name, "-v"]
    line = [sys.executable, str(path), "--engine", str(args.engine)]
    if MODEL.search(path.read_text(encoding="utf-8")):
        line += ["--model", str(args.model)]
    return line + ["--output", str(args.output / path.stem)]


def run(mode, args, root=PYTHON, quiet=False):
    found = discover(root)
    if found["unknown"]:
        names = ", ".join(path.name for path in found["unknown"])
        print(f"Cannot tell how to run {names}: a test defines a unittest.TestCase or takes --engine, not both.")
        return 2
    files = found[mode]
    if not files:
        print(f"No {mode} tests found in {root}/test_*.py.")
        return 1
    if mode == "engine":
        args.output.mkdir(parents=True, exist_ok=True)
    failed = []
    for path in files:
        print(f"::group::{path.name}" if ACTIONS else f"=== {path.name}", flush=True)
        hide = subprocess.DEVNULL if quiet else None
        code = subprocess.run(command(path, mode, args), cwd=root.parent, stdout=hide, stderr=hide).returncode
        if ACTIONS:
            print("::endgroup::", flush=True)
        if code:
            failed.append(path.name)
            print(f"::error file=python/{path.name}::{path.name} failed (exit {code})" if ACTIONS
                  else f"FAILED {path.name} (exit {code})", flush=True)
    print(f"{mode} tests: {len(files) - len(failed)} passed, {len(failed)} failed of {len(files)}"
          + (": " + ", ".join(failed) if failed else ""))
    return 1 if failed else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mode", nargs="?", choices=("unit", "engine"))
    parser.add_argument("--list", action="store_true", help="print each test with how it runs, then stop")
    parser.add_argument("--engine", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--output", type=Path, help="new directory for the engine tests' evidence")
    args = parser.parse_args(argv)
    if args.list:
        for mode, paths in discover().items():
            for path in paths:
                print(f"{mode}\tpython/{path.name}")
        return 0
    if args.mode is None:
        parser.error("give unit, engine, or --list")
    if args.mode == "engine" and not (args.engine and args.model and args.output):
        parser.error("engine needs --engine, --model and --output")
    return run(args.mode, args)


if __name__ == "__main__":
    sys.exit(main())
