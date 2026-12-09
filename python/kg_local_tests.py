#!/usr/bin/env python3
"""Run the engine's local test scripts as independent units, several at a time, each in a work folder of its own, and
compare the outputs with the committed files or with another build's. How and when to use it, and the measurements
behind the defaults, are in docs/KG_LOCAL_TESTS.md.

  list     The units the scripts make for a backend: the lines each runs, substitutions, skips and duplicates.
  run      Run the units for one or more katago builds, then compare with the committed outputs (vs-committed).
  pair     Run a base and a head build in one go, then compare them (base-vs-head).
  compare  Compare two output folders (base-vs-head), or one with the committed outputs (--committed).

Exit status: 0 when everything ran and compared clean; 1 when a unit failed, a script line could not be read, the
source tree changed or two units wrote the same file; 2 when a comparison found a difference no rule explains.

Linux only: work folders use symbolic links, the lock uses flock and the katago wrapper reads /proc/uptime.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import datetime
import hashlib
import json
import os
from pathlib import Path
import queue
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
from typing import Callable, TextIO

import kg_expected_outputs as kg

CPP_DIR = kg.CPP_DIR
RUNNER = Path(__file__).resolve()
OUTPUT_FOLDER = Path('tmp') / 'kg-local-tests'

# ---- reading the scripts --------------------------------------------------------------------------------------------

# Scripts read line by line: each `./katago ... | tee tests/results/FILE` line is a unit. The third column is the
# comparison key of a unit's stderr; the rules match the stderr of search lines as search-stderr:*.
LINE_SCRIPTS = (('runoutputtests.sh', 'core', '{id}:stderr'),
                ('runsearchtests.sh', 'search', 'search-stderr:{id}'),
                ('runsearchtestsfp16.sh', 'fp16', 'search-stderr:{id}'),
                ('runsearchtestslimited.sh', 'limited', 'search-stderr:{id}'))
BUNDLES = ('core', 'search', 'fp16', 'limited')
# Scripts run whole, as one unit each.
WHOLE_SCRIPTS = ('runcmdtests.sh', 'runnnreferencetest.sh')
# Files a subcommand writes besides its tee output: runoutputtests writes the book pages (cpp/tests/testbook.cpp).
FOLDER_OUTPUTS = {'runoutputtests': ['tests/results/bookhtml/']}
# runoutputtests lists every SGF and cfg under tests (cpp/tests/testmisc.cpp, cpp/dataio/files.cpp), the committed
# ones under tests/results among them, such as upstream's gtp/cleanupallowed_roundtrip.sgf. Its work folder's
# tests/results starts with those files only.
COLLECTED_SUFFIXES = {'runoutputtests': ('.sgf', '.SGF', '.cfg')}

# Subcommands whose arguments are MODEL inputsNHWC useNHWC [SYMMETRY] useFP16: the number after the subcommand
# (cpp/command/runtests.cpp). Eigen refuses inputsNHWC=false and FP16 and ignores useNHWC
# (cpp/neuralnet/eigenbackend.cpp), so on Eigen the runner runs inputsNHWC=false lines as true true and skips FP16 lines.
NN_ARGS = {'runsearchtests': 5, 'runsearchtestsv3': 5, 'runnnontinyboardtest': 5, 'runsearchtestsv8': 4,
           'runsearchtestsv9': 4, 'runnnsymmetriestest': 4, 'runnnbatchingtest': 4}

SHEBANG = re.compile(r'#!/bin/bash(?: (-[a-z]+))?')
KATAGO_LINE = re.compile(r"\./katago (?P<args>.*?)(?P<filters>(?: \| grep -v '[^']*')*)"
                         r" \| tee (?P<append>-a )?(?P<out>tests/results/\S+)")
MKDIR_LINE = re.compile(r'mkdir -p \S+')
WGET_LINE = re.compile(r'wget -nc (\S+)')
SKIPPED_LINES = {'set -o pipefail', '{', '}', 'exit 0'}
DOWNLOAD_BLOCK_LINES = {'mkdir -p models', 'cd models/'}
MODEL_FILE = re.compile(r'\.(?:bin|txt)\.gz$')
CMDTESTS_MODEL = re.compile(r'(?:-model|-human-model) (models/\S+)')
# The downloaded-model commands redirect stdout/stderr and may name a logFile in override-config.
CMDTESTS_OUTPUT = re.compile(r'(?:[12]>\s*|\blogFile=\s*)(tests/results/[\w./-]+)')
DERIVED_CMDTESTS = 'runcmdtests-kg-local.sh'


class ScriptError(ValueError):
    """A script line the runner cannot turn into a unit. Upstream changed a script: teach the runner the new form."""


@dataclass
class Unit:
    id: str
    bundle: str
    sources: list[str]                 # script:line of each line the unit runs
    commands: list[str]                # shell lines, run in order in the unit's work folder
    outputs: list[str] = field(default_factory=list)  # files it must write, relative to cpp/; a folder ends in /
    results: str = 'empty'             # tests/results starts empty, or as a copy of the committed one
    collected: tuple[str, ...] = ()    # with 'empty': suffixes of the committed results files it starts with anyway
    models: list[str] = field(default_factory=list)
    substituted: bool = False
    skip: str = ''
    duplicates: list[str] = field(default_factory=list)
    left_out: list[str] = field(default_factory=list)  # script lines not run for want of downloaded models
    stdout_key: str = ''               # comparison key of the stdout; '' when stdout is a results file already
    stderr_key: str = ''
    script: tuple[str, str] | None = None  # (name, text) of a script the runner writes into the work folder
    model_skipped_outputs: list[str] = field(default_factory=list)  # outputs of omitted runcmdtests lines


def read_script(cpp: Path, name: str) -> list[str]:
    with open(cpp / name, encoding='utf-8') as f:
        return f.read().split('\n')


def shebang_flags(lines: list[str], name: str) -> str:
    match = SHEBANG.fullmatch(lines[0].strip()) if lines else None
    if not match:
        raise ScriptError(f'{name}:1: expected a #!/bin/bash line')
    return match.group(1) or ''


def unit_id(out: str) -> str:
    name = Path(out).name
    return name[:-4] if name.endswith('.txt') else name


class _Repeat:
    """Lines of a later script that repeat an earlier unit: they must repeat all of it, in order."""
    def __init__(self, unit: Unit, position: int, where: str):
        self.unit, self.position, self.where = unit, position, where

    def finish(self):
        if self.position != len(self.unit.commands) - 1:
            raise ScriptError(f'{self.where}: repeats only part of unit {self.unit.id} ({self.unit.sources[0]})')


def parse_line_script(cpp: Path, name: str, bundle: str, stderr_key: str, backend: str, units: list[Unit],
                      by_command: dict[tuple[str, ...], Unit], downloads: list[tuple[str, str]]) -> None:
    lines = read_script(cpp, name)
    shebang_flags(lines, name)
    preludes: list[str] = []
    writers: dict[str, Unit | _Repeat] = {}
    repeat: _Repeat | None = None
    in_download_block = False
    for number, raw in enumerate(lines, 1):
        line = raw.strip()
        where = f'{name}:{number}'
        if not line or line.startswith('#'):
            continue
        if in_download_block:
            if line == ')':
                in_download_block = False
            elif WGET_LINE.fullmatch(line):
                downloads.append((where, WGET_LINE.fullmatch(line).group(1)))
            elif line not in DOWNLOAD_BLOCK_LINES:
                raise ScriptError(f'{where}: cannot read this line of a model download block: {line}')
            continue
        match = KATAGO_LINE.fullmatch(line)
        appending = bool(match and match['append'])
        if repeat and not (appending and writers.get(match['out']) is repeat):
            repeat.finish()
            repeat = None
        if line == '(':
            in_download_block = True
            continue
        if line in SKIPPED_LINES:
            continue
        if MKDIR_LINE.fullmatch(line):
            preludes.append(line)
            continue
        if not match:
            raise ScriptError(f'{where}: cannot read this line: {line}')
        args = shlex.split(match['args'])
        sub = args[0]
        models = [a for a in args[1:] if MODEL_FILE.search(a)]
        substituted, skip = False, ''
        if sub in NN_ARGS:
            flags = (2, 3, len(args) - 1)
            if len(args) != NN_ARGS[sub] + 1 or any(args[i] not in ('true', 'false') for i in flags):
                raise ScriptError(f'{where}: {sub} takes MODEL inputsNHWC useNHWC '
                                  f'{"SYMMETRY " if NN_ARGS[sub] == 5 else ""}useFP16, not: {line}')
            if backend == 'eigen':
                if args[-1] == 'true':
                    skip = 'Eigen has no FP16'
                elif args[2] == 'false':
                    args[2] = args[3] = 'true'
                    substituted = True
        elif any(a in ('true', 'false') for a in args[1:]):
            raise ScriptError(f'{where}: {sub} looks like a neural net test the runner does not know; add its '
                              f'arguments to NN_ARGS: {line}')
        command = line
        if substituted:
            command = ('./katago ' + ' '.join(shlex.quote(a) for a in args) + match['filters'] + ' | tee '
                       + (match['append'] or '') + match['out'])
        out = match['out']
        if appending:
            writer = writers.get(out)
            if writer is None:
                raise ScriptError(f'{where}: tee -a onto {out}, which no earlier line of {name} writes')
            if isinstance(writer, _Repeat):
                unit = writer.unit
                writer.position += 1
                if writer.position >= len(unit.commands) or unit.commands[writer.position] != command:
                    raise ScriptError(f'{where}: repeats unit {unit.id} ({unit.sources[0]}) but goes on differently')
                unit.duplicates.append(where)
                continue
            writer.commands.append(command)
            writer.sources.append(where)
            writer.outputs += [o for o in FOLDER_OUTPUTS.get(sub, []) if o not in writer.outputs]
            writer.models += [m for m in models if m not in writer.models]
            writer.substituted |= substituted
            if skip and not writer.skip:
                writer.skip = skip
            continue
        commands = tuple(preludes + [command])
        if commands in by_command:
            unit = by_command[commands]
            unit.duplicates.append(where)
            repeat = writers[out] = _Repeat(unit, len(commands) - 1, where)
            continue
        uid = unit_id(out)
        clash = next((u for u in units if u.id == uid or out in u.outputs), None)
        if clash:
            raise ScriptError(f'{where}: writes {out}, as unit {clash.id} ({clash.sources[0]}) does')
        unit = Unit(uid, bundle, [where], list(commands), outputs=[out] + FOLDER_OUTPUTS.get(sub, []), models=models,
                    substituted=substituted, skip=skip, stderr_key=stderr_key.format(id=uid),
                    collected=COLLECTED_SUFFIXES.get(sub, ()))
        units.append(unit)
        by_command[commands] = unit
        writers[out] = unit
    if repeat:
        repeat.finish()
    if in_download_block:
        raise ScriptError(f'{name}: a model download block does not end')


def cmdtests_unit(cpp: Path, model_exists: Callable[[str], bool]) -> Unit:
    """runcmdtests.sh runs as one unit (its lines share files and order). Lines that need a model from the
    unversioned cpp/models are left out when that model is missing; nothing else is changed."""
    name = 'runcmdtests.sh'
    lines = read_script(cpp, name)
    flags = shebang_flags(lines, name)
    kept, left_out, models, outputs, model_skipped_outputs = [], [], [], [], []
    for number, line in enumerate(lines, 1):
        needed = CMDTESTS_MODEL.findall(line)
        models += [m for m in needed if m not in models]
        if needed and not all(model_exists(m) for m in needed):
            if line.rstrip().endswith('\\') or (number > 1 and lines[number - 2].rstrip().endswith('\\')):
                raise ScriptError(f'{name}:{number}: a line that needs a downloaded model is part of a longer command; '
                                  'the runner can only leave out whole lines')
            left_out.append(f'{name}:{number}')
            model_skipped_outputs.extend(CMDTESTS_OUTPUT.findall(line))
            continue
        if needed:
            outputs.extend(CMDTESTS_OUTPUT.findall(line))
        kept.append(line)
    run_name = DERIVED_CMDTESTS if left_out else name
    unit = Unit('runcmdtests', 'core', [name], [f'bash {flags} {run_name}'.replace('  ', ' ')], results='committed',
                outputs=sorted(set(outputs)), models=models, left_out=left_out,
                stdout_key=f'{name}:stdout', stderr_key=f'{name}:stderr',
                model_skipped_outputs=sorted(set(model_skipped_outputs)))
    if left_out:
        unit.script = (DERIVED_CMDTESTS, '\n'.join(kept))
    return unit


def core_units(cpp: Path, model_exists: Callable[[str], bool]) -> list[Unit]:
    """The core units that are not lines of a line script: katago runtests (no script runs it) and the two
    scripts that run whole."""
    nnref_flags = shebang_flags(read_script(cpp, 'runnnreferencetest.sh'), 'runnnreferencetest.sh')
    return [
        Unit('runtests', 'core', ['katago runtests'], ['./katago runtests'],
             stdout_key='runtests:stdout', stderr_key='runtests:stderr'),
        cmdtests_unit(cpp, model_exists),
        Unit('runnnreferencetest', 'core', ['runnnreferencetest.sh'],
             [f'bash {nnref_flags} runnnreferencetest.sh'.replace('  ', ' ')],
             outputs=['tmp/nnreference_results/'], stdout_key='runnnreferencetest.sh:stdout',
             stderr_key='runnnreferencetest.sh:stderr'),
    ]


def parse_units(cpp: Path, backend: str,
                model_exists: Callable[[str], bool] | None = None) -> tuple[list[Unit], list[tuple[str, str]]]:
    """Every unit the scripts make for a backend ('eigen' or another), and the model downloads they would do.
    model_exists decides which models are there (default: look under cpp)."""
    if model_exists is None:
        model_exists = lambda path: (cpp / path).is_file()  # noqa: E731
    units = core_units(cpp, model_exists)
    by_command: dict[tuple[str, ...], Unit] = {}
    downloads: list[tuple[str, str]] = []
    for name, bundle, stderr_key in LINE_SCRIPTS:
        parse_line_script(cpp, name, bundle, stderr_key, backend, units, by_command, downloads)
    for unit in units:
        missing = [m for m in unit.models if not model_exists(m)]
        if missing and not unit.skip and not unit.left_out:
            unit.skip = 'needs ' + ', '.join(missing)
    return units, downloads


# ---- builds and plans -----------------------------------------------------------------------------------------------

def backend_of(version_text: str) -> str:
    match = re.search(r'Using (\S+) backend', version_text)
    if not match:
        raise ScriptError('katago version does not name its backend')
    name = match.group(1).lower()
    return 'eigen' if name.startswith('eigen') else name


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def git_state(cpp: Path) -> dict:
    try:
        head = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=cpp, capture_output=True, text=True, check=True)
        status = subprocess.run(['git', 'status', '--porcelain=v1', '--untracked-files=no', '--', '.'], cwd=cpp,
                                capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return {}
    return {'head': head.stdout.strip(), 'changed_tracked_files': len(status.stdout.splitlines())}


@dataclass
class Build:
    side: str          # '' for run, 'base' or 'head' for pair
    katago: Path
    cpp: Path
    backend: str
    version: str
    units: list[Unit]
    downloads: list[tuple[str, str]]

    @property
    def name(self) -> str:
        return f'{self.side}/{self.backend}' if self.side else self.backend

    @property
    def pool(self) -> str:
        return 'cpu' if self.backend == 'eigen' else 'gpu'

    def folder(self, out: Path) -> Path:
        return out / self.side / self.backend if self.side else out / self.backend


def make_build(side: str, katago: Path, cpp: Path, bundles: set[str], only: set[str] | None) -> Build:
    katago = katago.resolve()
    if not katago.is_file() or not os.access(katago, os.X_OK):
        raise ScriptError(f'{katago} is not an executable file')
    if not (cpp / 'runsearchtests.sh').is_file():
        raise ScriptError(f'{cpp} is not a cpp folder of the engine (no runsearchtests.sh)')
    proc = subprocess.run([str(katago), 'version'], cwd=cpp, capture_output=True, text=True)
    if proc.returncode != 0:
        raise ScriptError(f'{katago} version exited with {proc.returncode}: {proc.stderr.strip()[:300]}')
    backend = backend_of(proc.stdout)
    units, downloads = parse_units(cpp, backend)
    for unit in units:
        if unit.bundle not in bundles and not unit.skip:
            unit.skip = 'bundle not selected'
        if only is not None and unit.id not in only and not unit.skip:
            unit.skip = 'not in --only'
    if only is not None:
        unknown = only - {u.id for u in units}
        if unknown:
            raise ScriptError(f'--only names units the scripts do not make: {", ".join(sorted(unknown))}')
    return Build(side, katago, cpp.resolve(), backend, proc.stdout.strip(), units, downloads)


# Seconds each unit took alone on the machine of docs/KG_LOCAL_TESTS.md, to order the first run; later runs use the
# times of earlier runs (durations.json next to the output folders). The other units took under 30 seconds.
FIRST_RUN_SECONDS = {
    'cpu': {'runSearchTestsV8Bin': 512, 'runSearchTestsV8': 506, 'runSelfplayInitStatTests': 317,
            'runSelfplayInitTests': 301, 'runcmdtests': 129, 'runSearchTestsV9': 60},
    'gpu': {'runSearchTestsV8': 71, 'runSearchTestsV8Bin': 64, 'runSelfplayInitStatTests': 55,
            'runSelfplayInitTests': 50, 'runcmdtests': 47, 'runSearchTestsV8FP16': 28, 'runnnreferencetest': 18,
            'runOutputTests': 16},
}


def estimate(build: Build, unit: Unit, history: dict) -> float:
    """Longest first. A unit the history of this backend does not know is new: it goes first, in case it is long."""
    known = history.get(build.backend)
    if known:
        return known.get(unit.id, float('inf'))
    return FIRST_RUN_SECONDS[build.pool].get(unit.id, 0.0)


def order_jobs(builds: list[Build], history: dict) -> list[tuple[Build, Unit]]:
    jobs = [(b, u) for b in builds for u in b.units if not u.skip]
    # Stable sort: ties keep script order, base before head.
    return sorted(jobs, key=lambda job: -estimate(job[0], job[1], history))


def default_jobs(builds: list[Build], gpu_jobs: int, cpus: int | None = None) -> int:
    """The CPU pool: 8 for one Eigen build, 12 for two or more (docs/KG_LOCAL_TESTS.md), and no more than the CPUs
    left when a GPU pool runs alongside."""
    cpu_builds = sum(1 for b in builds if b.pool == 'cpu')
    gpu_running = any(b.pool == 'gpu' for b in builds)
    cpus = cpus or os.cpu_count() or 1
    return max(1, min(8 if cpu_builds <= 1 else 12, cpus - (gpu_jobs if gpu_running else 0)))


# ---- work folders ---------------------------------------------------------------------------------------------------

# Entries of cpp/ that are outputs or scratch space, or the build, and are not linked into a work folder.
NOT_LINKED = {'tmp', 'gtp_logs', 'katago', '.git'}
COPY_BELOW = 1 << 20

WRAPPER = """#!/bin/bash
read -r start _ < /proc/uptime
( exec -a "$0" {real} "$@" )
status=$?
read -r end _ < /proc/uptime
args="$*"
printf '%s\\t%s\\t%s\\t%s\\n' "$start" "$end" "$status" "${{args:0:400}}" >> {log}
exit $status
"""


def make_work_folder(work: Path, cpp: Path, katago: Path, katago_log: Path, unit: Unit) -> None:
    """A folder that looks like cpp/ to the scripts: the top-level entries are links, tests/ is real folders whose
    small files are copies (runoutputtests does not follow folder links and touches the times of some test models)
    and whose large files (models) are links, and tests/results starts empty, empty but for the committed files
    whose names end in unit.collected, or as a copy of the committed one."""
    work.mkdir(parents=True)
    for entry in sorted(os.listdir(cpp)):
        if entry not in NOT_LINKED and entry != 'tests':
            os.symlink(cpp / entry, work / entry)
    tests = cpp / 'tests'
    for root, dirs, files in os.walk(tests):
        rel = Path(root).relative_to(tests)
        if rel == Path('.'):
            dirs[:] = [d for d in dirs if d not in ('results', 'scratch')]
        target = work / 'tests' / rel
        target.mkdir(parents=True, exist_ok=True)
        for name in files:
            source = Path(root) / name
            if source.stat().st_size >= COPY_BELOW:
                os.symlink(source, target / name)
            else:
                shutil.copy2(source, target / name)
    if unit.results == 'committed':
        shutil.copytree(tests / 'results', work / 'tests' / 'results', symlinks=True)
    else:
        (work / 'tests' / 'results').mkdir()
        if unit.collected:
            # Unchanged, these copies are not outputs: only files that differ from the snapshot before the run are.
            for source in sorted((tests / 'results').rglob('*')):
                if source.is_file() and source.name.endswith(unit.collected):
                    target = work / 'tests' / 'results' / source.relative_to(tests / 'results')
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source, target)
    wrapper = work / 'katago'
    wrapper.write_text(WRAPPER.format(real=shlex.quote(str(katago)), log=shlex.quote(str(katago_log))),
                       encoding='utf-8')
    wrapper.chmod(0o755)
    if unit.script:
        (work / unit.script[0]).write_text(unit.script[1], encoding='utf-8')


def snapshot(folder: Path, skip: set[str]) -> dict[str, tuple[int, int]]:
    """Regular files under folder, not through links, with their modification time and size."""
    files = {}
    for root, dirs, names in os.walk(folder):
        dirs[:] = [d for d in dirs if not os.path.islink(os.path.join(root, d))]
        for name in names:
            path = os.path.join(root, name)
            if os.path.islink(path):
                continue
            rel = os.path.relpath(path, folder).replace(os.sep, '/')
            if rel in skip:
                continue
            st = os.stat(path)
            files[rel] = (st.st_mtime_ns, st.st_size)
    return files


def tree_state(cpp: Path, skip: list[Path]) -> dict[str, tuple[int, int, int]]:
    """Regular files under cpp, not through links, except in .git and the folders skipped (tmp/ and the output
    folder), with their modification time, status change time and size.

    A run is checked by comparing the state before it with the state after, file by file, not by comparing times with
    a marker: a write keeps an old time when it copies one (cp -p, tar, touch -r), and file systems stamp times with a
    coarse clock (about 4 ms on WSL's Linux 6.6), so a write in the marker's tick gets the marker's time. utime can
    set the modification time back, but not the status change time."""
    state = {}
    skip_resolved = {p.resolve() for p in skip}
    for root, dirs, names in os.walk(cpp):
        here = Path(root)
        dirs[:] = [d for d in dirs if (here / d).resolve() not in skip_resolved and d != '.git']
        for name in names:
            path = here / name
            if not path.is_symlink():
                st = path.stat()
                state[path.relative_to(cpp).as_posix()] = (st.st_mtime_ns, st.st_ctime_ns, st.st_size)
    return state


def changed_between(before: dict[str, tuple[int, int, int]], after: dict[str, tuple[int, int, int]]) -> list[str]:
    """Files written, added or deleted between two tree_state results."""
    return sorted(name for name in before.keys() | after.keys() if before.get(name) != after.get(name))


# ---- running --------------------------------------------------------------------------------------------------------

@dataclass
class Outcome:
    build: str
    id: str
    exit: int
    seconds: float
    cpu_per_wall: float
    maxrss_kb: int
    written: list[str]
    deleted: list[str]
    tests_written: list[str]
    katago_runs: int
    katago_failures: int
    problems: list[str]


class Runner:
    def __init__(self, out: Path, keep_work: bool):
        self.out = out
        self.keep_work = keep_work
        self.collect_lock = threading.Lock()
        self.owners: dict[Path, str] = {}
        self.processes: dict[int, subprocess.Popen] = {}

    def run_unit(self, build: Build, unit: Unit) -> Outcome:
        folder = build.folder(self.out)
        logs = folder / 'logs'
        logs.mkdir(parents=True, exist_ok=True)
        work = folder / 'work' / unit.id
        katago_log = logs / f'{unit.id}.katago.tsv'
        make_work_folder(work, build.cpp, build.katago, katago_log, unit)
        made = {'katago'} | ({unit.script[0]} if unit.script else set())
        before = snapshot(work, made)
        command_file = logs / f'{unit.id}.sh'
        command_file.write_text('set -eu\nset -o pipefail\n' + '\n'.join(unit.commands) + '\n', encoding='utf-8')
        start = time.monotonic()
        with open(logs / f'{unit.id}.stdout', 'wb') as so, open(logs / f'{unit.id}.stderr', 'wb') as se:
            proc = subprocess.Popen(['bash', str(command_file)], cwd=work, stdout=so, stderr=se,
                                    stdin=subprocess.DEVNULL, start_new_session=True)
            self.processes[proc.pid] = proc
            _, status, usage = os.wait4(proc.pid, 0)
            proc.returncode = os.waitstatus_to_exitcode(status)
            self.processes.pop(proc.pid, None)
        seconds = time.monotonic() - start
        after = snapshot(work, made)
        written = sorted(k for k, v in after.items() if before.get(k) != v)
        deleted = sorted(k for k in before if k not in after)
        problems = []
        tests_written = []
        with self.collect_lock:
            for rel in written:
                if rel.startswith('tests/results/'):
                    dest = folder / 'results' / rel[len('tests/results/'):]
                elif rel.startswith('tests/'):
                    # Scratch files (tests/scratch) and test inputs whose times the tests touch
                    # (tests/models/findLatestModelTest4): not outputs.
                    tests_written.append(rel)
                    continue
                else:
                    dest = folder / 'extra' / rel
                if dest in self.owners:
                    problems.append(f'{rel} was also written by {self.owners[dest]}')
                    continue
                self.owners[dest] = unit.id
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(work / rel), str(dest))
        for out in unit.outputs:
            if not out.endswith('/') and out not in written:
                problems.append(f'did not write {out}')
        statuses = []
        if katago_log.is_file():
            statuses = [line.split('\t')[2] for line in
                        katago_log.read_text(encoding='utf-8', errors='replace').splitlines() if line.count('\t') >= 3]
        if proc.returncode == 0 and not problems and not self.keep_work:
            shutil.rmtree(work)
        return Outcome(build.name, unit.id, proc.returncode, round(seconds, 3),
                       round((usage.ru_utime + usage.ru_stime) / max(seconds, 1e-6), 2), usage.ru_maxrss,
                       written, [d for d in deleted if d.startswith('tests/results/')], tests_written,
                       len(statuses), sum(1 for s in statuses if s != '0'), problems)

    def stop_all(self):
        for proc in list(self.processes.values()):
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                pass

    def run(self, jobs: list[tuple[Build, Unit]], limits: dict[str, int]) -> list[Outcome]:
        """Two pools: Eigen units share the CPU slots, the others the GPU slots. Each pool starts its longest
        waiting unit whenever a slot frees."""
        pending = {pool: [j for j in jobs if j[0].pool == pool] for pool in limits}
        busy = dict.fromkeys(limits, 0)
        done: queue.Queue = queue.Queue()
        outcomes = []
        origin = time.monotonic()

        def worker(build: Build, unit: Unit):
            try:
                outcome = self.run_unit(build, unit)
            except Exception as e:  # noqa: BLE001 - a broken unit must not stop the others
                outcome = Outcome(build.name, unit.id, -1, 0.0, 0.0, 0, [], [], [], 0, 0, [f'runner error: {e!r}'])
            done.put((build, unit, outcome))

        running = 0
        try:
            while running or any(pending.values()):
                for pool, waiting in pending.items():
                    while waiting and busy[pool] < limits[pool]:
                        build, unit = waiting.pop(0)
                        busy[pool] += 1
                        running += 1
                        threading.Thread(target=worker, args=(build, unit), daemon=True).start()
                while True:
                    try:
                        build, unit, outcome = done.get(timeout=1.0)
                        break
                    except queue.Empty:
                        continue
                busy[build.pool] -= 1
                running -= 1
                outcomes.append(outcome)
                mark = '' if outcome.exit == 0 and not outcome.problems else '  FAILED'
                print(f'{time.monotonic() - origin:8.1f}s  {build.name + "/" + unit.id:<40} exit {outcome.exit:<4}'
                      f'{outcome.seconds:8.1f}s{mark}', flush=True)
                for problem in outcome.problems:
                    print(f'          {problem}', flush=True)
        except KeyboardInterrupt:
            self.stop_all()
            raise
        return outcomes


class Lock:
    """flock on a file for the whole run, so heavy runs of several people or sessions on one machine take turns."""
    def __init__(self, path: Path | None):
        self.path = path
        self.file = None
        self.waited = 0.0

    def __enter__(self):
        if self.path:
            import fcntl
            self.file = open(self.path, 'a')
            start = time.monotonic()
            try:
                fcntl.flock(self.file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                print(f'waiting for the lock {self.path}', flush=True)
                fcntl.flock(self.file, fcntl.LOCK_EX)
            self.waited = time.monotonic() - start
        return self

    def __exit__(self, *exc):
        if self.file:
            self.file.close()


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')


def load_history(path: Path) -> dict:
    try:
        with open(path, encoding='utf-8') as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def save_history(path: Path, history: dict, builds: list[Build], outcomes: list[Outcome]) -> None:
    by_name = {b.name: b for b in builds}
    for o in outcomes:
        if o.exit == 0 and not o.problems:
            history.setdefault(by_name[o.build].backend, {})[o.id] = o.seconds
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(history, indent=1, sort_keys=True) + '\n', encoding='utf-8')
    os.replace(tmp, path)


def gpu_name(folder: Path) -> str | None:
    pattern = re.compile(r'Found GPU (.+?) memory')
    for path in sorted((folder / 'logs').glob('*.stderr')) + sorted((folder / 'extra').rglob('*.log')):
        match = pattern.search(path.read_text(encoding='utf-8', errors='replace'))
        if match:
            return match.group(1)
    return None


def write_set(build: Build, out: Path, outcomes: dict[str, Outcome], build_distributed: int | None) -> dict:
    folder = build.folder(out)
    folder.mkdir(parents=True, exist_ok=True)
    units = []
    for unit in build.units:
        record = asdict(unit)
        record.pop('script')
        outcome = outcomes.get(unit.id)
        if outcome:
            record.update({k: v for k, v in asdict(outcome).items() if k not in ('build', 'id')})
        units.append(record)
    scripts = {name: sha256(build.cpp / name) for name in WHOLE_SCRIPTS + tuple(n for n, _, _ in LINE_SCRIPTS)}
    data = {'build': build.name, 'side': build.side, 'backend': build.backend, 'katago': str(build.katago),
            'katago_sha256': sha256(build.katago), 'version': build.version, 'gpu': gpu_name(folder),
            'build_distributed': build_distributed, 'cpp': str(build.cpp), 'git': git_state(build.cpp),
            'scripts': scripts, 'downloads': build.downloads, 'units': units}
    (folder / 'set.json').write_text(json.dumps(data, indent=1) + '\n', encoding='utf-8')
    return data


def write_units_tsv(path: Path, builds: list[Build], outcomes: list[Outcome]) -> None:
    by_key = {(o.build, o.id): o for o in outcomes}
    with open(path, 'w', encoding='utf-8') as f:
        f.write('build\tid\tbundle\tsources\tsubstituted\tskip\texit\tseconds\tcpu_per_wall\tmaxrss_kb\tproblems\n')
        for build in builds:
            for unit in build.units:
                o = by_key.get((build.name, unit.id))
                row = [build.name, unit.id, unit.bundle, ' '.join(unit.sources + [f'={d}' for d in unit.duplicates]),
                       'yes' if unit.substituted else '', unit.skip]
                row += ([str(o.exit), f'{o.seconds:.1f}', f'{o.cpu_per_wall:.2f}', str(o.maxrss_kb),
                         '; '.join(o.problems)] if o else ['', '', '', '', ''])
                f.write('\t'.join(row) + '\n')


def execute(builds: list[Build], out: Path, args) -> tuple[int, list[dict]]:
    """Run every unit of the builds; write run.json, units.tsv and a set.json per build. Status 0 or 1."""
    if out.exists() and any(out.iterdir()):
        raise ScriptError(f'{out} already exists and is not empty')
    out.mkdir(parents=True, exist_ok=True)
    history_path = Path(args.durations) if args.durations else out.parent / 'durations.json'
    history = load_history(history_path)
    gpu_jobs = args.gpu_jobs
    cpu_jobs = args.jobs or default_jobs(builds, gpu_jobs)
    limits = {pool: n for pool, n in (('cpu', cpu_jobs), ('gpu', gpu_jobs))
              if any(b.pool == pool for b in builds)}
    jobs = order_jobs(builds, history)
    run = {'argv': sys.argv, 'runner_sha256': sha256(RUNNER), 'rules': str(args.rules),
           'rules_sha256': sha256(args.rules), 'nproc': os.cpu_count(), 'limits': limits,
           'order': [f'{b.name}/{u.id}' for b, u in jobs]}
    print(f'{len(jobs)} units: ' + ', '.join(f'{pool} pool {n} at a time' for pool, n in limits.items()), flush=True)
    for build in builds:
        reasons: dict[str, list[str]] = {}
        for unit in build.units:
            if unit.skip and unit.skip not in ('bundle not selected', 'not in --only'):
                reasons.setdefault(unit.skip, []).append(unit.id)
        for reason, ids in reasons.items():
            print(f'  {build.name}: skip {len(ids)} ({reason}): {", ".join(ids)}', flush=True)
        for unit in build.units:
            if unit.left_out and not unit.skip:
                print(f'  {build.name}/{unit.id} leaves out {", ".join(unit.left_out)} (models missing)', flush=True)
    trees = sorted({b.cpp for b in builds})
    before = {cpp: tree_state(cpp, [cpp / 'tmp', out]) for cpp in trees}
    runner = Runner(out, args.keep_work)
    with Lock(Path(args.lock_file) if args.lock_file else None) as lock:
        run['lock_wait_seconds'] = round(lock.waited, 1)
        run['start'] = utc_now()
        run['loadavg_before'] = os.getloadavg()
        start = time.monotonic()
        outcomes = runner.run(jobs, limits)
        run['wall_seconds'] = round(time.monotonic() - start, 3)
        run['loadavg_after'] = os.getloadavg()
        run['end'] = utc_now()
    failures = [f'{o.build}/{o.id}: exit {o.exit}' for o in outcomes if o.exit != 0]
    failures += [f'{o.build}/{o.id}: {p}' for o in outcomes for p in o.problems]
    changed = {}
    for cpp in trees:
        files = changed_between(before[cpp], tree_state(cpp, [cpp / 'tmp', out]))
        if files:
            changed[str(cpp)] = files
            failures += [f'source tree changed: {cpp / f}' for f in files[:20]]
    run['source_tree_changed'] = changed
    run['failures'] = failures
    by_build: dict[str, dict[str, Outcome]] = {}
    for o in outcomes:
        by_build.setdefault(o.build, {})[o.id] = o
    sets = [write_set(b, out, by_build.get(b.name, {}), args.build_distributed) for b in builds]
    run['sets'] = [{'build': s['build'], 'backend': s['backend'], 'gpu': s['gpu']} for s in sets]
    (out / 'run.json').write_text(json.dumps(run, indent=1) + '\n', encoding='utf-8')
    write_units_tsv(out / 'units.tsv', builds, outcomes)
    save_history(history_path, history, builds, outcomes)
    print(f'wall {run["wall_seconds"]:.1f}s; output in {out}', flush=True)
    for failure in failures:
        print(f'FAILED {failure}', flush=True)
    return (1 if failures else 0), sets


# ---- comparing ------------------------------------------------------------------------------------------------------

def load_set(folder: Path) -> dict:
    with open(folder / 'set.json', encoding='utf-8') as f:
        return json.load(f)


def ran(data: dict) -> list[dict]:
    return [u for u in data['units'] if 'exit' in u]


# Collected under extra/ but not compared: configs/gtp_example.cfg sets logDir = gtp_logs, so dataminesgfs in
# runcmdtests.sh and the canary lines of runsearchtests.sh leave logs named by their start time and a random number.
NOT_COMPARED = ('gtp_logs/',)


def set_files(folder: Path, data: dict) -> dict[str, Path]:
    """The comparison keys of what a set's units wrote, and where the files are."""
    files = {}
    for sub, prefix in (('results', 'tests/results/'), ('extra', '')):
        root = folder / sub
        if root.is_dir():
            for path in root.rglob('*'):
                key = prefix + path.relative_to(root).as_posix()
                if path.is_file() and not key.startswith(NOT_COMPARED):
                    files[key] = path
    for unit in ran(data):
        for key, ext in ((unit['stdout_key'], 'stdout'), (unit['stderr_key'], 'stderr')):
            if key:
                files[key] = folder / 'logs' / f'{unit["id"]}.{ext}'
    return files


def missing_outputs(data: dict, files: dict[str, Path]) -> set[str]:
    """Exact outputs promised by executed units, or recorded as written, that are absent from the collection."""
    required = {key for unit in ran(data)
                for key in unit['outputs'] + unit.get('written', []) + [unit['stdout_key'], unit['stderr_key']]
                if key and not key.endswith('/') and not key.startswith(NOT_COMPARED)
                and (not key.startswith('tests/') or key.startswith('tests/results/'))}
    return {key for key in required if key not in files or not files[key].is_file()}


def skipped_model_outputs(data: dict) -> set[str]:
    """Use the saved execution plan, not today's model directory or the comparison rule alone."""
    return {key for unit in data['units']
            for key in (unit.get('model_skipped_outputs', []) if 'exit' in unit else
                        unit['outputs'] if unit.get('skip', '').startswith('needs ') else [])}


def sides(folder: Path) -> dict[str, Path]:
    """The set folders (one per backend) of an output folder or of one side of a pair."""
    return {p.name: p for p in sorted(folder.iterdir()) if (p / 'set.json').is_file()}


def compare_base_head(rules: kg.Rules, base: Path, head: Path) -> list[tuple[str, list[kg.Result], list[str]]]:
    reports = []
    base_sets, head_sets = sides(base), sides(head)
    if not base_sets and not head_sets:
        raise ScriptError(f'neither {base} nor {head} holds any set.json folders')
    for name in sorted(set(base_sets) | set(head_sets)):
        notes = []
        if name not in base_sets or name not in head_sets:
            where = 'head' if name in head_sets else 'base'
            reports.append((name, [kg.Result(f'<{name} build>', 'MISSING', f'only in {where}')], notes))
            continue
        b, h = load_set(base_sets[name]), load_set(head_sets[name])
        if b['scripts'] != h['scripts']:
            notes.append('the test scripts differ between base and head, so the units may differ')
        env = kg.Env(h['backend'], h.get('gpu'), h.get('build_distributed'))
        bf, hf = set_files(base_sets[name], b), set_files(head_sets[name], h)
        declared = {o for d in (b, h) for u in ran(d) for o in u['outputs'] + u.get('deleted', [])
                    if not o.endswith('/')}
        bm, hm = missing_outputs(b, bf), missing_outputs(h, hf)
        bs, hs = skipped_model_outputs(b), skipped_model_outputs(h)
        results = []
        for key in sorted(set(bf) | set(hf) | declared | bm | hm):
            if key in bm or key in hm:
                where = 'base and head' if key in bm and key in hm else 'base' if key in bm else 'head'
                results.append(kg.Result(key, 'MISSING', f'expected output missing in {where}'))
                continue
            res = kg.compare_one(rules, 'base-vs-head', env, key, bf.get(key), hf.get(key),
                                 expected_model_skipped=key in bs, actual_model_skipped=key in hs)
            if res.status == 'NOT-COMMITTED':
                res = kg.Result(key, 'MISSING', 'only in head')
            elif res.status == 'MISSING' and res.detail == 'no regenerated file':
                res = kg.Result(key, 'MISSING', 'only in base')
            results.append(res)
        reports.append((name, results, notes))
    return reports


def ignored_by_git(cpp: Path, keys: list[str]) -> set[str]:
    if not keys:
        return set()
    try:
        proc = subprocess.run(['git', 'check-ignore', '--stdin'], cwd=cpp, input='\n'.join(keys) + '\n',
                              capture_output=True, text=True)
    except OSError:
        return set()
    return set(proc.stdout.split('\n')) - {''}


def compare_committed(rules: kg.Rules, folder: Path, cpp: Path | None = None) -> tuple[list[kg.Result], list[str]]:
    data = load_set(folder)
    cpp = cpp or Path(data['cpp'])
    env = kg.Env(data['backend'], data.get('gpu'), data.get('build_distributed'))
    files = {k: v for k, v in set_files(folder, data).items() if k.startswith('tests/results/')}
    keys = set(files)
    for unit in ran(data):
        for out in unit['outputs'] + unit.get('deleted', []):
            if not out.startswith('tests/results/'):
                continue
            if out.endswith('/'):
                root = cpp / out
                if root.is_dir():
                    keys |= {out + p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()}
            else:
                keys.add(out)
    missing = {key for key in missing_outputs(data, files) if key.startswith('tests/results/')}
    skipped = skipped_model_outputs(data)
    keys |= missing
    results = [kg.Result(key, 'MISSING', 'expected output missing in run') if key in missing else
               kg.compare_one(rules, 'vs-committed', env, key, cpp / key, files.get(key),
                              actual_model_skipped=key in skipped) for key in sorted(keys)]
    new = [r.key for r in results if r.status == 'NOT-COMMITTED']
    ignored = ignored_by_git(cpp, new)
    for r in results:
        if r.status == 'NOT-COMMITTED':
            r.detail = 'git ignores it' if r.key in ignored else 'not committed and not ignored: git status shows it'
    committed_root = cpp / 'tests' / 'results'
    untouched = sum(1 for p in committed_root.rglob('*') if p.is_file()
                    and 'tests/results/' + p.relative_to(committed_root).as_posix() not in keys)
    notes = [f'{untouched} committed files under tests/results were not made by this run (units not run, or '
             'outputs no script line writes)']
    return results, notes


class Tee:
    def __init__(self, *streams: TextIO):
        self.streams = streams

    def write(self, text: str):
        for s in self.streams:
            s.write(text)


def write_report(path: Path, title: str, reports: list[tuple[str, list[kg.Result], list[str]]],
                 max_diff_lines: int) -> int:
    status = 0
    with open(path, 'w', encoding='utf-8') as f:
        out = Tee(sys.stdout, f)
        out.write(f'== {title}\n')
        for name, results, notes in reports:
            out.write(f'-- {name}\n')
            for note in notes:
                out.write(f'note: {note}\n')
            if kg.report(results, out, max_diff_lines, verbose=False):
                status = 2
    print(f'report: {path}', flush=True)
    return status


# ---- command line ---------------------------------------------------------------------------------------------------

def cmd_list(args) -> int:
    cpp = Path(args.cpp)
    units, downloads = parse_units(cpp, args.backend)
    for unit in units:
        notes = []
        if unit.substituted:
            notes.append('inputsNHWC false -> true true')
        if unit.skip:
            notes.append(f'skip: {unit.skip}')
        if unit.duplicates:
            notes.append('also ' + ', '.join(unit.duplicates))
        if unit.left_out:
            notes.append('leaves out ' + ', '.join(unit.left_out))
        print(f'{unit.id:<36} {unit.bundle:<8} {",".join(unit.sources):<34} {"; ".join(notes)}')
    runnable = [u for u in units if not u.skip]
    print(f'{len(units)} units, {len(runnable)} to run, {len(units) - len(runnable)} skipped, '
          f'{sum(len(u.duplicates) for u in units)} duplicate lines')
    for where, url in downloads:
        print(f'download (not done): {where} {url}')
    return 0


def default_out(cpp: Path, label: str) -> Path:
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    return cpp / OUTPUT_FOLDER / f'{stamp}-{label}'


def selection(args) -> tuple[set[str], set[str] | None]:
    bundles = set(args.bundles.split(','))
    unknown = bundles - set(BUNDLES)
    if unknown:
        raise ScriptError(f'unknown bundles {sorted(unknown)}; the bundles are {", ".join(BUNDLES)}')
    return bundles, (set(args.only.split(',')) if args.only else None)


def check_unique(builds: list[Build]) -> None:
    names = [b.name for b in builds]
    for name in set(names):
        if names.count(name) > 1:
            raise ScriptError(f'two builds would both be {name}; give one katago per backend and side')


def cmd_run(args) -> int:
    cpp = Path(args.cpp)
    bundles, only = selection(args)
    builds = [make_build('', Path(k), cpp, bundles, only) for k in args.katago]
    check_unique(builds)
    out = Path(args.out) if args.out else default_out(cpp, 'run')
    status, sets = execute(builds, out, args)
    if args.no_compare:
        return status
    rules = kg.Rules.load(args.rules)
    reports = []
    for s in sets:
        results, notes = compare_committed(rules, out / s['backend'])
        reports.append((s['build'], results, notes))
    compared = write_report(out / 'compare-committed.txt', 'vs-committed', reports, args.max_diff_lines)
    return status or compared


def cmd_pair(args) -> int:
    cpp = Path(args.cpp)
    bundles, only = selection(args)
    builds = [make_build('base', Path(k), Path(args.base_cpp or cpp), bundles, only) for k in args.base]
    builds += [make_build('head', Path(k), Path(args.head_cpp or cpp), bundles, only) for k in args.head]
    check_unique(builds)
    out = Path(args.out) if args.out else default_out(cpp, 'pair')
    status, _ = execute(builds, out, args)
    rules = kg.Rules.load(args.rules)
    reports = compare_base_head(rules, out / 'base', out / 'head')
    compared = write_report(out / 'compare-base-vs-head.txt', 'base-vs-head', reports, args.max_diff_lines)
    return status or compared


def cmd_compare(args) -> int:
    rules = kg.Rules.load(args.rules)
    if args.committed:
        folder = Path(args.committed)
        reports = []
        for name, set_folder in sides(folder).items():
            results, notes = compare_committed(rules, set_folder, Path(args.cpp) if args.cpp else None)
            reports.append((name, results, notes))
        if not reports:
            raise ScriptError(f'{folder} holds no set.json folders')
        return write_report(folder / 'compare-committed.txt', 'vs-committed', reports, args.max_diff_lines)
    if len(args.folders) != 2:
        raise ScriptError('compare needs BASE and HEAD folders, or --committed FOLDER')
    base, head = (Path(f) for f in args.folders)
    reports = compare_base_head(rules, base, head)
    return write_report(head / 'compare-base-vs-head.txt', 'base-vs-head', reports, args.max_diff_lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--rules', type=Path, default=kg.DEFAULT_RULES)
    sub = parser.add_subparsers(dest='command', required=True)

    p = sub.add_parser('list', help='the units of the scripts')
    p.add_argument('--cpp', default=str(CPP_DIR))
    p.add_argument('--backend', default='eigen', help='eigen, or the name of another backend (default: eigen)')

    def run_options(p):
        p.add_argument('--cpp', default=str(CPP_DIR), help='the cpp folder whose scripts and tests run')
        p.add_argument('--bundles', default=','.join(BUNDLES), help='core, search, fp16, limited (default: all)')
        p.add_argument('--only', help='run only these unit ids, as list prints them')
        p.add_argument('--jobs', type=int, help='CPU pool size (default 8 for one Eigen build, 12 for more)')
        p.add_argument('--gpu-jobs', type=int, default=4, help='GPU pool size (default %(default)s)')
        p.add_argument('--out', help='output folder (default cpp/tmp/kg-local-tests/<UTC time>-<command>)')
        p.add_argument('--keep-work', action='store_true', help='keep the work folders of units that passed')
        p.add_argument('--lock-file', help='hold flock on this file for the whole run')
        p.add_argument('--durations', help='unit times of earlier runs (default: durations.json next to --out)')
        p.add_argument('--build-distributed', type=int, choices=(0, 1), default=0,
                       help='whether the builds have BUILD_DISTRIBUTED (default %(default)s)')
        p.add_argument('--max-diff-lines', type=int, default=80)

    p = sub.add_parser('run', help='run the units of one or more builds, then compare with the committed outputs')
    p.add_argument('--katago', action='append', required=True, help='a katago binary; repeat for other backends')
    p.add_argument('--no-compare', action='store_true')
    run_options(p)

    p = sub.add_parser('pair', help='run base and head builds together, then compare them')
    p.add_argument('--base', action='append', required=True, help='base katago; repeat for other backends')
    p.add_argument('--head', action='append', required=True, help='head katago; repeat for other backends')
    p.add_argument('--base-cpp', help='cpp folder of the base revision (default --cpp)')
    p.add_argument('--head-cpp', help='cpp folder of the head revision (default --cpp)')
    run_options(p)

    p = sub.add_parser('compare', help='compare two output folders, or one with the committed outputs')
    p.add_argument('folders', nargs='*', help='BASE HEAD: output folders of run, or the base and head of a pair')
    p.add_argument('--committed', help='compare this output folder with the committed outputs instead')
    p.add_argument('--cpp', help='with --committed: the cpp folder holding them (default: the one the run used)')
    p.add_argument('--max-diff-lines', type=int, default=80)

    args = parser.parse_args(argv)
    try:
        return {'list': cmd_list, 'run': cmd_run, 'pair': cmd_pair, 'compare': cmd_compare}[args.command](args)
    except (ScriptError, kg.RulesError) as e:
        print(f'error: {e}', file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print('interrupted', file=sys.stderr)
        return 130


if __name__ == '__main__':
    sys.exit(main())
