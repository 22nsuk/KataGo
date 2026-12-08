#!/usr/bin/env python3
"""Compare KataGo test outputs with the committed expected outputs, applying the fork's rules for lines and
files that may differ (cpp/tests/kg_expected_output_rules.json; the policy is docs/KG_EXPECTED_OUTPUTS.md).

  compare       Compare files, two result trees, or the files git reports as changed, in one of the rules'
                modes.
  run-fixtures  Regenerate the fork's fixtures that the Eigen CI job checks, with the command lines of
                cpp/runcmdtests.sh itself, so the check cannot drift from the script.
"""
from __future__ import annotations

import argparse
import difflib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Iterable, TextIO

CPP_DIR = Path(__file__).resolve().parent.parent / 'cpp'
DEFAULT_RULES = CPP_DIR / 'tests' / 'kg_expected_output_rules.json'
SCHEMA = 'kg-expected-output-rules/v1'

RULE_KEYS = {'id', 'kind', 'modes', 'when', 'files', 'action', 'line_regex', 'replacement', 'rel_tol', 'abs_tol',
             'reason', 'evidence', 'note'}
WHEN_KEYS = {'backend', 'backend_not', 'gpu_not_matching', 'build_distributed'}
SKIP_ACTIONS = {'ignore-file', 'skip-vs-committed', 'skip-if-missing-models'}
LINE_ACTIONS = {'drop-lines', 'mask'}
TOLERANCE_ACTIONS = {'numeric-tolerance'}
ALL_ACTIONS = SKIP_ACTIONS | LINE_ACTIONS | TOLERANCE_ACTIONS
FIXTURE_KEYS = {'description', 'gtp_loop', 'analysis_loop', 'lines_writing'}


class RulesError(ValueError):
    pass


class Env:
    """What the comparison knows about the build that made the actual outputs."""
    def __init__(self, backend: str | None = None, gpu: str | None = None, build_distributed: int | None = None):
        self.backend = backend
        self.gpu = gpu
        self.build_distributed = build_distributed


def glob_to_regex(pattern: str) -> re.Pattern[str]:
    """Path glob with **: '*' and '?' stay within one path segment, '**/' spans any number of them."""
    out = []
    i = 0
    while i < len(pattern):
        if pattern.startswith('**/', i):
            out.append('(?:.*/)?')
            i += 3
        elif pattern.startswith('**', i):
            out.append('.*')
            i += 2
        elif pattern[i] == '*':
            out.append('[^/]*')
            i += 1
        elif pattern[i] == '?':
            out.append('[^/]')
            i += 1
        else:
            out.append(re.escape(pattern[i]))
            i += 1
    return re.compile(''.join(out) + r'\Z')


def is_glob(pattern: str) -> bool:
    return any(c in pattern for c in '*?')


class Rules:
    def __init__(self, data: dict):
        if data.get('schema') != SCHEMA:
            raise RulesError(f'schema must be {SCHEMA!r}, not {data.get("schema")!r}')
        self.modes = set(data['modes'])
        self.actions = set(data['actions'])
        if self.actions != ALL_ACTIONS:
            raise RulesError(f'actions must be exactly {sorted(ALL_ACTIONS)}')
        self.rules = data['rules']
        self.fixtures = data.get('eigen_ci_fixtures', {})
        seen = set()
        for rule in self.rules:
            rid = rule.get('id')
            unknown = set(rule) - RULE_KEYS
            if unknown:
                raise RulesError(f'{rid}: unknown keys {sorted(unknown)}')
            if not rid or rid in seen:
                raise RulesError(f'rule id missing or repeated: {rid!r}')
            seen.add(rid)
            if rule['action'] not in self.actions:
                raise RulesError(f'{rid}: unknown action {rule["action"]!r}')
            if not rule.get('modes') or not set(rule['modes']) <= self.modes:
                raise RulesError(f'{rid}: modes must be a non-empty subset of {sorted(self.modes)}')
            if not rule.get('files'):
                raise RulesError(f'{rid}: files is empty')
            if not rule.get('reason') or not rule.get('evidence'):
                raise RulesError(f'{rid}: every rule needs a reason and evidence')
            unknown = set(rule.get('when', {})) - WHEN_KEYS
            if unknown:
                raise RulesError(f'{rid}: unknown conditions {sorted(unknown)}')
            if rule['action'] in LINE_ACTIONS:
                rule['_regex'] = re.compile(rule['line_regex'])
                if rule['action'] == 'mask' and 'replacement' not in rule:
                    raise RulesError(f'{rid}: mask needs a replacement')
            elif 'line_regex' in rule:
                raise RulesError(f'{rid}: line_regex only goes with {sorted(LINE_ACTIONS)}')
            if rule['action'] in TOLERANCE_ACTIONS:
                for name in ('rel_tol', 'abs_tol'):
                    value = rule.get(name)
                    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value < 1:
                        raise RulesError(f'{rid}: {name} must be a number from 0 up to, not including, 1')
                if 'base-vs-head' in rule['modes']:
                    raise RulesError(f'{rid}: base-vs-head compares two builds on one machine, which give the same '
                                     'bits; it allows no tolerance')
            elif 'rel_tol' in rule or 'abs_tol' in rule:
                raise RulesError(f'{rid}: rel_tol and abs_tol only go with {sorted(TOLERANCE_ACTIONS)}')
            rule['_files'] = [glob_to_regex(f) for f in rule['files']]
        unknown = set(self.fixtures) - FIXTURE_KEYS
        if unknown:
            raise RulesError(f'eigen_ci_fixtures: unknown keys {sorted(unknown)}')

    @classmethod
    def load(cls, path: Path) -> 'Rules':
        with open(path, encoding='utf-8') as f:
            return cls(json.load(f))

    def applicable(self, key: str, mode: str, env: Env) -> list[dict]:
        if mode not in self.modes:
            raise RulesError(f'unknown mode {mode!r}; the rules know {sorted(self.modes)}')
        return [r for r in self.rules
                if mode in r['modes'] and condition_holds(r, env) and any(p.match(key) for p in r['_files'])]


def condition_holds(rule: dict, env: Env) -> bool:
    when = rule.get('when', {})
    if 'backend' in when and env.backend != when['backend']:
        return False
    if 'backend_not' in when and (env.backend is None or env.backend == when['backend_not']):
        return False
    if 'gpu_not_matching' in when and (env.gpu is None or re.search(when['gpu_not_matching'], env.gpu)):
        return False
    if 'build_distributed' in when and env.build_distributed != when['build_distributed']:
        return False
    return True


def normalize(lines: list[str], rules: Iterable[dict]) -> list[str]:
    for rule in rules:
        if rule['action'] == 'drop-lines':
            lines = [line for line in lines if not rule['_regex'].search(line)]
        elif rule['action'] == 'mask':
            lines = [rule['_regex'].sub(rule['replacement'], line) for line in lines]
    return lines


# A decimal number not glued to a word before it: '0.25', '-1.5e-07', '+43.7', and the '113.68' of '113.68c'.
# Digits inside a word, such as the coordinate G6 or the inside of a hex hash, are not numbers. Nor is an exponent
# that a word goes on after, or one with an uppercase E: KataGo prints exponents with a lowercase e and hashes in
# uppercase hex (Global::uint64ToHexString), so the hash 100000E5F0 starts with the integer 100000, not with 1e10.
NUMBER = re.compile(r'(?<![\w.])([-+]?(?:\d+\.\d*|\.\d+|\d+)(?:e[-+]?\d+(?![\w.]))?)(?![\d.])')
NUMBER_PARTS = re.compile(r'[-+]?\d*(?:\.(\d*))?(?:e([-+]?\d+))?')
# The coarsest last printed digit, as a power of ten, that may flip at a rounding boundary: hundredths, as in 17.60c.
# A number printed to tenths (komi 7.5, the lead +43.7 of a search summary) is printed far coarser than float noise,
# so a change in its last digit is a real change.
ROUNDING_FLIP_COARSEST_DIGIT = -2


def last_digit_exponent(number: str) -> int:
    """The power of ten of one unit in the last printed digit: -6 for '0.000034', -15 for '1.84059871e-07'."""
    match = NUMBER_PARTS.fullmatch(number)
    return int(match.group(2) or 0) - len(match.group(1) or '')


def is_decimal(number: str) -> bool:
    return '.' in number or 'e' in number


def numeric_deviation(expected: list[str], actual: list[str], rel_tol: float, abs_tol: float) -> float | None:
    """For two texts that differ only in decimal numbers, the largest |a - b| as a fraction of what is allowed:
    abs_tol + rel_tol * max(|a|, |b|), plus one unit in the last printed digit where that digit is a hundredth or
    finer, so that a value printed either side of a rounding boundary still matches. None when they differ in
    anything else, including integers, which count things (moves, visits, rows) and must match exactly, or when a
    number is further apart than allowed."""
    if len(expected) != len(actual):
        return None
    worst = 0.0
    for exp_line, act_line in zip(expected, actual):
        if exp_line == act_line:
            continue
        exp_parts = NUMBER.split(exp_line)
        act_parts = NUMBER.split(act_line)
        if len(exp_parts) != len(act_parts):
            return None
        for i, (a, b) in enumerate(zip(exp_parts, act_parts)):
            if a == b:
                continue
            # split() puts the numbers at the odd indices.
            if i % 2 == 0 or not (is_decimal(a) and is_decimal(b)):
                return None
            x, y = float(a), float(b)
            if not (math.isfinite(x) and math.isfinite(y)):
                return None
            digit = max(last_digit_exponent(a), last_digit_exponent(b))
            flip = 10.0 ** digit if digit <= ROUNDING_FLIP_COARSEST_DIGIT else 0.0
            allowed = abs_tol + rel_tol * max(abs(x), abs(y)) + flip
            worst = max(worst, abs(x - y) / allowed)
            if worst > 1:
                return None
    return worst


def read_lines(path: Path) -> list[str]:
    with open(path, encoding='utf-8', errors='surrogateescape', newline='') as f:
        return f.read().split('\n')


class Result:
    def __init__(self, key: str, status: str, detail: str = '', diff: list[str] | None = None):
        self.key = key
        self.status = status
        self.detail = detail
        self.diff = diff or []

    @property
    def failed(self) -> bool:
        return self.status in ('DIFFERENT', 'MISSING', 'UNTRACKED')


def compare_one(rules: Rules, mode: str, env: Env, key: str, expected: Path | None, actual: Path | None,
                *, expected_model_skipped: bool = False, actual_model_skipped: bool = False) -> Result:
    applicable = rules.applicable(key, mode, env)
    have_expected = expected is not None and expected.is_file()
    have_actual = actual is not None and actual.is_file()
    # A model rule identifies eligible files, not evidence that their commands were skipped.
    # In a build-to-build comparison every absent side needs its own evidence.
    for rule in applicable:
        if rule['action'] == 'skip-if-missing-models' and (
                not have_actual or (mode != 'vs-committed' and not have_expected)):
            if (have_actual or actual_model_skipped) and (
                    mode == 'vs-committed' or have_expected or expected_model_skipped):
                return Result(key, 'SKIPPED', rule['id'])
            return Result(key, 'MISSING', 'model-dependent output missing without a recorded model skip')
    for rule in applicable:
        # ignore-file also covers known orphan outputs. A content-only skip does not excuse missing output.
        if rule['action'] == 'ignore-file' or (rule['action'] == 'skip-vs-committed' and have_actual):
            return Result(key, 'SKIPPED', rule['id'])
    if not have_actual:
        return Result(key, 'MISSING', 'no regenerated file' if have_expected else 'missing on both sides')
    if not have_expected:
        return Result(key, 'NOT-COMMITTED', 'regenerated file has no committed counterpart')
    exp = read_lines(expected)
    act = read_lines(actual)
    if exp == act:
        return Result(key, 'SAME')
    line_rules = [r for r in applicable if r['action'] in LINE_ACTIONS]
    exp_n = normalize(exp, line_rules)
    act_n = normalize(act, line_rules)
    if exp_n == act_n:
        return Result(key, 'SAME-AFTER-RULES', ','.join(r['id'] for r in line_rules))
    tolerance_rules = [r for r in applicable if r['action'] in TOLERANCE_ACTIONS]
    used = ','.join(r['id'] for r in line_rules + tolerance_rules)
    if tolerance_rules:
        # Where several apply, the strictest bound holds.
        worst = numeric_deviation(exp_n, act_n, min(r['rel_tol'] for r in tolerance_rules),
                                  min(r['abs_tol'] for r in tolerance_rules))
        if worst is not None:
            return Result(key, 'SAME-WITHIN-TOLERANCE', f'{used}; largest difference {worst:.0%} of the tolerance')
    diff = list(difflib.unified_diff(exp_n, act_n, f'expected/{key}', f'actual/{key}', lineterm='', n=1))
    return Result(key, 'DIFFERENT', used, diff)


def tree_keys(root: Path, prefix: str) -> set[str]:
    return {prefix + p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()}


def compare_trees(rules: Rules, mode: str, env: Env, expected_root: Path, actual_root: Path,
                  prefix: str) -> list[Result]:
    keys = sorted(tree_keys(expected_root, prefix) | tree_keys(actual_root, prefix))
    results = []
    for key in keys:
        rel = key[len(prefix):]
        results.append(compare_one(rules, mode, env, key, expected_root / rel, actual_root / rel))
    return results


def git(*args: str, cwd: Path) -> bytes:
    return subprocess.run(['git', *args], cwd=cwd, check=True, capture_output=True).stdout


def compare_git_changes(rules: Rules, mode: str, env: Env, directory: Path) -> list[Result]:
    """Compare every file under directory that git status reports, against its version at HEAD. Files git ignores
    (the *.log files the fixture commands write) are not reported; a new file that is neither committed nor ignored
    is UNTRACKED, which fails, unless a rule skips it."""
    top = Path(os.fsdecode(git('rev-parse', '--show-toplevel', cwd=directory).strip()))
    status = git('status', '--porcelain=v1', '-z', '--untracked-files=all', '--no-renames', '--', '.', cwd=directory)
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        for entry in status.split(b'\0'):
            if not entry:
                continue
            code, top_path = entry[:2].decode(), os.fsdecode(entry[3:])
            # Porcelain paths are relative to the top of the repository; rule keys are relative to cpp/.
            key = top_path[len('cpp/'):] if top_path.startswith('cpp/') else top_path
            actual = top / top_path
            if code == '??':
                result = compare_one(rules, mode, env, key, None, actual)
                if result.status == 'NOT-COMMITTED':
                    result = Result(key, 'UNTRACKED', 'git sees a new file that is neither committed nor ignored')
                results.append(result)
                continue
            committed = subprocess.run(['git', 'show', f'HEAD:{top_path}'], cwd=top, capture_output=True)
            expected = None
            if committed.returncode == 0:
                expected = Path(tmp) / key
                expected.parent.mkdir(parents=True, exist_ok=True)
                expected.write_bytes(committed.stdout)
            result = compare_one(rules, mode, env, key, expected, actual)
            if result.status == 'NOT-COMMITTED':
                result = Result(key, 'UNTRACKED', 'added to the index but not committed')
            results.append(result)
    return results


def report(results: list[Result], out: TextIO, max_diff_lines: int, verbose: bool) -> int:
    counts: dict[str, int] = {}
    for res in results:
        counts[res.status] = counts.get(res.status, 0) + 1
        if res.failed or res.status in ('NOT-COMMITTED', 'SAME-WITHIN-TOLERANCE') or verbose:
            out.write(f'{res.status:<17} {res.key}' + (f'  [{res.detail}]' if res.detail else '') + '\n')
        if res.diff:
            shown = res.diff[:max_diff_lines]
            if shown:
                out.write('\n'.join(shown) + '\n')
            if len(res.diff) > len(shown):
                out.write(f'... {len(res.diff) - len(shown)} more diff lines\n')
    out.write('summary: ' + ', '.join(f'{k} {v}' for k, v in sorted(counts.items())) + '\n')
    return 1 if any(res.failed for res in results) else 0


# ---- run-fixtures ---------------------------------------------------------------------------------------------

def runcmdtests_lines(cpp_dir: Path) -> list[str]:
    with open(cpp_dir / 'runcmdtests.sh', encoding='utf-8') as f:
        return f.read().split('\n')


def loop_line(lines: list[str], loop_header: str, command: str) -> str:
    """The command line inside `for CMDFILE in <loop_header>` that feeds $CMDFILE to `./katago <command>`."""
    pattern = re.compile(r'^\s*\./katago ' + re.escape(command) + r' .*<\s*\$CMDFILE\s')
    try:
        start = lines.index(f'for CMDFILE in {loop_header}')
    except ValueError:
        raise RulesError(f'cpp/runcmdtests.sh no longer has the loop "for CMDFILE in {loop_header}"')
    for line in lines[start + 1:]:
        if line.strip() == 'done':
            break
        if pattern.match(line):
            return line.strip()
    raise RulesError(f'cpp/runcmdtests.sh: no "./katago {command} ... < $CMDFILE" line in the {loop_header} loop')


def line_writing(lines: list[str], output: str) -> str:
    found = [line for line in lines if f'1> {output} ' in line + ' ' and './katago ' in line]
    if len(found) != 1:
        raise RulesError(f'cpp/runcmdtests.sh: expected one katago line writing {output}, found {len(found)}')
    return found[0].strip()


def fixture_commands(rules: Rules, cpp_dir: Path) -> list[tuple[str, dict[str, str]]]:
    """Each fixture's command line from cpp/runcmdtests.sh and the loop variables it needs."""
    lines = runcmdtests_lines(cpp_dir)
    fx = rules.fixtures
    commands = []
    if fx.get('gtp_loop'):
        template = loop_line(lines, 'tests/gtp/*', 'gtp')
        for name in fx['gtp_loop']:
            commands.append((template, {'CMDFILE': f'tests/gtp/{name}', 'BASENAME': name}))
    if fx.get('analysis_loop'):
        template = loop_line(lines, 'tests/analysis/*.txt', 'analysis')
        for name in fx['analysis_loop']:
            commands.append((template, {'CMDFILE': f'tests/analysis/{name}', 'BASENAME': name}))
    for output in fx.get('lines_writing', []):
        commands.append((line_writing(lines, output), {}))
    for _, variables in commands:
        cmdfile = variables.get('CMDFILE')
        if cmdfile and not (cpp_dir / cmdfile).is_file():
            raise RulesError(f'fixture input {cmdfile} does not exist')
    return commands


def use_engine(line: str) -> str:
    replaced, n = re.subn(r'(^|\|\s*)\./katago ', r'\1"$KATAGO" ', line)
    if n != 1:
        raise RulesError(f'expected one ./katago call in: {line[:120]}')
    return replaced


def run_fixtures(rules: Rules, cpp_dir: Path, katago: Path) -> int:
    commands = fixture_commands(rules, cpp_dir)
    for sub in ('gtp', 'analysis'):
        (cpp_dir / 'tests' / 'results' / sub).mkdir(parents=True, exist_ok=True)
    status = 0
    for line, variables in commands:
        env = dict(os.environ, KATAGO=str(katago.resolve()), **variables)
        label = variables.get('CMDFILE') or line.split('1> ', 1)[1].split()[0]
        print(f'running {label}', flush=True)
        # The loop variables come in through the environment, as the loop in runcmdtests.sh would set them.
        proc = subprocess.run(['bash', '-eu', '-c', use_engine(line)], cwd=cpp_dir, env=env)
        if proc.returncode != 0:
            print(f'::error::{label} exited with {proc.returncode}', flush=True)
            status = 1
    return status


# ---- command line ---------------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--rules', type=Path, default=DEFAULT_RULES)
    sub = parser.add_subparsers(dest='command', required=True)

    cmp_parser = sub.add_parser('compare', help='compare files or result trees')
    cmp_parser.add_argument('--mode', required=True)
    cmp_parser.add_argument('--backend', help='eigen, cuda, opencl, ... of the build that made the actual outputs')
    cmp_parser.add_argument('--gpu', help='GPU name of that build, as in its "Found GPU" log line')
    cmp_parser.add_argument('--build-distributed', type=int, choices=(0, 1))
    cmp_parser.add_argument('--pair', nargs=3, action='append', default=[], metavar=('KEY', 'EXPECTED', 'ACTUAL'),
                            help='KEY is the path relative to cpp/ that the rules match, e.g. '
                                 'tests/results/runOutputTests.txt')
    cmp_parser.add_argument('--trees', nargs=2, metavar=('EXPECTED_DIR', 'ACTUAL_DIR'),
                            help='compare every file under two result folders')
    cmp_parser.add_argument('--git-changes', type=Path, metavar='DIR',
                            help='compare every file under DIR that git status reports with its version at HEAD')
    cmp_parser.add_argument('--key-prefix', default='tests/results/',
                            help='prefix that turns a path under --trees into a key (default: %(default)s)')
    cmp_parser.add_argument('--max-diff-lines', type=int, default=80)
    cmp_parser.add_argument('--verbose', action='store_true', help='list every file, not only failures')

    run_parser = sub.add_parser('run-fixtures', help='regenerate the fork fixtures listed in the rules')
    run_parser.add_argument('--katago', type=Path, required=True)
    run_parser.add_argument('--cpp', type=Path, default=CPP_DIR)

    args = parser.parse_args(argv)
    rules = Rules.load(args.rules)
    if args.command == 'run-fixtures':
        return run_fixtures(rules, args.cpp, args.katago)

    if not args.pair and not args.trees and not args.git_changes:
        parser.error('compare needs --pair, --trees or --git-changes')
    env = Env(args.backend, args.gpu, args.build_distributed)
    results = [compare_one(rules, args.mode, env, key, Path(e), Path(a)) for key, e, a in args.pair]
    if args.trees:
        results += compare_trees(rules, args.mode, env, Path(args.trees[0]), Path(args.trees[1]), args.key_prefix)
    if args.git_changes:
        results += compare_git_changes(rules, args.mode, env, args.git_changes)
    return report(results, sys.stdout, args.max_diff_lines, args.verbose)


if __name__ == '__main__':
    sys.exit(main())
