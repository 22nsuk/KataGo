#!/usr/bin/env python3
"""Compare KataGo test outputs with the committed expected outputs, applying the fork's rules for lines and
files that may differ (cpp/tests/kg_expected_output_rules.json; the policy is docs/KG_EXPECTED_OUTPUTS.md).

  compare       Compare files, or two result trees, in one of the rules' modes.
  run-fixtures  Regenerate the fork's fixtures that the Eigen CI job checks, with the command lines of
                cpp/runcmdtests.sh itself, so the check cannot drift from the script.
"""
from __future__ import annotations

import argparse
import difflib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Iterable, TextIO

CPP_DIR = Path(__file__).resolve().parent.parent / 'cpp'
DEFAULT_RULES = CPP_DIR / 'tests' / 'kg_expected_output_rules.json'
SCHEMA = 'kg-expected-output-rules/v1'

RULE_KEYS = {'id', 'kind', 'modes', 'when', 'files', 'action', 'line_regex', 'replacement', 'reason',
             'evidence', 'note'}
WHEN_KEYS = {'backend', 'backend_not', 'gpu_not_matching', 'build_distributed'}
SKIP_ACTIONS = {'ignore-file', 'skip-vs-committed', 'skip-if-missing-models'}
LINE_ACTIONS = {'drop-lines', 'mask'}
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
        if self.actions != SKIP_ACTIONS | LINE_ACTIONS:
            raise RulesError(f'actions must be exactly {sorted(SKIP_ACTIONS | LINE_ACTIONS)}')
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
        return self.status in ('DIFFERENT', 'MISSING')


def compare_one(rules: Rules, mode: str, env: Env, key: str, expected: Path | None, actual: Path | None) -> Result:
    applicable = rules.applicable(key, mode, env)
    for rule in applicable:
        if rule['action'] in ('ignore-file', 'skip-vs-committed'):
            return Result(key, 'SKIPPED', rule['id'])
    have_expected = expected is not None and expected.is_file()
    have_actual = actual is not None and actual.is_file()
    if not have_actual:
        for rule in applicable:
            if rule['action'] == 'skip-if-missing-models':
                return Result(key, 'SKIPPED', rule['id'])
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
    diff = list(difflib.unified_diff(exp_n, act_n, f'expected/{key}', f'actual/{key}', lineterm='', n=1))
    return Result(key, 'DIFFERENT', ','.join(r['id'] for r in line_rules), diff)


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


def report(results: list[Result], out: TextIO, max_diff_lines: int, verbose: bool) -> int:
    counts: dict[str, int] = {}
    for res in results:
        counts[res.status] = counts.get(res.status, 0) + 1
        if res.failed or res.status == 'NOT-COMMITTED' or verbose:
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

    if not args.pair and not args.trees:
        parser.error('compare needs --pair or --trees')
    env = Env(args.backend, args.gpu, args.build_distributed)
    results = [compare_one(rules, args.mode, env, key, Path(e), Path(a)) for key, e, a in args.pair]
    if args.trees:
        results += compare_trees(rules, args.mode, env, Path(args.trees[0]), Path(args.trees[1]), args.key_prefix)
    return report(results, sys.stdout, args.max_diff_lines, args.verbose)


if __name__ == '__main__':
    sys.exit(main())
