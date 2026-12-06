#!/usr/bin/env python3
"""Checks for python/kg_expected_outputs.py and the rules file it reads."""
from __future__ import annotations

import io
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kg_expected_outputs as kg  # noqa: E402

REPO = Path(__file__).resolve().parent.parent


def minimal_rules(*rules: dict, fixtures: dict | None = None) -> kg.Rules:
    data = {
        'schema': kg.SCHEMA,
        'modes': {'vs-committed': '', 'base-vs-head': ''},
        'actions': {a: '' for a in kg.SKIP_ACTIONS | kg.LINE_ACTIONS},
        'rules': [dict(r, reason=r.get('reason', 'r'), evidence=r.get('evidence', ['e'])) for r in rules],
    }
    if fixtures is not None:
        data['eigen_ci_fixtures'] = fixtures
    return kg.Rules(data)


class TempFiles:
    def __init__(self):
        self.dir = tempfile.TemporaryDirectory()
        self.root = Path(self.dir.name)

    def write(self, name: str, text: str) -> Path:
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text.encode('utf-8'))
        return path


class GlobTest(unittest.TestCase):
    def test_double_star_spans_folders_and_none(self):
        regex = kg.glob_to_regex('tests/results/**/*.log')
        self.assertTrue(regex.match('tests/results/x.log'))
        self.assertTrue(regex.match('tests/results/gtp/x.txt.log'))
        self.assertTrue(regex.match('tests/results/a/b/x.log'))
        self.assertFalse(regex.match('tests/results/gtp/x.txt.stdout'))

    def test_single_star_stays_in_one_folder(self):
        regex = kg.glob_to_regex('tests/results/run*.txt')
        self.assertTrue(regex.match('tests/results/runOutputTests.txt'))
        self.assertFalse(regex.match('tests/results/gtp/run.txt'))


class CompareTest(unittest.TestCase):
    def setUp(self):
        self.files = TempFiles()
        self.addCleanup(self.files.dir.cleanup)

    def compare(self, rules, key, expected, actual, mode='vs-committed', env=None):
        exp = self.files.write('exp/' + key, expected) if expected is not None else None
        act = self.files.write('act/' + key, actual) if actual is not None else None
        return kg.compare_one(rules, mode, env or kg.Env(), key, exp, act)

    def test_build_distributed_line_is_dropped_only_for_builds_without_it(self):
        rules = minimal_rules({'id': 'b', 'kind': 'build-config', 'modes': ['vs-committed'],
                               'when': {'build_distributed': 0}, 'files': ['tests/results/runOutputTests.txt'],
                               'action': 'drop-lines', 'line_regex': '^All task parsing tests passed!$'})
        key = 'tests/results/runOutputTests.txt'
        committed = 'a\nAll task parsing tests passed!\nb\n'
        self.assertEqual(self.compare(rules, key, committed, 'a\nb\n', env=kg.Env('eigen', None, 0)).status,
                         'SAME-AFTER-RULES')
        self.assertEqual(self.compare(rules, key, committed, 'a\nb\n', env=kg.Env('eigen', None, 1)).status,
                         'DIFFERENT')
        result = self.compare(rules, key, committed, 'a\nc\n', env=kg.Env('eigen', None, 0))
        self.assertEqual(result.status, 'DIFFERENT')
        self.assertIn('+c', result.diff)

    def test_mask_applies_to_both_sides(self):
        rules = minimal_rules({'id': 'g', 'kind': 'gpu', 'modes': ['vs-committed'], 'files': ['**/*.log'],
                               'action': 'mask', 'line_regex': r'Found GPU .* memory \d+', 'replacement': 'GPU'})
        result = self.compare(rules, 'tests/results/x.log', ': Found GPU A memory 1\nz\n', ': Found GPU B memory 2\nz\n')
        self.assertEqual(result.status, 'SAME-AFTER-RULES')

    def test_mode_and_conditions_select_rules(self):
        rules = minimal_rules(
            {'id': 'eigen-fixture', 'kind': 'backend', 'modes': ['vs-committed'], 'when': {'backend_not': 'eigen'},
             'files': ['tests/results/gtp/f.stdout'], 'action': 'skip-vs-committed'},
            {'id': 'other-gpu', 'kind': 'gpu', 'modes': ['vs-committed'],
             'when': {'backend': 'cuda', 'gpu_not_matching': 'RTX A5000'},
             'files': ['tests/results/gtp/g.stdout'], 'action': 'skip-vs-committed'})
        f, g = 'tests/results/gtp/f.stdout', 'tests/results/gtp/g.stdout'
        self.assertEqual(self.compare(rules, f, '1\n', '2\n', env=kg.Env('cuda', 'X', 0)).status, 'SKIPPED')
        self.assertEqual(self.compare(rules, f, '1\n', '2\n', env=kg.Env('eigen', None, 0)).status, 'DIFFERENT')
        self.assertEqual(self.compare(rules, f, '1\n', '2\n', mode='base-vs-head',
                                      env=kg.Env('cuda', 'X', 0)).status, 'DIFFERENT')
        self.assertEqual(self.compare(rules, g, '1\n', '2\n', env=kg.Env('cuda', 'NVIDIA GeForce RTX 4090', 0)).status,
                         'SKIPPED')
        self.assertEqual(self.compare(rules, g, '1\n', '2\n', env=kg.Env('cuda', 'NVIDIA RTX A5000', 0)).status,
                         'DIFFERENT')
        self.assertEqual(self.compare(rules, g, '1\n', '2\n', env=kg.Env('cuda', None, 0)).status, 'DIFFERENT')

    def test_missing_outputs(self):
        rules = minimal_rules({'id': 'm', 'kind': 'missing-input', 'modes': ['vs-committed'],
                               'files': ['tests/results/big.txt'], 'action': 'skip-if-missing-models'})
        self.assertEqual(self.compare(rules, 'tests/results/big.txt', '1\n', None).status, 'SKIPPED')
        self.assertEqual(self.compare(rules, 'tests/results/big.txt', '1\n', '2\n').status, 'DIFFERENT')
        self.assertEqual(self.compare(rules, 'tests/results/small.txt', '1\n', None).status, 'MISSING')
        self.assertEqual(self.compare(rules, 'tests/results/new.log', None, '1\n').status, 'NOT-COMMITTED')

    def test_trailing_newline_counts(self):
        rules = minimal_rules({'id': 'x', 'kind': 'k', 'modes': ['vs-committed'], 'files': ['nothing'],
                               'action': 'ignore-file'})
        self.assertEqual(self.compare(rules, 'tests/results/a.txt', 'a\n', 'a').status, 'DIFFERENT')

    def test_report_exit_status(self):
        out = io.StringIO()
        ok = [kg.Result('a', 'SAME'), kg.Result('b', 'SKIPPED', 'r'), kg.Result('c', 'NOT-COMMITTED')]
        self.assertEqual(kg.report(ok, out, 10, False), 0)
        self.assertEqual(kg.report(ok + [kg.Result('d', 'MISSING')], out, 10, False), 1)

    def test_bad_rules_are_refused(self):
        with self.assertRaises(kg.RulesError):
            minimal_rules({'id': 'x', 'kind': 'k', 'modes': ['vs-committed'], 'files': ['a'], 'action': 'mask',
                           'line_regex': 'a'})
        with self.assertRaises(kg.RulesError):
            minimal_rules({'id': 'x', 'kind': 'k', 'modes': ['vs-committed'], 'files': ['a'],
                           'action': 'ignore-file', 'when': {'gpu': 'x'}})
        with self.assertRaises(kg.RulesError):
            minimal_rules({'id': 'x', 'kind': 'k', 'modes': ['nope'], 'files': ['a'], 'action': 'ignore-file'})


class RepositoryRulesTest(unittest.TestCase):
    """The committed rules file must load, and every file it names must exist, so renames cannot leave it stale."""

    @classmethod
    def setUpClass(cls):
        cls.rules = kg.Rules.load(kg.DEFAULT_RULES)

    def test_named_files_exist(self):
        # Outputs that are never committed (the match games) are named in .gitignore instead.
        ignored = set((REPO / '.gitignore').read_text(encoding='utf-8').splitlines())
        missing = []
        for rule in self.rules.rules:
            for name in rule['files']:
                if kg.is_glob(name) or not name.startswith('tests/results/'):
                    continue
                if not (kg.CPP_DIR / name).is_file() and f'cpp/{name}' not in ignored:
                    missing.append(f'{rule["id"]}: {name}')
        self.assertEqual(missing, [])

    def test_globs_match_something(self):
        committed = {'tests/results/' + p.relative_to(kg.CPP_DIR / 'tests' / 'results').as_posix()
                     for p in (kg.CPP_DIR / 'tests' / 'results').rglob('*') if p.is_file()}
        unmatched = []
        for rule in self.rules.rules:
            for name, regex in zip(rule['files'], rule['_files']):
                if kg.is_glob(name) and name.startswith('tests/results/') and not any(regex.match(c) for c in committed):
                    unmatched.append(f'{rule["id"]}: {name}')
        self.assertEqual(unmatched, [])

    def test_eigen_fixtures_come_from_runcmdtests(self):
        commands = kg.fixture_commands(self.rules, kg.CPP_DIR)
        self.assertEqual(len(commands), sum(len(self.rules.fixtures.get(k, []))
                                            for k in ('gtp_loop', 'analysis_loop', 'lines_writing')))
        for line, _ in commands:
            self.assertIn('"$KATAGO" ', kg.use_engine(line))
            self.assertIn('forDeterministicTesting=true', line)

    def test_eigen_fixture_outputs_are_committed(self):
        for name in self.rules.fixtures.get('gtp_loop', []):
            for ext in ('stdout', 'stderr'):
                self.assertTrue((kg.CPP_DIR / 'tests' / 'results' / 'gtp' / f'{name}.{ext}').is_file(), (name, ext))
        for name in self.rules.fixtures.get('analysis_loop', []):
            for ext in ('stdout', 'stderr'):
                self.assertTrue((kg.CPP_DIR / 'tests' / 'results' / 'analysis' / f'{name}.{ext}').is_file(),
                                (name, ext))
        for output in self.rules.fixtures.get('lines_writing', []):
            self.assertTrue((kg.CPP_DIR / output).is_file(), output)


class RunFixturesTest(unittest.TestCase):
    @unittest.skipIf(sys.platform == 'win32', 'runs bash scripts')
    def test_runs_the_lines_with_the_given_engine(self):
        files = TempFiles()
        self.addCleanup(files.dir.cleanup)
        cpp = files.root / 'cpp'
        files.write('cpp/runcmdtests.sh', '\n'.join([
            '#!/bin/bash -eu',
            'for CMDFILE in tests/gtp/*',
            'do',
            '    ./katago gtp -config c 1> tests/results/gtp/$BASENAME.stdout 2> tests/results/gtp/$BASENAME.stderr < $CMDFILE ',
            'done',
            "echo -e 'x' | ./katago gtp -override-config \"logFile=tests/results/gtp/one.log\" 1> tests/results/gtp/one.stdout 2> tests/results/gtp/one.stderr",
            '']))
        files.write('cpp/tests/gtp/a.txt', 'input-a\n')
        engine = files.write('bin/fake-katago', '#!/bin/bash\necho "args: $*"\ncat\n')
        engine.chmod(0o755)
        rules = minimal_rules({'id': 'x', 'kind': 'k', 'modes': ['vs-committed'], 'files': ['a'],
                               'action': 'ignore-file'},
                              fixtures={'gtp_loop': ['a.txt'], 'lines_writing': ['tests/results/gtp/one.stdout']})
        self.assertEqual(kg.run_fixtures(rules, cpp, engine), 0)
        self.assertEqual((cpp / 'tests/results/gtp/a.txt.stdout').read_text(), 'args: gtp -config c\ninput-a\n')
        self.assertTrue((cpp / 'tests/results/gtp/one.stdout').read_text().endswith('x\n'))

    def test_missing_loop_is_an_error(self):
        with self.assertRaises(kg.RulesError):
            kg.loop_line(['#!/bin/bash'], 'tests/gtp/*', 'gtp')
        with self.assertRaises(kg.RulesError):
            kg.line_writing(['./katago gtp 1> a 2> b', './katago gtp 1> a 2> c'], 'a')


if __name__ == '__main__':
    unittest.main()
