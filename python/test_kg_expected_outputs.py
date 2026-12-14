#!/usr/bin/env python3
"""Checks for python/kg_expected_outputs.py and the rules file it reads."""
from __future__ import annotations

import io
import itertools
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kg_expected_outputs as kg  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
# A path under tests/results named in a fixture input or a runcmdtests.sh line.
RESULTS_PATH = re.compile(r'tests/results/[\w./-]*\w')


def minimal_rules(*rules: dict, fixtures: dict | None = None) -> kg.Rules:
    data = {
        'schema': kg.SCHEMA,
        'modes': {'vs-committed': '', 'base-vs-head': ''},
        'actions': {a: '' for a in kg.ALL_ACTIONS},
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

    def compare(self, rules, key, expected, actual, mode='vs-committed', env=None, **kwargs):
        exp = self.files.write('exp/' + key, expected) if expected is not None else None
        act = self.files.write('act/' + key, actual) if actual is not None else None
        return kg.compare_one(rules, mode, env or kg.Env(), key, exp, act, **kwargs)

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
        self.assertEqual(self.compare(rules, 'tests/results/big.txt', '1\n', None).status, 'MISSING')
        self.assertEqual(self.compare(rules, 'tests/results/big.txt', '1\n', None,
                                      actual_model_skipped=True).status, 'SKIPPED')
        self.assertEqual(self.compare(rules, 'tests/results/big.txt', '1\n', '2\n').status, 'DIFFERENT')
        self.assertEqual(self.compare(rules, 'tests/results/small.txt', '1\n', None).status, 'MISSING')
        self.assertEqual(self.compare(rules, 'tests/results/new.log', None, '1\n').status, 'NOT-COMMITTED')

    def test_model_skip_is_per_absent_side(self):
        key = 'tests/results/big.txt'
        rules = minimal_rules({'id': 'm', 'kind': 'missing-input', 'modes': ['base-vs-head'],
                               'files': [key], 'action': 'skip-if-missing-models'})
        for expected, actual, bs, hs, status in (
                ('x', None, False, False, 'MISSING'),
                ('x', None, False, True, 'SKIPPED'),
                (None, 'x', False, False, 'MISSING'),
                (None, 'x', True, False, 'SKIPPED'),
                (None, None, True, False, 'MISSING'),
                (None, None, False, True, 'MISSING'),
                (None, None, True, True, 'SKIPPED'),
                ('x', 'y', True, True, 'DIFFERENT')):
            with self.subTest(expected=expected, actual=actual, bs=bs, hs=hs):
                self.assertEqual(self.compare(rules, key, expected, actual, mode='base-vs-head',
                                              expected_model_skipped=bs, actual_model_skipped=hs).status, status)

    def test_content_skip_does_not_hide_missing_output(self):
        key = 'tests/results/gpu.txt'
        rules = minimal_rules({'id': 'gpu', 'kind': 'gpu', 'modes': ['vs-committed'],
                               'files': [key], 'action': 'skip-vs-committed'})
        self.assertEqual(self.compare(rules, key, 'x', None).status, 'MISSING')
        self.assertEqual(self.compare(rules, key, 'x', 'y').status, 'SKIPPED')

    def test_missing_big_model_output_cli(self):
        key = 'tests/results/runSearchTestsV9B40.txt'
        expected = self.files.write('expected', 'baseline\n')
        actual = self.files.root / 'missing'
        for mode in ('vs-committed', 'base-vs-head', 'base-vs-head-cross-machine'):
            with self.subTest(mode=mode):
                proc = subprocess.run([sys.executable, str(REPO / 'python/kg_expected_outputs.py'),
                                       'compare', '--mode', mode, '--pair', key, str(expected), str(actual)],
                                      capture_output=True, text=True)
                self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
                self.assertRegex(proc.stdout, r'MISSING +tests/results/runSearchTestsV9B40\.txt')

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


def tolerance_rule(**overrides) -> dict:
    rule = {'id': 'tol', 'kind': 'toolchain', 'modes': ['vs-committed'], 'when': {'backend': 'eigen'},
            'files': ['tests/results/gtp/*.stdout'], 'action': 'numeric-tolerance', 'rel_tol': 1e-4, 'abs_tol': 1e-5}
    rule.update(overrides)
    return rule


class NumericToleranceTest(unittest.TestCase):
    KEY = 'tests/results/gtp/x.txt.stdout'

    def setUp(self):
        self.files = TempFiles()
        self.addCleanup(self.files.dir.cleanup)

    def compare(self, expected: str, actual: str, rules=None, env=None) -> kg.Result:
        rules = rules or minimal_rules(tolerance_rule())
        return kg.compare_one(rules, 'vs-committed', env or kg.Env('eigen', None, 0), self.KEY,
                              self.files.write('expected', expected), self.files.write('actual', actual))

    def test_last_digits_of_nn_numbers_may_move(self):
        # Values from the GitHub runner's Eigen build against the committed ones (E3 stage 2 CI failure).
        result = self.compare('= {"rawLead":41.2187004,"rawNoResultProb":2.2579114e-07,"visits":1}\n'
                              '0.3908525 -0.0536376 0.000034\n',
                              '= {"rawLead":41.2187157,"rawNoResultProb":2.25789762e-07,"visits":1}\n'
                              '0.3908525 -0.0536382 0.000034\n')
        self.assertEqual(result.status, 'SAME-WITHIN-TOLERANCE')
        self.assertTrue(result.detail.startswith('tol; largest difference '), result.detail)

    def test_a_rounding_flip_in_the_last_printed_digit_matches(self):
        self.assertEqual(self.compare('S  17.60c (+43.7 L +39.5)\n', 'S  17.61c (+43.7 L +39.5)\n').status,
                         'SAME-WITHIN-TOLERANCE')

    def test_a_number_printed_to_tenths_keeps_its_last_digit(self):
        for expected, actual in (('"komi":7.5,\n', '"komi":7.6,\n'),
                                 ('S  17.60c (+43.7 L +39.5)\n', 'S  17.60c (+43.8 L +39.5)\n'),
                                 ('( +0.7 L  +0.7)\n', '( +0.8 L  +0.7)\n')):
            with self.subTest(actual=actual):
                self.assertEqual(self.compare(expected, actual).status, 'DIFFERENT')
        # A large value printed to tenths still moves within rel_tol.
        self.assertEqual(self.compare('1234.5\n', '1234.6\n').status, 'SAME-WITHIN-TOLERANCE')

    def test_hex_hashes_are_not_numbers_in_exponent_form(self):
        # Before: 1e10 against 1.00001e10 within the tolerance, and an OverflowError for 6441E518.
        for expected, actual in (('HASH: 100000E5F0\n', 'HASH: 100001E5F0\n'),
                                 ('"thisHash":"6441E518E7F5AB90"\n', '"thisHash":"6441E519E7F5AB90"\n'),
                                 ('"thisHash":"6441E518E7F5AB90"\n', '"thisHash":"9999E518E7F5AB90"\n'),
                                 ('"thisHash":"12345678E5"\n', '"thisHash":"12345679E5"\n'),
                                 ('hash 100000e5f0\n', 'hash 100001e5f0\n')):
            with self.subTest(actual=actual):
                self.assertEqual(self.compare(expected, actual).status, 'DIFFERENT')
        self.assertIsNone(kg.numeric_deviation(['x 1e999'], ['x 7e999'], 1e-4, 1e-5))

    def test_larger_differences_fail(self):
        self.assertEqual(self.compare('rawLead 39.499527\n', 'rawLead 41.2187004\n').status, 'DIFFERENT')
        self.assertEqual(self.compare('0.000034\n', '0.000134\n').status, 'DIFFERENT')

    def test_everything_but_decimal_numbers_must_match(self):
        self.assertEqual(self.compare('"visits":1,"w":0.5\n', '"visits":2,"w":0.5\n').status, 'DIFFERENT')
        self.assertEqual(self.compare('MoveNum: 1 HASH: 1981A72000\n', 'MoveNum: 1 HASH: 1981A72001\n').status,
                         'DIFFERENT')
        self.assertEqual(self.compare('-- G6 0.5\n', '-- G7 0.5\n').status, 'DIFFERENT')
        self.assertEqual(self.compare('0.1 NAN\n', '0.1 0.000001\n').status, 'DIFFERENT')
        self.assertEqual(self.compare('0.5\n', '0.5\n0.5\n').status, 'DIFFERENT')
        self.assertEqual(self.compare('a 0.5\n', 'b 0.5\n').status, 'DIFFERENT')

    def test_only_where_the_rule_holds(self):
        self.assertEqual(self.compare('0.3908525\n', '0.3908526\n', env=kg.Env('cuda', None, 0)).status, 'DIFFERENT')
        rules = minimal_rules(tolerance_rule(files=['tests/results/other.txt']))
        self.assertEqual(self.compare('0.3908525\n', '0.3908526\n', rules=rules).status, 'DIFFERENT')

    def test_strictest_rule_wins(self):
        # The loose rule alone allows about 5e-5 here, the strict one about 1.1e-6.
        rules = minimal_rules(tolerance_rule(), tolerance_rule(id='strict', rel_tol=0, abs_tol=1e-6))
        self.assertEqual(self.compare('0.3908525\n', '0.3908530\n', rules=rules).status, 'SAME-WITHIN-TOLERANCE')
        self.assertEqual(self.compare('0.3908525\n', '0.3908545\n', rules=rules).status, 'DIFFERENT')
        self.assertEqual(self.compare('0.3908525\n', '0.3908545\n').status, 'SAME-WITHIN-TOLERANCE')

    def test_bad_tolerance_rules_are_refused(self):
        for bad in (tolerance_rule(modes=['vs-committed', 'base-vs-head']), tolerance_rule(rel_tol=None),
                    tolerance_rule(abs_tol=1), tolerance_rule(rel_tol=True),
                    {'id': 'm', 'kind': 'k', 'modes': ['vs-committed'], 'files': ['a'], 'action': 'mask',
                     'line_regex': 'a', 'replacement': 'b', 'rel_tol': 1e-4}):
            with self.subTest(bad=bad), self.assertRaises(kg.RulesError):
                minimal_rules(bad)

    def test_report_lists_tolerated_files(self):
        out = io.StringIO()
        status = kg.report([kg.Result('a', 'SAME-WITHIN-TOLERANCE', 'tol; largest difference 9% of the tolerance')],
                           out, 10, False)
        self.assertEqual(status, 0)
        self.assertIn('SAME-WITHIN-TOLERANCE a  [tol; largest difference 9% of the tolerance]', out.getvalue())


@unittest.skipIf(shutil.which('git') is None, 'needs git')
class GitChangesTest(unittest.TestCase):
    def git(self, *args: str) -> None:
        subprocess.run(['git', '-c', 'user.name=test', '-c', 'user.email=test@example.invalid',
                        '-c', 'commit.gpgsign=false', *args], cwd=self.files.root, check=True, capture_output=True)

    def test_compares_what_git_reports(self):
        self.files = TempFiles()
        self.addCleanup(self.files.dir.cleanup)
        self.git('init', '-q')
        self.git('config', 'core.autocrlf', 'false')
        self.files.write('.gitignore', '*.log\n')
        self.files.write('cpp/tests/results/gtp/near.txt.stdout', '0.3908525\n')
        self.files.write('cpp/tests/results/gtp/far.txt.stdout', '0.3908525\n')
        self.files.write('cpp/tests/results/gtp/gone.txt.stdout', 'x\n')
        self.files.write('cpp/tests/results/gtp/same.txt.stdout', 'x\n')
        self.git('add', '-A')
        self.git('commit', '-q', '-m', 'outputs')
        self.files.write('cpp/tests/results/gtp/near.txt.stdout', '0.3908526\n')
        self.files.write('cpp/tests/results/gtp/far.txt.stdout', '0.4908525\n')
        (self.files.root / 'cpp/tests/results/gtp/gone.txt.stdout').unlink()
        self.files.write('cpp/tests/results/gtp/new.txt.stdout', 'x\n')
        self.files.write('cpp/tests/results/gtp/near.txt.log', 'ignored\n')

        results = kg.compare_git_changes(minimal_rules(tolerance_rule()), 'vs-committed', kg.Env('eigen', None, 0),
                                         self.files.root / 'cpp' / 'tests' / 'results')
        self.assertEqual({r.key: r.status for r in results}, {
            'tests/results/gtp/near.txt.stdout': 'SAME-WITHIN-TOLERANCE',
            'tests/results/gtp/far.txt.stdout': 'DIFFERENT',
            'tests/results/gtp/gone.txt.stdout': 'MISSING',
            'tests/results/gtp/new.txt.stdout': 'UNTRACKED',
        })
        self.assertEqual(kg.report(results, io.StringIO(), 10, False), 1)


class RepositoryRulesTest(unittest.TestCase):
    """The committed rules file must load, and every file it names must exist, so renames cannot leave it stale."""

    @classmethod
    def setUpClass(cls):
        cls.rules = kg.Rules.load(kg.DEFAULT_RULES)

    def regenerated_outputs(self) -> set[str]:
        """The committed files the Eigen CI job rewrites: each fixture's stdout and stderr, and the files its commands
        write, such as printsgf output. Not the .log files, which .gitignore keeps out of the comparison."""
        fx = self.rules.fixtures
        outputs = set()
        for loop, (loop_header, command) in kg.FIXTURE_LOOPS.items():
            for name in fx.get(loop, []):
                outputs |= {f'tests/results/{command}/{name}.stdout', f'tests/results/{command}/{name}.stderr'}
                text = (kg.CPP_DIR / loop_header.rsplit('/', 1)[0] / name).read_text(encoding='utf-8')
                outputs |= set(RESULTS_PATH.findall(text))
        return {o for o in outputs if not o.endswith('.log')}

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
        # A folder that .gitignore ignores as a whole (a cpp/<folder>/* line) holds outputs that are never committed,
        # so a glob under it may match no committed file. It must still leave alone the files .gitignore keeps in
        # that folder with !cpp/<file>, which are committed and compared.
        lines = [line.strip() for line in (REPO / '.gitignore').read_text(encoding='utf-8').splitlines()]
        ignored_folders = [line[len('cpp/'):-1] for line in lines if line.startswith('cpp/') and line.endswith('/*')]
        kept = {line[len('!cpp/'):] for line in lines if line.startswith('!cpp/')}
        unmatched = []
        for rule in self.rules.rules:
            for name, regex in zip(rule['files'], rule['_files']):
                if not kg.is_glob(name) or not name.startswith('tests/results/'):
                    continue
                if any(name.startswith(folder) for folder in ignored_folders):
                    unmatched += [f'{rule["id"]}: {name} matches the kept {k}' for k in sorted(kept) if regex.match(k)]
                elif not any(regex.match(c) for c in committed):
                    unmatched.append(f'{rule["id"]}: {name}')
        self.assertEqual(unmatched, [])

    def test_eigen_fixtures_come_from_runcmdtests(self):
        commands = kg.fixture_commands(self.rules, kg.CPP_DIR)
        self.assertEqual(len(commands), sum(len(self.rules.fixtures.get(k, [])) for k in kg.FIXTURE_LOOPS))
        for line, _ in commands:
            self.assertIn('"$KATAGO" ', kg.use_engine(line))
            self.assertIn('forDeterministicTesting=true', line)

    def test_eigen_fixture_outputs_are_committed(self):
        for loop, (_, command) in kg.FIXTURE_LOOPS.items():
            for name in self.rules.fixtures.get(loop, []):
                for ext in ('stdout', 'stderr'):
                    self.assertTrue((kg.CPP_DIR / 'tests' / 'results' / command / f'{name}.{ext}').is_file(),
                                    (name, ext))

    def test_tolerance_is_only_for_the_regenerated_eigen_fixtures(self):
        # Numbers may move only in files the Eigen CI job regenerates on whatever CPU the runner has. Everything
        # else is compared exactly, or skipped by a rule that says why.
        outputs = self.regenerated_outputs()
        tolerance_rules = [r for r in self.rules.rules if r['action'] in kg.TOLERANCE_ACTIONS]
        self.assertTrue(tolerance_rules)
        for rule in tolerance_rules:
            self.assertEqual(rule['modes'], ['vs-committed'], rule['id'])
            self.assertEqual(rule.get('when'), {'backend': 'eigen'}, rule['id'])
            self.assertLessEqual(set(rule['files']), outputs, rule['id'])

    def test_no_other_rule_reaches_the_eigen_fixtures_in_ci(self):
        # The CI job compares with --backend eigen --build-distributed 0, and scripts/test_ci_policy.py keeps it so.
        # There, rules written for upstream's GPU outputs must not reach a fork fixture: a skip would turn the check
        # off for that file without a failure, and a mask or a dropped line would hide what the file prints. Only the
        # tolerance rule above may apply.
        env = kg.Env('eigen', None, 0)
        outputs = self.regenerated_outputs()
        self.assertGreater(len(outputs), len(self.rules.fixtures.get('gtp_loop', [])))
        reached = []
        for key in sorted(outputs):
            self.assertTrue((kg.CPP_DIR / key).is_file(), key)
            lines = kg.read_lines(kg.CPP_DIR / key)
            for rule in self.rules.applicable(key, 'vs-committed', env):
                if rule['action'] in kg.SKIP_ACTIONS or (rule['action'] in kg.LINE_ACTIONS
                                                         and kg.normalize(lines, [rule]) != lines):
                    reached.append(f'{rule["id"]}: {key}')
        self.assertEqual(reached, [])


class CollectedInputsTest(unittest.TestCase):
    """runoutputtests prints every SGF and cfg it finds under cpp/tests (Tests::runCollectFilesTests in
    cpp/tests/testmisc.cpp), so adding, removing or renaming one changes the committed runOutputTests.txt. Two builds
    run on the same tree print the same list, so comparing them cannot see a committed list gone stale (PR #70). This
    compares the committed list with the files, without an engine."""

    @classmethod
    def setUpClass(cls):
        cls.lines = (kg.CPP_DIR / 'tests' / 'results' / 'runOutputTests.txt').read_text(encoding='utf-8').splitlines()

    def on_disk(self, suffixes: tuple[str, ...]) -> list[str]:
        # Like FileUtils::collectFiles run from cpp/: every entry that is not a folder, without going into folder
        # links. The engine sorts the paths with std::sort; sorting by code point gives the same order, as UTF-8
        # keeps it.
        found = []
        for folder, _, files in os.walk(kg.CPP_DIR / 'tests'):
            found += [Path(folder, f).relative_to(kg.CPP_DIR).as_posix() for f in files if f.endswith(suffixes)]
        return sorted(found)

    def listed(self, header: str, suffixes: tuple[str, ...]) -> list[str]:
        # Nothing marks the end of a list: it is the run of lines the engine's filter would take. The SGF list ends at
        # the cfg header, and the cfg list where the next test prints model paths under tests/.
        self.assertEqual(self.lines.count(header), 1, header)
        after = self.lines[self.lines.index(header) + 1:]
        return list(itertools.takewhile(lambda line: line.endswith(suffixes), after))

    def test_lists_match_the_files(self):
        # The suffixes are the engine's filters: sgfFilter in cpp/dataio/files.cpp and the cfg one in testmisc.cpp.
        for header, suffixes in (('Collecting sgfs from tests', ('.sgf', '.SGF')),
                                 ('Collecting cfgs from tests', ('.cfg',))):
            with self.subTest(header):
                self.assertEqual(self.listed(header, suffixes), self.on_disk(suffixes),
                                 'list the files under cpp/tests in cpp/tests/results/runOutputTests.txt')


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
            'for CMDFILE in tests/gtpcleanupallowed/*',
            'do',
            '    ./katago gtp -config c, preventCleanupPhase=false 1> tests/results/gtp/$BASENAME.stdout 2> tests/results/gtp/$BASENAME.stderr < $CMDFILE ',
            'done',
            '']))
        files.write('cpp/tests/gtp/a.txt', 'input-a\n')
        files.write('cpp/tests/gtpcleanupallowed/b.txt', 'input-b\n')
        engine = files.write('bin/fake-katago', '#!/bin/bash\necho "args: $*"\ncat\n')
        engine.chmod(0o755)
        rules = minimal_rules({'id': 'x', 'kind': 'k', 'modes': ['vs-committed'], 'files': ['a'],
                               'action': 'ignore-file'},
                              fixtures={'gtp_loop': ['a.txt'], 'gtpcleanupallowed_loop': ['b.txt']})
        self.assertEqual(kg.run_fixtures(rules, cpp, engine), 0)
        self.assertEqual((cpp / 'tests/results/gtp/a.txt.stdout').read_text(), 'args: gtp -config c\ninput-a\n')
        self.assertEqual((cpp / 'tests/results/gtp/b.txt.stdout').read_text(),
                         'args: gtp -config c, preventCleanupPhase=false\ninput-b\n')

    def test_missing_loop_is_an_error(self):
        with self.assertRaises(kg.RulesError):
            kg.loop_line(['#!/bin/bash'], 'tests/gtp/*', 'gtp')


if __name__ == '__main__':
    unittest.main()
