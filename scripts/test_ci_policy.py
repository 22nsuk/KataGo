"""Small structural contracts for cost controls that must not bypass validation.

PyYAML is pinned in the lightweight plan job. BaseLoader avoids YAML 1.1 treating
GitHub's `on` key as a boolean. This is not a replacement for actionlint or CI.
"""
import ast
from fnmatch import fnmatchcase
import importlib.util
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import tempfile
import unittest

import yaml
import ci_gate
import ci_scope

ROOT = Path(__file__).resolve().parents[1]
# Files under python/tests that CI does not run, and why. They run only by hand (docs/KG_CI.md).
NEEDS_CUDA = 'skips every test without a CUDA device'
NOT_RUN = {
    'tests/test_ddp_training_paths.py': NEEDS_CUDA,
    'tests/test_fused_kernels.py': NEEDS_CUDA,
    'tests/test_export_prune_dead_ffn.py': 'needs triton, which CPU torch does not install',
}


def load(path):
    return yaml.load((ROOT / path).read_text(encoding='utf-8'), Loader=yaml.BaseLoader)


def python_tests(mode=None):
    """The python/test_*.py files the CI runner finds by name, by how it runs them (unit, engine, unknown)."""
    spec = importlib.util.spec_from_file_location('kg_python_tests', ROOT / 'python/kg_python_tests.py')
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    found = {key: [path.name for path in paths] for key, paths in runner.discover().items()}
    return found[mode] if mode else found


def shell_commands(script):
    """The commands of a step's run script, one per entry, with continuation lines joined and comments dropped, so a
    comment that names a command cannot stand in for it."""
    commands, pending = [], ''
    for line in script.splitlines():
        text = line.strip()
        if not pending and (not text or text.startswith('#')):
            continue
        if text.endswith('\\'):
            pending += text[:-1]
            continue
        commands.append(pending + text)
        pending = ''
    return commands


def in_board_scope(path):
    return any(fnmatchcase(path, pattern) for pattern in ci_scope.BOARD_PATHS)


def imported_modules(node):
    """(level, dotted name) for each module that an import statement may load; level 0 is an absolute import."""
    if isinstance(node, ast.Import):
        return [(0, alias.name) for alias in node.names]
    if isinstance(node, ast.ImportFrom):
        source = [node.module] if node.module else []
        return [(node.level, '.'.join([*source, *name])) for name in ([], *([alias.name] for alias in node.names))]
    return []


def files_loaded_by(test, python):
    """The files under python/ that a pytest file may run, itself included, followed through their own imports.

    A script of python/ that the test or a helper in python/tests names in a string, to start it as a program, counts
    too. Product code is not searched for such names: it may start scripts that no test reaches. Imports inside a
    function are left out. When two files could be the one imported, both are kept: pytest puts python/ and the test's
    own folder (the first one up without an __init__.py) on sys.path.
    """
    folder = test.parent
    while (folder / '__init__.py').is_file():
        folder = folder.parent
    loaded, pending = set(), [test]
    while pending:
        path = pending.pop()
        if path in loaded or not path.is_file():
            continue
        loaded.add(path)
        pending.append(path.parent / '__init__.py')
        tree = ast.parse(path.read_text(encoding='utf-8'))
        if python / 'tests' in path.parents:
            pending.extend(python / node.value for node in ast.walk(tree) if isinstance(node, ast.Constant)
                           and isinstance(node.value, str) and re.fullmatch(r'\w+\.py', node.value))
        nodes = list(tree.body)
        while nodes:
            node = nodes.pop()
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                continue
            nodes.extend(ast.iter_child_nodes(node))
            for level, name in imported_modules(node):
                parts = name.split('.') if name else []
                for base in [path.parents[level - 1]] if level else [python, folder]:
                    pending.extend(base.joinpath(*parts[:i], '__init__.py') for i in range(len(parts) + 1))
                    if parts:
                        pending.append(base.joinpath(*parts).with_suffix('.py'))
    return loaded


class PolicyTests(unittest.TestCase):
    def cuda_runs(self, event, result, output, cancelled=False):
        # Evaluate the actual YAML condition for fixed lowercase string/boolean
        # inputs; this deliberately does not emulate the full Actions runtime.
        condition = load('.github/workflows/ci.yml')['jobs']['cuda']['if']
        self.assertIn('cancelled()', condition, 'Keep the explicit status check after plan failure')
        expression = condition.removeprefix('${{').removesuffix('}}')
        for token, value in {'github.event_name': event, 'needs.plan.result': result,
                             'needs.plan.outputs.cuda': output, 'cancelled()': cancelled}.items():
            expression = expression.replace(token, repr(value))
        expression = expression.replace('&&', ' and ').replace('||', ' or ')
        expression = re.sub(r'!(?!=)', ' not ', expression).strip()
        tree = ast.parse(expression, mode='eval')
        for node in ast.walk(tree):
            self.assertIsInstance(node, (ast.Expression, ast.BoolOp, ast.And, ast.Or,
                                         ast.UnaryOp, ast.Not, ast.Compare, ast.Eq,
                                         ast.NotEq, ast.Constant))
        return eval(compile(tree, '<cuda job condition>', 'eval'), {'__builtins__': {}})

    def test_cuda_never_runs_on_push_even_when_plan_fails(self):
        for result in ('success', 'failure', 'cancelled', 'skipped'):
            for output in ('true', 'false', ''):
                for cancelled in (False, True):
                    with self.subTest(result=result, output=output, cancelled=cancelled):
                        self.assertFalse(self.cuda_runs('push', result, output, cancelled))

    def test_cuda_pr_and_manual_runs_keep_selection_fallback_and_cancellation(self):
        cases = (('success', 'true', True), ('success', 'false', False),
                 ('success', '', True), ('failure', '', True),
                 ('failure', 'false', True), ('cancelled', '', True), ('skipped', '', True))
        for event in ('pull_request', 'workflow_dispatch'):
            for result, output, expected in cases:
                with self.subTest(event=event, result=result, output=output):
                    self.assertEqual(self.cuda_runs(event, result, output), expected)
                    self.assertFalse(self.cuda_runs(event, result, output, cancelled=True))

    def test_only_superseded_pr_runs_share_a_cancellation_group(self):
        groups = set()
        for name in ('ci', 'build', 'kg-root-reuse', 'windows-cuda-bundles', 'onnx-backend',
                     'python-board', 'training-data-tsan'):
            with self.subTest(workflow=name):
                concurrency = load(f'.github/workflows/{name}.yml')['concurrency']
                group = concurrency['group']
                self.assertIn('github.workflow', group)
                self.assertIn('github.event_name', group)
                self.assertIn('github.event.pull_request.number || github.run_id', group)
                self.assertEqual(concurrency['cancel-in-progress'], "${{ github.event_name == 'pull_request' }}")
                self.assertNotIn(group, groups, 'Reusable workflows must not cancel their caller or siblings')
                groups.add(group)

    def test_training_data_tsan_selects_initialization_and_build_inputs(self):
        workflow = load('.github/workflows/training-data-tsan.yml')
        self.assertEqual(set(workflow['on']), {'pull_request', 'workflow_dispatch'})
        pr = workflow['on']['pull_request']
        self.assertEqual(pr['branches'], ['master'])
        self.assertLessEqual({
            'cpp/command/writetrainingdata.cpp', 'cpp/search/search.cpp', 'cpp/search/search.h',
            'cpp/search/searchparams.*', 'cpp/search/distributiontable.*',
            'cpp/core/fancymath.*', 'cpp/core/parallel.*',
            'cpp/CMakeLists.txt', 'cpp/tests/models/b1c6nbt.bin.gz',
            'python/test_training_data_workers.py', 'python/test_fox_sgf_filter.py',
            '.github/workflows/training-data-tsan.yml', '.github/actions/ccache/action.yml',
        }, set(pr['paths']))

    def test_board_workflow_scopes_conftests_to_test_ancestors(self):
        test_file = Path('python/tests/test_board_zobrist.py')
        expected = {(parent / 'conftest.py').as_posix() for parent in test_file.parents}
        for path in (test_file.as_posix(), *expected):
            self.assertTrue(in_board_scope(path), path)
        self.assertLessEqual({path for path in ci_scope.BOARD_PATHS if path.endswith('conftest.py')}, expected)

    def board_pytest_files(self, group=0):
        """The files of the job's two pytest steps: 0, the ones it tests; 1, the ones it expects to only skip."""
        job = load('.github/workflows/python-board.yml')['jobs']['board']
        # A failed test must fail the job, and with it ci-required.
        for key in ('if', 'continue-on-error', 'defaults'):
            self.assertNotIn(key, job)
        steps = [step for step in job['steps'] if 'pytest' in ''.join(shell_commands(step.get('run', '')))
                 and 'pip install' not in step['run']]
        self.assertEqual(len(steps), 2)
        for key in ('if', 'continue-on-error', 'shell'):
            self.assertNotIn(key, steps[group])
        commands = shell_commands(steps[group]['run'])
        start = next(i for i, command in enumerate(commands) if command.startswith('set -- '))
        # Both commands get exactly these files. An option such as --deselect or -k would leave out tests of a file
        # that the list says runs, and without the second command a file that only skipped would pass for tested.
        flag, mode, report = (('-v', 'ran', 'python-board'), ('-q', 'skipped', 'needs-cuda'))[group]
        self.assertEqual(commands[start + 1:start + 3], [
            f'python -m pytest "$@" {flag} -o junit_family=xunit1 --junitxml="$RUNNER_TEMP/{report}.xml"',
            f'python ../scripts/ci_pytest_skips.py {mode} "$RUNNER_TEMP/{report}.xml" "$@"'])
        files = shlex.split(commands[start])[2:]
        self.assertTrue(all(re.fullmatch(r'tests/[\w/]+\.py', file) for file in files), files)
        return set(files)

    def test_every_pytest_file_runs_in_the_board_job_or_has_a_reason_not_to(self):
        # A new file under python/tests, such as one from an upstream merge, fails here until it is put on one side.
        # These are the file names pytest collects by default, in every folder.
        found = {path.relative_to(ROOT / 'python').as_posix() for pattern in ('test_*.py', '*_test.py')
                 for path in (ROOT / 'python/tests').rglob(pattern)}
        run = self.board_pytest_files()
        self.assertFalse(run & set(NOT_RUN))
        self.assertEqual(run | set(NOT_RUN), found)
        # The job itself checks that these only skip.
        self.assertEqual(self.board_pytest_files(1), {name for name, why in NOT_RUN.items() if why == NEEDS_CUDA})

    def test_board_scope_covers_what_its_tests_import(self):
        # Without a loaded file in BOARD_PATHS, a PR that changes only that file skips the job.
        for name in sorted(self.board_pytest_files()):
            for path in sorted(files_loaded_by(ROOT / 'python' / name, ROOT / 'python')):
                source = path.relative_to(ROOT).as_posix()
                with self.subTest(test=name, source=source):
                    self.assertTrue(in_board_scope(source))

    def test_loaded_files_follow_helpers_and_relative_imports(self):
        files = {
            'tests/test_a.py': 'import helper\n',
            'tests/helper.py': 'try:\n    import product\nexcept ImportError: pass\n',
            'product.py': 'def f():\n    import lazy\n', 'lazy.py': '',
            'tests/pkg/__init__.py': '', 'tests/pkg/test_b.py': 'from .near import x\nfrom . import other\n',
            'tests/pkg/near.py': 'from torch.nn import Module\n', 'tests/pkg/other.py': '',
            'tests/test_c.py': 'def test_c():\n    run([python, str(folder / "export.py"), "missing.py"])\n',
            'export.py': 'import product\n',
            'tests/test_d.py': 'import starter\nimport tuner\n', 'tests/starter.py': 'def go():\n    run("export.py")\n',
            'tuner.py': 'def tune():\n    run("lazy.py")\n',
            'tests/test_g.py': 'import train\n', 'tests/train.py': '', 'train.py': 'import torch\n',
        }
        with tempfile.TemporaryDirectory() as temp:
            python = Path(temp)
            for name, text in files.items():
                (python / name).parent.mkdir(parents=True, exist_ok=True)
                (python / name).write_text(text, encoding='utf-8')

            def loaded(name):
                return {path.relative_to(python).as_posix() for path in files_loaded_by(python / name, python)}
            self.assertEqual(loaded('tests/test_a.py'), {'tests/test_a.py', 'tests/helper.py', 'product.py'})
            self.assertEqual(loaded('tests/pkg/test_b.py'), {f'tests/pkg/{name}.py' for name in (
                '__init__', 'test_b', 'near', 'other')})
            self.assertEqual(loaded('tests/test_c.py'), {'tests/test_c.py', 'export.py', 'product.py'})
            self.assertEqual(loaded('tests/test_d.py'), {'tests/test_d.py', 'tests/starter.py', 'export.py',
                                                         'product.py', 'tuner.py'})
            self.assertEqual(loaded('tests/test_g.py'), {'tests/test_g.py', 'tests/train.py', 'train.py'})

    def test_ci_entrypoint_and_required_gate_cannot_silently_skip_checks(self):
        workflow = load('.github/workflows/ci.yml')
        for event in ('pull_request', 'push'):
            self.assertEqual(workflow['on'][event], {'branches': ['master']})
        jobs = workflow['jobs']
        self.assertEqual(jobs['plan']['outputs'], {key: '${{ steps.scope.outputs.%s }}' % key
                                                   for key in ('native', 'onnx', 'cuda', 'board')})
        gate = jobs['ci-required']
        self.assertEqual(gate['name'], 'ci-required')
        self.assertEqual(gate['if'], '${{ always() }}')
        # Every caller is required, and the gate checks exactly these jobs.
        self.assertEqual(set(gate['needs']), set(jobs) - {'ci-required'})
        self.assertEqual(set(gate['needs']), {'plan', *ci_gate.SELECTED_BY})
        step = gate['steps'][-1]
        self.assertEqual(step['env']['CI_NEEDS'], '${{ toJSON(needs) }}')
        self.assertEqual(step['run'], 'python3 -B scripts/ci_gate.py')
        self.assertNotIn('continue-on-error', gate)
        self.assertNotIn('continue-on-error', step)
        callers = {'general': 'build', 'engine': 'kg-root-reuse', 'onnx': 'onnx-backend',
                   'cuda': 'windows-cuda-bundles', 'board': 'python-board'}
        self.assertEqual(set(jobs), {'plan', 'ci-required', *callers})
        for job, file in callers.items():
            with self.subTest(job=job):
                self.assertEqual(jobs[job]['uses'], f'./.github/workflows/{file}.yml')
                self.assertEqual(jobs[job]['needs'], 'plan')
                child = load(f'.github/workflows/{file}.yml')
                self.assertEqual(set(child['on']), {'workflow_call', 'workflow_dispatch'})
                event_guard = "github.event_name != 'push' && " if job == 'cuda' else ''
                self.assertEqual(jobs[job]['if'],
                                 "${{ !cancelled() && " + event_guard
                                 + "(needs.plan.result != 'success' || needs.plan.outputs."
                                 + ci_gate.SELECTED_BY[job] + " != 'false') }}")

    def test_scope_and_policy_tests_run_once_in_the_plan_job(self):
        # One scope decision feeds every caller and the gate. plan always runs, so the policy
        # tests run on every change set, docs-only included.
        plan = load('.github/workflows/ci.yml')['jobs']['plan']
        for key in ('if', 'needs', 'continue-on-error'):
            self.assertNotIn(key, plan)
        self.assertEqual(plan['steps'][0]['with']['fetch-depth'], '0')
        scope = 'python3 -B scripts/ci_scope.py'
        self.assertEqual(next(step for step in plan['steps'] if step.get('id') == 'scope')['run'], scope)
        commands = [command for step in plan['steps'] for command in shell_commands(step.get('run', ''))]
        for command in (scope, "python3 -B -m unittest discover -s scripts -p 'test_ci_*.py' -v",
                        'python3 -B -m unittest discover -s scripts -p test_windows_cuda_bundle.py -v'):
            self.assertIn(command, commands)
        for step in plan['steps']:
            for key in ('if', 'continue-on-error'):
                self.assertNotIn(key, step)
        # No other workflow computes the scope again or repeats these tests.
        for workflow in sorted((ROOT / '.github/workflows').glob('*.yml')):
            text = workflow.read_text(encoding='utf-8')
            expected = 1 if workflow.name == 'ci.yml' else 0
            for token in ('scripts/ci_scope.py', "'test_ci_*.py'", 'test_windows_cuda_bundle.py'):
                with self.subTest(workflow=workflow.name, token=token):
                    self.assertEqual(text.count(token), expected)

    def test_macos_jobs_stay_outside_ci(self):
        # GitHub often assigns no macOS runner. In CI that turned runs red whose other jobs passed.
        workflow = load('.github/workflows/build-macos.yml')
        self.assertEqual(set(workflow['on']), {'schedule', 'workflow_dispatch'})
        self.assertNotIn('build-macos.yml', (ROOT / '.github/workflows/ci.yml').read_text(encoding='utf-8'))
        found = {}
        for workflow in sorted((ROOT / '.github/workflows').glob('*.yml')):
            for name, job in load(workflow.relative_to(ROOT))['jobs'].items():
                if 'macos' in (str(job.get('runs-on', '')) + str(job.get('strategy', ''))).lower():
                    found.setdefault(workflow.name, set()).add(name)
        self.assertEqual(found, {'build-macos.yml': {'build-macos', 'build-macos-metal'}})

    def test_build_workflows_run_every_platform_job_and_its_tests(self):
        # CI selects build.yml as a whole, so its jobs carry no second scope check. The macOS jobs
        # depend only on their own plan job.
        expected = {'build': {'build-linux', 'build-linux-rocm', 'build-windows-rocm', 'build-windows'},
                    'build-macos': {'build-macos', 'build-macos-metal'}}
        for file, names in expected.items():
            jobs = load(f'.github/workflows/{file}.yml')['jobs']
            if file == 'build-macos':
                jobs.pop('plan')
            self.assertEqual(set(jobs), names)
            for name, job in jobs.items():
                with self.subTest(job=name):
                    condition = (('plan', "${{ needs.plan.outputs.%s == 'true' }}" % name)
                                 if file == 'build-macos' else (None, None))
                    self.assertEqual((job.get('needs'), job.get('if')), condition)
                    self.assertNotIn('continue-on-error', job)
                    test_steps = [step for step in job['steps'] if step.get('name') == 'Run tests']
                    self.assertEqual(len(test_steps), 1)
                    self.assertNotIn('if', test_steps[0])

    @unittest.skipIf(os.name == 'nt', 'the plan job runs on Linux')
    def test_macos_schedule_skips_only_the_jobs_that_passed_on_master_at_the_commit(self):
        plan = load('.github/workflows/build-macos.yml')['jobs']['plan']
        self.assertEqual(plan['permissions'], {'actions': 'read'})
        script = plan['steps'][0]['run']
        # Answers as GitHub does after --jq: the runs on master at this commit, then the names of the
        # jobs that passed in each. RUNS and JOBS_<run id> set the answers; "fail" is an API error.
        # Without --paginate only the first 100 lines come back, as from a page of 100.
        gh = r"""#!/bin/bash
case "$2" in
  *"/workflows/build-macos.yml/runs?branch=master&head_sha=$GITHUB_SHA&"*) answer=$RUNS ;;
  */actions/runs/*/jobs\?filter=all*) run=${2#*/actions/runs/}; name=JOBS_${run%%/*}; answer=${!name} ;;
  *) answer=fail ;;
esac
[ "$answer" != fail ] || exit 1
[[ " $* " == *" --paginate "* ]] || answer=$(head -n 100 <<< "$answer")
printf '%s' "$answer"
"""
        both = 'build-macos=%s\nbuild-macos-metal=%s\n'
        for event, answers, expected in (
                # Also when a tag or another branch passed at this commit: that is no run on master.
                ('schedule', {'RUNS': ''}, both % ('true', 'true')),
                ('schedule', {'RUNS': '1', 'JOBS_1': 'plan'}, both % ('true', 'true')),
                ('schedule', {'RUNS': '1', 'JOBS_1': 'plan\nbuild-macos'}, both % ('false', 'true')),
                ('schedule', {'RUNS': '1', 'JOBS_1': 'plan\nbuild-macos-metal'}, both % ('true', 'false')),
                ('schedule', {'RUNS': '2\n1', 'JOBS_1': 'plan\nbuild-macos', 'JOBS_2': 'plan\nbuild-macos-metal'},
                 both % ('false', 'false')),
                ('schedule', {'RUNS': '\n'.join(map(str, range(101, 0, -1))), 'JOBS_1': 'build-macos\nbuild-macos-metal'},
                 both % ('false', 'false')),
                ('schedule', {'RUNS': 'fail'}, None),
                ('schedule', {'RUNS': '2\n1', 'JOBS_1': 'plan', 'JOBS_2': 'fail'}, None),
                ('workflow_dispatch', {'RUNS': '1', 'JOBS_1': 'build-macos\nbuild-macos-metal'},
                 both % ('true', 'true'))):
            with self.subTest(event=event, answers=answers), tempfile.TemporaryDirectory() as directory:
                fake, output = Path(directory, 'gh'), Path(directory, 'output')
                fake.write_text(gh)
                fake.chmod(0o755)
                output.touch()
                result = subprocess.run(
                    ['bash', '-e', '-c', script], capture_output=True, text=True, timeout=30,
                    env={**os.environ, **answers, 'PATH': directory + os.pathsep + os.environ['PATH'],
                         'GITHUB_EVENT_NAME': event, 'GITHUB_REPOSITORY': 'owner/repo', 'GITHUB_REF_NAME': 'master',
                         'GITHUB_SHA': 'a' * 40, 'GITHUB_OUTPUT': str(output)})
                self.assertEqual(result.returncode == 0, expected is not None, result.stderr)
                self.assertEqual(output.read_text(), expected or '')

    def test_windows_rocm_version_failure_cannot_be_overwritten_by_runtests(self):
        job = load('.github/workflows/build.yml')['jobs']['build-windows-rocm']
        self.assertEqual(job.get('continue-on-error', 'false'), 'false')
        commands = [r'.\katago.exe version', r'.\katago.exe runtests']
        checks = [step for step in job['steps'] if step.get('run', '').strip() in commands]
        self.assertEqual([step['run'].strip() for step in checks], commands)
        for step in checks:
            with self.subTest(command=step['run']):
                self.assertEqual(step['working-directory'], 'cpp')
                self.assertNotIn('if', step)
                self.assertEqual(step.get('continue-on-error', 'false'), 'false')

    def test_compiler_cache_does_not_restore_cmake_state_or_skip_tests(self):
        cache = load('.github/actions/ccache/action.yml')
        restore = next(step for step in cache['runs']['steps'] if step.get('uses', '').startswith('actions/cache@'))
        self.assertEqual(restore['with']['path'], '${{ runner.temp }}/katago-ccache')
        for token in ('runner.os', 'runner.arch', 'inputs.backend', 'toolchain.outputs.identity'):
            self.assertIn(token, restore['with']['key'])
            self.assertIn(token, restore['with']['restore-keys'])
        self.assertRegex(restore['uses'], r'@\w{40}$')
        self.assertIn('CCACHE_COMPILERCHECK=content', cache['runs']['steps'][0]['run'])
        self.assertIn('CCACHE_MAXSIZE=256M', cache['runs']['steps'][0]['run'])
        for file in ('build', 'build-macos'):
            build = (ROOT / f'.github/workflows/{file}.yml').read_text(encoding='utf-8')
            for state in ('cpp/CMakeCache.txt', 'cpp/CMakeFiles', 'cpp/.ninja_deps'):
                with self.subTest(workflow=file, state=state):
                    self.assertNotIn(state, build)
        root = load('.github/workflows/kg-root-reuse.yml')
        self.assertIn('workflow_call', root['on'])
        checks = [s for s in root['jobs']['native-cpu']['steps'] if s.get('name') == 'Check native invariants']
        self.assertIn('runoutputtests', checks[0]['run'])
        self.assertNotIn('if', checks[0])

    def test_root_reuse_compares_the_gpu_independent_expected_outputs(self):
        workflow = load('.github/workflows/kg-root-reuse.yml')
        job = workflow['jobs']['native-cpu']
        steps = job['steps']
        names = [step.get('name') for step in steps]
        check = steps[names.index('Check committed outputs that do not depend on the GPU')]
        self.assertGreater(names.index(check['name']), names.index('Check native invariants'))
        # A failure must fail the job, under GitHub's default bash -e.
        for key in ('if', 'continue-on-error', 'shell'):
            self.assertNotIn(key, check)
        self.assertNotIn('continue-on-error', job)
        self.assertNotIn('defaults', job)
        self.assertNotIn('defaults', workflow)
        commands = shell_commands(check['run'])
        for command in commands:
            self.assertNotIn('||', command)
            self.assertNotRegex(command, r'\bset \+')
        regenerate = 'python3 ../python/kg_expected_outputs.py run-fixtures --katago "$RUNNER_TEMP/kg-build/katago"'
        self.assertIn(regenerate, commands)
        # The comparator, which applies the rules, decides; the raw git diff only goes to the artifact.
        compare = [i for i, command in enumerate(commands) if 'kg_expected_outputs.py compare' in command]
        self.assertEqual(len(compare), 1)
        self.assertLess(commands.index(regenerate), compare[0])
        call = re.fullmatch(r'if ! (python3 \.\./python/kg_expected_outputs\.py compare .*); then',
                            commands[compare[0]])
        self.assertIsNotNone(call, commands[compare[0]])
        args = shlex.split(call.group(1))
        # The comparison whose rules python/test_kg_expected_outputs.py checks (RepositoryRulesTest).
        for option, value in (('--mode', 'vs-committed'), ('--backend', 'eigen'), ('--build-distributed', '0'),
                              ('--git-changes', 'tests/results')):
            self.assertIn(option, args)
            self.assertEqual(args[args.index(option) + 1], value, option)
        self.assertNotIn('--rules', args)
        pair = args.index('--pair')
        self.assertEqual(args[pair + 1:pair + 4], ['tests/results/runOutputTests.txt',
                                                   'tests/results/runOutputTests.txt',
                                                   '$RUNNER_TEMP/kg-runoutputtests.log'])
        failure_branch = commands[compare[0] + 1:commands.index('fi', compare[0])]
        self.assertEqual([command for command in failure_branch if command.startswith('exit')], ['exit 1'])
        for command in ('git diff ', 'git status '):
            self.assertTrue(any(c.startswith(command) for c in commands), command)
        # runoutputtests starts from an empty bookhtml, so a committed page it stops writing shows as deleted.
        native = shell_commands(steps[names.index('Check native invariants')]['run'])
        self.assertIn('rm -r tests/results/bookhtml', native)
        self.assertLess(native.index('rm -r tests/results/bookhtml'),
                        min(i for i, command in enumerate(native) if ' runoutputtests ' in command))
        self.assertNotIn('[ -s ', check['run'])
        # The runner finds python/test_kg_expected_outputs.py by name (test_root_reuse_runs_every_python_test_by_name).
        self.assertIn('test_kg_expected_outputs.py', python_tests('unit'))

    def test_root_reuse_checks_the_local_test_runner(self):
        # python/test_kg_local_tests.py pins the units the runner reads from cpp/run*tests*.sh, so an upstream change
        # to those scripts fails here until the runner is taught the new lines. It runs as a unit test, found by name.
        self.assertIn('test_kg_local_tests.py', python_tests('unit'))

    def test_root_reuse_runs_every_python_test_by_name(self):
        steps = load('.github/workflows/kg-root-reuse.yml')['jobs']['native-cpu']['steps']
        names = [step.get('name') for step in steps]

        def position(command):
            holding = [step for step in steps if command in shell_commands(step.get('run', ''))]
            self.assertEqual(len(holding), 1, command)
            for key in ('if', 'continue-on-error', 'shell'):
                self.assertNotIn(key, holding[0])
            return names.index(holding[0].get('name'))

        unit = position('python3 python/kg_python_tests.py unit')
        engine = position('python3 python/kg_python_tests.py engine --engine "$RUNNER_TEMP/kg-build/katago" '
                          '--model cpp/tests/models/g170-b6c96-s175395328-d26788732.bin.gz '
                          '--output "$RUNNER_TEMP/python-tests"')
        build = names.index('Build this engine revision')
        self.assertLess(unit, build)
        self.assertGreater(engine, build)
        # One way to run them: a step that named a test file would let a new test be left out of the runner.
        for step in steps:
            self.assertNotRegex(step.get('run', ''), r'python/test_\w+\.py|-p test_\w+\.py')
        found = python_tests()
        self.assertEqual(found['unknown'], [])
        self.assertEqual(sorted(found['unit'] + found['engine']),
                         sorted(path.name for path in (ROOT / 'python').glob('test_*.py')))
        upload = [step for step in steps if step.get('uses', '').startswith('actions/upload-artifact@')]
        self.assertIn('${{ runner.temp }}/python-tests/', upload[0]['with']['path'].splitlines())

    def test_cuda_cache_is_exact_profile_lock_and_builder_is_unconditional(self):
        workflow = load('.github/workflows/windows-cuda-bundles.yml')
        job = workflow['jobs']['bundle']
        matrix = job['strategy']['matrix']['include']
        self.assertEqual({row['lockfile'] for row in matrix},
                         {'scripts/windows_cuda12.lock.json', 'scripts/windows_cuda13.lock.json'})
        for row in matrix:
            self.assertTrue((ROOT / row['lockfile']).is_file())
        step = next(s for s in job['steps'] if s.get('name') == 'Cache hash-locked source downloads')
        self.assertEqual(step['with']['path'], '${{ runner.temp }}/cuda-downloads')
        self.assertNotIn('restore-keys', step['with'])
        self.assertIn('matrix.target', step['with']['key'])
        self.assertIn('hashFiles(matrix.lockfile)', step['with']['key'])
        builder = next(s for s in job['steps'] if s.get('name', '').startswith('Build, inspect'))
        self.assertNotIn('if', builder)
        self.assertIn('--source-sha $env:SOURCE_SHA', builder['run'])
        self.assertIn('--cache "$env:RUNNER_TEMP/cuda-downloads"', builder['run'])

    def test_linux_release_copy_is_stripped_and_tested_before_upload(self):
        steps = load('.github/workflows/build.yml')['jobs']['build-linux']['steps']
        configure = next(s for s in steps if s.get('name') == 'Configure CMake')
        self.assertNotIn('CMAKE_CXX_FLAGS_RELEASE', configure['run'])
        prepare = next(s for s in steps if s.get('name') == 'Prepare and verify stripped Linux release')
        self.assertNotIn('if', prepare)
        self.assertEqual(prepare['working-directory'], 'cpp')
        for command in ('cp ./katago "$release/katago"', 'strip --strip-unneeded "$release/katago"',
                        'readelf --sections --wide', 'cmp ', '"$release/katago" runtests'):
            self.assertIn(command, prepare['run'])
        upload = next(s for s in steps if s.get('name') == 'Upload artifact')
        self.assertEqual(upload['with']['path'], '${{ runner.temp }}/katago-linux-opencl/katago')
        self.assertEqual(upload['with']['if-no-files-found'], 'error')
        self.assertLess(steps.index(prepare), steps.index(upload))

    def test_vcpkg_uses_binary_archives_not_installed_tree(self):
        job = load('.github/workflows/build.yml')['jobs']['build-windows']
        steps = job['steps']
        cache = next(s for s in steps if s.get('name') == 'Cache vcpkg binary archives')
        self.assertEqual(cache['with']['path'], '${{ runner.temp }}/vcpkg-binary-cache')
        self.assertNotIn('restore-keys', cache['with'])
        install = next(s for s in steps if s.get('name') == 'Install vcpkg dependencies')
        self.assertNotIn('if', install)
        self.assertIn('vcpkg install', install['run'])

    def test_onnx_builds_run_by_default_and_slow_ones_only_on_request(self):
        workflow = load('.github/workflows/onnx-backend.yml')
        self.assertEqual(workflow['on']['workflow_dispatch']['inputs']['include_slow']['default'], 'false')
        jobs = workflow['jobs']
        self.assertEqual(set(jobs), {'build-fast', 'build-slow', 'build-tensorrt', 'validation'})
        for name, job in jobs.items():
            self.assertNotIn('continue-on-error', job, name)
        self.assertNotIn('if', jobs['build-fast'])
        rows = {(row['ep'], row['os'], row['mode']) for row in jobs['build-fast']['strategy']['matrix']['include']}
        self.assertEqual(rows, {('cpu', 'windows-latest', 'prebuilt'), ('cpu', 'ubuntu-latest', 'prebuilt'),
                                ('directml', 'windows-latest', 'nuget')})
        for name in ('build-slow', 'build-tensorrt'):
            self.assertEqual(jobs[name]['if'], "github.event_name == 'workflow_dispatch' && inputs.include_slow")

    @unittest.skipIf(os.name == 'nt', 'Runs the Ubuntu step with bash')
    def test_onnx_validation_passes_only_when_every_selected_build_succeeded(self):
        workflow = load('.github/workflows/onnx-backend.yml')
        self.assertEqual(workflow['on']['workflow_call']['outputs']['validation']['value'],
                         '${{ jobs.validation.outputs.validation }}')
        job = workflow['jobs']['validation']
        self.assertEqual(job['if'], '${{ always() }}')
        self.assertEqual(set(job['needs']), set(workflow['jobs']) - {'validation'})
        self.assertEqual(job['outputs'], {'validation': '${{ steps.result.outputs.validation }}'})
        step, = job['steps']
        self.assertEqual(step['id'], 'result')
        self.assertEqual(step['env'], {
            'FAST': '${{ needs.build-fast.result }}', 'OPENVINO': '${{ needs.build-slow.result }}',
            'TENSORRT': '${{ needs.build-tensorrt.result }}',
            'INCLUDE_SLOW': "${{ github.event_name == 'workflow_dispatch' && inputs.include_slow }}"})
        cases = [('success', 'skipped', 'skipped', slow, slow != 'true') for slow in ('false', '', 'true')]
        cases += [('success', 'success', 'success', 'true', True), ('success', 'success', 'skipped', 'true', False),
                  ('success', 'skipped', 'success', 'true', False), ('success', 'success', 'failure', 'true', False)]
        cases += [(fast, 'skipped', 'skipped', 'false', False) for fast in ('failure', 'cancelled', 'skipped', '')]
        with tempfile.TemporaryDirectory() as temp:
            for index, (fast, openvino, tensorrt, slow, passes) in enumerate(cases):
                with self.subTest(fast=fast, openvino=openvino, tensorrt=tensorrt, slow=slow):
                    output = Path(temp) / f'output-{index}'
                    output.touch()
                    result = subprocess.run(
                        ['bash', '--noprofile', '--norc', '-e', '-o', 'pipefail', '-c', step['run']],
                        env={'PATH': os.environ['PATH'], 'FAST': fast, 'OPENVINO': openvino, 'TENSORRT': tensorrt,
                             'INCLUDE_SLOW': slow, 'GITHUB_OUTPUT': str(output),
                             'GITHUB_STEP_SUMMARY': str(Path(temp) / 'summary')},
                        capture_output=True, text=True, timeout=10)
                    self.assertEqual(result.returncode == 0, passes, result.stdout + result.stderr)
                    self.assertEqual(output.read_text(), 'validation=passed\n' if passes else '')

    def test_onnx_runtime_is_checked_on_every_run_before_it_is_cached_or_built_with(self):
        steps = load('.github/actions/onnx-prepare-ort/action.yml')['runs']['steps']
        check = next(i for i, step in enumerate(steps) if step['name'] == 'Check ONNX Runtime against the lock')
        self.assertIn('ci_onnx_runtime.py', steps[check]['run'])
        self.assertNotIn('--archive', steps[check]['run'])
        # Source builds are pinned by commit instead. No condition on a cache hit.
        self.assertEqual(steps[check]['if'], "inputs.mode != 'from-source'")
        self.assertNotIn('continue-on-error', steps[check])
        for index, step in enumerate(steps):
            if 'cache/save' in step.get('uses', ''):
                self.assertLess(check, index)
            if step['name'].startswith('Fetch') and 'inputs.ep == \'openvino\'' not in step.get('if', ''):
                self.assertLess(index, check, step['name'])
        locked = json.loads((ROOT / 'scripts/ci_onnx_runtime.lock.json').read_text(encoding='utf-8'))['targets']
        systems = {'windows-latest': 'Windows', 'ubuntu-latest': 'Linux'}
        matrix = load('.github/workflows/onnx-backend.yml')['jobs']['build-fast']['strategy']['matrix']['include']
        self.assertEqual({f"{systems[row['os']]}-{row['ep']}": row['ort_version'] for row in matrix},
                         {target: entry['version'] for target, entry in locked.items()})

    def test_onnx_runtime_downloads_are_checked_between_download_and_extraction(self):
        steps = load('.github/actions/onnx-prepare-ort/action.yml')['runs']['steps']
        locked = json.loads((ROOT / 'scripts/ci_onnx_runtime.lock.json').read_text(encoding='utf-8'))['targets']
        urls = {asset['url'] for entry in locked.values() for asset in entry['assets']}
        seen = set()
        for step in steps:
            lines = [line.strip() for line in step.get('run', '').splitlines()]
            for index, line in enumerate(lines):
                if not line.startswith(('curl ', 'curl.exe ')) or not re.search('/microsoft[./]', line):
                    continue
                with self.subTest(step=step['name']):
                    path, url = re.search(r'-o "([^"]+)" "([^"]+)"', line).groups()
                    check = next(i for i, text in enumerate(lines) if '--archive' in text)
                    extract = next(i for i, text in enumerate(lines) if text.startswith(('tar ', 'Expand-Archive ')))
                    self.assertTrue(index < check < extract)
                    self.assertTrue(lines[check].endswith(f'--archive "{path}" "{url.rsplit("/", 1)[1]}"'))
                    if step['shell'] == 'pwsh':  # bash steps already run with -e
                        self.assertRegex(lines[check + 1], r'^if \(\$LASTEXITCODE -ne 0\) \{ throw ')
                    for name, version in (('ort', '1.24.4' if 'directml' in url else '1.28.0'), ('dml', '1.15.4')):
                        url = url.replace('${{ inputs.%s_version }}' % name, version)
                    seen.add(url)
        self.assertEqual(seen, urls)

    def test_onnx_caches_left_from_before_the_suspension_are_never_restored(self):
        steps = load('.github/actions/onnx-prepare-ort/action.yml')['runs']['steps']
        caches = [step['with'] for step in steps if 'actions/cache' in step.get('uses', '')]
        self.assertEqual(len(caches), 4)
        for cache in caches:
            self.assertRegex(cache['key'], r'^onnx-(common|ort)-r2-')
            self.assertNotIn('restore-keys', cache)
        # The TensorRT container has another toolchain than the hosted runner, with the same runner.os.
        common = {cache['key'] for cache in caches if cache['key'].startswith('onnx-common')}
        self.assertEqual(len(common), 1)
        self.assertIn("inputs.ep == 'tensorrt' && 'ngc' || 'host'", common.pop())

    def test_windows_onnx_dependency_builds_stop_at_the_first_failing_command(self):
        steps = load('.github/actions/onnx-prepare-ort/action.yml')['runs']['steps']
        builds = [step for step in steps if step.get('shell') == 'pwsh' and step['name'].startswith(('Build zlib', 'Build protobuf'))]
        self.assertEqual(len(builds), 2)
        for step in builds:
            self.assertTrue(step['run'].startswith('$PSNativeCommandUseErrorActionPreference = $true'), step['name'])

    @unittest.skipIf(os.name == 'nt', 'Runs the Linux container checkout with POSIX paths and sh')
    def test_tensorrt_checks_out_the_dispatch_sha_after_the_branch_advances(self):
        job = load('.github/workflows/onnx-backend.yml')['jobs']['build-tensorrt']
        bootstrap = next(step['run'] for step in job['steps']
                         if step.get('name', '').startswith('Bootstrap container'))
        lines = bootstrap.splitlines()
        start = next(index for index, line in enumerate(lines)
                     if re.match(r'\s*git (?:init|clone)\b', line))
        checkout = '\n'.join(lines[start:])
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            origin = root / 'origin'
            # Rewrite only the remote URL to a local origin and reject every network
            # transport. Run the workflow's actual checkout commands unchanged.
            env = {key: value for key, value in os.environ.items() if not key.startswith('GIT_')}
            env.update(GIT_CONFIG_GLOBAL=str(root / 'gitconfig'), GIT_CONFIG_NOSYSTEM='1',
                       GIT_ALLOW_PROTOCOL='file', GIT_CONFIG_COUNT='1',
                       GIT_CONFIG_KEY_0=f'url.{origin.as_uri()}.insteadOf',
                       GIT_CONFIG_VALUE_0='https://github.com/ci-fixture/KataGo.git',
                       GITHUB_REPOSITORY='ci-fixture/KataGo', GITHUB_REF_NAME='master')

            def git(*args):
                return subprocess.check_output(['git', *args], env=env, text=True,
                                               stderr=subprocess.PIPE, timeout=10).strip()

            git('init', '-q', '--initial-branch=master', str(origin))
            for message in ('requested revision', 'new branch tip'):
                git('-C', str(origin), '-c', 'user.name=CI Test', '-c', 'user.email=ci@example.invalid',
                    'commit', '--allow-empty', '-qm', message)
                if message == 'requested revision':
                    requested = git('-C', str(origin), 'rev-parse', 'HEAD')
            self.assertNotEqual(git('-C', str(origin), 'rev-parse', 'HEAD'), requested)
            for source_sha in (requested, '0' * 40):
                with self.subTest(source_sha=source_sha):
                    workspace = root / source_sha
                    workspace.mkdir()
                    result = subprocess.run(
                        ['sh', '-e', '-c', checkout], cwd=workspace,
                        env={**env, 'GITHUB_SHA': source_sha, 'GITHUB_WORKSPACE': str(workspace)},
                        capture_output=True, text=True, timeout=15)
                    if source_sha == requested:
                        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                        self.assertEqual(git('-C', str(workspace), 'rev-parse', 'HEAD'), requested)
                    else:
                        self.assertNotEqual(result.returncode, 0, 'Missing source SHA must fail checkout')

    def test_fork_entrypoint_links_exist(self):
        readme = (ROOT / 'README.md').read_text(encoding='utf-8')
        intro = readme.split('<!-- END KG-NEXT FORK ENTRY -->')[0]
        self.assertIn('PENDING_HARDWARE', intro)
        self.assertIn('docs/KG_CI.md', intro)
        for target in re.findall(r'\]\(([^)]+)\)', intro):
            if not target.startswith(('https://', '#')):
                self.assertTrue((ROOT / target.split('#')[0]).is_file(), target)


if __name__ == '__main__':
    unittest.main()
