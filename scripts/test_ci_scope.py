"""Exercise scope selection against real Git history, including deletion and rename."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import ci_scope


class ScopeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.git('init', '-q')
        self.git('config', 'user.name', 'Test')
        self.git('config', 'user.email', 'test@example.invalid')
        self.write('README.md', 'base\n')
        self.write('cpp/main.cpp', 'int main() {}\n')
        self.base = self.commit()

    def tearDown(self):
        self.temp.cleanup()

    def git(self, *args, data=None):
        return subprocess.check_output(['git', *args], cwd=self.root, input=data, stderr=subprocess.PIPE).decode().strip()

    def write(self, name, text):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding='utf-8')

    def commit(self):
        self.git('add', '-A')
        self.git('commit', '-qm', 'fixture')
        return self.git('rev-parse', 'HEAD')

    def selected(self, head, event_name='pull_request', base=None):
        base = base or self.base
        event = {'pull_request': {'base': {'sha': base}, 'head': {'sha': head}},
                 'before': base, 'after': head}
        return ci_scope.select_checks(event_name, event, self.root)[0]['native']

    def selected_checks(self, head, event_name='pull_request'):
        event = {'pull_request': {'base': {'sha': self.base}, 'head': {'sha': head}},
                 'before': self.base, 'after': head}
        return ci_scope.select_checks(event_name, event, self.root)[0]

    def test_engine_changes_run_cpu_on_pr_and_master_push(self):
        self.write('cpp/main.cpp', 'changed engine\n')
        head = self.commit()
        self.assertEqual(self.selected_checks(head),
                         {'native': True, 'onnx': True, 'cuda': True, 'board': False, 'onnx_required': False})
        self.assertEqual(self.selected_checks(head, 'push'),
                         {'native': True, 'onnx': True, 'cuda': False, 'board': False, 'onnx_required': False})

    def test_probe_changes_require_cpu_without_backend_rebuilds(self):
        self.write('python/test_gtp_analysis_filter.py', '# test\n')
        self.assertEqual(self.selected_checks(self.commit()),
                         {'native': True, 'onnx': False, 'cuda': False, 'board': False, 'onnx_required': False})

    def test_board_and_ancestor_hooks_select_board_regression(self):
        for name in ('python/katago/__init__.py', 'python/katago/game/board.py', 'python/tests/test_board_zobrist.py',
                     'python/genrandomposes.py', 'python/genclumpyposes.py', 'python/query_analysis_engine_example.py',
                     'python/tests/test_position_generators.py', 'python/tests/test_analysis_client.py',
                     'python/tests/test_startposrules.py',
                     'conftest.py', 'python/conftest.py', 'python/tests/conftest.py',
                     'pytest.ini', 'python/pytest.ini'):
            with self.subTest(path=name):
                self.git('reset', '--hard', self.base)
                self.write(name, '# changed\n')
                head = self.commit()
                for event in ('pull_request', 'push'):
                    self.assertTrue(self.selected_checks(head, event)['board'])

    def test_unrelated_test_hook_does_not_select_board(self):
        self.write('python/unrelated/conftest.py', '# unrelated\n')
        self.assertFalse(self.selected_checks(self.commit())['board'])

    def test_ci_changes_and_missing_history_keep_all_pr_checks(self):
        for name in ('.github/workflows/ci.yml', '.github/actions/ccache/action.yml',
                     'scripts/ci_gate.py', 'scripts/test_ci_gate.py'):
            self.git('reset', '--hard', self.base)
            self.write(name, '# changed\n')
            self.assertEqual(self.selected_checks(self.commit()),
                             {**ci_scope.all_checks('pull_request'), 'onnx_required': False})
        self.assertTrue(all(ci_scope.select_checks('pull_request', {}, self.root)[0].values()))
        self.assertTrue(all(ci_scope.select_checks('workflow_dispatch', {}, self.root)[0].values()))

    def test_cuda_packaging_changes_select_bundles(self):
        self.write('scripts/windows_cuda13.lock.json', '{}\n')
        self.assertEqual(self.selected_checks(self.commit()),
                         {'native': True, 'onnx': False, 'cuda': True, 'board': False, 'onnx_required': False})

    def test_onnx_workflow_runtime_and_scheduling_changes_on_pr_and_push(self):
        path = ci_scope.ONNX_WORKFLOW
        workflow = """\
env: {ORT_REF: original}
jobs:
  build:
    strategy:
      matrix: {include: [{ep: directml, ort_version: '1.0'}]}
    container: {image: 'tensorrt:1'}
    steps:
      - uses: ./.github/actions/onnx-prepare-ort
        with: {ort_ref: '${{ env.ORT_REF }}', ort_version: '${{ matrix.ort_version }}'}
      - uses: ./.github/actions/onnx-build-katago
        with: {ep: '${{ matrix.ep }}'}
"""
        self.write(path, workflow)
        self.base = self.commit()
        for old, new, required in (("ort_version: '1.0'", "ort_version: '1.1'", True),
                                   ('ORT_REF: original', 'ORT_REF: other', True),
                                   ('${{ env.ORT_REF }}', 'other-source', True),
                                   ('tensorrt:1', 'tensorrt:2', True),
                                   ('${{ matrix.ep }}', 'cpu', True),
                                   ('strategy:', 'strategy:\n      max-parallel: 1', False),
                                   ('strategy:', 'strategy:\n      fail-fast: false', False)):
            with self.subTest(change=new):
                self.assertIn(old, workflow)
                self.write(path, workflow.replace(old, new, 1))
                head = self.commit()
                for event in ('pull_request', 'push'):
                    checks = self.selected_checks(head, event)
                    self.assertTrue(checks['onnx'])
                    self.assertEqual(checks['onnx_required'], required)

    def test_onnx_steps_can_supply_runtime_inputs_until_the_last_onnx_action(self):
        path = ci_scope.ONNX_WORKFLOW
        prepare = """      - uses: ./.github/actions/onnx-prepare-ort
        with: {ort_ref: '${{ env.ORT_REF }}'}
"""
        build = '      - uses: ./.github/actions/onnx-build-katago\n'
        override = '      - run: echo "ORT_REF=v1.28.0" >> "$GITHUB_ENV"\n'
        setup_action = '      - uses: example/setup-runtime@v1\n'
        header = 'env: {ORT_REF: original}\njobs:\n  build:\n    steps:\n'
        self.write(path, header + prepare + build)
        self.base = self.commit()
        for steps, required in ((override + prepare + build, True),
                                (prepare + setup_action + build, True),
                                (prepare + build + override, False),
                                (prepare + build.replace('- uses:', '- name: Build\n        uses:'), False)):
            self.write(path, header + steps)
            head = self.commit()
            for event in ('pull_request', 'push'):
                with self.subTest(steps=steps, event=event):
                    self.assertEqual(self.selected_checks(head, event)['onnx_required'], required)

    def test_onnx_status_edit_ignores_pin_change_only_on_target_branch(self):
        path = ci_scope.ONNX_WORKFLOW
        workflow = 'env: {ORT_REF: old}\njobs: {status: {name: suspended}}\n'
        self.write(path, workflow)
        ancestor = self.commit()
        self.write(path, workflow.replace('suspended', 'not validated'))
        head = self.commit()
        self.git('checkout', '--detach', ancestor)
        self.write(path, workflow.replace('ORT_REF: old', 'ORT_REF: new'))
        self.base = self.commit()
        self.assertFalse(self.selected_checks(head)['onnx_required'])
        self.assertTrue(self.selected_checks(head, 'push')['onnx_required'])

    def test_missing_or_unreadable_onnx_workflow_requires_validation(self):
        path = ci_scope.ONNX_WORKFLOW
        self.write(path, 'jobs: {}\n')
        head = self.commit()
        self.assertTrue(self.selected_checks(head)['onnx_required'])
        self.base = head
        self.write(path, 'jobs: [\n')
        self.assertTrue(self.selected_checks(self.commit())['onnx_required'])
        self.git('rm', path)
        self.assertTrue(self.selected_checks(self.commit())['onnx_required'])

    def test_onnx_engine_sources_select_suspension_report_on_pr_and_push(self):
        for name in ('cpp/neuralnet/onnxbackend.cpp', 'cpp/neuralnet/onnxmodelbuilder.h',
                     'cpp/command/dumponnx.cpp'):
            with self.subTest(path=name):
                self.git('reset', '--hard', self.base)
                self.write(name, '// engine source\n')
                head = self.commit()
                for event in ('pull_request', 'push'):
                    self.assertEqual(self.selected_checks(head, event), {
                        'native': True, 'onnx': True, 'cuda': event == 'pull_request',
                        'board': False, 'onnx_required': False})

    def test_onnx_inputs_still_require_validation_alongside_engine_sources(self):
        for name in ('cpp/tests/testonnxmodelfile.cpp', 'cpp/tests/models/network.ONNX',
                     'cpp/external/onnx/onnx.proto', 'cpp/external/onnx/vendor.h',
                     '.github/actions/onnx-prepare-ort/action.yml',
                     '.github/actions/onnx-build-katago/action.yml'):
            with self.subTest(path=name):
                self.git('reset', '--hard', self.base)
                self.write('cpp/neuralnet/onnxbackend.cpp', '// engine source\n')
                self.write(name, '# changed\n')
                head = self.commit()
                for event in ('pull_request', 'push'):
                    checks = self.selected_checks(head, event)
                    self.assertTrue(checks['onnx'])
                    self.assertTrue(checks['onnx_required'])

    def test_onnx_dependency_deletion_or_rename_to_engine_source_requires_validation(self):
        path = 'cpp/external/onnx/schema.h'
        self.write(path, '// schema\n')
        self.base = self.commit()
        for rename in (False, True):
            with self.subTest(rename=rename):
                self.git('reset', '--hard', self.base)
                if rename:
                    self.git('mv', path, 'cpp/onnx_schema.h')
                else:
                    self.git('rm', path)
                head = self.commit()
                for event in ('pull_request', 'push'):
                    self.assertTrue(self.selected_checks(head, event)['onnx_required'])

    def test_shared_cmake_change_reports_onnx_scope_without_requiring_unavailable_validation(self):
        self.write('cpp/CMakeLists.txt', '# shared build\n')
        checks = self.selected_checks(self.commit())
        self.assertTrue(checks['onnx'])
        self.assertFalse(checks['onnx_required'])

    def test_manual_unknown_empty_and_unreadable_changes_require_onnx_validation(self):
        for event, data in (('workflow_dispatch', {}), ('unrecognized', {}),
                            ('pull_request', {}), ('push', []),
                            ('push', {'before': self.base, 'after': 'f' * 40}),
                            ('push', {'before': self.base, 'after': self.base})):
            with self.subTest(event=event, data=data):
                checks, _ = ci_scope.select_checks(event, data, self.root)
                self.assertTrue(checks['onnx'])
                self.assertTrue(checks['onnx_required'])
                self.assertEqual(checks['cuda'], event != 'push')

    def test_docs_only_pr_and_push_skip_native(self):
        self.write('README.md', 'new entry\n')
        self.write('docs/KG_CI.md', 'cache rules\n')
        head = self.commit()
        for event in ('pull_request', 'push'):
            self.assertFalse(self.selected(head, event))
            self.assertFalse(self.selected_checks(head, event)['onnx_required'])

    def test_native_edit_and_deletion_require_builds(self):
        self.write('cpp/main.cpp', 'int main() { return 1; }\n')
        self.assertTrue(self.selected(self.commit()))
        (self.root / 'cpp/main.cpp').unlink()
        self.assertTrue(self.selected(self.commit()))

    def test_rename_from_code_to_docs_still_requires_builds(self):
        self.git('mv', 'cpp/main.cpp', 'README2.md')
        self.assertTrue(self.selected(self.commit()))

    def test_unknown_ci_and_config_files_are_not_docs(self):
        for name in ('.github/workflows/build.yml', '.github/actions/ccache/action.yml',
                     'docs/example.cfg', 'scripts/ci_scope.py', 'unknown.txt'):
            with self.subTest(name=name):
                self.assertFalse(ci_scope.documentation_only([name]))

    def test_empty_invalid_and_missing_history_keep_builds(self):
        self.assertTrue(self.selected(self.base))
        self.assertTrue(self.selected(self.base, base='0' * 40))
        self.assertTrue(self.selected(self.base, base='f' * 40))
        self.assertTrue(self.selected(self.base, base='--help'))
        self.assertTrue(ci_scope.select_checks('push', {}, self.root)[0]['native'])
        self.assertTrue(ci_scope.select_checks('push', [], self.root)[0]['native'])
        self.assertTrue(ci_scope.select_checks('workflow_dispatch', {}, self.root)[0]['native'])

    def test_large_diff_does_not_truncate_after_300_paths(self):
        for i in range(310):
            self.write(f'docs/{i:03d}.md', 'doc\n')
        self.write('cpp/main.cpp', 'new code\n')
        self.assertTrue(self.selected(self.commit()))

    def test_nul_delimited_unusual_doc_name(self):
        # Git trees can contain this name even when the host filesystem cannot.
        blob = self.git('rev-parse', f'{self.base}:README.md')
        docs = self.git('mktree', '-z', data=f'100644 blob {blob}\tname\nwith newline.md\0'.encode())
        entries = self.git('ls-tree', '-z', self.base)
        tree = self.git('mktree', '-z', data=(entries + f'040000 tree {docs}\tdocs\0').encode())
        head = self.git('commit-tree', tree, '-p', self.base, '-m', 'newline fixture')
        self.assertFalse(self.selected(head))

    def test_real_cli_writes_selection_for_a_documentation_change(self):
        self.write('README.md', 'changed\n')
        head = self.commit()
        event_file = self.root / 'event.json'
        event_file.write_text(json.dumps({'before': self.base, 'after': head}))
        output = self.root / 'output.txt'
        env = {**os.environ, 'GITHUB_EVENT_NAME': 'push', 'GITHUB_EVENT_PATH': str(event_file),
               'GITHUB_OUTPUT': str(output)}
        subprocess.run([os.sys.executable, str(Path(ci_scope.__file__).resolve())],
                       cwd=self.root, env=env, check=True, stdout=subprocess.PIPE)
        self.assertEqual(output.read_text(), 'native=false\nonnx=false\ncuda=false\nboard=false\nonnx_required=false\n')

    def test_pr_merge_base_avoids_unrelated_base_branch_changes(self):
        self.git('checkout', '-qb', 'feature')
        self.write('README.md', 'feature docs\n')
        head = self.commit()
        self.git('checkout', '--detach', self.base)
        self.write('cpp/another.cpp', 'unrelated base code\n')
        advanced_base = self.commit()
        self.assertFalse(self.selected(head, base=advanced_base))


if __name__ == '__main__':
    unittest.main()
