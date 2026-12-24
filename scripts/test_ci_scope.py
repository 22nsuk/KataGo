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
                         {'native': True, 'onnx': True, 'cuda': True, 'board': False})
        self.assertEqual(self.selected_checks(head, 'push'),
                         {'native': True, 'onnx': True, 'cuda': False, 'board': False})

    def test_probe_changes_require_cpu_without_backend_rebuilds(self):
        self.write('python/test_gtp_analysis_filter.py', '# test\n')
        self.assertEqual(self.selected_checks(self.commit()),
                         {'native': True, 'onnx': False, 'cuda': False, 'board': False})

    def test_board_and_ancestor_hooks_select_board_regression(self):
        for name in ('python/katago/__init__.py', 'python/katago/game/board.py', 'python/tests/test_board_zobrist.py',
                     'python/genrandomposes.py', 'python/genclumpyposes.py', 'python/query_analysis_engine_example.py',
                     'python/tests/test_position_generators.py', 'python/tests/test_analysis_client.py',
                     'python/tests/test_startposrules.py',
                     'python/katago/train/__init__.py', 'python/katago/train/perf_config.py',
                     'python/katago/train/model_pytorch.py', 'python/katago/train/modelconfigs.py',
                     'python/katago/train/load_model.py', 'python/muon/muon.py', 'python/export_model_pytorch.py',
                     'python/tests/test_export_attention_bound.py',
                     'python/tests/test_perf_config.py', 'python/katago/utils/__init__.py',
                     'python/katago/utils/training_data_generator.py', 'python/tests/test_training_data_generator.py',
                     'python/tune_training_perf.py', 'python/tests/test_tune_training_perf.py',
                     'python/tests/board_helper.py', 'python/tests/train/helpers.py',
                     'conftest.py', 'python/conftest.py', 'python/tests/conftest.py',
                     'pytest.ini', 'python/pytest.ini'):
            with self.subTest(path=name):
                self.git('reset', '--hard', self.base)
                self.write(name, '# changed\n')
                head = self.commit()
                for event in ('pull_request', 'push'):
                    self.assertTrue(self.selected_checks(head, event)['board'])

    def test_training_script_that_no_test_runs_does_not_select_board(self):
        self.write('python/train.py', '# changed\n')
        self.assertFalse(self.selected_checks(self.commit())['board'])

    def test_unrelated_test_hook_does_not_select_board(self):
        self.write('python/unrelated/conftest.py', '# unrelated\n')
        self.assertFalse(self.selected_checks(self.commit())['board'])

    def test_ci_changes_and_missing_history_keep_all_pr_checks(self):
        for name in ('.github/workflows/ci.yml', '.github/actions/ccache/action.yml',
                     'scripts/ci_gate.py', 'scripts/test_ci_gate.py'):
            self.git('reset', '--hard', self.base)
            self.write(name, '# changed\n')
            self.assertEqual(self.selected_checks(self.commit()), ci_scope.all_checks('pull_request'))
        self.assertTrue(all(ci_scope.select_checks('pull_request', {}, self.root)[0].values()))
        self.assertTrue(all(ci_scope.select_checks('workflow_dispatch', {}, self.root)[0].values()))

    def test_cuda_packaging_changes_select_bundles(self):
        self.write('scripts/windows_cuda13.lock.json', '{}\n')
        self.assertEqual(self.selected_checks(self.commit()),
                         {'native': True, 'onnx': False, 'cuda': True, 'board': False})

    def test_bundle_unit_test_change_does_not_rebuild_bundles(self):
        # The plan job runs scripts/test_windows_cuda_bundle.py on every change set, so editing
        # only that test needs no Windows bundle build.
        self.write('scripts/test_windows_cuda_bundle.py', '# test\n')
        self.assertEqual(self.selected_checks(self.commit()),
                         {'native': True, 'onnx': False, 'cuda': False, 'board': False})

    def test_onnx_engine_sources_select_suspension_report_on_pr_and_push(self):
        for name in ('cpp/neuralnet/onnxbackend.cpp', 'cpp/neuralnet/onnxmodelbuilder.h',
                     'cpp/command/dumponnx.cpp'):
            with self.subTest(path=name):
                self.git('reset', '--hard', self.base)
                self.write(name, '// engine source\n')
                head = self.commit()
                for event in ('pull_request', 'push'):
                    self.assertEqual(self.selected_checks(head, event), {
                        'native': True, 'onnx': True, 'cuda': event == 'pull_request', 'board': False})

    def test_every_onnx_input_selects_only_the_suspension_report(self):
        # While ONNX cannot run, no change set can ask for more than the status report.
        for name in ('cpp/tests/testonnxmodelfile.cpp', 'cpp/tests/models/network.ONNX',
                     'cpp/external/onnx/onnx.proto', '.github/actions/onnx-prepare-ort/action.yml',
                     '.github/workflows/onnx-backend.yml'):
            with self.subTest(path=name):
                self.git('reset', '--hard', self.base)
                self.write(name, '# changed\n')
                head = self.commit()
                for event in ('pull_request', 'push'):
                    checks = self.selected_checks(head, event)
                    self.assertTrue(checks['onnx'])
                    self.assertEqual(set(checks), {'native', 'onnx', 'cuda', 'board'})

    def test_shared_cmake_change_selects_the_onnx_report(self):
        self.write('cpp/CMakeLists.txt', '# shared build\n')
        self.assertTrue(self.selected_checks(self.commit())['onnx'])

    def test_manual_unknown_empty_and_unreadable_changes_select_every_check(self):
        for event, data in (('workflow_dispatch', {}), ('unrecognized', {}),
                            ('pull_request', {}), ('push', []),
                            ('push', {'before': self.base, 'after': 'f' * 40}),
                            ('push', {'before': self.base, 'after': self.base})):
            with self.subTest(event=event, data=data):
                checks, _ = ci_scope.select_checks(event, data, self.root)
                self.assertEqual(checks, {'native': True, 'onnx': True, 'cuda': event != 'push', 'board': True})

    def test_docs_only_pr_and_push_skip_native(self):
        self.write('README.md', 'new entry\n')
        self.write('docs/KG_CI.md', 'cache rules\n')
        head = self.commit()
        for event in ('pull_request', 'push'):
            self.assertFalse(any(self.selected_checks(head, event).values()))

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
        self.assertEqual(output.read_text(), 'native=false\nonnx=false\ncuda=false\nboard=false\n')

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
