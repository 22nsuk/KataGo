"""ONNX Runtime lock regressions, without network access."""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import ci_onnx_runtime

LOCK = json.loads(ci_onnx_runtime.LOCK.read_text(encoding='utf-8'))


class OnnxRuntimeLockTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.deps = Path(temp.name)
        self.library = self.deps / 'install/ort/lib/runtime.so'
        self.library.parent.mkdir(parents=True)
        self.library.write_bytes(b'runtime')
        (self.deps / 'install/zlib').mkdir()
        (self.deps / 'install/zlib/zlib.h').write_bytes(b'built here, not locked')
        files, bad = ci_onnx_runtime.tree_hashes(self.deps, ['install/ort'])
        self.assertEqual(bad, [])
        self.entry = {'roots': ['install/ort'], 'files': files}

    def problems(self):
        return ci_onnx_runtime.problems(self.entry, self.deps)

    def link(self, path, target, directory=False):
        try:
            path.symlink_to(target, target_is_directory=directory)
        except OSError as error:
            self.skipTest(f'This system does not allow symbolic links: {error}')

    def test_matching_files_pass(self):
        self.assertEqual(set(self.entry['files']), {'install/ort/lib/runtime.so'})
        self.assertEqual(self.problems(), [])

    def test_changed_missing_and_added_files_fail(self):
        self.library.write_bytes(b'runtimE')
        self.assertEqual(self.problems(), ['content differs: install/ort/lib/runtime.so'])
        self.library.rename(self.library.with_name('other.so'))
        self.assertEqual(self.problems(), ['missing: install/ort/lib/runtime.so',
                                           'not in the lock: install/ort/lib/other.so'])

    def test_directories_that_a_build_would_read_but_the_walk_would_not_fail(self):
        # CMake uses include/onnxruntime for the headers whenever that directory exists.
        include = self.deps / 'install/ort/include'
        include.mkdir()
        (include / 'api.h').write_bytes(b'locked')
        self.entry['files']['install/ort/include/api.h'] = ci_onnx_runtime.sha256(include / 'api.h')
        self.assertEqual(self.problems(), [])
        (include / 'onnxruntime').mkdir()
        self.assertEqual(self.problems(), ['empty directory: install/ort/include/onnxruntime'])
        (include / 'onnxruntime').rmdir()
        outside = self.deps / 'outside'
        outside.mkdir()
        (outside / 'api.h').write_bytes(b'other')
        for target in (outside, self.library.parent):  # a target inside the tree is no better
            with self.subTest(target=target):
                self.link(include / 'onnxruntime', target, directory=True)
                self.assertEqual(self.problems(), ['directory link: install/ort/include/onnxruntime'])
                (include / 'onnxruntime').unlink()

    def test_a_linked_root_fails(self):
        (self.deps / 'install/ort').rename(self.deps / 'moved')
        self.link(self.deps / 'install/ort', self.deps / 'moved', directory=True)
        self.assertIn('directory link: install/ort', self.problems())

    def test_file_links_may_only_reach_checked_files(self):
        alias = self.library.with_name('runtime.so.1')
        self.entry['files']['install/ort/lib/runtime.so.1'] = self.entry['files']['install/ort/lib/runtime.so']
        self.link(alias, 'runtime.so')
        self.assertEqual(self.problems(), [])
        # The same content outside the tree could still change after the check.
        outside = self.deps / 'outside.so'
        outside.write_bytes(b'runtime')
        alias.unlink()
        alias.symlink_to(outside)
        self.assertEqual(self.problems(), ['link to a file that is not checked: install/ort/lib/runtime.so.1'])
        outside.unlink()
        self.assertIn('broken link or special file: install/ort/lib/runtime.so.1', self.problems())

    def test_write_leaves_the_lock_alone_unless_every_root_has_files(self):
        lock = self.deps / 'lock.json'
        original = {'targets': {'Test-cpu': {'version': '1.0', 'roots': ['directml', 'install/ort'],
                                             'files': {'install/ort/old': '0' * 64}}}}
        lock.write_text(json.dumps(original), encoding='utf-8')

        def write(deps):
            arguments = ['ci_onnx_runtime.py', '--target', 'Test-cpu', '--version', '1.1', '--deps', str(deps), '--write']
            output = io.StringIO()
            with mock.patch.object(ci_onnx_runtime, 'LOCK', lock), mock.patch.object(sys, 'argv', arguments), \
                    contextlib.redirect_stdout(output):
                return ci_onnx_runtime.main(), output.getvalue()

        directml = self.deps / 'directml'
        for deps, message in ((self.deps / 'none', 'missing directory: install/ort'),
                              (self.deps, 'missing directory: directml'), (self.deps, 'empty directory: directml')):
            with self.subTest(message=message):
                if message.startswith('empty'):
                    directml.mkdir()
                code, output = write(deps)
                self.assertEqual(code, 1)
                self.assertIn(message, output)
                self.assertEqual(json.loads(lock.read_text(encoding='utf-8')), original)
        (directml / 'DirectML.dll').write_bytes(b'directml')
        self.assertEqual(write(self.deps)[0], 0)
        entry = json.loads(lock.read_text(encoding='utf-8'))['targets']['Test-cpu']
        self.assertEqual((entry['version'], list(entry['files'])),
                         ('1.1', ['directml/DirectML.dll', 'install/ort/lib/runtime.so']))

    def test_archive_must_be_the_locked_asset(self):
        archive = self.deps / 'download'
        archive.write_bytes(b'archive')
        entry = {'assets': [{'url': 'https://example.invalid/a.zip', 'sha256': ci_onnx_runtime.sha256(archive)},
                            {'url': 'https://example.invalid/b.zip', 'sha256': '0' * 64}]}
        check = ci_onnx_runtime.archive_problems
        self.assertEqual(check(entry, archive, 'a.zip'), [])
        self.assertEqual(check(entry, archive, 'b.zip'), ['b.zip does not have the locked SHA-256'])
        self.assertEqual(check(entry, archive, 'zip'), ['zip is not an asset in the lock'])
        self.assertEqual(check(entry, self.deps / 'none', 'a.zip'), ['a.zip was not downloaded'])

    def test_lock_covers_the_libraries_and_records_its_assets(self):
        for target, entry in LOCK['targets'].items():
            with self.subTest(target=target):
                self.assertTrue(entry['assets'])
                for asset in entry['assets']:
                    self.assertTrue(asset['url'].startswith('https://'))
                hashes = [*entry['files'].values(), *(asset['sha256'] for asset in entry['assets'])]
                for value in hashes:
                    self.assertRegex(value, r'^[0-9a-f]{64}$')
                self.assertTrue(any(Path(name).name in ('onnxruntime.dll', f"libonnxruntime.so.{entry['version']}")
                                    for name in entry['files']))
        self.assertIn('directml/DirectML.dll', LOCK['targets']['Windows-directml']['files'])

    def test_cli_fails_for_an_empty_folder_an_unknown_target_another_version_and_a_wrong_archive(self):
        deps = ['--deps', str(self.deps / 'empty')]
        archive = ['--archive', str(self.library), 'onnxruntime-linux-x64-1.28.0.tgz']
        for target, version, options, message in (
                ('Linux-cpu', '1.28.0', deps, 'missing: install/ort/'), ('Linux-unknown', '1.28.0', deps, 'no entry'),
                ('Linux-cpu', '1.28.1', deps, 'not the locked 1.28.0'),
                ('Linux-cpu', '1.28.1', archive, 'not the locked 1.28.0'),
                ('Linux-cpu', '1.28.0', archive, 'does not have the locked SHA-256')):
            with self.subTest(target=target, version=version, options=options[0]):
                result = subprocess.run(
                    [sys.executable, '-B', ci_onnx_runtime.__file__, '--target', target, '--version', version,
                     *options], capture_output=True, text=True, timeout=10)
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertIn('::error::', result.stdout)
                self.assertIn(message, result.stdout)


if __name__ == '__main__':
    unittest.main()
