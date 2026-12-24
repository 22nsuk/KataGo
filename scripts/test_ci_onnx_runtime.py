"""ONNX Runtime lock regressions, without network access."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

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
        self.entry = {'version': '1.0', 'roots': ['install/ort'],
                      'files': ci_onnx_runtime.tree_hashes(self.deps, ['install/ort'])}

    def problems(self, version='1.0'):
        return ci_onnx_runtime.problems(self.entry, self.deps, version)

    def test_matching_files_pass(self):
        self.assertEqual(set(self.entry['files']), {'install/ort/lib/runtime.so'})
        self.assertEqual(self.problems(), [])

    def test_changed_missing_and_added_files_and_another_version_fail(self):
        self.library.write_bytes(b'runtimE')
        self.assertEqual(self.problems(), ['content differs: install/ort/lib/runtime.so'])
        self.library.rename(self.library.with_name('other.so'))
        self.assertEqual(self.problems(), ['missing: install/ort/lib/runtime.so',
                                           'not in the lock: install/ort/lib/other.so'])
        self.assertEqual(self.problems('1.1'), ['version 1.1 is not the locked 1.0'])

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

    def test_cli_fails_for_an_empty_folder_and_an_unknown_target(self):
        for target in ('Linux-cpu', 'Linux-unknown'):
            with self.subTest(target=target):
                result = subprocess.run(
                    [sys.executable, '-B', ci_onnx_runtime.__file__, '--target', target, '--version', '1.28.0',
                     '--deps', str(self.deps / 'empty')], capture_output=True, text=True, timeout=10)
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertIn('::error::', result.stdout)


if __name__ == '__main__':
    unittest.main()
