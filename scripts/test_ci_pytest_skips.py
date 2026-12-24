"""Verdicts on reports as pytest 8.3.5 writes them with -o junit_family=xunit1. The marks below are copied from it."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import ci_pytest_skips

RAN = ''
SKIPPED = '<skipped type="pytest.skip" message="requires CUDA">tests/test_a.py:3: requires CUDA</skipped>'
WHOLE_FILE_SKIPPED = '<skipped message="collection skipped">(\'tests/test_a.py\', 1, \'Skipped: no\')</skipped>'
XFAILED = '<skipped type="pytest.xfail" message="known" />'
XFAIL_NOT_RUN = '<skipped type="pytest.xfail" message="[NOTRUN] crashes" />'
A, B = 'tests/test_a.py', 'tests/test_b.py'


class PytestSkipsTests(unittest.TestCase):
    def verdicts(self, files, *cases):
        with tempfile.TemporaryDirectory() as directory:
            report = Path(directory) / 'report.xml'
            report.write_text('<?xml version="1.0" encoding="utf-8"?><testsuites><testsuite name="pytest">' + ''.join(
                f'<testcase classname="x" name="test_{i}" file="{file}" line="1" time="0.000">{mark}</testcase>'
                for i, (file, mark) in enumerate(cases)) + '</testsuite></testsuites>', encoding='utf-8')
            result = []
            for mode in ('ran', 'skipped'):
                code = subprocess.run([sys.executable, '-B', ci_pytest_skips.__file__, mode, str(report), *files],
                                      stdout=subprocess.PIPE, timeout=30).returncode
                self.assertEqual(code, bool(ci_pytest_skips.problems(mode, report, files)))
                result.append(code == 0)
            return tuple(result)

    def test_each_mark_counts_as_run_or_skipped(self):
        for mark, ran in ((RAN, True), (XFAILED, True), (SKIPPED, False), (WHOLE_FILE_SKIPPED, False),
                          (XFAIL_NOT_RUN, False)):
            with self.subTest(mark=mark):
                self.assertEqual(self.verdicts([A], (A, mark)), (ran, not ran))

    def test_every_named_file_is_judged_on_its_own(self):
        for cases, expected in (
                ([(A, RAN), (B, RAN)], (True, False)),
                ([(A, SKIPPED), (B, SKIPPED)], (False, True)),
                ([(A, RAN), (A, SKIPPED), (B, RAN)], (True, False)),
                ([(A, RAN), (B, SKIPPED)], (False, False)),
                # pytest found no test in B, so the report does not mention it.
                ([(A, RAN)], (False, False)),
                ([(A, SKIPPED)], (False, False)),
                ([], (False, False))):
            with self.subTest(cases=cases):
                self.assertEqual(self.verdicts([A, B], *cases), expected)


if __name__ == '__main__':
    unittest.main()
