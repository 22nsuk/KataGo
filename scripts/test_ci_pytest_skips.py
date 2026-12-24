"""Verdicts on reports in the form that pytest 8.3 writes with -o junit_family=xunit1."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import ci_pytest_skips

RAN = '<testcase classname="tests.test_x" name="test_ran" file="{}" line="1" time="0.0" />'
SKIPPED = ('<testcase classname="tests.test_x" name="test_gpu" file="{}" line="2" time="0.0">'
           '<skipped type="pytest.skip" message="requires CUDA">x.py:2: requires CUDA</skipped></testcase>')
XFAILED = ('<testcase classname="tests.test_x" name="test_known" file="{}" line="3" time="0.0">'
           '<skipped type="pytest.xfail" message="" /></testcase>')
WHOLE_FILE = ('<testcase classname="" name="tests.test_z" time="0.0">'
              '<skipped type="pytest.skip" message="collection skipped">no module</skipped></testcase>')


class PytestSkipsTests(unittest.TestCase):
    def verdicts(self, *cases):
        with tempfile.TemporaryDirectory() as directory:
            report = Path(directory) / 'report.xml'
            report.write_text('<?xml version="1.0" encoding="utf-8"?><testsuites><testsuite name="pytest">'
                              + ''.join(cases) + '</testsuite></testsuites>', encoding='utf-8')
            result = []
            for mode in ('ran', 'skipped'):
                code = subprocess.run([sys.executable, '-B', ci_pytest_skips.__file__, mode, str(report)],
                                      stdout=subprocess.PIPE, timeout=30).returncode
                self.assertEqual(code, bool(ci_pytest_skips.problems(mode, report)))
                result.append(code == 0)
            return tuple(result)

    def test_each_file_must_run_something_or_skip_everything(self):
        a, b = 'tests/test_a.py', 'tests/test_b.py'
        for cases, expected in (
                ([RAN.format(a), RAN.format(b)], (True, False)),
                ([SKIPPED.format(a), SKIPPED.format(b)], (False, True)),
                ([RAN.format(a), SKIPPED.format(a)], (True, False)),
                # One file that only skips is not hidden by another that ran.
                ([RAN.format(a), SKIPPED.format(b)], (False, False)),
                ([XFAILED.format(a)], (True, False)),
                ([WHOLE_FILE], (False, True)),
                ([], (False, False))):
            with self.subTest(cases=cases):
                self.assertEqual(self.verdicts(*cases), expected)


if __name__ == '__main__':
    unittest.main()
