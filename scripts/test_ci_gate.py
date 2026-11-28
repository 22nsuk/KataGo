"""Required-check regressions using GitHub's actual needs/result/output shape."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import ci_gate


def completed(selected=True):
    jobs = ('engine', 'onnx', 'cuda', 'board')
    return {
        'plan': {'result': 'success', 'outputs': {
            **dict.fromkeys(jobs, str(selected).lower()), 'onnx_required': 'false'}},
        'general': {'result': 'success', 'outputs': {}},
        **{job: {'result': 'success' if selected else 'skipped',
                 'outputs': {'validation': 'suspended'} if job == 'onnx' and selected else {}}
           for job in jobs},
    }


class GateTests(unittest.TestCase):
    def test_explicit_suspension_and_documentation_only_skips_report_missing_validation(self):
        self.assertIn('SUSPENDED / NOT VALIDATED', ci_gate.validate(completed()))
        self.assertIn('not selected', ci_gate.validate(completed(False)))

    def test_onnx_required_changes_or_full_manual_runs_cannot_use_suspension_exception(self):
        needs = completed()
        needs['plan']['outputs']['onnx_required'] = 'true'
        with self.assertRaisesRegex(ValueError, 'requires ONNX validation'):
            ci_gate.validate(needs)

    def test_required_onnx_cannot_be_deselected(self):
        needs = completed(False)
        needs['plan']['outputs']['onnx_required'] = 'true'
        with self.assertRaisesRegex(ValueError, 'was not selected'):
            ci_gate.validate(needs)

    def test_successful_wrapper_requires_exact_suspension_state(self):
        # A reusable workflow with skipped children may succeed; that is not evidence
        # of either test execution or our explicitly permitted suspension policy.
        for outputs in (None, {}, [], '', {'validation': ''}, {'validation': True},
                        {'validation': 'passed'}, {'validation': 'validated'},
                        {'validation': 'skipped'}, {'validation': 'unknown'}):
            with self.subTest(outputs=outputs):
                needs = completed()
                needs['onnx']['outputs'] = outputs
                with self.assertRaisesRegex(ValueError, 'validation state'):
                    ci_gate.validate(needs)

    def test_each_required_job_failure_cancellation_or_skip_fails(self):
        for job in completed():
            for result in ('failure', 'cancelled', 'skipped', None):
                with self.subTest(job=job, result=result):
                    needs = completed()
                    needs[job]['result'] = result
                    with self.assertRaises(ValueError):
                        ci_gate.validate(needs)

    def test_failed_push_plan_still_fails_when_cuda_is_skipped(self):
        needs = completed()
        needs['plan'] = {'result': 'failure', 'outputs': {}}
        needs['cuda']['result'] = 'skipped'
        with self.assertRaisesRegex(ValueError, 'CI scope selection did not succeed'):
            ci_gate.validate(needs)

    def test_only_explicitly_unselected_jobs_may_be_skipped(self):
        for job in ('engine', 'onnx', 'cuda', 'board'):
            with self.subTest(job=job):
                needs = completed()
                needs['plan']['outputs'][job] = 'false'
                needs[job]['result'] = 'skipped'
                ci_gate.validate(needs)
                for result in ('failure', 'cancelled'):
                    needs[job]['result'] = result
                    with self.assertRaises(ValueError):
                        ci_gate.validate(needs)

    def test_missing_or_invalid_scope_outputs_fail_even_when_jobs_succeed(self):
        for job in ('engine', 'onnx', 'cuda', 'board', 'onnx_required'):
            for value in (None, '', True, 'yes'):
                with self.subTest(job=job, value=value):
                    needs = completed()
                    needs['plan']['outputs'][job] = value
                    with self.assertRaises(ValueError):
                        ci_gate.validate(needs)
        for value in (None, [], ''):
            needs = completed()
            needs['plan']['outputs'] = value
            with self.assertRaises(ValueError):
                ci_gate.validate(needs)

        needs = completed()
        del needs['plan']['outputs']['onnx_required']
        with self.assertRaises(ValueError):
            ci_gate.validate(needs)

    def test_missing_unexpected_and_malformed_results_fail(self):
        for job in completed():
            needs = completed()
            del needs[job]
            with self.assertRaises(ValueError):
                ci_gate.validate(needs)
        invalid = completed()
        invalid['untracked-job'] = {'result': 'failure'}
        for needs in (invalid, [], None, {'plan': 'success'}):
            with self.assertRaises(ValueError):
                ci_gate.validate(needs)

    def test_cli_exit_code_enforces_checks_even_with_optimized_python(self):
        valid = completed(False)
        invalid = copy.deepcopy(valid)
        invalid['plan']['result'] = 'failure'
        env = os.environ.copy()
        env.pop('GITHUB_STEP_SUMMARY', None)
        for flags in ([], ['-O']):
            for needs, code in ((valid, 0), (invalid, 1)):
                with self.subTest(flags=flags, code=code):
                    result = subprocess.run(
                        [sys.executable, '-B', *flags, str(Path(ci_gate.__file__).resolve())],
                        env={**env, 'CI_NEEDS': json.dumps(needs)},
                        capture_output=True, text=True, timeout=10)
                    self.assertEqual(result.returncode, code, result.stderr)
                    self.assertEqual('All required CI checks passed' in result.stdout, code == 0)

    def test_cli_publishes_suspension_and_failure_in_step_summary(self):
        deferred = completed()
        blocked = copy.deepcopy(deferred)
        blocked['plan']['outputs']['onnx_required'] = 'true'
        for flags in ([], ['-O']):
            for needs, code in ((deferred, 0), (blocked, 1)):
                with self.subTest(flags=flags, code=code), tempfile.TemporaryDirectory() as directory:
                    summary = Path(directory) / 'summary.md'
                    result = subprocess.run(
                        [sys.executable, '-B', *flags, str(Path(ci_gate.__file__).resolve())],
                        env={**os.environ, 'CI_NEEDS': json.dumps(needs), 'GITHUB_STEP_SUMMARY': str(summary)},
                        capture_output=True, text=True, timeout=10)
                    self.assertEqual(result.returncode, code, result.stderr)
                    self.assertIn('NOT VALIDATED', summary.read_text(encoding='utf-8'))
                    self.assertNotIn('All selected CI checks passed', result.stdout)
                    self.assertIn('::error::' if code else '::warning::', result.stderr + result.stdout)


if __name__ == '__main__':
    unittest.main()
