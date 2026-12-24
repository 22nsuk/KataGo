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

SCOPE = ('native', 'onnx', 'cuda', 'board')


def completed(selected=True):
    return {
        'plan': {'result': 'success', 'outputs': dict.fromkeys(SCOPE, str(selected).lower())},
        **{job: {'result': 'success' if selected else 'skipped',
                 'outputs': {'validation': 'passed'} if job == 'onnx' and selected else {}}
           for job in ci_gate.SELECTED_BY},
    }


class GateTests(unittest.TestCase):
    def test_message_says_whether_onnx_was_validated(self):
        self.assertIn('inference on the CPU provider only', ci_gate.validate(completed()))
        self.assertIn('no ONNX validation was performed', ci_gate.validate(completed(False)))

    def test_successful_wrapper_requires_exact_validation_state(self):
        # A reusable workflow with skipped children may succeed; that is not evidence
        # that any test ran. The old suspension report is no longer accepted either.
        for outputs in (None, {}, [], '', {'validation': ''}, {'validation': True},
                        {'validation': 'suspended'}, {'validation': 'validated'},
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
        with self.assertRaisesRegex(ValueError, 'policy tests or scope selection did not succeed'):
            ci_gate.validate(needs)

    def test_only_jobs_whose_scope_output_is_false_may_be_skipped(self):
        for key in SCOPE:
            jobs = [job for job, selected_by in ci_gate.SELECTED_BY.items() if selected_by == key]
            self.assertTrue(jobs, key)
            for job in jobs:
                with self.subTest(key=key, job=job):
                    needs = completed()
                    needs['plan']['outputs'][key] = 'false'
                    for skipped in jobs:
                        needs[skipped]['result'] = 'skipped'
                    ci_gate.validate(needs)
                    for result in ('failure', 'cancelled'):
                        needs[job]['result'] = result
                        with self.assertRaises(ValueError):
                            ci_gate.validate(needs)

    def test_general_builds_follow_the_native_selection(self):
        # Docs-only change sets skip the general builds; any other change set needs them.
        needs = completed()
        needs['general']['result'] = 'skipped'
        with self.assertRaisesRegex(ValueError, 'general must succeed'):
            ci_gate.validate(needs)
        self.assertEqual(ci_gate.SELECTED_BY['general'], 'native')

    def test_macos_results_are_not_a_gate_input(self):
        # macOS runs apart from CI: ci-required would wait for a runner GitHub may never assign.
        self.assertFalse(any('macos' in job for job in ci_gate.SELECTED_BY))
        for result in ('success', 'failure', 'cancelled'):
            with self.subTest(result=result):
                needs = completed()
                needs['macos'] = {'result': result, 'outputs': {}}
                with self.assertRaisesRegex(ValueError, 'unexpected'):
                    ci_gate.validate(needs)

    def test_missing_or_invalid_scope_outputs_fail_even_when_jobs_succeed(self):
        for key in SCOPE:
            for value in (None, '', True, 'yes'):
                with self.subTest(key=key, value=value):
                    needs = completed()
                    needs['plan']['outputs'][key] = value
                    with self.assertRaises(ValueError):
                        ci_gate.validate(needs)
            needs = completed()
            del needs['plan']['outputs'][key]
            with self.assertRaises(ValueError):
                ci_gate.validate(needs)
        for value in (None, [], ''):
            needs = completed()
            needs['plan']['outputs'] = value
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

    def test_cli_publishes_result_and_macos_note_in_step_summary(self):
        passing = completed()
        blocked = copy.deepcopy(passing)
        blocked['onnx']['outputs'] = {}
        for flags in ([], ['-O']):
            for needs, code, verdict in ((passing, 0, 'DirectML builds were tested'), (blocked, 1, 'validation state')):
                with self.subTest(flags=flags, code=code), tempfile.TemporaryDirectory() as directory:
                    summary = Path(directory) / 'summary.md'
                    result = subprocess.run(
                        [sys.executable, '-B', *flags, str(Path(ci_gate.__file__).resolve())],
                        env={**os.environ, 'CI_NEEDS': json.dumps(needs), 'GITHUB_STEP_SUMMARY': str(summary)},
                        capture_output=True, text=True, timeout=10)
                    self.assertEqual(result.returncode, code, result.stderr)
                    text = summary.read_text(encoding='utf-8')
                    self.assertIn(verdict, text)
                    self.assertIn(ci_gate.MACOS_NOTE, text)
                    self.assertIn(ci_gate.MACOS_NOTE, result.stdout)
                    self.assertEqual('All required CI checks passed' in result.stdout, code == 0)
                    self.assertEqual('::error::' in result.stderr, code == 1)


if __name__ == '__main__':
    unittest.main()
