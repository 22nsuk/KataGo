#!/usr/bin/env python3
"""Validate required CI results and the explicit temporary ONNX suspension."""
import json
import os
from pathlib import Path
import sys


SELECTED_JOBS = ('engine', 'onnx', 'cuda', 'board')


def validate(needs: dict) -> str:
    expected_jobs = {'plan', 'general', *SELECTED_JOBS}
    if not isinstance(needs, dict) or set(needs) != expected_jobs:
        raise ValueError('Missing or unexpected CI job results')
    if any(not isinstance(job, dict) for job in needs.values()):
        raise ValueError('Invalid CI job results')
    if needs['plan'].get('result') != 'success':
        raise ValueError('CI scope selection did not succeed')
    outputs = needs['plan'].get('outputs')
    if not isinstance(outputs, dict) or any(outputs.get(key) not in ('true', 'false')
                                           for key in (*SELECTED_JOBS, 'onnx_required')):
        raise ValueError('CI scope selection is missing or invalid')
    if outputs['onnx_required'] == 'true' and outputs['onnx'] != 'true':
        raise ValueError('Required ONNX validation was not selected')
    if needs['general'].get('result') != 'success':
        raise ValueError('General build and policy checks did not succeed')
    for job in SELECTED_JOBS:
        result = needs[job].get('result')
        if result == 'success':
            if job == 'onnx':
                validation = needs[job].get('outputs')
                if not isinstance(validation, dict) or validation.get('validation') != 'suspended':
                    raise ValueError('Missing or unexpected ONNX validation state; job success alone is not validation')
                if outputs['onnx_required'] == 'true':
                    raise ValueError('ONNX is suspended / NOT VALIDATED, but this change set or full run requires ONNX validation')
            continue
        if result == 'skipped' and outputs[job] == 'false':
            continue
        raise ValueError(f'{job} must succeed (selected={outputs[job]}, result={result})')
    if needs['onnx'].get('result') == 'success':
        return 'Non-ONNX CI requirements passed. ONNX is SUSPENDED / NOT VALIDATED under the temporary CI policy.'
    return 'All required CI checks passed. ONNX was not selected; no ONNX validation was performed.'


def main() -> int:
    try:
        message = validate(json.loads(os.environ['CI_NEEDS']))
        code = 0
    except (KeyError, ValueError) as error:
        message = f'CI requirements failed: {error}'
        code = 1
    print(message)
    if code:
        print(f'::error::{message}', file=sys.stderr)
    elif 'SUSPENDED' in message:
        print(f'::warning::{message}')
    if os.environ.get('GITHUB_STEP_SUMMARY'):
        with Path(os.environ['GITHUB_STEP_SUMMARY']).open('a', encoding='utf-8') as summary:
            summary.write(f'## CI validation\n\n{message}\n')
    return code


if __name__ == '__main__':
    sys.exit(main())
