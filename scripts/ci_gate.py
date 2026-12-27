#!/usr/bin/env python3
"""Decide ci-required from the results of the jobs it needs.

macOS builds are not among them: GitHub often assigns no macOS runner, so build-macos.yml checks
master every four hours apart from CI, and a release confirms its result (docs/KG_CI.md).
The ONNX workflow must also output `validation=passed`: it does so only after every selected
build succeeded, while a reusable workflow whose jobs were all skipped still reports success.
"""
import json
import os
from pathlib import Path
import sys


# Each required job, and the plan output that selects it.
SELECTED_BY = {'general': 'native', 'engine': 'native', 'onnx': 'onnx', 'cuda': 'cuda', 'board': 'board'}
MACOS_NOTE = ('macOS builds are not part of CI. A separate workflow checks master every four hours, '
              'and a release confirms its result (docs/KG_CI.md).')


def validate(needs: dict) -> str:
    if not isinstance(needs, dict) or set(needs) != {'plan', *SELECTED_BY}:
        raise ValueError('Missing or unexpected CI job results')
    if any(not isinstance(job, dict) for job in needs.values()):
        raise ValueError('Invalid CI job results')
    if needs['plan'].get('result') != 'success':
        raise ValueError('CI policy tests or scope selection did not succeed')
    outputs = needs['plan'].get('outputs')
    if not isinstance(outputs, dict) or any(outputs.get(key) not in ('true', 'false')
                                           for key in set(SELECTED_BY.values())):
        raise ValueError('CI scope selection is missing or invalid')
    for job, key in SELECTED_BY.items():
        result = needs[job].get('result')
        if result == 'success' or (result == 'skipped' and outputs[key] == 'false'):
            continue
        raise ValueError(f'{job} must succeed (selected={outputs[key]}, result={result})')
    if needs['onnx']['result'] == 'skipped':
        return 'All required CI checks passed. ONNX was not selected; no ONNX validation was performed.'
    report = needs['onnx'].get('outputs')
    if not isinstance(report, dict) or report.get('validation') != 'passed':
        raise ValueError('Missing or unexpected ONNX validation state; job success alone is not validation')
    return ('All required CI checks passed. ONNX: CPU (Linux, Windows) and DirectML builds were tested, '
            'with inference on the CPU provider only.')


def main() -> int:
    try:
        message = validate(json.loads(os.environ['CI_NEEDS']))
        code = 0
    except (KeyError, ValueError) as error:
        message = f'CI requirements failed: {error}'
        code = 1
    print(message)
    print(MACOS_NOTE)
    if code:
        print(f'::error::{message}', file=sys.stderr)
    if os.environ.get('GITHUB_STEP_SUMMARY'):
        with Path(os.environ['GITHUB_STEP_SUMMARY']).open('a', encoding='utf-8') as summary:
            summary.write(f'## CI validation\n\n{message}\n\n{MACOS_NOTE}\n')
    return code


if __name__ == '__main__':
    sys.exit(main())
