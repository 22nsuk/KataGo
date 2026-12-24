#!/usr/bin/env python3
"""Check from a pytest JUnit report that files were not taken for tested when they only skipped.

  ran REPORT      fails if a file in the report skipped every test: running it checked nothing.
  skipped REPORT  fails if any test ran: its file was left out because it only skips here, and no longer does.

What pytest did decides, not the source: a skip condition cannot be judged reliably without running the file.
Needs -o junit_family=xunit1, which records the file of each test.
"""
from collections import defaultdict
import sys
import xml.etree.ElementTree as ElementTree


def problems(mode, report):
    ran = defaultdict(list)
    for case in ElementTree.parse(report).iter('testcase'):
        # An expected failure is recorded as skipped too, but it ran. A file skipped as a whole has only a name.
        skipped = any(mark.get('type') == 'pytest.skip' for mark in case.iter('skipped'))
        ran[case.get('file') or case.get('name')].append(None if skipped else case.get('name'))
    if not ran:
        return ['The report has no tests']
    if mode == 'ran':
        return [f'{file} skipped every test' for file, names in ran.items() if not any(names)]
    return [f'{file} ran {name}' for file, names in ran.items() for name in names if name]


def main():
    if len(sys.argv) != 3 or sys.argv[1] not in ('ran', 'skipped'):
        sys.exit(__doc__)
    found = problems(*sys.argv[1:])
    for problem in found:
        print(f'::error::{problem}. Move the file between the run list and NOT_RUN (docs/KG_CI.md).')
    return bool(found)


if __name__ == '__main__':
    sys.exit(main())
