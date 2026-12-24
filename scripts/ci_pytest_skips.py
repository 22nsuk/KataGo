#!/usr/bin/env python3
"""Check from a pytest JUnit report that files were not taken for tested when they only skipped.

  ran REPORT FILE...      fails if no test of a file ran: it has none, or it skipped them all.
  skipped REPORT FILE...  fails if a test of a file ran, or it has none: it was left out because it only skips here.

What pytest did decides, not the source: a skip condition cannot be judged reliably without running the file.
Needs -o junit_family=xunit1, which records the file of each test.
"""
from collections import defaultdict
import sys
import xml.etree.ElementTree as ElementTree


def ran(case):
    """Whether pytest ran the test. It records an expected failure as skipped too, whether it ran the test or not."""
    return all(mark.get('type') == 'pytest.xfail' and not mark.get('message', '').startswith('[NOTRUN]')
               for mark in case.iter('skipped'))


def problems(mode, report, files):
    cases = defaultdict(list)
    for case in ElementTree.parse(report).iter('testcase'):
        cases[case.get('file')].append(case)
    if mode == 'ran':
        return [f'{file}: no test ran' for file in files if not any(map(ran, cases[file]))]
    return ([f'{file}: no test found' for file in files if not cases[file]]
            + [f'{file}: {case.get("name")} ran' for file in files for case in cases[file] if ran(case)])


def main():
    if len(sys.argv) < 4 or sys.argv[1] not in ('ran', 'skipped'):
        sys.exit(__doc__)
    found = problems(sys.argv[1], sys.argv[2], sys.argv[3:])
    for problem in found:
        print(f'::error::{problem}. Is the file on the right list? See python/tests in docs/KG_CI.md.')
    return bool(found)


if __name__ == '__main__':
    sys.exit(main())
