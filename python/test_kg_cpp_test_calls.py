"""The fork's own C++ test runners must stay called from upstream's test code.

The fork keeps its C++ tests in cpp/tests/testkg*.cpp, each file defining Tests::runKg* runners, so that upstream's
files (cpp/command/runtests.cpp, cpp/tests/testconfig.cpp) carry only one call line per runner. These tests print
nothing when they pass, so no output comparison notices when they stop running: a call line lost while merging
upstream would turn them off silently. This test checks that each runner is called from another file, on a line where
the call is not commented out.
"""

import re
import unittest
from pathlib import Path

CPP = Path(__file__).resolve().parent.parent / 'cpp'
RUNNER = re.compile(r'^void\s+Tests::(runKg\w*)\s*\(', re.MULTILINE)
# The runners that existed when this test was written, so that a change in how they are defined cannot leave the
# test checking nothing.
KNOWN = {'runKgNNLessSearchTests', 'runKgBackendPolicyTests', 'runKgConfigTests'}


def runners() -> dict[str, Path]:
    """Each Tests::runKg* runner defined in cpp/tests/testkg*.cpp, with its file."""
    found = {}
    for path in sorted((CPP / 'tests').glob('testkg*.cpp')):
        for name in RUNNER.findall(path.read_text(encoding='utf-8')):
            found[name] = path
    return found


def call_lines(text: str, name: str) -> list[int]:
    """Line numbers of calls to name, leaving out calls with // before them on their line."""
    call = re.compile(rf'\b{re.escape(name)}\s*\(')
    lines = []
    for number, line in enumerate(text.splitlines(), 1):
        match = call.search(line)
        if match and '//' not in line[:match.start()]:
            lines.append(number)
    return lines


def callers(name: str, definition: Path) -> list[str]:
    """file:line of each call to name in the C++ sources outside the file that defines it."""
    found = []
    for path in sorted(CPP.rglob('*.cpp')):
        if path == definition or 'external' in path.relative_to(CPP).parts:
            continue
        text = path.read_text(encoding='utf-8', errors='replace')
        if name not in text:
            continue
        found += [f'{path.relative_to(CPP).as_posix()}:{n}' for n in call_lines(text, name)]
    return found


class ForkTestCallsTest(unittest.TestCase):
    def test_the_known_runners_are_found(self):
        self.assertLessEqual(KNOWN, set(runners()))

    def test_every_runner_is_called(self):
        for name, definition in runners().items():
            with self.subTest(runner=name):
                self.assertTrue(callers(name, definition),
                                f'Tests::{name} ({definition.relative_to(CPP).as_posix()}) is not called from any '
                                'other C++ file; its tests no longer run')

    def test_a_commented_out_call_does_not_count(self):
        text = ('  Tests::runKgExample();\n'
                '  //Tests::runKgExample();\n'
                '  foo(); // Tests::runKgExample();\n'
                '  Tests::runKgExampleOther();\n'
                '  runKgExample (dataPath);\n')
        self.assertEqual(call_lines(text, 'runKgExample'), [1, 5])


if __name__ == '__main__':
    unittest.main()
