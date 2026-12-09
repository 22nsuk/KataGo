#!/usr/bin/env python3
"""Checks for python/kg_local_tests.py. None needs a katago build: the end-to-end checks run a fake one."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kg_local_tests as lt  # noqa: E402

RUNNER = Path(__file__).resolve().parent / 'kg_local_tests.py'
NOT_DOWNLOADED = lambda path: not path.startswith('models/')  # noqa: E731

# What the scripts of this revision make. When upstream changes a script, these fail: read the changed lines, check
# that the runner reads them right (python3 python/kg_local_tests.py list --backend eigen|cuda), then update them.
SEARCH_UNITS = [
    'runSearchTests-iNCHW-cNCHW', 'runSearchTests-iNHWC-cNCHW', 'runSearchTests-iNHWC-cNHWC', 'runSearchTests-s1',
    'runSearchTests-r4-iNCHW-cNCHW', 'runSearchTests-r4-iNHWC-cNCHW', 'runSearchTests-r4-iNHWC-cNHWC',
    'runSearchTests-r4-s1', 'runSearchTestsV3-g2-iNCHW-cNCHW', 'runSearchTestsV3-g2-iNHWC-cNCHW',
    'runSearchTestsV3-g2-iNHWC-cNHWC', 'runSearchTestsV3-g2-s1', 'runSearchTestsV3-g2-s5', 'runNNOnTinyBoardTest',
    'runSelfplayInitTests', 'runSekiTrainWriteTests', 'runNNSymmetriesTest', 'runSelfplayInitStatTests',
    'runSearchTestsV8', 'runSearchTestsV8Bin', 'runSearchTestsV9', 'runNNBatchingTest', 'runNNBatchingTestiNHWC',
    'runNNBatchingTestNHWC', 'runNNCanaryTests', 'runTinyNNTests']
FP16_UNITS = [
    'runSearchTestsFP16-iNHWC-cNCHW', 'runSearchTestsFP16-iNHWC-cNHWC', 'runSearchTestsFP16-s1',
    'runSearchTestsFP16-r4-iNHWC-cNCHW', 'runSearchTestsFP16-r4-iNHWC-cNHWC', 'runSearchTestsFP16-r4-s1',
    'runSearchTestsV3FP16-g2-iNHWC-cNCHW', 'runSearchTestsV3FP16-g2-iNHWC-cNHWC', 'runSearchTestsV3FP16-g2-s1',
    'runNNSymmetriesTestFP16', 'runNNBatchingTestFP16', 'runSearchTestsV8FP16']
CORE_UNITS = ['runtests', 'runcmdtests', 'runnnreferencetest', 'runOutputTests']
NEED_DOWNLOADS = {'runNNOnTinyBoardTestB28', 'runNNBatchingTestNHWCB28', 'runSearchTestsV9B40',
                  'runSearchTestsV9B18NBT'}
EIGEN_SUBSTITUTED = {'runSearchTests-iNCHW-cNCHW', 'runSearchTests-r4-iNCHW-cNCHW', 'runSearchTestsV3-g2-iNCHW-cNCHW',
                     'runSearchTestsV3-g2-s5', 'runNNOnTinyBoardTest', 'runNNSymmetriesTest', 'runSearchTestsV8',
                     'runSearchTestsV8Bin', 'runSearchTestsV9', 'runNNBatchingTest'}
CMDTESTS_LEFT_OUT = ['runcmdtests.sh:43', 'runcmdtests.sh:45', 'runcmdtests.sh:47', 'runcmdtests.sh:49',
                     'runcmdtests.sh:83']


class RepositoryScriptsTest(unittest.TestCase):
    """The units of this revision's scripts, without the models that are downloaded rather than committed."""

    def units(self, backend: str) -> dict[str, lt.Unit]:
        units, downloads = lt.parse_units(lt.CPP_DIR, backend, NOT_DOWNLOADED)
        self.assertEqual(len(downloads), 5)
        return {u.id: u for u in units}

    def test_cuda_units(self):
        units = self.units('cuda')
        self.assertEqual([i for i, u in units.items() if not u.skip], CORE_UNITS + SEARCH_UNITS + FP16_UNITS)
        self.assertEqual({i for i, u in units.items() if u.skip.startswith('needs models/')},
                         NEED_DOWNLOADS | {'runSearchTestsV9B18NBTFP16'})
        self.assertFalse(any(u.substituted for u in units.values()))

    def test_eigen_units(self):
        units = self.units('eigen')
        self.assertEqual([i for i, u in units.items() if not u.skip], CORE_UNITS + SEARCH_UNITS)
        self.assertEqual({i for i, u in units.items() if u.skip == 'Eigen has no FP16'},
                         set(FP16_UNITS) | {'runSearchTestsV9B18NBTFP16'})
        self.assertEqual({i for i, u in units.items() if u.skip.startswith('needs models/')}, NEED_DOWNLOADS)
        self.assertEqual({i for i, u in units.items() if u.substituted and not u.skip}, EIGEN_SUBSTITUTED)
        for unit_id in EIGEN_SUBSTITUTED:
            for command in units[unit_id].commands:
                self.assertNotIn(' false false ', command.split('|')[0], unit_id)

    def test_limited_lines_all_repeat_other_units(self):
        units = self.units('cuda')
        self.assertFalse([u for u in units.values() if u.bundle == 'limited'])
        repeats = sorted(d for u in units.values() for d in u.duplicates)
        self.assertEqual(len(repeats), 11)
        self.assertTrue(all(d.startswith('runsearchtestslimited.sh:') for d in repeats))

    def test_canary_lines_stay_one_unit(self):
        canary = self.units('cuda')['runNNCanaryTests']
        self.assertEqual(canary.sources, ['runsearchtests.sh:58', 'runsearchtests.sh:59', 'runsearchtests.sh:60'])
        self.assertEqual([c.count('tee -a') for c in canary.commands], [0, 1, 1])

    def test_cmdtests_leaves_out_only_the_lines_with_downloaded_models(self):
        unit = self.units('cuda')['runcmdtests']
        self.assertEqual(unit.left_out, CMDTESTS_LEFT_OUT)
        name, text = unit.script
        original = lt.read_script(lt.CPP_DIR, 'runcmdtests.sh')
        self.assertEqual(text.split('\n'), [line for number, line in enumerate(original, 1)
                                            if f'runcmdtests.sh:{number}' not in CMDTESTS_LEFT_OUT])
        self.assertEqual(unit.commands, [f'bash {lt.shebang_flags(original, "runcmdtests.sh")} {name}'])
        self.assertEqual(unit.results, 'committed')
        self.assertEqual(unit.outputs, [])
        # Every current downloaded-model line has two redirected streams and a logFile.
        expected = sorted(f'tests/results/{stem}.{ext}'
                          for stem in ('gtp/genmoveanalyze', 'gtp/searchcancellable', 'gtp/humansl', 'gtp/humansl2',
                                       'analysis/humansl_sidetomove') for ext in ('stdout', 'stderr'))
        expected += sorted(f'tests/results/{stem}.log'
                           for stem in ('gtp/genmoveanalyze', 'gtp/searchcancellable', 'gtp/humansl', 'gtp/humansl2',
                                        'analysis/humansl_sidetomove.txt'))
        self.assertEqual(unit.model_skipped_outputs, sorted(expected))
        with_models = lt.cmdtests_unit(lt.CPP_DIR, lambda path: True)
        self.assertEqual(with_models.outputs, sorted(expected))
        self.assertEqual(with_models.model_skipped_outputs, [])

    def test_runoutputtests_is_a_core_unit_that_writes_the_book_pages(self):
        unit = self.units('eigen')['runOutputTests']
        self.assertEqual(unit.bundle, 'core')
        self.assertEqual(unit.outputs, ['tests/results/runOutputTests.txt', 'tests/results/bookhtml/'])
        self.assertEqual(unit.results, 'empty')
        self.assertEqual(unit.collected, ('.sgf', '.SGF', '.cfg'))
        self.assertEqual(unit.stderr_key, 'runOutputTests:stderr')
        self.assertTrue(unit.sources[0].startswith('runoutputtests.sh:'))

    def test_every_unit_has_an_id_of_its_own(self):
        for backend in ('eigen', 'cuda'):
            ids = [u.id for u in lt.parse_units(lt.CPP_DIR, backend, NOT_DOWNLOADED)[0]]
            self.assertEqual(len(ids), len(set(ids)))


class Tree:
    def __init__(self, files: dict[str, str]):
        self.dir = tempfile.TemporaryDirectory()
        self.cpp = Path(self.dir.name) / 'cpp'
        for name, text in files.items():
            self.write(name, text)

    def write(self, name: str, text: str) -> Path:
        path = self.cpp / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(text).lstrip('\n'), encoding='utf-8')
        return path


CORE_SCRIPTS = {
    'runcmdtests.sh': '#!/bin/bash -eux\n./katago runtests\n',
    'runnnreferencetest.sh': '#!/bin/bash -eu\n./katago version\n',
    'runoutputtests.sh': '#!/bin/bash -eux\n./katago runoutputtests | tee tests/results/runOutputTests.txt\n',
}


def search_tree(search: str, fp16: str = '#!/bin/bash -eux\n', limited: str = '#!/bin/bash -eux\n') -> Tree:
    return Tree(dict(CORE_SCRIPTS, **{'runsearchtests.sh': search, 'runsearchtestsfp16.sh': fp16,
                                      'runsearchtestslimited.sh': limited}))


class ParserTest(unittest.TestCase):
    def parse(self, tree: Tree, backend: str = 'cuda') -> dict[str, lt.Unit]:
        self.addCleanup(tree.dir.cleanup)
        return {u.id: u for u in lt.parse_units(tree.cpp, backend, NOT_DOWNLOADED)[0]}

    def test_a_line_the_runner_cannot_read_fails_with_its_place(self):
        tree = search_tree('#!/bin/bash -eux\n./katago runtinynntests tests/scratch 1.0 > tests/results/x.txt\n')
        with self.assertRaisesRegex(lt.ScriptError, r'runsearchtests\.sh:2: cannot read'):
            self.parse(tree)

    def test_an_unknown_line_in_a_download_block_fails(self):
        tree = search_tree('#!/bin/bash -eux\n(\n    mkdir -p models\n    rm -rf tests\n)\n')
        with self.assertRaisesRegex(lt.ScriptError, r'runsearchtests\.sh:4: .*download block'):
            self.parse(tree)

    def test_tee_a_joins_the_unit_that_wrote_the_file(self):
        units = self.parse(search_tree("""
            #!/bin/bash -eux
            mkdir -p tests/scratch
            ./katago runnnevalcanarytests -symmetry 0 | grep -v 'x' | tee tests/results/c.txt
            ./katago runnnevalcanarytests -symmetry 3 | grep -v 'x' | tee -a tests/results/c.txt
            """))
        self.assertEqual(units['c'].sources, ['runsearchtests.sh:3', 'runsearchtests.sh:4'])
        self.assertEqual(units['c'].commands[0], 'mkdir -p tests/scratch')
        self.assertEqual(len(units['c'].commands), 3)
        self.assertEqual(units['c'].stderr_key, 'search-stderr:c')

    def test_tee_a_onto_a_file_nothing_wrote_fails(self):
        tree = search_tree('#!/bin/bash -eux\n./katago runtinynntests a 1.0 | tee -a tests/results/c.txt\n')
        with self.assertRaisesRegex(lt.ScriptError, 'no earlier line'):
            self.parse(tree)

    def test_eigen_substitutes_nchw_inputs_and_skips_fp16(self):
        tree = search_tree("""
            #!/bin/bash -eux
            ./katago runsearchtests tests/models/m.bin.gz false false 0 false | tee tests/results/a.txt
            ./katago runsearchtestsv8 tests/models/m.bin.gz true false false | tee tests/results/b.txt
            ./katago runsearchtestsv8 tests/models/m.bin.gz true true true | tee tests/results/c.txt
            """)
        eigen = self.parse(tree, 'eigen')
        self.assertTrue(eigen['a'].substituted)
        self.assertEqual(eigen['a'].commands,
                         ['./katago runsearchtests tests/models/m.bin.gz true true 0 false | tee tests/results/a.txt'])
        self.assertFalse(eigen['b'].substituted)
        self.assertEqual(eigen['c'].skip, 'Eigen has no FP16')
        cuda = self.parse(tree, 'cuda')
        self.assertFalse(any(u.substituted or u.skip for u in cuda.values()))
        self.assertIn('false false 0 false', cuda['a'].commands[0])

    def test_nn_arguments_must_have_their_shape(self):
        tree = search_tree('#!/bin/bash -eux\n./katago runsearchtestsv8 tests/models/m.bin.gz true false '
                           '| tee tests/results/a.txt\n')
        with self.assertRaisesRegex(lt.ScriptError, 'takes MODEL inputsNHWC'):
            self.parse(tree, 'eigen')

    def test_an_unknown_nn_subcommand_fails(self):
        tree = search_tree('#!/bin/bash -eux\n./katago runsearchtestsv10 tests/models/m.bin.gz false false false '
                           '| tee tests/results/a.txt\n')
        with self.assertRaisesRegex(lt.ScriptError, 'NN_ARGS'):
            self.parse(tree, 'cuda')

    def test_repeated_lines_run_once(self):
        line = './katago runsearchtestsv8 tests/models/m.bin.gz true true false | tee tests/results/a.txt\n'
        units = self.parse(search_tree('#!/bin/bash -eux\n' + line, limited='#!/bin/bash -eux\n\n' + line))
        self.assertEqual(units['a'].duplicates, ['runsearchtestslimited.sh:3'])
        self.assertEqual(units['a'].bundle, 'search')

    def test_a_partial_repeat_fails(self):
        first = "./katago runnnevalcanarytests -symmetry 0 | tee tests/results/c.txt\n"
        second = "./katago runnnevalcanarytests -symmetry 3 | tee -a tests/results/c.txt\n"
        tree = search_tree('#!/bin/bash -eux\n' + first + second, limited='#!/bin/bash -eux\n' + first)
        with self.assertRaisesRegex(lt.ScriptError, 'repeats only part'):
            self.parse(tree)

    def test_two_units_writing_one_file_fail(self):
        tree = search_tree('#!/bin/bash -eux\n'
                           './katago runsearchtestsv8 tests/models/m.bin.gz true true false | tee tests/results/a.txt\n'
                           './katago runsearchtestsv9 tests/models/m.bin.gz true true false | tee tests/results/a.txt\n')
        with self.assertRaisesRegex(lt.ScriptError, 'as unit a'):
            self.parse(tree)

    def test_missing_models_skip_the_unit(self):
        units = self.parse(search_tree('#!/bin/bash -eux\n./katago runsearchtestsv9 models/big.bin.gz false false '
                                       'false | tee tests/results/a.txt\n'))
        self.assertEqual(units['a'].skip, 'needs models/big.bin.gz')

    def test_cmdtests_lines_with_missing_models_are_left_out_whole(self):
        tree = Tree(dict(CORE_SCRIPTS, **{n: '#!/bin/bash -eux\n' for n, _, _ in lt.LINE_SCRIPTS}))
        self.addCleanup(tree.dir.cleanup)
        tree.write('runcmdtests.sh', '#!/bin/bash -eux\n./katago gtp -model tests/models/m.bin.gz\n'
                                     './katago gtp -model models/big.bin.gz\n')
        unit = lt.cmdtests_unit(tree.cpp, NOT_DOWNLOADED)
        self.assertEqual(unit.left_out, ['runcmdtests.sh:3'])
        self.assertEqual(unit.script[1], '#!/bin/bash -eux\n./katago gtp -model tests/models/m.bin.gz\n')
        self.assertEqual(lt.cmdtests_unit(tree.cpp, lambda path: True).left_out, [])
        tree.write('runcmdtests.sh', '#!/bin/bash -eux\n./katago gtp \\\n  -model models/big.bin.gz\n')
        with self.assertRaisesRegex(lt.ScriptError, 'part of a longer command'):
            lt.cmdtests_unit(tree.cpp, NOT_DOWNLOADED)


class ScheduleTest(unittest.TestCase):
    def build(self, backend: str, ids: list[str], side: str = '') -> lt.Build:
        units = [lt.Unit(i, 'search', [], []) for i in ids]
        return lt.Build(side, Path('/k'), Path('/c'), backend, '', units, [])

    def test_longest_first_from_history_and_new_units_first(self):
        b = self.build('eigen', ['short', 'long', 'new'])
        order = lt.order_jobs([b], {'eigen': {'short': 1.0, 'long': 9.0}})
        self.assertEqual([u.id for _, u in order], ['new', 'long', 'short'])

    def test_without_history_the_first_run_times_order_the_units(self):
        b = self.build('eigen', ['runtests', 'runSearchTestsV8', 'runcmdtests'])
        self.assertEqual([u.id for _, u in lt.order_jobs([b], {})], ['runSearchTestsV8', 'runcmdtests', 'runtests'])

    def test_default_pool_sizes(self):
        eigen, cuda = self.build('eigen', []), self.build('cuda', [])
        self.assertEqual(lt.default_jobs([eigen], 4, cpus=24), 8)
        self.assertEqual(lt.default_jobs([eigen, self.build('eigen', [], 'head'), cuda], 4, cpus=24), 12)
        self.assertEqual(lt.default_jobs([eigen, cuda], 4, cpus=6), 2)
        self.assertEqual(lt.default_jobs([eigen], 4, cpus=1), 1)

    def test_backend_names(self):
        self.assertEqual(lt.backend_of('KataGo v1.18.2\nUsing Eigen(CPU) backend\n'), 'eigen')
        self.assertEqual(lt.backend_of('Using CUDA backend\nCompiled with CUDA version 12.0\n'), 'cuda')
        with self.assertRaises(lt.ScriptError):
            lt.backend_of('KataGo v1.18.2\n')


class SourceTreeStateTest(unittest.TestCase):
    """The run compares each source tree's state before and after it, file by file. Every file gets the time of the
    snapshot here, so a write lands in the clock tick of the snapshot or before it whatever the file system's clock."""
    WHEN = 1_700_000_000_000_000_000

    def setUp(self):
        self.tree = Tree({'configs/a.cfg': 'a\n', 'configs/b.cfg': 'b\n', 'tmp/t.txt': 't\n', 'out/run/x.txt': 'x\n'})
        self.addCleanup(self.tree.dir.cleanup)
        self.skip = [self.tree.cpp / 'tmp', self.tree.cpp / 'out']
        for path in self.tree.cpp.rglob('*'):
            self.set_time(path)
        self.before = lt.tree_state(self.tree.cpp, self.skip)

    def set_time(self, path: Path, ns: int = WHEN) -> Path:
        os.utime(path, ns=(ns, ns))
        return path

    def changed(self) -> list[str]:
        return lt.changed_between(self.before, lt.tree_state(self.tree.cpp, self.skip))

    def test_the_folders_skipped_are_not_reported(self):
        self.assertEqual(sorted(self.before), ['configs/a.cfg', 'configs/b.cfg'])
        self.tree.write('tmp/new.txt', 'n\n')
        (self.tree.cpp / 'out/run/x.txt').unlink()
        self.assertEqual(self.changed(), [])

    def test_a_new_file_with_the_time_of_the_snapshot_is_reported(self):
        self.set_time(self.tree.write('configs/new.cfg', 'n\n'))
        self.assertEqual(self.changed(), ['configs/new.cfg'])

    def test_a_new_file_with_an_older_time_is_reported(self):
        # What cp -p, tar, rsync -a and touch -r write.
        self.set_time(self.tree.write('configs/new.cfg', 'n\n'), self.WHEN - 10**9)
        self.assertEqual(self.changed(), ['configs/new.cfg'])

    def test_a_deleted_file_is_reported(self):
        (self.tree.cpp / 'configs/b.cfg').unlink()
        self.assertEqual(self.changed(), ['configs/b.cfg'])

    def test_a_later_write_is_reported(self):
        self.set_time(self.tree.write('configs/a.cfg', 'a\n'), self.WHEN + 1)
        self.assertEqual(self.changed(), ['configs/a.cfg'])

    @unittest.skipIf(sys.platform == 'win32', 'st_ctime is the creation time on Windows')
    def test_a_rewrite_of_the_same_size_with_the_time_put_back_is_reported(self):
        # utime cannot set the status change time; write until the clock has moved past the snapshot's tick.
        path = self.tree.cpp / 'configs/a.cfg'
        ctime = path.stat().st_ctime_ns
        deadline = time.monotonic() + 5
        while path.stat().st_ctime_ns == ctime and time.monotonic() < deadline:
            time.sleep(0.01)
            self.set_time(self.tree.write('configs/a.cfg', 'A\n'))
        self.assertEqual(path.stat().st_mtime_ns, self.WHEN)
        self.assertEqual(self.changed(), ['configs/a.cfg'])


FAKE_KATAGO = r"""#!/bin/bash
# A katago that prints its arguments. VARIANT changes one output; TOUCH writes into the source tree through the
# work folder's links, TOUCH_OLD the same with the time of 2000 as a copy keeping its time would, REMOVE deletes from
# it; COLLIDE makes runtests write a file runoutputtests writes.
case "$1" in
  version) echo "KataGo fake"; echo "Using @BACKEND@ backend" ;;
  runtests)
    [ -n "${TOUCH:-}" ] && touch configs/touched.cfg
    [ -n "${TOUCH_OLD:-}" ] && touch -d @946684800 configs/touched.cfg
    [ -n "${REMOVE:-}" ] && rm configs/gtp_example.cfg
    [ -n "${COLLIDE:-}" ] && echo x > tests/results/runOutputTests.txt
    echo "tests passed" ;;
  runoutputtests) mkdir -p tests/results/bookhtml; echo page > tests/results/bookhtml/a.html; echo "outputs" ;;
  gtp) cat > /dev/null; echo "= $*" ;;
  testgpuerror)
    # Server threads log their start in whatever order they start; here the head's work folders flip it.
    case "$PWD" in
      */head/*) echo ": backend thread 1: Model version 11"; echo ": backend thread 0: Model version 11" ;;
      *) echo ": backend thread 0: Model version 11"; echo ": backend thread 1: Model version 11" ;;
    esac
    echo "closest margin 1" ;;
  runsearchtestsv8|runsearchtestsv9) echo "@VARIANT@$*"; echo "searched" >&2 ;;
  runnnevalcanarytests) echo "$*" ;;
  *) echo "unknown $1" >&2; exit 3 ;;
esac
"""

FAKE_RULES = {
    'schema': 'kg-expected-output-rules/v1',
    'modes': {'vs-committed': '', 'base-vs-head': ''},
    'actions': {a: '' for a in ('ignore-file', 'skip-vs-committed', 'skip-if-missing-models', 'drop-lines', 'mask',
                                'numeric-tolerance')},
    'rules': [
        {'id': 'models', 'kind': 'k', 'modes': ['vs-committed', 'base-vs-head'], 'action': 'skip-if-missing-models',
         'files': ['tests/results/gtp/big.stdout', 'tests/results/gtp/big.stderr', 'tests/results/runSearchTestsV9B40.txt'],
         'reason': 'r', 'evidence': 'e'},
        {'id': 'gpu', 'kind': 'k', 'modes': ['vs-committed'], 'action': 'skip-vs-committed',
         'files': ['tests/results/runSearchTestsV8.txt'], 'reason': 'r', 'evidence': 'e'},
        {'id': 'order', 'kind': 'k', 'modes': ['base-vs-head'], 'action': 'drop-lines', 'line_regex': 'backend thread',
         'files': ['tmp/nnreference_results/*.log'], 'reason': 'r', 'evidence': 'e'},
    ],
}


@unittest.skipIf(sys.platform == 'win32', 'work folders use symbolic links and bash')
class EndToEndTest(unittest.TestCase):
    """The whole runner on a small tree with a fake katago."""

    def setUp(self):
        # Match the real runcmdtests.sh flags: Bash xtrace orders pipeline commands nondeterministically,
        # so comparing the fixture's shell stderr with -x enabled can fail even for identical builds.
        self.tree = Tree({
            'runcmdtests.sh': """
                #!/bin/bash -eu
                mkdir -p tests/results/gtp
                rm -f tests/results/gtp/*
                echo 'genmove b' | ./katago gtp -model tests/models/small.bin.gz 1> tests/results/gtp/basic.stdout 2> tests/results/gtp/basic.stderr
                echo 'genmove b' | ./katago gtp -model models/big.bin.gz 1> tests/results/gtp/big.stdout 2> tests/results/gtp/big.stderr
                """,
            'runnnreferencetest.sh': """
                #!/bin/bash -eu
                mkdir -p tmp/nnreference_results
                ./katago testgpuerror > tmp/nnreference_results/m.log
                grep margin tmp/nnreference_results/m.log
                """,
            'runoutputtests.sh': """
                #!/bin/bash -eux
                set -o pipefail
                {
                ./katago runoutputtests | tee tests/results/runOutputTests.txt

                exit 0
                }
                """,
            'runsearchtests.sh': """
                #!/bin/bash -eux
                set -o pipefail
                {
                (
                    mkdir -p models
                    cd models/
                    wget -nc https://example.invalid/big.bin.gz
                )
                ./katago runsearchtestsv8 tests/models/small.bin.gz false false false | tee tests/results/runSearchTestsV8.txt
                ./katago runnnevalcanarytests -model tests/models/small.bin.gz -symmetry 0 | tee tests/results/runNNCanaryTests.txt
                ./katago runnnevalcanarytests -model tests/models/small.bin.gz -symmetry 3 | tee -a tests/results/runNNCanaryTests.txt
                ./katago runsearchtestsv9 models/big.bin.gz false false false | tee tests/results/runSearchTestsV9B40.txt
                exit 0
                }
                """,
            'runsearchtestsfp16.sh': """
                #!/bin/bash -eux
                ./katago runsearchtestsv8 tests/models/small.bin.gz true true true | tee tests/results/runSearchTestsV8FP16.txt
                """,
            'runsearchtestslimited.sh': """
                #!/bin/bash -eux
                ./katago runsearchtestsv8 tests/models/small.bin.gz false false false | tee tests/results/runSearchTestsV8.txt
                """,
            'configs/gtp_example.cfg': 'logDir = gtp_logs\n',
            'tests/models/small.bin.gz': 'small model\n',
            'tests/results/runSearchTestsV8.txt': 'runsearchtestsv8 tests/models/small.bin.gz true true false\n',
            'tests/results/runNNCanaryTests.txt': ('runnnevalcanarytests -model tests/models/small.bin.gz -symmetry 0\n'
                                                   'runnnevalcanarytests -model tests/models/small.bin.gz -symmetry 3\n'),
            'tests/results/runOutputTests.txt': 'outputs\n',
            'tests/results/bookhtml/a.html': 'page\n',
            'tests/results/gtp/basic.stdout': '= gtp -model tests/models/small.bin.gz\n',
            'tests/results/gtp/basic.stderr': '',
            'tests/results/gtp/big.stdout': 'from the big model\n',
        })
        self.addCleanup(self.tree.dir.cleanup)
        (self.tree.cpp / 'tests/models/large.bin.gz').write_bytes(b'\0' * lt.COPY_BELOW)
        self.root = Path(self.tree.dir.name)
        self.rules = self.root / 'rules.json'
        self.rules.write_text(json.dumps(FAKE_RULES), encoding='utf-8')
        self.base = self.fake('base', 'Eigen(CPU)', '')
        self.head = self.fake('head', 'Eigen(CPU)', 'changed ')

    def fake(self, name: str, backend: str, variant: str) -> Path:
        path = self.root / name / 'katago'
        path.parent.mkdir()
        path.write_text(FAKE_KATAGO.replace('@BACKEND@', backend).replace('@VARIANT@', variant), encoding='utf-8')
        path.chmod(0o755)
        return path

    def runner(self, *args: str, **env: str) -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, str(RUNNER), '--rules', str(self.rules), *args],
                              env=dict(os.environ, **env), capture_output=True, text=True, timeout=120)

    def test_run_compares_clean_with_the_committed_outputs(self):
        out = self.root / 'out' / 'run'
        proc = self.runner('run', '--katago', str(self.base), '--cpp', str(self.tree.cpp), '--out', str(out))
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        data = json.loads((out / 'eigen' / 'set.json').read_text())
        units = {u['id']: u for u in data['units']}
        self.assertEqual(units['runSearchTestsV8FP16']['skip'], 'Eigen has no FP16')
        self.assertEqual(units['runSearchTestsV9B40']['skip'], 'needs models/big.bin.gz')
        self.assertTrue(units['runSearchTestsV8']['substituted'])
        self.assertEqual(units['runSearchTestsV8']['duplicates'], ['runsearchtestslimited.sh:2'])
        self.assertEqual(units['runcmdtests']['left_out'], ['runcmdtests.sh:5'])
        self.assertEqual(units['runcmdtests']['model_skipped_outputs'],
                         ['tests/results/gtp/big.stderr', 'tests/results/gtp/big.stdout'])
        self.assertEqual(units['runcmdtests']['deleted'], ['tests/results/gtp/big.stdout'])
        self.assertEqual(units['runNNCanaryTests']['katago_runs'], 2)
        self.assertEqual((out / 'eigen/results/runNNCanaryTests.txt').read_text(),
                         (self.tree.cpp / 'tests/results/runNNCanaryTests.txt').read_text())
        self.assertTrue((out / 'eigen/extra/tmp/nnreference_results/m.log').is_file())
        self.assertFalse((out / 'eigen/work').exists() and any((out / 'eigen/work').iterdir()))
        report = (out / 'compare-committed.txt').read_text()
        self.assertIn('SKIPPED 2', report)  # gtp/big.stdout (missing model), runSearchTestsV8.txt (content skip)
        self.assertNotIn('DIFFERENT', report)
        run = json.loads((out / 'run.json').read_text())
        self.assertEqual(run['source_tree_changed'], {})
        self.assertEqual(run['limits'], {'cpu': min(8, os.cpu_count() or 1)})
        history = json.loads((out.parent / 'durations.json').read_text())
        self.assertIn('runSearchTestsV8', history['eigen'])

    def test_compare_missing_search_outputs_fails_before_rules(self):
        self.tree.write('models/big.bin.gz', 'model\n')
        self.tree.write('tests/results/runSearchTestsV9B40.txt',
                        'runsearchtestsv9 models/big.bin.gz true true false\n')
        out = self.root / 'out' / 'pair'
        proc = self.runner('pair', '--base', str(self.base), '--head', str(self.base), '--cpp', str(self.tree.cpp),
                           '--out', str(out), '--bundles', 'search')
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        clean = self.runner('compare', '--committed', str(out / 'head'))
        self.assertEqual(clean.returncode, 0, clean.stdout + clean.stderr)

        (out / 'head/eigen/results/runSearchTestsV8.txt').unlink()
        (out / 'head/eigen/results/runSearchTestsV9B40.txt').unlink()
        committed = self.runner('compare', '--committed', str(out / 'head'))
        self.assertEqual(committed.returncode, 2, committed.stdout + committed.stderr)
        for name in ('runSearchTestsV8.txt', 'runSearchTestsV9B40.txt'):
            self.assertRegex(committed.stdout, rf'MISSING +tests/results/{name}')

        one_side = self.runner('compare', str(out / 'base'), str(out / 'head'))
        self.assertEqual(one_side.returncode, 2, one_side.stdout + one_side.stderr)
        self.assertRegex(one_side.stdout, r'MISSING +tests/results/runSearchTestsV9B40\.txt')
        (out / 'base/eigen/results/runSearchTestsV9B40.txt').unlink()
        both_sides = self.runner('compare', str(out / 'base'), str(out / 'head'))
        self.assertEqual(both_sides.returncode, 2, both_sides.stdout + both_sides.stderr)
        self.assertRegex(both_sides.stdout, r'MISSING +tests/results/runSearchTestsV9B40\.txt.*base and head')

    def test_compare_distinguishes_skipped_and_missing_cmdtest_outputs(self):
        # A rule for an eligible file alone does not prove that its line was omitted.
        rules = json.loads(self.rules.read_text())
        rules['rules'][0]['files'].append('tests/results/gtp/basic.stdout')
        self.rules.write_text(json.dumps(rules), encoding='utf-8')
        out = self.root / 'out' / 'run'
        proc = self.runner('run', '--katago', str(self.base), '--cpp', str(self.tree.cpp), '--out', str(out),
                           '--only', 'runcmdtests')
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        # Adding the model after the run does not change which command actually ran.
        self.tree.write('models/big.bin.gz', 'model\n')
        clean = self.runner('compare', '--committed', str(out))
        self.assertEqual(clean.returncode, 0, clean.stdout + clean.stderr)
        self.assertIn('SKIPPED 1', clean.stdout)
        (out / 'eigen/results/gtp/basic.stdout').unlink()
        missing = self.runner('compare', '--committed', str(out))
        self.assertEqual(missing.returncode, 2, missing.stdout + missing.stderr)
        self.assertRegex(missing.stdout, r'MISSING +tests/results/gtp/basic\.stdout')
        self.assertIn('SKIPPED 1', missing.stdout)  # only big.stdout was genuinely omitted

    def test_executed_model_command_must_write_declared_log(self):
        # The fake GTP command exits successfully without creating its configured logFile.
        script = self.tree.cpp / 'runcmdtests.sh'
        script.write_text(script.read_text().replace('-model models/big.bin.gz',
                          '-model models/big.bin.gz -override-config "logFile=tests/results/gtp/big.log"'),
                          encoding='utf-8')
        self.tree.write('models/big.bin.gz', 'model\n')
        rules = json.loads(self.rules.read_text())
        rules['rules'][0]['files'].append('tests/results/gtp/big.log')
        self.rules.write_text(json.dumps(rules), encoding='utf-8')
        out = self.root / 'out' / 'pair'
        proc = self.runner('pair', '--base', str(self.base), '--head', str(self.base), '--cpp', str(self.tree.cpp),
                           '--out', str(out), '--only', 'runcmdtests')
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assertIn('did not write tests/results/gtp/big.log', proc.stdout)
        again = self.runner('compare', str(out / 'base'), str(out / 'head'))
        self.assertEqual(again.returncode, 2, again.stdout + again.stderr)
        self.assertRegex(again.stdout, r'MISSING +tests/results/gtp/big\.log.*base and head')

    def test_a_committed_page_no_longer_written_fails(self):
        self.tree.write('tests/results/bookhtml/old.html', 'page\n')
        out = self.root / 'out' / 'run'
        proc = self.runner('run', '--katago', str(self.base), '--cpp', str(self.tree.cpp), '--out', str(out),
                           '--bundles', 'core')
        self.assertEqual(proc.returncode, 2, proc.stdout + proc.stderr)
        self.assertRegex(proc.stdout, r'MISSING +tests/results/bookhtml/old\.html')

    def test_pair_of_one_build_matches_itself(self):
        out = self.root / 'out' / 'pair'
        proc = self.runner('pair', '--base', str(self.base), '--head', str(self.base), '--cpp', str(self.tree.cpp),
                           '--out', str(out))
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertEqual(json.loads((out / 'run.json').read_text())['limits'], {'cpu': min(12, os.cpu_count() or 1)})
        report = (out / 'compare-base-vs-head.txt').read_text()
        self.assertIn('SAME-AFTER-RULES 1', report)  # the nnreference log, threads in another order
        self.assertNotIn('MISSING', report)
        again = self.runner('compare', str(out / 'base'), str(out / 'head'))
        self.assertEqual(again.returncode, 0, again.stdout + again.stderr)

        empty = self.root / 'empty'
        empty.mkdir()
        for base, head, where in ((empty, out / 'head', 'head'), (out / 'base', empty, 'base')):
            with self.subTest(only_in=where):
                missing = self.runner('compare', str(base), str(head))
                self.assertEqual(missing.returncode, 2, missing.stdout + missing.stderr)
                self.assertRegex(missing.stdout, rf'MISSING +<eigen build>.*only in {where}')

    def test_compare_without_any_sets_fails(self):
        base, head = self.root / 'empty-base', self.root / 'empty-head'
        base.mkdir()
        head.mkdir()
        for incomplete in (False, True):
            with self.subTest(incomplete=incomplete):
                if incomplete:
                    # Backend folders can exist without a completed set manifest.
                    (base / 'eigen' / 'results').mkdir(parents=True)
                    (head / 'eigen' / 'results').mkdir(parents=True)
                proc = self.runner('compare', str(base), str(head))
                self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
                self.assertIn(f'neither {base} nor {head} holds any set.json folders', proc.stderr)
                self.assertNotIn('Traceback', proc.stderr)
                self.assertFalse((head / 'compare-base-vs-head.txt').exists())

    def test_pair_reports_what_the_head_changed(self):
        out = self.root / 'out' / 'pair'
        proc = self.runner('pair', '--base', str(self.base), '--head', str(self.head), '--cpp', str(self.tree.cpp),
                           '--out', str(out))
        self.assertEqual(proc.returncode, 2, proc.stdout + proc.stderr)
        self.assertRegex(proc.stdout, r'DIFFERENT +tests/results/runSearchTestsV8\.txt')
        self.assertIn('+changed runsearchtestsv8', proc.stdout)
        # The two output folders also compare on their own.
        again = self.runner('compare', str(out / 'base'), str(out / 'head'))
        self.assertEqual(again.returncode, 2, again.stdout + again.stderr)

    def test_writing_into_the_source_tree_fails(self):
        out = self.root / 'out' / 'run'
        proc = self.runner('run', '--katago', str(self.base), '--cpp', str(self.tree.cpp), '--out', str(out),
                           '--only', 'runtests', '--no-compare', TOUCH='1')
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assertEqual(json.loads((out / 'run.json').read_text())['source_tree_changed'],
                         {str(self.tree.cpp.resolve()): ['configs/touched.cfg']})

    def test_an_old_or_deleted_file_in_the_source_tree_fails(self):
        # A file written with an old time and a deleted file have no time newer than the run's start.
        for name, file in (('TOUCH_OLD', 'configs/touched.cfg'), ('REMOVE', 'configs/gtp_example.cfg')):
            with self.subTest(name):
                out = self.root / 'out' / name
                proc = self.runner('run', '--katago', str(self.base), '--cpp', str(self.tree.cpp), '--out', str(out),
                                   '--only', 'runtests', '--no-compare', **{name: '1'})
                self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
                self.assertIn(f'source tree changed: {self.tree.cpp.resolve() / file}', proc.stdout)
                self.assertEqual(json.loads((out / 'run.json').read_text())['source_tree_changed'],
                                 {str(self.tree.cpp.resolve()): [file]})

    def test_a_wrong_path_is_an_error_not_a_crash(self):
        for args in (['--katago', str(self.root / 'none' / 'katago'), '--cpp', str(self.tree.cpp)],
                     ['--katago', str(self.base), '--cpp', str(self.root)]):
            proc = self.runner('run', *args, '--out', str(self.root / 'out' / 'run'))
            self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
            self.assertRegex(proc.stderr, r'^error: ')
            self.assertNotIn('Traceback', proc.stderr)

    def test_two_units_writing_one_file_fail(self):
        out = self.root / 'out' / 'run'
        proc = self.runner('run', '--katago', str(self.base), '--cpp', str(self.tree.cpp), '--out', str(out),
                           '--only', 'runtests,runOutputTests', '--jobs', '1', '--no-compare', COLLIDE='1')
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assertIn('runOutputTests.txt was also written by', proc.stdout)

    def test_work_folder_links_large_files_and_copies_small_ones(self):
        work = self.root / 'work'
        unit = lt.Unit('u', 'core', [], [], results='committed', script=('derived.sh', 'echo hi\n'))
        lt.make_work_folder(work, self.tree.cpp, self.base, self.root / 'k.tsv', unit)
        self.assertTrue((work / 'configs').is_symlink())
        self.assertFalse((work / 'tests').is_symlink())
        self.assertTrue((work / 'tests/models/large.bin.gz').is_symlink())
        self.assertFalse((work / 'tests/models/small.bin.gz').is_symlink())
        self.assertEqual((work / 'tests/results/gtp/basic.stdout').read_text(),
                         (self.tree.cpp / 'tests/results/gtp/basic.stdout').read_text())
        self.assertEqual((work / 'derived.sh').read_text(), 'echo hi\n')
        self.assertTrue(os.access(work / 'katago', os.X_OK))

    def test_runoutputtests_starts_with_the_committed_files_it_lists(self):
        # runoutputtests prints every SGF and cfg under tests, so a committed SGF under tests/results is in the
        # committed runOutputTests.txt (upstream's gtp/cleanupallowed_roundtrip.sgf). Nothing else starts there.
        self.tree.write('tests/results/gtp/roundtrip.sgf', '(;FF[4])\n')
        self.tree.write('tests/results/gtp/upper.SGF', '(;FF[4])\n')
        self.tree.write('tests/results/sub/x.cfg', 'a = 1\n')
        work = self.root / 'work'
        unit = lt.Unit('u', 'core', [], [], collected=('.sgf', '.SGF', '.cfg'))
        lt.make_work_folder(work, self.tree.cpp, self.base, self.root / 'k.tsv', unit)
        results = work / 'tests/results'
        self.assertEqual(sorted(p.relative_to(results).as_posix() for p in results.rglob('*') if p.is_file()),
                         ['gtp/roundtrip.sgf', 'gtp/upper.SGF', 'sub/x.cfg'])
        plain = self.root / 'plain'
        lt.make_work_folder(plain, self.tree.cpp, self.base, self.root / 'k.tsv', lt.Unit('v', 'core', [], []))
        self.assertEqual(list((plain / 'tests/results').iterdir()), [])


if __name__ == '__main__':
    unittest.main()
