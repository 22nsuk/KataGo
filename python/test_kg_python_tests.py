#!/usr/bin/env python3
"""Checks for python/kg_python_tests.py, the runner that finds python/test_*.py by name for CI."""
import argparse
import contextlib
import io
import json
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

import kg_python_tests as runner

# The runner tells engine scripts by their argparse call. Spelled in pieces here so that this file,
# itself a unittest module, does not read as an engine script.
ARG = "parser.add_" + "argument('{}', type=Path, required=True)"


def engine_script(*flags):
    """A fake engine test that records the arguments it was given in its output directory."""
    return textwrap.dedent("""\
        import argparse, json, sys
        from pathlib import Path
        parser = argparse.ArgumentParser()
        {args}
        args = parser.parse_args()
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / 'argv.json').write_text(json.dumps(sys.argv[1:]))
        sys.exit(1 if 'fail' in Path(__file__).name else 0)
        """).format(args="\n".join(ARG.format(flag) for flag in flags))


def unit_module(passes=True):
    return textwrap.dedent(f"""\
        import unittest
        class T(unittest.TestCase):
            def test_it(self):
                self.assertTrue({passes})
        """)


class RepositoryTest(unittest.TestCase):
    def test_every_test_file_has_one_way_to_run(self):
        found = runner.discover()
        self.assertEqual(found["unknown"], [])
        names = {mode: {path.name for path in paths} for mode, paths in found.items()}
        # The checks the workflow used to name one step at a time.
        self.assertLessEqual({"test_kg_expected_outputs.py", "test_kg_local_tests.py", "test_probe_kg_root_reuse.py",
                              "test_fox_sgf_filter_validation.py", "test_kg_python_tests.py"}, names["unit"])
        self.assertLessEqual({"test_nn_startup.py", "test_samplesgfs.py", "test_gtp_parameter_commands.py",
                              "test_training_data_metadata.py"}, names["engine"])
        self.assertEqual(len(found["unit"]) + len(found["engine"]), len(list(runner.PYTHON.glob("test_*.py"))))


class RunnerTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "python"
        self.root.mkdir()
        self.output = Path(temp.name) / "evidence"

    def write(self, name, text):
        (self.root / name).write_text(text, encoding="utf-8")

    def run_mode(self, mode):
        args = argparse.Namespace(engine=Path("engine-bin"), model=Path("model.bin.gz"), output=self.output)
        with contextlib.redirect_stdout(io.StringIO()) as out:
            code = runner.run(mode, args, root=self.root, quiet=True)  # the fake tests' own output is not ours
        return code, out.getvalue()

    def test_kind_needs_exactly_one_way(self):
        self.write("test_unit.py", unit_module())
        self.write("test_engine.py", engine_script("--engine", "--output"))
        self.write("test_both.py", unit_module() + engine_script("--engine", "--output"))
        self.write("test_neither.py", "print('hello')\n")
        self.assertEqual([runner.kind(self.root / name) for name in
                          ("test_unit.py", "test_engine.py", "test_both.py", "test_neither.py")],
                         ["unit", "engine", None, None])

    def test_unknown_file_stops_both_modes(self):
        self.write("test_unit.py", unit_module())
        self.write("test_neither.py", "print('hello')\n")
        for mode in ("unit", "engine"):
            code, text = self.run_mode(mode)
            self.assertEqual(code, 2)
            self.assertIn("test_neither.py", text)

    def test_no_tests_is_a_failure(self):
        self.assertEqual(self.run_mode("unit")[0], 1)
        self.write("test_unit.py", unit_module())
        self.assertEqual(self.run_mode("engine")[0], 1)

    def test_every_unit_file_runs_and_one_failure_fails_the_run(self):
        self.write("test_a.py", unit_module())
        self.write("test_b.py", unit_module(passes=False))
        self.write("test_c.py", unit_module())
        code, text = self.run_mode("unit")
        self.assertEqual(code, 1)
        self.assertIn("unit tests: 2 passed, 1 failed of 3: test_b.py", text)
        (self.root / "test_b.py").unlink()
        self.assertEqual(self.run_mode("unit")[0], 0)

    @unittest.skipIf(sys.version_info < (3, 12), 'unittest exits 5 on no tests from Python 3.12')
    def test_unit_module_without_tests_fails(self):
        # unittest exits 5 when the pattern matches a file that has no test methods.
        self.write("test_empty.py", "import unittest\nclass T(unittest.TestCase):\n    pass\n")
        self.assertEqual(self.run_mode("unit")[0], 1)

    def test_engine_scripts_get_model_only_when_they_take_it(self):
        self.write("test_with_model.py", engine_script("--engine", "--model", "--output"))
        self.write("test_without_model.py", engine_script("--engine", "--output"))
        self.write("test_unit.py", unit_module())  # not run in engine mode
        code, text = self.run_mode("engine")
        self.assertEqual(code, 0, text)
        self.assertEqual(sorted(path.name for path in self.output.iterdir()), ["test_with_model", "test_without_model"])
        with_model = json.loads((self.output / "test_with_model" / "argv.json").read_text())
        without = json.loads((self.output / "test_without_model" / "argv.json").read_text())
        self.assertEqual(with_model[with_model.index("--model") + 1], "model.bin.gz")
        self.assertNotIn("--model", without)
        self.assertEqual(without[without.index("--output") + 1], str(self.output / "test_without_model"))

    def test_engine_failure_is_reported_after_the_rest_run(self):
        self.write("test_a_fail.py", engine_script("--engine", "--output"))
        self.write("test_b.py", engine_script("--engine", "--output"))
        code, text = self.run_mode("engine")
        self.assertEqual(code, 1)
        self.assertTrue((self.output / "test_b" / "argv.json").is_file())
        self.assertIn("engine tests: 1 passed, 1 failed of 2: test_a_fail.py", text)

    def test_engine_mode_needs_all_three_paths(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            runner.main(["engine", "--engine", "katago", "--output", str(self.output)])


if __name__ == "__main__":
    unittest.main()
