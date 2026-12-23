#!/usr/bin/env python3
"""Checks which files migrate_rules_flags.py writes, and which checkpoint versions it accepts.

torch is replaced by a stand-in that writes JSON, so this runs where PyTorch is not installed.
"""
import contextlib
import io
import json
import os
import runpy
import stat
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

SCRIPT = Path(__file__).resolve().parent / "migrate_rules_flags.py"
FLAGS = {
    "-always-compute-pass-alive-under-suicide-rules": "always_compute_pass_alive_under_suicide_rules",
    "-exclude-territory-adjacent-to-atari": "exclude_territory_adjacent_to_atari",
}


def load(path):
    return json.loads(Path(path).read_bytes())


def save(data, path):
    Path(path).write_text(json.dumps(data))


def save_until_disk_is_full(data, path):
    Path(path).write_text(json.dumps(data)[:10])
    raise OSError("No space left on device")


def permissions(path):
    return stat.S_IMODE(os.stat(path).st_mode)


def migrate(checkpoint, output, save=save):
    """Runs the script in this process with both flags."""
    load_model = types.SimpleNamespace(load_checkpoint=load)
    train = types.SimpleNamespace(load_model=load_model)
    modules = {
        "torch": types.SimpleNamespace(save=save),
        "katago": types.SimpleNamespace(train=train),
        "katago.train": train,
        "katago.train.load_model": load_model,
    }
    argv = [str(SCRIPT), "-checkpoint", str(checkpoint), "-output", str(output), *FLAGS]
    with mock.patch.dict(sys.modules, modules), mock.patch.object(sys, "argv", argv), \
            contextlib.redirect_stdout(io.StringIO()):
        runpy.run_path(str(SCRIPT), run_name="__main__")


class MigrateRulesFlagsTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def checkpoint(self, name, version=15):
        path = self.folder / name
        save({"config": {"version": version}, "model": [1, 2, 3]}, path)
        return path

    def files(self):
        return {path.name: path.read_bytes() for path in self.folder.iterdir()}

    def test_flags_are_set_in_a_new_file_and_nothing_else_changes(self):
        for version in (15, 16, 17):
            with self.subTest(version=version):
                # train.py saves under this name too, so an interrupted run can leave a file to recover from.
                source = self.checkpoint(f"{version}.ckpt.tmp", version)
                before = self.files()
                output = self.folder / f"{version}.ckpt"
                migrate(source, output)
                config = {"version": version, **dict.fromkeys(FLAGS.values(), True)}
                self.assertEqual(load(output), {"config": config, "model": [1, 2, 3]})
                self.assertEqual(self.files(), {**before, output.name: output.read_bytes()})

    def test_existing_output_is_refused(self):
        source = self.checkpoint("checkpoint.ckpt")
        other = self.checkpoint("other.ckpt")
        before = self.files()
        for output in (source, other):
            with self.subTest(output=output.name), contextlib.redirect_stderr(io.StringIO()) as message:
                with self.assertRaises(SystemExit):
                    migrate(source, output)
                self.assertIn("already exists", message.getvalue())
                self.assertEqual(self.files(), before)

    @unittest.skipIf(os.name == "nt", "Creating symbolic links on Windows needs a privilege")
    def test_output_that_is_a_dangling_link_is_refused_before_saving(self):
        source = self.checkpoint("checkpoint.ckpt")
        output = self.folder / "migrated.ckpt"
        output.symlink_to("missing.ckpt")
        with contextlib.redirect_stderr(io.StringIO()) as message, self.assertRaises(SystemExit):
            migrate(source, output, save=lambda data, path: self.fail("saved"))
        self.assertIn("already exists", message.getvalue())
        self.assertEqual(os.readlink(output), "missing.ckpt")

    def test_failed_save_leaves_no_output(self):
        source = self.checkpoint("checkpoint.ckpt")
        before = self.files()
        with self.assertRaisesRegex(OSError, "No space left"):
            migrate(source, self.folder / "migrated.ckpt", save=save_until_disk_is_full)
        self.assertEqual(self.files(), before)

    def test_output_appears_only_when_complete(self):
        source = self.checkpoint("checkpoint.ckpt")
        output = self.folder / "migrated.ckpt"
        while_saving = []

        def recording_save(data, path):
            Path(path).write_text("partial")
            while_saving.append(output.exists())
            save(data, path)
            while_saving.append(output.exists())

        migrate(source, output, save=recording_save)
        self.assertEqual(while_saving, [False, False])
        self.assertEqual(load(output)["model"], [1, 2, 3])

    def test_output_that_appears_while_saving_is_kept(self):
        source = self.checkpoint("checkpoint.ckpt")
        output = self.folder / "migrated.ckpt"
        before = self.files()

        def save_while_another_program_writes(data, path):
            save(data, path)
            output.write_text("other")

        with self.assertRaises(FileExistsError):
            migrate(source, output, save=save_while_another_program_writes)
        self.assertEqual(self.files(), {**before, output.name: b"other"})

    @unittest.skipIf(os.name == "nt", "Windows has no permission bits for group and others")
    def test_output_has_mode_600_from_the_start(self):
        self.addCleanup(os.umask, os.umask(0o022))
        source = self.checkpoint("checkpoint.ckpt")
        output = self.folder / "migrated.ckpt"
        while_saving = []

        def recording_save(data, path):
            save(data, path)
            while_saving.append(oct(permissions(path)))

        migrate(source, output, save=recording_save)
        self.assertEqual(while_saving + [oct(permissions(output))], ["0o600", "0o600"])

    def test_versions_that_cannot_be_exported_with_the_flags_are_refused(self):
        for version in (11, 13, 14):
            with self.subTest(version=version):
                source = self.checkpoint("checkpoint.ckpt", version)
                before = self.files()
                with self.assertRaisesRegex(RuntimeError, f"model version {version}"):
                    migrate(source, self.folder / "migrated.ckpt")
                self.assertEqual(self.files(), before)


if __name__ == "__main__":
    unittest.main()
