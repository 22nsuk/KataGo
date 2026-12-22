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

    def test_flags_are_set_in_place_and_nothing_else_changes(self):
        for version in (15, 16, 17):
            with self.subTest(version=version):
                path = self.checkpoint("checkpoint.ckpt", version)
                migrate(path, path)
                config = {"version": version, **dict.fromkeys(FLAGS.values(), True)}
                self.assertEqual(load(path), {"config": config, "model": [1, 2, 3]})
                self.assertEqual(list(self.files()), ["checkpoint.ckpt"])

    def test_input_named_like_a_temporary_file_is_kept(self):
        # train.py also saves to checkpoint.ckpt.tmp, so an interrupted run can leave a file of this name.
        source = self.checkpoint("checkpoint.ckpt.tmp")
        before = source.read_bytes()
        migrate(source, self.folder / "checkpoint.ckpt")
        self.assertEqual(sorted(self.files()), ["checkpoint.ckpt", "checkpoint.ckpt.tmp"])
        self.assertEqual(source.read_bytes(), before)

    def test_failed_save_changes_no_file(self):
        source = self.checkpoint("checkpoint.ckpt.tmp")
        output = self.checkpoint("checkpoint.ckpt")
        before = self.files()
        with self.assertRaisesRegex(OSError, "No space left"):
            migrate(source, output, save=save_until_disk_is_full)
        self.assertEqual(self.files(), before)

    @unittest.skipIf(os.name == "nt", "Windows has no permission bits for group and others")
    def test_permissions_are_kept(self):
        self.addCleanup(os.umask, os.umask(0o022))
        while_saving = set()

        def recording_save(data, path):
            save(data, path)
            while_saving.add(permissions(path))

        for mode in (0o600, 0o640, 0o664):
            source = self.checkpoint(f"{mode:o}.ckpt")
            source.chmod(mode)
            for output in (self.folder / f"{mode:o}-new.ckpt", source):
                with self.subTest(mode=oct(mode), in_place=output == source):
                    migrate(source, output, save=recording_save)
                    self.assertEqual(oct(permissions(output)), oct(mode))
        self.assertEqual({oct(mode) for mode in while_saving}, {"0o600"})

    def test_versions_that_cannot_be_exported_with_the_flags_are_refused(self):
        for version in (11, 13, 14):
            with self.subTest(version=version):
                path = self.checkpoint("checkpoint.ckpt", version)
                before = self.files()
                with self.assertRaisesRegex(RuntimeError, f"model version {version}"):
                    migrate(path, path)
                self.assertEqual(self.files(), before)


if __name__ == "__main__":
    unittest.main()
