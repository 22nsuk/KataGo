"""Exercise the shuffle CLI and the row range consumed by train.py."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


@unittest.skipUnless(
    all(importlib.util.find_spec(m) for m in ("numpy", "psutil", "dateutil")),
    "requires the training tools' numpy, psutil and python-dateutil",
)
class ShuffleRangeTest(unittest.TestCase):
    def setUp(self):
        import numpy as np

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.data = self.root / "input" / "tdata"
        self.data.mkdir(parents=True)
        for i in (1, 2, 3):
            path = self.data / f"{i}.npz"
            np.savez_compressed(
                path, binaryInputNCHWPacked=np.zeros((64, 22, 46), np.uint8),
                globalInputNC=np.full((64, 19), i, np.float32),
                policyTargetsNCMove=np.zeros((64, 2, 362), np.int16),
                globalTargetsNC=np.zeros((64, 80), np.float32),
                scoreDistrN=np.zeros((64, 842), np.int8),
                valueTargetsNCHW=np.zeros((64, 5, 19, 19), np.int8),
            )
            timestamp = 1700000000 + 10 * i
            os.utime(path, (timestamp, timestamp))

    def cli(self, script, *args):
        result = subprocess.run(
            [sys.executable, Path(__file__).resolve().with_name(script), self.data.parent, *args],
            cwd=self.root, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )
        self.assertEqual(result.returncode, 0, result.stdout)

    def shuffle(self, name, *args):
        import numpy as np

        self.cli("shuffle.py", "-keep-target-rows", "all", "-min-rows", "1",
                 "-num-processes", "1", "-out-dir", name, "-out-tmp-dir", name + "-tmp", *args)
        ids = []
        for path in (self.root / name).glob("*.npz"):
            with np.load(path) as data:
                ids.extend(data["globalInputNC"][:, 0].tolist())
        return json.loads((self.root / (name + ".json")).read_text())["range"], sorted(ids)

    def test_archived_exclusion_counted_once(self):
        self.cli("summarize_old_selfplay_files.py", "-new-summary-file", "summary.json",
                 "-num-parallel-processes", "1")
        first = self.data / "1.npz"
        (self.root / "exclude").write_text(str(first) + "\n")
        first.rename(self.root / "archived.npz")
        args = ("-exclude", "exclude", "-add-to-data-rows", "64")
        expected = ([64, 192], [2] * 64 + [3] * 64)
        self.assertEqual(self.shuffle("scan", *args), expected)
        self.assertEqual(self.shuffle("cached", *args, "-summary-file", "summary.json"), expected)

    def test_filters_preserve_middle_file_position(self):
        (self.root / "exclude").write_text("2.npz\n")
        exclude = ("-exclude", "exclude", "-exclude-basename")
        mtime = ("-skip-mtime-range-start", "1700000020", "-skip-mtime-range-end", "1700000020")
        for name, args in (("excludeOnly", exclude), ("mtimeOnly", mtime), ("both", exclude + mtime)):
            with self.subTest(name=name):
                self.assertEqual(self.shuffle(name, *args), ([0, 192], [1] * 64 + [3] * 64))

    def test_all_rows_skipped(self):
        self.cli("shuffle.py", "-keep-target-rows", "all", "-min-rows", "1",
                 "-num-processes", "1", "-out-dir", "empty", "-out-tmp-dir", "tmp",
                 "-skip-mtime-range-start", "1700000010", "-skip-mtime-range-end", "1700000030")
        self.assertFalse((self.root / "empty.json").exists())
        self.assertFalse(list((self.root / "empty").glob("*.npz")))
