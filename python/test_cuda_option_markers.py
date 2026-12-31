"""Check CUDA path selection assertions without requiring a particular GPU."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


@unittest.skipIf(sys.platform == "win32" or not shutil.which("bash"), "needs a Unix shell")
class CudaOptionMarkersTest(unittest.TestCase):
    def check_case(self, name, gpu, fp16, graphs, *, success, extra="", sdpa=True):
        script = Path(__file__).resolve().parents[1] / "cpp" / "runcudaopttests.sh"
        log = (
            f": Cuda backend thread 0: Found GPU NVIDIA GeForce {gpu} memory 6442450944\n"
            f": Cuda backend thread 0: Model version 14 useFP16 = {str(fp16).lower()} useNHWC = false\n"
        )
        if fp16:
            # testgpuerror also logs its FP32 reference evaluator.
            log += ": Cuda backend thread 0: Model version 14 useFP16 = false useNHWC = false\n"
        if graphs:
            log += ": Cuda backend thread 0: using CUDA graphs for forward passes\n"
        with tempfile.TemporaryDirectory() as tmp:
            stub = Path(tmp) / "katago"
            stub.write_text('#!/bin/sh\necho "$TEST_CUDA_LOG"\n')
            stub.chmod(0o700)
            env = dict(os.environ, KATAGO_BIN=str(stub), TEST_CUDA_LOG=log + extra,
                       CUDA_OPT_RESULTS_DIR=tmp, EXPECT_FUSED_FFN="0", EXPECT_INT8="0",
                       EXPECT_SDPA="1" if sdpa else "0")
            run = subprocess.run(["bash", "-eu", script, f"^{name}$"], cwd=tmp, env=env,
                                 text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            self.assertEqual(run.returncode, 0 if success else 1, run.stdout)
            self.assertIn(("PASS: " if success else "FAIL: ") + name, run.stdout)

    def test_gtx16_auto_fp32(self):
        for name in ("c_nchw_rect", "c_default_rect", "c_graphs_two_thread_startup"):
            with self.subTest(name=name):
                self.check_case(name, "GTX 1660", False, False, success=True)
                self.check_case(name, "GTX 1660", False, True, success=False)
        self.check_case("c_nchw_rect", "GTX 1660", True, True, success=False)
        self.check_case("t_default_rect", "GTX 1660", False, False, success=True,
                        extra="using fused residual add and pre-norm")

    def test_gtx16_no_fp16_attention_even_with_fp32_accumulation(self):
        name = "t_attn_fp32_accum_exact19"
        self.check_case(name, "GTX 1660", False, False, success=True)
        self.check_case(name, "GTX 1660", False, False, success=False,
                        extra="using tensor-core mma flash attention kernel with FP32 accumulation")

    def test_sdpa_attempts_require_fp16(self):
        for marker in ("using cudnn graph SDPA attention",
                       "disabling cudnn SDPA and falling back to custom attention kernel"):
            for name in ("t_mma_off_exact19", "t_graphs_two_thread_startup"):
                with self.subTest(name=name, marker=marker):
                    self.check_case(name, "GTX 1660", False, False, success=False, extra=marker)
            with self.subTest(gpu="RTX 2060", marker=marker):
                self.check_case("t_mma_off_exact19", "RTX 2060", True, True, success=True, extra=marker)
                self.check_case("t_mma_off_exact19", "RTX 2060", True, True, success=False, extra=marker, sdpa=False)
        self.check_case("t_mma_off_exact19", "GTX 1660", False, False, success=True)
        self.check_case("t_graphs_two_thread_startup", "GTX 1660", False, False, success=True)
        self.check_case("t_mma_off_exact19", "RTX 2060", True, True, success=True, sdpa=False)

    def test_rtx_still_requires_graphs(self):
        self.check_case("c_nchw_rect", "RTX 2060", True, True, success=True)
        self.check_case("c_nchw_rect", "RTX 2060", True, False, success=False)
        self.check_case("c_nchw_rect", "RTX 2060", False, False, success=False)
