"""Exercise the FP16 attention bound guard through the real checkpoint/export CLI."""

import math
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from katago.train import modelconfigs
from katago.train.model_pytorch import Model, TransformerAttentionBlock


@pytest.mark.parametrize(
    "bound, extra_args, succeeds, effective_limit",
    [
        (7000, [], True, 7500),
        (8000, [], False, 7500),
        (8000, ["-attn-logit-bound-limit", "9000"], True, 9000),
        (7000, ["-attn-logit-bound-limit", "6000"], False, 6000),
        (8000, ["-ignore-attn-logit-bound"], True, 7500),
    ],
    ids=["safe-default", "unsafe-default", "raised-limit", "lowered-limit", "ignore-limit"],
)
def test_export_attention_bound(tmp_path, bound, extra_args, succeeds, effective_limit):
    config = modelconfigs.config_of_name["b7c96h3tfrs"].copy()
    config["block_kind"] = config["block_kind"][:1]
    torch.manual_seed(0)
    model = Model(config, pos_len=19)
    model.initialize()
    attention_blocks = [block for block in model.modules() if isinstance(block, TransformerAttentionBlock)]
    assert len(attention_blocks) == 1
    block = attention_blocks[0]

    # RMSNorm gamma=1 and rank-one Q/K matrices give singular values 1 and k_scale
    # for every head. The data-free logit bound is therefore C*k_scale/sqrt(d).
    # 8000 is above the new default (7500) but below the old default (25000).
    with torch.no_grad():
        block.norm1.weight.fill_(1.0)
        block.q_proj.weight.zero_()
        block.k_proj.weight.zero_()
        k_scale = bound * math.sqrt(block.q_head_dim) / block.c_main
        for head in range(block.num_heads):
            block.q_proj.weight[head * block.q_head_dim, 0] = 1.0
        for head in range(block.num_kv_heads):
            block.k_proj.weight[head * block.q_head_dim, 0] = k_scale

    checkpoint = tmp_path / "checkpoint.ckpt"
    torch.save({"config": config, "model": model.state_dict()}, checkpoint)
    export_dir = tmp_path / "export"
    exporter = Path(__file__).resolve().parents[1] / "export_model_pytorch.py"
    result = subprocess.run(
        [sys.executable, str(exporter), "-checkpoint", str(checkpoint),
         "-export-dir", str(export_dir), "-model-name", "attention-bound-test",
         "-filename-prefix", "model", *extra_args],
        capture_output=True, text=True, encoding="utf-8", timeout=60,
    )
    output = result.stdout + result.stderr
    assert f"{block.name}={bound}" in output, output
    model_file = export_dir / "model.bin"
    if succeeds:
        assert result.returncode == 0, output
        assert model_file.read_bytes().startswith(b"attention-bound-test\n")
        assert "Exported at:" in output
    else:
        assert result.returncode != 0, output
        assert f"exceeding the export limit {effective_limit}" in output, output
        assert not model_file.exists()
    if "-ignore-attn-logit-bound" in extra_args:
        assert "WARNING (-ignore-attn-logit-bound)" in output, output
