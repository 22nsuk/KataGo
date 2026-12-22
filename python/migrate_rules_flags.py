#!/usr/bin/python3
import os
import argparse
import shutil
import tempfile
import torch

import katago.train.load_model

description = """
Mark a training checkpoint as preferring the newer rules behaviors, by setting the corresponding keys in its model
config. A model exported from the checkpoint (export_model_pytorch.py) then declares these preferences in its model
file, and engines whose search parameters leave these behaviors at their default follow the model's declaration.

  -always-compute-pass-alive-under-suicide-rules
      sets always_compute_pass_alive_under_suicide_rules: pass-alive areas, for input features and adjudication,
      are computed as if multi-stone suicide were legal, regardless of the actual suicide rule.
  -exclude-territory-adjacent-to-atari
      sets exclude_territory_adjacent_to_atari: territory scoring with no seki tax does not count empty points
      adjacent to the owner's own chains in atari.

Only these config keys change. Weights, optimizer state, training state and the rest of the config are left as they
are, and training itself does not read these keys, so a run continues from the migrated checkpoint exactly as before.
Training saves the config it loaded, so later checkpoints of the run, forks copied from it, and exports keep the keys.

Checkpoints with a model version below 15 are refused, since they cannot be exported with these keys set.

The output may be the same path as the input: it is written to a temporary file and then renamed into place.
An existing output file keeps its permissions, and a new one gets those of the input.
Running it again on an already migrated checkpoint changes nothing.
"""

parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('-checkpoint', help='Checkpoint file path', required=True)
parser.add_argument('-output', help='Output checkpoint file path (may equal -checkpoint)', required=True)
parser.add_argument('-always-compute-pass-alive-under-suicide-rules', action='store_true',
                    help='Set always_compute_pass_alive_under_suicide_rules in the model config')
parser.add_argument('-exclude-territory-adjacent-to-atari', action='store_true',
                    help='Set exclude_territory_adjacent_to_atari in the model config')
args = vars(parser.parse_args())

keys_to_set = []
if args["always_compute_pass_alive_under_suicide_rules"]:
    keys_to_set.append("always_compute_pass_alive_under_suicide_rules")
if args["exclude_territory_adjacent_to_atari"]:
    keys_to_set.append("exclude_territory_adjacent_to_atari")
if not keys_to_set:
    parser.error("Specify at least one of -always-compute-pass-alive-under-suicide-rules, -exclude-territory-adjacent-to-atari")

checkpoint_path = args["checkpoint"]
output_path = args["output"]

data = katago.train.load_model.load_checkpoint(checkpoint_path)
if "config" not in data:
    raise RuntimeError(f"{checkpoint_path} has no model config to migrate")

config = data["config"]
# export_model_pytorch.py writes these keys only as model version 17, which it can make from versions 15 and 16 but not
# from older ones. -export-14-as-15 does not help: it can write version 14's policy head as version 15, but not as 17.
if config["version"] < 15:
    raise RuntimeError(
        f"{checkpoint_path} has model version {config['version']}, and export_model_pytorch.py cannot export versions "
        "below 15 with these keys set. Nothing was written."
    )
for key in keys_to_set:
    print(f"{key}: {config.get(key)!r} -> True")
    config[key] = True

# A fixed name such as output_path + ".tmp" could be the input itself: train.py uses that name for its own saves.
# mkstemp picks an unused name, and only the owner can read the file until it is complete.
output_dir, output_name = os.path.split(output_path)
tmp_fd, tmp_path = tempfile.mkstemp(prefix=output_name + ".", suffix=".tmp", dir=output_dir or ".")
os.close(tmp_fd)
try:
    torch.save(data, tmp_path)
    shutil.copymode(output_path if os.path.exists(output_path) else checkpoint_path, tmp_path)
    os.replace(tmp_path, output_path)
finally:
    if os.path.exists(tmp_path):
        os.remove(tmp_path)
print(f"Wrote {output_path}")
