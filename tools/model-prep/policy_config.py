"""Turn an mjlab-exported ONNX policy into the JSON sidecar the browser reads.

mjlab's exporter (``mjlab.rl.exporter_utils.attach_metadata_to_onnx``) writes the
policy contract into the ONNX ``metadata_props``. onnxruntime-web does not expose
those, so this script copies them into ``<name>.json`` next to the ONNX file.

Usage:
  uv run python policy_config.py my_policy.onnx --robot g1 --out ../../public/sim/policies/g1/my_policy
  (writes my_policy.onnx + my_policy.json; external weights are merged into one file)

The JSON format ("robot-playground/policy@1") is documented in README.md.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import onnx


def _floats(s: str) -> list[float]:
  return [float(x) for x in s.split(",") if x != ""]


def _clip(s: str) -> list[float] | None:
  lo, hi = (float(x) for x in s.split(";"))
  return None if math.isinf(lo) and math.isinf(hi) else [lo, hi]


def config_from_mjlab_metadata(model: onnx.ModelProto, robot: str, onnx_name: str) -> dict:
  meta = {kv.key: kv.value for kv in model.metadata_props}
  required = ("joint_names", "default_joint_pos", "action_scale", "observation_names")
  missing = [k for k in required if k not in meta]
  if missing:
    raise SystemExit(f"ONNX has no mjlab metadata ({missing}); write the JSON by hand (see README).")
  names = meta["observation_names"].split(",")
  n = len(names)
  scales = _floats(meta.get("observation_terms_scale", ",".join(["1"] * n)))
  hist = _floats(meta.get("observation_terms_history_length", ",".join(["0"] * n)))
  clips = meta.get("observation_terms_clip", ";".join(["-inf;inf"] * n))
  # clips are "lo;hi" pairs joined by ","
  clip_list = [_clip(c) for c in clips.split(",")] if clips else [None] * n
  obs_in = model.graph.input[0]
  act_out = model.graph.output[0]
  return {
    "format": "robot-playground/policy@1",
    "robot": robot,
    "onnx": onnx_name,
    "input_name": obs_in.name,
    "output_name": act_out.name,
    "obs_dim": obs_in.type.tensor_type.shape.dim[-1].dim_value,
    "action_dim": act_out.type.tensor_type.shape.dim[-1].dim_value,
    "control_dt": 0.02,
    "joint_names": meta["joint_names"].split(","),
    "default_joint_pos": _floats(meta["default_joint_pos"]),
    "action_scale": _floats(meta["action_scale"]),
    "stiffness": _floats(meta["joint_stiffness"]) if "joint_stiffness" in meta else None,
    "damping": _floats(meta["joint_damping"]) if "joint_damping" in meta else None,
    "observations": [
      {"name": nm, "scale": scales[i], "history": int(hist[i]), "clip": clip_list[i] if i < len(clip_list) else None}
      for i, nm in enumerate(names)
    ],
    "command": {"name": meta.get("command_names", "twist").split(",")[0]},
    "source": {"mjlab_run_path": meta.get("run_path")},
  }


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("onnx", type=Path)
  ap.add_argument("--robot", required=True)
  ap.add_argument("--out", type=Path, required=True, help="output path without extension")
  ap.add_argument("--command-ranges", type=str, default=None, help='JSON, e.g. {"vx":[-1,1.5],"vy":[-0.5,0.5],"wz":[-1,1]}')
  args = ap.parse_args()
  model = onnx.load(str(args.onnx), load_external_data=True)
  cfg = config_from_mjlab_metadata(model, args.robot, args.out.name + ".onnx")
  if args.command_ranges:
    cfg["command"]["ranges"] = json.loads(args.command_ranges)
  args.out.parent.mkdir(parents=True, exist_ok=True)
  onnx.save_model(model, str(args.out.with_suffix(".onnx")), save_as_external_data=False)
  args.out.with_suffix(".json").write_text(json.dumps(cfg, indent=2))
  print(f"wrote {args.out}.onnx/.json: obs {cfg['obs_dim']} -> act {cfg['action_dim']}, terms {[o['name'] for o in cfg['observations']]}")


if __name__ == "__main__":
  main()
