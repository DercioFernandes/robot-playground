"""Write the Go2 placeholder policy sidecar.

diasAiMaster/unitree-go2-velocity-flat was exported by unitree_rl_mjlab without
mjlab ONNX metadata, so its contract is copied by hand from params/deploy.yaml.
Policy joint order = MJCF joint order (FL, FR, RL, RR); deploy.yaml's
joint_ids_map only maps that order onto the Unitree SDK order.

Usage: uv run python go2_policy_config.py <download_dir_with_policy.onnx>
"""

import json
import sys
from pathlib import Path

import onnx

src = Path(sys.argv[1])
out = Path(__file__).resolve().parents[2] / "public/sim/policies/go2"
out.mkdir(parents=True, exist_ok=True)
m = onnx.load(str(src / "policy.onnx"), load_external_data=True)
onnx.save_model(m, str(out / "unitree_rl_mjlab_velocity_flat.onnx"), save_as_external_data=False)
names = [f"{leg}_{part}_joint" for leg in ("FL", "FR", "RL", "RR") for part in ("hip", "thigh", "calf")]
cfg = {
  "format": "robot-playground/policy@1",
  "robot": "go2",
  "onnx": "unitree_rl_mjlab_velocity_flat.onnx",
  "input_name": m.graph.input[0].name,
  "output_name": m.graph.output[0].name,
  "obs_dim": 45,
  "action_dim": 12,
  "control_dt": 0.02,
  "joint_names": names,
  "default_joint_pos": [-0.1, 0.9, -1.8, 0.1, 0.9, -1.8, -0.1, 0.9, -1.8, 0.1, 0.9, -1.8],
  "action_scale": [0.5] * 12,
  "stiffness": [20, 20, 40] * 4,
  "damping": [1, 1, 2] * 4,
  "observations": [
    {"name": n, "scale": 1.0, "history": 0, "clip": None}
    for n in ["base_ang_vel", "projected_gravity", "velocity_commands", "joint_pos_rel", "joint_vel_rel", "last_action"]
  ],
  "command": {"name": "base_velocity", "ranges": {"vx": [-1.0, 1.5], "vy": [-0.6, 0.6], "wz": [-1.0, 1.0]}},
  "source": {"huggingface": "diasAiMaster/unitree-go2-velocity-flat", "note": "hand-written from params/deploy.yaml"},
}
(out / "unitree_rl_mjlab_velocity_flat.json").write_text(json.dumps(cfg, indent=2))
print("wrote", out)
