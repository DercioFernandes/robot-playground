"""Export the "Watch Your Step" (FPM) G1 policy for the browser.

Source: https://github.com/leggedrobotics/foothold-prediction-model (MIT, commit 284555b),
`demo/model_30000.pt` (rsl_rl actor-critic) and `demo/foot_model_29502.pt` (TorchScript
foothold prediction model). The README calls these the demonstration checkpoints, not
the final trained policy.

Writes, into --out (public/sim/policies/g1/):
  fpm_g1.onnx            actor 201 -> 512 -> 256 -> 128 -> 29 (ELU), input "obs", output "actions"
  fpm_g1_foot_model.json the FPM's weights (float32, base64) for the TypeScript forward pass
                         in src/sim/foothold.ts: x -> (x - mean) / std -> Linear 70x128 ->
                         LayerNorm -> LeakyReLU(0.1) -> Linear 128x128 -> LayerNorm ->
                         LeakyReLU(0.1) -> Linear 128x4
and, to --testvec, reference inputs/outputs (torch) for tools/fpm-check.mjs.

  fpm_g1.json            policy sidecar (robot-playground/policy@1 + a "foothold" block)

The TorchScript FPM is read without executing it: the archive's tensors are raw
little-endian float32 storages, and `data.pkl` maps them (0 in_mean, 1 in_std, 2/3
net.0, 4/5 net.1 LayerNorm, 6/7 net.3, 8/9 net.4 LayerNorm, 10/11 net.6). Checked by
disassembling data.pkl with pickletools.

Needs torch + onnx + onnxruntime, which tools/model-prep does not pin. Run it from a
throwaway venv:
  uv venv .venv-fpm && uv pip install --python .venv-fpm torch --index-url https://download.pytorch.org/whl/cpu
  uv pip install --python .venv-fpm onnx onnxruntime numpy
  .venv-fpm/Scripts/python -I fpm_export.py --repo <clone> --out ../../public/sim/policies/g1
"""

from __future__ import annotations

import argparse
import base64
import json
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from torch import nn


def load_actor(path: Path) -> nn.Sequential:
  ck = torch.load(path, map_location="cpu", weights_only=True)
  sd = ck["model_state_dict"]
  actor = nn.Sequential(
    nn.Linear(201, 512), nn.ELU(), nn.Linear(512, 256), nn.ELU(), nn.Linear(256, 128), nn.ELU(), nn.Linear(128, 29)
  )
  actor.load_state_dict({k[len("actor.") :]: v for k, v in sd.items() if k.startswith("actor.")})
  if any(k.startswith(("actor_obs_normalizer", "obs_normalizer")) for k in sd):
    raise SystemExit("checkpoint has an observation normalizer; fold it into the ONNX")
  return actor.eval()


FPM_TENSORS = [
  ("in_mean", (70,)), ("in_std", (70,)),
  ("l0.w", (128, 70)), ("l0.b", (128,)), ("ln0.w", (128,)), ("ln0.b", (128,)),
  ("l1.w", (128, 128)), ("l1.b", (128,)), ("ln1.w", (128,)), ("ln1.b", (128,)),
  ("l2.w", (4, 128)), ("l2.b", (4,)),
]


def load_fpm(path: Path) -> dict[str, np.ndarray]:
  z = zipfile.ZipFile(path)
  root = z.namelist()[0].split("/")[0]
  assert z.read(f"{root}/byteorder").decode().strip() == "little"
  out = {}
  for i, (name, shape) in enumerate(FPM_TENSORS):
    a = np.frombuffer(z.read(f"{root}/data/{i}"), dtype="<f4")
    assert a.size == int(np.prod(shape)), (name, a.size, shape)
    out[name] = a.reshape(shape).copy()
  return out


class Fpm(nn.Module):
  def __init__(self, t: dict[str, np.ndarray]):
    super().__init__()
    self.t = {k: torch.from_numpy(v) for k, v in t.items()}

  def forward(self, x):
    t = self.t
    h = (x - t["in_mean"]) / t["in_std"]
    h = nn.functional.linear(h, t["l0.w"], t["l0.b"])
    h = nn.functional.leaky_relu(nn.functional.layer_norm(h, [128], t["ln0.w"], t["ln0.b"], 1e-5), 0.1)
    h = nn.functional.linear(h, t["l1.w"], t["l1.b"])
    h = nn.functional.leaky_relu(nn.functional.layer_norm(h, [128], t["ln1.w"], t["ln1.b"], 1e-5), 0.1)
    return nn.functional.linear(h, t["l2.w"], t["l2.b"])


# fpm/assets/__init__.py: kp = armature * (10 Hz * 2 pi)^2, kd = 2 * 2.0 * armature * omega.
OMEGA = 10 * 2.0 * 3.1415926535
ARM = {"5020": 0.003609725, "7520_14": 0.010177520, "7520_22": 0.025101925, "4010": 0.00425}


def joint_motor(j: str) -> tuple[float, float]:
  """(armature, effort) per joint, as in the FPM training config."""
  if re.search(r"hip_pitch|hip_yaw", j): return ARM["7520_14"], 88.0
  if re.search(r"hip_roll|knee", j): return ARM["7520_22"], 139.0
  if re.search(r"ankle", j): return 2 * ARM["5020"], 50.0
  if j in ("waist_roll_joint", "waist_pitch_joint"): return 2 * ARM["5020"], 50.0
  if j == "waist_yaw_joint": return ARM["7520_14"], 88.0
  if re.search(r"wrist_(pitch|yaw)", j): return ARM["4010"], 5.0
  return ARM["5020"], 25.0  # shoulders, elbows, wrist roll


DEFAULT_POS = {
  r".*_hip_pitch_joint": -0.18, r".*_knee_joint": 0.40, r".*_ankle_pitch_joint": -0.22, r".*_elbow_joint": 0.6,
  r"left_shoulder_roll_joint": 0.2, r"left_shoulder_pitch_joint": 0.2,
  r"right_shoulder_roll_joint": -0.2, r"right_shoulder_pitch_joint": 0.2,
}


def isaac_joint_order(mjcf: Path) -> list[str]:
  """Isaac Lab orders articulation joints breadth-first over the kinematic tree."""
  root = ET.parse(mjcf).getroot()
  pelvis = next(b for b in root.iter("body") if b.get("name") == "pelvis")
  order, level = [], [pelvis]
  while level:
    nxt = []
    for b in level:
      for c in b.findall("body"):
        js = [j.get("name") for j in c.findall("joint") if j.get("type", "hinge") == "hinge"]
        order += js
        nxt.append(c)
    level = nxt
  return order


def policy_json(joints: list[str]) -> dict:
  arm = [joint_motor(j)[0] for j in joints]
  default = []
  for j in joints:
    v = 0.0
    for pat, val in DEFAULT_POS.items():
      if re.fullmatch(pat, j):
        v = val
    default.append(v)
  r = lambda x: round(x, 4)
  term = lambda name, scale=1.0, clip=None: {"name": name, "scale": scale, "history": 0, "clip": clip}
  return {
    "format": "robot-playground/policy@1",
    "robot": "g1",
    "onnx": "fpm_g1.onnx",
    "input_name": "obs",
    "output_name": "actions",
    "obs_dim": 201,
    "action_dim": 29,
    "control_dt": 0.02,
    "joint_names": joints,
    "default_joint_pos": default,
    "action_scale": [0.25] * len(joints),
    "stiffness": [r(a * OMEGA**2) for a in arm],
    "damping": [r(2 * 2.0 * a * OMEGA) for a in arm],
    "observations": [
      term("base_lin_vel"), term("base_ang_vel", 0.2), term("projected_gravity"), term("velocity_commands"),
      term("joint_pos"), term("joint_vel", 0.05), term("actions", clip=[-10.0, 10.0]),
      term("foothold_scan", clip=[-1.0, 1.0]),
    ],
    "command": {"name": "base_velocity", "ranges": {"vx": [-1.0, 1.0], "vy": [-0.5, 0.5], "wz": [-1.0, 1.0]}},
    "foothold": {
      "model": "fpm_g1_foot_model.json", "frame_body": "torso_link", "imu_site": "imu_in_pelvis",
      "resolution": 0.05, "size": [1.6, 1.0], "patch": 7, "offset": 0.5,
    },
    "source": {
      "repo": "https://github.com/leggedrobotics/foothold-prediction-model",
      "commit": "284555b", "checkpoint": "demo/model_30000.pt + demo/foot_model_29502.pt",
      "license": "MIT", "paper": "Watch Your Step: Anticipated Perception for Humanoid Locomotion (Heyrman et al., 2026)",
      "note": "Demonstration checkpoint, not the authors' final policy.",
    },
  }


def b64(a: np.ndarray) -> str:
  return base64.b64encode(np.ascontiguousarray(a, dtype="<f4").tobytes()).decode()


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--repo", type=Path, required=True)
  ap.add_argument("--out", type=Path, required=True)
  ap.add_argument("--mjcf", type=Path, default=Path(__file__).parents[2] / "public/sim/robots/g1/robot.xml")
  ap.add_argument("--testvec", type=Path, required=True, help="where to write reference vectors (not shipped)")
  args = ap.parse_args()
  out: Path = args.out
  actor = load_actor(args.repo / "demo" / "model_30000.pt")
  fpm_t = load_fpm(args.repo / "demo" / "foot_model_29502.pt")

  onnx_path = out / "fpm_g1.onnx"
  torch.onnx.export(
    actor, torch.zeros(1, 201), str(onnx_path), input_names=["obs"], output_names=["actions"],
    opset_version=17, dynamo=False, dynamic_axes={"obs": {0: "batch"}, "actions": {0: "batch"}},
  )
  fpm_json = {
    "format": "robot-playground/fpm@1",
    "source": "leggedrobotics/foothold-prediction-model demo/foot_model_29502.pt (MIT)",
    "in": 70, "out": 4, "hidden": 128, "negative_slope": 0.1, "eps": 1e-5,
    "tensors": {k: {"shape": list(v.shape), "f32": b64(v)} for k, v in fpm_t.items()},
  }
  (out / "fpm_g1_foot_model.json").write_text(json.dumps(fpm_json))

  # Reference vectors: plausible ranges for each input block.
  rng = np.random.default_rng(0)
  n = 8
  obs = rng.normal(0, 0.3, size=(n, 201)).astype(np.float32)
  obs[:, 99:] = rng.uniform(-0.6, 0.6, size=(n, 102))
  fin = rng.normal(0, 0.4, size=(n, 70)).astype(np.float32)
  with torch.no_grad():
    act = actor(torch.from_numpy(obs)).numpy()
    foot = Fpm(fpm_t)(torch.from_numpy(fin)).numpy()
  sess = ort.InferenceSession(str(onnx_path))
  act_ort = sess.run(None, {"obs": obs})[0]
  print("onnx vs torch max abs diff:", float(np.abs(act_ort - act).max()))
  testvec = {"obs": obs.tolist(), "actions": act.tolist(), "fpm_in": fin.tolist(), "fpm_out": foot.tolist()}
  args.testvec.write_text(json.dumps(testvec))
  # Sanity: FPM on a standing-still state (zeros = default pose) should put feet near (0, +-0.1).
  with torch.no_grad():
    still = torch.zeros(1, 70)
    still[0, 8] = -1.0  # projected gravity z
    print("FPM standing:", Fpm(fpm_t)(still).numpy().round(3).tolist())
  joints = isaac_joint_order(args.mjcf)
  assert len(joints) == 29, joints
  (out / "fpm_g1.json").write_text(json.dumps(policy_json(joints), indent=2) + "\n")
  print("joint order:", joints)
  print("wrote", onnx_path, out / "fpm_g1_foot_model.json")


if __name__ == "__main__":
  main()
