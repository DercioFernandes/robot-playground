"""Headless check that a policy walks in a scene, using the exact files the browser loads.

This is also the reference implementation of the browser's observation builder
(src/sim/observations.ts): the two must agree term by term.

Usage:
  uv run python verify_policy.py --robot g1 --policy g1/mjlab_velocity_flat [--scene flat]
Exit code 0 = no fall and the commanded motion was tracked.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort

SIM = Path(__file__).resolve().parents[2] / "public" / "sim"


def load_vfs(scene: str, robot: str) -> tuple[str, dict[str, bytes]]:
  """Mirror src/sim/loader.ts: scene.xml + robot.xml + meshes + scene assets in one flat VFS."""
  scene_dir = SIM / "scenes" / scene
  manifest = json.loads((scene_dir / "scene.json").read_text())
  xml = (scene_dir / manifest["mjcf"]).read_text()
  assets: dict[str, bytes] = {"robot.xml": (SIM / "robots" / robot / "robot.xml").read_bytes()}
  for p in (SIM / "robots" / robot / robot).glob("*"):
    assets[f"{robot}/{p.name}"] = p.read_bytes()
  for rel in manifest.get("assets", []):
    assets[rel] = (scene_dir / rel).read_bytes()
  return xml, assets


def quat_rotate_inv(q: np.ndarray, v: np.ndarray) -> np.ndarray:
  w, x, y, z = q
  r = np.array(
    [
      [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
      [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
      [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ]
  )
  return r.T @ v


class Controller:
  def __init__(self, model: mujoco.MjModel, cfg: dict, sess: ort.InferenceSession):
    self.m, self.cfg, self.sess = model, cfg, sess
    self.qadr = np.array([model.joint(n).qposadr[0] for n in cfg["joint_names"]])
    self.vadr = np.array([model.joint(n).dofadr[0] for n in cfg["joint_names"]])
    self.act = np.array([model.actuator(n).id for n in cfg["joint_names"]])
    self.default = np.array(cfg["default_joint_pos"])
    self.scale = np.array(cfg["action_scale"])
    self.last = np.zeros(cfg["action_dim"], dtype=np.float32)
    self.cmd = np.zeros(3)
    self.free_q = 0  # free joint qpos address (robot is first body)
    self.sid = {n: model.sensor(n).id for n in ("imu_lin_vel", "imu_ang_vel")}
    self.hist: dict[str, list[np.ndarray]] = {}
    if cfg.get("stiffness"):
      for i, a in enumerate(self.act):
        kp, kd = cfg["stiffness"][i], cfg["damping"][i]
        model.actuator_gainprm[a, 0] = kp
        model.actuator_biasprm[a, 1] = -kp
        model.actuator_biasprm[a, 2] = -kd

  def sensor(self, d, name):
    s = self.sid[name]
    adr = self.m.sensor_adr[s]
    return d.sensordata[adr : adr + 3].copy()

  def term(self, d, name: str) -> np.ndarray:
    if name == "base_lin_vel":
      return self.sensor(d, "imu_lin_vel")
    if name == "base_ang_vel":
      return self.sensor(d, "imu_ang_vel")
    if name == "projected_gravity":
      return quat_rotate_inv(d.qpos[3:7], np.array([0.0, 0.0, -1.0]))
    if name in ("joint_pos", "joint_pos_rel"):
      return d.qpos[self.qadr] - self.default
    if name in ("joint_vel", "joint_vel_rel"):
      return d.qvel[self.vadr].copy()
    if name in ("actions", "last_action"):
      return self.last.astype(np.float64)
    if name in ("command", "velocity_commands", "generated_commands"):
      return self.cmd.copy()
    raise KeyError(f"unsupported observation term {name}")

  def observe(self, d) -> np.ndarray:
    parts = []
    for t in self.cfg["observations"]:
      v = self.term(d, t["name"]) * t["scale"]
      if t.get("clip"):
        v = np.clip(v, *t["clip"])
      h = t.get("history", 0)
      if h > 0:
        buf = self.hist.setdefault(t["name"], [v] * h)
        buf.pop(0)
        buf.append(v)
        v = np.concatenate(buf)
      parts.append(v)
    return np.concatenate(parts).astype(np.float32)[None]

  def step(self, d) -> float:
    obs = self.observe(d)
    t0 = time.perf_counter()
    a = self.sess.run([self.cfg["output_name"]], {self.cfg["input_name"]: obs})[0][0]
    dt = time.perf_counter() - t0
    self.last = a.astype(np.float32)
    d.ctrl[self.act] = self.default + self.scale * a
    return dt


def run(robot: str, policy: str, scene: str, seconds: float, plan: list[tuple[float, tuple[float, float, float]]],
        spawn: tuple[float, ...] | None = None) -> dict:
  xml, assets = load_vfs(scene, robot)
  model = mujoco.MjModel.from_xml_string(xml, assets)
  data = mujoco.MjData(model)
  key = model.key("home").id
  mujoco.mj_resetDataKeyframe(model, data, key)
  if spawn:
    x, y, yaw = spawn[:3]
    # Optional 4th value: floor level to stand on. Like RobotController.getSpawnHeightNear,
    # the ray then starts just above it, so a two-storey house doesn't spawn on the top slab.
    from_z = spawn[3] + 0.4 if len(spawn) > 3 else 5.0
    mujoco.mj_forward(model, data)
    geomid = np.zeros(1, dtype=np.int32)
    d = mujoco.mj_ray(model, data, np.array([x, y, from_z]), np.array([0, 0, -1.0]), np.array([1, 1, 0, 0, 0, 0], dtype=np.uint8), 1, -1, geomid)
    ground = from_z - d if d >= 0 else 0.0
    data.qpos[0:3] = [x, y, ground + data.qpos[2] + 0.02]
    data.qpos[3:7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
  cfg = json.loads((SIM / "policies" / f"{policy}.json").read_text())
  sess = ort.InferenceSession(str(SIM / "policies" / f"{policy}.onnx"))
  ctl = Controller(model, cfg, sess)
  decim = round(cfg["control_dt"] / model.opt.timestep)
  mujoco.mj_forward(model, data)
  n = int(seconds / cfg["control_dt"])
  z0 = data.qpos[2]
  minz, track = z0, []
  fell = False
  for k in range(n):
    t = k * cfg["control_dt"]
    ctl.cmd = np.array(next(c for (tt, c) in reversed(plan) if t >= tt))
    ctl.step(data)
    for _ in range(decim):
      mujoco.mj_step(model, data)
    z = data.qpos[2]
    minz = min(minz, z)
    up = quat_rotate_inv(data.qpos[3:7], np.array([0, 0, 1.0]))[2]
    if up < 0.5:
      fell = True
      break
    v_b = quat_rotate_inv(data.qpos[3:7], data.qvel[0:3])
    track.append((ctl.cmd[0], v_b[0], ctl.cmd[2], data.qvel[5]))
  tr = np.array(track)
  moving = tr[:, 0] > 0.1
  return dict(
    fell=fell,
    final_z=round(float(data.qpos[2]), 3),
    t_end=round(len(track) * cfg["control_dt"], 2),
    z0=round(float(z0), 3),
    min_z=round(float(minz), 3),
    final_xy=[round(float(x), 2) for x in data.qpos[:2]],
    mean_vx_when_cmd=round(float(tr[moving, 1].mean()), 3) if moving.any() else None,
    cmd_vx=round(float(tr[moving, 0].mean()), 3) if moving.any() else None,
  )


if __name__ == "__main__":
  ap = argparse.ArgumentParser()
  ap.add_argument("--robot", required=True)
  ap.add_argument("--policy", required=True)
  ap.add_argument("--scene", default="flat")
  ap.add_argument("--seconds", type=float, default=16.0)
  ap.add_argument("--spawn", type=str, default=None, help="x,y,yaw[,floor_z]")
  ap.add_argument("--forward", type=float, default=None, help="only walk straight at this speed after 1 s")
  args = ap.parse_args()
  plan = [(0.0, (0.0, 0.0, 0.0)), (2.0, (0.8, 0.0, 0.0)), (7.0, (0.5, 0.0, 0.6)), (10.0, (0.0, 0.3, 0.0)), (13.0, (0.0, 0.0, -0.8))]
  if args.forward is not None:
    plan = [(0.0, (0.0, 0.0, 0.0)), (1.0, (args.forward, 0.0, 0.0))]
  spawn = tuple(float(v) for v in args.spawn.split(",")) if args.spawn else None
  res = run(args.robot, args.policy, args.scene, args.seconds, plan, spawn)
  print(json.dumps(res))
  ok = not res["fell"] and res["mean_vx_when_cmd"] is not None and res["mean_vx_when_cmd"] > 0.3
  sys.exit(0 if ok else 1)
