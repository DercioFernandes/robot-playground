"""Build browser-ready robot MJCF bundles that match the mjlab training setup.

The robot files are written to ``public/sim/robots/<id>/``:

* ``robot.xml``  a self-contained <mujoco> model meant to be <include>d by a scene.
  Mesh paths are written relative to the VFS root (``<id>/<mesh>.stl``).
* ``<id>/*.stl`` simplified visual meshes (binary STL). Visual meshes have
  density 0 in both robots, so simplifying them does not change the physics.

Actuators mirror mjlab's ``BuiltinPositionActuatorCfg`` (a ``<position>`` actuator
with ``gainprm[0]=kp``, ``biasprm=[0,-kp,-kd]``, unlimited ctrl, ``forcerange``
at the effort limit, joint ``armature``). Collision settings mirror mjlab's
``FULL_COLLISION`` for each robot. Source XMLs come from:

* G1:  mujocolab/mjlab ``src/mjlab/asset_zoo/robots/unitree_g1`` (Apache-2.0,
  meshes BSD-3-Clause Unitree) - see g1_constants.py.
* Go2: unitreerobotics/unitree_rl_mjlab ``src/assets/robots/unitree_go2``
  (Apache-2.0, meshes BSD-3-Clause Unitree) - see go2_constants.py.
"""

from __future__ import annotations

import math
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path

import fast_simplification
import mujoco
import numpy as np


# ---------------------------------------------------------------------------
# Actuator tables (ported from mjlab / unitree_rl_mjlab constants)
# ---------------------------------------------------------------------------


def _reflected_inertia_two_stage(rotor: tuple[float, float, float], gears: tuple[float, float, float]) -> float:
  # mjlab.utils.actuator.reflected_inertia_from_two_stage_planetary
  r1, r2, r3 = rotor
  _, g2, g3 = gears
  return r1 * (g2 * g3) ** 2 + r2 * g3**2 + r3


@dataclass
class ActuatorGroup:
  patterns: tuple[str, ...]
  kp: float
  kd: float
  effort: float
  armature: float


def _g1_groups() -> list[ActuatorGroup]:
  arm_5020 = _reflected_inertia_two_stage((0.139e-4, 0.017e-4, 0.169e-4), (1, 1 + 46 / 18, 1 + 56 / 16))
  arm_7520_14 = _reflected_inertia_two_stage((0.489e-4, 0.098e-4, 0.533e-4), (1, 4.5, 1 + 48 / 22))
  arm_7520_22 = _reflected_inertia_two_stage((0.489e-4, 0.109e-4, 0.738e-4), (1, 4.5, 5))
  arm_4010 = _reflected_inertia_two_stage((0.068e-4, 0.0, 0.0), (1, 5, 5))
  w = 10 * 2.0 * 3.1415926535
  zeta = 2.0

  def g(patterns, arm, effort, mult=1.0):
    return ActuatorGroup(
      patterns, kp=arm * w**2 * mult, kd=2 * zeta * arm * w * mult, effort=effort * mult, armature=arm * mult
    )

  return [
    g((r".*_elbow_joint", r".*_shoulder_pitch_joint", r".*_shoulder_roll_joint", r".*_shoulder_yaw_joint", r".*_wrist_roll_joint"), arm_5020, 25.0),
    g((r".*_hip_pitch_joint", r".*_hip_yaw_joint", r"waist_yaw_joint"), arm_7520_14, 88.0),
    g((r".*_hip_roll_joint", r".*_knee_joint"), arm_7520_22, 139.0),
    g((r".*_wrist_pitch_joint", r".*_wrist_yaw_joint"), arm_4010, 5.0),
    g((r"waist_pitch_joint", r"waist_roll_joint"), arm_5020, 25.0, mult=2.0),
    g((r".*_ankle_pitch_joint", r".*_ankle_roll_joint"), arm_5020, 25.0, mult=2.0),
  ]


def _go2_groups() -> list[ActuatorGroup]:
  return [
    ActuatorGroup((r".*hip_.*",), 20.0, 1.0, 23.5, 0.01),
    ActuatorGroup((r".*thigh_.*",), 20.0, 1.0, 23.5, 0.01),
    ActuatorGroup((r".*calf_.*",), 40.0, 2.0, 45.0, 0.02),
  ]


@dataclass
class CollisionRule:
  """mjlab CollisionCfg, reduced to what the two robots use."""

  geom_regex: str
  contype: int
  conaffinity: int
  foot_regex: str
  foot_friction: float = 0.6
  foot_solimp: tuple[float, float, float] | None = None


@dataclass
class RobotDef:
  id: str
  source_xml: Path
  groups: list[ActuatorGroup]
  collision: CollisionRule
  init_pos: tuple[float, float, float]
  init_joint_pos: dict[str, float]
  root_body: str
  mesh_keep: float = 0.35  # fraction of triangles kept by the simplifier
  extra: dict = field(default_factory=dict)


def robot_defs(src_root: Path) -> dict[str, RobotDef]:
  return {
    "g1": RobotDef(
      id="g1",
      source_xml=src_root / "mjlab/src/mjlab/asset_zoo/robots/unitree_g1/xmls/g1.xml",
      groups=_g1_groups(),
      collision=CollisionRule(
        geom_regex=r".*_collision", contype=1, conaffinity=1, foot_regex=r"^(left|right)_foot[1-7]_collision$"
      ),
      init_pos=(0.0, 0.0, 0.76),
      init_joint_pos={
        r".*_hip_pitch_joint": -0.312,
        r".*_knee_joint": 0.669,
        r".*_ankle_pitch_joint": -0.363,
        r".*_elbow_joint": 0.6,
        r"left_shoulder_roll_joint": 0.2,
        r"left_shoulder_pitch_joint": 0.2,
        r"right_shoulder_roll_joint": -0.2,
        r"right_shoulder_pitch_joint": 0.2,
      },
      root_body="pelvis",
    ),
    "go2": RobotDef(
      id="go2",
      source_xml=src_root / "unitree_rl_mjlab/src/assets/robots/unitree_go2/xmls/go2.xml",
      groups=_go2_groups(),
      collision=CollisionRule(
        geom_regex=r".*_collision",
        contype=1,
        conaffinity=0,
        foot_regex=r"^[FR][LR]_foot_collision$",
        foot_solimp=(0.9, 0.95, 0.023),
      ),
      init_pos=(0.0, 0.0, 0.32),
      init_joint_pos={r".*thigh_joint": 0.9, r".*calf_joint": -1.8, r".*R_hip_joint": 0.1, r".*L_hip_joint": -0.1},
      root_body="base_link",
      mesh_keep=0.45,
    ),
  }


# ---------------------------------------------------------------------------
# Mesh IO + simplification
# ---------------------------------------------------------------------------


def _read_mesh(path: Path) -> tuple[np.ndarray, np.ndarray]:
  suffix = path.suffix.lower()
  if suffix == ".stl":
    data = path.read_bytes()
    if data[:5].lower() == b"solid" and b"facet" in data[:512]:
      verts = [tuple(map(float, l.split()[1:4])) for l in data.decode(errors="ignore").splitlines() if l.strip().startswith("vertex")]
      v = np.array(verts, dtype=np.float32)
    else:
      n = struct.unpack("<I", data[80:84])[0]
      rec = np.frombuffer(data, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), count=n, offset=84)
      v = rec["v"].reshape(-1, 3)
    # weld duplicate vertices so the simplifier sees a connected surface
    uniq, inv = np.unique(np.round(v, 6), axis=0, return_inverse=True)
    return uniq.astype(np.float32), inv.reshape(-1, 3).astype(np.int64)
  if suffix == ".obj":
    vs, fs = [], []
    for line in path.read_text(errors="ignore").splitlines():
      if line.startswith("v "):
        vs.append([float(x) for x in line.split()[1:4]])
      elif line.startswith("f "):
        idx = [int(tok.split("/")[0]) for tok in line.split()[1:]]
        idx = [i - 1 if i > 0 else len(vs) + i for i in idx]
        for k in range(1, len(idx) - 1):
          fs.append([idx[0], idx[k], idx[k + 1]])
    v = np.asarray(vs, dtype=np.float32)
    f = np.asarray(fs, dtype=np.int64)
    # weld duplicates (OBJ splits vertices on UV/normal seams), else simplification cracks
    uniq, inv = np.unique(np.round(v, 6), axis=0, return_inverse=True)
    return uniq.astype(np.float32), inv.reshape(-1)[f]
  raise ValueError(f"unsupported mesh {path}")


def _write_stl(path: Path, v: np.ndarray, f: np.ndarray) -> None:
  tri = v[f]
  n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
  n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
  rec = np.zeros(len(f), dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
  rec["n"] = n
  rec["v"] = tri
  path.parent.mkdir(parents=True, exist_ok=True)
  with path.open("wb") as fh:
    fh.write(b"robot-playground simplified mesh".ljust(80, b" "))
    fh.write(struct.pack("<I", len(f)))
    fh.write(rec.tobytes())


def simplify_mesh(src: Path, dst: Path, keep: float) -> tuple[int, int]:
  v, f = _read_mesh(src)
  n0 = len(f)
  if n0 > 400:
    v2, f2 = fast_simplification.simplify(v, f.astype(np.int32), target_reduction=1.0 - keep)
    if len(f2) > 50:
      v, f = v2.astype(np.float32), f2.astype(np.int64)
  _write_stl(dst, v, f)
  return n0, len(f)


# ---------------------------------------------------------------------------
# Spec editing
# ---------------------------------------------------------------------------


def _match(name: str, patterns) -> bool:
  return any(re.fullmatch(p, name) for p in patterns)


def build_robot(defn: RobotDef, out_dir: Path) -> dict:
  """Write ``out_dir/robot.xml`` and simplified meshes; return a summary."""
  spec = mujoco.MjSpec.from_file(str(defn.source_xml))
  src_mesh_dir = defn.source_xml.parent / (spec.meshdir or "")

  # Meshes: simplify and repoint to "<id>/<name>.stl" (VFS-relative).
  mesh_stats = []
  for mesh in spec.meshes:
    src = src_mesh_dir / mesh.file
    name = Path(mesh.file).stem + ".stl"
    n0, n1 = simplify_mesh(src, out_dir / defn.id / name, defn.mesh_keep)
    mesh_stats.append((mesh.file, n0, n1))
    mesh.file = f"{defn.id}/{name}"
  spec.meshdir = str(out_dir.resolve()) + "/"  # for compiling here; reset before writing

  # Actuators: drop any existing, add mjlab-style position actuators in joint order.
  for act in list(spec.actuators):
    spec.delete(act)
  joint_order = [j.name for j in spec.joints if j.type != mujoco.mjtJoint.mjJNT_FREE]
  table = {}
  for jname in joint_order:
    grp = next((g for g in defn.groups if _match(jname, g.patterns)), None)
    if grp is None:
      continue
    j = spec.joint(jname)
    j.armature = grp.armature
    a = spec.add_actuator(name=jname, target=jname)
    a.trntype = mujoco.mjtTrn.mjTRN_JOINT
    a.dyntype = mujoco.mjtDyn.mjDYN_NONE
    a.gaintype = mujoco.mjtGain.mjGAIN_FIXED
    a.biastype = mujoco.mjtBias.mjBIAS_AFFINE
    a.gainprm[0] = grp.kp
    a.biasprm[1] = -grp.kp
    a.biasprm[2] = -grp.kd
    a.inheritrange = 0.0
    a.ctrllimited = False
    a.forcelimited = True
    a.forcerange[:] = [-grp.effort, grp.effort]
    table[jname] = dict(kp=grp.kp, kd=grp.kd, effort=grp.effort, armature=grp.armature)

  # Collisions (mjlab CollisionCfg semantics).
  c = defn.collision
  for geom in spec.geoms:
    if not geom.name or not re.fullmatch(c.geom_regex, geom.name):
      continue
    geom.contype = c.contype
    geom.conaffinity = c.conaffinity
    if re.fullmatch(c.foot_regex, geom.name):
      geom.condim = 3
      geom.priority = 1
      geom.friction[0] = c.foot_friction
      if c.foot_solimp:
        geom.solimp[:3] = c.foot_solimp
    else:
      geom.condim = 1
      geom.priority = 0

  # Home keyframe = mjlab init_state.
  model = spec.compile()
  qpos = model.qpos0.copy()
  qpos[0:3] = defn.init_pos
  qpos[3:7] = [1, 0, 0, 0]
  for jname in joint_order:
    for pat, val in defn.init_joint_pos.items():
      if re.fullmatch(pat, jname):
        qpos[model.joint(jname).qposadr[0]] = val
  for k in list(spec.keys):
    spec.delete(k)
  key = spec.add_key(name="home", qpos=qpos.tolist())
  ctrl = [qpos[model.joint(j).qposadr[0]] for j in joint_order if j in table]
  key.ctrl = ctrl

  # Drop the robot's own <option>/<visual>; the scene owns those.
  xml = spec.to_xml()  # compiler tag (with the absolute meshdir) is stripped below
  xml = re.sub(r"<compiler[^>]*/>", "", xml)
  xml = re.sub(r"<option[^>]*/>|<option[^>]*>.*?</option>", "", xml, flags=re.S)
  xml = re.sub(r"<size[^>]*/>", "", xml)
  out_dir.mkdir(parents=True, exist_ok=True)
  (out_dir / "robot.xml").write_text(xml, encoding="utf-8")
  return dict(joints=joint_order, actuators=table, meshes=mesh_stats, home_qpos=qpos.tolist())


def scene_header(timestep: float = 0.005) -> str:
  """mjlab velocity task sim settings (SimulationCfg / MujocoCfg)."""
  return (
    f'<compiler angle="radian" autolimits="true"/>\n'
    f'  <option timestep="{timestep}" iterations="10" ls_iterations="20" integrator="implicitfast" cone="pyramidal" impratio="1"/>\n'
  )


if __name__ == "__main__":
  import argparse
  import json

  ap = argparse.ArgumentParser()
  ap.add_argument("--src", type=Path, required=True, help="folder holding mjlab/ and unitree_rl_mjlab/ clones")
  ap.add_argument("--out", type=Path, required=True, help="public/sim/robots")
  args = ap.parse_args()
  for rid, d in robot_defs(args.src).items():
    info = build_robot(d, args.out / rid)
    tri0 = sum(m[1] for m in info["meshes"])
    tri1 = sum(m[2] for m in info["meshes"])
    print(f"{rid}: {len(info['joints'])} joints, {len(info['actuators'])} actuators, triangles {tri0} -> {tri1}")
    (args.out / rid / "build_info.json").write_text(json.dumps(info, indent=1))
    meshes = sorted(p.name for p in (args.out / rid / rid).glob("*.stl"))
    (args.out / rid / "manifest.json").write_text(json.dumps({"id": rid, "meshes": meshes}, indent=1))
