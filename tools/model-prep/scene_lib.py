"""Shared scene-building helpers (SceneBuilder, glTF prop placement). Used by house.py and park.py."""

from __future__ import annotations

import argparse
import json
import math
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[2] / "public" / "sim" / "scenes"

HEADER = """<mujoco model="{name}">
  <compiler angle="radian" autolimits="true"/>
  <!-- mjlab velocity task settings: 5 ms step, implicitfast, pyramidal cones -->
  <option timestep="0.005" iterations="10" ls_iterations="20" integrator="implicitfast" cone="pyramidal" impratio="1"/>
  <size memory="96M"/>
  <include file="robot.xml"/>
"""


@dataclass
class SceneBuilder:
  name: str
  materials: dict[str, str] = field(default_factory=dict)
  geoms: list[str] = field(default_factory=list)
  assets: list[str] = field(default_factory=list)
  props: list[dict] = field(default_factory=list)
  _n: int = 0

  def mat(self, name: str, rgba: str) -> str:
    self.materials[name] = rgba
    return name

  def box(self, prefix: str, center, half, material: str, yaw: float = 0.0, group: int = 0, collide: bool = True,
          euler: tuple[float, float, float] | None = None) -> None:
    self._n += 1
    cx, cy, cz = center
    hx, hy, hz = half
    if euler:
      q = f' euler="{euler[0]:.4f} {euler[1]:.4f} {euler[2]:.4f}"'
    else:
      q = f' euler="0 0 {yaw:.4f}"' if yaw else ""
    col = "" if collide else ' contype="0" conaffinity="0"'
    self.geoms.append(
      f'    <geom name="{prefix}_{self._n}" type="box" pos="{cx:.3f} {cy:.3f} {cz:.3f}" size="{hx:.3f} {hy:.3f} {hz:.3f}"{q} material="{material}" group="{group}"{col}/>'
    )

  def cyl(self, prefix: str, center, radius: float, half_h: float, material: str, group: int = 0, collide: bool = True) -> None:
    self._n += 1
    cx, cy, cz = center
    col = "" if collide else ' contype="0" conaffinity="0"'
    self.geoms.append(
      f'    <geom name="{prefix}_{self._n}" type="cylinder" pos="{cx:.3f} {cy:.3f} {cz:.3f}" size="{radius:.3f} {half_h:.3f}" material="{material}" group="{group}"{col}/>'
    )

  def box_minmax(self, prefix: str, lo, hi, material: str, **kw) -> None:
    c = [(a + b) / 2 for a, b in zip(lo, hi)]
    h = [(b - a) / 2 for a, b in zip(lo, hi)]
    if min(h) <= 0:
      return
    self.box(prefix, c, h, material, **kw)

  def write(self, out_dir: Path, extra_world: str = "", extra_assets: str = "") -> None:
    mats = "\n".join(f'    <material name="{k}" rgba="{v}"/>' for k, v in self.materials.items())
    xml = HEADER.format(name=self.name)
    xml += f"  <asset>\n{mats}\n{extra_assets}  </asset>\n"
    xml += '  <worldbody>\n    <light name="sun" pos="0 0 12" dir="0.3 0.4 -1" directional="true"/>\n'
    xml += extra_world + "\n".join(self.geoms) + "\n  </worldbody>\n</mujoco>\n"
    out_dir.mkdir(parents=True, exist_ok=True)
    write_atomic(out_dir / "scene.xml", xml)


def write_atomic(path: Path, text: str) -> None:
  """Write via temp file + rename so a watching dev server never sees a half-written file."""
  import os
  tmp = path.with_name(path.name + ".tmp")
  tmp.write_text(text, encoding="utf-8")
  os.replace(tmp, path)


# ---------------------------------------------------------------------------
# KayKit props (CC0, Kay Lousberg). Native units are ~1.33x real; we use 0.75.
# ---------------------------------------------------------------------------

PROP_SCALE = 0.75


def gltf_bounds(path: Path) -> tuple[list[float], list[float]]:
  g = json.loads(path.read_text())
  mn, mx = [1e9] * 3, [-1e9] * 3
  for m in g["meshes"]:
    for p in m["primitives"]:
      a = g["accessors"][p["attributes"]["POSITION"]]
      mn = [min(x, y) for x, y in zip(mn, a["min"])]
      mx = [max(x, y) for x, y in zip(mx, a["max"])]
  return mn, mx


class PropLibrary:
  """Visual glTF props + invisible box colliders.

  Two kinds of source:
  * KayKit single-file models (``place``), all sharing one texture atlas;
  * multi-file glTF folders (``place_model``): ``<models>/<id>/<id>.gltf`` + .bin + textures/,
    e.g. Poly Haven downloads from fetch_polyhaven.py. Real-world units (metres).
  """

  def __init__(self, src: Path | None, dst: Path, models: Path | None = None):
    self.src = src
    self.dst = dst
    self.models = models
    self.used: set[str] = set()
    self.used_models: set[str] = set()
    # placed footprints for overlap linting: dict(name, floor, cx, cy, hx, hy, yaw, z0, z1)
    self.footprints: list[dict] = []
    dst.mkdir(parents=True, exist_ok=True)

  def place(self, b: SceneBuilder, name: str, x: float, y: float, z: float, yaw: float, floor: str,
            collide: bool = True, height_cap: float | None = None) -> None:
    """Put a KayKit model with its footprint centered at (x, y) on a floor at height z.

    glTF is y-up with +z toward the viewer; the renderer stands it up so glTF x -> world x
    and glTF z -> world -y (before yaw)."""
    path = self.src / f"{name}.gltf"
    mn, mx = gltf_bounds(path)
    s = PROP_SCALE
    # glTF center in world (pre-yaw): gx -> x, gz -> -y, gy -> z
    cx, cy = (mn[0] + mx[0]) / 2 * s, -(mn[2] + mx[2]) / 2 * s
    c, si = math.cos(yaw), math.sin(yaw)
    ox, oy = c * cx - si * cy, si * cx + c * cy
    origin = (x - ox, y - oy, z - mn[1] * s)
    self.used.add(name)
    b.props.append({"url": f"props/{name}.gltf", "pos": [round(v, 3) for v in origin], "yaw": round(yaw, 4), "scale": s, "floor": floor})
    if collide:
      hx, hy = (mx[0] - mn[0]) / 2 * s, (mx[2] - mn[2]) / 2 * s
      h = (mx[1] - mn[1]) * s
      if height_cap:
        h = min(h, height_cap)
      prefix = "f2_prop" if floor == "f2" else "f1_prop"
      # invisible collider (group 1 is drawn by nothing; MJCF rgba alpha 0 keeps it hidden)
      b.box(prefix, (x, y, z + h / 2), (hx * 0.92, hy * 0.92, h / 2), "collider", yaw=yaw, group=1)

  # -- multi-file glTF folders ------------------------------------------------------------

  def model_bounds(self, model: str) -> tuple[list[float], list[float]]:
    return gltf_bounds_nodes(self.models / model / f"{model}.gltf")

  def model_size(self, model: str) -> tuple[float, float, float]:
    """(width along glTF x, depth along glTF z, height along glTF y) in metres, unscaled."""
    mn, mx = self.model_bounds(model)
    return mx[0] - mn[0], mx[2] - mn[2], mx[1] - mn[1]

  def place_model(self, b: SceneBuilder, model: str, x: float, y: float, z: float, face: float, floor: str,
                  scale: float = 1.0, fit: tuple[str, float] | None = None, collide: bool = True,
                  collider_h: float | None = None, shrink: float = 0.96, label: str | None = None,
                  lint: bool = True, group: str | None = None) -> dict:
    """Place a glTF folder model with its footprint centred at (x, y), standing on z.

    ``face`` is the world direction (radians, 0 = +x, pi/2 = +y) the model's front looks at.
    The glTF front is +Z (Blender -Y export); the renderer maps glTF z -> world -y, so a model
    with yaw 0 faces world -y and yaw = face + pi/2.
    ``fit=("w"|"d"|"h", metres)`` picks a uniform scale so that dimension matches.
    Returns the placed footprint (world half extents after yaw)."""
    mn, mx = self.model_bounds(model)
    dims = {"w": mx[0] - mn[0], "d": mx[2] - mn[2], "h": mx[1] - mn[1]}
    s = scale if not fit else fit[1] / dims[fit[0]]
    yaw = _wrap(face + math.pi / 2)
    cx, cy = (mn[0] + mx[0]) / 2 * s, -(mn[2] + mx[2]) / 2 * s
    c, si = math.cos(yaw), math.sin(yaw)
    ox, oy = c * cx - si * cy, si * cx + c * cy
    origin = (x - ox, y - oy, z - mn[1] * s)
    self.used_models.add(model)
    b.props.append({"url": f"props/{model}/{model}.gltf", "pos": [round(v, 4) for v in origin],
                    "yaw": round(yaw, 4), "scale": round(s, 4), "floor": floor})
    hx, hy, h = dims["w"] / 2 * s, dims["d"] / 2 * s, dims["h"] * s
    fp = dict(name=label or model, floor=floor, cx=x, cy=y, hx=hx, hy=hy, yaw=yaw, z0=z, z1=z + h, group=group)
    if lint:
      self.footprints.append(fp)
    if collide:
      ch = min(h, collider_h) if collider_h else h
      prefix = "f2_prop" if floor == "f2" else "f1_prop"
      b.box(prefix, (x, y, z + ch / 2), (hx * shrink, hy * shrink, ch / 2), "collider", yaw=yaw, group=1)
    return fp

  def copy(self) -> None:
    if self.used:
      files = {"furniturebits_texture.png"}
      for n in self.used:
        files |= {f"{n}.gltf", f"{n}.bin"}
      for f in files:
        shutil.copy2(self.src / f, self.dst / f)
    for m in self.used_models:
      src, dst = self.models / m, self.dst / m
      if src.resolve() == dst.resolve():
        continue
      if dst.exists():
        shutil.rmtree(dst)
      shutil.copytree(src, dst)


def _wrap(a: float) -> float:
  return (a + math.pi) % (2 * math.pi) - math.pi


def _node_matrix(n: dict) -> np.ndarray:
  if "matrix" in n:
    return np.array(n["matrix"], dtype=float).reshape(4, 4).T
  t = np.array(n.get("translation", [0, 0, 0]), dtype=float)
  qx, qy, qz, qw = n.get("rotation", [0, 0, 0, 1])
  sc = np.array(n.get("scale", [1, 1, 1]), dtype=float)
  r = np.array([
    [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
    [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
    [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
  ])
  m = np.eye(4)
  m[:3, :3] = r * sc
  m[:3, 3] = t
  return m


def gltf_bounds_nodes(path: Path) -> tuple[list[float], list[float]]:
  """Scene-space AABB of a glTF, walking the node hierarchy (TRS / matrix)."""
  g = json.loads(path.read_text())
  mn, mx = np.full(3, 1e9), np.full(3, -1e9)

  def visit(i: int, parent: np.ndarray) -> None:
    nonlocal mn, mx
    n = g["nodes"][i]
    m = parent @ _node_matrix(n)
    if "mesh" in n:
      for p in g["meshes"][n["mesh"]]["primitives"]:
        a = g["accessors"][p["attributes"]["POSITION"]]
        lo, hi = a["min"], a["max"]
        for k in range(8):
          v = np.array([hi[0] if k & 1 else lo[0], hi[1] if k & 2 else lo[1], hi[2] if k & 4 else lo[2], 1.0])
          w = (m @ v)[:3]
          mn, mx = np.minimum(mn, w), np.maximum(mx, w)
    for c in n.get("children", []):
      visit(c, m)

  scene = g["scenes"][g.get("scene", 0)]
  for i in scene["nodes"]:
    visit(i, np.eye(4))
  return mn.tolist(), mx.tolist()


def _rect_corners(r: dict) -> np.ndarray:
  c, s = math.cos(r["yaw"]), math.sin(r["yaw"])
  pts = []
  for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1)):
    lx, ly = sx * r["hx"], sy * r["hy"]
    pts.append((r["cx"] + c * lx - s * ly, r["cy"] + s * lx + c * ly))
  return np.array(pts)


def rects_overlap(a: dict, b: dict, tol: float = 0.01) -> bool:
  """2D separating-axis test on yawed rectangles (shrunk by tol) plus z-range overlap."""
  if a.get("z1", 9) <= b.get("z0", -9) + tol or b.get("z1", 9) <= a.get("z0", -9) + tol:
    return False
  pa, pb = _rect_corners(a), _rect_corners(b)
  for r in (a, b):
    for ang in (r["yaw"], r["yaw"] + math.pi / 2):
      ax = np.array([math.cos(ang), math.sin(ang)])
      ia, ib = pa @ ax, pb @ ax
      if ia.max() - tol <= ib.min() or ib.max() - tol <= ia.min():
        return False
  return True


def lint_overlaps(items: list[dict], walls: list[dict], tol: float = 0.01) -> list[str]:
  """Report prop/prop and prop/wall intersections (same floor). Items may set ``lint_skip``."""
  out = []
  for i, a in enumerate(items):
    for b2 in items[i + 1:]:
      if a.get("group") and a.get("group") == b2.get("group"):
        continue
      if a["floor"] == b2["floor"] and rects_overlap(a, b2, tol):
        out.append(f"prop/prop: {a['name']} x {b2['name']} @ ({a['cx']:.2f},{a['cy']:.2f})")
    for w in walls:
      if a["floor"] == w["floor"] and rects_overlap(a, w, tol):
        out.append(f"prop/wall: {a['name']} @ ({a['cx']:.2f},{a['cy']:.2f}) x {w['name']}")
  return out
