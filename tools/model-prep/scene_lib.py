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

  def box(self, prefix: str, center, half, material: str, yaw: float = 0.0, group: int = 0, collide: bool = True) -> None:
    self._n += 1
    cx, cy, cz = center
    hx, hy, hz = half
    q = f' euler="0 0 {yaw:.4f}"' if yaw else ""
    col = "" if collide else ' contype="0" conaffinity="0"'
    self.geoms.append(
      f'    <geom name="{prefix}_{self._n}" type="box" pos="{cx:.3f} {cy:.3f} {cz:.3f}" size="{hx:.3f} {hy:.3f} {hz:.3f}"{q} material="{material}" group="{group}"{col}/>'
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
    (out_dir / "scene.xml").write_text(xml, encoding="utf-8")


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
  def __init__(self, src: Path, dst: Path):
    self.src = src
    self.dst = dst
    self.used: set[str] = set()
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

  def copy(self) -> None:
    files = {"furniturebits_texture.png"}
    for n in self.used:
      files |= {f"{n}.gltf", f"{n}.bin"}
    for f in files:
      shutil.copy2(self.src / f, self.dst / f)
