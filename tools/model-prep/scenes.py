"""Generate the browser scenes (MJCF + scene.json + regions.json).

  uv run python scenes.py --kaykit <KayKit-Furniture-Bits-1.0 clone>

Scenes are written to public/sim/scenes/<id>/. Every scene MJCF <include>s
"robot.xml", which the browser (and verify_policy.py) supplies from
public/sim/robots/<id>/robot.xml.

Conventions (see README "Adding a scene"):
* Collision geometry is boxes/planes/heightfields only (fast). Furniture meshes
  are visual-only glTF props listed in scene.json; each gets a box collider here.
* Geoms on the upper floor are named "f2_*" so the renderer can cut that floor
  away while the robot is downstairs (dollhouse view).
* Scene geoms use groups 0-1 so ground raycasts never hit the robot (group 2/3).
"""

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


# ---------------------------------------------------------------------------
# House: two floors, U-shaped stairs, nine named regions
# ---------------------------------------------------------------------------

W, D = 6.0, 4.5  # half extents of the footprint (x: -6..6, y: -4.5..4.5)
T = 0.08  # half wall thickness
H1 = 2.6  # wall height per floor (low walls read well from the dollhouse camera)
F2 = 3.0  # upper floor height
SLAB = 0.1  # half slab thickness
CORR = 0.75  # corridor half width (y)
STEP_RISE, STEP_RUN, STEPS = 0.15, 0.30, 10
STAIR_X0 = -1.5  # stairwell x range [-1.5, 2.7], y range [2.2, 4.5]
LAND_X = STAIR_X0 + STEPS * STEP_RUN  # 1.5


def wall_x(b, prefix, y, x0, x1, z0, gaps=(), mat="wall_white"):
  """Wall along x at y from x0..x1 with door gaps [(gx0, gx1), ...]."""
  xs = [x0]
  for g0, g1 in sorted(gaps):
    xs += [g0, g1]
  xs.append(x1)
  for a, c in zip(xs[0::2], xs[1::2]):
    b.box_minmax(prefix, (a, y - T, z0), (c, y + T, z0 + H1), mat)
  for g0, g1 in gaps:  # lintel above door
    b.box_minmax(prefix, (g0, y - T, z0 + 2.15), (g1, y + T, z0 + H1), mat)


def wall_y(b, prefix, x, y0, y1, z0, gaps=(), mat="wall_white"):
  ys = [y0]
  for g0, g1 in sorted(gaps):
    ys += [g0, g1]
  ys.append(y1)
  for a, c in zip(ys[0::2], ys[1::2]):
    b.box_minmax(prefix, (x - T, a, z0), (x + T, c, z0 + H1), mat)
  for g0, g1 in gaps:
    b.box_minmax(prefix, (x - T, g0, z0 + 2.15), (x + T, g1, z0 + H1), mat)


def build_house(kaykit: Path) -> None:
  b = SceneBuilder("house")
  for name, rgba in {
    "grass_lawn": "0.36 0.5 0.28 1",
    "wood_floor": "0.92 0.85 0.78 1",
    "tile_kitchen": "0.95 0.95 0.95 1",
    "carpet_office": "0.75 0.8 0.95 1",
    "wall_white": "0.93 0.92 0.89 1",
    "wall_accent": "0.34 0.47 0.56 1",
    "concrete_stairs": "0.75 0.74 0.72 1",
    "metal_rail": "0.22 0.24 0.27 1",
    "stone_counter": "0.16 0.17 0.19 1",
    "cabinet_white": "0.9 0.9 0.88 1",
    "metal_steel": "0.75 0.77 0.8 1",
    "glow_screen": "0.35 0.85 0.8 1",
    "collider": "0 0 0 0",
    "path_stone": "0.55 0.54 0.5 1",
  }.items():
    b.mat(name, rgba)

  props = PropLibrary(kaykit, OUT / "house" / "props")
  world = '    <geom name="ground" type="plane" size="40 40 0.1" material="grass_lawn" group="0"/>\n'
  # Ground-floor slab (thin, so the floor reads as a raised interior)
  # Interior floors are thin visual layers over the ground plane (which does the colliding).
  b.box_minmax("f1_floor", (-W, -D, 0.0), (W, D, 0.004), "wood_floor", collide=False)
  b.box_minmax("f1_floor_kitchen", (1.0, -D, 0.004), (W, -CORR, 0.007), "tile_kitchen", collide=False)
  b.box_minmax("path", (-4.6, -D - 2.5, 0.0), (-3.4, -D, 0.004), "path_stone", collide=False)

  # --- Ground floor walls ---------------------------------------------------
  z = 0.0
  wall_x(b, "f1_wall", -D, -W, W, z, gaps=[(-4.5, -3.5)])  # south exterior, front door
  wall_x(b, "f1_wall", D, -W, W, z)  # north exterior
  wall_y(b, "f1_wall", -W, -D, D, z)
  wall_y(b, "f1_wall", W, -D, D, z)
  # corridor walls with doors
  wall_x(b, "f1_wall", -CORR, -W, W, z, gaps=[(-3.0, -1.8), (2.6, 3.8)])
  wall_x(b, "f1_wall", CORR, -W, W, z, gaps=[(-4.6, -3.4), (-0.9, 0.3), (4.0, 5.2)])
  # room dividers
  wall_y(b, "f1_wall", 1.0, -D, -CORR, z, mat="wall_accent")  # living | kitchen
  wall_y(b, "f1_wall", -2.2, CORR, D, z)  # entrance | stairs
  wall_y(b, "f1_wall", 3.0, CORR, D, z)  # stairs | dining

  # --- Stairs (U-shape): flight 1 +x at y [3.35, 4.42], landing, flight 2 -x at y [2.28, 3.35]
  for i in range(STEPS):
    x0 = STAIR_X0 + i * STEP_RUN
    top = (i + 1) * STEP_RISE
    b.box_minmax("stairs", (x0, 3.37, 0.0), (x0 + STEP_RUN, D - T, top), "concrete_stairs")
  b.box_minmax("stairs_landing", (LAND_X, 2.28, 0.0), (2.92, D - T, STEPS * STEP_RISE), "concrete_stairs")
  for i in range(STEPS):
    x1 = LAND_X - i * STEP_RUN
    top = STEPS * STEP_RISE + (i + 1) * STEP_RISE
    b.box_minmax("stairs", (x1 - STEP_RUN, 2.28, STEPS * STEP_RISE), (x1, 3.33, top), "concrete_stairs")
  # stringer wall between the flights
  b.box_minmax("stairs_rail", (STAIR_X0 + 0.3, 3.33, 0.0), (LAND_X, 3.37, F2 + 0.9), "metal_rail")

  # --- Upper floor slab with stairwell opening x [-1.5, 2.92], y [2.2, 4.5]
  zt = F2
  b.box_minmax("f2_floor", (-W, -D, zt - 2 * SLAB), (W, 2.2, zt), "carpet_office")
  b.box_minmax("f2_floor", (-W, 2.2, zt - 2 * SLAB), (STAIR_X0, D, zt), "wood_floor")
  b.box_minmax("f2_floor", (2.92, 2.2, zt - 2 * SLAB), (W, D, zt), "wood_floor")
  # railing around the opening (open on the arrival side x = -1.5, y [2.28, 3.33])
  b.box_minmax("f2_rail", (STAIR_X0, 2.2 - 0.03, zt), (2.92, 2.2 + 0.03, zt + 1.0), "metal_rail")
  b.box_minmax("f2_rail", (2.92 - 0.03, 2.2, zt), (2.92 + 0.03, D, zt + 1.0), "metal_rail")
  b.box_minmax("f2_rail", (STAIR_X0 - 0.03, 3.37, zt), (STAIR_X0 + 0.03, D, zt + 1.0), "metal_rail")

  # --- Upper floor walls
  wall_x(b, "f2_wall", -D, -W, W, zt)
  wall_x(b, "f2_wall", D, -W, W, zt)
  wall_y(b, "f2_wall", -W, -D, D, zt)
  wall_y(b, "f2_wall", W, -D, D, zt)
  wall_x(b, "f2_wall", -CORR, -W, W, zt, gaps=[(-2.8, -1.6), (3.0, 4.2)])
  wall_x(b, "f2_wall", CORR, -W, -2.2, zt, gaps=[(-4.2, -3.0)])
  wall_x(b, "f2_wall", CORR, 3.2, W, zt, gaps=[(4.2, 5.2)])
  wall_y(b, "f2_wall", 1.0, -D, -CORR, zt, mat="wall_accent")  # office | bedroom
  wall_y(b, "f2_wall", -2.2, CORR, D, zt)  # library | landing
  wall_y(b, "f2_wall", 3.2, CORR, D, zt)  # landing | lounge

  # --- Kitchen (primitives): counters along the south & east walls, island, fridge
  b.box_minmax("f1_kitchen", (1.2, -D + T, 0), (W - T, -D + 0.7, 0.86), "cabinet_white")
  b.box_minmax("f1_kitchen", (1.18, -D + T, 0.86), (W - T, -D + 0.72, 0.9), "stone_counter")
  b.box_minmax("f1_kitchen", (W - 0.7, -D + 0.7, 0), (W - T, -1.9, 0.86), "cabinet_white")
  b.box_minmax("f1_kitchen", (W - 0.72, -D + 0.7, 0.86), (W - T, -1.9, 0.9), "stone_counter")
  b.box_minmax("f1_kitchen", (2.4, -2.75, 0), (4.0, -2.05, 0.88), "cabinet_white")
  b.box_minmax("f1_kitchen", (2.35, -2.8, 0.88), (4.05, -2.0, 0.92), "stone_counter")
  b.box_minmax("f1_kitchen", (1.2, -D + T, 0), (1.95, -D + 0.75, 1.95), "metal_steel")  # fridge
  b.box_minmax("f1_kitchen", (2.4, -D + T, 1.45), (W - 0.75, -D + 0.45, 2.1), "cabinet_white", collide=False)
  props.place(b, "chair_stool_wood", 2.8, -1.75, 0, 0, "f1", height_cap=0.5)
  props.place(b, "chair_stool_wood", 3.6, -1.75, 0, 0, "f1", height_cap=0.5)

  # --- Living room
  props.place(b, "rug_rectangle_stripes_A", -2.6, -2.7, 0.0, 0, "f1", collide=False)
  props.place(b, "couch_pillows", -2.6, -4.0, 0, 0, "f1")
  props.place(b, "table_low", -2.6, -2.75, 0, 0, "f1")
  props.place(b, "armchair_pillows", -4.9, -2.6, 0, -math.pi / 2, "f1")
  props.place(b, "lamp_standing", -5.4, -4.0, 0, 0, "f1")
  props.place(b, "shelf_B_large_decorated", -2.6, -1.0, 0.9, math.pi, "f1", collide=False)
  props.place(b, "cabinet_medium_decorated", -0.2, -1.2, 0, math.pi, "f1")
  props.place(b, "cactus_medium_A", 0.5, -4.0, 0, 0, "f1")
  props.place(b, "pictureframe_large_B", -2.6, -D + T + 0.08, 1.55, 0, "f1", collide=False)

  # --- Entrance / foyer (north-west)
  props.place(b, "cabinet_small_decorated", -5.4, 3.8, 0, -math.pi / 2, "f1")
  props.place(b, "cactus_small_A", -5.5, 1.3, 0, 0, "f1")
  props.place(b, "rug_oval_A", -4.0, 2.6, 0.0, math.pi / 2, "f1", collide=False)
  props.place(b, "pictureframe_medium", -W + T + 0.08, 2.6, 1.6, -math.pi / 2, "f1", collide=False)

  # --- Dining (north-east)
  props.place(b, "table_medium_long", 4.5, 2.9, 0, math.pi / 2, "f1")
  for (cx, cy, yaw) in [(3.85, 2.2, -math.pi / 2), (3.85, 3.6, -math.pi / 2), (5.15, 2.2, math.pi / 2), (5.15, 3.6, math.pi / 2)]:
    props.place(b, "chair_A_wood", cx, cy, 0, yaw, "f1", height_cap=0.5)
  props.place(b, "lamp_standing", 5.5, 1.3, 0, 0, "f1")

  # --- Office (upper south-west): desks with monitors, shelves
  for i, dx in enumerate((-4.8, -2.4)):
    props.place(b, "table_medium", dx, -3.6, zt, 0, "f2")
    b.box("f2_monitor", (dx, -3.85, zt + 0.98), (0.32, 0.02, 0.2), "stone_counter", group=0, collide=False)
    b.box("f2_monitor", (dx, -3.83, zt + 0.98), (0.3, 0.005, 0.18), "glow_screen", group=0, collide=False)
    props.place(b, "chair_C", dx, -2.7, zt, math.pi, "f2", height_cap=0.5)
  props.place(b, "shelf_B_large_decorated", -0.4, -2.6, zt + 1.0, -math.pi / 2, "f2", collide=False)
  props.place(b, "cabinet_medium", -0.25, -3.6, zt, -math.pi / 2, "f2")
  props.place(b, "cactus_medium_B", -5.5, -1.3, zt, 0, "f2")

  # --- Bedroom (upper south-east)
  props.place(b, "rug_rectangle_B", 3.6, -2.4, zt, 0, "f2", collide=False)
  props.place(b, "bed_double_A", 3.6, -3.3, zt, math.pi, "f2")
  props.place(b, "cabinet_small", 1.7, -4.0, zt, 0, "f2")
  props.place(b, "lamp_table", 1.7, -4.0, zt + 0.75, 0, "f2", collide=False)
  props.place(b, "cabinet_small", 5.5, -4.0, zt, 0, "f2")
  props.place(b, "armchair", 5.2, -1.5, zt, math.pi, "f2")

  # --- Library (upper north-west)
  props.place(b, "shelf_A_big", -4.1, D - T - 0.2, zt + 1.4, 0, "f2", collide=False)
  props.place(b, "cabinet_medium_decorated", -4.1, D - 0.45, zt, 0, "f2")
  props.place(b, "armchair_pillows", -4.6, 1.9, zt, 0, "f2")
  props.place(b, "table_small", -3.2, 1.8, zt, 0, "f2", height_cap=0.75)

  # --- Lounge (upper north-east)
  props.place(b, "couch", 4.6, 3.9, zt, 0, "f2")
  props.place(b, "rug_oval_B", 4.6, 2.6, zt, 0, "f2", collide=False)
  props.place(b, "table_low", 4.6, 2.6, zt, 0, "f2")
  props.place(b, "lamp_standing", 5.5, 1.3, zt, 0, "f2")

  props.copy()
  b.write(OUT / "house", extra_world=world)

  # --- Regions / waypoints for the navigation layer -----------------------------------
  def rect(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]

  regions = [
    dict(id="entrance", label="Entrance", floor="f1", polygon=rect(-W, CORR, -2.2, D), waypoint=dict(x=-4.0, y=2.4, yaw=-math.pi / 2), tags=["room", "entry"]),
    dict(id="corridor", label="Hallway", floor="f1", polygon=rect(-W, -CORR, W, CORR), waypoint=dict(x=0.0, y=0.0, yaw=0.0), tags=["corridor"]),
    dict(id="living_room", label="Living room", floor="f1", polygon=rect(-W, -D, 1.0, -CORR), waypoint=dict(x=-2.4, y=-1.8, yaw=-math.pi / 2), tags=["room"]),
    dict(id="kitchen", label="Kitchen", floor="f1", polygon=rect(1.0, -D, W, -CORR), waypoint=dict(x=3.2, y=-1.4, yaw=-math.pi / 2), tags=["room"]),
    dict(id="dining_room", label="Dining room", floor="f1", polygon=rect(3.0, CORR, W, D), waypoint=dict(x=4.5, y=1.4, yaw=math.pi / 2), tags=["room"]),
    dict(id="stairs_bottom", label="Stairs (bottom)", floor="f1", polygon=rect(-2.2, CORR, STAIR_X0 + 0.1, D), waypoint=dict(x=-1.85, y=3.9, yaw=0.0), tags=["stairs"]),
    dict(id="stairs_top", label="Stairs (top)", floor="f2", polygon=rect(-2.2, 2.28, STAIR_X0, 3.33), waypoint=dict(x=-1.9, y=2.8, yaw=math.pi), tags=["stairs"]),
    dict(id="landing_floor2", label="Upstairs landing", floor="f2", polygon=rect(-2.2, CORR, 3.2, 2.2), waypoint=dict(x=0.3, y=1.5, yaw=0.0), tags=["corridor"]),
    dict(id="corridor_floor2", label="Upstairs hallway", floor="f2", polygon=rect(-W, -CORR, W, CORR), waypoint=dict(x=0.0, y=0.0, yaw=0.0), tags=["corridor"]),
    dict(id="office_floor2", label="Office", floor="f2", polygon=rect(-W, -D, 1.0, -CORR), waypoint=dict(x=-2.2, y=-1.8, yaw=-math.pi / 2), tags=["room"]),
    dict(id="bedroom_floor2", label="Bedroom", floor="f2", polygon=rect(1.0, -D, W, -CORR), waypoint=dict(x=3.6, y=-1.6, yaw=-math.pi / 2), tags=["room"]),
    dict(id="library_floor2", label="Library", floor="f2", polygon=rect(-W, CORR, -2.2, D), waypoint=dict(x=-3.6, y=2.8, yaw=math.pi / 2), tags=["room"]),
    dict(id="lounge_floor2", label="Lounge", floor="f2", polygon=rect(3.2, CORR, W, D), waypoint=dict(x=4.6, y=1.5, yaw=math.pi / 2), tags=["room"]),
    dict(id="garden", label="Front garden", floor="f1", polygon=rect(-8.0, -9.0, 8.0, -D), waypoint=dict(x=-4.0, y=-6.0, yaw=math.pi / 2), tags=["outdoor"]),
  ]
  # Doors are connections; their point is the doorway center (good path anchors).
  connections = [
    dict(**{"from": "garden", "to": "corridor"}, type="door", point=[-4.0, -D], via=["living_room"], traversable=True, note="front door opens into the living room"),
    dict(**{"from": "living_room", "to": "corridor"}, type="door", point=[-2.4, -CORR], traversable=True),
    dict(**{"from": "kitchen", "to": "corridor"}, type="door", point=[3.2, -CORR], traversable=True),
    dict(**{"from": "entrance", "to": "corridor"}, type="door", point=[-4.0, CORR], traversable=True),
    dict(**{"from": "stairs_bottom", "to": "corridor"}, type="door", point=[-0.3, CORR], traversable=True),
    dict(**{"from": "dining_room", "to": "corridor"}, type="door", point=[4.6, CORR], traversable=True),
    dict(**{"from": "stairs_bottom", "to": "stairs_top"}, type="stairs", point=[0.0, 3.0], traversable=False,
         note="Placeholder policies cannot climb stairs; use the teleport action. TODO: stair-capable locomotion."),
    dict(**{"from": "stairs_top", "to": "landing_floor2"}, type="open", point=[-1.9, 2.2], traversable=True),
    dict(**{"from": "landing_floor2", "to": "corridor_floor2"}, type="open", point=[0.5, CORR], traversable=True),
    dict(**{"from": "office_floor2", "to": "corridor_floor2"}, type="door", point=[-2.2, -CORR], traversable=True),
    dict(**{"from": "bedroom_floor2", "to": "corridor_floor2"}, type="door", point=[3.6, -CORR], traversable=True),
    dict(**{"from": "library_floor2", "to": "corridor_floor2"}, type="door", point=[-3.6, CORR], traversable=True),
    dict(**{"from": "lounge_floor2", "to": "corridor_floor2"}, type="door", point=[4.7, CORR], traversable=True),
  ]
  regions_doc = {
    "format": "robot-playground/regions@1",
    "scene": "house",
    "frame": "world",
    "units": "meters",
    "floors": [
      {"id": "f1", "label": "Ground floor", "z": 0.0},
      {"id": "f2", "label": "Upper floor", "z": F2},
    ],
    "regions": regions,
    "connections": connections,
  }
  (OUT / "house" / "regions.json").write_text(json.dumps(regions_doc, indent=2))

  scene = {
    "id": "house",
    "mjcf": "scene.xml",
    "assets": [],
    "regions": "regions.json",
    "spawn": {"g1": {"pos": [-4.6, 0.0, 0], "yaw": 0.0}, "go2": {"pos": [-4.6, 0.0, 0], "yaw": 0.0}},
    "cutaway": {"prefix": "f2_", "floor": "f2", "showAboveZ": F2 - 0.5},
    "camera": {"distance": 4.2, "height": 5.2},
    "props": b.props,
  }
  (OUT / "house" / "scene.json").write_text(json.dumps(scene, indent=1))
  print(f"house: {len(b.geoms)} geoms, {len(b.props)} props ({len(props.used)} models), {len(regions)} regions")


if __name__ == "__main__":
  ap = argparse.ArgumentParser()
  ap.add_argument("--kaykit", type=Path, required=True, help="KayKit-Furniture-Bits-1.0/addons/kaykit_furniture_bits/Assets/gltf")
  args = ap.parse_args()
  build_house(args.kaykit)
