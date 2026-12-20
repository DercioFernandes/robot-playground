"""Park scene: heightfield terrain, steps, rubble, vegetation, regions. Run via scenes.py --only park."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from scene_lib import OUT, PropLibrary, SceneBuilder

# ---------------------------------------------------------------------------
# Park: procedural heightfield + steps + rubble + trees (all generated, no assets)
# ---------------------------------------------------------------------------

PARK_HALF = 20.0  # hfield covers x, y in [-20, 20]
PARK_N = 161  # 0.25 m grid
PARK_ZMAX = 1.6  # meters for hfield value 1.0


def _smooth_noise(rng, n, cells, octaves=4):
  """Sum of upsampled random grids (value noise), smooth and deterministic."""
  out = np.zeros((n, n))
  amp, total = 1.0, 0.0
  for o in range(octaves):
    c = cells * (2**o)
    g = rng.standard_normal((c + 1, c + 1))
    xs = np.linspace(0, c, n)
    i0 = np.floor(xs).astype(int).clip(0, c - 1)
    t = xs - i0
    t = t * t * (3 - 2 * t)
    a = g[i0][:, i0] * (1 - t)[None, :] + g[i0][:, i0 + 1] * t[None, :]
    b = g[i0 + 1][:, i0] * (1 - t)[None, :] + g[i0 + 1][:, i0 + 1] * t[None, :]
    out += amp * (a * (1 - t)[:, None] + b * t[:, None])
    total += amp
    amp *= 0.45
  return out / total


def park_heights() -> np.ndarray:
  """Height (m) on the PARK_N x PARK_N grid; row index = y, column = x (MuJoCo hfield order)."""
  rng = np.random.default_rng(7)
  n = PARK_N
  lin = np.linspace(-PARK_HALF, PARK_HALF, n)
  X, Y = np.meshgrid(lin, lin)  # X[r, c] = x of column c, Y[r, c] = y of row r
  r = np.hypot(X, Y)
  h = 0.22 * _smooth_noise(rng, n, 4)  # gentle rolling lawn
  # big hill to the north-east (peak ~1.1 m, max slope ~14 deg)
  h += 1.1 * np.exp(-(((X - 9) ** 2 + (Y - 9) ** 2) / (2 * 3.6**2)))
  # small mound north-west
  h += 0.45 * np.exp(-(((X + 10) ** 2 + (Y - 7) ** 2) / (2 * 2.2**2)))
  # 10 deg ramp up to a plateau in the east: x in [6, 10.5] rises 0 -> 0.8 m, y in [-9, -4]
  ramp = np.clip((X - 6.0) / 4.5, 0, 1) * 0.8 * (np.abs(Y + 6.5) < 2.5)
  plateau_edge = (X > 10.5) & (X < 13) & (np.abs(Y + 6.5) < 2.5)
  ramp = np.where(plateau_edge, 0.8, ramp)
  h = np.maximum(h, ramp)
  # flat spawn lawn (radius 3.5 m) and flat pads where steps/rubble sit
  flat = np.clip((r - 3.5) / 2.0, 0, 1)
  for cx, cy, rad in [(-8, -7, 4.5), (0, -11, 4.5)]:
    d = np.hypot(X - cx, Y - cy)
    flat = np.minimum(flat, np.clip((d - rad) / 2.0, 0, 1))
  h = h * flat
  # fade to zero at the border so the hfield meets the ground plane
  edge = np.clip((PARK_HALF - np.maximum(np.abs(X), np.abs(Y))) / 2.5, 0, 1)
  h = h * edge
  return np.clip(h - h.min() * 0, 0, PARK_ZMAX)


def park_height_at(h: np.ndarray, x: float, y: float) -> float:
  c = (x + PARK_HALF) / (2 * PARK_HALF) * (PARK_N - 1)
  r = (y + PARK_HALF) / (2 * PARK_HALF) * (PARK_N - 1)
  c0, r0 = int(np.clip(np.floor(c), 0, PARK_N - 2)), int(np.clip(np.floor(r), 0, PARK_N - 2))
  tc, tr = c - c0, r - r0
  return float(
    h[r0, c0] * (1 - tc) * (1 - tr) + h[r0, c0 + 1] * tc * (1 - tr) + h[r0 + 1, c0] * (1 - tc) * tr + h[r0 + 1, c0 + 1] * tc * tr
  )


def build_park() -> None:
  b = SceneBuilder("park")
  for name, rgba in {
    "grass_ground": "0.33 0.47 0.24 1",
    "concrete_step": "0.72 0.71 0.68 1",
    "stone_rubble": "0.5 0.48 0.44 1",
    "wood_bench": "0.55 0.38 0.24 1",
    "bark": "0.36 0.25 0.17 1",
    "leaf_a": "0.27 0.5 0.22 1",
    "leaf_b": "0.4 0.58 0.24 1",
    "leaf_c": "0.2 0.42 0.26 1",
    "metal_post": "0.2 0.22 0.25 1",
    "glow_lamp": "1 0.88 0.6 1",
    "stone_path": "0.66 0.63 0.56 1",
  }.items():
    b.mat(name, rgba)
  h = park_heights()
  zmax = float(h.max())
  # MuJoCo rescales `elevation` to [0, 1] and reads it top row first (row 0 = +y), so
  # normalize ourselves, set size[2] to the true max height, and flip the rows.
  norm = np.flipud(h / zmax)
  elev = " ".join(f"{v:.4f}" for v in norm.flatten())
  extra_assets = (
    f'    <hfield name="terrain" nrow="{PARK_N}" ncol="{PARK_N}" size="{PARK_HALF} {PARK_HALF} {zmax:.4f} 0.2" elevation="{elev}"/>\n'
  )
  world = (
    '    <geom name="ground" type="plane" size="80 80 0.1" pos="0 0 -0.002" material="grass_ground" group="0"/>\n'
    '    <geom name="terrain" type="hfield" hfield="terrain" material="grass_ground" group="0"/>\n'
  )
  rng = np.random.default_rng(3)

  # Steps (west pad around (-8, -7)): up 3 x 3.5 cm to a platform, down the other side.
  # Kept low because the placeholder Go2 policy is blind and flat-trained (6 cm stops it).
  sx, sy = -8.0, -7.0
  rise, run = 0.035, 0.5
  for i in range(3):
    top = (i + 1) * rise
    b.box_minmax("step", (sx - 2.5 + i * run, sy - 1.5, 0), (sx - 2.5 + (i + 1) * run, sy + 1.5, top), "concrete_step")
    b.box_minmax("step", (sx + 2.5 - (i + 1) * run, sy - 1.5, 0), (sx + 2.5 - i * run, sy + 1.5, top), "concrete_step")
  b.box_minmax("step", (sx - 2.5 + 3 * run, sy - 1.5, 0), (sx + 2.5 - 3 * run, sy + 1.5, 3 * rise), "concrete_step")

  # Rubble field (south pad around (0, -11)): flat slabs 1-2.4 cm tall. Taller rubble
  # trips the blind flat-terrain placeholder policy (tested headless, see NOTES.md).
  for _ in range(55):
    x, y = rng.uniform(-3.2, 3.2), rng.uniform(-13.8, -8.2)
    hx, hy = rng.uniform(0.1, 0.28), rng.uniform(0.1, 0.22)
    hz = rng.uniform(0.005, 0.012)
    b.box("rubble", (x, y, hz), (hx, hy, hz), "stone_rubble", yaw=float(rng.uniform(0, math.pi)))

  # Stone path from the lawn toward the ramp (visual only, flush with ground)
  for i in range(10):
    x = 1.6 + i * 0.55
    y = -1.0 - i * 0.55
    z = park_height_at(h, x, y)
    b.box("path", (x, y, z + 0.004), (0.22, 0.18, 0.006), "stone_path", yaw=0.6 + 0.1 * (i % 3), collide=False)

  # Trees: trunk collides, canopy is visual only. Keep the play areas clear.
  clear = [(0, 0, 5), (-8, -7, 5), (0, -11, 5), (8.5, -6.5, 5), (9, 9, 3)]
  trees = 0
  for _ in range(400):
    if trees >= 34:
      break
    x, y = rng.uniform(-18, 18), rng.uniform(-18, 18)
    if any(math.hypot(x - cx, y - cy) < rad for cx, cy, rad in clear):
      continue
    z = park_height_at(h, x, y)
    s = rng.uniform(0.8, 1.3)
    trees += 1
    b.geoms.append(
      f'    <geom name="tree_trunk_{trees}" type="cylinder" pos="{x:.2f} {y:.2f} {z + 1.0 * s:.2f}" size="{0.13 * s:.2f} {1.0 * s:.2f}" material="bark" group="0"/>'
    )
    leaf = ["leaf_a", "leaf_b", "leaf_c"][trees % 3]
    for k, (dz, rad) in enumerate([(2.2, 1.1), (3.0, 0.85), (3.6, 0.55)]):
      b.geoms.append(
        f'    <geom name="tree_leaf_{trees}_{k}" type="ellipsoid" pos="{x:.2f} {y:.2f} {z + dz * s:.2f}" size="{rad * s:.2f} {rad * s:.2f} {rad * 0.8 * s:.2f}" material="{leaf}" group="0" contype="0" conaffinity="0"/>'
    )

  # Benches and lamp posts around the lawn
  for li, ang in enumerate((0.6, 2.2, 3.9, 5.3)):
    x, y = 5.2 * math.cos(ang), 5.2 * math.sin(ang)
    z = park_height_at(h, x, y)
    yaw = ang + math.pi / 2
    b.box("bench", (x, y, z + 0.42), (0.75, 0.22, 0.03), "wood_bench", yaw=yaw)
    b.box("bench", (x - 0.25 * math.cos(ang), y - 0.25 * math.sin(ang), z + 0.62), (0.7, 0.03, 0.16), "wood_bench", yaw=yaw)
    lx, ly = 6.3 * math.cos(ang + 0.35), 6.3 * math.sin(ang + 0.35)
    lz = park_height_at(h, lx, ly)
    b.geoms.append(f'    <geom name="lamp_post_{li}" type="cylinder" pos="{lx:.2f} {ly:.2f} {lz + 1.6:.2f}" size="0.05 1.6" material="metal_post" group="0"/>')
    b.geoms.append(f'    <geom name="lamp_glow_{li}" type="sphere" pos="{lx:.2f} {ly:.2f} {lz + 3.3:.2f}" size="0.16" material="glow_lamp" group="0" contype="0" conaffinity="0"/>')

  b.write(OUT / "park", extra_world=world, extra_assets=extra_assets)

  def circle(cx, cy, rad, k=12):
    return [[round(cx + rad * math.cos(2 * math.pi * i / k), 2), round(cy + rad * math.sin(2 * math.pi * i / k), 2)] for i in range(k)]

  def wp(x, y, yaw=0.0):
    return dict(x=x, y=y, z=round(park_height_at(h, x, y), 3), yaw=yaw)

  regions = [
    dict(id="lawn", label="Central lawn", floor="ground", polygon=circle(0, 0, 3.5), waypoint=wp(0, 0), tags=["open"]),
    dict(id="hill", label="Big hill", floor="ground", polygon=circle(9, 9, 4.0), waypoint=wp(9, 9, math.pi / 4), tags=["slope"]),
    dict(id="mound", label="Small mound", floor="ground", polygon=circle(-10, 7, 2.5), waypoint=wp(-10, 7), tags=["slope"]),
    dict(id="ramp_bottom", label="Ramp (bottom)", floor="ground", polygon=[[5, -9], [6.5, -9], [6.5, -4], [5, -4]], waypoint=wp(5.6, -6.5), tags=["slope"]),
    dict(id="plateau", label="Plateau", floor="ground", polygon=[[10.5, -9], [13, -9], [13, -4], [10.5, -4]], waypoint=wp(11.6, -6.5, math.pi), tags=["open"]),
    dict(id="steps", label="Step platform", floor="ground", polygon=[[-10.5, -8.5], [-5.5, -8.5], [-5.5, -5.5], [-10.5, -5.5]], waypoint=wp(-11.2, -7.0), tags=["steps"]),
    dict(id="rubble", label="Rubble field", floor="ground", polygon=[[-3.2, -13.8], [3.2, -13.8], [3.2, -8.2], [-3.2, -8.2]], waypoint=wp(0, -7.6, -math.pi / 2), tags=["rough"]),
  ]
  doc = {
    "format": "robot-playground/regions@1",
    "scene": "park",
    "frame": "world",
    "units": "meters",
    "floors": [{"id": "ground", "label": "Ground", "z": 0.0}],
    "regions": regions,
    "connections": [
      dict(**{"from": "lawn", "to": "ramp_bottom"}, type="open", point=[3.5, -3.5], traversable=True),
      dict(**{"from": "ramp_bottom", "to": "plateau"}, type="slope", point=[8.3, -6.5], traversable=True, note="10 degree ramp"),
      dict(**{"from": "lawn", "to": "rubble"}, type="open", point=[0, -6.0], traversable=True),
      dict(**{"from": "lawn", "to": "steps"}, type="steps", point=[-5.0, -4.5], traversable=False,
           note="3.5 cm steps stop the blind flat-terrain placeholder policy. TODO: rough-terrain / perceptive policy."),
      dict(**{"from": "lawn", "to": "hill"}, type="slope", point=[5.0, 5.0], traversable=True),
      dict(**{"from": "lawn", "to": "mound"}, type="open", point=[-5.0, 4.0], traversable=True),
    ],
  }
  (OUT / "park" / "regions.json").write_text(json.dumps(doc, indent=2))
  scene = {
    "id": "park",
    "mjcf": "scene.xml",
    "assets": [],
    "regions": "regions.json",
    "spawn": {"go2": {"pos": [0, 0, 0], "yaw": 0.0}, "g1": {"pos": [0, 0, 0], "yaw": 0.0}},
    "camera": {"distance": 3.4, "height": 1.6},
    "props": [],
  }
  (OUT / "park" / "scene.json").write_text(json.dumps(scene, indent=1))
  print(f"park: {len(b.geoms)} geoms, {trees} trees, hfield {PARK_N}x{PARK_N}, max h {h.max():.2f} m")
