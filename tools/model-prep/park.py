"""Park scene: a public park that is also a robot test course. Run via scenes.py --only park.

Physics test features (unchanged in spirit since v1, Go2/G1 verified headless):
  * central spawn lawn (flat, r = 3.5 m)          * big hill NE (peak ~1.1 m, <= 14 deg)
  * small mound NW                                 * 10 deg ramp up to a walled plateau (E)
  * step plaza W (3 x 3.5 cm rises, not traversable by the blind policy)
  * rubble test pad S (1-2.4 cm slabs; Go2 crosses it)

Dressing: winding gravel paths, a pond with a stone edge, flower beds, hedges, bushes, mixed tree
clusters, benches, lamp posts, picnic tables, a small playground, a post-and-rail fence and a
treeline. Grass, flowers, bushes, hedges, rocks and trees are `decor` (see src/render/decor.ts and
docs/SCENE_CONTRACT.md); the MJCF only holds what the robot touches plus flush visual surfaces.

Visual-only geoms that lie on the ground (paths, plaza paving, soil) use group 2 and no contacts,
so the decor ground ray-cast (groups 0-1) still sees the terrain under them.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np

from scene_lib import OUT, SceneBuilder

PARK_HALF = 20.0  # hfield covers x, y in [-20, 20]
PARK_N = 161  # 0.25 m grid
PARK_ZMAX = 1.6  # meters for hfield value 1.0
FENCE = 19.2  # post-and-rail fence (and invisible wall) on |x|, |y| = FENCE

# Feature layout (world x, y in meters)
LAWN = (0.0, 0.0, 3.5)
HILL = (9.0, 9.0)
MOUND = (-10.0, 7.0)
RAMP_X0, RAMP_X1, PLATEAU_X1 = 6.0, 10.5, 13.0
RAMP_Y, RAMP_HALF = -6.5, 2.5
RAMP_TOP = 0.8
STEPS = (-8.0, -7.0)
RUBBLE = (-3.2, -13.8, 3.2, -8.2)
POND = (-11.5, 0.6, 3.0, 2.0)  # centre, semi-axes
PLAYGROUND = (-3.4, 8.6, 3.4, 12.8)
PICNIC = (13.5, 1.0)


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
  h += 1.1 * np.exp(-(((X - HILL[0]) ** 2 + (Y - HILL[1]) ** 2) / (2 * 3.6**2)))
  h += 0.45 * np.exp(-(((X - MOUND[0]) ** 2 + (Y - MOUND[1]) ** 2) / (2 * 2.2**2)))
  # flat spawn lawn and flat pads where the plaza, rubble pad, pond, playground and picnic area sit
  flat = np.clip((r - LAWN[2]) / 2.0, 0, 1)
  for cx, cy, rad in [(STEPS[0], STEPS[1], 5.0), (0, -11, 4.5), (POND[0], POND[1], 3.8), (0, 10.7, 4.2), (PICNIC[0], PICNIC[1], 2.5)]:
    d = np.hypot(X - cx, Y - cy)
    flat = np.minimum(flat, np.clip((d - rad) / 2.0, 0, 1))
  h = h * flat
  h = np.maximum(h, 0.0)
  # 10 deg ramp up to a plateau in the east (overrides the noise so the ramp is a true plane)
  in_ramp = (np.abs(Y - RAMP_Y) < RAMP_HALF) & (X > RAMP_X0 - 0.5) & (X < PLATEAU_X1)
  ramp = np.clip((X - RAMP_X0) / (RAMP_X1 - RAMP_X0), 0, 1) * RAMP_TOP
  h = np.where(in_ramp, np.where(X < RAMP_X0, h * np.clip((RAMP_X0 - X) / 0.5, 0, 1), ramp), h)
  # fade to zero at the border so the hfield meets the ground plane
  edge = np.clip((PARK_HALF - np.maximum(np.abs(X), np.abs(Y))) / 2.5, 0, 1)
  h = h * edge
  return np.clip(h, 0, PARK_ZMAX)


def park_height_at(h: np.ndarray, x: float, y: float) -> float:
  if abs(x) >= PARK_HALF or abs(y) >= PARK_HALF:
    return 0.0
  c = (x + PARK_HALF) / (2 * PARK_HALF) * (PARK_N - 1)
  r = (y + PARK_HALF) / (2 * PARK_HALF) * (PARK_N - 1)
  c0, r0 = int(np.clip(np.floor(c), 0, PARK_N - 2)), int(np.clip(np.floor(r), 0, PARK_N - 2))
  tc, tr = c - c0, r - r0
  return float(
    h[r0, c0] * (1 - tc) * (1 - tr) + h[r0, c0 + 1] * tc * (1 - tr) + h[r0 + 1, c0] * (1 - tc) * tr + h[r0 + 1, c0 + 1] * tc * tr
  )


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------


def catmull(pts: list[tuple[float, float]], step: float = 0.35, closed: bool = False) -> list[tuple[float, float]]:
  """Smooth a control polyline (Catmull-Rom), resampled roughly every `step` meters."""
  P = list(pts)
  if closed:
    P = [P[-1]] + P + [P[0], P[1]]
  else:
    P = [P[0]] + P + [P[-1]]
  out = []
  for i in range(1, len(P) - 2):
    p0, p1, p2, p3 = (np.array(P[j]) for j in (i - 1, i, i + 1, i + 2))
    seg = np.linalg.norm(p2 - p1)
    k = max(2, int(math.ceil(seg / step)))
    for s in range(k):
      t = s / k
      q = 0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t**3)
      out.append((float(q[0]), float(q[1])))
  out.append(tuple(P[-2]) if not closed else out[0])
  return out


def offset_polygon(line: list[tuple[float, float]], half: float) -> list[list[float]]:
  """Outline of a polyline buffered by `half` (left side forward, right side back)."""
  left, right = [], []
  for i, (x, y) in enumerate(line):
    a = line[max(0, i - 1)]
    b = line[min(len(line) - 1, i + 1)]
    dx, dy = b[0] - a[0], b[1] - a[1]
    L = math.hypot(dx, dy) or 1.0
    nx, ny = -dy / L, dx / L
    left.append([round(x + nx * half, 2), round(y + ny * half, 2)])
    right.append([round(x - nx * half, 2), round(y - ny * half, 2)])
  return left + right[::-1]


def ellipse(cx, cy, a, b, k=28, rot=0.0) -> list[list[float]]:
  c, s = math.cos(rot), math.sin(rot)
  out = []
  for i in range(k):
    t = 2 * math.pi * i / k
    x, y = a * math.cos(t), b * math.sin(t)
    out.append([round(cx + c * x - s * y, 2), round(cy + s * x + c * y, 2)])
  return out


def rect(x0, y0, x1, y1) -> list[list[float]]:
  return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def dist_to_polyline(x: float, y: float, line: list[tuple[float, float]]) -> float:
  best = 1e9
  for (ax, ay), (bx, by) in zip(line, line[1:]):
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy or 1e-9
    t = max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / L2))
    best = min(best, math.hypot(x - (ax + t * dx), y - (ay + t * dy)))
  return best


class Park:
  """SceneBuilder plus terrain-aware primitives."""

  def __init__(self, b: SceneBuilder, h: np.ndarray):
    self.b, self.h, self.n = b, h, 0
    self.mesh_assets: list[str] = []

  def z(self, x: float, y: float) -> float:
    return park_height_at(self.h, x, y)

  def _name(self, prefix: str) -> str:
    self.n += 1
    return f"{prefix}_{self.n}"

  def geom(self, prefix: str, body: str) -> None:
    self.b.geoms.append(f'    <geom name="{self._name(prefix)}" {body}/>')

  def box(self, prefix, c, half, mat, yaw=0.0, group=0, collide=True, xyaxes=None):
    ax = f' xyaxes="{" ".join(f"{v:.4f}" for v in xyaxes)}"' if xyaxes else (f' euler="0 0 {yaw:.4f}"' if yaw else "")
    col = "" if collide else ' contype="0" conaffinity="0"'
    self.geom(prefix, f'type="box" pos="{c[0]:.3f} {c[1]:.3f} {c[2]:.3f}" size="{half[0]:.3f} {half[1]:.3f} {half[2]:.3f}"{ax} material="{mat}" group="{group}"{col}')

  def cyl(self, prefix, p0, p1, r, mat, group=0, collide=True, kind="cylinder"):
    col = "" if collide else ' contype="0" conaffinity="0"'
    ft = " ".join(f"{v:.3f}" for v in (*p0, *p1))
    self.geom(prefix, f'type="{kind}" fromto="{ft}" size="{r:.3f}" material="{mat}" group="{group}"{col}')

  def flush(self, prefix, x, y, length, width, yaw, mat, lift=0.008, thick=0.02):
    """Visual-only slab lying on the terrain (follows the slope in both directions)."""
    ca, sa = math.cos(yaw), math.sin(yaw)
    e = 0.3
    zx = (self.z(x + ca * e, y + sa * e) - self.z(x - ca * e, y - sa * e)) / (2 * e)
    zy = (self.z(x - sa * e, y + ca * e) - self.z(x + sa * e, y - ca * e)) / (2 * e)
    ax = np.array([ca, sa, zx])
    ax /= np.linalg.norm(ax)
    ay = np.array([-sa, ca, zy])
    ay -= ax * ay.dot(ax)
    ay /= np.linalg.norm(ay)
    nz = np.cross(ax, ay)
    zc = self.z(x, y) + lift - thick / 2 * nz[2]
    self.box(prefix, (x, y, zc), (length / 2, width / 2, thick / 2), mat, group=2, collide=False, xyaxes=(*ax, *ay))

  def _mesh(self, prefix: str, verts: list[tuple[float, float, float]], faces: list[tuple[int, int, int]], mat: str) -> None:
    """Visual-only terrain-hugging mesh (group 2, no contacts). Faces are CCW seen from above."""
    name = self._name(prefix)
    v = " ".join(f"{x:.3f} {y:.3f} {z:.4f}" for x, y, z in verts)
    f = " ".join(f"{a} {b} {c}" for a, b, c in faces)
    self.mesh_assets.append(f'    <mesh name="{name}" inertia="shell" vertex="{v}" face="{f}"/>')
    self.b.geoms.append(f'    <geom name="{name}" type="mesh" mesh="{name}" material="{mat}" group="2" contype="0" conaffinity="0"/>')

  def path(self, line, width, mat, lift=0.012, closed=False):
    """A path as one smooth strip mesh draped over the terrain (3 vertices across)."""
    verts, faces = [], []
    pts = list(line)
    if closed and math.dist(pts[0], pts[-1]) < 1e-6:
      pts = pts[:-1]
    n = len(pts)
    for i, (x, y) in enumerate(pts):
      a = pts[(i - 1) % n] if closed else pts[max(0, i - 1)]
      b = pts[(i + 1) % n] if closed else pts[min(n - 1, i + 1)]
      dx, dy = b[0] - a[0], b[1] - a[1]
      L = math.hypot(dx, dy) or 1.0
      nx, ny = -dy / L, dx / L
      for o in (width / 2, 0.0, -width / 2):  # left, centre, right
        vx, vy = x + nx * o, y + ny * o
        verts.append((vx, vy, self.z(vx, vy) + lift))
    rows = n if closed else n - 1
    for i in range(rows):
      j = (i + 1) % n
      for k in range(2):
        a0, a1 = i * 3 + k, i * 3 + k + 1  # left->right across row i
        b0, b1 = j * 3 + k, j * 3 + k + 1
        # forward = +along, left = +normal: CCW from above is (a1, b1, b0), (a1, b0, a0)
        faces += [(a1, b1, b0), (a1, b0, a0)]
    self._mesh("path", verts, faces, mat)

  def patch(self, prefix, poly, mat, lift=0.01):
    """A star-shaped polygon (flower bed, pad) as a fan mesh draped over the terrain."""
    cx = sum(p[0] for p in poly) / len(poly)
    cy = sum(p[1] for p in poly) / len(poly)
    ring = []
    for (x, y) in poly:  # densify edges so the mesh follows the ground
      ring.append((x, y))
    verts = [(cx, cy, self.z(cx, cy) + lift)]
    for (x, y) in ring:
      for t in (0.5, 1.0):
        px, py = cx + (x - cx) * t, cy + (y - cy) * t
        verts.append((px, py, self.z(px, py) + lift))
    m = len(ring)
    area = sum(ring[i][0] * ring[(i + 1) % m][1] - ring[(i + 1) % m][0] * ring[i][1] for i in range(m))
    faces = []
    for i in range(m):
      j = (i + 1) % m
      mi, oi, mj, oj = 1 + 2 * i, 2 + 2 * i, 1 + 2 * j, 2 + 2 * j
      tri = [(0, mi, mj), (mi, oi, oj), (mi, oj, mj)]
      faces += tri if area > 0 else [(a, c, b) for a, b, c in tri]
    self._mesh(prefix, verts, faces, mat)


# ---------------------------------------------------------------------------
# Furniture made of primitives
# ---------------------------------------------------------------------------


def bench(p: Park, x, y, yaw, plaza_z=None):
  """Park bench: 3 seat slats + 2 back slats (deck_wood) on cast-metal side frames."""
  z = plaza_z if plaza_z is not None else p.z(x, y)
  ca, sa = math.cos(yaw), math.sin(yaw)

  def at(u, v, w):  # u along the bench, v towards the back, w up
    return (x + ca * u - sa * v, y + sa * u + ca * v, z + w)

  for v in (-0.14, 0.0, 0.14):
    p.box("bench", at(0, v, 0.43), (0.8, 0.055, 0.018), "deck_wood_bench", yaw=yaw, group=2, collide=False)
  for w in (0.6, 0.76):
    p.box("bench", at(0, 0.25 + (w - 0.6) * 0.25, w), (0.8, 0.016, 0.06), "deck_wood_bench", yaw=yaw, group=2, collide=False)
  # cast side frames: a front leg, a raked back leg/back support, and the armrest
  for u in (-0.68, 0.68):
    p.cyl("bench", at(u, -0.18, 0), at(u, -0.18, 0.62), 0.022, "metal_bench", group=2, collide=False, kind="capsule")
    p.cyl("bench", at(u, 0.2, 0), at(u, 0.3, 0.84), 0.022, "metal_bench", group=2, collide=False, kind="capsule")
    p.cyl("bench", at(u, -0.24, 0.63), at(u, 0.2, 0.63), 0.018, "metal_bench", group=2, collide=False, kind="capsule")
  # one invisible collider for the whole bench
  c = at(0, 0.05, 0.42)
  p.box("bench_col", c, (0.85, 0.3, 0.42), "collider", yaw=yaw, group=1)


def lamp(p: Park, x, y, z=None):
  z = p.z(x, y) if z is None else z
  p.cyl("lamp_post", (x, y, z), (x, y, z + 3.2), 0.045, "metal_lamp")
  p.cyl("lamp_post", (x, y, z), (x, y, z + 0.35), 0.075, "metal_lamp", group=2, collide=False)
  p.box("lamp_head", (x, y, z + 3.28), (0.13, 0.13, 0.03), "metal_lamp", group=2, collide=False)
  p.box("lamp_glow", (x, y, z + 3.18), (0.1, 0.1, 0.08), "glow_lamp", group=2, collide=False)
  p.box("lamp_head", (x, y, z + 3.08), (0.12, 0.12, 0.015), "metal_lamp", group=2, collide=False)


def picnic_table(p: Park, x, y, yaw):
  z = p.z(x, y)
  ca, sa = math.cos(yaw), math.sin(yaw)

  def at(u, v, w):
    return (x + ca * u - sa * v, y + sa * u + ca * v, z + w)

  for v in (-0.24, -0.08, 0.08, 0.24):
    p.box("picnic", at(0, v, 0.74), (0.9, 0.075, 0.02), "deck_wood_table", yaw=yaw, group=2, collide=False)
  for v in (-0.62, 0.62):
    p.box("picnic", at(0, v, 0.44), (0.9, 0.12, 0.02), "deck_wood_table", yaw=yaw, group=2, collide=False)
  for u in (-0.7, 0.7):
    for s in (-1, 1):
      p.cyl("picnic", at(u, s * 0.7, 0), at(u, s * 0.1, 0.72), 0.03, "deck_wood_table", group=2, collide=False)
    p.box("picnic", at(u, 0, 0.42), (0.04, 0.72, 0.03), "deck_wood_table", yaw=yaw, group=2, collide=False)
  p.box("picnic_col", at(0, 0, 0.4), (0.95, 0.78, 0.4), "collider", yaw=yaw, group=1)


def playground(p: Park):
  x0, y0, x1, y1 = PLAYGROUND
  z = p.z((x0 + x1) / 2, (y0 + y1) / 2)
  # sand / bark-mulch pad with a timber border
  p.box("play_pad", ((x0 + x1) / 2, (y0 + y1) / 2, z + 0.004), ((x1 - x0) / 2, (y1 - y0) / 2, 0.01), "gravel_sand", group=2, collide=False)
  for (ax, ay, bx, by) in [(x0, y0, x1, y0), (x0, y1, x1, y1), (x0, y0, x0, y1), (x1, y0, x1, y1)]:
    p.cyl("play_border", (ax, ay, z + 0.03), (bx, by, z + 0.03), 0.05, "deck_wood_play", group=2, collide=False, kind="capsule")
  # swing set (two A-frames and a top bar), two seats on chains
  sx0, sx1, sy = x0 + 0.6, x0 + 3.4, y0 + 2.6
  top = z + 2.2
  for sxx in (sx0, sx1):
    for dy in (-0.75, 0.75):
      p.cyl("swing_frame", (sxx, sy + dy, z), (sxx, sy, top), 0.045, "metal_play_green")
  p.cyl("swing_bar", (sx0, sy, top), (sx1, sy, top), 0.05, "metal_play_green", group=2, collide=False)
  for cx in (sx0 + 0.85, sx1 - 0.85):
    for dx in (-0.2, 0.2):
      p.cyl("swing_chain", (cx + dx, sy, top), (cx + dx, sy, z + 0.48), 0.007, "metal_chain", group=2, collide=False)
    p.box("swing_seat", (cx, sy, z + 0.46), (0.24, 0.1, 0.02), "metal_play_red", group=2, collide=False)
  # climbing tower in the north-east corner; its slide runs south, clear of the swing set
  tx, ty = x1 - 1.4, y1 - 1.15
  ph = z + 1.1
  for dx in (-0.6, 0.6):
    for dy in (-0.6, 0.6):
      p.box("tower_post", (tx + dx, ty + dy, z + 1.0), (0.05, 0.05, 1.0), "deck_wood_play")
  p.box("tower_deck", (tx, ty, ph), (0.65, 0.65, 0.03), "deck_wood_play", group=2, collide=False)
  for dy in (-0.6, 0.6):
    p.box("tower_rail", (tx, ty + dy, ph + 0.55), (0.6, 0.02, 0.05), "deck_wood_play", group=2, collide=False)
  # roof (two pitched panels)
  for s in (-1, 1):
    ang = 0.6 * s
    p.box("tower_roof", (tx, ty + 0.36 * s, z + 2.25), (0.75, 0.42, 0.02), "metal_play_red", group=2, collide=False,
          xyaxes=(1, 0, 0, 0, math.cos(ang), -math.sin(ang) * 1.0))
  # ladder on the north side
  for dx in (-0.22, 0.22):
    p.cyl("tower_ladder", (tx + dx, ty + 1.05, z), (tx + dx, ty + 0.66, ph), 0.025, "metal_play_green", group=2, collide=False)
  for k in range(1, 5):
    f = k / 5
    yy = ty + 1.05 - 0.39 * f
    p.cyl("tower_ladder", (tx - 0.22, yy, z + f * 1.1), (tx + 0.22, yy, z + f * 1.1), 0.018, "metal_play_green", group=2, collide=False)
  # slide down to the south (the ladder is on the north side)
  L = 2.3
  ang = math.atan2(1.05, L)
  dx, dz = math.cos(ang), -math.sin(ang)
  sys_ = ty - 0.65
  cy, cz = sys_ - L / 2, ph - 0.55
  axes = (0, -dx, dz, 1, 0, 0)
  p.box("slide", (tx, cy, cz), (math.hypot(L, 1.05) / 2, 0.24, 0.02), "metal_slide", group=2, collide=False, xyaxes=axes)
  for s in (-1, 1):
    p.box("slide_side", (tx + 0.25 * s, cy, cz + 0.06), (math.hypot(L, 1.05) / 2, 0.015, 0.07), "metal_slide", group=2, collide=False, xyaxes=axes)
  p.box("slide_col", (tx, cy, z + 0.35), (0.3, L / 2, 0.35), "collider", group=1)
  # springy rider: south-west corner, outside the swing seats' arc
  rx, ry = x0 + 1.0, y0 + 0.9
  p.cyl("spring", (rx, ry, z), (rx, ry, z + 0.35), 0.06, "metal_chain", group=2, collide=False)
  p.box("rider", (rx, ry, z + 0.48), (0.28, 0.1, 0.12), "metal_play_yellow")


def fence(p: Park):
  """Post-and-rail fence along |x|, |y| = FENCE, with invisible walls behind it."""
  F = FENCE
  for (ax, ay, bx, by) in [(-F, -F, F, -F), (F, -F, F, F), (F, F, -F, F), (-F, F, -F, -F)]:
    L = math.hypot(bx - ax, by - ay)
    n = int(round(L / 2.4))
    for i in range(n + 1):
      t = i / n
      x, y = ax + (bx - ax) * t, ay + (by - ay) * t
      z = p.z(x, y)
      p.box("fence_post", (x, y, z + 0.5), (0.05, 0.05, 0.55), "deck_wood_fence", group=2, collide=False)
    for w in (0.45, 0.85):
      zr = p.z((ax + bx) / 2, (ay + by) / 2) + w
      p.box("fence_rail", ((ax + bx) / 2, (ay + by) / 2, zr), (L / 2 + 0.05, 0.025, 0.05), "deck_wood_fence",
            yaw=math.atan2(by - ay, bx - ax), group=2, collide=False)
    # invisible wall keeps robots inside the park
    p.box("fence_col", ((ax + bx) / 2, (ay + by) / 2, 0.6), (L / 2 if ax != bx else 0.08, L / 2 if ay != by else 0.08, 0.6), "collider", group=1)


# ---------------------------------------------------------------------------


def build_park() -> None:
  b = SceneBuilder("park")
  for name, rgba in {
    "grass_ground": "0.36 0.5 0.26 1",
    "concrete_step": "0.74 0.73 0.7 1",
    "concrete_kerb": "0.7 0.69 0.66 1",
    "concrete_ramp": "0.72 0.71 0.68 1",
    "concrete_planter": "0.66 0.65 0.62 1",
    "stone_rubble": "0.56 0.53 0.49 1",
    "stone_wall": "0.62 0.6 0.56 1",
    "stone_edge": "0.6 0.58 0.54 1",
    "paving_plaza": "0.78 0.75 0.7 1",
    "paving_plateau": "0.74 0.71 0.66 1",
    "gravel_path": "0.78 0.72 0.62 1",
    "gravel_pad": "0.62 0.6 0.57 1",
    "gravel_sand": "0.86 0.78 0.62 1",
    "dirt_bed": "0.36 0.27 0.2 1",
    "dirt_pond": "0.16 0.15 0.1 1",
    "water_pond": "0.3 0.42 0.45 0.82",
    "deck_wood_bench": "0.66 0.5 0.36 1",
    "deck_wood_table": "0.62 0.48 0.34 1",
    "deck_wood_fence": "0.55 0.44 0.33 1",
    "deck_wood_play": "0.7 0.55 0.38 1",
    "metal_bench": "0.18 0.2 0.2 1",
    "metal_lamp": "0.16 0.17 0.18 1",
    "metal_sign": "0.92 0.74 0.18 1",
    "metal_chain": "0.6 0.6 0.62 1",
    "metal_rail": "0.5 0.52 0.55 1",
    "metal_slide": "0.78 0.8 0.82 1",
    "metal_play_green": "0.2 0.45 0.32 1",
    "metal_play_red": "0.72 0.2 0.16 1",
    "metal_play_yellow": "0.9 0.7 0.15 1",
    "glow_lamp": "1 0.9 0.7 1",
    # alpha must be > 0: MuJoCo ray casts (LiDAR, depth) skip alpha-0 geoms; the renderer skips this material by name
    "collider": "0.5 0.5 0.5 0.002",
  }.items():
    b.mat(name, rgba)
  h = park_heights()
  p = Park(b, h)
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
  grass_holes: list[list[list[float]]] = []
  decor: list[dict] = []

  # --- Step plaza (west): paved square with kerbs, planters, benches and the 3.5 cm steps ----------
  # Steps kept low because the placeholder Go2 policy is blind and flat-trained (6 cm stops it).
  sx, sy = STEPS
  px0, py0, px1, py1 = sx - 4.4, sy - 3.0, sx + 3.6, sy + 3.0
  b.box_minmax("plaza", (px0, py0, -0.02), (px1, py1, 0.006), "paving_plaza", group=2, collide=False)
  for (ax, ay, bx, by) in [(px0, py0, px1, py0), (px0, py1, px1, py1), (px0, py0, px0, py1), (px1, py0, px1, py1)]:
    w = 0.12
    b.box_minmax("plaza_kerb", (min(ax, bx) - w, min(ay, by) - w, -0.02), (max(ax, bx) + w, max(ay, by) + w, 0.012), "concrete_kerb", group=2, collide=False)
  grass_holes.append(rect(px0 - 0.25, py0 - 0.25, px1 + 0.25, py1 + 0.25))
  rise, run = 0.035, 0.5
  for i in range(3):
    top = (i + 1) * rise
    b.box_minmax("step", (sx - 2.5 + i * run, sy - 1.5, 0), (sx - 2.5 + (i + 1) * run, sy + 1.5, top), "concrete_step")
    b.box_minmax("step", (sx + 2.5 - (i + 1) * run, sy - 1.5, 0), (sx + 2.5 - i * run, sy + 1.5, top), "concrete_step")
  b.box_minmax("step", (sx - 2.5 + 3 * run, sy - 1.5, 0), (sx + 2.5 - 3 * run, sy + 1.5, 3 * rise), "concrete_step")
  # raised planters at the plaza's west corners (soil + shrubs + flowers)
  for cy in (py0 + 0.75, py1 - 0.75):
    cx = px0 + 1.0
    b.box_minmax("planter", (cx - 0.7, cy - 0.55, 0), (cx + 0.7, cy + 0.55, 0.42), "concrete_planter")
    b.box_minmax("planter_soil", (cx - 0.6, cy - 0.45, 0.42), (cx + 0.6, cy + 0.45, 0.43), "dirt_bed", group=2, collide=False)
    decor.append({"kind": "bushes", "points": [[cx - 0.25, cy + 0.1], [cx + 0.3, cy - 0.1]], "scale": [0.35, 0.45], "seed": 40 + int(cy)})
    decor.append({"kind": "flowers", "polygon": rect(cx - 0.58, cy - 0.43, cx + 0.58, cy + 0.43), "density": 22, "seed": 41,
                  "colors": ["#f2f0e6", "#c7a3d9", "#8f6bb5"]})
  for bx_ in (sx - 1.6, sx + 1.6):
    bench(p, bx_, py1 - 0.45, 0.0, plaza_z=0.006)
  lamp(p, px0 + 0.3, py0 + 0.3, 0.006)
  lamp(p, px1 - 0.3, py1 - 0.3, 0.006)
  # low hedges along the plaza's south side, leaving the east entrance open
  decor.append({"kind": "hedge", "path": [[px0 + 0.2, py0 - 0.7], [px1 - 1.6, py0 - 0.7]], "height": 0.7, "width": 0.55, "seed": 50})
  b.box_minmax("hedge_col", (px0 + 0.2, py0 - 0.98, 0), (px1 - 1.6, py0 - 0.42, 0.7), "collider", group=1)

  # --- Rubble test pad (south): gravel pad, kerb border, hazard sign ------------------------------
  # Flat slabs 1-2.4 cm tall. Taller rubble trips the blind flat-terrain placeholder policy.
  rx0, ry0, rx1, ry1 = RUBBLE
  b.box_minmax("rubble_pad", (rx0 - 0.4, ry0 - 0.4, -0.02), (rx1 + 0.4, ry1 + 0.4, 0.005), "gravel_pad", group=2, collide=False)
  qx0, qy0, qx1, qy1, w = rx0 - 0.4, ry0 - 0.4, rx1 + 0.4, ry1 + 0.4, 0.16
  for lo, hi in [((qx0 - w, qy0 - w), (qx1 + w, qy0)), ((qx0 - w, qy0), (qx0, qy1 + w)), ((qx1, qy0), (qx1 + w, qy1 + w)),
                 ((qx0, qy1), (-1.2, qy1 + w)), ((1.2, qy1), (qx1, qy1 + w))]:
    b.box_minmax("rubble_kerb", (lo[0], lo[1], -0.02), (hi[0], hi[1], 0.012), "concrete_kerb", group=2, collide=False)
  grass_holes.append(rect(rx0 - 0.7, ry0 - 0.7, rx1 + 0.7, ry1 + 0.7))
  for _ in range(55):
    x, y = rng.uniform(rx0, rx1), rng.uniform(ry0, ry1)
    hx, hy = rng.uniform(0.1, 0.28), rng.uniform(0.1, 0.22)
    hz = rng.uniform(0.005, 0.012)
    b.box("rubble", (x, y, hz), (hx, hy, hz), "stone_rubble", yaw=float(rng.uniform(0, math.pi)))
  # sign at the pad's north-east corner, facing the lawn
  sgx, sgy = rx1 + 1.1, ry1 + 0.9
  p.cyl("sign_post", (sgx - 0.35, sgy, 0), (sgx - 0.35, sgy, 1.3), 0.03, "metal_lamp")
  p.cyl("sign_post", (sgx + 0.35, sgy, 0), (sgx + 0.35, sgy, 1.3), 0.03, "metal_lamp")
  p.box("sign_board", (sgx, sgy, 1.05), (0.45, 0.02, 0.28), "metal_sign", group=2, collide=False)
  p.box("sign_band", (sgx, sgy - 0.022, 1.05), (0.4, 0.002, 0.05), "metal_lamp", group=2, collide=False)

  # --- Ramp + plateau (east): concrete ramp deck, stone retaining walls with rails ---------------
  ry_lo, ry_hi = RAMP_Y - RAMP_HALF, RAMP_Y + RAMP_HALF
  L = math.hypot(RAMP_X1 - RAMP_X0, RAMP_TOP)
  ang = math.atan2(RAMP_TOP, RAMP_X1 - RAMP_X0)
  ax_ = (math.cos(ang), 0, math.sin(ang))
  midx, midz = (RAMP_X0 + RAMP_X1) / 2, RAMP_TOP / 2
  nzv = (-math.sin(ang), 0, math.cos(ang))
  t = 0.02
  p.box("ramp_deck", (midx + nzv[0] * (0.007 - t / 2), RAMP_Y, midz + nzv[2] * (0.007 - t / 2)), (L / 2, RAMP_HALF, t / 2), "concrete_ramp",
        group=2, collide=False, xyaxes=(*ax_, 0, 1, 0))
  b.box_minmax("plateau_paving", (RAMP_X1, ry_lo + 0.05, RAMP_TOP - 0.02), (PLATEAU_X1, ry_hi - 0.05, RAMP_TOP + 0.007), "paving_plateau", group=2, collide=False)
  grass_holes.append(rect(RAMP_X0 - 0.2, ry_lo - 0.45, RAMP_X1 + 0.1, ry_hi + 0.45))
  grass_holes.append(rect(RAMP_X1 - 0.1, ry_lo - 0.45, PLATEAU_X1 + 0.5, ry_hi + 0.45))
  # retaining walls: tilted along the ramp (top = surface + parapet), flat along the plateau
  para, wt = 0.32, 0.18
  for yw in (ry_lo - wt, ry_hi + wt):
    hz = 1.0
    p.box("ramp_wall", (midx - nzv[0] * (hz - para), yw, midz - nzv[2] * (hz - para) + 0.0), (L / 2 + 0.02, wt, hz), "stone_wall",
          xyaxes=(*ax_, 0, 1, 0))
    b.box_minmax("plateau_wall", (RAMP_X1, yw - wt, 0), (PLATEAU_X1 + 2 * wt, yw + wt, RAMP_TOP + para), "stone_wall")
    # handrail on posts
    for k in range(6):
      f = k / 5
      xx = RAMP_X0 + 0.3 + f * (PLATEAU_X1 - RAMP_X0 - 0.3)
      zz = min(RAMP_TOP, max(0.0, (xx - RAMP_X0) / (RAMP_X1 - RAMP_X0) * RAMP_TOP)) + para
      p.cyl("ramp_rail", (xx, yw, zz), (xx, yw, zz + 0.62), 0.025, "metal_rail", group=2, collide=False)
    p.cyl("ramp_rail", (RAMP_X0 + 0.3, yw, para + 0.62 + 0.3 * math.tan(ang) * 0), (RAMP_X1, yw, RAMP_TOP + para + 0.62), 0.028, "metal_rail", group=2, collide=False)
    p.cyl("ramp_rail", (RAMP_X1, yw, RAMP_TOP + para + 0.62), (PLATEAU_X1, yw, RAMP_TOP + para + 0.62), 0.028, "metal_rail", group=2, collide=False)
  b.box_minmax("plateau_wall", (PLATEAU_X1, ry_lo - 2 * wt, 0), (PLATEAU_X1 + 2 * wt, ry_hi + 2 * wt, RAMP_TOP + para), "stone_wall")
  bench(p, PLATEAU_X1 - 0.55, RAMP_Y + 1.6, 1.5 * math.pi, plaza_z=RAMP_TOP + 0.007)

  # --- Pond (west of the lawn): water surface, dark bed, edge stones (colliders) -------------------
  pcx, pcy, pa, pb = POND
  zp = 0.0
  b.geoms.append(f'    <geom name="pond_bed" type="ellipsoid" pos="{pcx} {pcy} {zp + 0.004}" size="{pa - 0.05} {pb - 0.05} 0.004" material="dirt_pond" group="2" contype="0" conaffinity="0"/>')
  b.geoms.append(f'    <geom name="pond_water" type="ellipsoid" pos="{pcx} {pcy} {zp + 0.05}" size="{pa - 0.1} {pb - 0.1} 0.006" material="water_pond" group="2" contype="0" conaffinity="0"/>')
  n_st = 44
  for i in range(n_st):
    t = 2 * math.pi * (i + rng.uniform(-0.15, 0.15)) / n_st
    ex, ey = pcx + pa * math.cos(t), pcy + pb * math.sin(t)
    tang = math.atan2(pb * math.cos(t), -pa * math.sin(t))
    hz = rng.uniform(0.05, 0.09)
    p.box("pond_stone", (ex, ey, zp + hz), (rng.uniform(0.2, 0.28), rng.uniform(0.13, 0.2), hz), "stone_edge", yaw=tang + rng.uniform(-0.3, 0.3))
  grass_holes.append(ellipse(pcx, pcy, pa + 0.35, pb + 0.35))
  # boulders and planting on the far (west/north) bank
  decor.append({"kind": "rocks", "points": [[round(pcx + (pa + 0.55) * math.cos(t), 2), round(pcy + (pb + 0.55) * math.sin(t), 2)] for t in (2.2, 2.6, 3.4, 4.1, 0.9)],
                "scale": [0.22, 0.5], "seed": 61})
  decor.append({"kind": "bushes", "points": [[pcx - 3.9, pcy + 1.0], [pcx - 2.6, pcy + 2.6], [pcx - 0.8, pcy + 3.0], [pcx - 3.6, pcy - 1.4]], "scale": [0.6, 0.9], "seed": 62})
  decor.append({"kind": "flowers", "polygon": ellipse(pcx - 1.6, pcy + 2.75, 1.4, 0.45, 12, 0.35), "density": 18, "seed": 63,
                "colors": ["#f7f3e8", "#f3d34a", "#e9e4f5"]})
  bench(p, pcx + 1.2, pcy - pb - 1.15, math.pi)

  # --- Playground (north) -------------------------------------------------------------------------
  playground(p)
  x0, y0, x1, y1 = PLAYGROUND
  grass_holes.append(rect(x0 - 0.15, y0 - 0.15, x1 + 0.15, y1 + 0.15))
  decor.append({"kind": "hedge", "path": [[x0 - 0.9, y0 + 0.4], [x0 - 0.9, y1 + 0.6], [x1 + 0.9, y1 + 0.6], [x1 + 0.9, y0 + 0.4]], "height": 0.85, "width": 0.6, "seed": 71})
  for (ax, ay, bx, by) in [(x0 - 0.9, y0 + 0.4, x0 - 0.9, y1 + 0.6), (x0 - 0.9, y1 + 0.6, x1 + 0.9, y1 + 0.6), (x1 + 0.9, y1 + 0.6, x1 + 0.9, y0 + 0.4)]:
    b.box_minmax("hedge_col", (min(ax, bx) - 0.28, min(ay, by) - 0.28, 0), (max(ax, bx) + 0.28, max(ay, by) + 0.28, 0.85), "collider", group=1)
  bench(p, x0 + 0.9, y0 - 1.1, math.pi)
  bench(p, x1 - 0.9, y0 - 1.1, math.pi)

  # --- Picnic area (east) --------------------------------------------------------------------------
  picnic_table(p, PICNIC[0] - 1.2, PICNIC[1] + 0.8, 0.3)
  picnic_table(p, PICNIC[0] + 1.3, PICNIC[1] - 0.9, -0.2)

  # --- Paths ---------------------------------------------------------------------------------------
  ring_r = 6.3
  ring = catmull([(ring_r * (1 + 0.05 * math.sin(3 * a)) * math.cos(a), ring_r * (1 + 0.05 * math.sin(3 * a)) * math.sin(a))
                  for a in np.linspace(0, 2 * math.pi, 14, endpoint=False)], closed=True)
  spokes = [
    [(5.4, -3.2), (5.2, -4.6), (5.6, -5.9), (RAMP_X0 - 0.1, RAMP_Y)],  # ramp
    [(0.3, -6.2), (-0.2, -7.0), (0.0, ry1 + 0.5)],  # rubble pad
    [(-4.4, -4.4), (px1 - 0.2, sy + 1.0)],  # plaza
    [(-6.2, 1.2), (-7.4, 0.9), (pcx + pa + 0.5, pcy + 0.1)],  # pond
    [(-3.6, 5.2), (-5.6, 6.0), (-7.4, 6.3)],  # mound
    [(0.2, 6.3), (-0.3, 7.4), (0.0, y0 - 0.1)],  # playground
    [(4.5, 4.5), (5.6, 5.9), (6.4, 7.0)],  # hill
    [(6.2, 0.9), (8.5, 1.6), (10.5, 1.3), (PICNIC[0] - 0.5, PICNIC[1] - 0.2)],  # picnic
    # wandering perimeter walk: plaza -> pond -> north woods -> playground
    [(px0 + 0.1, py1 - 0.2), (-14.5, -2.0), (pcx - pa - 0.9, pcy - 1.2), (-15.2, 4.5), (-13.5, 10.5), (-8.0, 12.8), (x0 - 1.8, 11.4)],
    # east walk: playground -> behind the hill -> picnic
    [(x1 + 1.7, 11.0), (7.5, 14.2), (14.0, 14.5), (15.8, 9.0), (15.0, 4.0), (PICNIC[0] + 0.8, PICNIC[1] + 0.9)],
    # south walk: rubble pad -> plateau foot
    [(rx1 + 0.5, ry0 + 0.5), (7.0, -13.2), (11.5, -11.5), (14.5, -9.8), (PLATEAU_X1 + 1.8, ry_lo + 0.8)],
  ]
  path_lines = [ring] + [catmull(s) for s in spokes]
  widths = [1.4] + [1.2] * 8 + [1.1] * 3
  for line, w in zip(path_lines, widths):
    p.path(line, w, "gravel_path", closed=line is ring)
    if line is ring:  # a closed loop can't be one even-odd polygon: cover it with overlapping arcs
      k = len(line) // 6
      for i in range(6):
        grass_holes.append(offset_polygon(line[i * k: min(len(line), (i + 1) * k + 3)], w / 2 + 0.1))
    else:
      grass_holes.append(offset_polygon(line, w / 2 + 0.1))

  # --- Benches and lamps along the lawn ring (outside the ring, facing the lawn) ------------------
  for ang_ in (0.92, 3.4, 5.45, 6.09):  # 0.92, not 1.16: that one sat on the playground bench
    rr = ring_r + 1.25
    bench(p, rr * math.cos(ang_), rr * math.sin(ang_), ang_ - math.pi / 2)
  for ang_ in (0.465, 1.86, 4.35):
    rr = ring_r + 1.05
    lamp(p, rr * math.cos(ang_), rr * math.sin(ang_))
  lamp(p, PICNIC[0] - 2.6, PICNIC[1] + 1.9)
  lamp(p, 3.2, 9.6)

  # --- Flower beds (kidney shapes outside the ring, between the spokes) --------------------------
  beds = []
  for a0, a1, r0 in [(0.22, 0.62, 7.6), (1.62, 2.0, 7.7), (3.2, 3.45, 8.2), (4.4, 4.62, 7.7), (4.98, 5.25, 7.6)]:
    outer = [((r0 + 1.1 + 0.25 * math.sin(7 * a)) * math.cos(a), (r0 + 1.1 + 0.25 * math.sin(7 * a)) * math.sin(a)) for a in np.linspace(a0, a1, 7)]
    inner = [(r0 * math.cos(a), r0 * math.sin(a)) for a in np.linspace(a1, a0, 7)]
    poly = [[round(x, 2), round(y, 2)] for x, y in outer + inner]
    beds.append(poly)
    p.patch("bed_soil", poly, "dirt_bed", lift=0.014)
  palettes = [["#d8434e", "#f2c14e", "#f7f1e3"], ["#8e6cc0", "#c9a8e8", "#f7f1e3"], ["#f28c38", "#f2c14e", "#d8434e"],
              ["#e86a92", "#f7f1e3", "#b3d1f2"], ["#f2c14e", "#f7f1e3", "#8e6cc0"]]
  for i, poly in enumerate(beds):
    decor.append({"kind": "flowers", "polygon": poly, "density": 26, "seed": 80 + i, "colors": palettes[i % len(palettes)]})
    decor.append({"kind": "bushes", "polygon": poly, "density": 0.5, "scale": [0.3, 0.5], "seed": 90 + i})
    grass_holes.append(poly)

  # --- Trees: clusters of mixed species, trunk colliders inside the fence --------------------------
  paths_all = path_lines
  keep_clear = [
    (LAWN[0], LAWN[1], 8.2), (HILL[0], HILL[1], 4.6), (MOUND[0], MOUND[1], 3.2), (pcx, pcy, pa + 1.2),
    (sx, sy, 5.5), (0, -11, 5.0), (PICNIC[0], PICNIC[1], 3.4), (0.0, 10.7, 5.0),
  ]
  rects_clear = [(RAMP_X0 - 1.5, ry_lo - 1.6, PLATEAU_X1 + 1.6, ry_hi + 1.6)]

  def clear_at(x, y, margin=0.0):
    if any(math.hypot(x - cx, y - cy) < r + margin for cx, cy, r in keep_clear):
      return False
    if any(a - margin < x < c + margin and b_ - margin < y < d + margin for a, b_, c, d in rects_clear):
      return False
    return all(dist_to_polyline(x, y, ln) > 1.8 for ln in paths_all)

  clusters = [
    # (cx, cy, radius, count, species weights broadleaf/conifer/birch)
    (-15.5, 14.5, 3.6, 7, (0.2, 0.8, 0.0)),
    (-7.5, 16.2, 3.0, 4, (0.8, 0.0, 0.2)),
    (5.5, 16.5, 3.0, 4, (0.7, 0.3, 0.0)),
    (15.8, 16.0, 3.0, 5, (0.0, 0.2, 0.8)),
    (17.0, 7.0, 2.6, 3, (0.8, 0.2, 0.0)),
    (17.0, -2.5, 2.4, 3, (0.6, 0.0, 0.4)),
    (16.0, -15.0, 3.2, 6, (0.1, 0.9, 0.0)),
    (7.5, -16.6, 2.8, 4, (0.7, 0.0, 0.3)),
    (-7.5, -16.2, 3.0, 5, (0.6, 0.4, 0.0)),
    (-16.2, -12.5, 3.0, 5, (0.8, 0.2, 0.0)),
    (-16.8, -2.0, 2.2, 3, (0.0, 0.0, 1.0)),
    (-6.0, 3.6, 1.0, 1, (1.0, 0.0, 0.0)),
    (3.5, -15.5, 2.0, 2, (0.0, 0.0, 1.0)),
    (10.5, -1.2, 1.2, 1, (1.0, 0.0, 0.0)),
  ]
  trees: dict[str, list[list[float]]] = {"broadleaf": [], "conifer": [], "birch": []}
  placed: list[tuple[float, float]] = []
  for cx, cy, rad, cnt, wts in clusters:
    got = 0
    for _ in range(200):
      if got >= cnt:
        break
      a, r = rng.uniform(0, 2 * math.pi), rad * math.sqrt(rng.uniform(0, 1))
      x, y = cx + r * math.cos(a), cy + r * math.sin(a)
      if max(abs(x), abs(y)) > FENCE - 0.8 or not clear_at(x, y):
        continue
      if any(math.hypot(x - qx, y - qy) < 3.0 for qx, qy in placed):
        continue
      sp = ["broadleaf", "conifer", "birch"][int(rng.choice(3, p=np.array(wts) / sum(wts)))]
      trees[sp].append([round(x, 2), round(y, 2)])
      placed.append((x, y))
      got += 1
  for (x, y) in placed:
    z = p.z(x, y)
    p.geom("tree_trunk", f'type="cylinder" pos="{x:.2f} {y:.2f} {z + 1.0:.2f}" size="0.15 1.0" material="collider" group="0"')
  # treeline outside the fence (unreachable: no colliders), 2-3 staggered rows
  line_pts: dict[str, list[list[float]]] = {"broadleaf": [], "conifer": [], "birch": []}
  for row, off in enumerate((21.0, 24.5, 28.0)):
    s_ = -31.0 + rng.uniform(0, 2)
    while s_ < 31:
      for side in range(4):
        jitter = rng.uniform(-1.0, 1.0)
        u, v = s_ + rng.uniform(-0.8, 0.8), off + jitter
        x, y = [(u, -v), (v, u), (-u, v), (-v, -u)][side]
        r_ = rng.uniform()
        sp = "conifer" if r_ < 0.4 + 0.15 * row else ("birch" if r_ < 0.55 + 0.1 * row else "broadleaf")
        line_pts[sp].append([round(x, 2), round(y, 2)])
      s_ += rng.uniform(3.6, 5.2)
  for sp, pts in trees.items():
    if pts:
      decor.append({"kind": "trees", "species": sp, "points": pts, "scale": [0.85, 1.25], "seed": 100 + len(sp)})
  for sp, pts in line_pts.items():
    if pts:
      decor.append({"kind": "trees", "species": sp, "points": pts, "scale": [0.95, 1.4], "seed": 200 + len(sp), "shadows": False})

  # --- Bushes and rocks: path edges, tree bases, fence line --------------------------------------
  bush_pts = []
  for cx, cy, rad, cnt, _ in clusters:
    for _ in range(cnt + 2):
      a, r = rng.uniform(0, 2 * math.pi), rad * 0.8 + rng.uniform(0.5, 2.2)
      x, y = cx + r * math.cos(a), cy + r * math.sin(a)
      if max(abs(x), abs(y)) < FENCE - 0.8 and clear_at(x, y, 0.3) and all(math.hypot(x - qx, y - qy) > 1.0 for qx, qy in placed):
        bush_pts.append([round(x, 2), round(y, 2)])
  # inside the fence, a loose shrub border
  for _ in range(70):
    side, u = rng.integers(4), rng.uniform(-FENCE + 1, FENCE - 1)
    v = FENCE - rng.uniform(0.7, 1.6)
    x, y = [(u, -v), (v, u), (-u, v), (-v, -u)][side]
    if clear_at(x, y, 0.2) and all(math.hypot(x - qx, y - qy) > 1.0 for qx, qy in placed):
      bush_pts.append([round(x, 2), round(y, 2)])
  decor.append({"kind": "bushes", "points": bush_pts, "scale": [0.55, 1.1], "seed": 120})
  rock_pts = []
  for _ in range(40):
    x, y = rng.uniform(-18, 18), rng.uniform(-18, 18)
    if clear_at(x, y, 0.5):
      rock_pts.append([round(x, 2), round(y, 2)])
  decor.append({"kind": "rocks", "points": rock_pts, "scale": [0.12, 0.38], "seed": 130})
  # wildflower meadow patches in the corners (sparse)
  for i, (cx, cy) in enumerate([(-12.0, -16.5), (12.0, 17.2), (17.5, -8.0), (-17.5, 8.0)]):
    decor.append({"kind": "flowers", "polygon": ellipse(cx, cy, 2.2, 1.2, 12, 0.4 * i), "density": 5, "seed": 140 + i,
                  "colors": ["#f7f1e3", "#f2c14e", "#8e6cc0"]})

  fence(p)
  # Grass everywhere (one field, camera-centred; see decor/grass.ts)
  G = 27.0
  decor.insert(0, {"kind": "grass", "polygon": rect(-G, -G, G, G), "exclude": grass_holes, "density": 40, "height": 0.12, "seed": 1})

  out_dir = OUT / "park"
  extra_assets += "\n".join(p.mesh_assets) + "\n"
  b.write(out_dir, extra_world=world, extra_assets=extra_assets)

  def circle(cx, cy, rad, k=12):
    return [[round(cx + rad * math.cos(2 * math.pi * i / k), 2), round(cy + rad * math.sin(2 * math.pi * i / k), 2)] for i in range(k)]

  def wp(x, y, yaw=0.0):
    return dict(x=x, y=y, z=round(park_height_at(h, x, y), 3), yaw=yaw)

  regions = [
    dict(id="lawn", label="Central lawn", floor="ground", polygon=circle(0, 0, 3.5), waypoint=wp(0, 0), tags=["open"]),
    dict(id="hill", label="Big hill", floor="ground", polygon=circle(9, 9, 4.0), waypoint=wp(9, 9, math.pi / 4), tags=["slope"]),
    dict(id="mound", label="Small mound", floor="ground", polygon=circle(-10, 7, 2.5), waypoint=wp(-10, 7), tags=["slope"]),
    dict(id="ramp_bottom", label="Ramp (bottom)", floor="ground", polygon=[[4.5, -8], [6.0, -8], [6.0, -5], [4.5, -5]], waypoint=wp(5.2, -6.5), tags=["slope"]),
    dict(id="plateau", label="Plateau", floor="ground", polygon=[[10.5, -9], [13, -9], [13, -4], [10.5, -4]], waypoint=wp(11.6, -6.5, math.pi), tags=["open"]),
    dict(id="steps", label="Step plaza", floor="ground", polygon=[[-10.5, -8.5], [-5.5, -8.5], [-5.5, -5.5], [-10.5, -5.5]], waypoint=wp(-11.2, -7.0), tags=["steps"]),
    dict(id="rubble", label="Rubble test pad", floor="ground", polygon=[[-3.2, -13.8], [3.2, -13.8], [3.2, -8.2], [-3.2, -8.2]], waypoint=wp(0, -7.6, -math.pi / 2), tags=["rough"]),
    dict(id="pond", label="Pond", floor="ground", polygon=ellipse(pcx, pcy, pa + 1.2, pb + 1.2, 12), waypoint=wp(pcx + pa + 1.0, pcy, math.pi), tags=["open"]),
    dict(id="playground", label="Playground", floor="ground", polygon=rect(x0 - 0.5, y0 - 1.6, x1 + 0.5, y0), waypoint=wp(0.0, y0 - 0.9, math.pi / 2), tags=["open"]),
    dict(id="picnic", label="Picnic area", floor="ground", polygon=circle(PICNIC[0], PICNIC[1], 3.0), waypoint=wp(PICNIC[0] - 2.6, PICNIC[1], 0.0), tags=["open"]),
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
      dict(**{"from": "lawn", "to": "pond"}, type="open", point=[-6.5, 1.0], traversable=True),
      dict(**{"from": "lawn", "to": "playground"}, type="open", point=[0.0, 6.5], traversable=True),
      dict(**{"from": "lawn", "to": "picnic"}, type="open", point=[7.0, 1.0], traversable=True),
    ],
  }
  scene = {
    "id": "park",
    "mjcf": "scene.xml",
    "assets": [],
    "regions": "regions.json",
    "spawn": {"go2": {"pos": [0, 0, 0], "yaw": 0.0}, "g1": {"pos": [0, 0, 0], "yaw": 0.0}},
    "camera": {"distance": 3.4, "height": 1.6},
    "props": [],
    "decor": decor,
  }
  _write_atomic(out_dir / "regions.json", json.dumps(doc, indent=2))
  _write_atomic(out_dir / "scene.json", json.dumps(scene, separators=(",", ":")))
  n_trees = sum(len(v) for v in trees.values())
  n_line = sum(len(v) for v in line_pts.values())
  print(f"park: {len(b.geoms)} geoms, {n_trees} park trees (+{n_line} treeline), {len(decor)} decor items, hfield {PARK_N}x{PARK_N}, max h {h.max():.2f} m")


def _write_atomic(path: Path, text: str) -> None:
  tmp = path.with_suffix(path.suffix + ".tmp")
  tmp.write_text(text, encoding="utf-8")
  os.replace(tmp, path)
