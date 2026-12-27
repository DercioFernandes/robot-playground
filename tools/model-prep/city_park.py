"""City park (scenes-v2): a walled urban neighbourhood park on a street corner.

  uv run python scenes.py --only city_park

PLAN (MuJoCo world: +x east, +y north, z up, metres). References: see attribution/city_park.md.

  Park interior x -30..30, y -25..25 (60 x 50 m), brick wall + iron railing all round,
  inner hedge belt 0.8 m inside the wall. Gates: south (x -2.25..2.25) and east (y -0.25..4.25).
  Streets: south street (y -37.6..-29.6) and east street (x 34.6..42.6), 4 m sidewalks on the park
  side, 3.4 m on the far side, then a continuous street wall of 4-9 storey buildings. Quiet lanes
  and more buildings north and west (behind the wall, visual only).

  Ground: flat plane everywhere except one heightfield mound.
  * Fountain plaza: granite paving circle r 7.5 at (0, 2); tiered fountain r 2.6 in the middle;
    4 benches + 4 lamps on the diagonals, 4 crescent flower beds just outside.
  * Promenades (granite, 3.5 m): south gate -> plaza (x = 0), east gate -> plaza (y = 2), with an
    avenue of trees. North walk (3 m) from the plaza to the cafe kiosk.
  * Loop walk (gravel, 2.6 m): an oval through all four quadrants, benches/lamps/bins on it.
  * Cafe kiosk (6 x 3.2 m) on the north axis with a paved terrace and 4 table sets + parasols.
  * Pond NW: raised formal pond (ellipse 13.2 x 7.2 m) with a 0.3 m granite coping and a 1.05 m
    railing all round; a paved lookout bay on the south shore reached by a spur path.
  * Dog area NE (12 x 9 m, decomposed granite, 1.2 m fence, gate on the south side).
  * Playground SE (12 x 8.5 m, rubber surfacing, 1.0 m picket fence, gate on the north side):
    swings, sandpit, tower + slide, spring riders.
  * Grass mound SW: r 6.6 m, 0.45 m high (max slope 6 deg), a ring path (r 7.7, 2.2 m) around it.
  * Picnic lawn between the mound and the south promenade (2 picnic tables).

Walkability: every path >= 2.0 m wide, gates 4.5 m, flat; the only slope is the mound (6 deg, off
path). Everything solid has a box collider (trees: cylinder trunks, per the scene contract).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from park import catmull, ellipse, offset_polygon, rect
from scene_lib import OUT, PropLibrary, SceneBuilder, lint_overlaps, write_atomic

SID = "city_park"
DIR = OUT / SID
PROPS = DIR / "props"

PX, PY = 30.0, 25.0  # park interior half extents
WALL_T = 0.4
GATE_S = (-2.25, 2.25)  # x range of the south gate opening
GATE_E = (-0.25, 4.25)  # y range of the east gate opening
PLAZA = (0.0, 2.0, 7.5)
FOUNTAIN_R = 2.6
POND = (-19.5, 17.0, 6.6, 3.6, 0.1)  # cx, cy, a, b, rot (coping centreline)
DOG = (15.5, 14.0, 27.5, 23.0)
PLAY = (10.5, -22.0, 22.5, -13.5)
MOUND = (-18.0, -14.0, 6.6, 0.45)  # centre on a 2 m grid: the grass texture tile, so the mound mesh UVs line up  # cx, cy, radius, height
RING_R = 7.7
KIOSK = (-3.0, 20.4, 3.0, 23.6)
TERRACE = (-8.0, 17.0, 8.0, 20.4)
LOOP_CTRL = [(0, -12), (10, -10.5), (17, -5), (19.5, 2), (17.5, 9), (10, 13.5), (0, 16), (-10, 13), (-17, 8),
             (-19.5, 2), (-17, -4.5), (-10, -10.5)]
# outside
SW_S = (-29.4 - 0.0, -25.0 - WALL_T)  # south sidewalk y range (lo, hi)
ST_S = (-37.6, -29.6)  # south street y
FAR_S = (-41.0, -37.6)
SW_E = (PX + WALL_T, 34.4)
ST_E = (34.6, 42.6)
FAR_E = (42.6, 46.0)

MATS = {
  "grass_ground": "0.36 0.5 0.26 1",
  "gravel_path": "0.84 0.78 0.68 1",
  "gravel_dog": "0.74 0.68 0.58 1",
  "stone_paving_plaza": "0.93 0.92 0.9 1",
  "stone_paving_walk": "0.86 0.86 0.85 1",
  "stone_paving_coping": "0.8 0.79 0.76 1",
  "stone_paving_sidewalk": "0.8 0.8 0.79 1",
  "concrete_kerb": "0.78 0.77 0.74 1",
  "concrete_cap": "0.82 0.8 0.76 1",
  "concrete_base": "0.7 0.69 0.66 1",
  "asphalt_street": "0.62 0.62 0.63 1",
  "road_paint": "0.93 0.93 0.9 1",
  "road_paint_yellow": "0.93 0.78 0.25 1",
  "wall_brick_park": "0.78 0.52 0.42 1",
  "metal_iron": "0.1 0.11 0.11 1",
  "metal_grate": "0.2 0.2 0.2 1",
  "metal_galv": "0.62 0.64 0.66 1",
  "metal_chain": "0.6 0.6 0.62 1",
  "metal_slide": "0.8 0.82 0.84 1",
  "painted_metal_green": "0.22 0.38 0.3 1",
  "painted_metal_bin": "0.2 0.3 0.25 1",
  "painted_metal_play_red": "0.75 0.24 0.18 1",
  "painted_metal_play_yellow": "0.95 0.75 0.15 1",
  "painted_metal_play_blue": "0.25 0.42 0.65 1",
  "painted_metal_cream": "0.9 0.86 0.76 1",
  "brushed_metal_counter": "0.9 0.9 0.9 1",
  "water_pond": "0.22 0.34 0.36 0.85",
  "water_fountain": "0.45 0.6 0.66 0.7",
  "water_jet": "0.85 0.92 0.95 0.45",
  "dirt_bed": "0.34 0.26 0.19 1",
  "dirt_pond": "0.12 0.13 0.1 1",
  "play_rubber_green": "0.36 0.52 0.4 1",
  "play_rubber_terracotta": "0.68 0.36 0.28 1",
  "gravel_sand": "0.95 0.88 0.72 1",
  "deck_wood_kiosk": "0.72 0.56 0.4 1",
  "deck_wood_play": "0.72 0.56 0.4 1",
  "deck_wood_terrace": "0.7 0.6 0.48 1",
  "wood_dark_door": "0.55 0.45 0.38 1",
  "kiosk_dark": "0.1 0.09 0.08 1",
  "light_kiosk_back": "0.55 0.45 0.32 1",
  "fabric_awning_green": "0.24 0.42 0.33 1",
  "fabric_awning_cream": "0.93 0.9 0.82 1",
  "fabric_parasol": "0.93 0.9 0.82 1",
  "glass_bldg": "0.32 0.4 0.47 0.9",
  "glass_shop": "0.55 0.65 0.7 0.75",
  "facade_cream": "0.92 0.88 0.78 1",
  "facade_grey": "0.78 0.78 0.76 1",
  "facade_sand": "0.86 0.76 0.62 1",
  "facade_white": "0.95 0.95 0.93 1",
  "facade_terracotta": "0.8 0.55 0.45 1",
  "wall_brick_bldg": "0.75 0.55 0.48 1",
  "concrete_parapet": "0.75 0.74 0.72 1",
  "painted_metal_awning_red": "0.62 0.2 0.18 1",
  "painted_metal_awning_navy": "0.2 0.25 0.38 1",
  "painted_metal_awning_olive": "0.42 0.45 0.28 1",
  # alpha must be > 0: MuJoCo ray casts (LiDAR, depth) skip alpha-0 geoms; the renderer skips this name
  "collider": "0.5 0.5 0.5 0.002",
}


class CP:
  """SceneBuilder + raw geoms, flat meshes, and a record of every collider footprint (for checks)."""

  def __init__(self, b: SceneBuilder):
    self.b = b
    self.n = 0
    self.mesh_assets: list[str] = []
    self.obstacles: list[dict] = []  # 2D collider footprints: rect dict or circle dict
    self.walls: list[dict] = []  # lint rects (fixed structures props must not overlap)

  def name(self, prefix: str) -> str:
    self.n += 1
    return f"{prefix}_{self.n}"

  def geom(self, prefix: str, body: str) -> None:
    self.b.geoms.append(f'    <geom name="{self.name(prefix)}" {body}/>')

  def box(self, prefix, c, half, mat, yaw=0.0, collide=False, group=None, xyaxes=None, lint=False):
    g = group if group is not None else (0 if collide else 2)
    ax = f' xyaxes="{" ".join(f"{v:.4f}" for v in xyaxes)}"' if xyaxes else (f' euler="0 0 {yaw:.4f}"' if yaw else "")
    col = "" if collide else ' contype="0" conaffinity="0"'
    self.geom(prefix, f'type="box" pos="{c[0]:.3f} {c[1]:.3f} {c[2]:.3f}" size="{half[0]:.3f} {half[1]:.3f} {half[2]:.3f}"{ax} material="{mat}" group="{g}"{col}')
    if collide and xyaxes is None:
      fp = dict(name=prefix, floor="f1", cx=c[0], cy=c[1], hx=half[0], hy=half[1], yaw=yaw, z0=c[2] - half[2], z1=c[2] + half[2])
      self.obstacles.append(fp)
      if lint:
        self.walls.append(fp)

  def bmm(self, prefix, lo, hi, mat, **kw):
    c = [(a + b_) / 2 for a, b_ in zip(lo, hi)]
    h = [(b_ - a) / 2 for a, b_ in zip(lo, hi)]
    if min(h) <= 0:
      return
    self.box(prefix, c, h, mat, **kw)

  def collider(self, prefix, c, half, yaw=0.0, lint=False):
    self.box(prefix, c, half, "collider", yaw=yaw, collide=True, group=1, lint=lint)

  def seg_box(self, prefix, p0, p1, half_w, z0, z1, mat, collide=False, ext=0.0, lint=False):
    """Box spanning p0 -> p1 in plan (extended by ext at both ends), z0..z1."""
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    L = math.hypot(dx, dy)
    yaw = math.atan2(dy, dx)
    c = ((p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2, (z0 + z1) / 2)
    self.box(prefix, c, (L / 2 + ext, half_w, (z1 - z0) / 2), mat, yaw=yaw, collide=collide, lint=lint)

  def cyl(self, prefix, p0, p1, r, mat, kind="cylinder"):
    ft = " ".join(f"{v:.3f}" for v in (*p0, *p1))
    self.geom(prefix, f'type="{kind}" fromto="{ft}" size="{r:.3f}" material="{mat}" group="2" contype="0" conaffinity="0"')

  def cylz(self, prefix, x, y, z0, z1, r, mat):
    self.geom(prefix, f'type="cylinder" pos="{x:.3f} {y:.3f} {(z0 + z1) / 2:.3f}" size="{r:.3f} {(z1 - z0) / 2:.3f}" material="{mat}" group="2" contype="0" conaffinity="0"')

  def mesh(self, prefix, verts, faces, mat):
    name = self.name(prefix)
    v = " ".join(f"{x:.3f} {y:.3f} {z:.4f}" for x, y, z in verts)
    f = " ".join(f"{a} {b_} {c}" for a, b_, c in faces)
    self.mesh_assets.append(f'    <mesh name="{name}" inertia="shell" vertex="{v}" face="{f}"/>')
    self.b.geoms.append(f'    <geom name="{name}" type="mesh" mesh="{name}" material="{mat}" group="2" contype="0" conaffinity="0"/>')

  def strip(self, line, width, mat, z, closed=False):
    """Flat path ribbon (z constant) along a polyline."""
    pts = list(line)
    if closed and math.dist(pts[0], pts[-1]) < 1e-6:
      pts = pts[:-1]
    n = len(pts)
    verts, faces = [], []
    for i, (x, y) in enumerate(pts):
      a = pts[(i - 1) % n] if closed else pts[max(0, i - 1)]
      b_ = pts[(i + 1) % n] if closed else pts[min(n - 1, i + 1)]
      dx, dy = b_[0] - a[0], b_[1] - a[1]
      L = math.hypot(dx, dy) or 1.0
      nx, ny = -dy / L, dx / L
      for o in (width / 2, -width / 2):
        verts.append((x + nx * o, y + ny * o, z))
    rows = n if closed else n - 1
    for i in range(rows):
      j = (i + 1) % n
      l0, r0, l1, r1 = 2 * i, 2 * i + 1, 2 * j, 2 * j + 1
      faces += [(r0, r1, l1), (r0, l1, l0)]
    # MuJoCo rejects meshes whose shell volume/area is degenerate only for inertia; shell is fine.
    self.mesh("path", verts, faces, mat)

  def fan(self, prefix, poly, mat, z, center=None):
    """Star-shaped polygon (circle, ellipse) as a flat fan mesh."""
    cx = center[0] if center else sum(p[0] for p in poly) / len(poly)
    cy = center[1] if center else sum(p[1] for p in poly) / len(poly)
    verts = [(cx, cy, z)] + [(x, y, z) for x, y in poly]
    m = len(poly)
    area = sum(poly[i][0] * poly[(i + 1) % m][1] - poly[(i + 1) % m][0] * poly[i][1] for i in range(m))
    faces = []
    for i in range(m):
      j = (i + 1) % m
      faces.append((0, 1 + i, 1 + j) if area > 0 else (0, 1 + j, 1 + i))
    self.mesh(prefix, verts, faces, mat)


def circle(cx, cy, r, k=48):
  return [[round(cx + r * math.cos(2 * math.pi * i / k), 3), round(cy + r * math.sin(2 * math.pi * i / k), 3)] for i in range(k)]


def arc(cx, cy, r, a0, a1, k=16):
  return [(cx + r * math.cos(a), cy + r * math.sin(a)) for a in np.linspace(a0, a1, k)]


def pond_point(t, off=0.0):
  """Point on the pond ellipse at parameter t, pushed `off` metres along the outward normal."""
  cx, cy, a, b, rot = POND
  ex, ey = a * math.cos(t), b * math.sin(t)
  nx, ny = b * math.cos(t), a * math.sin(t)
  L = math.hypot(nx, ny)
  ex, ey = ex + nx / L * off, ey + ny / L * off
  c, s = math.cos(rot), math.sin(rot)
  return (cx + c * ex - s * ey, cy + s * ex + c * ey)


def pond_poly(off=0.0, k=48):
  return [[round(v, 3) for v in pond_point(2 * math.pi * i / k, off)] for i in range(k)]


def mound_height(x, y):
  cx, cy, R, H = MOUND
  r = math.hypot(x - cx, y - cy)
  return H * 0.5 * (1 + math.cos(math.pi * r / R)) if r < R else 0.0


# ------------------------------------------------------------------------------------------
# Models
# ------------------------------------------------------------------------------------------

BENCH = "park_bench"  # derived from Poly Haven modular_street_seating (the backed bench only)


def derive_bench() -> None:
  src = PROPS / "modular_street_seating" / "modular_street_seating.gltf"
  g = json.loads(src.read_text())
  keep = {"crossbar", "legs_double", "legs_single", "back_support_r", "back_support_l", "arm_rest_01", "arm_rest_02", "seat", "seat_back"}
  g["scenes"][g.get("scene", 0)]["nodes"] = [i for i, n in enumerate(g["nodes"]) if n.get("name") in keep]
  for img in g.get("images", []):
    img["uri"] = "../modular_street_seating/" + img["uri"]
  for buf in g.get("buffers", []):
    buf["uri"] = "../modular_street_seating/" + buf["uri"]
  dst = PROPS / BENCH / f"{BENCH}.gltf"
  dst.parent.mkdir(parents=True, exist_ok=True)
  write_atomic(dst, json.dumps(g))


# ------------------------------------------------------------------------------------------
# Primitive furniture
# ------------------------------------------------------------------------------------------


def bin_(p: CP, x, y):
  p.cylz("bin", x, y, 0.0, 0.08, 0.2, "metal_iron")
  p.cylz("bin", x, y, 0.08, 0.82, 0.24, "painted_metal_bin")
  p.cylz("bin", x, y, 0.82, 0.9, 0.26, "painted_metal_bin")
  p.cylz("bin", x, y, 0.9, 0.93, 0.15, "metal_iron")
  p.collider("bin_col", (x, y, 0.46), (0.25, 0.25, 0.46))


def parasol(p: CP, x, y, z_top=2.35, half=1.1):
  p.cylz("parasol_pole", x, y, 0.0, z_top + 0.08, 0.025, "metal_galv")
  p.cylz("parasol_base", x, y, 0.0, 0.06, 0.22, "metal_iron")
  drop = 0.34
  # shallow square pyramid, both windings so it shows from above and below (two skins 4 mm apart)
  v = [(x, y, z_top)] + [(x + sx * half, y + sy * half, z_top - drop) for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
  v += [(px_, py_, pz - 0.004) for px_, py_, pz in v]
  f = [(0, 1 + k, 1 + (k + 1) % 4) for k in range(4)] + [(5, 6 + (k + 1) % 4, 6 + k) for k in range(4)]
  p.mesh("parasol", v, f, "fabric_parasol")
  for k in range(4):  # ribs + valance
    sx, sy = ((1, 1), (-1, 1), (-1, -1), (1, -1))[k]
    p.cyl("parasol_rib", (x, y, z_top - 0.01), (x + sx * half, y + sy * half, z_top - drop - 0.01), 0.008, "metal_galv")



def picket_fence(p: CP, pts, h, mat, post_step=2.0, picket=0.0, gates=(), name="fence", rails=(0.12, None)):
  """Steel fence along a polyline. gates: list of (segment index, t0, t1) openings (fractions)."""
  for si, (a, b_) in enumerate(zip(pts, pts[1:])):
    L = math.dist(a, b_)
    ux, uy = (b_[0] - a[0]) / L, (b_[1] - a[1]) / L
    spans = [(0.0, L)]
    for gi, g0, g1 in gates:
      if gi == si:
        new = []
        for s0, s1 in spans:
          if g1 <= s0 or g0 >= s1:
            new.append((s0, s1))
            continue
          if g0 > s0:
            new.append((s0, g0))
          if g1 < s1:
            new.append((g1, s1))
        spans = new
    for s0, s1 in spans:
      if s1 - s0 < 0.05:
        continue
      q0 = (a[0] + ux * s0, a[1] + uy * s0)
      q1 = (a[0] + ux * s1, a[1] + uy * s1)
      n = max(1, int(round((s1 - s0) / post_step)))
      for i in range(n + 1):
        t = s0 + (s1 - s0) * i / n
        x, y = a[0] + ux * t, a[1] + uy * t
        p.box(f"{name}_post", (x, y, h / 2), (0.03, 0.03, h / 2), mat)
      top = h - 0.04
      for zr in (rails[0], top) if rails[1] is None else rails[1]:
        p.seg_box(f"{name}_rail", q0, q1, 0.015, zr - 0.02, zr + 0.02, mat)
      if picket:
        m = int((s1 - s0) / picket)
        for i in range(1, m):
          t = s0 + (s1 - s0) * i / m
          x, y = a[0] + ux * t, a[1] + uy * t
          p.box(f"{name}_picket", (x, y, (rails[0] + top) / 2), (0.009, 0.009, (top - rails[0]) / 2), mat, yaw=math.atan2(uy, ux))
      # collider for the whole span
      p.seg_box(f"{name}_col", q0, q1, 0.08, 0.0, h, "collider", collide=True, lint=True)


# ------------------------------------------------------------------------------------------


def build_city_park() -> None:
  b = SceneBuilder(SID)
  for k, v in MATS.items():
    b.mat(k, v)
  p = CP(b)
  derive_bench()
  lib = PropLibrary(None, PROPS, models=PROPS)
  decor: list[dict] = []
  holes: list[list[list[float]]] = []
  trees: dict[str, list[list[float]]] = {"broadleaf": [], "conifer": [], "birch": []}
  street_trees: list[list[float]] = []
  paths: list[tuple[list, float]] = []  # (polyline, width) for clearance checks

  def tree(x, y, sp="broadleaf"):
    trees[sp].append([round(x, 2), round(y, 2)])

  # ---------------------------------------------------------------- ground + mound hfield
  cx, cy, R, H = MOUND
  HN = 61
  half = R + 0.9
  lin = np.linspace(-half, half, HN)
  X, Y = np.meshgrid(lin, lin)
  Rr = np.hypot(X, Y)
  hgt = np.where(Rr < R, H * 0.5 * (1 + np.cos(np.pi * np.minimum(Rr, R) / R)), 0.0)
  elev = " ".join(f"{v:.4f}" for v in np.flipud(hgt / H).flatten())
  extra_assets = f'    <hfield name="mound" nrow="{HN}" ncol="{HN}" size="{half} {half} {H} 0.1" elevation="{elev}"/>\n'
  world = (
    '    <geom name="ground" type="plane" size="90 90 0.1" pos="0 0 -0.002" material="grass_ground" group="0"/>\n'
    f'    <geom name="mound" type="hfield" hfield="mound" pos="{cx} {cy} 0" material="collider" group="0"/>\n'
  )
  # The hfield collides but is drawn as a grass mesh: the renderer's hfield material is a lighter
  # terrain shade that would show as a pale square. Polar grid, radially symmetric about (cx, cy).
  mv, mf = [(cx, cy, H + 0.003)], []
  NRING, NSEG = 26, 48
  for i in range(1, NRING + 1):
    r_ = RING_R * i / NRING  # out to the ring path centreline, so the mesh edge is hidden under the path
    for j in range(NSEG):
      t = 2 * math.pi * j / NSEG
      x_, y_ = cx + r_ * math.cos(t), cy + r_ * math.sin(t)
      mv.append((x_, y_, mound_height(x_, y_) + 0.003))
  for j in range(NSEG):
    j2 = (j + 1) % NSEG
    mf.append((0, 1 + j, 1 + j2))
  for i in range(1, NRING):
    a0, b0 = 1 + (i - 1) * NSEG, 1 + i * NSEG
    for j in range(NSEG):
      j2 = (j + 1) % NSEG
      mf += [(a0 + j, b0 + j, b0 + j2), (a0 + j, b0 + j2, a0 + j2)]
  p.mesh("mound_skin", mv, mf, "grass_ground")
  slope = math.degrees(math.atan(H * math.pi / (2 * R)))

  # ---------------------------------------------------------------- perimeter wall + railing + gates
  WH, RAIL_H = 0.55, 1.6
  x0, x1, y0, y1 = -PX, PX, -PY, PY
  T = WALL_T
  # wall runs: (start, end) on the wall centreline, with gate gaps
  runs = [
    ((x0 - T, y0 - T / 2), (GATE_S[0] - 0.35, y0 - T / 2)),
    ((GATE_S[1] + 0.35, y0 - T / 2), (x1 + T, y0 - T / 2)),
    ((x1 + T / 2, y0 - T), (x1 + T / 2, GATE_E[0] - 0.35)),
    ((x1 + T / 2, GATE_E[1] + 0.35), (x1 + T / 2, y1 + T)),
    ((x1 + T, y1 + T / 2), (x0 - T, y1 + T / 2)),
    ((x0 - T / 2, y1 + T), (x0 - T / 2, y0 - T)),
  ]
  for a, b_ in runs:
    horiz = abs(a[1] - b_[1]) < 1e-6
    lo = (min(a[0], b_[0]) - (0 if horiz else T / 2), min(a[1], b_[1]) - (T / 2 if horiz else 0), 0.0)
    hi = (max(a[0], b_[0]) + (0 if horiz else T / 2), max(a[1], b_[1]) + (T / 2 if horiz else 0), WH)
    p.bmm("pwall", lo, hi, "wall_brick_park", collide=True, lint=True)
    p.bmm("pwall_cap", (lo[0] - 0.04, lo[1] - 0.04, WH), (hi[0] + 0.04, hi[1] + 0.04, WH + 0.07), "concrete_cap")
    # iron railing: posts every 1.25 m, bars every 0.25 m would be ~900 geoms; use posts + 3 rails
    L = math.dist(a, b_)
    n = max(1, int(round(L / 2.5)))
    for i in range(n + 1):
      t = i / n
      x, y = a[0] + (b_[0] - a[0]) * t, a[1] + (b_[1] - a[1]) * t
      p.box("rail_post", (x, y, (WH + RAIL_H) / 2 + 0.035), (0.03, 0.03, (RAIL_H - WH) / 2), "metal_iron")
      p.box("rail_finial", (x, y, RAIL_H + 0.06), (0.035, 0.035, 0.035), "metal_iron", yaw=math.pi / 4)
    for zr in (WH + 0.14, RAIL_H - 0.12, RAIL_H - 0.02):
      p.seg_box("rail", a, b_, 0.012, zr - 0.015, zr + 0.015, "metal_iron")
    # vertical bars, every 0.5 m (reads as railing from the follow cam, still modest in count)
    m = int(L / 0.5)
    for i in range(1, m):
      t = i / m
      x, y = a[0] + (b_[0] - a[0]) * t, a[1] + (b_[1] - a[1]) * t
      p.box("rail_bar", (x, y, (WH + 0.07 + RAIL_H - 0.02) / 2), (0.009, 0.009, (RAIL_H - 0.02 - WH - 0.07) / 2), "metal_iron")
  # gate piers (brick + stone cap + lantern top) and open gate leaves folded back against the wall
  piers = [(GATE_S[0] - 0.35, y0 - T / 2), (GATE_S[1] + 0.35, y0 - T / 2), (x1 + T / 2, GATE_E[0] - 0.35), (x1 + T / 2, GATE_E[1] + 0.35)]
  for (px_, py_) in piers:
    p.box("pier", (px_, py_, 1.0), (0.35, 0.35, 1.0), "wall_brick_park", collide=True, lint=True)
    p.box("pier_cap", (px_, py_, 2.04), (0.42, 0.42, 0.05), "concrete_cap")
    p.box("pier_cap", (px_, py_, 2.14), (0.3, 0.3, 0.05), "concrete_cap")
  for (gx, gy, ux, uy) in [(GATE_S[0], y0, 0, 1), (GATE_S[1], y0, 0, 1), (x1, GATE_E[0], -1, 0), (x1, GATE_E[1], -1, 0)]:
    # leaf swung 90 deg into the park, lying along the inner face of the pier line
    sgn = -1 if (gx, gy) in ((GATE_S[0], y0), (x1, GATE_E[0])) else 1
    if uy:  # south gate: hinge at the pier, leaf runs north along x = const
      hx_ = gx + sgn * -0.08
      a, b_ = (hx_, y0 + 0.05), (hx_, y0 + 1.95)
    else:
      hy_ = gy + sgn * -0.08
      a, b_ = (x1 - 0.05, hy_), (x1 - 1.95, hy_)
    for zr in (0.15, 1.05, 1.75):
      p.seg_box("gate", a, b_, 0.015, zr - 0.025, zr + 0.025, "metal_iron")
    L = math.dist(a, b_)
    for i in range(0, 13):
      t = i / 12
      x, y = a[0] + (b_[0] - a[0]) * t, a[1] + (b_[1] - a[1]) * t
      p.box("gate_bar", (x, y, 0.95), (0.01, 0.01, 0.8 + (0.08 if i % 2 == 0 else 0.0)), "metal_iron")
    p.seg_box("gate_col", a, b_, 0.06, 0.0, 1.8, "collider", collide=True)

  # inner hedge belt (decor + colliders), 0.8 m inside the wall, open at the gates
  HC, HW, HH = 0.8, 0.8, 1.3
  hx0, hx1, hy0, hy1 = x0 + HC, x1 - HC, y0 + HC, y1 - HC
  hedge_runs = [
    [(GATE_S[0] - 1.2, hy0), (hx0, hy0), (hx0, hy1), (hx1, hy1), (hx1, GATE_E[1] + 1.2)],
    [(hx1, GATE_E[0] - 1.2), (hx1, hy0), (GATE_S[1] + 1.2, hy0)],
  ]
  for run in hedge_runs:
    decor.append({"kind": "hedge", "path": [[round(x, 2), round(y, 2)] for x, y in run], "height": HH, "width": HW, "seed": 11})
    for a, b_ in zip(run, run[1:]):
      p.seg_box("hedge_col", a, b_, HW / 2, 0.0, HH, "collider", collide=True, ext=HW / 2, lint=True)

  # ---------------------------------------------------------------- streets, sidewalks, buildings
  LIFT_SW = 0.02
  # south frontage
  p.bmm("sidewalk", (-70, SW_S[0], -0.02), (SW_E[1], SW_S[1], LIFT_SW), "stone_paving_sidewalk")
  p.bmm("kerb", (-70, SW_S[0] - 0.2, -0.02), (SW_E[1] + 0.2, SW_S[0], LIFT_SW + 0.002), "concrete_kerb")
  p.bmm("street", (-70, ST_S[0], -0.02), (70, ST_S[1], 0.006), "asphalt_street")
  p.bmm("kerb", (-70, FAR_S[1], -0.02), (ST_E[0], FAR_S[1] + 0.2, LIFT_SW + 0.002), "concrete_kerb")
  p.bmm("sidewalk", (-70, FAR_S[0], -0.02), (ST_E[0], FAR_S[1] + 0.2, LIFT_SW), "stone_paving_sidewalk")
  # east frontage
  p.bmm("sidewalk", (SW_E[0], SW_S[0], -0.02), (SW_E[1], 70, LIFT_SW), "stone_paving_sidewalk")
  p.bmm("kerb", (SW_E[1], SW_S[0], -0.02), (SW_E[1] + 0.2, 70, LIFT_SW + 0.002), "concrete_kerb")
  p.bmm("street", (ST_E[0], -70, -0.02), (ST_E[1], 70, 0.008), "asphalt_street")
  p.bmm("kerb", (FAR_E[0] - 0.2, FAR_S[1] + 0.2, -0.02), (FAR_E[0], 70, LIFT_SW + 0.002), "concrete_kerb")
  p.bmm("sidewalk", (FAR_E[0], -70, -0.02), (FAR_E[1], 70, LIFT_SW), "stone_paving_sidewalk")
  p.bmm("kerb", (FAR_E[0] - 0.2, -70, -0.02), (FAR_E[0], ST_S[0], LIFT_SW + 0.002), "concrete_kerb")
  p.bmm("sidewalk", (ST_E[1], FAR_S[0], -0.02), (70, FAR_S[1] + 0.2, LIFT_SW), "stone_paving_sidewalk")
  # north + west lanes (behind the wall)
  p.bmm("sidewalk", (-70, PY + T, -0.02), (SW_E[1], PY + 2.8, LIFT_SW), "stone_paving_sidewalk")
  p.bmm("street", (-70, PY + 3.0, -0.02), (ST_E[0], PY + 9.0, 0.006), "asphalt_street")
  p.bmm("sidewalk", (-70, PY + 9.2, -0.02), (ST_E[0], PY + 11.6, LIFT_SW), "stone_paving_sidewalk")
  p.bmm("sidewalk", (-PX - 2.8, -70, -0.02), (-PX - T, PY + 2.8, LIFT_SW), "stone_paving_sidewalk")
  p.bmm("street", (-PX - 9.0, -70, -0.02), (-PX - 3.0, PY + 9.0, 0.007), "asphalt_street")
  p.bmm("sidewalk", (-PX - 11.6, -70, -0.02), (-PX - 9.2, PY + 9.2, LIFT_SW), "stone_paving_sidewalk")
  # road markings: dashed centre lines, edge lines, crossings at the two gates
  def dashes(axis, c, lo, hi, skip=()):
    t = lo
    while t < hi:
      if not any(s0 < t < s1 for s0, s1 in skip):
        if axis == "x":
          p.bmm("road_line", (t, c - 0.06, 0.006), (t + 3.0, c + 0.06, 0.012), "road_paint")
        else:
          p.bmm("road_line", (c - 0.06, t, 0.008), (c + 0.06, t + 3.0, 0.014), "road_paint")
      t += 6.0
  smid = (ST_S[0] + ST_S[1]) / 2
  emid = (ST_E[0] + ST_E[1]) / 2
  dashes("x", smid, -66, ST_E[0] - 3.5, skip=[(-5.5, 3.0)])
  dashes("y", emid, ST_S[1] + 0.5, 66, skip=[(-3.5, 5.5)])
  for yy in (ST_S[0] + 0.35, ST_S[1] - 0.35):
    p.bmm("road_edge", (-66, yy - 0.06, 0.006), (ST_E[0] - 1.0, yy + 0.06, 0.011), "road_paint")
  for xx in (ST_E[0] + 0.35, ST_E[1] - 0.35):
    p.bmm("road_edge", (xx - 0.06, ST_S[1] + 1.0, 0.008), (xx + 0.06, 66, 0.013), "road_paint")
  # zebra crossings: bars parallel to the traffic, 0.5 m wide every 1.0 m across the road
  y = ST_S[0] + 0.6
  while y < ST_S[1] - 0.6:
    p.bmm("zebra", (-2.0, y, 0.006), (2.0, y + 0.5, 0.013), "road_paint")
    y += 1.0
  x = ST_E[0] + 0.6
  while x < ST_E[1] - 0.6:
    p.bmm("zebra", (x, 0.0, 0.008), (x + 0.5, 4.0, 0.015), "road_paint")
    x += 1.0
  # stop lines before the crossings
  p.bmm("road_line", (-3.0, smid, 0.006), (-2.6, ST_S[1] - 0.4, 0.012), "road_paint")
  p.bmm("road_line", (2.6, ST_S[0] + 0.4, 0.006), (3.0, smid, 0.012), "road_paint")
  p.bmm("road_line", (ST_E[0] + 0.4, -1.0, 0.008), (emid, -0.6, 0.014), "road_paint")
  p.bmm("road_line", (emid, 4.6, 0.008), (ST_E[1] - 0.4, 5.0, 0.014), "road_paint")

  rng = np.random.default_rng(42)
  facades = ["facade_cream", "facade_grey", "facade_sand", "facade_white", "facade_terracotta", "wall_brick_bldg"]
  awnings = ["painted_metal_awning_red", "painted_metal_awning_navy", "painted_metal_awning_olive"]

  def building(bx0, by0, bx1, by1, h, front, collide=True):
    """Box building with window bands on the `front` face ('n','s','e','w') and a shop front."""
    mat = facades[int(rng.integers(len(facades)))]
    p.bmm("bldg", (bx0, by0, 0.0), (bx1, by1, h), mat, collide=collide)
    p.bmm("bldg_parapet", (bx0 - 0.05, by0 - 0.05, h), (bx1 + 0.05, by1 + 0.05, h + 0.25), "concrete_parapet")
    floors = int((h - 3.6) // 3.0)
    W = (bx1 - bx0) if front in "ns" else (by1 - by0)
    o = 0.05
    def face_box(name, u0, u1, z0, z1, mat_, d=o):
      if front == "n":
        p.bmm(name, (bx0 + u0, by1 - 0.01, z0), (bx0 + u1, by1 + d, z1), mat_)
      elif front == "s":
        p.bmm(name, (bx0 + u0, by0 - d, z0), (bx0 + u1, by0 + 0.01, z1), mat_)
      elif front == "e":
        p.bmm(name, (bx1 - 0.01, by0 + u0, z0), (bx1 + d, by0 + u1, z1), mat_)
      else:
        p.bmm(name, (bx0 - d, by0 + u0, z0), (bx0 + 0.01, by0 + u1, z1), mat_)
    # window grid: per floor, windows 1.4 m wide on a 2.6 m rhythm
    nwin = max(1, int((W - 1.2) // 2.6))
    pad = (W - nwin * 2.6) / 2
    for f in range(floors):
      z0 = 3.6 + 3.0 * f + 0.85
      for k in range(nwin):
        u0 = pad + k * 2.6 + 0.6
        face_box("bldg_win", u0, u0 + 1.4, z0, z0 + 1.55, "glass_bldg")
    # shop front: glass band + awning
    face_box("bldg_shop", 0.6, W - 0.6, 0.3, 2.9, "glass_shop")
    face_box("bldg_awning", 0.4, W - 0.4, 3.0, 3.15, awnings[int(rng.integers(len(awnings)))], d=1.2)
    face_box("bldg_band", 0.0, W, 3.3, 3.6, "concrete_parapet", d=0.08)

  def row(axis, lo, hi, d0, d1, front, hmin=12, hmax=30, collide=True):
    t = lo
    while t < hi - 4:
      w = float(rng.uniform(9, 17))
      w = min(w, hi - t)
      h = float(rng.choice([12.6, 15.6, 18.6, 21.6, 24.6, 27.6]))
      h = min(max(h, hmin), hmax)
      if axis == "x":
        building(t, d0, t + w, d1, h, front, collide)
      else:
        building(d0, t, d1, t + w, h, front, collide)
      t += w
  row("x", -66, ST_E[0], FAR_S[0] - 12.5, FAR_S[0], "n")
  row("y", FAR_S[0], 66, FAR_E[1], FAR_E[1] + 12.5, "w")
  p.bmm("bldg_corner", (FAR_E[1], FAR_S[0] - 12.5, 0), (FAR_E[1] + 12.5, FAR_S[0], 18.6), "facade_grey", collide=True)
  row("x", -66, ST_E[0], PY + 11.6, PY + 23, "s", hmin=9.6, hmax=21.6, collide=False)
  row("y", FAR_S[0] + 12, PY + 11.6, -PX - 23, -PX - 11.6, "e", hmin=9.6, hmax=21.6, collide=False)
  # invisible bounds: robots may use the south and east frontages, not wander down the streets
  p.collider("bound", (-PX - T / 2, (FAR_S[0] + SW_S[1]) / 2, 1.0), (T / 2, (SW_S[1] - FAR_S[0]) / 2, 1.0))
  p.collider("bound", ((SW_E[0] + FAR_E[1]) / 2, PY + T / 2, 1.0), ((FAR_E[1] - SW_E[0]) / 2, T / 2, 1.0))
  p.collider("bound", (4.0, FAR_S[0] - 0.2, 1.0), (PX + 20, 0.2, 1.0))
  p.collider("bound", (FAR_E[1] + 0.2, 0.0, 1.0), (0.2, PY + 20, 1.0))

  # street trees in pits + street lamps on the park-side sidewalks
  pit = lambda x, y: (p.bmm("tree_pit", (x - 0.6, y - 0.6, 0.0), (x + 0.6, y + 0.6, LIFT_SW + 0.004), "metal_grate"),
                      street_trees.append([round(x, 2), round(y, 2)]))
  swy = SW_S[0] + 0.9
  for x in (-26.0, -18.0, -10.0, 9.0, 17.0, 25.0):
    pit(x, swy)
  swx = SW_E[1] - 0.9
  for y in (-21.0, -13.0, -5.5, 10.5, 18.0):
    pit(swx, y)
  for x in (-22.0, -14.0, -5.0, 5.0, 13.0, 21.0, 29.0):
    lib.place_model(b, "street_lamp_01", x, swy, LIFT_SW, math.pi / 2, "f1", collider_h=3.0, label="street lamp")
  for y in (-17.0, -9.0, 6.0, 14.0, 22.0):
    lib.place_model(b, "street_lamp_01", swx, y, LIFT_SW, math.pi, "f1", collider_h=3.0, label="street lamp")

  # ---------------------------------------------------------------- paths
  Z_LOOP, Z_SPUR, Z_PROM, Z_PLAZA = 0.012, 0.010, 0.016, 0.02
  loop = catmull(LOOP_CTRL, step=0.4, closed=True)
  p.strip(loop, 2.6, "gravel_path", Z_LOOP, closed=True)
  paths.append((loop, 2.6))
  ring = [(cx + RING_R * math.cos(t), cy + RING_R * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 73)]
  p.strip(ring, 2.2, "gravel_path", Z_SPUR + 0.001, closed=True)
  paths.append((ring, 2.2))
  prom_s = [(0.0, SW_S[1] + 0.05), (0.0, PLAZA[1] - PLAZA[2] + 0.5)]
  prom_e = [(PX + 0.05, 2.0), (PLAZA[0] + PLAZA[2] - 0.5, 2.0)]
  prom_n = [(0.0, PLAZA[1] + PLAZA[2] - 0.5), (0.0, TERRACE[1] + 0.2)]
  for line, w in ((prom_s, 3.5), (prom_e, 3.5), (prom_n, 3.0)):
    p.strip(line, w, "stone_paving_walk", Z_PROM)
    paths.append((line, w))
  # gate thresholds (granite between the piers)
  p.bmm("threshold", (GATE_S[0], -PY - T, 0.0), (GATE_S[1], -PY + 0.05, Z_PROM), "stone_paving_walk")
  p.bmm("threshold", (PX - 0.05, GATE_E[0], 0.0), (PX + T, GATE_E[1], Z_PROM), "stone_paving_walk")
  # spurs: pond lookout, dog area gate, playground gate
  t_look = -math.pi / 2 - 0.15
  look_c = pond_point(t_look, 2.0)
  def nearest_on(line, pt):
    return min(line, key=lambda q: math.dist(q, pt))
  q = nearest_on(loop, look_c)
  spur_pond = [q, ((q[0] + look_c[0]) / 2, (q[1] + look_c[1]) / 2 - 0.3), look_c]
  spur_pond = catmull(spur_pond, step=0.4)
  dog_gate_x = DOG[0] + 2.0
  spur_dog = [nearest_on(loop, (dog_gate_x, DOG[1])), (dog_gate_x, DOG[1] + 0.3)]
  spur_dog[0] = (dog_gate_x, spur_dog[0][1] - 0.5)
  play_gate_x = 16.5
  spur_play = [(play_gate_x, nearest_on(loop, (play_gate_x, PLAY[3]))[1] + 0.5), (play_gate_x, PLAY[3] - 0.3)]
  for line in (spur_pond, spur_dog, spur_play):
    p.strip(line, 2.0, "gravel_path", Z_SPUR)
    paths.append((line, 2.0))
  # lookout bay: granite half-disc against the pond coping
  look_poly = circle(look_c[0], look_c[1], 2.3, 32)
  p.fan("lookout", look_poly, "stone_paving_walk", Z_PROM + 0.001, center=look_c)
  holes.append(circle(look_c[0], look_c[1], 2.4, 20))
  for line, w in paths:
    closed = math.dist(line[0], line[-1]) < 1e-6 or line is loop or line is ring
    if closed:
      k = len(line) // 8
      for i in range(8):
        holes.append(offset_polygon(line[i * k: min(len(line), (i + 1) * k + 2)], w / 2 + 0.08))
    else:
      holes.append(offset_polygon(line, w / 2 + 0.08))

  # ---------------------------------------------------------------- fountain plaza
  pcx, pcy, pr = PLAZA
  p.fan("plaza", circle(pcx, pcy, pr, 64), "stone_paving_plaza", Z_PLAZA, center=(pcx, pcy))
  # a darker granite ring band at the plaza edge and around the fountain
  ring_band = [(pcx + (pr - 0.25) * math.cos(t), pcy + (pr - 0.25) * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 65)]
  p.strip(ring_band, 0.5, "stone_paving_coping", Z_PLAZA + 0.002, closed=True)
  holes.append(circle(pcx, pcy, pr + 0.1, 40))
  # fountain: base drum, coping ring, water, tiered centrepiece, jets
  FR = FOUNTAIN_R
  p.cylz("fountain_base", pcx, pcy, 0.0, 0.3, FR, "stone_paving_coping")
  nseg = 28
  for i in range(nseg):
    a0, a1 = 2 * math.pi * i / nseg, 2 * math.pi * (i + 1) / nseg
    r_ = FR - 0.17
    q0 = (pcx + r_ * math.cos(a0), pcy + r_ * math.sin(a0))
    q1 = (pcx + r_ * math.cos(a1), pcy + r_ * math.sin(a1))
    p.seg_box("fountain_rim", q0, q1, 0.18, 0.3, 0.48, "stone_paving_coping", ext=0.03)
  p.cylz("fountain_water", pcx, pcy, 0.3, 0.4, FR - 0.3, "water_fountain")
  p.cylz("fountain_pedestal", pcx, pcy, 0.4, 0.95, 0.42, "stone_paving_coping")
  p.cylz("fountain_bowl", pcx, pcy, 0.95, 1.07, 1.15, "stone_paving_coping")
  p.cylz("fountain_bowl_water", pcx, pcy, 1.07, 1.08, 1.02, "water_fountain")
  p.cylz("fountain_spill", pcx, pcy, 0.42, 0.97, 1.16, "water_jet")
  p.cylz("fountain_stem", pcx, pcy, 1.08, 1.75, 0.16, "stone_paving_coping")
  p.cylz("fountain_bowl2", pcx, pcy, 1.75, 1.83, 0.5, "stone_paving_coping")
  p.cylz("fountain_bowl2_water", pcx, pcy, 1.83, 1.84, 0.42, "water_fountain")
  p.cylz("fountain_spill2", pcx, pcy, 1.1, 1.8, 0.51, "water_jet")
  p.cylz("fountain_jet", pcx, pcy, 1.84, 2.45, 0.05, "water_jet")
  p.cylz("fountain_jet", pcx, pcy, 2.35, 2.5, 0.09, "water_jet")
  # octagon collider (4 boxes)
  for k in range(4):
    p.collider("fountain_col", (pcx, pcy, 0.3), (FR, FR * math.tan(math.pi / 8), 0.3), yaw=k * math.pi / 4)
  p.obstacles.append(dict(kind="circle", cx=pcx, cy=pcy, r=FR + 0.05))
  # benches on the diagonals facing the fountain, a lamp behind each, a bin beside
  bw, bd, bh = lib.model_size(BENCH)
  for k in range(4):
    a = math.pi / 4 + k * math.pi / 2
    r_b = pr - 1.2 - bd / 2
    bx, by = pcx + r_b * math.cos(a), pcy + r_b * math.sin(a)
    lib.place_model(b, BENCH, bx, by, Z_PLAZA, a + math.pi, "f1", label=f"plaza bench {k}")
    r_l = pr - 0.55
    lib.place_model(b, "street_lamp_01", pcx + r_l * math.cos(a), pcy + r_l * math.sin(a), Z_PLAZA, a + math.pi, "f1",
                    collider_h=3.0, label=f"plaza lamp {k}")
    ab = a + (bw / 2 + 0.55) / r_b
    bin_(p, pcx + r_b * math.cos(ab), pcy + r_b * math.sin(ab))
  # crescent flower beds just outside the plaza on the diagonals
  bed_palettes = [["#d8434e", "#f2c14e", "#f7f1e3"], ["#8e6cc0", "#c9a8e8", "#f7f1e3"],
                  ["#f28c38", "#f2c14e", "#f7f1e3"], ["#e86a92", "#f7f1e3", "#b3d1f2"]]
  for k in range(4):
    a = math.pi / 4 + k * math.pi / 2
    line = arc(pcx, pcy, pr + 1.45, a - 0.36, a + 0.36, 14)
    p.strip(line, 1.5, "dirt_bed", 0.014)
    poly = offset_polygon(line, 0.75)
    holes.append(offset_polygon(line, 0.85))
    edge_o = arc(pcx, pcy, pr + 2.25, a - 0.37, a + 0.37, 14)
    edge_i = arc(pcx, pcy, pr + 0.65, a - 0.37, a + 0.37, 14)
    for e in (edge_o, edge_i):
      p.strip(e, 0.1, "concrete_kerb", 0.03)
    decor.append({"kind": "flowers", "polygon": poly, "density": 24, "seed": 300 + k, "colors": bed_palettes[k]})
    decor.append({"kind": "bushes", "points": [[round(pcx + (pr + 1.45) * math.cos(a), 2), round(pcy + (pr + 1.45) * math.sin(a), 2)]],
                  "scale": [0.55, 0.7], "seed": 310 + k})

  # ---------------------------------------------------------------- cafe kiosk + terrace
  tx0, ty0, tx1, ty1 = TERRACE
  p.bmm("terrace", (tx0, ty0, 0.0), (tx1, ty1, Z_PROM + 0.002), "stone_paving_walk")
  holes.append(rect(tx0 - 0.1, ty0 - 0.1, tx1 + 0.1, KIOSK[3] + 0.2))
  kx0, ky0, kx1, ky1 = KIOSK
  KH = 2.8
  p.bmm("kiosk_plinth", (kx0 - 0.05, ky0 - 0.05, 0.0), (kx1 + 0.05, ky1 + 0.05, 0.12), "concrete_base")
  p.bmm("kiosk_wall", (kx0, ky0, 0.12), (kx1, ky1, KH), "wall_brick_park", collide=True, lint=True)
  # serving hatch on the south face
  p.bmm("kiosk_hatch", (-1.9, ky0 - 0.02, 1.0), (1.9, ky0 + 0.01, 2.15), "kiosk_dark")
  p.bmm("kiosk_hatch_frame", (-2.0, ky0 - 0.05, 2.15), (2.0, ky0 + 0.01, 2.22), "painted_metal_green")
  for xx in (-2.0, 1.93):
    p.bmm("kiosk_hatch_frame", (xx, ky0 - 0.05, 0.95), (xx + 0.07, ky0 + 0.01, 2.22), "painted_metal_green")
  p.bmm("kiosk_counter", (-1.95, ky0 - 0.32, 0.98), (1.95, ky0 + 0.0, 1.03), "brushed_metal_counter")
  p.bmm("kiosk_counter_panel", (-2.0, ky0 - 0.04, 0.12), (2.0, ky0 + 0.0, 0.98), "painted_metal_green")
  # behind the hatch: lit back wall with shelves, and on the counter an espresso machine, a cake case, a till
  p.bmm("kiosk_backlit", (-1.85, ky0 - 0.035, 1.05), (1.85, ky0 - 0.025, 2.12), "light_kiosk_back")
  for zz in (1.45, 1.8):
    p.bmm("kiosk_shelf", (-1.8, ky0 - 0.2, zz), (1.8, ky0 - 0.03, zz + 0.025), "wood_dark_door")
    for i, xx in enumerate(np.linspace(-1.6, 1.6, 9)):
      p.bmm("kiosk_jar", (xx - 0.06, ky0 - 0.15, zz + 0.025), (xx + 0.06, ky0 - 0.06, zz + 0.16 + 0.04 * (i % 3)),
            ["painted_metal_cream", "painted_metal_play_red", "painted_metal_green"][i % 3])
  p.bmm("kiosk_espresso", (-1.5, ky0 - 0.3, 1.03), (-0.85, ky0 - 0.05, 1.45), "brushed_metal_counter")
  p.bmm("kiosk_espresso_top", (-1.5, ky0 - 0.3, 1.45), (-0.85, ky0 - 0.05, 1.5), "kiosk_dark")
  p.bmm("kiosk_case", (0.2, ky0 - 0.3, 1.03), (1.0, ky0 - 0.06, 1.33), "glass_shop")
  for xx in (0.35, 0.6, 0.85):
    p.cylz("kiosk_cake", xx, ky0 - 0.18, 1.05, 1.13, 0.09, "painted_metal_cream")
  p.bmm("kiosk_till", (1.3, ky0 - 0.26, 1.03), (1.62, ky0 - 0.08, 1.2), "kiosk_dark")
  # A-frame menu board beside the hatch
  for s in (-1, 1):
    p.box("menu_board", (-2.6, ky0 - 0.55 + s * 0.12, 0.5), (0.28, 0.45, 0.012), "kiosk_dark", xyaxes=(1, 0, 0, 0, -s * 0.26, 0.966))
  p.collider("menu_col", (-2.6, ky0 - 0.55, 0.47), (0.3, 0.16, 0.47))
  p.bmm("kiosk_sign", (-1.6, ky0 - 0.06, 2.3), (1.6, ky0 + 0.0, 2.62), "painted_metal_cream")
  # roof slab with overhang
  p.bmm("kiosk_roof", (kx0 - 0.45, ky0 - 0.6, KH), (kx1 + 0.45, ky1 + 0.3, KH + 0.16), "painted_metal_green")
  # striped awning over the hatch (sloping)
  ang = math.atan2(0.35, 1.0)
  ax_ = (0.0, -math.cos(ang), -math.sin(ang))
  nst = 10
  for i in range(nst):
    xa = -2.1 + 4.2 * i / nst
    mat = "fabric_awning_green" if i % 2 == 0 else "fabric_awning_cream"
    p.box("kiosk_awning", (xa + 4.2 / nst / 2, ky0 - 0.5, 2.62 - 0.175), (0.53, 4.2 / nst / 2, 0.008), mat,
          xyaxes=(*ax_, 1.0, 0.0, 0.0))
  # side door (east) and a small window (west)
  p.bmm("kiosk_door", (kx1 - 0.01, 21.4, 0.12), (kx1 + 0.04, 22.3, 2.2), "wood_dark_door")
  p.bmm("kiosk_win", (kx0 - 0.04, 21.4, 1.2), (kx0 + 0.01, 22.6, 2.0), "glass_shop")
  # terrace: 4 table sets with parasols, bins and planters
  tw, td, th = lib.model_size("outdoor_table_chair_set_01")
  for xx in (-6.4, -4.2, 4.2, 6.4):
    lib.place_model(b, "outdoor_table_chair_set_01", xx, 18.75, Z_PROM, -math.pi / 2, "f1", label=f"cafe set {xx}")
    parasol(p, xx, 18.75)
  bin_(p, 2.5, 20.0)
  # planters at the terrace ends (concrete troughs with shrubs)
  for xx in (tx0 + 0.55, tx1 - 0.55):
    p.bmm("planter", (xx - 0.45, 19.0, 0.0), (xx + 0.45, 20.2, 0.5), "concrete_base", collide=True)
    p.bmm("planter_soil", (xx - 0.38, 19.07, 0.5), (xx + 0.38, 20.13, 0.51), "dirt_bed")
    decor.append({"kind": "bushes", "points": [[xx, 19.6]], "scale": [0.45, 0.5], "seed": 330 + int(xx)})
  # bushes beside the kiosk
  decor.append({"kind": "bushes", "points": [[-4.0, 22.2], [-5.2, 22.8], [4.1, 22.3], [5.4, 22.9], [-6.8, 22.6], [6.9, 22.5]],
                "scale": [0.7, 1.0], "seed": 340})

  # ---------------------------------------------------------------- pond
  pcx_, pcy_, pa, pb, prot = POND
  NS = 36
  coping_w = 0.5
  p.fan("pond_bed", pond_poly(-0.2, 64), "dirt_pond", 0.02, center=(pcx_, pcy_))
  p.fan("pond_water", pond_poly(-0.2, 64), "water_pond", 0.17, center=(pcx_, pcy_))
  pts = [pond_point(2 * math.pi * i / NS) for i in range(NS)]
  for i in range(NS):
    q0, q1 = pts[i], pts[(i + 1) % NS]
    p.seg_box("pond_coping", q0, q1, coping_w / 2, 0.0, 0.3, "stone_paving_coping", collide=True, ext=0.06)
    p.seg_box("pond_rail_col", q0, q1, 0.12, 0.3, 1.05, "collider", collide=True, ext=0.06)
  for i in range(0, NS, 2):
    x, y = pts[i]
    p.cylz("pond_rail_post", x, y, 0.3, 1.05, 0.025, "metal_iron")
  for i in range(0, NS, 2):
    q0, q1 = pts[i], pts[(i + 2) % NS]
    for zr in (0.62, 1.02):
      p.cyl("pond_rail", (q0[0], q0[1], zr), (q1[0], q1[1], zr), 0.018, "metal_iron", kind="capsule")
  holes.append(pond_poly(coping_w / 2 + 0.1, 40))
  # lookout benches facing the pond, rocks and planting on the far bank
  n_out = (look_c[0] - pond_point(t_look)[0], look_c[1] - pond_point(t_look)[1])
  L = math.hypot(*n_out)
  n_out = (n_out[0] / L, n_out[1] / L)
  tang = (-n_out[1], n_out[0])
  face_pond = math.atan2(-n_out[1], -n_out[0])
  for s in (-1, 1):
    th = math.radians(100) * s  # either side of the lookout, angled towards the water
    rb = 2.3 + bd / 2 + 0.15
    ux, uy = -n_out[0] * math.cos(th) + tang[0] * math.sin(th), -n_out[1] * math.cos(th) + tang[1] * math.sin(th)
    bx, by = look_c[0] + ux * rb, look_c[1] + uy * rb
    tgt = (look_c[0] - n_out[0] * 1.2, look_c[1] - n_out[1] * 1.2)
    lib.place_model(b, BENCH, bx, by, 0.0, math.atan2(tgt[1] - by, tgt[0] - bx), "f1", label=f"pond bench {s}")
  far = [pond_point(t, 1.0) for t in (0.6, 1.1, 1.7, 2.2, 2.7, 3.2)]
  decor.append({"kind": "rocks", "points": [[round(x, 2), round(y, 2)] for x, y in far[::2]], "scale": [0.25, 0.45], "seed": 360})
  decor.append({"kind": "bushes", "points": [[round(x, 2), round(y, 2)] for x, y in (pond_point(t, 1.6) for t in (0.4, 0.9, 1.4, 1.9, 2.4, 2.9, 3.5))],
                "scale": [0.6, 0.95], "seed": 361})
  decor.append({"kind": "flowers", "polygon": [[round(x, 2), round(y, 2)] for x, y in
                                               [pond_point(t, 0.6) for t in np.linspace(0.9, 2.3, 8)] + [pond_point(t, 1.3) for t in np.linspace(2.3, 0.9, 8)]],
                "density": 14, "seed": 362, "colors": ["#f7f3e8", "#f3d34a", "#b9a6e0"]})
  for t in (1.3, 2.0):
    lib.place_model(b, "rock_07", *pond_point(t + 0.25, 0.75), 0.0, t, "f1", fit=("h", 0.55), label=f"pond rock {t}")

  # ---------------------------------------------------------------- dog area
  dx0, dy0, dx1, dy1 = DOG
  p.bmm("dog_ground", (dx0, dy0, 0.0), (dx1, dy1, 0.013), "gravel_dog")
  holes.append(rect(dx0 - 0.15, dy0 - 0.15, dx1 + 0.15, dy1 + 0.15))
  gate_w = 2.0
  picket_fence(p, [(dx0, dy0), (dx0, dy1), (dx1, dy1), (dx1, dy0), (dx0, dy0)], 1.2, "metal_galv", post_step=2.0,
               gates=[(3, dx1 - dx0 - (dog_gate_x - dx0) - gate_w / 2, dx1 - dx0 - (dog_gate_x - dx0) + gate_w / 2)],
               name="dog_fence", rails=(0.1, (0.1, 0.45, 0.8, 1.16)))
  # inside: benches on the north fence, water point, agility jumps, a shade tree
  for xx in (19.0, 24.0):
    lib.place_model(b, BENCH, xx, dy1 - 0.25 - bd / 2, 0.013, -math.pi / 2, "f1", label=f"dog bench {xx}")
  p.box("dog_water", (dx1 - 0.6, dy0 + 0.8, 0.45), (0.15, 0.15, 0.45), "painted_metal_green", collide=True)
  p.cylz("dog_bowl", dx1 - 0.6, dy0 + 0.45, 0.0, 0.12, 0.25, "metal_galv")
  for (jx, jy) in ((19.5, 17.0), (23.0, 17.5)):
    for s in (-0.6, 0.6):
      p.box("agility_post", (jx + s, jy, 0.4), (0.03, 0.03, 0.4), "painted_metal_play_yellow")
    p.box("agility_bar", (jx, jy, 0.42), (0.6, 0.015, 0.015), "painted_metal_play_blue")
    p.collider("agility_col", (jx, jy, 0.4), (0.65, 0.06, 0.4))
  tree(25.8, 20.3)
  bin_(p, dog_gate_x + 1.9, dy0 - 0.7)
  # bag dispenser post outside the gate
  p.box("dog_bag_post", (dog_gate_x - 1.6, dy0 - 0.6, 0.6), (0.04, 0.04, 0.6), "painted_metal_green", collide=True)
  p.box("dog_bag_box", (dog_gate_x - 1.6, dy0 - 0.64, 1.05), (0.12, 0.06, 0.15), "painted_metal_green")

  # ---------------------------------------------------------------- playground
  qx0, qy0, qx1, qy1 = PLAY
  p.bmm("play_surface", (qx0, qy0, 0.0), (qx1, qy1, 0.02), "play_rubber_green")
  p.bmm("play_surface", (11.0, -21.5, 0.02), (16.4, -18.0, 0.024), "play_rubber_terracotta")
  p.bmm("play_surface", (18.6, -19.6, 0.02), (22.0, -14.0, 0.024), "play_rubber_terracotta")
  holes.append(rect(qx0 - 0.15, qy0 - 0.15, qx1 + 0.15, qy1 + 0.15))
  picket_fence(p, [(qx0, qy1), (qx1, qy1), (qx1, qy0), (qx0, qy0), (qx0, qy1)], 1.0, "painted_metal_green", post_step=2.0, picket=0.2,
               gates=[(0, play_gate_x - qx0 - 0.9, play_gate_x - qx0 + 0.9)], name="play_fence")
  # swings (A-frames + top bar + 2 seats)
  sy = -19.75
  sx0, sx1 = 11.6, 15.8
  top = 2.2
  for sxx in (sx0, sx1):
    for dy in (-0.75, 0.75):
      p.cyl("swing_frame", (sxx, sy + dy, 0.0), (sxx, sy, top), 0.045, "painted_metal_play_blue")
  p.cyl("swing_bar", (sx0, sy, top), (sx1, sy, top), 0.05, "painted_metal_play_blue")
  for scx in (sx0 + 1.05, sx1 - 1.05):
    for ddx in (-0.2, 0.2):
      p.cyl("swing_chain", (scx + ddx, sy, top), (scx + ddx, sy, 0.48), 0.008, "metal_chain")
    p.box("swing_seat", (scx, sy, 0.46), (0.24, 0.1, 0.025), "kiosk_dark")
  p.collider("swing_col", ((sx0 + sx1) / 2, sy, 1.1), ((sx1 - sx0) / 2 + 0.1, 0.85, 1.1), lint=True)
  # sandpit with a timber border
  sp0, sp1 = (11.4, -17.2), (15.2, -14.5)
  p.bmm("sand", (sp0[0], sp0[1], 0.0), (sp1[0], sp1[1], 0.1), "gravel_sand")
  for (a, b_) in [((sp0[0], sp0[1]), (sp1[0], sp0[1])), ((sp0[0], sp1[1]), (sp1[0], sp1[1])),
                  ((sp0[0], sp0[1]), (sp0[0], sp1[1])), ((sp1[0], sp0[1]), (sp1[0], sp1[1]))]:
    p.seg_box("sand_border", a, b_, 0.09, 0.0, 0.28, "deck_wood_play", ext=0.09)
  p.collider("sand_col", ((sp0[0] + sp1[0]) / 2, (sp0[1] + sp1[1]) / 2, 0.14), ((sp1[0] - sp0[0]) / 2 + 0.09, (sp1[1] - sp0[1]) / 2 + 0.09, 0.14), lint=True)
  # climbing tower + slide (south) + ladder (north)
  twx, twy = 20.3, -15.4
  ph = 1.1
  for ddx in (-0.6, 0.6):
    for ddy in (-0.6, 0.6):
      p.box("tower_post", (twx + ddx, twy + ddy, 1.25), (0.05, 0.05, 1.25), "deck_wood_play")
  p.box("tower_deck", (twx, twy, ph), (0.65, 0.65, 0.03), "deck_wood_play")
  for ddx in (-0.6, 0.6):
    p.box("tower_rail", (twx + ddx, twy, ph + 0.5), (0.02, 0.6, 0.05), "deck_wood_play")
    p.box("tower_panel", (twx + ddx, twy, ph + 0.3), (0.015, 0.55, 0.18), "painted_metal_play_yellow")
  for s in (-1, 1):
    a_ = 0.6 * s
    p.box("tower_roof", (twx + 0.36 * s, twy, 2.55), (0.42, 0.75, 0.02), "painted_metal_play_red",
          xyaxes=(math.cos(a_), 0, -math.sin(a_), 0, 1, 0))
  for ddx in (-0.22, 0.22):
    p.cyl("tower_ladder", (twx + ddx, twy + 1.05, 0.0), (twx + ddx, twy + 0.66, ph), 0.025, "painted_metal_play_blue")
  for k in range(1, 5):
    f = k / 5
    yy = twy + 1.05 - 0.39 * f
    p.cyl("tower_ladder", (twx - 0.22, yy, f * ph), (twx + 0.22, yy, f * ph), 0.018, "painted_metal_play_blue")
  Ls = 2.3
  angs = math.atan2(ph - 0.25, Ls)
  sdx, sdz = math.cos(angs), -math.sin(angs)
  scy = twy - 0.65 - Ls / 2
  scz = (ph + 0.25) / 2 + 0.03
  axes = (0, -sdx, sdz, 1, 0, 0)
  hl = math.hypot(Ls, ph - 0.25) / 2
  p.box("slide", (twx, scy, scz), (hl, 0.25, 0.02), "metal_slide", xyaxes=axes)
  for s in (-1, 1):
    p.box("slide_side", (twx + 0.26 * s, scy, scz + 0.07), (hl, 0.015, 0.08), "painted_metal_play_red", xyaxes=axes)
  p.collider("tower_col", (twx, twy + 0.2, 1.3), (0.7, 0.9, 1.3), lint=True)
  p.collider("slide_col", (twx, scy, 0.5), (0.32, Ls / 2, 0.5), lint=True)
  # spring riders
  for (rx, ry, mat) in ((17.6, -20.6, "painted_metal_play_yellow"), (19.6, -21.0, "painted_metal_play_red")):
    p.cylz("spring", rx, ry, 0.0, 0.38, 0.07, "metal_chain")
    p.box("rider", (rx, ry, 0.52), (0.3, 0.11, 0.13), mat)
    p.box("rider_head", (rx + 0.24, ry, 0.72), (0.08, 0.08, 0.12), mat)
    p.collider("rider_col", (rx, ry, 0.42), (0.34, 0.16, 0.42))
  # parents' bench (inside, east fence) and a bin by the gate (outside)
  lib.place_model(b, BENCH, qx1 - 0.25 - bd / 2, -20.4, 0.02, math.pi, "f1", label="play bench")
  bin_(p, play_gate_x + 1.6, qy1 + 0.6)

  # ---------------------------------------------------------------- mound + picnic lawn
  tree(cx + 0.4, cy + 0.3, "broadleaf")  # specimen tree on the top
  for t in (0.9, 2.6, 4.3):
    tree(cx + 4.2 * math.cos(t), cy + 4.2 * math.sin(t), "birch")
  decor.append({"kind": "flowers", "polygon": ellipse(cx - 1.5, cy - 2.6, 1.8, 0.9, 12, 0.5), "density": 6, "seed": 380,
                "colors": ["#f7f1e3", "#f2c14e", "#8e6cc0"]})
  pw, pd, ph_ = lib.model_size("wooden_picnic_table")
  for yy in (-16.0, -20.6):
    lib.place_model(b, "wooden_picnic_table", -5.0, yy, 0.0, math.pi / 2, "f1", label=f"picnic {yy}")
  bin_(p, -3.0, -23.0)

  # ---------------------------------------------------------------- loop furniture: benches out, lamps in
  cum = [0.0]
  for a, b_ in zip(loop, loop[1:]):
    cum.append(cum[-1] + math.dist(a, b_))
  total = cum[-1]

  def at_len(s):
    s %= total
    i = max(0, min(len(loop) - 2, int(np.searchsorted(cum, s)) - 1))
    a, b_ = loop[i], loop[i + 1]
    t = (s - cum[i]) / max(1e-9, cum[i + 1] - cum[i])
    x, y = a[0] + (b_[0] - a[0]) * t, a[1] + (b_[1] - a[1]) * t
    dx, dy = b_[0] - a[0], b_[1] - a[1]
    L = math.hypot(dx, dy)
    nx, ny = -dy / L, dx / L
    if nx * (x - 0) + ny * (y - 2) < 0:  # make the normal point out of the loop
      nx, ny = -nx, -ny
    return x, y, nx, ny

  furniture_pts: list[tuple[float, float, float]] = []  # (x, y, radius) placed so far (for clearance)

  def free(x, y, r):
    if math.hypot(x - pcx, y - pcy) < pr + 2.4 + r:
      return False
    feats = [rect(qx0, qy0, qx1, qy1), rect(dx0, dy0, dx1, dy1), rect(tx0, ty0, tx1, KIOSK[3])]
    for f in feats:
      if f[0][0] - r - 0.4 < x < f[1][0] + r + 0.4 and f[0][1] - r - 0.4 < y < f[2][1] + r + 0.4:
        return False
    if math.hypot((x - pcx_) / (pa + 1.0 + r), (y - pcy_) / (pb + 1.0 + r)) < 1.0:
      return False
    if math.hypot(x - look_c[0], y - look_c[1]) < 2.6 + r:
      return False
    for line, w in paths:
      if line is loop:
        continue
      for (ax_, ay_), (bx_, by_) in zip(line, line[1:]):
        ddx, ddy = bx_ - ax_, by_ - ay_
        L2 = ddx * ddx + ddy * ddy or 1e-9
        t = max(0.0, min(1.0, ((x - ax_) * ddx + (y - ay_) * ddy) / L2))
        if math.hypot(x - (ax_ + t * ddx), y - (ay_ + t * ddy)) < w / 2 + r + 0.3:
          return False
    return all(math.hypot(x - fx, y - fy) > r + fr + 0.3 for fx, fy, fr in furniture_pts)

  nb = 0
  last = -1e9
  for k in range(40):
    s = total * k / 40
    if s - last < 9.0:
      continue
    x, y, nx, ny = at_len(s)
    off = 1.3 + 0.55 + bd / 2
    bx, by = x + nx * off, y + ny * off
    if not free(bx, by, bw / 2 + 0.1):
      continue
    last = s
    lib.place_model(b, BENCH, bx, by, 0.0, math.atan2(-ny, -nx), "f1", label=f"loop bench {k}")
    furniture_pts.append((bx, by, bw / 2 + 0.1))
    nb += 1
    # bin beside the bench
    tx_, ty_ = -ny, nx
    ox, oy = bx + tx_ * (bw / 2 + 0.55), by + ty_ * (bw / 2 + 0.55)
    if free(ox, oy, 0.3):
      bin_(p, ox, oy)
      furniture_pts.append((ox, oy, 0.3))
  nl = 0
  for k in range(9):
    s = total * (k + 0.6) / 9
    x, y, nx, ny = at_len(s)
    off = -(1.3 + 0.55)
    lx, ly = x + nx * off, y + ny * off
    if not free(lx, ly, 0.45):
      continue
    lib.place_model(b, "street_lamp_01", lx, ly, 0.0, math.atan2(ny, nx), "f1", collider_h=3.0, label=f"loop lamp {k}")
    furniture_pts.append((lx, ly, 0.45))
    nl += 1
  # lamps along the promenades
  for (lx, ly, f) in ((2.4, -21.0, math.pi), (-2.4, -15.0, 0.0), (2.4, -8.0, math.pi), (25.0, 4.4, -math.pi / 2), (12.0, -0.4, math.pi / 2),
                      (-1.95, 13.0, 0.0)):
    lib.place_model(b, "street_lamp_01", lx, ly, 0.0, f, "f1", collider_h=3.0, label=f"prom lamp {lx},{ly}")
    furniture_pts.append((lx, ly, 0.45))
  # promenade benches facing the walk
  for (bx, by, f) in ((-2.4 - bd / 2, -19.0, 0.0), (2.4 + bd / 2, -17.0, math.pi), (23.0, 2.0 + 2.4 + bd / 2, -math.pi / 2),
                      (14.5, 2.0 - 2.4 - bd / 2, math.pi / 2)):
    lib.place_model(b, BENCH, bx, by, 0.0, f, "f1", label=f"prom bench {bx},{by}")
    furniture_pts.append((bx, by, bw / 2))

  # ---------------------------------------------------------------- trees
  tree_pts: list[tuple[float, float]] = [tuple(v) for vs in trees.values() for v in vs]

  def tree_ok(x, y, path_clear=1.4, spacing=4.2):
    if not (-PX + 1.8 < x < PX - 1.8 and -PY + 1.8 < y < PY - 1.8):
      return False
    if math.hypot(x - pcx, y - pcy) < pr + 2.8:
      return False
    for (fx0, fy0, fx1, fy1, m) in ((qx0, qy0, qx1, qy1, 1.2), (dx0, dy0, dx1, dy1, 1.0), (tx0, ty0, tx1, KIOSK[3], 1.2)):
      if fx0 - m < x < fx1 + m and fy0 - m < y < fy1 + m:
        return False
    if math.hypot((x - pcx_) / (pa + 1.4), (y - pcy_) / (pb + 1.4)) < 1.0:
      return False
    if math.hypot(x - look_c[0], y - look_c[1]) < 3.2:
      return False
    if mound_height(x, y) > 0.05 and math.hypot(x - cx, y - cy) > 1.0 and abs(math.hypot(x - cx, y - cy) - 4.2) > 0.2:
      return False
    for line, w in paths:
      for (ax_, ay_), (bx_, by_) in zip(line, line[1:]):
        ddx, ddy = bx_ - ax_, by_ - ay_
        L2 = ddx * ddx + ddy * ddy or 1e-9
        t = max(0.0, min(1.0, ((x - ax_) * ddx + (y - ay_) * ddy) / L2))
        if math.hypot(x - (ax_ + t * ddx), y - (ay_ + t * ddy)) < w / 2 + path_clear:
          return False
    if any(math.hypot(x - fx, y - fy) < fr + 1.2 for fx, fy, fr in furniture_pts):
      return False
    return all(math.hypot(x - tx2, y - ty2) > spacing for tx2, ty2 in tree_pts)

  def add_tree(x, y, sp, **kw):
    if tree_ok(x, y, **kw):
      tree(x, y, sp)
      tree_pts.append((x, y))
      return True
    return False

  # avenues (plane-tree style): regular rows along the promenades
  for yy in (-22.5, -18.5, -14.6, -9.0):
    for xs in (-3.5, 3.5):
      add_tree(xs, yy, "broadleaf", path_clear=1.0, spacing=3.5)
  for xx in (27.0, 23.5, 15.5, 11.5):
    for ys in (2.0 - 3.5, 2.0 + 3.5):
      add_tree(xx, ys, "broadleaf", path_clear=1.0, spacing=3.5)
  # perimeter belt: irregular, mixed, just inside the hedge
  belt = []
  for t in np.arange(-PX + 3, PX - 3, 5.2):
    belt += [(t + rng.uniform(-1, 1), -PY + 2.6 + rng.uniform(0, 1.2)), (t + rng.uniform(-1, 1), PY - 2.6 - rng.uniform(0, 1.2))]
  for t in np.arange(-PY + 3, PY - 3, 5.2):
    belt += [(-PX + 2.6 + rng.uniform(0, 1.2), t + rng.uniform(-1, 1)), (PX - 2.6 - rng.uniform(0, 1.2), t + rng.uniform(-1, 1))]
  for (x, y) in belt:
    r_ = rng.uniform()
    add_tree(x, y, "conifer" if r_ < 0.2 else ("birch" if r_ < 0.4 else "broadleaf"), path_clear=1.2, spacing=4.6)
  # lawn specimens and small groves
  groves = [(-12.0, 4.0, 3), (-8.0, -3.5, 2), (10.0, 8.5, 2), (9.0, -5.0, 2), (-24.5, 3.0, 3), (24.5, 9.5, 2), (25.0, -8.0, 3),
            (6.0, -19.0, 2), (-12.0, 21.0, 2), (12.0, 21.0, 2), (-6.0, 11.0, 1), (6.5, 12.5, 1)]
  for gx, gy, cnt in groves:
    got = 0
    for _ in range(60):
      if got >= cnt:
        break
      a, r_ = rng.uniform(0, 2 * math.pi), 2.2 * math.sqrt(rng.uniform())
      sp = ["broadleaf", "birch", "conifer"][int(rng.choice(3, p=[0.6, 0.3, 0.1]))]
      if add_tree(gx + r_ * math.cos(a), gy + r_ * math.sin(a), sp, spacing=4.0):
        got += 1
  # trunk colliders for every reachable tree
  all_trees = [tuple(v) for vs in trees.values() for v in vs] + [tuple(v) for v in street_trees]
  for (x, y) in all_trees:
    z = mound_height(x, y)
    p.geom("tree_trunk", f'type="cylinder" pos="{x:.2f} {y:.2f} {z + 1.0:.2f}" size="0.15 1.0" material="collider" group="0"')
    p.obstacles.append(dict(kind="circle", cx=x, cy=y, r=0.15))
  for sp, pts_ in trees.items():
    if pts_:
      decor.append({"kind": "trees", "species": sp, "points": pts_, "scale": [0.9, 1.25], "seed": 400 + len(sp)})
  decor.append({"kind": "trees", "species": "broadleaf", "points": street_trees, "scale": [0.8, 1.0], "seed": 420})
  # trees in the north/west verges and courtyards behind (visual context, no shadows)
  far_pts = []
  for t in np.arange(-56, 40, 7.0):
    far_pts.append([round(t + rng.uniform(-1.5, 1.5), 2), round(PY + 10.4 + rng.uniform(-0.3, 0.3), 2)])
  for t in np.arange(-36, 34, 7.0):
    far_pts.append([round(-PX - 10.4 + rng.uniform(-0.3, 0.3), 2), round(t + rng.uniform(-1.5, 1.5), 2)])
  decor.append({"kind": "trees", "species": "broadleaf", "points": far_pts, "scale": [0.8, 1.05], "seed": 430, "shadows": False})

  # shrubs: along the hedge belt (in front of it) and under trees
  shrubs = []
  for _ in range(90):
    side, u = int(rng.integers(4)), rng.uniform(-1, 1)
    v = rng.uniform(1.6, 2.4)
    x, y = [(u * (PX - 3), -PY + v), (u * (PX - 3), PY - v), (-PX + v, u * (PY - 3)), (PX - v, u * (PY - 3))][side]
    if tree_ok(x, y, path_clear=0.8, spacing=1.2) or (any(math.hypot(x - a, y - b_) < 1.2 for a, b_ in tree_pts) and tree_ok(x, y, path_clear=0.8, spacing=0.0) is False and False):
      shrubs.append([round(x, 2), round(y, 2)])
  decor.append({"kind": "bushes", "points": shrubs, "scale": [0.5, 0.95], "seed": 450})
  # gate entrance beds (inside both gates)
  for s in (-1, 1):
    poly = rect(s * 2.1 if s > 0 else -5.6, -PY + 1.9, 5.6 if s > 0 else -2.1, -PY + 3.1)
    p.bmm("gate_bed", (poly[0][0], poly[0][1], 0.0), (poly[2][0], poly[2][1], 0.014), "dirt_bed")
    holes.append(rect(poly[0][0] - 0.1, poly[0][1] - 0.1, poly[2][0] + 0.1, poly[2][1] + 0.1))
    decor.append({"kind": "flowers", "polygon": poly, "density": 22, "seed": 470 + s, "colors": ["#d8434e", "#f7f1e3", "#f2c14e"]})
    poly = rect(PX - 3.1, (GATE_E[1] + 0.2) if s > 0 else (GATE_E[0] - 3.5), PX - 1.9, (GATE_E[1] + 3.5) if s > 0 else (GATE_E[0] - 0.2))
    p.bmm("gate_bed", (poly[0][0], poly[0][1], 0.0), (poly[2][0], poly[2][1], 0.014), "dirt_bed")
    holes.append(rect(poly[0][0] - 0.1, poly[0][1] - 0.1, poly[2][0] + 0.1, poly[2][1] + 0.1))
    decor.append({"kind": "flowers", "polygon": poly, "density": 22, "seed": 480 + s, "colors": ["#8e6cc0", "#f7f1e3", "#e86a92"]})

  # grass: one field over the park, holes for everything that is not lawn
  decor.insert(0, {"kind": "grass", "polygon": rect(-PX + 0.05, -PY + 0.05, PX - 0.05, PY - 0.05), "exclude": holes,
                   "density": 40, "height": 0.11, "seed": 1})

  # ---------------------------------------------------------------- checks
  issues = lint_overlaps(lib.footprints, p.walls)
  for msg in issues:
    print("  LINT", msg)
  # walkability: sample every path centreline, need >= 0.5 m clear of any collider footprint
  def dist_rect(x, y, r):
    c, s = math.cos(r["yaw"]), math.sin(r["yaw"])
    lx, ly = c * (x - r["cx"]) + s * (y - r["cy"]), -s * (x - r["cx"]) + c * (y - r["cy"])
    ddx, ddy = max(abs(lx) - r["hx"], 0), max(abs(ly) - r["hy"], 0)
    return math.hypot(ddx, ddy)
  obst = [o for o in p.obstacles if o.get("kind") != "circle" and o["z1"] > 0.05 and o["z0"] < 1.0]
  obst += [dict(name=f["name"], cx=f["cx"], cy=f["cy"], hx=f["hx"] * 0.96, hy=f["hy"] * 0.96, yaw=f["yaw"]) for f in lib.footprints]
  circ = [o for o in p.obstacles if o.get("kind") == "circle"]
  blocked = []
  for line, w in paths:
    for (a, b_) in zip(line, line[1:]):
      n = max(1, int(math.dist(a, b_) / 0.3))
      for i in range(n):
        x, y = a[0] + (b_[0] - a[0]) * i / n, a[1] + (b_[1] - a[1]) * i / n
        ds = [(dist_rect(x, y, o), o.get("name")) for o in obst] + [(math.hypot(x - o["cx"], y - o["cy"]) - o["r"], "tree") for o in circ]
        d, who = min(ds, key=lambda v: v[0])
        if d < 0.5:
          blocked.append((round(x, 2), round(y, 2), round(d, 2), who))
  for bl in blocked[:20]:
    print("  BLOCKED path point", bl)

  # ---------------------------------------------------------------- write
  lib.copy()
  b.write(DIR, extra_world=world, extra_assets=extra_assets + "\n".join(p.mesh_assets) + "\n")

  def reg(id_, label, poly, wp, yaw, tags):
    return dict(id=id_, label=label, floor="f1", polygon=[[round(x, 2), round(y, 2)] for x, y in poly],
                waypoint=dict(x=round(wp[0], 2), y=round(wp[1], 2), z=round(mound_height(*wp), 3), yaw=round(yaw, 4)), tags=tags)

  N, S, E, W = math.pi / 2, -math.pi / 2, 0.0, math.pi
  look_wp = (look_c[0] + n_out[0] * 0.6, look_c[1] + n_out[1] * 0.6)
  regions = [
    reg("south_sidewalk", "South Street sidewalk", rect(-PX, SW_S[0], SW_E[1], SW_S[1]), (0.0, -27.6), E, ["outdoor", "street", "sidewalk"]),
    reg("east_sidewalk", "East Avenue sidewalk", rect(SW_E[0], SW_S[0], SW_E[1], PY), (32.4, -1.0), N, ["outdoor", "street", "sidewalk"]),
    reg("south_promenade", "South promenade", rect(-1.75, -PY, 1.75, pcy - pr), (0.0, -20.0), N, ["outdoor", "path", "entrance"]),
    reg("east_promenade", "East promenade", rect(pcx + pr, 0.25, PX, 3.75), (25.5, 2.0), W, ["outdoor", "path", "entrance"]),
    reg("fountain_plaza", "Fountain plaza", circle(pcx, pcy, pr, 24), (0.0, -4.0), N, ["outdoor", "plaza", "open"]),
    reg("north_walk", "North walk", rect(-1.5, pcy + pr, 1.5, ty0), (0.0, 13.0), N, ["outdoor", "path"]),
    reg("cafe_terrace", "Cafe terrace", rect(tx0, ty0, tx1, ty1), (0.0, 18.4), N, ["outdoor", "cafe", "seating"]),
    reg("pond_lookout", "Pond lookout", circle(look_c[0], look_c[1], 2.3, 16), look_wp, face_pond, ["outdoor", "water", "viewpoint"]),
    reg("west_lawn", "West lawn", [(-19.5, 2), (-17, 8), (-10, 13), (-1.5, 15.5), (-1.5, 9.5), (-7.5, 2), (-1.75, -5.5), (-1.75, -12), (-10, -10.5), (-17, -4.5)],
        (-13.0, -1.0), E, ["outdoor", "lawn"]),
    reg("northeast_lawn", "Northeast lawn", [(1.5, 9.5), (7.5, 3.75), (19.5, 3.75), (17.5, 9), (10, 13.5), (1.5, 15.8)], (11.0, 7.0), N, ["outdoor", "lawn"]),
    reg("southeast_lawn", "Southeast lawn", [(1.75, -5.5), (7.5, 0.25), (19.5, 0.25), (17, -5), (10, -10.5), (1.75, -12)], (11.0, -7.0), S, ["outdoor", "lawn"]),
    reg("pond_garden", "Pond garden", [(-PX, PY), (-PX, 4), (-19.5, 4), (-17, 8), (-10, 13), (-6, 15), (-6, PY)], (-14.6, 10.6), W, ["outdoor", "garden", "water"]),
    reg("dog_area", "Dog area", rect(dx0, dy0, dx1, dy1), (dog_gate_x, dy0 + 1.6), N, ["outdoor", "dog_park", "fenced"]),
    reg("dog_approach", "Northeast garden", [(6, PY), (6, 15), (10, 13.5), (17.5, 9), (19.5, 4), (PX, 4), (PX, 13.5), (15, 13.5), (15, PY)],
        (dog_gate_x, 11.6), N, ["outdoor", "garden"]),
    reg("playground", "Playground", rect(qx0, qy0, qx1, qy1), (play_gate_x, -14.6), S, ["outdoor", "playground", "fenced"]),
    reg("southeast_garden", "Southeast garden", [(1.75, -PY), (1.75, -12), (10, -10.5), (17, -5), (19.5, 0), (PX, 0), (PX, -PY)],
        (play_gate_x, -9.0), S, ["outdoor", "garden"]),
    reg("mound_garden", "Mound garden", [(-PX, -PY), (-PX, 0), (-19.5, 0), (-17, -4.5), (-10, -10.5), (-8, -12), (-8, -PY)],
        (cx + RING_R, cy), N, ["outdoor", "lawn", "slope"]),
    reg("picnic_lawn", "Picnic lawn", rect(-8, -PY, -1.75, -12), (-7.4, -18.3), E, ["outdoor", "lawn", "picnic"]),
  ]
  conn = lambda a, b_, pt, t="open", **kw: dict(**{"from": a, "to": b_}, type=t, point=[round(pt[0], 2), round(pt[1], 2)], traversable=True, **kw)
  connections = [
    conn("south_sidewalk", "south_promenade", (0.0, -PY - T / 2), "gate", width=4.5),
    conn("east_sidewalk", "east_promenade", (PX + T / 2, 2.0), "gate", width=4.5),
    conn("south_sidewalk", "east_sidewalk", (32.4, -27.4)),
    conn("south_promenade", "fountain_plaza", (0.0, pcy - pr)),
    conn("east_promenade", "fountain_plaza", (pcx + pr, 2.0)),
    conn("fountain_plaza", "north_walk", (0.0, pcy + pr)),
    conn("north_walk", "cafe_terrace", (0.0, ty0)),
    conn("fountain_plaza", "west_lawn", (-pr, 2.0)),
    conn("south_promenade", "west_lawn", (-1.75, -12.0)),
    conn("south_promenade", "southeast_lawn", (1.75, -12.0)),
    conn("east_promenade", "northeast_lawn", (19.5, 3.75)),
    conn("east_promenade", "southeast_lawn", (19.5, 0.25)),
    conn("cafe_terrace", "west_lawn", (-1.5, 16.0)),
    conn("cafe_terrace", "northeast_lawn", (1.5, 16.0)),
    conn("west_lawn", "pond_garden", (-14.0, 10.8)),
    conn("pond_garden", "pond_lookout", look_c),
    conn("northeast_lawn", "dog_approach", (13.5, 11.8)),
    conn("dog_approach", "dog_area", (dog_gate_x, dy0), "gate", width=gate_w),
    conn("southeast_lawn", "southeast_garden", (14.0, -8.0)),
    conn("southeast_garden", "playground", (play_gate_x, qy1), "gate", width=1.8),
    conn("west_lawn", "mound_garden", (-14.0, -7.5)),
    conn("mound_garden", "picnic_lawn", (-8.0, -16.0)),
    conn("picnic_lawn", "south_promenade", (-1.75, -18.0)),
    conn("east_promenade", "dog_approach", (25.0, 3.75)),
    conn("east_promenade", "southeast_garden", (25.0, 0.25)),
  ]
  regions_doc = {
    "format": "robot-playground/regions@1", "scene": SID, "frame": "world", "units": "meters",
    "source": "Original layout: walled neighbourhood park on a street corner (see tools/model-prep/attribution/city_park.md)",
    "floors": [{"id": "f1", "label": "Park", "z": 0.0}],
    "regions": regions, "connections": connections,
  }
  write_atomic(DIR / "regions.json", json.dumps(regions_doc, indent=1))
  pin_pt = {"west_lawn": (-12.0, 1.0), "northeast_lawn": (11.0, 7.0), "southeast_lawn": (11.0, -7.0), "pond_garden": (-14.6, 10.6),
            "dog_approach": (12.0, 17.0), "southeast_garden": (6.0, -16.0), "mound_garden": (cx + RING_R, cy), "fountain_plaza": (0.0, -3.8)}
  labels = {
    "format": "robot-playground/labels@1", "scene": SID,
    "source": "Operator name pins: one point (roughly the middle of the area) and a name per area, placed on the robot's map. "
              "Area extents and openings are worked out from the SLAM map at run time (src/agent/roomMap.ts).",
    "floor_labels": {"f1": "Park"},
    "floors": {"f1": [dict(id=r["id"], label=r["label"], tags=r["tags"],
                           point=list(pin_pt.get(r["id"], (r["waypoint"]["x"], r["waypoint"]["y"])))) for r in regions]},
  }
  write_atomic(DIR / "labels.json", json.dumps(labels, indent=1))
  scene = {
    "id": SID, "mjcf": "scene.xml", "assets": [], "regions": "regions.json",
    "spawn": {"g1": {"pos": [0.0, -9.0, 0], "yaw": round(N, 4)}, "go2": {"pos": [0.0, -9.0, 0], "yaw": round(N, 4)}},
    "camera": {"distance": 3.6, "height": 1.7},
    "props": b.props,
    "decor": decor,
  }
  write_atomic(DIR / "scene.json", json.dumps(scene, separators=(",", ":")))
  ncol = sum(1 for g in b.geoms if 'contype="0"' not in g)
  size = sum(f.stat().st_size for f in DIR.rglob("*") if f.is_file())
  print(f"city_park: {len(b.geoms)} geoms ({ncol} colliding), {len(b.props)} props, {len(all_trees)} trees, {nb} loop benches, "
        f"{nl} loop lamps, mound max slope {slope:.1f} deg, {len(issues)} lint issues, {len(blocked)} blocked path points, "
        f"{size / 1e6:.1f} MB")
