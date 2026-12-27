"""Conbini scene: a Japanese convenience store ("HIKARI MART", invented brand).

Run via:  uv run python scenes.py --only conbini

Layout follows the standard konbini plan (see attribution/conbini.md for references): entrance at a
front corner, magazine rack along the front window, register counter with coffee, hot snacks and
oden along the right wall next to the door, ATM and multi-copy machine by the entrance, walk-in
drink cooler with glass doors along the back wall, open chilled multideck cases (onigiri, bento,
sandwiches) on the left wall, low gondolas in the middle, eat-in counter at the side window,
restroom and backroom behind, a parking front with bollards.

World frame: +x = right (as seen from the street), +y = into the store; street at -y.
Sales floor x [-6, 6], y [-5, 5] (12 x 10 m). Backroom/restroom/walk-in y [5, 8.6].

Fixtures are textured primitives (contract materials); all goods, price strips and signs are
procedural glTF meshes from conbini_assets.py (two 1024 px packaging atlases + a sign texture).
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import conbini_assets as CA
from conbini_assets import Frame, Mesh, box, cylinder, prism
from scene_lib import OUT, PropLibrary, SceneBuilder, lint_overlaps, write_atomic

PI = math.pi
E, N, W_, S = 0.0, PI / 2, PI, -PI / 2

SID = "conbini"
H = 2.8  # wall height (ceiling not modelled: the camera looks in from above)
X0, X1, Y0, Y1 = -6.0, 6.0, -5.0, 5.0  # sales floor
YW = 5.1  # back wall (inner face of the rooms behind)
YM = 6.5  # restroom / walk-in rear wall line (y of its sales-side face)
YB = 8.6  # backroom rear wall
T = 0.15  # exterior wall thickness (outside the plan lines)
DOOR_X = (2.0, 3.8)  # automatic doors (1.8 m clear)
XWALK = (-2.7, 4.7)  # walk-in cooler inner x range
COOLER = (-2.6, 4.6)  # glass door run on the back wall (10 x 0.72 m)
RR_DOOR = (-5.05, -4.05)  # restroom door
BR_DOOR = (4.95, 5.9)  # backroom door
XRR = -2.8  # restroom east wall (x of its inner face)
GONDOLAS = (-3.45, -1.25, 0.95)  # gondola centre lines (x); 0.9 m deep
G_Y = (-2.0, 2.8)  # gondola body y range (endcaps add 0.3 m each end)
CNT_X = (3.95, 4.65)  # register counter (customer face at 3.95)
CNT_Y = (-2.4, 1.8)
BACKCNT_X = (5.65, 6.0)

WALLS: list[dict] = []


def _lint_wall(name, lo, hi):
  WALLS.append(dict(name=name, floor="f1", cx=(lo[0] + hi[0]) / 2, cy=(lo[1] + hi[1]) / 2, hx=(hi[0] - lo[0]) / 2,
                    hy=(hi[1] - lo[1]) / 2, yaw=0.0, z0=lo[2], z1=hi[2]))


MATERIALS = {
  # floors
  "vinyl_store": "0.96 0.96 0.94 1",
  "vinyl_back": "0.78 0.8 0.8 1",
  "tile_floor_wc": "0.86 0.87 0.88 1",
  "carpet_mat": "0.28 0.3 0.32 1",
  "stone_paving": "0.82 0.82 0.8 1",
  "asphalt": "0.42 0.42 0.44 1",
  "concrete": "0.8 0.8 0.78 1",
  # walls
  "facade": "0.95 0.95 0.93 1",
  "facade_dark": "0.32 0.34 0.36 1",
  "wall_paint": "0.97 0.97 0.96 1",
  "wall_paint_back": "0.9 0.91 0.9 1",
  "tile_wall": "0.95 0.96 0.97 1",
  # fixtures
  "painted_metal_white": "0.93 0.94 0.94 1",
  "painted_metal_grey": "0.6 0.62 0.65 1",
  "painted_metal_dark": "0.22 0.23 0.25 1",
  "painted_metal_teal": "0.2 0.5 0.5 1",
  "brushed_metal": "0.9 0.9 0.9 1",
  "stainless_dark": "0.55 0.56 0.58 1",
  "metal_alu": "0.78 0.8 0.82 1",
  "metal_black": "0.08 0.08 0.09 1",
  "cabinet_white": "0.96 0.96 0.95 1",
  "cabinet_teal": "0.12 0.46 0.45 1",
  "cabinet_grey": "0.7 0.72 0.73 1",
  "marble_counter": "0.97 0.97 0.96 1",
  "light_oak": "1 1 1 1",
  "wood_dark": "0.55 0.42 0.32 1",
  "plastic_white": "0.96 0.96 0.96 1",
  "plastic_black": "0.1 0.1 0.11 1",
  "plastic_mustard": "0.94 0.7 0.17 1",
  "plastic_teal": "0.1 0.5 0.5 1",
  "plastic_yellow": "0.95 0.8 0.15 1",
  "rubber_black": "0.12 0.12 0.12 1",
  "porcelain": "1 1 1 1",
  # glass / emissive
  "glass_store": "0.82 0.9 0.95 0.18",
  "glass_cooler": "0.85 0.92 0.95 0.16",
  "glass_case": "0.9 0.95 0.97 0.15",
  "glass_frosted_wc": "0.95 0.96 0.97 0.7",
  "mirror_wc": "0.95 0.95 0.95 1",
  "light_panel": "1 0.99 0.96 1",
  "light_cool": "0.92 0.97 1 1",
  "light_screen": "0.3 0.55 0.85 1",
  "light_warm": "1 0.75 0.4 1",
  "line_white": "0.95 0.95 0.93 1",
  "line_yellow": "0.95 0.78 0.2 1",
  "collider": "0 0 0 0.002",
}


class Goods:
  """Collects procedural glTF meshes, grouped in nodes (one per zone) x material."""

  def __init__(self, atlas: CA.Atlases, signs: dict, seed=3):
    self.A = atlas
    self.signs = signs
    self.nodes: dict[str, dict[str, Mesh]] = {}
    self.rng = random.Random(seed)

  def m(self, node: str, mat: str) -> Mesh:
    return self.nodes.setdefault(node, {}).setdefault(mat, Mesh())

  def cm(self, node: str, cell: CA.Cell) -> Mesh:
    return self.m(node, f"atlas_{cell.page}")

  # -- single products in a shelf frame (u right, v inward, z up); (u, v) = front-left-bottom -----
  def product(self, node, kind, cell, f: Frame, u, v, z, scale=1.0, lite=False):
    m = self.cm(node, cell)
    r, sw = cell.rect(), cell.swatch()
    rng = self.rng
    s = scale
    if kind == "bag":
      w, d, h = 0.16 * s, 0.06, 0.23 * s
      box(m, f, u, u + w, v, v + d, z, z + h, r, sw, sw, lite=lite)
      return w
    if kind == "box":
      w, d, h = 0.13 * s, 0.055, 0.19 * s
      box(m, f, u, u + w, v, v + d, z, z + h, r, sw, sw, lite=lite)
      return w
    if kind == "cup":
      rad = 0.052 * s
      cylinder(m, f, u + rad, v + rad, z, z + 0.105 * s, rad * 0.78, rad, 8, r, sw)
      return 2 * rad
    if kind == "pet":
      rad = 0.034
      cu, cv = u + rad, v + rad
      cylinder(m, f, cu, cv, z, z + 0.165, rad, rad, 6, r, sw, cap_top=False)
      cylinder(m, f, cu, cv, z + 0.165, z + 0.205, rad, 0.014, 6, sw, sw, cap_top=False)
      cap = self.A.color("cap_" + cell.name, (240, 240, 240) if cell.name not in ("pet3", "pet9") else (200, 160, 40), page=cell.page)
      cylinder(m, f, cu, cv, z + 0.205, z + 0.225, 0.015, 0.015, 6, cap, cap)
      return 2 * rad
    if kind == "can":
      rad = 0.033
      hh = 0.122 if s < 1.1 else 0.165
      top = self.A.color("can_top", (200, 200, 205), page=cell.page)
      cylinder(m, f, u + rad, v + rad, z, z + hh, rad, rad, 6, r, top)
      return 2 * rad
    if kind == "onigiri":
      w, d, h = 0.11, 0.035, 0.1
      prism(m, f, u, u + w, v, v + d, z, z + h, r, sw)
      return w
    if kind == "sandwich":
      w, d, h = 0.12, 0.06, 0.12
      prism(m, f, u, u + w, v, v + d, z, z + h, r, sw, apex=0.12)
      return w
    if kind == "bento":
      w, d, h = 0.21, 0.16, 0.05
      box(m, f, u, u + w, v, v + d, z, z + h, sw, sw, r, lite=lite)
      return w
    if kind == "dessert":
      rad = 0.042
      cylinder(m, f, u + rad, v + rad, z, z + 0.065, rad * 0.85, rad, 8, r, sw)
      return 2 * rad
    if kind == "carton":
      w = 0.072
      box(m, f, u, u + w, v, v + w, z, z + 0.19, r, sw, sw)
      prism(m, f, u, u + w, v, v + w, z + 0.19, z + 0.23, sw, sw)
      return w
    if kind == "bread":
      w, d, h = 0.15, 0.15, 0.065
      box(m, f, u, u + w, v, v + d, z, z + h, r, sw, r, lite=lite)
      return w
    if kind == "magazine":
      w, d, h = 0.21, 0.012, 0.28
      box(m, f, u, u + w, v, v + d, z, z + h, r, sw, sw)
      return w
    if kind == "book":
      w, d, h = 0.035, 0.12, 0.18
      box(m, f, u, u + w, v, v + d, z, z + h, sw, sw, sw, lite=True)
      return w
    raise ValueError(kind)

  DEPTH = {"bag": 0.075, "box": 0.065, "cup": 0.112, "pet": 0.074, "can": 0.07, "onigiri": 0.045, "sandwich": 0.07,
           "bento": 0.17, "dessert": 0.088, "carton": 0.078, "bread": 0.16, "magazine": 0.02, "book": 0.13}
  HEIGHT = {"bag": 0.23, "box": 0.19, "cup": 0.105, "pet": 0.225, "can": 0.122, "onigiri": 0.1, "sandwich": 0.12,
            "bento": 0.05, "dessert": 0.065, "carton": 0.23, "bread": 0.065, "magazine": 0.28, "book": 0.18}

  def shelf(self, node, f: Frame, length, depth, z, kinds, groups, facings=(2, 4), stack=1, gap=0.012, fill=0.9,
            scale=1.0, margin=0.02, max_rows=4):
    """Fill a shelf (length along u, depth along v) with blocks of identical facings.

    kinds: product kind (or list, cycled per block); groups: atlas group names (cells cycled)."""
    rng = self.rng
    cells = [c for g in groups for c in self.A.groups[g]]
    rng.shuffle(cells)
    kinds = kinds if isinstance(kinds, list) else [kinds]
    u = margin
    k = 0
    while True:
      kind = kinds[k % len(kinds)]
      cell = cells[k % len(cells)]
      k += 1
      nf = rng.randint(*facings)
      dv = self.DEPTH[kind]
      rows = max(1, min(max_rows, int(depth * fill / dv)))
      if rng.random() < 0.12:
        rows = max(1, rows - rng.randint(1, max(1, rows // 2)))  # partly sold
      for _ in range(nf):
        # probe width
        w = {"bag": 0.16, "box": 0.13, "cup": 0.104, "pet": 0.068, "can": 0.066, "onigiri": 0.11, "sandwich": 0.12,
             "bento": 0.21, "dessert": 0.084, "carton": 0.072, "bread": 0.15, "magazine": 0.21, "book": 0.035}[kind] * (scale if kind in ("bag", "box", "cup") else 1)
        if u + w > length - margin:
          return
        for rr in range(rows):
          for st in range(stack):
            self.product(node, kind, cell, f, u, 0.01 + rr * dv, z + st * self.HEIGHT[kind] * (scale if kind in ("bag", "box", "cup") else 1), scale,
                         lite=rr > 0)
        u += w + gap

  def price_strip(self, node, f: Frame, length, z, h=0.035):
    """Price channel on a shelf edge: quads every 0.26 m showing the price-tag cell."""
    cell = self.A.cells["price"]
    m = self.cm(node, cell)
    r = cell.rect()
    seg = 0.26
    n = max(1, int(length / seg))
    seg = length / n
    for i in range(n):
      box(m, f, i * seg, (i + 1) * seg, -0.012, -0.002, z - h, z, r, r, r)

  def sign(self, node, key, f: Frame, u0, u1, z0, z1, v=0.0, depth=0.0):
    """Emissive sign face (front = -v) using a row of the sign texture."""
    m = self.m(node, "signs")
    r = self.signs[key]
    if depth <= 0:
      P = f.p
      m.quad(P(u0, v, z0), P(u1, v, z0), P(u1, v, z1), P(u0, v, z1), f.n(0, -1, 0), CA._uvq(r))
    else:
      box(m, f, u0, u1, v, v + depth, z0, z1, r, r, r)

  def tex_quad(self, node, cellname, f: Frame, u0, u1, z0, z1, v=0.0, uv=None):
    cell = self.A.cells[cellname]
    m = self.cm(node, cell)
    P = f.p
    m.quad(P(u0, v, z0), P(u1, v, z0), P(u1, v, z1), P(u0, v, z1), f.n(0, -1, 0), CA._uvq(uv or cell.rect()))

  def tex_top(self, node, cellname, x0, y0, x1, y1, z):
    cell = self.A.cells[cellname]
    m = self.cm(node, cell)
    m.quad((x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z), (0, 0, 1), CA._uvq(cell.rect()))

  def color_box(self, node, name, rgb, lo, hi, page="b"):
    uv = self.A.color(name, rgb, page=page)
    m = self.m(node, f"atlas_{page}")
    CA.box_world(m, lo, hi, uv)


def build_conbini() -> None:
  WALLS.clear()
  out = OUT / SID
  props_dir = out / "props"
  b = SceneBuilder(SID)
  for k, v in MATERIALS.items():
    b.mat(k, v)
  props = PropLibrary(None, props_dir, models=props_dir)
  place = props.place_model

  atlas = CA.build_atlas()
  gdir = props_dir / "goods"
  gdir.mkdir(parents=True, exist_ok=True)
  atlas.save(gdir)
  signs_uv = CA.build_signs(gdir / "signs.jpg")
  G = Goods(atlas, signs_uv)

  def vbox(pre, lo, hi, mat, **kw):  # visual only (thin layers padded to >= 4 mm so MJCF sizes stay positive)
    lo, hi = list(lo), list(hi)
    for k in range(3):
      if hi[k] - lo[k] < 0.004:
        mid = (hi[k] + lo[k]) / 2
        lo[k], hi[k] = mid - 0.002, mid + 0.002
    b.box_minmax(pre, lo, hi, mat, collide=False, group=kw.pop("group", 2), **kw)

  def cbox(pre, lo, hi, mat):  # visual + collides
    b.box_minmax(pre, lo, hi, mat)

  def collider(lo, hi, label=None, lint=True):
    b.box_minmax("f1_prop", lo, hi, "collider", group=1)
    if label and lint:
      props.footprints.append(dict(name=label, floor="f1", cx=(lo[0] + hi[0]) / 2, cy=(lo[1] + hi[1]) / 2,
                                   hx=(hi[0] - lo[0]) / 2, hy=(hi[1] - lo[1]) / 2, yaw=0.0, z0=lo[2], z1=hi[2]))

  def wall(lo, hi, mat="wall_paint", name="f1_wall", lint=True):
    b.box_minmax(name, lo, hi, mat)
    if lint:
      _lint_wall(f"{name}@{(lo[0] + hi[0]) / 2:.2f},{(lo[1] + hi[1]) / 2:.2f}", lo, hi)

  world = '    <geom name="ground" type="plane" size="40 40 0.1" material="asphalt" group="0"/>\n'

  # =========================================================================================
  # Floors (visual layers; the ground plane collides)
  # =========================================================================================
  vbox("f1_floor", (X0, Y0, 0.0), (X1, Y1 + 0.1, 0.006), "vinyl_store")
  vbox("f1_floor", (X0, YW, 0.0), (XRR, YM, 0.006), "tile_floor_wc")
  vbox("f1_floor", (X0, YM, 0.0), (X1, YB, 0.006), "vinyl_back")
  vbox("f1_floor", (XWALK[1], YW, 0.0), (X1, YM, 0.006), "vinyl_back")
  vbox("f1_floor", (XWALK[0], YW, 0.0), (XWALK[1], YM, 0.006), "painted_metal_grey")  # walk-in floor
  vbox("f1_floor", (DOOR_X[0] + 0.05, Y0 + 0.05, 0.006), (DOOR_X[1] - 0.05, Y0 + 1.25, 0.012), "carpet_mat")  # entrance mat
  # outside: sidewalk apron, parking lines, curb strip
  vbox("apron", (-9.5, -7.0, 0.0), (9.5, Y0 - 0.02, 0.008), "stone_paving")
  for i in range(-3, 4):  # 6 stalls of 2.5 m
    x = i * 2.5
    vbox("line", (x - 0.05, -12.0, 0.0), (x + 0.05, -7.1, 0.01), "line_white")
  vbox("line", (-7.55, -12.05, 0.0), (7.55, -11.95, 0.01), "line_white")
  # wheel stops (low, they collide: robots walk around them, parking aisle is clear)
  for i in range(-3, 3):
    xc = i * 2.5 + 1.25
    b.box_minmax("wheelstop", (xc - 0.75, -7.75, 0.0), (xc + 0.75, -7.6, 0.1), "concrete")
  # bollards along the apron edge, a gap in front of the doors
  for xb in (-8.5, -6.8, -5.1, -3.4, -1.7, 0.0, 1.5, 4.3, 5.8, 7.4, 8.9):
    b.cyl("bollard", (xb, -6.85, 0.45), 0.06, 0.45, "plastic_yellow")
    b.cyl("bollard_cap", (xb, -6.85, 0.91), 0.065, 0.015, "metal_black", collide=False, group=2)
  # road beyond the lot
  vbox("road_kerb", (-20, -14.2, 0.0), (20, -14.0, 0.12), "concrete")
  vbox("road_line", (-20, -17.6, 0.0), (20, -17.45, 0.004), "line_white")

  # =========================================================================================
  # Walls
  # =========================================================================================
  # left exterior wall (x = -6): eat-in window y [-5, -1.2]
  wall((X0 - T, -1.2, 0.0), (X0 - 0.03, YB + T, H), "facade")
  vbox("f1_wall_in", (X0 - 0.03, -1.2, 0.0), (X0, YB, H), "wall_paint", group=0)
  # right exterior wall
  wall((X1 + 0.03, Y0 - T, 0.0), (X1 + T, YB + T, H), "facade")
  vbox("f1_wall_in", (X1, Y0, 0.0), (X1 + 0.03, YB, H), "wall_paint", group=0)
  # rear exterior wall
  wall((X0 - T, YB + 0.03, 0.0), (X1 + T, YB + T, H), "facade")
  vbox("f1_wall_in", (X0, YB, 0.0), (X1, YB + 0.03, H), "wall_paint_back", group=0)
  # back wall of the sales floor (y = 5 .. 5.1) with restroom door, cooler run, backroom door
  for a0, a1 in ((X0, RR_DOOR[0]), (RR_DOOR[1], COOLER[0]), (COOLER[1], BR_DOOR[0]), (BR_DOOR[1], X1)):
    wall((a0, Y1, 0.0), (a1, YW, H))
  for a0, a1 in (RR_DOOR, BR_DOOR):
    vbox("f1_wall", (a0, Y1, 2.1), (a1, YW, H), "wall_paint", group=0)
  vbox("f1_wall", (COOLER[0], Y1, 2.4), (COOLER[1], YW, H), "painted_metal_dark", group=0)
  collider((COOLER[0], Y1 - 0.02, 0.0), (COOLER[1], YW, 2.4))  # glass doors (closed)
  # restroom / walk-in rear wall, walk-in side walls, restroom-walk-in wall
  wall((X0, YM, 0.0), (XWALK[1] + 0.1, YM + 0.1, H), "wall_paint_back")
  wall((XRR, YW, 0.0), (XWALK[0], YM, H), "wall_paint_back")
  wall((XWALK[1], YW, 0.0), (XWALK[1] + 0.1, YM, H), "wall_paint_back")
  # walk-in insulated door to the backroom (visual, closed)
  vbox("walkin_door", (0.2, YM + 0.1, 0.0), (1.1, YM + 0.14, 2.0), "painted_metal_white")
  vbox("walkin_door", (0.95, YM + 0.14, 0.95), (1.0, YM + 0.2, 1.15), "brushed_metal")
  # front: aluminium storefront, glass, automatic doors (open), fascia
  wall((X0 - T, Y0 - T, 0.0), (DOOR_X[0], Y0 - 0.02, H), "collider", name="f1_glass")
  wall((DOOR_X[1], Y0 - T, 0.0), (X1 + T, Y0 - 0.02, H), "collider", name="f1_glass")
  vbox("front_head", (X0 - T, Y0 - T, 2.45), (X1 + T, Y0, H), "facade", group=0)
  vbox("front_base", (X0 - T, Y0 - 0.1, 0.0), (DOOR_X[0], Y0 - 0.02, 0.08), "metal_alu")
  vbox("front_base", (DOOR_X[1], Y0 - 0.1, 0.0), (X1 + T, Y0 - 0.02, 0.08), "metal_alu")
  vbox("door_track", (DOOR_X[0] - 1.0, Y0 - 0.14, 0.0), (DOOR_X[1] + 1.0, Y0 - 0.02, 0.003), "metal_alu")
  mull = [X0 - 0.07, -4.5, -3.0, -1.5, 0.0, 1.0, DOOR_X[0], DOOR_X[1], 4.9, X1 + 0.07]
  for xm in mull:
    vbox("mullion", (xm - 0.035, Y0 - 0.1, 0.0), (xm + 0.035, Y0 - 0.02, 2.45), "metal_alu")
  for a0, a1 in ((X0, DOOR_X[0]), (DOOR_X[1], X1)):
    vbox("glass", (a0, Y0 - 0.065, 0.08), (a1, Y0 - 0.055, 2.42), "glass_store")
  vbox("transom", (X0 - T, Y0 - 0.1, 2.38), (X1 + T, Y0 - 0.02, 2.45), "metal_alu")
  # sliding leaves parked in front of the fixed glass on both sides
  for a0, a1 in ((DOOR_X[0] - 0.95, DOOR_X[0] + 0.02), (DOOR_X[1] - 0.02, DOOR_X[1] + 0.95)):
    vbox("door_leaf", (a0, Y0 - 0.13, 0.0), (a1, Y0 - 0.11, 2.3), "glass_store")
    for xx in (a0, a1 - 0.05):
      vbox("door_frame", (xx, Y0 - 0.135, 0.0), (xx + 0.05, Y0 - 0.105, 2.3), "metal_alu")
    vbox("door_frame", (a0, Y0 - 0.135, 2.25), (a1, Y0 - 0.105, 2.3), "metal_alu")
    vbox("door_frame", (a0, Y0 - 0.135, 0.0), (a1, Y0 - 0.105, 0.08), "metal_alu")
  vbox("door_sensor", (2.75, Y0 - 0.16, 2.3), (3.05, Y0 - 0.1, 2.36), "metal_black")
  # left wall glazing (eat-in window)
  wall((X0 - T, Y0 - T, 0.0), (X0 - 0.02, -1.2, H), "collider", name="f1_glass")
  vbox("glass", (X0 - 0.065, Y0, 0.08), (X0 - 0.055, -1.2, 2.42), "glass_store")
  vbox("front_head", (X0 - T, Y0, 2.42), (X0, -1.2, H), "facade", group=0)
  vbox("front_base", (X0 - 0.1, Y0, 0.0), (X0 - 0.02, -1.2, 0.08), "metal_alu")
  for ym in (-3.1, -1.25):
    vbox("mullion", (X0 - 0.1, ym - 0.035, 0.0), (X0 - 0.02, ym + 0.035, 2.42), "metal_alu")
  vbox("transom", (X0 - 0.1, Y0, 2.38), (X0 - 0.02, -1.2, 2.45), "metal_alu")
  # exterior fascia band: dark plinth + emissive brand sign (front and left side)
  vbox("fascia", (X0 - T - 0.02, Y0 - T - 0.08, 2.45), (X1 + T + 0.02, Y0 - T, 3.3), "facade_dark", group=0)
  fz = Frame((0, Y0 - T - 0.081, 0), (0, 1))
  G.sign("signs_ext", "fascia", fz, -4.2, 4.2, 2.52, 3.24)
  G.sign("signs_ext", "hours", fz, -6.05, -4.35, 2.62, 2.84)
  G.sign("signs_ext", "hours", fz, 4.35, 6.05, 2.62, 2.84)
  vbox("fascia", (X0 - T - 0.08, Y0 - T, 2.45), (X0 - T, 0.5, 3.3), "facade_dark", group=0)
  fl = Frame((X0 - T - 0.081, 0, 0), (1, 0))  # faces -x, u = -y ... sign reads from the street side
  G.sign("signs_ext", "fascia", fl, -0.4, 4.4, 2.6, 3.18)
  # door stickers (teal band at 1 m on the leaves)
  for a0, a1 in ((DOOR_X[0] - 0.95, DOOR_X[0]), (DOOR_X[1], DOOR_X[1] + 0.95)):
    G.sign("signs_ext", "door_sticker", Frame((0, Y0 - 0.136, 0), (0, 1)), a0 + 0.06, a1 - 0.06, 1.0, 1.06)

  # =========================================================================================
  # Gondolas (double-sided, 0.9 m deep, 1.45 m high, endcaps)
  # =========================================================================================
  SHELF_Z = [0.1, 0.44, 0.76, 1.08]
  plan = {  # x centre -> (left side (faces -x) groups, right side (faces +x) groups)
    GONDOLAS[0]: ([("bread", ["bread"]), ("bread", ["bread"]), ("box", ["box"]), ("bag", ["snack"])],
                  [("bag", ["snack"]), ("bag", ["snack"]), ("bag", ["snack"]), ("box", ["box"])]),
    GONDOLAS[1]: ([("bag", ["snack"]), ("box", ["box"]), ("bag", ["snack"]), ("bag", ["snack"])],
                  [("cup", ["cup"]), ("cup", ["cup"]), ("cup", ["cup"]), ("cup", ["cup"])]),
    GONDOLAS[2]: ([("box", ["box"]), ("box", ["box"]), ("cup", ["cup"]), ("box", ["box"])],
                  [("can", ["can"]), ("box", ["box"]), ("bag", ["snack"]), ("box", ["box"])]),
  }
  for gx in GONDOLAS:
    ya, yb = G_Y
    xl, xr = gx - 0.45, gx + 0.45
    vbox("gondola_base", (xl + 0.02, ya, 0.0), (xr - 0.02, yb, 0.1), "painted_metal_grey", group=0)
    vbox("gondola_back", (gx - 0.03, ya, 0.1), (gx + 0.03, yb, 1.45), "painted_metal_white", group=0)
    vbox("gondola_cap", (gx - 0.05, ya - 0.3, 1.43), (gx + 0.05, yb + 0.3, 1.47), "painted_metal_teal", group=0)
    for side, (x0s, x1s) in ((-1, (xl, gx - 0.03)), (1, (gx + 0.03, xr))):
      for z in SHELF_Z[1:]:
        vbox("gondola_shelf", (x0s, ya, z - 0.02), (x1s, yb, z), "painted_metal_white", group=0)
      # uprights at the ends
      for yy in (ya, yb - 0.03):
        vbox("gondola_post", (x0s, yy, 0.1), (x1s, yy + 0.03, 1.45), "painted_metal_white", group=0)
      # goods: frame with v pointing into the gondola (toward the back panel)
      if side == 1:
        f = Frame((xr, yb, 0), (-1, 0))  # customer at +x looking -x; u = right = +y? (u = (vy, -vx) = (0, 1))
        f = Frame((xr, ya, 0), (-1, 0))
      else:
        f = Frame((xl, yb, 0), (1, 0))  # customer at -x looking +x; u = (0, -1): start at yb
      rows = plan[gx][0 if side == -1 else 1]
      for z, (kind, groups) in zip(SHELF_Z, rows):
        G.shelf("goods_gondola", f, yb - ya, 0.4, z, kind, groups)
        if z > 0.2:
          G.price_strip("goods_gondola", f, yb - ya, z)
    # endcaps (front: promo cup noodles / snacks; back: drinks-adjacent sweets)
    for end, (y0e, y1e), vdir in (("front", (ya - 0.3, ya), (0, 1)), ("back", (yb, yb + 0.3), (0, -1))):
      vbox("gondola_end", (xl + 0.02, y0e, 0.0), (xr - 0.02, y1e, 0.1), "painted_metal_grey", group=0)
      ypanel = (y1e - 0.03, y1e) if end == "front" else (y0e, y0e + 0.03)
      vbox("gondola_end", (xl, ypanel[0], 0.1), (xr, ypanel[1], 1.45), "painted_metal_white", group=0)
      for z in SHELF_Z[1:]:
        vbox("gondola_end", (xl, y0e, z - 0.02), (xr, y1e, z), "painted_metal_white", group=0)
      if end == "front":
        f = Frame((xl, y0e, 0), vdir)
      else:
        f = Frame((xr, y1e, 0), vdir)
      kinds = {GONDOLAS[0]: ("bag", ["snack"]), GONDOLAS[1]: ("cup", ["cup"]), GONDOLAS[2]: ("box", ["box"])}[gx]
      for z in SHELF_Z:
        G.shelf("goods_gondola", f, 0.9, 0.27, z, kinds[0], kinds[1], facings=(2, 3))
        if z > 0.2:
          G.price_strip("goods_gondola", f, 0.9, z)
    collider((xl, ya - 0.3, 0.0), (xr, yb + 0.3, 1.47), label=f"gondola@{gx}")

  # =========================================================================================
  # Walk-in drink cooler: 10 glass doors on the back wall, shelves behind
  # =========================================================================================
  ndoor = 10
  dw = (COOLER[1] - COOLER[0]) / ndoor
  vbox("cooler_frame", (COOLER[0] - 0.05, Y1 - 0.06, 0.0), (COOLER[1] + 0.05, Y1 + 0.02, 0.12), "painted_metal_dark", group=0)
  vbox("cooler_frame", (COOLER[0] - 0.05, Y1 - 0.06, 2.05), (COOLER[1] + 0.05, Y1 + 0.02, 2.4), "painted_metal_dark", group=0)
  for i in range(ndoor + 1):
    xm = COOLER[0] + i * dw
    vbox("cooler_mullion", (xm - 0.03, Y1 - 0.06, 0.12), (xm + 0.03, Y1 + 0.02, 2.05), "painted_metal_dark", group=0)
    if 0 < i < ndoor:  # LED strip on the inside of each mullion
      vbox("cooler_led", (xm - 0.012, Y1 + 0.02, 0.15), (xm + 0.012, Y1 + 0.03, 2.0), "light_cool")
  for i in range(ndoor):
    a0 = COOLER[0] + i * dw + 0.03
    vbox("cooler_glass", (a0, Y1 - 0.045, 0.12), (a0 + dw - 0.06, Y1 - 0.035, 2.05), "glass_cooler")
    hx = a0 + (dw - 0.1 if i % 2 == 0 else 0.04)  # handles alternate (pairs open outward)
    vbox("cooler_handle", (hx, Y1 - 0.09, 0.8), (hx + 0.025, Y1 - 0.06, 1.6), "metal_alu")
  G.sign("signs_int", "drinks", Frame((0, Y1 - 0.065, 0), (0, 1)), COOLER[0] + 0.3, COOLER[1] - 0.3, 2.1, 2.36)
  # walk-in interior: back + side lining, shelves, goods
  vbox("walkin_lining", (XWALK[0], YM - 0.02, 0.0), (XWALK[1], YM, H), "brushed_metal", group=0)
  vbox("walkin_ceiling", (XWALK[0], YW - 0.1, 2.4), (XWALK[1], YM, 2.42), "painted_metal_white", group=0)
  collider((XWALK[0], YW, 0.0), (XWALK[1], YM, 2.4))
  CZ = [0.14, 0.47, 0.8, 1.13, 1.46, 1.79]
  for z in CZ:
    vbox("walkin_shelf", (COOLER[0], YW, z - 0.02), (COOLER[1], YW + 0.9, z), "painted_metal_grey", group=0)
  door_kinds = ["pet", "pet", "pet", "pet", "pet", "pet", "can", "can", "can", "can"]
  for i in range(ndoor):
    a0 = COOLER[0] + i * dw
    f = Frame((a0 + 0.02, YW, 0), (0, 1))
    for j, z in enumerate(CZ):
      kind = door_kinds[i]
      groups = ["pet"] if kind == "pet" else ["can"]
      if kind == "pet" and j == 5:
        kind, groups = "carton", ["dessert"]  # top shelf of the first doors: milk / juice cartons
      sc = 1.3 if (kind == "can" and j in (0, 1)) else 1.0
      G.shelf("goods_cooler", f, dw - 0.04, 0.3, z, kind, groups, facings=(2, 3), gap=0.006, fill=1.0, scale=sc, margin=0.01, max_rows=2)
      G.price_strip("goods_cooler", f, dw - 0.04, z)

  # =========================================================================================
  # Chilled open multideck cases (left wall, facing +x) + frozen reach-in (back wall)
  # =========================================================================================
  CASES = [(-0.6, 1.2, "sandwich"), (1.2, 3.0, "onigiri"), (3.0, 4.8, "bento")]
  for ya, yb, kind in CASES:
    xb, xf = X0, X0 + 0.85
    vbox("case_base", (xb, ya, 0.0), (xf, yb, 0.55), "painted_metal_white", group=0)
    vbox("case_kick", (xf - 0.02, ya, 0.0), (xf + 0.005, yb, 0.12), "painted_metal_dark", group=0)
    vbox("case_back", (xb, ya, 0.55), (xb + 0.06, yb, 2.05), "brushed_metal", group=0)
    vbox("case_canopy", (xb, ya, 1.86), (xb + 0.62, yb, 2.08), "painted_metal_white", group=0)
    vbox("case_light", (xb + 0.3, ya + 0.05, 1.845), (xb + 0.58, yb - 0.05, 1.86), "light_panel")
    for yy in (ya, yb - 0.04):
      vbox("case_side", (xb, yy, 0.0), (xf, yy + 0.04, 0.6), "painted_metal_white", group=0)
      vbox("case_side", (xb, yy, 0.6), (xb + 0.62, yy + 0.04, 2.08), "glass_case")
    vbox("case_deck", (xb + 0.06, ya + 0.04, 0.53), (xf - 0.03, yb - 0.04, 0.55), "brushed_metal", group=0)
    vbox("case_curtain", (xf - 0.1, ya + 0.04, 0.55), (xf - 0.02, yb - 0.04, 0.6), "painted_metal_dark", group=0)
    shelves = [(0.92, 0.5), (1.24, 0.45), (1.55, 0.4)]
    for z, dep in shelves:
      vbox("case_shelf", (xb + 0.06, ya + 0.04, z - 0.02), (xb + 0.06 + dep, yb - 0.04, z), "brushed_metal", group=0)
    G.sign("signs_int", "chilled", Frame((xb + 0.621, 0, 0), (-1, 0)), ya + 0.05, yb - 0.05, 1.9, 2.04)
    # goods: customer at +x looking -x: v = (-1, 0), u = (0, 1)
    L = yb - ya - 0.08
    fdeck = Frame((xf - 0.1, ya + 0.04, 0), (-1, 0))
    deck_kind = {"sandwich": ("bread", ["bread"]), "onigiri": ("bento", ["bento"]), "bento": ("bento", ["bento"])}[kind]
    G.shelf("goods_chilled", fdeck, L, 0.6, 0.55, deck_kind[0], deck_kind[1], facings=(2, 3), gap=0.01)
    G.price_strip("goods_chilled", fdeck, L, 0.6)
    shelf_goods = {
      "sandwich": [("sandwich", ["sandwich"]), ("sandwich", ["sandwich"]), ("dessert", ["dessert"])],
      "onigiri": [("onigiri", ["onigiri"]), ("onigiri", ["onigiri"]), ("onigiri", ["onigiri"])],
      "bento": [("dessert", ["dessert"]), ("carton", ["dessert"]), ("dessert", ["dessert"])],
    }[kind]
    for (z, dep), (k2, g2) in zip(shelves, shelf_goods):
      fs = Frame((xb + 0.06 + dep, ya + 0.04, 0), (-1, 0))
      G.shelf("goods_chilled", fs, L, dep - 0.02, z, k2, g2, facings=(2, 4), gap=0.008)
      G.price_strip("goods_chilled", fs, L, z)
    collider((xb, ya, 0.0), (xf, yb, 2.08), label=f"chilled case {kind}")

  # frozen food reach-in (2 glass doors) on the back wall, left of the cooler
  fx0, fx1, fy0 = -4.0, -2.75, Y1 - 0.8
  vbox("freezer", (fx0, fy0, 0.0), (fx1, Y1, 0.12), "painted_metal_dark", group=0)
  vbox("freezer", (fx0, fy0, 2.0), (fx1, Y1, 2.3), "painted_metal_white", group=0)
  for xx in (fx0, (fx0 + fx1) / 2 - 0.03, fx1 - 0.06):
    vbox("freezer", (xx, fy0, 0.12), (xx + 0.06, fy0 + 0.08, 2.0), "painted_metal_white", group=0)
  for xx in (fx0, fx1 - 0.04):
    vbox("freezer", (xx, fy0, 0.0), (xx + 0.04, Y1, 2.3), "painted_metal_white", group=0)
  vbox("freezer_glass", (fx0 + 0.06, fy0 + 0.02, 0.12), (fx1 - 0.06, fy0 + 0.03, 2.0), "glass_cooler")
  vbox("freezer_in", (fx0, Y1 - 0.04, 0.12), (fx1, Y1, 2.0), "brushed_metal", group=0)
  G.sign("signs_int", "frozen", Frame((0, fy0 - 0.001, 0), (0, 1)), fx0 + 0.05, fx1 - 0.05, 2.04, 2.26)
  for z in (0.14, 0.6, 1.06, 1.52):
    vbox("freezer_shelf", (fx0 + 0.04, fy0 + 0.1, z - 0.02), (fx1 - 0.04, Y1 - 0.04, z), "painted_metal_white", group=0)
    G.tex_top("goods_chilled", "icecream", fx0 + 0.06, fy0 + 0.12, fx1 - 0.06, Y1 - 0.08, z + 0.07)
    G.tex_quad("goods_chilled", "icecream", Frame((0, fy0 + 0.12, 0), (0, 1)), fx0 + 0.06, fx1 - 0.06, z, z + 0.07)
  collider((fx0, fy0, 0.0), (fx1, Y1, 2.3), label="frozen case")

  # =========================================================================================
  # Magazine rack along the front window (faces +y)
  # =========================================================================================
  mx0, mx1, my0, my1 = -4.5, 1.3, Y0 + 0.02, Y0 + 0.45
  vbox("mag_base", (mx0, my0, 0.0), (mx1, my1, 0.08), "painted_metal_dark", group=0)
  vbox("mag_body", (mx0, my0, 0.08), (mx1, my0 + 0.2, 1.05), "painted_metal_white", group=0)
  vbox("mag_body", (mx0, my0 + 0.2, 0.08), (mx1, my1, 0.42), "painted_metal_white", group=0)
  vbox("mag_step", (mx0, my0 + 0.2, 0.42), (mx1, my1, 0.44), "painted_metal_grey", group=0)
  vbox("mag_step", (mx0, my0, 0.72), (mx1, my0 + 0.2, 0.74), "painted_metal_grey", group=0)
  vbox("mag_rail", (mx0, my1 - 0.03, 0.44), (mx1, my1 - 0.015, 0.52), "glass_case")
  vbox("mag_rail", (mx0, my0 + 0.17, 0.74), (mx1, my0 + 0.185, 0.82), "glass_case")
  for xx in (mx0, mx1 - 0.03):
    vbox("mag_side", (xx, my0, 0.0), (xx + 0.03, my1, 1.05), "painted_metal_white", group=0)
  fmag_low = Frame((mx1, my1 - 0.06, 0), (0, -1))  # customer at +y looking -y; u = (-1, 0)
  G.shelf("goods_mag", fmag_low, mx1 - mx0, 0.05, 0.44, "magazine", ["magazine"], facings=(1, 2), gap=0.015)
  fmag_hi = Frame((mx1, my0 + 0.15, 0), (0, -1))
  G.shelf("goods_mag", fmag_hi, mx1 - mx0, 0.05, 0.74, "magazine", ["magazine"], facings=(1, 2), gap=0.015)
  # manga spines in the base (front face of the lower body)
  fbook = Frame((mx1, my1 + 0.011, 0), (0, -1))
  G.shelf("goods_mag", fbook, mx1 - mx0, 0.001, 0.1, "book", ["magazine", "snack"], facings=(4, 9), gap=0.002, fill=1.0)
  vbox("mag_header", (-1.65, my0 + 0.08, 1.05), (0.65, my0 + 0.1, 1.22), "painted_metal_white", group=0)
  G.sign("signs_int", "magazine", Frame((0, my0 + 0.101, 0), (0, -1)), -0.6, 1.6, 1.065, 1.205)
  collider((mx0, my0, 0.0), (mx1, my1, 1.05), label="magazine rack")

  # =========================================================================================
  # Eat-in counter at the side window, 3 stools
  # =========================================================================================
  ey0, ey1 = -4.7, -1.6
  vbox("eatin_top", (X0 + 0.0, ey0, 0.89), (X0 + 0.5, ey1, 0.93), "light_oak", group=0)
  vbox("eatin_panel", (X0 + 0.0, ey0, 0.0), (X0 + 0.08, ey1, 0.89), "cabinet_white", group=0)
  for yy in (ey0 + 0.05, (ey0 + ey1) / 2, ey1 - 0.08):
    vbox("eatin_bracket", (X0 + 0.08, yy, 0.6), (X0 + 0.45, yy + 0.03, 0.89), "metal_alu", group=0)
  collider((X0, ey0, 0.0), (X0 + 0.5, ey1, 0.93), label="eat-in counter")
  for yy in (-4.15, -3.15, -2.15):
    place(b, "bar_chair_round_01", X0 + 0.82, yy, 0.0, E, "f1", fit=("h", 0.68), label="eat-in stool")
  # napkin holder + small sign on the counter
  G.color_box("goods_counter", "napkin", (235, 235, 235), (X0 + 0.15, -3.7, 0.93), (X0 + 0.25, -3.58, 1.02))
  G.color_box("goods_counter", "steel", (180, 182, 186), (X0 + 0.15, -2.7, 0.93), (X0 + 0.23, -2.62, 1.0))

  # =========================================================================================
  # Register counter (right wall), back counter with tobacco wall, coffee station
  # =========================================================================================
  cx0, cx1 = CNT_X
  cy0, cy1 = CNT_Y
  vbox("counter_kick", (cx0 + 0.04, cy0, 0.0), (cx1, cy1, 0.1), "painted_metal_dark", group=0)
  vbox("counter_body", (cx0 + 0.02, cy0, 0.1), (cx1, cy1, 0.92), "cabinet_white", group=0)
  vbox("counter_band", (cx0, cy0, 0.62), (cx0 + 0.02, cy1, 0.74), "cabinet_teal", group=0)
  vbox("counter_band", (cx0, cy0, 0.74), (cx0 + 0.02, cy1, 0.76), "plastic_mustard", group=0)
  vbox("counter_top", (cx0 - 0.04, cy0, 0.92), (cx1 + 0.02, cy1, 0.95), "marble_counter", group=0)
  collider((cx0, cy0, 0.0), (cx1, cy1, 0.95), label="register counter")
  # back counter + tobacco wall + register sign
  vbox("backcounter", (BACKCNT_X[0], cy0, 0.0), (X1, cy1, 0.9), "cabinet_grey", group=0)
  vbox("backcounter_top", (BACKCNT_X[0] - 0.02, cy0, 0.9), (X1, cy1, 0.93), "marble_counter", group=0)
  vbox("tobacco_case", (X1 - 0.3, cy0 + 0.3, 1.1), (X1, cy1 - 0.3, 2.25), "painted_metal_dark", group=0)
  ftob = Frame((X1 - 0.301, cy1 - 0.3, 0), (1, 0))  # faces -x, u = (0, -1)
  for k in range(4):
    zz = 1.15 + k * 0.27
    L = (cy1 - 0.3) - (cy0 + 0.3)
    nseg = 6
    for s in range(nseg):
      G.tex_quad("goods_counter", "cigs", ftob, s * L / nseg, (s + 1) * L / nseg, zz, zz + 0.25)
  collider((BACKCNT_X[0], cy0, 0.0), (X1, cy1, 2.25), label="back counter")
  G.sign("signs_int", "register", Frame((X1 - 0.302, cy1 - 0.3, 0), (1, 0)), 0.2, 3.4, 2.28, 2.55)
  vbox("register_sign_back", (X1 - 0.3, cy0 + 0.3, 2.25), (X1, cy1 - 0.3, 2.58), "painted_metal_dark", group=0)

  def pos_terminal(yc):
    # base, staff touch screen (tilted box), customer display facing the customer, scanner
    vbox("pos", (4.2, yc - 0.2, 0.95), (4.55, yc + 0.2, 1.05), "plastic_black", group=0)
    vbox("pos", (4.4, yc - 0.03, 1.05), (4.44, yc + 0.03, 1.25), "plastic_black", group=0)
    b.box("pos", (4.47, yc, 1.32), (0.012, 0.19, 0.13), "plastic_black", euler=(0, -0.35, 0), collide=False, group=2)
    b.box("pos_screen", (4.483, yc, 1.32), (0.004, 0.17, 0.11), "light_screen", euler=(0, -0.35, 0), collide=False, group=2)
    vbox("pos", (4.08, yc - 0.13, 0.95), (4.12, yc + 0.13, 1.17), "plastic_black", group=0)
    G.sign("signs_int", "screen_pos", Frame((4.079, yc + 0.11, 0), (1, 0)), 0.0, 0.22, 0.98, 1.14)
    vbox("pos_scanner", (4.12, yc + 0.2, 0.95), (4.3, yc + 0.32, 0.99), "plastic_black", group=0)
    vbox("pos_card", (3.99, yc - 0.3, 0.95), (4.09, yc - 0.22, 1.06), "plastic_black", group=0)

  pos_terminal(-0.95)
  pos_terminal(0.75)
  # hot snack warmer (glass case on the counter, near the front end)
  hy0, hy1 = -2.25, -1.5
  vbox("hotcase", (4.0, hy0, 0.95), (4.6, hy1, 1.0), "painted_metal_dark", group=0)
  vbox("hotcase", (4.0, hy0, 1.42), (4.6, hy1, 1.47), "painted_metal_dark", group=0)
  vbox("hotcase_light", (4.05, hy0 + 0.04, 1.415), (4.55, hy1 - 0.04, 1.42), "light_warm")
  for xx, yy in ((4.0, hy0), (4.57, hy0), (4.0, hy1 - 0.03), (4.57, hy1 - 0.03)):
    vbox("hotcase", (xx, yy, 1.0), (xx + 0.03, yy + 0.03, 1.42), "metal_alu", group=0)
  vbox("hotcase_glass", (4.0, hy0, 1.0), (4.01, hy1, 1.42), "glass_case")
  vbox("hotcase_glass", (4.0, hy0, 1.0), (4.6, hy0 + 0.01, 1.42), "glass_case")
  vbox("hotcase_glass", (4.0, hy1 - 0.01, 1.0), (4.6, hy1, 1.42), "glass_case")
  vbox("hotcase_shelf", (4.03, hy0 + 0.02, 1.19), (4.57, hy1 - 0.02, 1.2), "brushed_metal", group=0)
  for z in (1.0, 1.2):
    G.tex_top("goods_counter", "hotsnack", 4.04, hy0 + 0.04, 4.56, hy1 - 0.04, z + 0.035)
    G.tex_quad("goods_counter", "hotsnack", Frame((4.04, 0, 0), (1, 0)), -(hy1 - 0.04), -(hy0 + 0.04), z, z + 0.035)
  # oden pot (stainless, 6 compartments) with lid pushed back
  oy0, oy1 = -0.45, 0.2
  vbox("oden", (4.05, oy0, 0.95), (4.55, oy1, 1.1), "brushed_metal", group=0)
  G.tex_top("goods_counter", "oden", 4.08, oy0 + 0.03, 4.52, oy1 - 0.03, 1.095)
  for yy in (oy0 + (oy1 - oy0) / 3, oy0 + 2 * (oy1 - oy0) / 3):
    vbox("oden_div", (4.08, yy - 0.006, 1.06), (4.52, yy + 0.006, 1.1), "brushed_metal", group=0)
  vbox("oden_div", (4.295, oy0 + 0.03, 1.06), (4.305, oy1 - 0.03, 1.1), "brushed_metal", group=0)
  b.box("oden_lid", (4.5, (oy0 + oy1) / 2, 1.2), (0.01, 0.32, 0.12), "glass_case", euler=(0, -0.2, 0), collide=False, group=2)
  # nikuman steamer (glass box with buns)
  sy0, sy1 = 1.15, 1.7
  vbox("steamer", (4.05, sy0, 0.95), (4.5, sy1, 1.0), "plastic_white", group=0)
  vbox("steamer", (4.05, sy0, 1.38), (4.5, sy1, 1.42), "plastic_white", group=0)
  vbox("steamer_glass", (4.05, sy0, 1.0), (4.5, sy1, 1.38), "glass_case")
  for z in (1.0, 1.19):
    vbox("steamer_shelf", (4.07, sy0 + 0.02, z), (4.48, sy1 - 0.02, z + 0.01), "brushed_metal", group=0)
    for i in range(3):
      for j in range(2):
        G.color_box("goods_counter", "bun", (246, 240, 226), (4.1 + j * 0.19, sy0 + 0.04 + i * 0.165, z + 0.01),
                    (4.26 + j * 0.19, sy0 + 0.18 + i * 0.165, z + 0.1))
  # bananas on the counter end
  place(b, "bananas", 4.3, -1.25, 0.95, W_, "f1", fit=("w", 0.32), collide=False, lint=False)

  # coffee station: cabinet facing the entrance (-y), closes the staff area at the front
  qx0, qx1, qy0, qy1 = 4.05, X1, -3.0, -2.45
  vbox("coffee_cab", (qx0, qy0, 0.0), (qx1, qy1, 0.9), "wood_dark", group=0)
  vbox("coffee_top", (qx0 - 0.02, qy0 - 0.02, 0.9), (qx1, qy1, 0.93), "marble_counter", group=0)
  collider((qx0, qy0, 0.0), (qx1, qy1, 0.93), label="coffee station")
  for xc in (4.55, 5.25):
    vbox("coffee_machine", (xc - 0.2, qy0 + 0.05, 0.93), (xc + 0.2, qy1, 1.6), "plastic_black", group=0)
    vbox("coffee_screen", (xc - 0.12, qy0 + 0.045, 1.3), (xc + 0.12, qy0 + 0.05, 1.48), "light_screen")
    vbox("coffee_nozzle", (xc - 0.1, qy0 + 0.05, 1.0), (xc + 0.1, qy0 + 0.25, 1.15), "brushed_metal", group=0)
    vbox("coffee_drip", (xc - 0.12, qy0 + 0.04, 0.93), (xc + 0.12, qy0 + 0.25, 0.95), "brushed_metal", group=0)
  vbox("coffee_cups", (5.6, qy0 + 0.1, 0.93), (5.9, qy0 + 0.4, 1.12), "plastic_white", group=0)
  G.sign("signs_int", "coffee", Frame((0, qy0 - 0.001, 0), (0, 1)), 4.15, 5.85, 0.62, 0.8)

  # ATM and multi-function copier by the entrance (face +y)
  vbox("atm", (4.0, Y0 + 0.02, 0.0), (4.65, Y0 + 0.62, 1.05), "painted_metal_grey", group=0)
  vbox("atm", (4.0, Y0 + 0.02, 1.05), (4.65, Y0 + 0.4, 1.7), "painted_metal_grey", group=0)
  b.box("atm_shelf", (4.325, Y0 + 0.51, 1.08), (0.32, 0.12, 0.03), "painted_metal_dark", euler=(0.35, 0, 0), collide=False, group=2)
  G.sign("signs_int", "screen_atm", Frame((4.1, Y0 + 0.401, 0), (0, -1)), -0.45, 0.0, 1.15, 1.45)
  G.sign("signs_int", "atm", Frame((0, Y0 + 0.402, 0), (0, -1)), -4.62, -4.03, 1.55, 1.66)
  collider((4.0, Y0 + 0.02, 0.0), (4.65, Y0 + 0.62, 1.7), label="ATM")
  vbox("copier", (4.85, Y0 + 0.02, 0.0), (X1 - 0.05, Y0 + 0.7, 0.95), "plastic_white", group=0)
  vbox("copier", (4.85, Y0 + 0.02, 0.95), (X1 - 0.05, Y0 + 0.6, 1.08), "cabinet_grey", group=0)
  vbox("copier_lid", (4.9, Y0 + 0.05, 1.08), (X1 - 0.1, Y0 + 0.58, 1.12), "plastic_black", group=0)
  b.box("copier_panel", (5.4, Y0 + 0.68, 1.02), (0.2, 0.06, 0.012), "plastic_black", euler=(0.5, 0, 0), collide=False, group=2)
  b.box("copier_screen", (5.4, Y0 + 0.683, 1.033), (0.15, 0.045, 0.004), "light_screen", euler=(0.5, 0, 0), collide=False, group=2)
  vbox("copier_tray", (4.95, Y0 + 0.7, 0.6), (5.5, Y0 + 0.78, 0.62), "plastic_white", group=0)
  collider((4.85, Y0 + 0.02, 0.0), (X1 - 0.05, Y0 + 0.78, 1.12), label="copier")

  # shopping basket stack by the door (inside, left of the entrance)
  for i in range(7):
    vbox("basket", (1.48, Y0 + 0.12, 0.02 + i * 0.07), (1.92, Y0 + 0.44, 0.08 + i * 0.07), "plastic_teal", group=0)
  vbox("basket", (1.47, Y0 + 0.11, 0.0), (1.93, Y0 + 0.45, 0.02), "plastic_black", group=0)
  collider((1.47, Y0 + 0.11, 0.0), (1.93, Y0 + 0.45, 0.56), label="baskets")

  # =========================================================================================
  # Restroom, backroom
  # =========================================================================================
  # restroom: tiled walls, toilet with washlet, small basin + mirror, door leaf open inward
  for lo, hi in (((X0, YW, 0.0), (X0 + 0.012, YM, 1.4)), ((XRR - 0.012, YW, 0.0), (XRR, YM, 1.4)),
                 ((X0, YM - 0.012, 0.0), (XRR, YM, 1.4))):
    vbox("wc_tile", lo, hi, "tile_wall", group=0)
  tx = XRR - 0.012
  vbox("wc_toilet", (tx - 0.45, 5.62, 0.0), (tx - 0.12, 5.98, 0.4), "porcelain", group=0)
  vbox("wc_seat", (tx - 0.5, 5.62, 0.4), (tx - 0.12, 5.98, 0.43), "plastic_white", group=0)
  vbox("wc_tank", (tx - 0.2, 5.6, 0.4), (tx, 6.0, 0.85), "porcelain", group=0)
  vbox("wc_washlet", (tx - 0.22, 5.98, 0.45), (tx - 0.12, 6.08, 0.55), "plastic_white", group=0)
  collider((tx - 0.52, 5.58, 0.0), (tx, 6.1, 0.85), label="toilet")
  vbox("wc_basin", (X0 + 0.012, 5.6, 0.72), (X0 + 0.42, 6.05, 0.82), "porcelain", group=0)
  vbox("wc_tap", (X0 + 0.02, 5.8, 0.82), (X0 + 0.1, 5.85, 0.95), "brushed_metal", group=0)
  vbox("mirror_wc", (X0 + 0.012, 5.55, 1.0), (X0 + 0.022, 6.1, 1.7), "mirror_wc")
  collider((X0, 5.58, 0.6), (X0 + 0.44, 6.07, 0.85), label="basin")
  vbox("wc_door", (RR_DOOR[0] + 0.01, YW, 0.0), (RR_DOOR[0] + 0.05, YW + 0.85, 2.05), "plastic_white")
  G.sign("signs_int", "restroom", Frame((0, Y1 - 0.001, 0), (0, 1)), RR_DOOR[0] - 0.05, RR_DOOR[1] + 0.05, 2.15, 2.4)
  # backroom door leaf (open into the backroom, against the walk-in side wall)
  vbox("br_door", (BR_DOOR[1] - 0.04, YW, 0.0), (BR_DOOR[1], YW + 0.85, 2.05), "painted_metal_grey")
  G.sign("signs_int", "staff", Frame((0, Y1 - 0.001, 0), (0, 1)), BR_DOOR[0] - 0.05, BR_DOOR[1] + 0.05, 2.15, 2.4)

  # backroom: stock shelving, office desk, delivery crates, boxes, extinguisher
  shelves_y = YB - 0.3
  for xc in (-1.3, 1.2, 3.7):
    fp = place(b, "steel_frame_shelves_01", xc, shelves_y, 0.0, S, "f1", fit=("h", 1.9), label="stock shelf")
  place(b, "metal_office_desk", -4.95, YB - 0.48, 0.0, S, "f1", fit=("h", 0.74), label="office desk")
  place(b, "SchoolChair_01", -4.95, YB - 1.3, 0.0, N, "f1", fit=("h", 0.85), label="desk chair")
  # monitor + PC on the desk (security camera monitor)
  vbox("pc", (-5.25, YB - 0.3, 0.745), (-4.65, YB - 0.26, 1.1), "plastic_black", group=0)
  vbox("pc_screen", (-5.22, YB - 0.301, 0.78), (-4.68, YB - 0.3, 1.07), "light_screen")
  # stacked delivery crates (onigiri / bento trays) by the walk-in door
  for i, (xc, yc) in enumerate(((-0.6, YM + 0.33), (1.6, YM + 0.33), (2.15, YM + 0.33))):
    nstack = 4 if i != 1 else 3
    for k in range(nstack):
      place(b, "plastic_crate_01", xc, yc, k * 0.26, E, "f1", collide=(k == 0), lint=(k == 0), label="crate",
            collider_h=nstack * 0.26)
  for xc, yc, k in ((-3.2, YB - 0.32, 0), (-2.8, YB - 0.32, 0), (-3.0, YB - 0.32, 1)):
    place(b, "cardboard_box_01", xc, yc, k * 0.34, N, "f1", collide=False, lint=False)
  collider((-3.42, YB - 0.6, 0.0), (-2.58, YB - 0.04, 0.7), label="boxes")
  place(b, "korean_fire_extinguisher_01", 5.75, YM + 0.25, 0.0, W_, "f1", fit=("h", 0.55), label="extinguisher")
  # mop sink in the backroom corner
  vbox("mopsink", (X1 - 0.6, YB - 0.6, 0.0), (X1, YB, 0.5), "brushed_metal", group=0)
  collider((X1 - 0.6, YB - 0.6, 0.0), (X1, YB, 0.5), label="mop sink")

  # security cameras (high on the walls), outdoor items
  for x, y, face in ((X0 + 0.15, Y1 - 0.15, -PI / 4), (X1 - 0.15, Y0 + 0.9, 3 * PI / 4), (X1 - 0.15, 3.0, PI)):
    place(b, "security_camera_02", x, y, 2.45, face, "f1", fit=("d", 0.25), collide=False, lint=False)
  place(b, "metal_trash_can", -0.2, Y0 - T - 0.33, 0.0, S, "f1", fit=("w", 1.5), label="recycling bins")
  place(b, "exterior_aircon_unit", X1 + T + 0.2, 6.0, 0.0, E, "f1", fit=("w", 1.0), label="aircon")

  # =========================================================================================
  # Lint, write props + goods glTFs
  # =========================================================================================
  issues = lint_overlaps(props.footprints, WALLS)
  for msg in issues:
    print("  LINT", msg)
  props.copy()

  mats = [
    CA.MaterialDef("atlas_a", texture="atlas_a.jpg", rough=0.5),
    CA.MaterialDef("atlas_b", texture="atlas_b.jpg", rough=0.55),
    CA.MaterialDef("signs", texture="signs.jpg", rough=0.4, emissive_tex=True, emissive=(0.9, 0.9, 0.9)),
  ]
  stats = CA.write_gltf(gdir / "goods.gltf", G.nodes, mats)
  b.props.append({"url": "props/goods/goods.gltf", "pos": [0, 0, 0], "yaw": 0, "scale": 1, "floor": "f1"})
  b.write(out, extra_world=world)

  # =========================================================================================
  # Regions + labels
  # =========================================================================================
  def rect(x0, y0, x1, y1):
    return [[round(x0, 3), round(y0, 3)], [round(x1, 3), round(y0, 3)], [round(x1, 3), round(y1, 3)], [round(x0, 3), round(y1, 3)]]

  def reg(id_, label, poly, wp, yaw, tags, pin=None):
    return dict(id=id_, label=label, floor="f1", polygon=[[round(a, 3), round(c, 3)] for a, c in poly],
                waypoint=dict(x=wp[0], y=wp[1], yaw=round(yaw, 4)), tags=tags, _pin=pin or wp)

  gA, gB, gC = GONDOLAS
  regions = [
    reg("parking", "Parking", rect(-9.5, -14.0, 9.5, -7.0), (2.9, -10.0), N, ["outdoor", "parking"]),
    reg("storefront", "Storefront", rect(-9.5, -7.0, 9.5, Y0 - T), (2.9, -6.2), N, ["outdoor", "entry"]),
    reg("entrance", "Entrance", rect(gC, Y0, CNT_X[0], -3.0), (2.9, -4.0), N, ["room", "entry"], pin=(2.6, -4.0)),
    reg("register", "Register", rect(gC, -3.0, CNT_X[0], CNT_Y[1]), (3.1, -0.4), E, ["room", "counter"], pin=(2.8, -0.6)),
    reg("coffee_atm", "Coffee and ATM corner", rect(CNT_X[0], Y0, X1, CNT_Y[0]), (4.9, -3.6), E, ["room", "service"]),
    reg("staff_counter", "Behind the counter", [(CNT_X[0], CNT_Y[0]), (X1, CNT_Y[0]), (X1, Y1), (CNT_X[1], Y1), (CNT_X[1], CNT_Y[1]),
                                                (CNT_X[0], CNT_Y[1])], (5.15, -0.3), S, ["room", "staff"], pin=(5.15, 0.2)),
    reg("magazines", "Magazine rack", rect(-4.5, Y0, gC, -2.3), (-1.6, -3.7), S, ["room"], pin=(-1.6, -3.9)),
    reg("eat_in", "Eat-in counter", rect(X0, Y0, -4.5, -1.0), (-4.85, -3.0), W_, ["room", "seating"], pin=(-5.1, -3.0)),
    reg("fresh_food", "Fresh food (onigiri, bento)", [(X0, -1.0), (-4.5, -1.0), (-4.5, -2.3), (gA, -2.3), (gA, Y1), (X0, Y1)],
        (-4.55, 1.8), N, ["room", "chilled"], pin=(-4.6, 1.8)),
    reg("snack_aisle", "Snack and bread aisle", rect(gA, -2.3, gB, 3.1), (-2.35, 0.4), N, ["room", "aisle"]),
    reg("noodle_aisle", "Noodle and household aisle", rect(gB, -2.3, gC, 3.1), (-0.15, 0.4), N, ["room", "aisle"]),
    reg("drinks", "Drink coolers", [(gA, 3.1), (gC, 3.1), (gC, CNT_Y[1]), (CNT_X[1], CNT_Y[1]), (CNT_X[1], Y1), (gA, Y1)],
        (1.0, 4.0), N, ["room", "chilled"], pin=(1.0, 4.0)),
    reg("restroom", "Restroom", rect(X0, YW, XRR, YM), (-4.55, 5.75), E, ["room", "bathroom"]),
    reg("backroom", "Backroom", [(X0, YM + 0.1), (XWALK[1] + 0.1, YM + 0.1), (XWALK[1] + 0.1, YW), (X1, YW), (X1, YB), (X0, YB)],
        (2.4, 7.4), W_, ["room", "staff", "storage"], pin=(2.0, 7.45)),
  ]
  pins = {r["id"]: r.pop("_pin") for r in regions}

  def conn(a, c, p, type_="open", **kw):
    return dict(**{"from": a, "to": c}, type=type_, point=[round(p[0], 3), round(p[1], 3)], traversable=True, **kw)

  connections = [
    conn("parking", "storefront", (2.9, -7.0)),
    conn("storefront", "entrance", (2.9, Y0 - 0.08), "door", note="Automatic sliding doors, always open in the sim (1.8 m)."),
    conn("entrance", "register", (2.6, -3.0)),
    conn("entrance", "magazines", (gC, -3.8)),
    conn("entrance", "coffee_atm", (CNT_X[0], -3.8)),
    conn("magazines", "eat_in", (-4.5, -3.0)),
    conn("magazines", "snack_aisle", (-2.35, -2.3)),
    conn("magazines", "noodle_aisle", (-0.15, -2.3)),
    conn("magazines", "fresh_food", (-4.2, -2.3)),
    conn("magazines", "register", (gC, -2.65)),
    conn("eat_in", "fresh_food", (-5.0, -1.0)),
    conn("register", "noodle_aisle", (gC, 0.5)),
    conn("register", "drinks", (2.6, CNT_Y[1])),
    conn("snack_aisle", "drinks", (-2.35, 3.1)),
    conn("noodle_aisle", "drinks", (-0.15, 3.1)),
    conn("snack_aisle", "fresh_food", (gA, 3.3)),
    conn("fresh_food", "drinks", (gA, 4.0)),
    conn("drinks", "staff_counter", (CNT_X[1], 3.4)),
    conn("fresh_food", "restroom", ((RR_DOOR[0] + RR_DOOR[1]) / 2, Y1 + 0.05), "door"),
    conn("staff_counter", "backroom", ((BR_DOOR[0] + BR_DOOR[1]) / 2, Y1 + 0.05), "door"),
  ]
  regions_doc = {
    "format": "robot-playground/regions@1",
    "scene": SID,
    "frame": "world",
    "units": "meters",
    "source": "Typical Japanese konbini plan (entrance corner, register by the door, walk-in drink cooler at the back, "
              "chilled cases on the side wall, magazine rack at the front window); see attribution/conbini.md",
    "floors": [{"id": "f1", "label": "Store", "z": 0.0}],
    "regions": regions,
    "connections": connections,
  }
  write_atomic(out / "regions.json", json.dumps(regions_doc, indent=2))
  labels = {
    "format": "robot-playground/labels@1",
    "scene": SID,
    "source": "Operator name pins: one point (roughly the middle of the room) and a name per room, placed on the robot's map. "
              "Room extents and doorways are worked out from the SLAM map at run time (src/agent/roomMap.ts).",
    "floor_labels": {"f1": "Store"},
    "floors": {"f1": [{"id": r["id"], "label": r["label"], "point": [round(pins[r["id"]][0], 2), round(pins[r["id"]][1], 2)],
                       "tags": r["tags"]} for r in regions]},
  }
  write_atomic(out / "labels.json", json.dumps(labels, indent=1))

  # =========================================================================================
  # scene.json (lighting: fluorescent store, no sun, sky behind the glass)
  # =========================================================================================
  lights = []
  for x in (-3.4, -0.2, 2.9):
    for y in (-2.6, 2.0):
      lights.append({"type": "point", "pos": [x, y, 2.7], "color": "#f6f9ff", "intensity": 7, "distance": 8})
  lights.append({"type": "point", "pos": [0.0, 7.6, 2.6], "color": "#fff4e6", "intensity": 5, "distance": 7})
  lights.append({"type": "point", "pos": [-4.4, 5.8, 2.5], "color": "#fff4e6", "intensity": 2.5, "distance": 3})
  scene = {
    "id": SID,
    "mjcf": "scene.xml",
    "assets": [],
    "regions": "regions.json",
    "spawn": {"g1": {"pos": [2.9, -3.5, 0], "yaw": round(N, 4)}, "go2": {"pos": [2.9, -3.5, 0], "yaw": round(N, 4)}},
    "camera": {"distance": 4.5, "height": 4.2},
    "sun": False,
    "sky": True,
    "exposure": 0.95,
    "ambient": 0.9,
    "lights": lights,
    "props": b.props,
    "decor": [],
  }
  write_atomic(out / "scene.json", json.dumps(scene, indent=1))
  size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
  ncol = sum(1 for g in b.geoms if 'contype="0"' not in g)
  print(f"conbini: {len(b.geoms)} geoms ({ncol} colliding), {len(b.props)} props, goods {stats['tris']} tris "
        f"{stats['bytes'] / 1e6:.1f} MB bin, scene dir {size / 1e6:.1f} MB, {len(regions)} regions, {len(issues)} lint issues")


if __name__ == "__main__":
  build_conbini()
