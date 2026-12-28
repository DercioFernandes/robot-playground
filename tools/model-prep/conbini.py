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
import scene_lib
from scene_lib import OUT, PropLibrary, SceneBuilder, lint_overlaps

_atomic = scene_lib.write_atomic


def write_atomic(path: Path, text: str) -> None:
  """scene_lib.write_atomic, but if the rename is refused (on Windows a running dev server can keep a
  read handle open on the target, which blocks os.replace) overwrite the file in place instead."""
  try:
    _atomic(path, text)
  except PermissionError:
    path.write_text(text, encoding="utf-8")
    path.with_name(path.name + ".tmp").unlink(missing_ok=True)


scene_lib.write_atomic = write_atomic  # SceneBuilder.write looks the name up in scene_lib

PI = math.pi
E, N, W_, S = 0.0, PI / 2, PI, -PI / 2

SID = "conbini"
H = 2.8  # wall height
HC = 2.7  # suspended ceiling (roof_* cutaway geoms: hidden from above, seen by the robot's eye camera)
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
  "asphalt": "0.36 0.36 0.38 1",
  "concrete": "0.8 0.8 0.78 1",
  "concrete_block": "0.72 0.72 0.7 1",
  # walls: smooth untextured white panels (unknown prefix -> plain material; a konbini is spotless white)
  "facade": "0.95 0.95 0.93 1",
  "facade_dark": "0.32 0.34 0.36 1",
  "facade_bldg_a": "0.86 0.82 0.74 1",
  "facade_bldg_b": "0.7 0.72 0.74 1",
  "facade_bldg_c": "0.92 0.9 0.86 1",
  "facade_bldg_d": "0.62 0.52 0.46 1",
  "bldg_window": "0.28 0.34 0.4 1",
  "panel_white": "0.95 0.95 0.94 1",
  "panel_back": "0.9 0.9 0.89 1",
  "panel_ceiling": "0.96 0.96 0.96 1",
  "tile_wall": "0.95 0.96 0.97 1",
  # fixtures: plain powder-coat / laminate colours (no worn texture)
  "fixture_white": "0.95 0.95 0.95 1",
  "fixture_grey": "0.74 0.76 0.78 1",
  "fixture_dark": "0.2 0.21 0.23 1",
  "fixture_teal": "0.08 0.46 0.45 1",
  "brushed_metal": "0.9 0.9 0.9 1",
  "stainless_dark": "0.55 0.56 0.58 1",
  "metal_alu": "0.78 0.8 0.82 1",
  "metal_black": "0.08 0.08 0.09 1",
  "marble_counter": "0.97 0.97 0.96 1",
  "light_oak": "1 1 1 1",
  "wood_dark": "0.55 0.42 0.32 1",
  "plastic_white": "0.96 0.96 0.96 1",
  "plastic_black": "0.1 0.1 0.11 1",
  "plastic_mustard": "0.94 0.7 0.17 1",
  "plastic_teal": "0.1 0.5 0.5 1",
  "plastic_yellow": "0.95 0.8 0.15 1",
  "plastic_red": "0.78 0.12 0.12 1",
  "plastic_blue": "0.16 0.36 0.7 1",
  "leather_black": "0.15 0.15 0.16 1",
  "rubber_black": "0.12 0.12 0.12 1",
  "porcelain": "1 1 1 1",
  "broth": "0.62 0.42 0.2 1",
  "cork": "0.72 0.56 0.38 1",
  "car_white": "0.93 0.93 0.92 1",
  "car_blue": "0.16 0.22 0.36 1",
  "hedge": "0.85 0.95 0.85 1",
  # glass / emissive
  "glass_store": "0.82 0.9 0.95 0.18",
  "glass_cooler": "0.85 0.92 0.95 0.16",
  "glass_case": "0.9 0.95 0.97 0.15",
  "glass_car": "0.15 0.2 0.25 0.75",
  "glass_frosted_wc": "0.95 0.96 0.97 0.7",
  "mirror_wc": "0.95 0.95 0.95 1",
  "light_panel": "1 0.99 0.96 1",
  "light_cool": "0.92 0.97 1 1",
  "light_screen": "0.3 0.55 0.85 1",
  "light_warm": "1 0.75 0.4 1",
  "light_vend": "0.85 0.9 0.95 1",
  "line_white": "0.95 0.95 0.93 1",
  "line_yellow": "0.95 0.78 0.2 1",
  "collider": "0 0 0 0.002",
}


class Goods:
  """Collects procedural glTF meshes, grouped in nodes (one per zone) x material."""

  def __init__(self, atlas: CA.Atlases, signs: dict, seed=3, signs_b: dict | None = None):
    self.A = atlas
    self.signs = signs
    self.signs_b = signs_b or {}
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
    """Emissive sign face (front = -v) using a row of the sign texture (page B: exact-aspect signs)."""
    if key in self.signs_b:
      m, r = self.m(node, "signs_b"), self.signs_b[key]
    else:
      m, r = self.m(node, "signs"), self.signs[key]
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
  signs_uv = CA.build_signs(gdir / "signs.jpg")
  G = Goods(atlas, signs_uv, signs_b=CA.build_signs_b(gdir / "signs_b.jpg"))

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

  def wall(lo, hi, mat="panel_white", name="f1_wall", lint=True):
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
  vbox("f1_floor", (XWALK[0], YW, 0.0), (XWALK[1], YM, 0.006), "fixture_grey")  # walk-in floor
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
  # road beyond the lot (centre line; kerbs and sidewalks are in the outside block below)
  vbox("road_kerb", (-30, -14.2, 0.0), (30, -14.0, 0.12), "concrete")
  vbox("road_line", (-30, -17.6, 0.0), (30, -17.45, 0.004), "line_yellow")

  # =========================================================================================
  # Walls
  # =========================================================================================
  # left exterior wall (x = -6): eat-in window y [-5, -1.2]
  wall((X0 - T, -1.2, 0.0), (X0 - 0.03, YB + T, H), "facade")
  vbox("f1_wall_in", (X0 - 0.03, -1.2, 0.0), (X0, YB, H), "panel_white", group=0)
  # right exterior wall
  wall((X1 + 0.03, Y0 - T, 0.0), (X1 + T, YB + T, H), "facade")
  vbox("f1_wall_in", (X1, Y0, 0.0), (X1 + 0.03, YB, H), "panel_white", group=0)
  # rear exterior wall
  wall((X0 - T, YB + 0.03, 0.0), (X1 + T, YB + T, H), "facade")
  vbox("f1_wall_in", (X0, YB, 0.0), (X1, YB + 0.03, H), "panel_back", group=0)
  # back wall of the sales floor (y = 5 .. 5.1) with restroom door, cooler run, backroom door
  for a0, a1 in ((X0, RR_DOOR[0]), (RR_DOOR[1], COOLER[0]), (COOLER[1], BR_DOOR[0]), (BR_DOOR[1], X1)):
    wall((a0, Y1, 0.0), (a1, YW, H))
  for a0, a1 in (RR_DOOR, BR_DOOR):
    vbox("f1_wall", (a0, Y1, 2.1), (a1, YW, H), "panel_white", group=0)
  vbox("f1_wall", (COOLER[0], Y1, 2.4), (COOLER[1], YW, H), "fixture_teal", group=0)
  collider((COOLER[0], Y1 - 0.02, 0.0), (COOLER[1], YW, 2.4))  # glass doors (closed)
  # restroom / walk-in rear wall, walk-in side walls, restroom-walk-in wall
  wall((X0, YM, 0.0), (XWALK[1] + 0.1, YM + 0.1, H), "panel_back")
  wall((XRR, YW, 0.0), (XWALK[0], YM, H), "panel_back")
  wall((XWALK[1], YW, 0.0), (XWALK[1] + 0.1, YM, H), "panel_back")
  # walk-in insulated door to the backroom (visual, closed)
  vbox("walkin_panel", (XWALK[0], YM + 0.1, 0.0), (XWALK[1] + 0.1, YM + 0.11, 2.6), "fixture_white", group=0)
  for xs in [XWALK[0] + 1.2 * k for k in range(1, 7)]:
    if not (0.1 < xs < 1.2):
      vbox("walkin_seam", (xs - 0.006, YM + 0.11, 0.0), (xs + 0.006, YM + 0.115, 2.6), "fixture_grey")
  vbox("walkin_door", (0.2, YM + 0.11, 0.0), (1.1, YM + 0.15, 2.0), "fixture_white")
  for lo, hi in (((0.12, YM + 0.11, 0.0), (0.2, YM + 0.16, 2.08)), ((1.1, YM + 0.11, 0.0), (1.18, YM + 0.16, 2.08)),
                 ((0.12, YM + 0.11, 2.0), (1.18, YM + 0.16, 2.08))):
    vbox("walkin_frame", lo, hi, "metal_alu")
  vbox("walkin_display", (1.3, YM + 0.11, 1.55), (1.5, YM + 0.125, 1.65), "fixture_dark")
  vbox("walkin_door", (0.95, YM + 0.15, 0.95), (1.0, YM + 0.21, 1.15), "brushed_metal")
  G.sign("signs_int", "temp_display", Frame((0, YM + 0.126, 0), (0, -1)), -1.49, -1.31, 1.56, 1.64)
  # front: aluminium storefront, glass, automatic doors (open), fascia
  wall((X0 - T, Y0 - T, 0.0), (DOOR_X[0], Y0 - 0.02, H), "collider", name="f1_glass")
  wall((DOOR_X[1], Y0 - T, 0.0), (X1 + T, Y0 - 0.02, H), "collider", name="f1_glass")
  vbox("roof_front_head", (X0 - T, Y0 - T, 2.45), (X1 + T, Y0, H), "facade", group=0)  # roof_: hidden in cut views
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
  vbox("roof_front_head", (X0 - T, Y0, 2.42), (X0, -1.2, H), "facade", group=0)
  vbox("front_base", (X0 - 0.1, Y0, 0.0), (X0 - 0.02, -1.2, 0.08), "metal_alu")
  for ym in (-3.1, -1.25):
    vbox("mullion", (X0 - 0.1, ym - 0.035, 0.0), (X0 - 0.02, ym + 0.035, 2.42), "metal_alu")
  vbox("transom", (X0 - 0.1, Y0, 2.38), (X0 - 0.02, -1.2, 2.45), "metal_alu")
  # exterior fascia band: dark plinth + emissive brand sign (front and left side)
  vbox("fascia", (X0 - T - 0.02, Y0 - T - 0.08, 2.45), (X1 + T + 0.02, Y0 - T, 3.3), "facade_dark", group=0)
  fz = Frame((0, Y0 - T - 0.081, 0), (0, 1))
  G.sign("signs_ext", "fascia", fz, -4.2, 4.2, 2.52, 3.24)
  G.sign("signs_ext", "hours_side", fz, -6.05, -4.35, 2.62, 2.84)
  G.sign("signs_ext", "hours_side", fz, 4.35, 6.05, 2.62, 2.84)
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
    vbox("gondola_base", (xl + 0.02, ya, 0.0), (xr - 0.02, yb, 0.1), "fixture_grey", group=0)
    vbox("gondola_back", (gx - 0.03, ya, 0.1), (gx + 0.03, yb, 1.45), "fixture_white", group=0)
    vbox("gondola_cap", (gx - 0.05, ya - 0.3, 1.43), (gx + 0.05, yb + 0.3, 1.47), "fixture_teal", group=0)
    # category toppers on both ends of the cap
    tf, tb = {GONDOLAS[0]: ("top_snack", "top_bread"), GONDOLAS[1]: ("top_noodle", "top_snack"),
              GONDOLAS[2]: ("top_daily", "top_noodle")}[gx]
    vbox("gondola_topper", (gx - 0.42, ya - 0.28, 1.47), (gx + 0.42, ya - 0.265, 1.69), "fixture_white", group=0)
    G.sign("signs_int", tf, Frame((0, ya - 0.281, 0), (0, 1)), gx - 0.41, gx + 0.41, 1.475, 1.685)
    vbox("gondola_topper", (gx - 0.42, yb + 0.265, 1.47), (gx + 0.42, yb + 0.28, 1.69), "fixture_white", group=0)
    G.sign("signs_int", tb, Frame((0, yb + 0.281, 0), (0, -1)), -(gx + 0.41), -(gx - 0.41), 1.475, 1.685)
    for side, (x0s, x1s) in ((-1, (xl, gx - 0.03)), (1, (gx + 0.03, xr))):
      for z in SHELF_Z[1:]:
        vbox("gondola_shelf", (x0s, ya, z - 0.02), (x1s, yb, z), "fixture_white", group=0)
      # uprights at the ends
      for yy in (ya, yb - 0.03):
        vbox("gondola_post", (x0s, yy, 0.1), (x1s, yy + 0.03, 1.45), "fixture_white", group=0)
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
      vbox("gondola_end", (xl + 0.02, y0e, 0.0), (xr - 0.02, y1e, 0.1), "fixture_grey", group=0)
      ypanel = (y1e - 0.03, y1e) if end == "front" else (y0e, y0e + 0.03)
      vbox("gondola_end", (xl, ypanel[0], 0.1), (xr, ypanel[1], 1.45), "fixture_white", group=0)
      for z in SHELF_Z[1:]:
        vbox("gondola_end", (xl, y0e, z - 0.02), (xr, y1e, z), "fixture_white", group=0)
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
  vbox("cooler_frame", (COOLER[0] - 0.05, Y1 - 0.06, 0.0), (COOLER[1] + 0.05, Y1 + 0.02, 0.12), "fixture_dark", group=0)
  vbox("cooler_frame", (COOLER[0] - 0.05, Y1 - 0.06, 2.05), (COOLER[1] + 0.05, Y1 + 0.02, 2.4), "fixture_white", group=0)
  for i in range(ndoor + 1):
    xm = COOLER[0] + i * dw
    vbox("cooler_mullion", (xm - 0.03, Y1 - 0.06, 0.12), (xm + 0.03, Y1 + 0.02, 2.05), "fixture_dark", group=0)
    if 0 < i < ndoor:  # LED strip on the inside of each mullion
      vbox("cooler_led", (xm - 0.012, Y1 + 0.02, 0.15), (xm + 0.012, Y1 + 0.03, 2.0), "light_cool")
  for i in range(ndoor):
    a0 = COOLER[0] + i * dw + 0.03
    vbox("cooler_glass", (a0, Y1 - 0.045, 0.12), (a0 + dw - 0.06, Y1 - 0.035, 2.05), "glass_cooler")
    hx = a0 + (dw - 0.1 if i % 2 == 0 else 0.04)  # handles alternate (pairs open outward)
    vbox("cooler_handle", (hx, Y1 - 0.09, 0.8), (hx + 0.025, Y1 - 0.06, 1.6), "metal_alu")
  G.sign("signs_int", "drinks_hdr", Frame((0, Y1 - 0.065, 0), (0, 1)), COOLER[0] + 0.3, COOLER[1] - 0.3, 2.1, 2.36)
  # walk-in interior: back + side lining, shelves, goods
  vbox("walkin_lining", (XWALK[0], YM - 0.02, 0.0), (XWALK[1], YM, H), "brushed_metal", group=0)
  vbox("walkin_ceiling", (XWALK[0], YW - 0.098, 2.4), (XWALK[1], YM, 2.42), "fixture_white", group=0)
  collider((XWALK[0], YW, 0.0), (XWALK[1], YM, 2.4))
  CZ = [0.14, 0.47, 0.8, 1.13, 1.46, 1.79]
  for z in CZ:
    vbox("walkin_shelf", (COOLER[0], YW, z - 0.02), (COOLER[1], YW + 0.9, z), "fixture_grey", group=0)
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
    vbox("case_base", (xb, ya, 0.0), (xf, yb, 0.55), "fixture_white", group=0)
    vbox("case_kick", (xf - 0.02, ya, 0.0), (xf + 0.005, yb, 0.12), "fixture_dark", group=0)
    vbox("case_back", (xb, ya + 0.04, 0.55), (xb + 0.06, yb - 0.04, 1.86), "brushed_metal", group=0)  # between sides, under canopy
    vbox("case_canopy", (xb, ya, 1.86), (xb + 0.62, yb, 2.08), "fixture_white", group=0)
    vbox("case_light", (xb + 0.3, ya + 0.05, 1.845), (xb + 0.58, yb - 0.05, 1.86), "light_panel")
    for yy in (ya, yb - 0.04):
      vbox("case_side", (xb, yy, 0.0), (xf, yy + 0.04, 0.6), "fixture_white", group=0)
      # glass inset a few mm so it shares no face with the neighbouring case's glass, the back or the canopy
      vbox("case_side", (xb + 0.063, yy + 0.006, 0.603), (xb + 0.614, yy + 0.034, 2.077), "glass_case")
    vbox("case_deck", (xb + 0.06, ya + 0.04, 0.53), (xf - 0.03, yb - 0.04, 0.556), "brushed_metal", group=0)  # 6 mm proud of the base top
    vbox("case_curtain", (xf - 0.1, ya + 0.04, 0.55), (xf - 0.02, yb - 0.04, 0.6), "fixture_dark", group=0)
    shelves = [(0.92, 0.5), (1.24, 0.45), (1.55, 0.4)]
    for z, dep in shelves:
      vbox("case_shelf", (xb + 0.06, ya + 0.04, z - 0.02), (xb + 0.06 + dep, yb - 0.04, z), "brushed_metal", group=0)
    G.sign("signs_int", "chilled_hdr", Frame((xb + 0.621, 0, 0), (-1, 0)), ya + 0.05, yb - 0.05, 1.9, 2.04)
    # goods: customer at +x looking -x: v = (-1, 0), u = (0, 1)
    L = yb - ya - 0.08
    fdeck = Frame((xf - 0.1, ya + 0.04, 0), (-1, 0))
    deck_kind = {"sandwich": ("bread", ["bread"]), "onigiri": ("bento", ["bento"]), "bento": ("bento", ["bento"])}[kind]
    G.shelf("goods_chilled", fdeck, L, 0.6, 0.556, deck_kind[0], deck_kind[1], facings=(2, 3), gap=0.01)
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
  vbox("freezer", (fx0 + 0.04, fy0, 0.0), (fx1 - 0.04, Y1, 0.12), "fixture_dark", group=0)
  vbox("freezer", (fx0, fy0, 2.0), (fx1, Y1, 2.3), "fixture_white", group=0)
  for xx in (fx0, (fx0 + fx1) / 2 - 0.03, fx1 - 0.06):
    vbox("freezer", (xx, fy0, 0.12), (xx + 0.06, fy0 + 0.08, 2.0), "fixture_white", group=0)
  for xx in (fx0, fx1 - 0.04):
    vbox("freezer", (xx, fy0, 0.0), (xx + 0.04, Y1, 2.3), "fixture_white", group=0)
  vbox("freezer_glass", (fx0 + 0.06, fy0 + 0.02, 0.12), (fx1 - 0.06, fy0 + 0.03, 2.0), "glass_cooler")
  vbox("freezer_in", (fx0 + 0.04, Y1 - 0.04, 0.12), (fx1 - 0.04, Y1, 2.0), "brushed_metal", group=0)
  G.sign("signs_int", "frozen_hdr", Frame((0, fy0 - 0.001, 0), (0, 1)), fx0 + 0.05, fx1 - 0.05, 2.04, 2.26)
  frozen_rows = [("box", ["box", "bento"]), ("dessert", ["dessert"]), ("cup", ["dessert"]), ("box", ["box"])]
  for z, (fk, fg) in zip((0.14, 0.6, 1.06, 1.52), frozen_rows):
    vbox("freezer_shelf", (fx0 + 0.04, fy0 + 0.1, z - 0.02), (fx1 - 0.04, Y1 - 0.04, z), "fixture_white", group=0)
    ff = Frame((fx0 + 0.06, fy0 + 0.12, 0), (0, 1))  # customer at -y looking +y; u = +x
    G.shelf("goods_chilled", ff, fx1 - fx0 - 0.12, 0.5, z, fk, fg, facings=(2, 3), stack=2 if fk == "dessert" else 1)
    G.price_strip("goods_chilled", ff, fx1 - fx0 - 0.12, z)
  for xx in (fx0 + 0.06, (fx0 + fx1) / 2 - 0.01, fx1 - 0.07):  # LED strips on the mullions, door handles
    vbox("freezer_led", (xx, fy0 + 0.08, 0.16), (xx + 0.012, fy0 + 0.09, 1.96), "light_cool")
  for xx in ((fx0 + fx1) / 2 - 0.1, (fx0 + fx1) / 2 + 0.075):
    vbox("freezer_handle", (xx, fy0 - 0.03, 0.8), (xx + 0.025, fy0 + 0.0, 1.5), "metal_alu")
  collider((fx0, fy0, 0.0), (fx1, Y1, 2.3), label="frozen case")

  # =========================================================================================
  # Magazine rack along the front window (faces +y)
  # =========================================================================================
  mx0, mx1, my0, my1 = -4.5, 1.3, Y0 + 0.02, Y0 + 0.45
  mi0, mi1 = mx0 + 0.03, mx1 - 0.03  # inside the end panels
  vbox("mag_base", (mi0, my0, 0.0), (mi1, my1, 0.08), "fixture_dark", group=0)
  vbox("mag_body", (mi0, my0, 0.08), (mi1, my0 + 0.2, 0.72), "fixture_white", group=0)
  vbox("mag_body", (mi0, my0, 0.74), (mi1, my0 + 0.09, 1.05), "fixture_white", group=0)  # upper back panel (header on top)
  vbox("mag_body", (mi0, my0 + 0.2, 0.08), (mi1, my1, 0.42), "fixture_white", group=0)
  vbox("mag_step", (mi0, my0 + 0.2, 0.42), (mi1, my1, 0.44), "fixture_grey", group=0)
  vbox("mag_step", (mi0, my0, 0.72), (mi1, my0 + 0.2, 0.74), "fixture_grey", group=0)
  vbox("mag_rail", (mi0, my1 - 0.03, 0.443), (mi1, my1 - 0.015, 0.52), "glass_case")
  vbox("mag_rail", (mi0, my0 + 0.17, 0.743), (mi1, my0 + 0.185, 0.82), "glass_case")
  for xx in (mx0, mx1 - 0.03):
    vbox("mag_side", (xx, my0, 0.0), (xx + 0.03, my1, 1.05), "fixture_white", group=0)
  fmag_low = Frame((mx1, my1 - 0.06, 0), (0, -1))  # customer at +y looking -y; u = (-1, 0)
  G.shelf("goods_mag", fmag_low, mx1 - mx0, 0.05, 0.44, "magazine", ["magazine"], facings=(1, 2), gap=0.015)
  fmag_hi = Frame((mx1, my0 + 0.15, 0), (0, -1))
  G.shelf("goods_mag", fmag_hi, mx1 - mx0, 0.05, 0.74, "magazine", ["magazine"], facings=(1, 2), gap=0.015)
  # manga spines in the base (front face of the lower body)
  fbook = Frame((mx1, my1 + 0.011, 0), (0, -1))
  G.shelf("goods_mag", fbook, mx1 - mx0, 0.001, 0.1, "book", ["magazine", "snack"], facings=(4, 9), gap=0.002, fill=1.0)
  vbox("mag_header", (-1.65, my0 + 0.08, 1.05), (0.65, my0 + 0.1, 1.22), "fixture_white", group=0)
  G.sign("signs_int", "magazine", Frame((0, my0 + 0.101, 0), (0, -1)), -0.6, 1.6, 1.065, 1.205)
  collider((mx0, my0, 0.0), (mx1, my1, 1.05), label="magazine rack")

  # =========================================================================================
  # Eat-in counter at the side window, 3 stools
  # =========================================================================================
  ey0, ey1 = -4.7, -1.6
  vbox("eatin_top", (X0 + 0.0, ey0, 0.89), (X0 + 0.5, ey1, 0.93), "light_oak", group=0)
  vbox("eatin_panel", (X0 + 0.0, ey0, 0.0), (X0 + 0.08, ey1, 0.89), "fixture_white", group=0)
  for yy in (ey0 + 0.05, (ey0 + ey1) / 2, ey1 - 0.08):
    vbox("eatin_bracket", (X0 + 0.08, yy, 0.6), (X0 + 0.45, yy + 0.03, 0.89), "metal_alu", group=0)
  collider((X0, ey0, 0.0), (X0 + 0.5, ey1, 0.93), label="eat-in counter")
  for yy in (-4.15, -3.15, -2.15):  # modern chrome pedestal stools, black round seat (seat 0.66 m)
    sx = X0 + 0.82
    b.cyl("stool_base", (sx, yy, 0.012), 0.2, 0.012, "metal_alu", collide=False, group=2)
    b.cyl("stool_pole", (sx, yy, 0.33), 0.028, 0.31, "metal_alu", collide=False, group=2)
    b.cyl("stool_ring", (sx, yy, 0.28), 0.14, 0.008, "metal_alu", collide=False, group=2)
    b.cyl("stool_seat", (sx, yy, 0.645), 0.18, 0.02, "fixture_dark", collide=False, group=2)
    b.cyl("stool_seat", (sx, yy, 0.67), 0.175, 0.008, "leather_black", collide=False, group=2)
    collider((sx - 0.18, yy - 0.18, 0.0), (sx + 0.18, yy + 0.18, 0.68), label="eat-in stool")
  # napkin holder + small sign on the counter
  G.color_box("goods_counter", "napkin", (235, 235, 235), (X0 + 0.15, -3.7, 0.93), (X0 + 0.25, -3.58, 1.02))
  G.color_box("goods_counter", "steel", (180, 182, 186), (X0 + 0.15, -2.7, 0.93), (X0 + 0.23, -2.62, 1.0))

  # =========================================================================================
  # Register counter (right wall), back counter with tobacco wall, coffee station
  # =========================================================================================
  cx0, cx1 = CNT_X
  cy0, cy1 = CNT_Y
  vbox("counter_kick", (cx0 + 0.04, cy0, 0.0), (cx1, cy1, 0.1), "fixture_dark", group=0)
  vbox("counter_body", (cx0 + 0.02, cy0, 0.1), (cx1, cy1, 0.92), "fixture_white", group=0)
  vbox("counter_band", (cx0, cy0, 0.62), (cx0 + 0.02, cy1, 0.74), "fixture_teal", group=0)
  vbox("counter_band", (cx0, cy0, 0.74), (cx0 + 0.02, cy1, 0.76), "plastic_mustard", group=0)
  vbox("counter_top", (cx0 - 0.04, cy0, 0.92), (cx1 + 0.02, cy1, 0.95), "marble_counter", group=0)
  collider((cx0, cy0, 0.0), (cx1, cy1, 0.95), label="register counter")
  # back counter + tobacco wall + register sign
  vbox("backcounter", (BACKCNT_X[0], cy0, 0.0), (X1, cy1, 0.9), "fixture_grey", group=0)
  vbox("backcounter_top", (BACKCNT_X[0] - 0.02, cy0, 0.9), (X1, cy1, 0.93), "marble_counter", group=0)
  vbox("tobacco_case", (X1 - 0.3, cy0 + 0.3, 1.1), (X1, cy1 - 0.3, 2.25), "fixture_grey", group=0)
  ftob = Frame((X1 - 0.301, cy1 - 0.3, 0), (1, 0))  # faces -x, u = (0, -1)
  for k in range(4):
    zz = 1.15 + k * 0.27
    L = (cy1 - 0.3) - (cy0 + 0.3)
    nseg = 6
    for s in range(nseg):
      G.tex_quad("goods_counter", "cigs", ftob, s * L / nseg, (s + 1) * L / nseg, zz, zz + 0.25)
  collider((BACKCNT_X[0], cy0, 0.0), (X1, cy1, 2.25), label="back counter")
  G.sign("signs_int", "register_hdr", Frame((X1 - 0.302, cy1 - 0.3, 0), (1, 0)), 0.2, 3.4, 2.28, 2.55)
  vbox("register_sign_back", (X1 - 0.3, cy0 + 0.3, 2.25), (X1, cy1 - 0.3, 2.58), "fixture_teal", group=0)

  def pos_terminal(yc):
    # base, staff touch screen (tilted box), customer display facing the customer, scanner
    vbox("pos", (4.2, yc - 0.2, 0.95), (4.55, yc + 0.2, 1.05), "plastic_black", group=0)
    vbox("pos", (4.4, yc - 0.03, 1.05), (4.44, yc + 0.03, 1.25), "plastic_black", group=0)
    b.box("pos", (4.47, yc, 1.32), (0.012, 0.19, 0.13), "plastic_black", euler=(0, -0.35, 0), collide=False, group=2)
    b.box("pos_screen", (4.483, yc, 1.32), (0.004, 0.17, 0.11), "light_screen", euler=(0, -0.35, 0), collide=False, group=2)
    vbox("pos", (4.08, yc - 0.13, 0.95), (4.12, yc + 0.13, 1.17), "plastic_black", group=0)
    G.sign("signs_int", "screen_pos2", Frame((4.079, yc + 0.11, 0), (1, 0)), 0.0, 0.22, 0.99, 1.14)
    vbox("pos_scanner", (4.12, yc + 0.2, 0.95), (4.3, yc + 0.32, 0.99), "plastic_black", group=0)
    vbox("pos_card", (3.99, yc - 0.3, 0.95), (4.09, yc - 0.22, 1.06), "plastic_black", group=0)

  pos_terminal(-0.95)
  pos_terminal(0.75)
  # hot snack warmer (glass case on the counter, near the front end)
  hy0, hy1 = -2.25, -1.5
  vbox("hotcase", (4.0, hy0, 0.95), (4.6, hy1, 1.0), "fixture_dark", group=0)
  vbox("hotcase", (4.0, hy0, 1.42), (4.6, hy1, 1.47), "fixture_dark", group=0)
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
  # stainless well: base to 1.06, broth surface at 1.1 inside a rim up to 1.15, items poke out of the broth
  vbox("oden", (4.05, oy0, 0.95), (4.55, oy1, 1.06), "brushed_metal", group=0)
  vbox("oden_broth", (4.08, oy0 + 0.03, 1.06), (4.52, oy1 - 0.03, 1.1), "broth", group=0)
  for lo, hi in (((4.05, oy0, 1.06), (4.08, oy1, 1.15)), ((4.52, oy0, 1.06), (4.55, oy1, 1.15)),
                 ((4.08, oy0, 1.06), (4.52, oy0 + 0.03, 1.15)), ((4.08, oy1 - 0.03, 1.06), (4.52, oy1, 1.15))):
    vbox("oden_rim", lo, hi, "brushed_metal", group=0)
  for yy in (oy0 + (oy1 - oy0) / 3, oy0 + 2 * (oy1 - oy0) / 3):
    vbox("oden_div", (4.08, yy - 0.005, 1.06), (4.52, yy + 0.005, 1.13), "brushed_metal", group=0)
  vbox("oden_div", (4.295, oy0 + 0.03, 1.06), (4.305, oy1 - 0.03, 1.13), "brushed_metal", group=0)
  # oden items per compartment: daikon (pale discs), eggs, konnyaku (grey), chikuwa / fish cakes (brown)
  oden_items = [("daikon", (238, 226, 190)), ("egg", (236, 214, 160)), ("konnyaku", (110, 104, 100)),
                ("chikuwa", (196, 140, 80)), ("ganmo", (170, 110, 60)), ("kombu", (50, 60, 40))]
  cw = (oy1 - oy0 - 0.06) / 3
  rng_o = random.Random(11)
  for ci in range(6):
    xa = 4.09 if ci < 3 else 4.31
    ya0 = oy0 + 0.03 + (ci % 3) * cw
    name, rgb = oden_items[ci]
    for k in range(4):
      ux = xa + 0.02 + (k % 2) * 0.09 + rng_o.uniform(-0.01, 0.01)
      uy = ya0 + 0.02 + (k // 2) * (cw / 2) + rng_o.uniform(-0.005, 0.005)
      G.color_box("goods_counter", "oden_" + name, rgb, (ux, uy, 1.09), (ux + 0.06, uy + min(0.06, cw / 2 - 0.02), 1.12))
  b.box("oden_lid", (4.5, (oy0 + oy1) / 2, 1.24), (0.01, 0.32, 0.1), "glass_case", euler=(0, -0.2, 0), collide=False, group=2)
  vbox("oden_signboard", (4.56, oy0 + 0.05, 1.15), (4.575, oy1 - 0.05, 1.33), "fixture_white", group=0)
  G.sign("signs_int", "oden_sign", Frame((4.559, 0, 0), (1, 0)), -(oy1 - 0.06), -(oy0 + 0.06), 1.17, 1.31)
  # coin trays at the registers, price card on the hot case, queue markers on the floor
  for yc in (-0.95, 0.75):
    vbox("coin_tray", (3.97, yc - 0.18, 0.95), (4.13, yc - 0.04, 0.965), "fixture_teal", group=0)
    for dy in (-0.25, 0.25):
      vbox("queue_mark", (3.2, yc + dy - 0.15, 0.006), (3.28, yc + dy + 0.15, 0.008), "line_yellow")
  hyc = (hy0 + hy1) / 2
  vbox("hot_card", (4.0, hyc - 0.25, 1.47), (4.012, hyc + 0.25, 1.6), "fixture_white", group=0)
  G.sign("signs_int", "price_hot", Frame((3.999, 0, 0), (1, 0)), -hyc - 0.245, -hyc + 0.245, 1.474, 1.596)
  # nikuman steamer (glass box with buns)
  sy0, sy1 = 1.15, 1.7
  vbox("steamer", (4.05, sy0, 0.95), (4.5, sy1, 1.0), "plastic_white", group=0)
  vbox("steamer", (4.05, sy0, 1.38), (4.5, sy1, 1.42), "plastic_white", group=0)
  vbox("steamer_glass", (4.05, sy0, 1.003), (4.5, sy1, 1.377), "glass_case")  # clear of base / lid faces
  for z in (1.0, 1.19):
    vbox("steamer_shelf", (4.07, sy0 + 0.02, z), (4.48, sy1 - 0.02, z + 0.01), "brushed_metal", group=0)
    for i in range(3):
      for j in range(2):
        G.color_box("goods_counter", "bun", (246, 240, 226), (4.1 + j * 0.19, sy0 + 0.04 + i * 0.165, z + 0.01),
                    (4.26 + j * 0.19, sy0 + 0.18 + i * 0.165, z + 0.1))
  # bananas on the counter end
  place(b, "bananas", 4.3, -1.25, 0.95, W_, "f1", fit=("w", 0.32), collide=False, lint=False)

  # coffee station: white cabinet facing the entrance (-y) with the brand band, two self-serve machines,
  # cup and lid dispensers, a back panel with the menu board (closes the staff area at the front)
  qx0, qx1, qy0, qy1 = 4.05, X1, -3.0, -2.45
  vbox("coffee_kick", (qx0 + 0.03, qy0 + 0.03, 0.0), (qx1, qy1, 0.1), "fixture_dark", group=0)
  vbox("coffee_cab", (qx0, qy0, 0.1), (qx1, qy1, 0.9), "fixture_white", group=0)
  vbox("coffee_band", (qx0, qy0 - 0.01, 0.82), (qx1, qy0, 0.88), "fixture_teal", group=0)
  vbox("coffee_band", (qx0, qy0 - 0.01, 0.88), (qx1, qy0, 0.9), "plastic_mustard", group=0)
  vbox("coffee_top", (qx0 - 0.02, qy0 - 0.02, 0.9), (qx1, qy1, 0.93), "marble_counter", group=0)
  vbox("coffee_hood", (qx0, qy1 - 0.03, 0.93), (qx1, qy1, 2.1), "fixture_white", group=0)  # teal cap above
  vbox("coffee_hood", (qx0, qy1 - 0.05, 2.1), (qx1, qy1, 2.2), "fixture_teal", group=0)
  vbox("coffee_menu_back", (4.25, qy1 - 0.045, 1.76), (5.85, qy1 - 0.03, 2.0), "fixture_dark", group=0)
  G.sign("signs_int", "menu_coffee", Frame((0, qy1 - 0.046, 0), (0, 1)), 4.28, 5.82, 1.79, 1.98)
  collider((qx0, qy0, 0.0), (qx1, qy1, 1.65), label="coffee station")
  fq = Frame((0, qy0 + 0.049, 0), (0, 1))  # machine front faces -y; u = +x
  for xc in (4.5, 5.15):
    y_f = qy0 + 0.05
    vbox("coffee_body", (xc - 0.21, y_f, 0.93), (xc + 0.21, qy1 - 0.04, 1.62), "fixture_white", group=0)  # cap sits on top
    vbox("coffee_face", (xc - 0.2, y_f - 0.012, 1.24), (xc + 0.2, y_f, 1.62), "metal_alu", group=0)
    vbox("coffee_cap", (xc - 0.21, y_f - 0.012, 1.62), (xc + 0.21, qy1 - 0.04, 1.66), "fixture_teal", group=0)
    vbox("coffee_bezel", (xc - 0.13, y_f - 0.016, 1.33), (xc + 0.13, y_f - 0.012, 1.53), "plastic_black", group=0)
    G.sign("signs_int", "screen_coffee", Frame((0, y_f - 0.017, 0), (0, 1)), xc - 0.12, xc + 0.12, 1.34, 1.52)
    vbox("coffee_bay", (xc - 0.15, y_f - 0.004, 0.95), (xc + 0.15, y_f, 1.22), "fixture_dark", group=0)
    vbox("coffee_nozzle", (xc - 0.04, y_f, 1.15), (xc + 0.04, y_f + 0.09, 1.2), "brushed_metal", group=0)
    vbox("coffee_drip", (xc - 0.14, y_f - 0.05, 0.93), (xc + 0.14, y_f + 0.12, 0.955), "brushed_metal", group=0)
    vbox("coffee_side", (xc - 0.21, y_f - 0.012, 0.93), (xc - 0.15, y_f, 1.24), "fixture_white", group=0)
    vbox("coffee_side", (xc + 0.15, y_f - 0.012, 0.93), (xc + 0.21, y_f, 1.24), "fixture_white", group=0)
  # cup / lid dispenser tower and a condiment tray (sugar, milk, stirrers)
  vbox("cup_tower", (5.45, qy0 + 0.06, 0.93), (5.95, qy1 - 0.04, 1.3), "fixture_white", group=0)
  vbox("cup_tower", (5.45, qy0 + 0.054, 1.2), (5.95, qy0 + 0.06, 1.3), "fixture_teal", group=0)
  for k, xcup in enumerate((5.54, 5.7, 5.86)):
    b.cyl("cup_stack", (xcup, qy0 + 0.25, 1.3 + 0.09), 0.042 - 0.006 * k, 0.09, "plastic_white", collide=False, group=2)
  vbox("condiment_tray", (5.47, qy0 + 0.0, 0.93), (5.93, qy0 + 0.05, 0.97), "brushed_metal", group=0)
  for k in range(5):
    G.color_box("goods_counter", "sugar" if k % 2 else "milk", (240, 230, 200) if k % 2 else (250, 250, 250),
                (5.49 + k * 0.088, qy0 + 0.005, 0.97), (5.55 + k * 0.088, qy0 + 0.045, 1.0))
  G.sign("signs_int", "coffee_hdr", Frame((0, qy0 - 0.011, 0), (0, 1)), 4.15, 5.85, 0.56, 0.76)

  # ATM: light body, teal brand header, recessed lit screen, keypad shelf, card/cash slots, privacy wings
  ay0 = Y0 + 0.02  # back against the front glass, faces +y
  vbox("atm_body", (4.0, ay0, 0.0), (4.65, ay0 + 0.6, 1.0), "fixture_white", group=0)
  vbox("atm_kick", (4.02, ay0 + 0.58, 0.0), (4.63, ay0 + 0.605, 0.08), "fixture_dark", group=0)
  vbox("atm_upper", (4.0, ay0, 1.0), (4.65, ay0 + 0.38, 1.86), "fixture_white", group=0)
  vbox("atm_header", (3.997, ay0 + 0.003, 1.72), (4.653, ay0 + 0.42, 1.88), "fixture_teal", group=0)
  G.sign("signs_int", "atm_hdr", Frame((0, ay0 + 0.421, 0), (0, -1)), -4.62, -4.03, 1.75, 1.85)
  vbox("atm_bezel", (4.08, ay0 + 0.38, 1.16), (4.57, ay0 + 0.39, 1.52), "fixture_dark", group=0)
  G.sign("signs_int", "screen_atm2", Frame((0, ay0 + 0.391, 0), (0, -1)), -4.53, -4.12, 1.19, 1.465)
  vbox("atm_slot", (4.44, ay0 + 0.38, 1.6), (4.6, ay0 + 0.39, 1.63), "fixture_dark", group=0)  # card / passbook
  vbox("atm_slot", (4.44, ay0 + 0.39, 1.605), (4.6, ay0 + 0.392, 1.625), "light_cool")
  b.box("atm_shelf", (4.325, ay0 + 0.46, 1.04), (0.3, 0.09, 0.02), "fixture_grey", euler=(0.3, 0, 0), collide=False, group=2)
  b.box("atm_keypad", (4.47, ay0 + 0.46, 1.063), (0.08, 0.06, 0.006), "fixture_dark", euler=(0.3, 0, 0), collide=False, group=2)
  vbox("atm_cash", (4.08, ay0 + 0.6, 0.86), (4.36, ay0 + 0.606, 0.95), "fixture_dark", group=0)  # cash shutter
  for xw in (3.985, 4.65):
    vbox("atm_wing", (xw, ay0 + 0.2, 1.0), (xw + 0.015, ay0 + 0.66, 1.62), "fixture_white", group=0)
  collider((3.985, ay0, 0.0), (4.665, ay0 + 0.66, 1.88), label="ATM")

  # multi-function copier: paper trays, body, scanner + document feeder, tilted touch panel, output tray
  cpx0, cpx1, cpy0, cpy1 = 4.85, X1 - 0.05, Y0 + 0.02, Y0 + 0.7
  vbox("copier", (cpx0, cpy0, 0.0), (cpx1, cpy1 - 0.01, 0.62), "fixture_white", group=0)
  for k in range(3):
    z0 = 0.08 + k * 0.18
    vbox("copier_tray", (cpx0 + 0.03, cpy1 - 0.01, z0), (cpx1 - 0.03, cpy1, z0 + 0.16), "fixture_grey", group=0)
    vbox("copier_grip", (cpx0 + 0.35, cpy1, z0 + 0.12), (cpx1 - 0.35, cpy1 + 0.012, z0 + 0.14), "fixture_dark", group=0)
  vbox("copier", (cpx0, cpy0, 0.62), (cpx1, cpy1 - 0.1, 1.0), "fixture_white", group=0)
  vbox("copier", (cpx0, cpy1 - 0.1, 0.62), (cpx1, cpy1, 0.66), "fixture_grey", group=0)
  vbox("copier_band", (cpx0, cpy1 - 0.105, 0.86), (cpx1, cpy1 - 0.1, 0.9), "fixture_teal", group=0)
  vbox("copier_lid", (cpx0 + 0.04, cpy0 + 0.04, 1.0), (cpx1 - 0.04, cpy1 - 0.14, 1.05), "fixture_grey", group=0)
  vbox("copier_adf", (cpx0 + 0.08, cpy0 + 0.08, 1.05), (cpx0 + 0.66, cpy1 - 0.18, 1.12), "fixture_white", group=0)
  vbox("copier_adf", (cpx0 + 0.12, cpy0 + 0.12, 1.12), (cpx0 + 0.55, cpy1 - 0.22, 1.13), "fixture_grey", group=0)
  b.box("copier_panel", (5.6, cpy1 - 0.08, 1.04), (0.2, 0.08, 0.012), "fixture_dark", euler=(0.45, 0, 0), collide=False, group=2)
  # touch screen on the panel (sign quad on a tilted frame is awkward: a light box stands in)
  b.box("copier_screen", (5.6, cpy1 - 0.082, 1.054), (0.11, 0.06, 0.003), "light_screen", euler=(0.45, 0, 0), collide=False, group=2)
  vbox("copier_out", (cpx0 - 0.12, cpy0 + 0.12, 0.7), (cpx0, cpy1 - 0.2, 0.72), "fixture_grey", group=0)
  vbox("copier_out", (cpx0 - 0.12, cpy0 + 0.12, 0.72), (cpx0 - 0.1, cpy1 - 0.2, 0.76), "fixture_grey", group=0)
  collider((cpx0 - 0.12, cpy0, 0.0), (cpx1, cpy1 + 0.012, 1.13), label="copier")
  # promo posters on the right wall above the copier, and one beside the eat-in window
  fpost = Frame((X1 - 0.004, 0, 0), (1, 0))  # faces -x, u = -y
  for key, ya_ in (("poster_oden", -4.75), ("poster_karaage", -3.95)):
    vbox("poster_frame", (X1 - 0.012, ya_ - 0.02, 1.38), (X1, ya_ + 0.57, 2.17), "fixture_white", group=0)
    G.sign("signs_int", key, Frame((X1 - 0.013, 0, 0), (1, 0)), -(ya_ + 0.55), -ya_, 1.4, 2.15)
  vbox("poster_frame", (X0, -1.12, 1.18), (X0 + 0.012, -0.63, 1.9), "fixture_white", group=0)
  G.sign("signs_int", "poster_new", Frame((X0 + 0.013, 0, 0), (-1, 0)), -1.1, -0.65, 1.2, 1.88)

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
  G.sign("signs_int", "restroom_door", Frame((0, Y1 - 0.003, 0), (0, 1)), RR_DOOR[0] - 0.05, RR_DOOR[1] + 0.05, 2.15, 2.4)
  # backroom door leaf (open into the backroom, against the walk-in side wall)
  vbox("br_door", (BR_DOOR[1] - 0.04, YW, 0.0), (BR_DOOR[1], YW + 0.85, 2.05), "fixture_grey")
  G.sign("signs_int", "staff_door", Frame((0, Y1 - 0.003, 0), (0, 1)), BR_DOOR[0] - 0.05, BR_DOOR[1] + 0.05, 2.15, 2.4)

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
  # built-in recycling station against the glass base (bottles/cans, PET, burnable, plastic)
  rx0, rx1, ry0, ry1 = -1.0, 0.6, Y0 - T - 0.48, Y0 - T - 0.02
  vbox("recycle", (rx0, ry0, 0.0), (rx1, ry1, 0.06), "fixture_dark", group=0)
  vbox("recycle", (rx0, ry0, 0.06), (rx1, ry1, 0.98), "fixture_white", group=0)
  vbox("recycle_top", (rx0 - 0.01, ry0 - 0.01, 0.98), (rx1 + 0.01, ry1, 1.0), "brushed_metal", group=0)
  vbox("recycle_band", (rx0, ry0 - 0.006, 0.9), (rx1, ry0, 0.96), "fixture_teal", group=0)
  for k, key in enumerate(("rec_can", "rec_pet", "rec_burn", "rec_plastic")):
    u0 = rx0 + 0.05 + k * 0.39
    vbox("recycle_hole", (u0 + 0.07, ry0 - 0.004, 0.7), (u0 + 0.23, ry0, 0.84), "plastic_black", group=0)
    G.sign("signs_ext", key, Frame((0, ry0 - 0.007, 0), (0, 1)), u0, u0 + 0.3, 0.55, 0.625)
    vbox("recycle_door", (u0, ry0 - 0.004, 0.1), (u0 + 0.3, ry0 - 0.001, 0.5), "fixture_grey", group=0)
  collider((rx0, ry0, 0.0), (rx1, ry1, 1.0), label="recycling station")
  place(b, "exterior_aircon_unit", X1 + T + 0.2, 6.0, 0.0, E, "f1", fit=("w", 1.0), label="aircon")

  # stock on the backroom shelves (shelf board tops measured from the model: 0.105 / 0.55 / 1.0 / 1.45 m)
  rng_b = random.Random(5)
  carton_cols = [(196, 160, 112), (182, 142, 96), (210, 180, 130), (226, 224, 216), (172, 136, 92)]
  for xc in (-1.3, 1.2, 3.7):
    for zt in (0.107, 0.552, 1.002, 1.452):
      for k in range(2):
        if rng_b.random() < 0.18:
          continue  # a gap here and there
        x0b = xc - 0.45 + k * 0.46 + rng_b.uniform(0.0, 0.03)
        w_ = rng_b.uniform(0.34, 0.4)
        h_ = rng_b.uniform(0.2, 0.34) if zt < 1.4 else rng_b.uniform(0.2, 0.36)
        col = carton_cols[rng_b.randrange(len(carton_cols))]
        G.color_box("goods_back", f"carton{col[0]}", col, (x0b, shelves_y - 0.19, zt), (x0b + w_, shelves_y + 0.17, zt + h_))
  # notice board with shift chart above the boxes
  vbox("notice_board", (-4.15, YB - 0.02, 1.15), (-3.15, YB, 1.85), "cork", group=0)
  for k, (u0n, z0n) in enumerate(((-4.08, 1.6), (-3.78, 1.62), (-3.46, 1.58), (-4.02, 1.25), (-3.6, 1.28))):
    G.sign("signs_int", "notice", Frame((0, YB - 0.021, 0), (0, 1)), u0n, u0n + 0.26, z0n, z0n + 0.2)

  # =========================================================================================
  # Upper-wall dressing: brand band (teal + mustard) on the side walls, wall clock behind the register
  # =========================================================================================
  vbox("wall_band", (X0, -1.2, 2.2), (X0 + 0.01, Y1, 2.34), "fixture_teal", group=0)
  vbox("wall_band", (X0, -1.2, 2.34), (X0 + 0.01, Y1, 2.4), "plastic_mustard", group=0)
  vbox("wall_band", (X1 - 0.01, Y0, 2.2), (X1, Y1, 2.34), "fixture_teal", group=0)
  vbox("wall_band", (X1 - 0.01, Y0, 2.34), (X1, Y1, 2.4), "plastic_mustard", group=0)
  vbox("clock_body", (X1 - 0.03, 1.6, 1.82), (X1 - 0.01, 1.9, 2.12), "fixture_white", group=0)
  G.sign("signs_int", "clock", Frame((X1 - 0.031, 0, 0), (1, 0)), -1.9, -1.6, 1.82, 2.12)

  # =========================================================================================
  # Ice-cream chest freezer (island by the drink coolers): open well with glass sliding lids
  # =========================================================================================
  ix0, ix1, iy0, iy1 = 2.5, 3.2, 2.6, 3.9
  vbox("chest_kick", (ix0 + 0.03, iy0 + 0.03, 0.0), (ix1 - 0.03, iy1 - 0.03, 0.08), "fixture_dark", group=0)
  vbox("chest_base", (ix0, iy0, 0.08), (ix1, iy1, 0.45), "fixture_white", group=0)
  for lo, hi in (((ix0, iy0, 0.45), (ix0 + 0.04, iy1, 0.82)), ((ix1 - 0.04, iy0, 0.45), (ix1, iy1, 0.82)),
                 ((ix0 + 0.04, iy0, 0.45), (ix1 - 0.04, iy0 + 0.04, 0.82)), ((ix0 + 0.04, iy1 - 0.04, 0.45), (ix1 - 0.04, iy1, 0.82))):
    vbox("chest_wall", lo, hi, "fixture_white", group=0)
  for lo, hi in (((ix0 - 0.005, iy0, 0.66), (ix0, iy1, 0.72)), ((ix1, iy0, 0.66), (ix1 + 0.005, iy1, 0.72)),
                 ((ix0, iy0 - 0.005, 0.66), (ix1, iy0, 0.72)), ((ix0, iy1, 0.66), (ix1, iy1 + 0.005, 0.72))):
    vbox("chest_band", lo, hi, "fixture_teal", group=0)
  vbox("chest_rim", (ix0, iy0, 0.82), (ix1, iy1, 0.825), "metal_alu", group=0)
  vbox("chest_glass", (ix0 + 0.04, iy0 + 0.04, 0.8), (ix1 - 0.04, (iy0 + iy1) / 2 + 0.05, 0.81), "glass_case")
  vbox("chest_glass", (ix0 + 0.04, (iy0 + iy1) / 2 - 0.05, 0.815), (ix1 - 0.04, iy1 - 0.04, 0.825), "glass_case")
  fic = Frame((ix1 - 0.05, iy0 + 0.05, 0), (-1, 0))  # u = +y, v = -x (into the well)
  G.shelf("goods_chilled", fic, iy1 - iy0 - 0.1, 0.6, 0.45, ["dessert", "cup"], ["dessert"], facings=(2, 4), stack=2,
          max_rows=7, fill=1.0, gap=0.006)
  collider((ix0, iy0, 0.0), (ix1, iy1, 0.83), label="ice cream chest")

  # =========================================================================================
  # Outside: vending machines, umbrella stand, lot walls, pole sign, parked cars, street, neighbours
  # =========================================================================================
  vbox("vend_pad", (-7.4, -0.2, 0.0), (X0 - T, 2.25, 0.012), "concrete")

  def vending(y0, body, kind):
    xb, xf = X0 - T - 0.02, X0 - T - 0.88  # back against the wall, front faces -x
    vbox("vend_body", (xf + 0.13, y0, 0.0), (xb, y0 + 1.0, 1.83), body, group=0)
    vbox("vend_front", (xf, y0, 0.0), (xf + 0.13, y0 + 1.0, 0.9), "fixture_white", group=0)
    vbox("vend_slot", (xf - 0.004, y0 + 0.2, 0.12), (xf, y0 + 0.8, 0.32), "plastic_black", group=0)
    vbox("vend_coin", (xf - 0.004, y0 + 0.78, 0.55), (xf, y0 + 0.92, 0.8), "fixture_dark", group=0)
    vbox("vend_buttons", (xf - 0.004, y0 + 0.08, 0.92), (xf + 0.13, y0 + 0.92, 0.97), "fixture_white", group=0)
    vbox("vend_frame", (xf, y0, 0.9), (xf + 0.13, y0 + 0.06, 1.83), body, group=0)
    vbox("vend_frame", (xf, y0 + 0.94, 0.9), (xf + 0.13, y0 + 1.0, 1.83), body, group=0)
    vbox("vend_frame", (xf, y0 + 0.06, 1.76), (xf + 0.13, y0 + 0.94, 1.83), body, group=0)
    vbox("vend_light", (xf + 0.12, y0 + 0.06, 0.9), (xf + 0.13, y0 + 0.94, 1.76), "light_vend")
    for zr in (0.99, 1.24, 1.49):
      vbox("vend_shelf", (xf + 0.02, y0 + 0.06, zr - 0.012), (xf + 0.12, y0 + 0.94, zr), "fixture_white", group=0)
      fv = Frame((xf + 0.03, y0 + 0.92, 0), (1, 0))  # customer at -x; u = -y
      G.shelf("goods_ext", fv, 0.84, 0.08, zr, kind, [kind], facings=(1, 1), gap=0.04, max_rows=1, fill=1.0)
      vbox("vend_btnrow", (xf + 0.015, y0 + 0.08, zr - 0.045), (xf + 0.02, y0 + 0.92, zr - 0.02), "light_cool")
    vbox("vend_glass", (xf, y0 + 0.06, 0.97), (xf + 0.008, y0 + 0.94, 1.76), "glass_case")
    collider((xf - 0.01, y0, 0.0), (xb, y0 + 1.0, 1.83), label="vending machine")

  vending(0.05, "plastic_red", "pet")
  vending(1.12, "plastic_blue", "can")
  # umbrella stand by the doors (clear vinyl umbrellas)
  vbox("umbrella_stand", (1.1, -5.62, 0.0), (1.5, -5.3, 0.04), "fixture_grey", group=0)
  for lo, hi in (((1.1, -5.62, 0.4), (1.5, -5.6, 0.45)), ((1.1, -5.32, 0.4), (1.5, -5.3, 0.45)),
                 ((1.1, -5.62, 0.04), (1.12, -5.3, 0.45)), ((1.48, -5.62, 0.04), (1.5, -5.3, 0.45))):
    vbox("umbrella_stand", lo, hi, "metal_alu", group=0)
  for k, (ux, uy, mat) in enumerate(((1.2, -5.52, "glass_frosted_wc"), (1.32, -5.4, "glass_frosted_wc"),
                                     (1.42, -5.5, "plastic_blue"), (1.25, -5.38, "glass_frosted_wc"))):
    b.cyl("umbrella", (ux, uy, 0.46), 0.032, 0.42 - 0.03 * (k % 2), mat, collide=False, group=2)
  collider((1.1, -5.62, 0.0), (1.5, -5.3, 0.9), label="umbrella stand")

  # concrete block walls on the lot sides and rear (Japanese "block-bei"), collide
  for lo, hi in (((-9.75, -12.6, 0.0), (-9.6, 10.15, 1.2)), ((9.6, -12.6, 0.0), (9.75, 10.15, 1.2)),
                 ((-9.6, 10.0, 0.0), (9.6, 10.15, 1.2))):
    b.box_minmax("lotwall", lo, hi, "concrete_block")
  # pole sign at the lot corner
  b.cyl("pole", (8.8, -12.5, 2.4), 0.12, 2.4, "fixture_grey")
  vbox("pole_sign", (7.9, -12.65, 4.75), (9.7, -12.35, 5.95), "fixture_white", group=0)
  vbox("pole_sign", (7.898, -12.652, 4.75), (9.702, -12.348, 4.95), "fixture_teal", group=0)
  for fr, u0p, u1p in ((Frame((0, -12.654, 0), (0, 1)), 7.95, 9.65), (Frame((0, -12.346, 0), (0, -1)), -9.65, -7.95)):
    G.sign("signs_ext", "pylon", fr, u0p, u1p, 5.45, 5.9)
    G.sign("signs_ext", "hours", fr, u0p, u1p, 5.06, 5.17)

  def car(cx, y_front, w, l, body, tall):
    yb_ = y_front - l
    for sx in (-1, 1):
      for yw in (y_front - 0.7, yb_ + 0.65):
        xw = cx + sx * (w / 2 - 0.1)
        vbox("car_wheel", (xw - 0.09, yw - 0.29, 0.0), (xw + 0.09, yw + 0.29, 0.58), "rubber_black", group=0)
    vbox("car_body", (cx - w / 2, yb_, 0.22), (cx + w / 2, y_front, 0.82), body, group=0)
    vbox("car_bumper", (cx - w / 2 + 0.02, y_front, 0.25), (cx + w / 2 - 0.02, y_front + 0.04, 0.45), "fixture_grey", group=0)
    vbox("car_bumper", (cx - w / 2 + 0.02, yb_ - 0.04, 0.25), (cx + w / 2 - 0.02, yb_, 0.45), "fixture_grey", group=0)
    ch = 1.72 if tall else 1.42
    nose = 0.7 if tall else 1.1
    vbox("car_cabin", (cx - w / 2 + 0.06, yb_ + 0.12, 0.823), (cx + w / 2 - 0.06, y_front - nose, ch - 0.053), "glass_car")
    vbox("car_roof", (cx - w / 2 + 0.07, yb_ + 0.16, ch - 0.05), (cx + w / 2 - 0.07, y_front - nose - 0.05, ch), body, group=0)
    for sx in (-1, 1):
      vbox("car_lamp", (cx + sx * (w / 2 - 0.18) - 0.14, y_front, 0.62), (cx + sx * (w / 2 - 0.18) + 0.14, y_front + 0.01, 0.72), "plastic_white", group=0)
      vbox("car_lamp", (cx + sx * (w / 2 - 0.16) - 0.12, yb_ - 0.01, 0.64), (cx + sx * (w / 2 - 0.16) + 0.12, yb_, 0.76), "plastic_red", group=0)
    collider((cx - w / 2, yb_ - 0.04, 0.0), (cx + w / 2, y_front + 0.04, ch), label=f"car@{cx}")

  car(-3.75, -7.85, 1.48, 3.4, "car_white", True)  # boxy kei car, nose to the wheel stop
  car(6.25, -7.85, 1.74, 4.1, "car_blue", False)
  # street: sidewalk on our side, road edge lines, far kerb + sidewalk
  vbox("sidewalk", (-30, -14.0, 0.0), (30, -12.6, 0.009), "stone_paving")
  vbox("road_line", (-30, -14.65, 0.0), (30, -14.55, 0.004), "line_white")
  vbox("road_line", (-30, -20.55, 0.0), (30, -20.45, 0.004), "line_white")
  vbox("road_kerb", (-30, -21.2, 0.0), (30, -21.0, 0.12), "concrete")
  vbox("sidewalk", (-30, -23.8, 0.0), (30, -21.2, 0.009), "stone_paving")

  def building(x0, x1, y0, y1, h, mat, face, shop=False):
    b.box_minmax("bldg", (x0, y0, 0.0), (x1, y1, h), mat)
    vbox("bldg_parapet", (x0 - 0.05, y0 - 0.05, h), (x1 + 0.05, y1 + 0.05, h + 0.25), "concrete", group=0)
    nf = int((h - 1.0) // 3.0)
    for f in range(nf):
      z0 = 0.9 + f * 3.0
      if f == 0 and shop:
        continue
      if face in ("-y", "+y"):
        yy = y0 - 0.03 if face == "-y" else y1
        vbox("bldg_win", (x0 + 0.5, yy, z0), (x1 - 0.5, yy + 0.03, z0 + 1.4), "bldg_window", group=0)
        vbox("bldg_sill", (x0 + 0.4, (yy - 0.12) if face == "-y" else yy, z0 - 0.12),
             (x1 - 0.4, (yy + 0.03) if face == "-y" else yy + 0.15, z0 - 0.02), "concrete", group=0)
      else:
        xx = x0 - 0.03 if face == "-x" else x1
        vbox("bldg_win", (xx, y0 + 0.5, z0), (xx + 0.03, y1 - 0.5, z0 + 1.4), "bldg_window", group=0)
        vbox("bldg_sill", ((xx - 0.12) if face == "-x" else xx, y0 + 0.4, z0 - 0.12),
             ((xx + 0.03) if face == "-x" else xx + 0.15, y1 - 0.4, z0 - 0.02), "concrete", group=0)
    if shop:  # ground-floor shop front facing the street: glazing + awning band
      vbox("bldg_shop", (x0 + 0.6, y1 + 0.004, 0.0), (x1 - 0.6, y1 + 0.034, 2.4), "glass_store")  # off the facade face
      vbox("bldg_shop", (x0 + 0.3, y1, 2.5), (x1 - 0.3, y1 + 0.6, 2.9), "plastic_red", group=0)

  building(-16, -4, 11.5, 20, 12.5, "facade_bldg_a", "-y")
  building(-3, 7, 11.5, 19, 7.0, "facade_bldg_c", "-y")
  building(8, 17, 11.5, 20, 10.0, "facade_bldg_b", "-y")
  building(-24, -12, -9, 9, 15.5, "facade_bldg_c", "+x")
  building(12, 21, -12, 8, 9.5, "facade_bldg_d", "-x")
  building(-28, -13, -36, -24.2, 14.0, "facade_bldg_b", "+y")
  building(-12, -1, -34, -24.2, 7.0, "facade_bldg_a", "+y", shop=True)
  building(0, 13, -35, -24.2, 11.0, "facade_bldg_c", "+y")
  building(14, 30, -38, -24.2, 18.5, "facade_bldg_d", "+y")

  # =========================================================================================
  # Suspended ceiling with fluorescent troffers (roof_*: listed as the scene's cutaway, so the
  # orbit/follow/map views look in from above while the robot's eye camera sees a real ceiling)
  # =========================================================================================
  vbox("roof_ceiling", (X0, Y0, HC), (X1, YB, HC + 0.04), "panel_ceiling")
  vbox("roof_ceiling", (X0 - T, Y0 - T, HC), (X1 + T, Y0, HC + 0.04), "panel_ceiling")  # over the glass line
  # 1.2 x 0.3 m troffers in rows over each aisle (running front to back like the gondolas)
  for xr in (-4.6, -2.35, -0.15, 2.2, 5.15):
    ys = [-4.2 + i * 1.6 for i in range(6)]
    for yc in ys:
      if xr == 5.15 and yc < -2.4:
        continue  # over the coffee/ATM corner: one row is enough (below)
      if xr == 5.15 and 4.5 < yc:
        continue
      vbox("roof_troffer", (xr - 0.17, yc - 0.62, HC - 0.012), (xr + 0.17, yc + 0.62, HC), "fixture_white")
      vbox("roof_light", (xr - 0.14, yc - 0.59, HC - 0.016), (xr + 0.14, yc + 0.59, HC - 0.012), "light_panel")
  for xc in (4.5, 5.5):  # coffee / ATM corner, across
    vbox("roof_troffer", (xc - 0.62, -3.97, HC - 0.012), (xc + 0.62, -3.63, HC), "fixture_white")
    vbox("roof_light", (xc - 0.59, -3.94, HC - 0.016), (xc + 0.59, -3.66, HC - 0.012), "light_panel")
  for xc, yc in ((-4.4, 5.8), (-1.5, 7.55), (2.0, 7.55), (5.4, 7.0)):  # restroom + backroom
    vbox("roof_troffer", (xc - 0.62, yc - 0.17, HC - 0.012), (xc + 0.62, yc + 0.17, HC), "fixture_white")
    vbox("roof_light", (xc - 0.59, yc - 0.14, HC - 0.016), (xc + 0.59, yc + 0.14, HC - 0.012), "light_panel")
  for xc, yc in ((-3.0, 0.6), (2.3, 2.6), (-0.2, -3.6)):  # smoke detectors / AC cassette
    b.cyl("roof_detector", (xc, yc, HC - 0.015), 0.06, 0.015, "plastic_white", collide=False, group=2)
  vbox("roof_ac", (-1.55, 3.3, HC - 0.04), (-0.75, 4.1, HC), "plastic_white")
  vbox("roof_ac_grille", (-1.35, 3.5, HC - 0.044), (-0.95, 3.9, HC - 0.04), "fixture_grey")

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
    CA.MaterialDef("signs_b", texture="signs_b.jpg", rough=0.4, emissive_tex=True, emissive=(0.9, 0.9, 0.9)),
  ]
  atlas.save(gdir)  # after all goods: colour swatches (color_box) are painted into the atlas on demand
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
  # sales floor: four point lights dropped to 2.3 m so the walls get light too (rect lights were too slow
  # in the software-rendered screenshot browser); the plain white walls + ambient 1.5 do the rest
  for x in (-3.0, 2.4):
    for y in (-2.4, 2.4):
      lights.append({"type": "point", "pos": [x, y, 2.3], "color": "#f6f9ff", "intensity": 9, "distance": 10})
  lights.append({"type": "point", "pos": [0.0, 7.6, 2.6], "color": "#fff4e6", "intensity": 5, "distance": 7})
  lights.append({"type": "point", "pos": [-4.4, 5.8, 2.5], "color": "#fff4e6", "intensity": 2.5, "distance": 3})
  scene = {
    "id": SID,
    "mjcf": "scene.xml",
    "assets": [],
    "regions": "regions.json",
    # in the register aisle facing the drink cooler wall (N): the follow camera sits inside over the
    # entrance and frames the counter on the right, gondolas on the left, coolers ahead
    "spawn": {"g1": {"pos": [2.7, -0.8, 0], "yaw": round(N, 4)}, "go2": {"pos": [2.7, -0.8, 0], "yaw": round(N, 4)}},
    "camera": {"distance": 3.4, "height": 3.0},
    # ceilings are roof_*: hidden in the orbit/follow/map views, shown in the robot's eye view
    "cutaway": {"prefix": "roof_", "floor": "roof", "showAboveZ": 50.0},
    "sun": False,
    "sky": True,
    "exposure": 1.0,
    "ambient": 1.5,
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
