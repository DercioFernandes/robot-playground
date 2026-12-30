"""Beach villa (fireworks night): a two-storey traditional Japanese seaside house on a sandy cove,
summer festival night with fireworks over the bay. The classic anime "beach trip" setting.

Run via:  uv run python scenes.py --only beach_villa

World frame: +y = inland (the forested hill), -y = the sea. The house front (engawa, balcony) faces the
sea. House interior faces sit on a 0.9 m (tatami) grid:

  floor 1 (z 0)                                            floor 2 (z 2.9)
  y 9.0 +--------+------+----+---------+---------+         +-----------+------+----------------+
        | bath   | chg  | WC | kitchen | dining  |         | bedroom 3 | wash | study          |
   5.85 +--------+------+----+---------+---------+   5.85  +-----------+------+----------------+
        |            corridor (1.35 m)    side door|         |         corridor (1.35 m)        |
    4.5 +-st-+---+----------------+---------------+    4.5  +-st-+----------------+------------+
        | ai | hall| zashiki      | tsugi-no-ma   |         | ai | bedroom 1      | bedroom 2  |
        | rs |genkan| (tokonoma)  |               |    1.8  +-rs-+----------------+------------+
    0.0 +----+door-+----------------+---------------+         balcony (y 0..1.8, x -6.3..5.4)
        engawa (y -1.65..0, x -4.5..7.2)
        x -7.2   -4.5            1.8            7.2         x -7.2 -6.3        -0.9       5.4

Floors are flat and flush with the beach (the walking policies are flat-ground policies); the sand,
garden and engawa are one level. Stairs are drawn and collide but are not climbable (teleport).
The roofs and the upper-floor facade seen from outside are a decor "shell" (shell/shell.gltf) that
hides while the camera looks into the house, so the dollhouse view still works.

Everything is original procedural work (CC0); see attribution/beach_villa.md.
"""

from __future__ import annotations

import json
import math
import random
import shutil
from pathlib import Path

import numpy as np

from scene_lib import OUT, SceneBuilder, write_atomic
import beach_villa_assets as A
from beach_villa_gltf import Mesh, hexc, material, write_gltf

SID = "beach_villa"
PI = math.pi
E, N, W_, S = 0.0, PI / 2, PI, -PI / 2

F2 = 2.9  # upper floor level
SLAB0 = 2.68  # slab underside = ground-floor wall height
H2 = 2.5  # upper wall height
TE = 0.075  # exterior wall half thickness
TI = 0.05  # interior wall half thickness
XL, XR, YF, YB = -7.2, 7.2, 0.0, 9.0
X2R, Y2F = 5.4, 1.8  # upper floor east / front wall lines
YC0, YC1 = 4.5, 5.85  # corridor lines (both floors)
XG = -4.5  # genkan / hall | zashiki
XT = 1.8  # zashiki | tsugi-no-ma
XST = -6.3  # stair | hall
YDOMA = 1.35  # genkan doma | raised hall (flush, material change)
YENG = -1.65  # engawa front edge
STEPS, RISE, RUN = 14, F2 / 14, 0.23
STAIR_Y1 = YC0
STAIR_Y0 = STAIR_Y1 - (STEPS - 1) * RUN  # 1.51
# regions.json note on the stair connection (results: NOTES.md "Multi-floor navigation")
STAIR_NOTE = ("Straight flight, 14 risers of 0.207 m, 0.23 m treads. traversable is false because not every locomotion "
              "policy can climb it; the classical navigator plans through it when the active policy is stair-capable "
              "(catalog.ts `stairs`: Go2 MoE-CTS, G1 FPM), using the entry/exit poses in `stairs`.")
# back band (floor 1)
XBA, XCH, XWC = -4.5, -2.7, -1.5  # bath | changing | WC | kitchen
XKD = 2.7  # kitchen | dining (open)
# floor 2 partitions
XB12 = -0.9  # bedroom 1 | bedroom 2
XB3, XWS = -1.8, 0.0  # bedroom 3 | washroom | study

LEVEL = -0.04  # sea level (the sand crosses it along the shoreline)

OPEN = {"door": (0.0, 2.0), "bay": (0.0, 2.1), "window": (0.8, 1.9), "high": (1.45, 1.95), "fusuma": (0.0, 1.85),
        "wide": (0.0, 2.1), "kitchen": (1.0, 1.9)}


def shore_y(x: float) -> float:
  """Waterline (cove): land is +y of it."""
  return -12.5 + 3.0 * (x / 30.0) ** 2


def foot_y(x: float) -> float:
  """Where the forested hill starts rising."""
  return max(-30.0, 13.0 - 0.02 * max(0.0, abs(x) - 18.0) ** 2)


# =============================================================================================
# helpers
# =============================================================================================

class Vis:
  """Merged visual-only meshes for one glTF prop, keyed by material."""

  def __init__(self, mats: dict[str, dict]):
    self.mats = mats
    self.m: dict[str, Mesh] = {}

  def mesh(self, key: str) -> Mesh:
    if key not in self.m:
      self.m[key] = Mesh(smooth=self.mats[key].get("_smooth", False))
    return self.m[key]

  def box(self, lo, hi, key, c="#ffffff", tile=None, faces="xXyYzZ"):
    self.mesh(key).box(lo, hi, hexc(c), tile, faces)

  def write(self, path: Path, images: list[str]) -> int:
    prims = []
    for k, m in self.m.items():
      mat = {kk: vv for kk, vv in self.mats[k].items() if kk != "_smooth"}
      prims.append((m, mat))
    return write_gltf(path, prims, images)


def zf(floor: str) -> float:
  return F2 if floor == "f2" else 0.0


def pre(floor: str, what: str) -> str:
  return f"{floor}_{what}" if floor == "f2" else f"f1_{what}"


def seg(b, name, axis, a0, a1, t0, t1, z0, z1, mat, collide=True, group=0):
  if a1 - a0 < 1e-3 or z1 - z0 < 1e-3:
    return
  if axis == "x":
    lo, hi = (a0, min(t0, t1), z0), (a1, max(t0, t1), z1)
  else:
    lo, hi = (min(t0, t1), a0, z0), (max(t0, t1), a1, z1)
  b.box_minmax(name, lo, hi, mat, collide=collide, group=group)


def vseg(vis, axis, a0, a1, t0, t1, z0, z1, key, c="#ffffff", tile=None, faces="xXyYzZ"):
  if a1 - a0 < 1e-4 or z1 - z0 < 1e-4:
    return
  if axis == "x":
    vis.box((a0, min(t0, t1), z0), (a1, max(t0, t1), z1), key, c, tile, faces)
  else:
    vis.box((min(t0, t1), a0, z0), (max(t0, t1), a1, z1), key, c, tile, faces)


def col(b, floor, x0, y0, x1, y1, h, z=0.0):
  z0 = zf(floor) + z
  b.box_minmax(pre(floor, "prop"), (x0, y0, z0), (x1, y1, z0 + h), "collider", group=1)


def vbox(b, floor, lo, hi, mat, group=0):
  b.box_minmax(pre(floor, "furn"), lo, hi, mat, collide=False, group=group)


# =============================================================================================
# walls
# =============================================================================================

def wall(b, vis, floor, axis, c, a0, a1, ops=(), ext=0, inner="plaster_kabe", outer="plaster_ext", h=None, posts=True,
         siding=True):
  """Wall along `axis` at c from a0 to a1 with openings (s0, s1, kind[, fill]).

  ext = +1/-1: exterior wall, outside toward +/- the cross axis (outer plaster over a dark board
  skirt); 0: interior partition. fill: 'glass' (glazed window + shoji), 'fusuma' (closed sliding
  panels drawn in the opening, still a wall), None (open)."""
  z0 = zf(floor)
  h = h if h is not None else (H2 if floor == "f2" else SLAB0)
  name = pre(floor, "wall")
  if ext:
    layers = [(c, c + ext * TE, outer), (c - ext * TE, c, inner)]
  else:
    layers = [(c - TI, c + TI, inner)]
  cuts = sorted(ops, key=lambda o: o[0])
  for t0, t1, m in layers:
    pos = a0
    for op in cuts:
      s0, s1, kind = op[:3]
      sill, head = OPEN[kind]
      seg(b, name, axis, pos, s0, t0, t1, z0, z0 + h, m)
      seg(b, name, axis, s0, s1, t0, t1, z0 + head, z0 + h, m)
      if sill > 0:
        seg(b, name, axis, s0, s1, t0, t1, z0, z0 + sill, m)
      pos = s1
    seg(b, name, axis, pos, a1, t0, t1, z0, z0 + h, m)
  tl, th = (c - TE, c + TE) if ext else (c - TI, c + TI)
  # dark timber cap (plan view) and the tie beam line
  vseg(vis, axis, a0, a1, tl - 0.004, th + 0.004, z0 + h, z0 + h + 0.03, "timber", tile=1.0)
  if ext and siding and floor != "f2":
    # dark cedar board skirt on the outside up to 0.9 m, with battens
    to = c + ext * TE
    pos = a0
    spans = []
    for op in cuts:
      s0, s1, kind = op[:3]
      spans.append((pos, s0))
      if OPEN[kind][0] > 0:
        spans.append((s0, s1))
      pos = s1
    spans.append((pos, a1))
    for p0, p1 in spans:
      vseg(vis, axis, p0, p1, to, to + ext * 0.012, z0 + 0.25, z0 + 0.9, "cedar", tile=1.0)
      vseg(vis, axis, p0, p1, to, to + ext * 0.03, z0 + 0.88, z0 + 0.93, "timber", tile=1.0)
      n = max(1, int((p1 - p0) / 0.45))
      for i in range(n + 1):
        a = p0 + (p1 - p0) * i / n
        vseg(vis, axis, max(p0, a - 0.015), min(p1, a + 0.015), to, to + ext * 0.024, z0 + 0.25, z0 + 0.88, "timber")
      # stone foundation band
      vseg(vis, axis, p0, p1, to - ext * 0.002, to + ext * 0.03, z0, z0 + 0.25, "stone_base", tile=1.2)
  if posts:
    for a in (a0, a1):
      _post(vis, axis, c, a, z0, z0 + h, ext)
  for op in cuts:
    s0, s1, kind = op[:3]
    fill = op[3] if len(op) > 3 else None
    sill, head = OPEN[kind]
    # kamoi (lintel) and shiki (sill) in dark timber, on both faces
    vseg(vis, axis, s0, s1, tl - 0.012, th + 0.012, z0 + head - 0.05, z0 + head, "timber", tile=1.0)
    if sill == 0:
      vseg(vis, axis, s0, s1, tl, th, z0 + 0.0, z0 + 0.014, "timber", tile=1.0)
    else:
      vseg(vis, axis, s0, s1, tl - 0.02, th + 0.02, z0 + sill - 0.03, z0 + sill, "timber", tile=1.0)
    if posts:
      _post(vis, axis, c, s0, z0, z0 + h, ext)
      _post(vis, axis, c, s1, z0, z0 + h, ext)
    if fill == "glass":
      glazed(b, vis, floor, axis, c, s0, s1, z0 + sill, z0 + head, side=-ext if ext else 1)
    elif fill == "fusuma":
      fusuma(b, vis, floor, axis, c, s0, s1, z0, z0 + head)


def _post(vis, axis, c, a, z0, z1, ext):
  """Square hinoki/cedar post (hashira) proud of the wall faces."""
  w = 0.06
  t = (TE if ext else TI) + 0.012
  vseg(vis, axis, a - w, a + w, c - t, c + t, z0, z1, "timber", tile=1.0)


def glazed(b, vis, floor, axis, c, s0, s1, z0, z1, side=1):
  """Window: dark frame glass sliding pair (closed) and a shoji screen half drawn on the room side."""
  pn = pre(floor, "win")
  seg(b, pn, axis, s0, s1, c - 0.006, c + 0.006, z0, z1, "glass_win", collide=False, group=2)
  # collider so robots cannot walk through the glazing
  seg(b, pre(floor, "glasscol"), axis, s0, s1, c - 0.02, c + 0.02, z0, z1, "collider", group=1)
  fw = 0.035
  mid = (s0 + s1) / 2
  for a in (s0, mid - fw / 2, s1 - fw):
    vseg(vis, axis, a, a + fw, c - 0.025, c + 0.025, z0, z1, "timber")
  for z in (z0, z1 - fw):
    vseg(vis, axis, s0, s1, c - 0.025, c + 0.025, z, z + fw, "timber")
  # shoji on the room side covering the left half
  ts = c + side * (TE if abs(side) else TI) + side * 0.02
  shoji_panel(b, vis, floor, axis, ts, s0 + 0.02, mid + 0.04, z0 + 0.01, z1 - 0.01, side)


def shoji_panel(b, vis, floor, axis, t, s0, s1, z0, z1, side, glow=False):
  """Paper screen (MJCF shoji texture) with a kumiko lattice (merged detail) on the visible face(s)."""
  seg(b, pre(floor, "shoji"), axis, s0, s1, t - 0.006, t + 0.006, z0, z1, "shoji_screen", collide=False, group=2)
  fr = 0.03
  for face in (-1, 1):
    tf = t + face * 0.006
    tf2 = tf + face * 0.012
    for a in (s0, s1 - fr):
      vseg(vis, axis, a, a + fr, tf, tf2, z0, z1, "kumiko")
    for z in (z0, z0 + 0.2, z1 - fr):
      vseg(vis, axis, s0, s1, tf, tf2, z, z + fr, "kumiko")
    # lattice: ~0.28 x 0.36 cells
    nx = max(2, round((s1 - s0) / 0.28))
    nz = max(3, round((z1 - z0 - 0.2) / 0.36))
    for i in range(1, nx):
      a = s0 + (s1 - s0) * i / nx
      vseg(vis, axis, a - 0.006, a + 0.006, tf, tf + face * 0.008, z0 + 0.2, z1, "kumiko")
    for j in range(1, nz):
      z = z0 + 0.2 + (z1 - z0 - 0.2) * j / nz
      vseg(vis, axis, s0, s1, tf, tf + face * 0.008, z - 0.006, z + 0.006, "kumiko")


def fusuma(b, vis, floor, axis, c, s0, s1, z0, z1):
  """Closed fusuma pair in an opening (counts as wall: collides)."""
  seg(b, pre(floor, "fusuma"), axis, s0, s1, c - 0.03, c + 0.03, z0, z1, "wall_paint_fusuma")
  mid = (s0 + s1) / 2
  for face in (-1, 1):
    tf = c + face * 0.03
    for a in (s0, mid - 0.015, s1 - 0.03):
      vseg(vis, axis, a, a + 0.03, tf, tf + face * 0.008, z0, z1, "lacquer")
    for z in (z0, z1 - 0.03):
      vseg(vis, axis, s0, s1, tf, tf + face * 0.008, z, z + 0.03, "lacquer")
    for a in (s0 + 0.12, mid + 0.12):  # hikite pulls
      vseg(vis, axis, a, a + 0.05, tf, tf + face * 0.004, z0 + 0.82, z0 + 0.92, "black")


def bays(b, vis, floor, axis, c, posts_at, kinds, ext, head=2.1, h=None, inner="plaster_kabe", outer="plaster_ext"):
  """Run of wide bays between posts (engawa / balcony front). kinds per bay: 'open' or 'glass'.
  Glass bays: four sliding glass doors closed + shoji behind; open bays: doors parked."""
  z0 = zf(floor)
  h = h if h is not None else (H2 if floor == "f2" else SLAB0)
  name = pre(floor, "wall")
  t_out = c + ext * TE
  for i, kind in enumerate(kinds):
    s0, s1 = posts_at[i], posts_at[i + 1]
    # wall above the head (both layers)
    seg(b, name, axis, s0, s1, c, t_out, z0 + head, z0 + h, outer)
    seg(b, name, axis, s0, s1, c - ext * TE, c, z0 + head, z0 + h, inner)
    vseg(vis, axis, s0, s1, c - TE - 0.012, c + TE + 0.012, z0 + head - 0.06, z0 + head, "timber", tile=1.0)
    vseg(vis, axis, s0, s1, c - TE, c + TE, z0, z0 + 0.016, "timber", tile=1.0)
    # ranma transom (lattice) over the bay, room side
    ti = c - ext * (TE + 0.004)
    for k in range(1, int((s1 - s0) / 0.15)):
      a = s0 + k * 0.15
      vseg(vis, axis, a - 0.008, a + 0.008, ti, ti - ext * 0.012, z0 + head + 0.06, z0 + head + 0.42, "timber")
    vseg(vis, axis, s0, s1, ti, ti - ext * 0.014, z0 + head + 0.42, z0 + head + 0.46, "timber")
    if kind == "glass":
      glazed(b, vis, floor, axis, c, s0 + 0.06, s1 - 0.06, z0 + 0.02, z0 + head - 0.06, side=-ext)
  vseg(vis, axis, posts_at[0], posts_at[-1], c - TE - 0.004, c + TE + 0.004, z0 + h, z0 + h + 0.03, "timber", tile=1.0)
  for a in posts_at:
    _post(vis, axis, c, a, z0, z0 + h, ext)
    seg(b, pre(floor, "post"), axis, a - 0.06, a + 0.06, c - TE, c + TE, z0, z0 + head, "collider", group=1)


# =============================================================================================
# furniture (primitives in MJCF where they collide, fine detail in the merged glTF)
# =============================================================================================

def low_table(b, vis, floor, x, y, w, d, h=0.33, top="wood_dark_table", label=None):
  z0 = zf(floor)
  vbox(b, floor, (x - w / 2, y - d / 2, z0 + h - 0.035), (x + w / 2, y + d / 2, z0 + h), top)
  vbox(b, floor, (x - w / 2 + 0.06, y - d / 2 + 0.06, z0 + h - 0.1), (x + w / 2 - 0.06, y + d / 2 - 0.06, z0 + h - 0.035), top)
  for sx in (-1, 1):
    for sy in (-1, 1):
      vis.box((x + sx * (w / 2 - 0.1) - 0.03, y + sy * (d / 2 - 0.1) - 0.03, z0), (x + sx * (w / 2 - 0.1) + 0.03, y + sy * (d / 2 - 0.1) + 0.03, z0 + h - 0.1), "timber")
  col(b, floor, x - w / 2, y - d / 2, x + w / 2, y + d / 2, h)


def zabuton(b, floor, x, y, mat, yaw=0.0, collide=True):
  z0 = zf(floor)
  b.box(pre(floor, "furn"), (x, y, z0 + 0.04), (0.27, 0.29, 0.035), mat, yaw=yaw, collide=False)
  b.box(pre(floor, "furn"), (x, y, z0 + 0.078), (0.24, 0.26, 0.006), mat, yaw=yaw, collide=False)
  if collide:
    b.box(pre(floor, "prop"), (x, y, z0 + 0.05), (0.27, 0.29, 0.05), "collider", yaw=yaw, group=1)


def futon(b, floor, x, y, along, cover, w=1.0, l=2.0):
  """Futon laid on tatami: shikibuton + kakebuton (patterned cover) + pillow. along: 'x' or 'y'."""
  z0 = zf(floor)
  hx, hy = (l / 2, w / 2) if along == "x" else (w / 2, l / 2)
  vbox(b, floor, (x - hx, y - hy, z0 + 0.01), (x + hx, y + hy, z0 + 0.09), "fabric_futon")
  # cover, folded back at the head end
  if along == "y":
    vbox(b, floor, (x - hx + 0.03, y - hy + 0.05, z0 + 0.09), (x + hx - 0.03, y + hy - 0.55, z0 + 0.16), cover)
    vbox(b, floor, (x - hx + 0.03, y + hy - 0.66, z0 + 0.16), (x + hx - 0.03, y + hy - 0.45, z0 + 0.24), cover)
    vbox(b, floor, (x - hx + 0.06, y + hy - 0.64, z0 + 0.24), (x + hx - 0.06, y + hy - 0.5, z0 + 0.255), cover)
    vbox(b, floor, (x - 0.25, y + hy - 0.38, z0 + 0.09), (x + 0.25, y + hy - 0.1, z0 + 0.15), "fabric_pillow")
    vbox(b, floor, (x - 0.22, y + hy - 0.35, z0 + 0.15), (x + 0.22, y + hy - 0.13, z0 + 0.18), "fabric_pillow")
  else:
    vbox(b, floor, (x - hx + 0.05, y - hy + 0.03, z0 + 0.09), (x + hx - 0.55, y + hy - 0.03, z0 + 0.16), cover)
    vbox(b, floor, (x + hx - 0.66, y - hy + 0.03, z0 + 0.16), (x + hx - 0.45, y + hy - 0.03, z0 + 0.24), cover)
    vbox(b, floor, (x + hx - 0.64, y - hy + 0.06, z0 + 0.24), (x + hx - 0.5, y + hy - 0.06, z0 + 0.255), cover)
    vbox(b, floor, (x + hx - 0.38, y - 0.25, z0 + 0.09), (x + hx - 0.1, y + 0.25, z0 + 0.15), "fabric_pillow")
    vbox(b, floor, (x + hx - 0.35, y - 0.22, z0 + 0.15), (x + hx - 0.13, y + 0.22, z0 + 0.18), "fabric_pillow")
  col(b, floor, x - hx, y - hy, x + hx, y + hy, 0.22)


def andon(b, vis, floor, x, y, h=0.62):
  """Floor lantern: dark frame, glowing washi."""
  z0 = zf(floor)
  vbox(b, floor, (x - 0.13, y - 0.13, z0 + 0.12), (x + 0.13, y + 0.13, z0 + h - 0.04), "light_washi")
  for sx in (-1, 1):
    for sy in (-1, 1):
      vis.box((x + sx * 0.14 - 0.012, y + sy * 0.14 - 0.012, z0), (x + sx * 0.14 + 0.012, y + sy * 0.14 + 0.012, z0 + h), "timber")
  for z in (z0 + 0.1, z0 + h - 0.03):
    vis.box((x - 0.155, y - 0.155, z), (x + 0.155, y + 0.155, z + 0.03), "timber")
  col(b, floor, x - 0.16, y - 0.16, x + 0.16, y + 0.16, h)


def pendant(b, vis, floor, x, y, z_ceiling, w=0.55, h=0.3, drop=0.55):
  """Square washi pendant lamp under the ceiling (visual, above head height)."""
  z1 = z_ceiling - drop
  vbox(b, floor, (x - w / 2, y - w / 2, z1 - h), (x + w / 2, y + w / 2, z1), "light_washi", group=2)
  for z in (z1 - h, z1 - 0.02):
    for d in (-1, 1):
      vis.box((x - w / 2 - 0.01, y + d * w / 2 - 0.01, z), (x + w / 2 + 0.01, y + d * w / 2 + 0.01, z + 0.02), "timber")
      vis.box((x + d * w / 2 - 0.01, y - w / 2 - 0.01, z), (x + d * w / 2 + 0.01, y + w / 2 + 0.01, z + 0.02), "timber")
  vis.box((x - 0.005, y - 0.005, z1), (x + 0.005, y + 0.005, z_ceiling), "black")


def tansu(b, vis, floor, x0, y0, x1, y1, h, front):
  """Chest of drawers (kiri wood) with black iron pulls."""
  z0 = zf(floor)
  vbox(b, floor, (x0, y0, z0), (x1, y1, z0 + h), "cabinet_kiri")
  col(b, floor, x0, y0, x1, y1, h)
  n = max(2, round(h / 0.26))
  along_x = front in ("+y", "-y")
  for i in range(1, n):
    z = z0 + h * i / n
    if along_x:
      yy = y1 if front == "+y" else y0
      s = 1 if front == "+y" else -1
      vis.box((x0 + 0.02, min(yy, yy + s * 0.008), z - 0.004), (x1 - 0.02, max(yy, yy + s * 0.008), z + 0.004), "timber")
      for xx in (x0 + (x1 - x0) * 0.25, x0 + (x1 - x0) * 0.75):
        vis.box((xx - 0.04, min(yy, yy + s * 0.02), z - h / n / 2 - 0.012), (xx + 0.04, max(yy, yy + s * 0.02), z - h / n / 2 + 0.012), "black")
    else:
      xx = x1 if front == "+x" else x0
      s = 1 if front == "+x" else -1
      vis.box((min(xx, xx + s * 0.008), y0 + 0.02, z - 0.004), (max(xx, xx + s * 0.008), y1 - 0.02, z + 0.004), "timber")
      for yy in (y0 + (y1 - y0) * 0.25, y0 + (y1 - y0) * 0.75):
        vis.box((min(xx, xx + s * 0.02), yy - 0.04, z - h / n / 2 - 0.012), (max(xx, xx + s * 0.02), yy + 0.04, z - h / n / 2 + 0.012), "black")


def ceiling(b, floor, x0, y0, x1, y1, z):
  """Downward-facing plane: a ceiling from inside, invisible from the cameras above."""
  b._n += 1
  name = "f2_ceil" if floor == "f2" else "ceil1"
  b.geoms.append(
    f'    <geom name="{name}_{b._n}" type="plane" pos="{(x0 + x1) / 2:.3f} {(y0 + y1) / 2:.3f} {z:.3f}" '
    f'size="{(x1 - x0) / 2:.3f} {(y1 - y0) / 2:.3f} 0.5" euler="{PI:.4f} 0 0" material="ceiling_wood" '
    f'group="2" contype="0" conaffinity="0"/>')


# =============================================================================================

MATERIALS = {
  "collider": "0 0 0 0.002",
  # floors
  "tatami": "1 1 1 1",
  "light_oak_floor": "0.72 0.54 0.36 1",
  "light_oak_engawa": "0.62 0.45 0.3 1",
  "light_oak_balcony": "0.6 0.44 0.3 1",
  "tile_floor_doma": "0.42 0.41 0.4 1",
  "tile_floor_bath": "0.5 0.54 0.56 1",
  "tile_floor_wc": "0.75 0.75 0.72 1",
  "tile_wall_bath": "0.74 0.84 0.86 1",
  "tile_wall_kitchen": "0.92 0.92 0.88 1",
  # walls
  "plaster_kabe": "0.82 0.73 0.58 1",
  "plaster_ext": "0.93 0.9 0.82 1",
  "plaster_white": "0.95 0.93 0.88 1",
  "wall_paint_fusuma": "0.9 0.85 0.72 1",
  "shoji_screen": "1 0.97 0.9 1",
  "glass_win": "0.8 0.9 0.95 0.18",
  "glass_frosted_bath": "0.95 0.97 0.98 0.6",
  "ceiling_wood": "0.72 0.6 0.46 1",
  # joinery / furniture
  "wood_dark_post": "0.42 0.28 0.18 1",
  "wood_dark_table": "0.4 0.24 0.14 1",
  "wood_dark_furn": "0.36 0.22 0.14 1",
  "wood_dark_stair": "0.5 0.34 0.22 1",
  "cabinet_kiri": "0.95 0.86 0.7 1",
  "light_oak_hinoki": "1 0.9 0.72 1",
  "cabinet_kiri": "0.92 0.82 0.66 1",
  "cabinet_kitchen": "0.62 0.46 0.32 1",
  "stone_counter": "0.62 0.62 0.6 1",
  "stainless_sink": "0.85 0.85 0.85 1",
  "sink_basin": "0.23 0.25 0.27 1",
  "metal_dark": "0.08 0.08 0.09 1",
  "metal_steel": "0.7 0.72 0.74 1",
  "ceramic_white": "0.96 0.96 0.95 1",
  "appliance_cream": "0.9 0.88 0.8 1",
  "water": "0.55 0.78 0.82 0.55",
  "fabric_futon": "0.96 0.95 0.91 1",
  "fabric_pillow": "0.93 0.92 0.88 1",
  "fabric_cover_blue": "0.42 0.56 0.78 1",
  "fabric_cover_pink": "0.92 0.62 0.68 1",
  "fabric_cover_green": "0.56 0.74 0.58 1",
  "fabric_cover_yellow": "0.95 0.82 0.5 1",
  "fabric_cover_navy": "0.25 0.3 0.48 1",
  "fabric_zabuton_indigo": "0.2 0.25 0.48 1",
  "fabric_zabuton_red": "0.66 0.2 0.2 1",
  "fabric_zabuton_green": "0.36 0.5 0.36 1",
  "fabric_towel": "0.9 0.92 0.95 1",
  "fabric_noren": "0.18 0.24 0.46 1",
  "light_washi": "0.95 0.74 0.46 1",
  "light_screen": "0.5 0.6 0.75 1",
  "stone_base": "0.52 0.5 0.47 1",
  "stone_kutsunugi": "0.6 0.58 0.54 1",
  "stone_toro": "0.62 0.6 0.56 1",
  "paint_vermilion": "0.86 0.24 0.1 1",
  "paint_black": "0.1 0.09 0.09 1",
  "fabric_awning_red": "0.82 0.16 0.14 1",
  "fabric_awning_white": "0.95 0.93 0.9 1",
  "deck_wood_stall": "0.62 0.46 0.32 1",
  "deck_wood_boat": "0.5 0.36 0.24 1",
  "bark_pine": "0.4 0.32 0.26 1",
}


def detail_mats(prefix_textures: str) -> tuple[dict, list[str]]:
  """Materials of the merged house-detail glTFs. Textures shared with the MJCF sets (relative URIs)."""
  images = [f"{prefix_textures}/wood_dark/albedo.jpg", f"{prefix_textures}/stone/albedo.jpg", "../../tex/atlas.png",
            f"{prefix_textures}/light_oak/albedo.jpg"]
  mats = {
    "timber": material("timber", "#7a5236", 0.75, tex=0),
    "cedar": material("cedar", "#5e3f2a", 0.85, tex=0),
    "kumiko": material("kumiko", "#c9ab84", 0.7, tex=3),
    "lacquer": material("lacquer", "#2a1a14", 0.35),
    "black": material("black", "#151515", 0.45, metal=0.5),
    "stone_base": material("stone_base", "#8a857c", 0.95, tex=1),
    "atlas": material("atlas", "#ffffff", 0.85, tex=2),
    "atlas_glow": material("atlas_glow", "#ffffff", 0.8, tex=2, emissive="#ffffff", etex=2, estr=2.2),
    "vc": material("vc", "#ffffff", 0.7),
    "glow": material("glow", "#ffd9a0", 0.8, emissive="#ffc27a", estr=2.5),
  }
  return mats, images


def build_beach_villa() -> None:
  out = OUT / SID
  props_dir = out / "props"
  if props_dir.exists():
    shutil.rmtree(props_dir)
  for d in ("tex", "terrain", "festival", "shell"):
    (out / d).mkdir(parents=True, exist_ok=True)
  A.build_textures(out / "tex")

  b = SceneBuilder(SID)
  for k, v in MATERIALS.items():
    b.mat(k, v)
  mats, images = detail_mats("../../../../textures")
  v1 = Vis(mats)  # floor-1 details (and everything outside that is part of the house)
  v2 = Vis(mats)  # floor-2 details (cut away with the upper floor)

  # =========================================================================================
  # FLOOR 1
  # =========================================================================================
  f = "f1"

  def fin(x0, y0, x1, y1, mat, top=0.01, floor="f1"):
    z = zf(floor)
    b.box_minmax(pre(floor, "floor"), (x0, y0, z + top - 0.006), (x1, y1, z + top), mat, collide=False)

  fin(XL - TE, YF - TE, XR + TE, YB + TE, "light_oak_floor", top=0.006)  # base under every wall
  fin(XG + TI, YF + TE, XT - TI, YC0 - TI, "tatami")  # zashiki
  fin(XT + TI, YF + TE, XR - TE, YC0 - TI, "tatami")  # tsugi-no-ma
  fin(XL + TE, YF + TE, XG - TI, YDOMA, "tile_floor_doma")  # genkan doma
  fin(XL + TE, YC1 + TI, XBA - TI, YB - TE, "tile_floor_bath")
  fin(XCH + TI, YC1 + TI, XWC - TI, YB - TE, "tile_floor_wc")
  fin(XG + 0.0, YENG, XR + TE, YF - TE, "light_oak_engawa", top=0.012)  # engawa deck
  # agari-kamachi: dark board along the doma edge (flush)
  v1.box((XST, YDOMA - 0.06, 0.006), (XG - TI, YDOMA + 0.04, 0.0135), "timber", tile=1.0)

  # exterior walls
  wall(b, v1, f, "x", YF, XL - TE, XG, ext=-1, ops=[(-6.75, -5.25, "door")])
  bays(b, v1, f, "x", YF, [XG, -2.4, -0.3, XT, 3.6, 5.4, XR], ["glass", "open", "open", "open", "open", "glass"], ext=-1)
  wall(b, v1, f, "y", XL, YF + TE, YB - TE, ext=-1, ops=[(6.4, 8.2, "window", "glass")])
  wall(b, v1, f, "x", YB, XL - TE, XR + TE, ext=1,
       ops=[(-6.6, -5.1, "window", "glass"), (-0.9, 1.8, "kitchen", "glass"), (3.6, 6.3, "window", "glass")])
  wall(b, v1, f, "y", XR, YF + TE, YB - TE, ext=1,
       ops=[(1.35, 3.15, "window", "glass"), (YC0 + 0.1, YC1 - 0.1, "door"), (6.3, 8.1, "window", "glass")])
  # interior
  wall(b, v1, f, "y", XG, YF + TE, YC0 - TI, ops=[(2.1, 3.6, "fusuma")])
  wall(b, v1, f, "y", XT, YF + TE, YC0 - TI, ops=[(0.45, 3.15, "fusuma")])
  wall(b, v1, f, "x", YC0, XG + TI, XR - TE, ops=[(-0.6, 0.9, "door"), (3.6, 5.1, "door")])
  wall(b, v1, f, "x", YC1, XL + TE, XR - TE,
       ops=[(-4.2, -3.0, "door"), (-2.55, -1.65, "door"), (-1.2, 0.6, "wide"), (3.3, 5.1, "wide")])
  wall(b, v1, f, "y", XBA, YC1 + TI, YB - TE, ops=[(6.6, 7.8, "door")])
  wall(b, v1, f, "y", XCH, YC1 + TI, YB - TE)
  wall(b, v1, f, "y", XWC, YC1 + TI, YB - TE)
  # hall | corridor: short wall stub east of the stair top, so the stair well reads
  # (the hall opens to the corridor between x -6.3 and -4.5)
  # fusuma panels parked beside the openings (visual, against the wall faces)
  for (x0, x1, yy, s) in ((0.95, 2.45, YC0 - TI, -1), (5.15, 6.65, YC0 - TI, -1)):
    vbox(b, f, (x0, yy + s * 0.035, 0.012), (x1, yy, 1.85), "wall_paint_fusuma")

  # --- engawa posts (support the eaves drawn in the shell) ------------------------------------
  for x in (XL, XG, -2.4, -0.3, XT, 3.6, 5.4, XR):
    b.box_minmax("f1_epost", (x - 0.06, YENG - 0.06, 0.0), (x + 0.06, YENG + 0.06, 2.18), "wood_dark_post")
  v1.box((XL - 0.08, YENG - 0.08, 2.18), (XR + 0.08, YENG + 0.08, 2.27), "timber", tile=1.0)  # eave beam
  # kutsunugi stones in front of the open bays
  for x in (-1.35, 0.75, 2.7, 4.5):
    v1.box((x - 0.42, YENG - 0.62, 0.0), (x + 0.42, YENG - 0.18, 0.018), "stone_base", tile=1.2)

  # --- stairs (straight flight up the west wall of the hall, rising toward +y) ---------------
  for i in range(STEPS - 1):
    y0 = STAIR_Y0 + i * RUN
    top = (i + 1) * RISE
    b.box_minmax("stairs", (XL + TE, y0, 0.0), (XST - TI, y0 + RUN + 0.005, top - 0.03), "wood_dark_stair")
    v1.box((XL + TE, y0 - 0.015, top - 0.03), (XST - TI + 0.01, y0 + RUN + 0.005, top), "kumiko", tile=1.0)
  # stringer wall on the hall side (half height guard + handrail)
  b.box_minmax("stairs_side", (XST - TI, STAIR_Y0, 0.0), (XST + TI, STAIR_Y1, 0.9), "plaster_kabe")
  ang = math.atan2(RISE, RUN)
  L = math.hypot((STEPS - 1) * RUN, (STEPS - 1) * RISE)
  ym, zm = (STAIR_Y0 + STAIR_Y1) / 2, (STEPS - 1) * RISE / 2
  b.box("stairs_rail", (XST, ym, zm + 1.0), (0.025, L / 2, 0.025), "wood_dark_post", euler=(ang, 0.0, 0.0), collide=False)
  for i in range(0, STEPS - 1, 3):
    yy = STAIR_Y0 + (i + 0.5) * RUN
    v1.box((XST - 0.015, yy - 0.015, 0.9), (XST + 0.015, yy + 0.015, (i + 1) * RISE + 1.0), "timber")

  # --- GENKAN ----------------------------------------------------------------------------------
  # getabako (shoe cabinet) against the east wall of the doma, with a vase on top
  tansu(b, v1, f, XG - TI - 0.36, YF + TE + 0.1, XG - TI, YDOMA - 0.1, 0.9, "-x")
  b.cyl("f1_furn", (XG - TI - 0.18, 0.75, 0.98), 0.07, 0.08, "ceramic_white", collide=False)
  # sliding lattice front door, parked open beside the doorway (inside)
  vbox(b, f, (-5.25, YF + TE + 0.005, 0.012), (-3.85 + 0.0, YF + TE + 0.045, 2.0), "wood_dark_furn")
  for k in range(10):
    xx = -5.2 + k * 0.13
    v1.box((xx, YF + TE + 0.045, 0.1), (xx + 0.025, YF + TE + 0.06, 1.9), "timber")
  # pairs of geta on the doma
  for i, (x, y) in enumerate(((-6.4, 0.55), (-6.0, 0.7), (-5.5, 0.5))):
    for d in (-0.06, 0.06):
      v1.box((x + d - 0.045, y - 0.11, 0.01), (x + d + 0.045, y + 0.11, 0.045), "timber")
      v1.box((x + d - 0.004, y - 0.06, 0.045), (x + d + 0.004, y + 0.06, 0.055), "vc", c=["#c23a2a", "#2a4a8a", "#2d6b3a"][i])
  # umbrella stand, beside the doorway in front of the getabako (it used to stand at the foot of
  # the stairs, (-6.95, 1.1), where it blocked the line-up for the flight)
  b.cyl("f1_furn", (-5.05, 0.32, 0.25), 0.11, 0.25, "ceramic_white", collide=False)
  col(b, f, -5.16, 0.21, -4.94, 0.43, 0.5)
  pendant(b, v1, f, -5.4, 2.6, SLAB0, w=0.4, h=0.4, drop=0.35)

  # --- ZASHIKI (main tatami room) -------------------------------------------------------------
  zx0, zx1, zy0, zy1 = XG + TI, XT - TI, YF + TE, YC0 - TI
  # tokonoma: raised alcove on the back-left with a scroll and ikebana
  tk0, tk1, tdy = zx0, zx0 + 1.8, 0.62
  vbox(b, f, (tk0, zy1 - tdy, 0.0), (tk1, zy1, 0.14), "light_oak_hinoki")
  v1.box((tk0, zy1 - tdy - 0.06, 0.0), (tk1, zy1 - tdy, 0.15), "lacquer")  # toko-gamachi
  col(b, f, tk0, zy1 - tdy - 0.06, tk1, zy1, 0.15)
  b.box_minmax("f1_furn", (tk1 - 0.06, zy1 - tdy - 0.06, 0.0), (tk1 + 0.06, zy1, SLAB0), "wood_dark_post")  # toko-bashira
  v1.box((tk0, zy1 - tdy - 0.04, 1.95), (tk1, zy1 - tdy + 0.02, 2.02), "timber")  # otoshigake
  A.scroll(v1, (tk0 + tk1) / 2, zy1 - 0.004, 0.18, w=0.55, h=1.45, face=S)
  A.ikebana(v1, tk0 + 1.3, zy1 - 0.3, 0.14)
  # chigaidana shelves beside it
  cx0, cx1 = tk1 + 0.06, tk1 + 1.2
  vbox(b, f, (cx0, zy1 - 0.42, 0.0), (cx1, zy1, 0.42), "cabinet_kiri")
  col(b, f, cx0, zy1 - 0.42, cx1, zy1, 0.42)
  vbox(b, f, (cx0, zy1 - 0.4, 1.75), (cx1, zy1, 2.1), "cabinet_kiri")
  vbox(b, f, (cx0, zy1 - 0.32, 0.95), (cx0 + 0.65, zy1, 0.98), "wood_dark_furn")
  vbox(b, f, (cx0 + 0.45, zy1 - 0.32, 1.2), (cx1, zy1, 1.23), "wood_dark_furn")
  b.cyl("f1_furn", (cx0 + 0.3, zy1 - 0.16, 1.06), 0.06, 0.08, "ceramic_white", collide=False)
  # big low table with six zabuton, a tea set and a plate of watermelon
  tx, ty = -1.35, 2.0
  low_table(b, v1, f, tx, ty, 1.8, 0.9)
  for dx in (-0.55, 0.55):
    zabuton(b, f, tx + dx, ty - 0.82, "fabric_zabuton_indigo")
    zabuton(b, f, tx + dx, ty + 0.82, "fabric_zabuton_indigo")
  zabuton(b, f, tx - 1.25, ty, "fabric_zabuton_red", yaw=PI / 2)
  zabuton(b, f, tx + 1.25, ty, "fabric_zabuton_red", yaw=PI / 2)
  A.tea_set(v1, tx - 0.35, ty + 0.05, 0.33)
  A.watermelon_plate(v1, tx + 0.4, ty - 0.05, 0.33)
  pendant(b, v1, f, tx, ty, SLAB0, w=0.6, h=0.32, drop=0.5)
  andon(b, v1, f, zx1 - 0.35, zy1 - 0.35)
  # uchiwa fans on the tatami near the engawa
  A.uchiwa(v1, -3.2, 0.55, 0.012, 0.3)
  A.uchiwa(v1, 0.9, 0.7, 0.012, -0.5)

  # --- TSUGI-NO-MA (second tatami room) -------------------------------------------------------
  sx0, sx1, sy0, sy1 = XT + TI, XR - TE, YF + TE, YC0 - TI
  tansu(b, v1, f, sx1 - 0.45, 1.5, sx1, 3.3, 1.05, "-x")
  low_table(b, v1, f, 4.2, 2.0, 0.85, 0.85, h=0.32, top="wood_dark_table")  # chabudai
  for (x, y) in ((4.2, 1.25), (4.2, 2.75), (3.45, 2.0)):
    zabuton(b, f, x, y, "fabric_zabuton_green")
  A.barley_tea(v1, 4.2, 2.0, 0.32)
  A.senpuki(b, v1, f, 6.25, 0.6, yaw=2.4)
  A.katori_buta(v1, 2.5, 0.35, 0.012)
  pendant(b, v1, f, 4.5, 2.0, SLAB0, w=0.5, h=0.28, drop=0.5)
  # old CRT-style TV on a low stand in the back corner
  vbox(b, f, (sx1 - 1.0, sy1 - 0.5, 0.0), (sx1 - 0.1, sy1 - 0.05, 0.4), "wood_dark_furn")
  vbox(b, f, (sx1 - 0.88, sy1 - 0.48, 0.4), (sx1 - 0.22, sy1 - 0.08, 0.9), "appliance_cream")
  vbox(b, f, (sx1 - 0.82, sy1 - 0.495, 0.46), (sx1 - 0.36, sy1 - 0.48, 0.84), "light_screen")
  col(b, f, sx1 - 1.0, sy1 - 0.5, sx1 - 0.1, sy1 - 0.05, 0.9)

  # --- CORRIDOR + side door -------------------------------------------------------------------
  # side door (katteguchi) to the east garden: lattice door parked open inside
  vbox(b, f, (XR - TE - 0.045, YC0 - 0.9 + 0.1, 0.012), (XR - TE - 0.005, YC0 + 0.1, 2.0), "wood_dark_furn")

  # --- CHANGING ROOM --------------------------------------------------------------------------
  chx0, chx1 = XBA + TI, XCH - TI
  vbox(b, f, (chx0, YB - TE - 0.5, 0.0), (chx0 + 0.9, YB - TE, 0.82), "cabinet_kitchen")  # vanity
  col(b, f, chx0, YB - TE - 0.5, chx0 + 0.9, YB - TE, 0.86)
  vbox(b, f, (chx0, YB - TE - 0.52, 0.82), (chx0 + 0.92, YB - TE, 0.86), "ceramic_white")
  b.box("f1_furn", (chx0 + 0.45, YB - TE - 0.006, 1.45), (0.35, 0.005, 0.38), "metal_steel", collide=False, group=2)
  vbox(b, f, (chx1 - 0.45, YB - TE - 0.4, 0.0), (chx1, YB - TE, 1.6), "cabinet_kiri")  # towel shelf
  col(b, f, chx1 - 0.45, YB - TE - 0.4, chx1, YB - TE, 1.6)
  for z in (0.5, 0.95, 1.35):
    vbox(b, f, (chx1 - 0.42, YB - TE - 0.37, z), (chx1 - 0.04, YB - TE - 0.05, z + 0.14), "fabric_towel")
  pendant(b, v1, f, (chx0 + chx1) / 2, 7.4, SLAB0, w=0.32, h=0.25, drop=0.3)

  # --- BATH (ofuro) -----------------------------------------------------------------------------
  bx0, bx1, by0, by1 = XL + TE, XBA - TI, YC1 + TI, YB - TE
  for axis, c, a0, a1, side in (("y", XL + TE, by0, by1, 1), ("x", YB - TE, bx0, bx1, -1), ("y", XBA - TI, by0, 6.6, -1),
                                ("y", XBA - TI, 7.8, by1, -1), ("x", YC1 + TI, bx0, bx1, 1)):
    seg(b, "f1_tile", axis, a0, a1, c, c + side * 0.01, 0.0, 1.6, "tile_wall_bath", collide=False)
  # hinoki tub
  hx0, hy0, hx1, hy1 = bx0 + 0.05, by1 - 0.9, bx0 + 1.6, by1 - 0.05
  b.box_minmax("f1_bath", (hx0, hy0, 0.0), (hx1, hy1, 0.6), "light_oak_hinoki")
  b.box_minmax("f1_bath", (hx0 + 0.06, hy0 + 0.06, 0.45), (hx1 - 0.06, hy1 - 0.06, 0.602), "light_oak_hinoki", collide=False)
  b.box_minmax("f1_bath", (hx0 + 0.07, hy0 + 0.07, 0.45), (hx1 - 0.07, hy1 - 0.07, 0.56), "water", collide=False)
  for x in (hx0 + 0.02, hx1 - 0.05):
    v1.box((x, hy0 - 0.005, 0.05), (x + 0.03, hy1 + 0.005, 0.1), "timber")
    v1.box((x, hy0 - 0.005, 0.48), (x + 0.03, hy1 + 0.005, 0.53), "timber")
  # wooden lid boards half on, stool and buckets
  for k in range(3):
    v1.box((hx1 - 0.55 + k * 0.17, hy0 + 0.02, 0.6), (hx1 - 0.4 + k * 0.17, hy1 - 0.02, 0.625), "kumiko")
  A.oke(v1, bx0 + 1.9, by0 + 0.6, 0.0)
  A.oke(v1, bx0 + 2.2, by0 + 0.45, 0.0, r=0.13)
  vbox(b, f, (bx0 + 1.75, by0 + 0.9, 0.0), (bx0 + 2.1, by0 + 1.2, 0.22), "light_oak_hinoki")  # stool
  col(b, f, bx0 + 1.75, by0 + 0.9, bx0 + 2.1, by0 + 1.2, 0.22)
  b.cyl("f1_bath", (bx0 + 0.04, by0 + 1.0, 1.2), 0.012, 0.5, "metal_steel", collide=False)
  b.box("f1_bath", (bx0 + 0.09, by0 + 1.0, 1.72), (0.06, 0.03, 0.03), "metal_steel", collide=False)
  pendant(b, v1, f, (bx0 + bx1) / 2, (by0 + by1) / 2, SLAB0, w=0.3, h=0.2, drop=0.15)

  # --- WC -----------------------------------------------------------------------------------------
  wx = (XCH + XWC) / 2
  vbox(b, f, (wx - 0.19, YB - TE - 0.7, 0.0), (wx + 0.19, YB - TE - 0.2, 0.4), "ceramic_white")
  vbox(b, f, (wx - 0.21, YB - TE - 0.2, 0.0), (wx + 0.21, YB - TE, 0.85), "ceramic_white")
  col(b, f, wx - 0.21, YB - TE - 0.7, wx + 0.21, YB - TE, 0.85)

  # --- KITCHEN ------------------------------------------------------------------------------------
  kx0, kx1, ky1 = XWC + TI, XKD, YB - TE
  vbox(b, f, (kx0, ky1 - 0.62, 0.0), (kx1, ky1, 0.08), "metal_dark")
  b.box_minmax("f1_kitchen", (kx0, ky1 - 0.6, 0.08), (kx1, ky1, 0.82), "cabinet_kitchen")
  vbox(b, f, (kx0 - 0.0, ky1 - 0.64, 0.82), (kx1 + 0.02, ky1, 0.86), "stone_counter")
  for i in range(1, 6):
    xx = kx0 + (kx1 - kx0) * i / 6
    v1.box((xx - 0.004, ky1 - 0.605, 0.1), (xx + 0.004, ky1 - 0.598, 0.8), "timber")
  b.box("f1_kitchen", (0.45, ky1 - 0.33, 0.863), (0.4, 0.24, 0.003), "stainless_sink", collide=False)
  b.box("f1_kitchen", (0.45, ky1 - 0.33, 0.865), (0.36, 0.2, 0.002), "sink_basin", collide=False)
  b.box("f1_kitchen", (-0.6, ky1 - 0.32, 0.875), (0.3, 0.22, 0.015), "metal_dark", collide=False)  # gas stove
  A.kitchen_bits(v1, kx0, ky1)
  vbox(b, f, (kx0, ky1 - 0.35, 1.45), (kx0 + 1.6, ky1, 2.15), "cabinet_kitchen")  # wall cupboard
  seg(b, "f1_tile", "x", kx0, kx1, ky1, ky1 - 0.01, 0.86, 1.45, "tile_wall_kitchen", collide=False)
  # retro fridge
  vbox(b, f, (kx0, 6.7, 0.0), (kx0 + 0.62, 7.35, 1.55), "appliance_cream")
  v1.box((kx0 + 0.62, 6.78, 0.95), (kx0 + 0.64, 6.82, 1.3), "black")
  col(b, f, kx0, 6.7, kx0 + 0.62, 7.35, 1.55)
  pendant(b, v1, f, 0.6, 7.4, SLAB0, w=0.4, h=0.3, drop=0.4)
  # noren curtain over the kitchen entrance (visual only, above head height for the LiDAR band)
  A.noren(v1, (-1.2 + 0.6) / 2, YC1 - TI - 0.02, 2.06, 1.7, 0.55, "kitchen", face=S)
  A.noren(v1, -3.6, YC1 - TI - 0.02, 2.0, 1.1, 0.5, "yu", face=S)

  # --- DINING -------------------------------------------------------------------------------------
  dx0, dx1, dy0, dy1 = XKD, XR - TE, YC1 + TI, YB - TE
  dtx, dty = 4.6, 7.45
  vbox(b, f, (dtx - 0.8, dty - 0.45, 0.7), (dtx + 0.8, dty + 0.45, 0.74), "wood_dark_table")
  for sx in (-1, 1):
    for sy in (-1, 1):
      vbox(b, f, (dtx + sx * 0.72 - 0.03, dty + sy * 0.37 - 0.03, 0.0), (dtx + sx * 0.72 + 0.03, dty + sy * 0.37 + 0.03, 0.7), "wood_dark_table")
      col(b, f, dtx + sx * 0.72 - 0.03, dty + sy * 0.37 - 0.03, dtx + sx * 0.72 + 0.03, dty + sy * 0.37 + 0.03, 0.7)
  col(b, f, dtx - 0.8, dty - 0.45, dtx + 0.8, dty + 0.45, 0.04, z=0.7)
  for sx in (-0.4, 0.4):  # benches
    for sy in (-1, 1):
      y = dty + sy * 0.72
      vbox(b, f, (dtx + sx - 0.36, y - 0.16, 0.42), (dtx + sx + 0.36, y + 0.16, 0.46), "wood_dark_table")
      vbox(b, f, (dtx + sx - 0.33, y - 0.13, 0.0), (dtx + sx + 0.33, y + 0.13, 0.42), "wood_dark_furn")
      col(b, f, dtx + sx - 0.36, y - 0.16, dtx + sx + 0.36, y + 0.16, 0.46)
  A.dinner(v1, dtx, dty, 0.74)
  tansu(b, v1, f, dx1 - 0.45, 6.3, dx1, 8.4, 1.75, "-x")  # dish cabinet
  pendant(b, v1, f, dtx, dty, SLAB0, w=0.5, h=0.3, drop=0.6)
  ceiling(b, f, XL + TE, YF + TE, XR - TE, YB - TE, SLAB0 - 0.003)

  # =========================================================================================
  # FLOOR 2
  # =========================================================================================
  f = "f2"
  z2 = F2
  # slab (f2_: cut away while the robot is downstairs), with the stair void
  void = (XL + TE, Y2F, XST - TI, YC0)
  slab = [((XL - TE, YF - TE), (XR + TE, Y2F)), ((XL - TE, Y2F), (void[0], YB + TE)), ((void[2], Y2F), (XR + TE, YB + TE)),
          ((void[0], YC0), (void[2], YB + TE))]
  for (x0, y0), (x1, y1) in slab:
    b.box_minmax("f2_floor", (x0, y0, SLAB0), (x1, y1, z2), "light_oak_floor")
  fin(XST + TI, Y2F + TE, XB12 - TI, YC0 - TI, "tatami", floor="f2")  # bedroom 1 (east of the stair well wall)
  fin(XB12 + TI, Y2F + TE, X2R - TE, YC0 - TI, "tatami", floor="f2")  # bedroom 2
  fin(XL + TE, YC1 + TI, XB3 - TI, YB - TE, "tatami", floor="f2")  # bedroom 3
  fin(XWS + TI, YC1 + TI, X2R - TE, YB - TE, "tatami", floor="f2")  # study
  fin(XB3 + TI, YC1 + TI, XWS - TI, YB - TE, "tile_floor_wc", floor="f2")
  fin(XL + 0.0, YF + 0.06, X2R, Y2F - TE, "light_oak_balcony", top=0.012, floor="f2")

  wall(b, v2, f, "x", Y2F, XL - TE, XST, ext=-1, siding=False)
  bays(b, v2, f, "x", Y2F, [XST, -4.5, -2.7, XB12, 1.2, 3.3, X2R], ["glass", "glass", "open", "glass", "open", "open"], ext=-1)
  wall(b, v2, f, "y", XL, Y2F + TE, YB - TE, ext=-1, ops=[(6.3, 8.1, "window", "glass")], siding=False)
  wall(b, v2, f, "x", YB, XL - TE, X2R + TE, ext=1, siding=False,
       ops=[(-6.3, -3.6, "window", "glass"), (-1.35, -0.45, "high", "glass"), (1.2, 4.5, "window", "glass")])
  wall(b, v2, f, "y", X2R, Y2F + TE, YB - TE, ext=1, siding=False, ops=[(2.25, 3.75, "window", "glass"), (6.6, 8.1, "window", "glass")])
  wall(b, v2, f, "y", XST, Y2F + TE, YC0 - TI)  # stair well | bedroom 1
  wall(b, v2, f, "y", XB12, Y2F + TE, YC0 - TI, ops=[(2.1, 4.0, "fusuma", "fusuma")])
  wall(b, v2, f, "x", YC0, XST + TI, X2R - TE, ops=[(-2.6, -1.1, "door"), (1.5, 3.0, "door")])
  wall(b, v2, f, "x", YC1, XL + TE, X2R - TE, ops=[(-5.4, -3.9, "door"), (-1.45, -0.35, "door"), (1.2, 2.7, "door")])
  wall(b, v2, f, "y", XB3, YC1 + TI, YB - TE)
  wall(b, v2, f, "y", XWS, YC1 + TI, YB - TE)
  # guard at the stair head (the flight arrives from -y into the corridor at x -7.2..-6.3)
  b.box_minmax("f2_rail", (XST - 0.03, YC0 - 0.02, z2), (XST + 0.03, YC0 + 0.6, z2 + 0.9), "wood_dark_post")
  ceiling(b, f, XL + TE, Y2F + TE, X2R - TE, YB - TE, z2 + H2 - 0.05)

  # --- balcony railing (front + ends) ----------------------------------------------------------
  ry = YF + 0.08
  for (p, q) in (((XL, ry), (X2R, ry)), ((XL, ry), (XL, Y2F - TE)), ((X2R, ry), (X2R, Y2F - TE))):
    x0, y0 = min(p[0], q[0]) - 0.04, min(p[1], q[1]) - 0.04
    x1, y1 = max(p[0], q[0]) + 0.04, max(p[1], q[1]) + 0.04
    b.box_minmax("f2_rail", (x0, y0, z2 + 0.82), (x1, y1, z2 + 0.88), "wood_dark_post", collide=False)
    b.box_minmax("f2_rail", (x0 + 0.01, y0 + 0.01, z2 + 0.012), (x1 - 0.01, y1 - 0.01, z2 + 0.08), "wood_dark_post", collide=False)
    b.box_minmax("f2_railcol", (x0, y0, z2), (x1, y1, z2 + 1.0), "collider", group=1)
    L_ = math.hypot(q[0] - p[0], q[1] - p[1])
    n = max(2, int(L_ / 0.12))
    for i in range(n + 1):
      t = i / n
      x, y = p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t
      v2.box((x - 0.014, y - 0.014, z2 + 0.08), (x + 0.014, y + 0.014, z2 + 0.82), "timber")
    for i in range(int(L_ / 1.8) + 1):
      t = min(1.0, i * 1.8 / L_)
      x, y = p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t
      b.box_minmax("f2_rail", (x - 0.045, y - 0.045, z2), (x + 0.045, y + 0.045, z2 + 0.95), "wood_dark_post", collide=False)
  # balcony: telescope at the east end, a low bench at the west end, mosquito coil, lantern
  A.telescope(b, v2, f, X2R - 0.55, 0.75, z2)
  vbox(b, f, (XL + 0.15, 0.35, z2), (XL + 0.6, 1.45, z2 + 0.4), "wood_dark_furn")
  col(b, f, XL + 0.15, 0.35, XL + 0.6, 1.45, 0.4)
  A.katori_buta(v2, XL + 0.37, 1.0, z2 + 0.4)
  A.uchiwa(v2, XL + 0.32, 0.6, z2 + 0.4, 0.4)

  # --- BEDROOM 1 (west, three futons) ------------------------------------------------------------
  for x, cov in ((-5.75, "fabric_cover_pink"), (-4.65, "fabric_cover_yellow"), (-3.55, "fabric_cover_blue")):
    futon(b, f, x, 3.2, "y", cov)
  andon(b, v2, f, XB12 - TI - 0.3, YC0 - TI - 0.3)
  A.suitcase(b, v2, f, XB12 - TI - 0.55, Y2F + TE + 0.5)
  pendant(b, v2, f, -3.6, 3.15, z2 + H2 - 0.05, w=0.5, h=0.3, drop=0.4)

  # --- BEDROOM 2 (sea view, two futons + zaisu by the balcony) -------------------------------------
  for x, cov in ((-0.3, "fabric_cover_green"), (0.8, "fabric_cover_navy")):
    futon(b, f, x, 3.25, "y", cov)
  for x in (3.8, 4.7):
    A.zaisu(b, v2, f, x, 2.75, yaw=S)
  low_table(b, v2, f, 4.25, 3.6, 0.9, 0.6, h=0.32)
  A.barley_tea(v2, 4.25, 3.6, z2 + 0.32)
  andon(b, v2, f, X2R - TE - 0.3, YC0 - TI - 0.3)
  pendant(b, v2, f, 2.25, 3.15, z2 + H2 - 0.05, w=0.5, h=0.3, drop=0.4)

  # --- BEDROOM 3 (back, futons folded in the open oshiire) -----------------------------------------
  b3x0, b3x1 = XL + TE, XB3 - TI
  vbox(b, f, (b3x0, YB - TE - 0.85, z2), (b3x0 + 1.8, YB - TE, z2 + 0.75), "cabinet_kiri")  # oshiire lower
  vbox(b, f, (b3x0, YB - TE - 0.85, z2 + 0.75), (b3x0 + 1.8, YB - TE, z2 + 0.8), "wood_dark_furn")
  col(b, f, b3x0, YB - TE - 0.85, b3x0 + 1.8, YB - TE, 2.2)
  vbox(b, f, (b3x0, YB - TE - 0.85, z2 + 2.1), (b3x0 + 1.8, YB - TE, z2 + 2.2), "cabinet_kiri")
  for k, cov in enumerate(("fabric_cover_blue", "fabric_futon", "fabric_cover_pink", "fabric_futon", "fabric_cover_green")):
    vbox(b, f, (b3x0 + 0.1, YB - TE - 0.8, z2 + 0.8 + k * 0.16), (b3x0 + 1.7, YB - TE - 0.05, z2 + 0.95 + k * 0.16), cov)
  low_table(b, v2, f, -4.0, 6.7, 0.9, 0.5, h=0.33)
  zabuton(b, f, -4.0, 6.25, "fabric_zabuton_red")
  A.mirror_stand(v2, -2.3, 8.5, z2)
  pendant(b, v2, f, -4.4, 7.4, z2 + H2 - 0.05, w=0.5, h=0.3, drop=0.4)

  # --- WASHROOM (upstairs) --------------------------------------------------------------------------
  wsx0, wsx1 = XB3 + TI, XWS - TI
  vbox(b, f, (wsx0, YB - TE - 0.5, z2), (wsx1, YB - TE, z2 + 0.82), "cabinet_kitchen")
  vbox(b, f, (wsx0, YB - TE - 0.52, z2 + 0.82), (wsx1, YB - TE, z2 + 0.86), "ceramic_white")
  col(b, f, wsx0, YB - TE - 0.5, wsx1, YB - TE, 0.86)
  b.box("f2_furn", ((wsx0 + wsx1) / 2, YB - TE - 0.006, z2 + 1.45), (0.5, 0.005, 0.35), "metal_steel", collide=False, group=2)

  # --- STUDY ----------------------------------------------------------------------------------------
  stx0, stx1 = XWS + TI, X2R - TE
  low_table(b, v2, f, 2.85, YB - TE - 0.45, 1.5, 0.6, h=0.35)  # writing desk under the window
  zabuton(b, f, 2.85, YB - TE - 1.1, "fabric_zabuton_indigo")
  A.desk_bits(v2, 2.85, YB - TE - 0.45, z2 + 0.35)
  for x0 in (stx0, stx0 + 0.95):
    tansu(b, v2, f, x0, YC1 + TI, x0 + 0.9, YC1 + TI + 0.38, 1.8, "+y")
  andon(b, v2, f, stx1 - 0.3, YC1 + TI + 0.35)
  pendant(b, v2, f, 2.7, 7.4, z2 + H2 - 0.05, w=0.5, h=0.3, drop=0.4)

  # =========================================================================================
  # OUTSIDE
  # =========================================================================================
  world = ('    <geom name="ground" type="plane" size="200 200 0.1" material="collider" group="0"/>\n')
  # hill: heightfield collider (drawn by the terrain glTF)
  hf = A.hill_field(foot_y)
  world += f'    <geom name="hill" type="hfield" hfield="hill" pos="{hf["cx"]} {hf["cy"]} 0" material="collider" group="0"/>\n'
  extra_assets = (f'    <hfield name="hill" nrow="{hf["nrow"]}" ncol="{hf["ncol"]}" size="{hf["rx"]} {hf["ry"]} {hf["zmax"]:.3f} 0.5" '
                  f'elevation="{hf["elev"]}"/>\n')
  terrain = A.build_terrain(out / "terrain", shore_y, foot_y, LEVEL, hf)

  # invisible boundary: along the water, the hill foot and the rocky points at x = +-27
  def fence(p, q, h=0.6, t=0.15):
    L_ = math.hypot(q[0] - p[0], q[1] - p[1])
    yaw = math.atan2(q[1] - p[1], q[0] - p[0])
    b.box("fence", ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2, h / 2), (L_ / 2 + t, t, h / 2), "collider", yaw=yaw, group=1)
  XB = 27.0
  xs = np.linspace(-XB, XB, 19)
  for x0, x1 in zip(xs, xs[1:]):
    fence((x0, shore_y(x0) + 0.75), (x1, shore_y(x1) + 0.75))
    fence((x0, foot_y(x0) - 0.4), (x1, foot_y(x1) - 0.4))
  fence((-XB, shore_y(-XB) + 0.75), (-XB, foot_y(-XB) - 0.4))
  fence((XB, shore_y(XB) + 0.75), (XB, foot_y(XB) - 0.4))
  for rx, ry, rr in terrain["rock_colliders"]:
    b.cyl("rock", (rx, ry, 0.6), rr, 0.6, "collider", group=1)
  for px, py in terrain["pines"]:
    b.cyl("tree_trunk", (px, py, 1.5), 0.2, 1.5, "collider", group=1)

  fest = A.build_festival(out / "festival", b)

  # trees at the hill foot (decor draws them)
  rng = random.Random(5)
  broad, conifer = [], []
  x = -40.0
  while x < 40:
    y = foot_y(x) + rng.uniform(0.6, 3.5)
    if not (-9 < x < 9 and y < 13.6):
      (conifer if rng.random() < 0.3 else broad).append([round(x, 2), round(y, 2)])
    x += rng.uniform(2.6, 4.2)
  for x, y in broad + conifer:
    b.cyl("tree_trunk", (x, y, 1.5), 0.16, 1.5, "collider", group=1)

  # =========================================================================================
  # shell (roofs + upper facade), house details, write
  # =========================================================================================
  A.build_shell(out / "shell", dict(XL=XL, XR=XR, YF=YF, YB=YB, X2R=X2R, Y2F=Y2F, XST=XST, XG=XG, YENG=YENG, F2=F2, H2=H2,
                                    SLAB0=SLAB0, TE=TE, XB12=XB12))
  (props_dir / "house_f1").mkdir(parents=True, exist_ok=True)
  (props_dir / "house_f2").mkdir(parents=True, exist_ok=True)
  n1 = v1.write(props_dir / "house_f1" / "house_f1.gltf", images)
  n2 = v2.write(props_dir / "house_f2" / "house_f2.gltf", images)
  b.props += [
    {"url": "terrain/terrain.gltf", "pos": [0, 0, 0], "yaw": 0, "scale": 1, "floor": "out"},
    {"url": "festival/festival.gltf", "pos": [0, 0, 0], "yaw": 0, "scale": 1, "floor": "out"},
    {"url": "props/house_f1/house_f1.gltf", "pos": [0, 0, 0], "yaw": 0, "scale": 1, "floor": "f1"},
    {"url": "props/house_f2/house_f2.gltf", "pos": [0, 0, 0], "yaw": 0, "scale": 1, "floor": "f2"},
  ]
  b.write(out, extra_world=world, extra_assets=extra_assets)

  # =========================================================================================
  # regions + labels
  # =========================================================================================
  def rect(x0, y0, x1, y1):
    return [[round(x0, 3), round(y0, 3)], [round(x1, 3), round(y0, 3)], [round(x1, 3), round(y1, 3)], [round(x0, 3), round(y1, 3)]]

  def reg(id_, label, floor, poly, wp, yaw, tags, pin=None):
    return dict(id=id_, label=label, floor=floor, polygon=poly, waypoint=dict(x=wp[0], y=wp[1], yaw=round(yaw, 4)),
                tags=tags, _pin=pin or wp)

  beach_poly = [[-XB, shore_y(-XB) + 0.8], [-XB, -3.0], [XB, -3.0], [XB, shore_y(XB) + 0.8]]
  beach_poly = [[round(p[0], 2), round(p[1], 2)] for p in beach_poly]
  def pose(x, y, yaw):
    return dict(x=round(x, 3), y=round(y, 3), yaw=round(yaw, 4))

  def stair_flight():
    """Annotated-map data for the classical navigator's stair traversal (src/nav/stairs.ts).
    Clear width runs from the west wall to the stringer wall. entry: where a robot on that floor
    lines up to start the flight (on the centre line, facing it); exit: where it stops after
    arriving on that floor from the other one. Upstairs that is well clear of the stair head
    (rail and drop) so the planner has room, and short of the corridor wall. rise / run / nosing
    are the flight's geometry (the kumiko tread finish overhangs 15 mm): navigation compares them
    with the range each walking policy handles (catalog.ts `stairs.limits`)."""
    x0, x1 = XL + TE, XST - TI
    cx = (x0 + x1) / 2
    return dict(
      width=round(x1 - x0, 3), risers=STEPS, rise=round(RISE, 4), run=RUN, nosing=0.015, height=F2,
      flight=dict(bottom=[round(cx, 3), round(STAIR_Y0, 3)], top=[round(cx, 3), STAIR_Y1]),
      floors={
        "f1": dict(entry=pose(cx, STAIR_Y0 - 0.5, N), exit=pose(cx, STAIR_Y0 - 0.4, S)),
        "f2": dict(entry=pose(cx, STAIR_Y1 + 0.55, S), exit=pose(cx, STAIR_Y1 + 0.65, N)),
      })

  regions = [
    reg("genkan", "Genkan (entrance)", "f1", rect(XL, YF, XG, YDOMA), (-5.6, 0.75), N, ["room", "entry"]),
    reg("stairs_bottom", "Stairs (bottom)", "f1", rect(XL, YDOMA, XST, YC0), (-6.75, 1.1), N, ["stairs"]),
    reg("entry_hall", "Entry hall", "f1", rect(XST, YDOMA, XG, YC0), (-5.4, 2.8), N, ["corridor", "entry"]),
    reg("zashiki", "Main tatami room (zashiki)", "f1", rect(XG, YF, XT, YC0), (-3.3, 0.6), E, ["room", "living", "tatami"], (-1.35, 2.0)),
    reg("tsuginoma", "Second tatami room", "f1", rect(XT, YF, XR, YC0), (3.0, 1.0), E, ["room", "living", "tatami"], (4.5, 2.0)),
    reg("engawa", "Veranda (engawa)", "f1", rect(XG, YENG, XR, YF), (1.8, -0.85), E, ["outdoor", "veranda"]),
    reg("corridor", "Corridor", "f1", rect(XL, YC0, XR, YC1), (0.0, 5.17), E, ["corridor"]),
    reg("bath", "Bath (ofuro)", "f1", rect(XL, YC1, XBA, YB), (-5.4, 6.9), W_, ["room", "bathroom"], (-5.8, 7.6)),
    reg("changing_room", "Changing room", "f1", rect(XBA, YC1, XCH, YB), (-3.6, 6.8), N, ["room", "bathroom"]),
    reg("toilet", "Toilet", "f1", rect(XCH, YC1, XWC, YB), (-2.1, 6.6), N, ["room", "bathroom"]),
    reg("kitchen", "Kitchen", "f1", rect(XWC, YC1, XKD, YB), (0.6, 7.0), N, ["room", "kitchen"]),
    reg("dining_room", "Dining room", "f1", rect(XKD, YC1, XR, YB), (3.2, 6.4), N, ["room", "dining"], (4.6, 7.45)),
    reg("beach", "Beach", "f1", beach_poly, (-1.5, -6.5), S, ["outdoor", "beach"], (-4.0, -7.0)),
    reg("shoreline", "Water's edge", "f1",
        [[round(x, 2), round(shore_y(x) + 0.8, 2)] for x in np.linspace(-20, 20, 9)] +
        [[round(x, 2), round(shore_y(x) + 3.5, 2)] for x in np.linspace(20, -20, 9)],
        (2.0, shore_y(2.0) + 2.0), S, ["outdoor", "beach", "water"]),
    reg("food_stalls", "Food stalls (yatai)", "f1", rect(8.6, -5.6, 17.0, -1.6), (12.5, -5.0), N, ["outdoor", "festival", "food"]),
    reg("garden_path", "Garden path", "f1", rect(-7.6, -3.0, -4.6, 0.0), (-6.0, -2.2), N, ["outdoor", "path"]),
    reg("east_garden", "East garden", "f1", rect(XR, -1.6, 18.0, 11.0), (9.0, 5.2), W_, ["outdoor", "garden"]),
    reg("shrine", "Shrine (torii)", "f1", rect(13.0, 5.5, 18.5, 11.5), (fest["torii"][0], fest["torii"][1] - 1.6), N, ["outdoor", "shrine"],
        (fest["torii"][0], fest["torii"][1] + 1.0)),
    reg("west_garden", "Pine grove", "f1", rect(-XB, -3.0, XL, 12.0), (-12.0, 2.0), N, ["outdoor", "garden"]),
    reg("back_yard", "Back yard", "f1", rect(XL, YB, XR, 12.5), (0.0, 10.6), E, ["outdoor"]),
    reg("rocks_west", "West rocks", "f1", rect(-XB, -10.0, -20.0, -3.0), (-19.0, -6.5), W_, ["outdoor", "rocks"]),
    reg("rocks_east", "East rocks", "f1", rect(20.0, -10.0, XB, -3.0), (19.0, -6.5), E, ["outdoor", "rocks"]),
    # floor 2
    reg("stairs_top", "Stairs (top)", "f2", rect(XL, YC0, XST, YC1), (-6.75, 5.17), E, ["stairs"]),
    reg("corridor_2", "Upstairs corridor", "f2", rect(XST, YC0, X2R, YC1), (-1.5, 5.17), E, ["corridor"]),
    reg("bedroom_1", "West bedroom", "f2", rect(XST, Y2F, XB12, YC0), (-1.85, 3.3), S, ["room", "bedroom", "tatami"], (-4.0, 3.2)),
    reg("bedroom_2", "Sea-view bedroom", "f2", rect(XB12, Y2F, X2R, YC0), (2.25, 3.3), S, ["room", "bedroom", "tatami"], (2.25, 3.0)),
    reg("balcony", "Balcony", "f2", rect(XL, YF, X2R, Y2F), (1.0, 0.9), S, ["outdoor", "balcony", "view"]),
    reg("bedroom_3", "Back bedroom", "f2", rect(XL, YC1, XB3, YB), (-4.6, 7.6), N, ["room", "bedroom", "tatami"]),
    reg("washroom_2", "Upstairs washroom", "f2", rect(XB3, YC1, XWS, YB), (-0.9, 6.8), N, ["room", "bathroom"]),
    reg("study", "Study", "f2", rect(XWS, YC1, X2R, YB), (2.0, 7.2), N, ["room", "office", "tatami"], (2.85, 7.5)),
  ]
  door_ = lambda a, b_, p, **kw: dict(**{"from": a, "to": b_}, type=kw.pop("type", "door"), point=[round(p[0], 3), round(p[1], 3)],
                                      traversable=kw.pop("traversable", True), **kw)
  connections = [
    door_("garden_path", "genkan", (-6.0, YF)),
    door_("genkan", "entry_hall", (-5.4, YDOMA), type="open"),
    door_("genkan", "stairs_bottom", (-6.75, YDOMA), type="open"),
    door_("entry_hall", "zashiki", (XG, 2.85), type="sliding_door"),
    door_("entry_hall", "corridor", (-5.4, YC0), type="open"),
    door_("zashiki", "tsuginoma", (XT, 1.8), type="sliding_door"),
    door_("zashiki", "corridor", (0.15, YC0), type="sliding_door"),
    door_("tsuginoma", "corridor", (4.35, YC0), type="sliding_door"),
    door_("zashiki", "engawa", (-1.35, YF), type="open"),
    door_("tsuginoma", "engawa", (2.7, YF), type="open"),
    door_("engawa", "beach", (1.8, YENG), type="open"),
    door_("engawa", "garden_path", (XG, -0.8), type="open"),
    door_("corridor", "changing_room", (-3.6, YC1), type="sliding_door"),
    door_("changing_room", "bath", (XBA, 7.2), type="sliding_door"),
    door_("corridor", "toilet", (-2.1, YC1)),
    door_("corridor", "kitchen", (-0.3, YC1), type="open"),
    door_("corridor", "dining_room", (4.2, YC1), type="open"),
    door_("kitchen", "dining_room", (XKD, 7.4), type="open"),
    door_("corridor", "east_garden", (XR, 5.17), type="door"),
    door_("garden_path", "beach", (-6.0, -3.0), type="open"),
    door_("beach", "shoreline", (0.0, shore_y(0) + 0.8), type="open"),
    door_("beach", "food_stalls", (12.5, -5.6), type="open"),
    door_("east_garden", "food_stalls", (12.5, -1.6), type="open"),
    door_("east_garden", "shrine", (15.0, 5.5), type="open"),
    door_("east_garden", "back_yard", (XR, 11.0), type="open"),
    door_("west_garden", "back_yard", (XL, 11.0), type="open"),
    door_("west_garden", "garden_path", (-7.6, -1.5), type="open"),
    door_("beach", "west_garden", (-12.0, -3.0), type="open"),
    door_("beach", "east_garden", (9.0, -3.0), type="open"),
    door_("beach", "rocks_west", (-20.0, -6.5), type="open"),
    door_("beach", "rocks_east", (20.0, -6.5), type="open"),
    door_("stairs_bottom", "stairs_top", (-6.75, 3.0), type="stairs", traversable=False, stairs=stair_flight(),
          note=STAIR_NOTE),
    door_("stairs_top", "corridor_2", (XST, 5.17), type="open"),
    door_("corridor_2", "bedroom_1", (-1.85, YC0), type="sliding_door"),
    door_("corridor_2", "bedroom_2", (2.25, YC0), type="sliding_door"),
    door_("bedroom_1", "balcony", (-1.8, Y2F), type="open"),
    door_("bedroom_2", "balcony", (2.25, Y2F), type="open"),
    door_("corridor_2", "bedroom_3", (-4.65, YC1), type="sliding_door"),
    door_("corridor_2", "washroom_2", (-0.9, YC1), type="sliding_door"),
    door_("corridor_2", "study", (1.95, YC1), type="sliding_door"),
  ]
  pins = {r["id"]: r.pop("_pin") for r in regions}
  regions_doc = {
    "format": "robot-playground/regions@1",
    "scene": SID,
    "frame": "world",
    "units": "meters",
    "source": "Traditional two-storey Japanese seaside house on a sandy cove (original layout, see attribution/beach_villa.md)",
    "floors": [{"id": "f1", "label": "Ground floor", "z": 0.0}, {"id": "f2", "label": "Upper floor", "z": F2}],
    "regions": regions,
    "connections": connections,
  }
  write_atomic(out / "regions.json", json.dumps(regions_doc, indent=2))
  labels = {
    "format": "robot-playground/labels@1",
    "scene": SID,
    "source": "Operator name pins: one point (roughly the middle of the room) and a name per room, placed on the robot's map. "
              "Room extents and doorways are worked out from the SLAM map at run time (src/agent/roomMap.ts).",
    "floor_labels": {"f1": "Ground floor", "f2": "Upper floor"},
    "floors": {fl: [dict(id=r["id"], label=r["label"], point=[round(pins[r["id"]][0], 2), round(pins[r["id"]][1], 2)], tags=r["tags"])
                    for r in regions if r["floor"] == fl] for fl in ("f1", "f2")},
  }
  write_atomic(out / "labels.json", json.dumps(labels, indent=1))

  # =========================================================================================
  # scene.json
  # =========================================================================================
  fp = [[XL - 0.2, YENG - 0.3], [XR + 0.2, YENG - 0.3], [XR + 0.2, YB + 0.2], [XL - 0.2, YB + 0.2]]
  foot_strip = ([[round(x, 2), round(foot_y(x) - 3.2, 2)] for x in np.linspace(-26.5, 26.5, 23)] +
                [[round(x, 2), round(foot_y(x) + 1.5, 2)] for x in np.linspace(26.5, -26.5, 23)])
  tx_, ty_ = fest["torii"]
  shrine_fp = [[tx_ - 1.3, ty_ - 0.6], [tx_ + 1.3, ty_ - 0.6], [tx_ + 1.3, ty_ + 5.0], [tx_ - 1.3, ty_ + 5.0]]
  approach = [[tx_ - 0.7, -1.2], [tx_ + 0.7, -1.2], [tx_ + 0.7, ty_], [tx_ - 0.7, ty_]]
  MOON_AZ, MOON_EL = -112, 11
  decor = [
    {"kind": "nightsky", "stars": 3200, "radius": 1150, "seed": 3,
     "moon": {"azimuth": MOON_AZ, "elevation": MOON_EL, "size": 2.6, "color": "#fff1d6"}},
    {"kind": "sea", "shore": [[round(x, 2), round(shore_y(x), 3)] for x in np.linspace(-70, 70, 57)], "level": LEVEL,
     "shallow": "#1a6c72", "deep": "#0a2a55", "sky": "#0b1440", "skyHorizon": "#24356c", "foam": "#e6f0ff",
     "moonColor": "#fff0d0",
     "moon": [round(math.cos(math.radians(MOON_EL)) * math.cos(math.radians(MOON_AZ)), 4),
              round(math.cos(math.radians(MOON_EL)) * math.sin(math.radians(MOON_AZ)), 4), round(math.sin(math.radians(MOON_EL)), 4)]},
    {"kind": "fireworks", "area": [[-40, -240], [90, -160]], "height": [45, 85], "interval": [0.7, 1.8], "seed": 11,
     "level": LEVEL, "indoor": [[XL - 0.5, YENG - 0.5], [XR + 0.5, YB + 0.5]], "indoorFlash": 0.2},
    {"kind": "shell", "url": "shell/shell.gltf", "footprint": fp, "z": 1.0, "margin": 0.8},
    {"kind": "grass", "polygon": foot_strip, "exclude": [fp, shrine_fp], "density": 26, "height": 0.3,
     "colors": ["#22382a", "#4f6a48", "#6f7a5a"], "seed": 4},
    {"kind": "grass", "polygon": [[7.9, -1.2], [19.8, -1.2], [19.8, 12.4], [7.9, 12.4]], "exclude": [shrine_fp, approach],
     "density": 30, "height": 0.18, "colors": ["#253c2c", "#4c6646", "#6a7458"], "seed": 5},
    {"kind": "grass", "polygon": [[-7.0, 9.5], [7.0, 9.5], [7.0, 12.4], [-7.0, 12.4]], "density": 30, "height": 0.16,
     "colors": ["#253c2c", "#4c6646", "#6a7458"], "seed": 6},
    {"kind": "bushes", "polygon": foot_strip, "exclude": [fp, shrine_fp], "density": 0.06, "scale": [0.6, 1.3], "seed": 7,
     "tint": "#6f8fa8"},
    {"kind": "bushes", "points": [[-8.4, 1.6], [-8.6, 5.8], [-8.3, 8.6], [7.9, 8.8], [-7.9, -1.0], [19.2, 2.2], [9.0, -0.6]],
     "scale": [0.6, 1.0], "seed": 8, "tint": "#6f8fa8"},
    {"kind": "trees", "points": broad, "scale": [0.95, 1.3], "species": "broadleaf", "seed": 61, "tint": "#6f8fa8"},
    {"kind": "trees", "points": conifer, "scale": [1.0, 1.35], "species": "conifer", "seed": 62, "tint": "#6f8fa8"},
  ]
  warm = "#ffc98a"
  scene = {
    "id": SID,
    "mjcf": "scene.xml",
    "assets": [],
    "regions": "regions.json",
    "spawn": {"g1": {"pos": [-1.5, -6.0, 0], "yaw": round(N, 4)}, "go2": {"pos": [-1.5, -6.0, 0], "yaw": round(N, 4)}},
    "cutaway": {"prefix": "f2_", "floor": "f2", "showAboveZ": F2 - 0.5},
    "camera": {"distance": 4.2, "height": 5.0},
    "props": b.props,
    "decor": decor,
    "sky": False,
    # moonlight: the renderer's sun comes from the sea side, dim and cool
    "sun": {"intensity": 0.55, "color": "#7fa0f0"},
    "exposure": 1.0,
    "ambient": 0.18,
    "ambientColor": ["#5873c4", "#161c36"],
    "skyGradient": [[90, "#02040f"], [50, "#07103a"], [22, "#142266"], [8, "#2a3a8a"], [2, "#4a4a96"], [0, "#5a4f98"],
                    [-5, "#101838"], [-90, "#05070f"]],
    "fog": {"color": "#232c66", "near": 140, "far": 1000},
    "viewDistance": 1500,
    "lights": [
      {"type": "point", "pos": [-1.35, 2.0, 2.2], "color": warm, "intensity": 4.5, "distance": 7.5},  # zashiki
      {"type": "point", "pos": [4.5, 2.0, 2.2], "color": warm, "intensity": 3.8, "distance": 6.5},  # tsugi-no-ma
      {"type": "point", "pos": [2.6, 7.4, 2.2], "color": "#ffd8a8", "intensity": 4.5, "distance": 7.5},  # kitchen + dining
      {"type": "point", "pos": [-5.4, 3.0, 2.2], "color": warm, "intensity": 2.3, "distance": 5.5},  # genkan, hall, corridor W
      {"type": "point", "pos": [-4.6, 7.4, 2.2], "color": "#ffdcb4", "intensity": 2.3, "distance": 5},  # bath + changing
      {"type": "point", "pos": [-1.0, 3.2, F2 + 2.0], "color": warm, "intensity": 5.5, "distance": 8},  # front bedrooms
      {"type": "point", "pos": [-1.0, 7.4, F2 + 2.0], "color": warm, "intensity": 4.2, "distance": 7.5},  # back rooms
      {"type": "point", "pos": [4.0, 5.0, F2 + 2.0], "color": warm, "intensity": 4.0, "distance": 7},  # east rooms
      {"type": "point", "pos": [12.5, -2.8, 2.4], "color": "#ff9a4a", "intensity": 18, "distance": 12},  # food stalls
      {"type": "point", "pos": [1.0, -2.6, 2.6], "color": "#ff9440", "intensity": 11, "distance": 11},  # lanterns along the engawa
      {"type": "point", "pos": [-7.0, -3.2, 2.6], "color": "#ff9440", "intensity": 6, "distance": 9},  # lantern string W
      {"type": "point", "pos": [5.5, -3.2, 2.6], "color": "#ff9440", "intensity": 6, "distance": 9},  # lantern string E
      {"type": "point", "pos": [fest["torii"][0], fest["torii"][1] + 1.6, 1.2], "color": "#ffc070", "intensity": 4, "distance": 6},  # toro
    ],
  }
  write_atomic(out / "scene.json", json.dumps(scene, indent=1))
  size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
  ncol = sum(1 for g in b.geoms if 'contype="0"' not in g)
  print(f"{SID}: {len(b.geoms)} geoms ({ncol} colliding), {len(b.props)} props, details {n1 / 1e3:.0f}+{n2 / 1e3:.0f} KB, "
        f"{size / 1e6:.2f} MB, {len(regions)} regions, {len(decor)} decor items")


if __name__ == "__main__":
  build_beach_villa()
