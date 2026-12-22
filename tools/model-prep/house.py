"""House scene: Sears "The Magnolia" (Honor Bilt No. 2089, 1921 catalog, public domain).

Run via:  uv run python scenes.py --only house

Plan: 40 ft x 36 ft main block (12.2 m x 11.0 m), full-width front porch, sun room on the right.
World frame: +x = plan right, +y = plan rear (street is at -y). See attribution/house.md for the
source and how the plan was adapted for the robots.

Every furniture model is a CC0 Poly Haven glTF (props/<id>/), placed with its footprint centred
and an invisible box collider. Fixtures that have no good CC0 model (kitchen units, bathroom
fixtures, beds 2-3, rugs) are built from primitives with the contract materials.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from scene_lib import OUT, PropLibrary, SceneBuilder, lint_overlaps, write_atomic

PI = math.pi
E, N, W_, S = 0.0, PI / 2, PI, -PI / 2  # facing directions (world): +x, +y, -x, -y

H1 = 2.6  # wall height
F2 = 3.0  # upper floor level
SLAB = 0.2  # upper slab thickness (2.8 .. 3.0)
TE = 0.1  # exterior wall half thickness
TI = 0.06  # interior wall half thickness
DOOR_H, WIN_SILL, WIN_HEAD, OPEN_H = 2.1, 0.9, 2.1, 2.3

# --- plan lines (metres). Main block x [XL, XR], y [YF, YB]. --------------------------------
XL, XR, YF, YB = -7.2, 5.0, -4.8, 6.2
XK = -2.85  # kitchen / pantry | stair hall ; upstairs left rooms | hall
XD = -2.25  # dining | reception hall
XH = 0.0  # hall | living, den ; upstairs hall | right rooms
XS = -1.7  # stair flight inner edge (flight between XK and XS)
YDN = -0.7  # dining, reception | pantry, stair hall
YKP = 1.2  # pantry | kitchen
YNK = 1.6  # living | nook (colonnade)
YDEN = 3.5  # nook | den ; top of the stairs
YRH = 4.8  # rear hall | rear porch, lav
XRP = -1.6  # rear porch | lav
STAIR_Y0, STAIR_Y1, STEPS = -0.6, YDEN, 16
SUN = (XR, -4.2, 8.05, 0.2)  # sun room x0, y0, x1, y1
PORCH_Y = -7.8  # front edge of the porch
OPEN_Y0 = 0.6  # upstairs stair opening y range [OPEN_Y0, STAIR_Y1]

WALLS: list[dict] = []  # lint rectangles for walls


# =============================================================================================
# Walls, windows, doors
# =============================================================================================

def _seg_box(b, name, axis, c, a0, a1, t0, t1, z0, z1, mat, floor, collide=True, lint=True):
  """Box covering [a0,a1] along the wall axis and [t0,t1] across it (absolute coords)."""
  if a1 - a0 < 1e-3 or z1 - z0 < 1e-3:
    return
  if axis == "x":
    lo, hi = (a0, min(t0, t1), z0), (a1, max(t0, t1), z1)
  else:
    lo, hi = (min(t0, t1), a0, z0), (max(t0, t1), a1, z1)
  b.box_minmax(name, lo, hi, mat, collide=collide)
  if lint and collide:
    WALLS.append(dict(name=f"{name}@{(lo[0] + hi[0]) / 2:.2f},{(lo[1] + hi[1]) / 2:.2f}", floor=floor,
                      cx=(lo[0] + hi[0]) / 2, cy=(lo[1] + hi[1]) / 2, hx=(hi[0] - lo[0]) / 2,
                      hy=(hi[1] - lo[1]) / 2, yaw=0.0, z0=z0, z1=z1))


def wall(b, floor, axis, c, a0, a1, ops=(), ext=0, mat="wall_paint", h=H1, t=None):
  """Wall along `axis` ('x': runs along x at y=c; 'y': along y at x=c) from a0 to a1.

  ops: (s0, s1, kind) openings; kind = door | window | tall (low-sill window) | open | french.
  ext: 0 = interior wall (one box, wall_paint both sides); +1/-1 = exterior wall whose outside
  is toward +/- of the cross axis: two layers, `facade` outside and `mat` inside."""
  z0 = F2 if floor == "f2" else 0.0
  name = f"{floor}_wall"
  if ext:
    th = t or TE
    layers = [(c, c + ext * th, "facade"), (c - ext * th, c, mat)]
  else:
    th = t or TI
    layers = [(c - th, c + th, mat)]
  cuts = sorted(ops)
  for t0, t1, m in layers:
    pos = a0
    for s0, s1, kind in cuts:
      _seg_box(b, name, axis, c, pos, s0, t0, t1, z0, z0 + h, m, floor)
      head = {"door": DOOR_H, "french": DOOR_H, "window": WIN_HEAD, "tall": 2.2, "open": OPEN_H}[kind]
      _seg_box(b, name, axis, c, s0, s1, t0, t1, z0 + head, z0 + h, m, floor, lint=False)
      if kind in ("window", "tall"):
        sill = WIN_SILL if kind == "window" else 0.45
        _seg_box(b, name, axis, c, s0, s1, t0, t1, z0, z0 + sill, m, floor)
      pos = s1
    _seg_box(b, name, axis, c, pos, a1, t0, t1, z0, z0 + h, m, floor)
  full = (th if ext else th) + 0.02
  for s0, s1, kind in cuts:
    if kind in ("window", "tall"):
      sill = WIN_SILL if kind == "window" else 0.45
      head = WIN_HEAD if kind == "window" else 2.2
      lo_t, hi_t = (c - full, c + full) if not ext else (min(c - ext * TE, c + ext * TE) - 0.04, max(c - ext * TE, c + ext * TE) + 0.04)
      # sill board, glass, mullion + transom
      _seg_box(b, f"{floor}_win", axis, c, s0 - 0.05, s1 + 0.05, lo_t, hi_t, z0 + sill - 0.04, z0 + sill, "cabinet_trim", floor, collide=False)
      _seg_box(b, f"{floor}_win", axis, c, s0, s1, c - 0.01, c + 0.01, z0 + sill, z0 + head, "glass", floor, collide=False)
      mid = (s0 + s1) / 2
      _seg_box(b, f"{floor}_win", axis, c, mid - 0.025, mid + 0.025, c - 0.03, c + 0.03, z0 + sill, z0 + head, "cabinet_trim", floor, collide=False)
      tz = z0 + sill + (head - sill) * 0.68
      _seg_box(b, f"{floor}_win", axis, c, s0, s1, c - 0.03, c + 0.03, tz - 0.025, tz + 0.025, "cabinet_trim", floor, collide=False)
      # frame
      for a in (s0, s1 - 0.05):
        _seg_box(b, f"{floor}_win", axis, c, a, a + 0.05, c - 0.035, c + 0.035, z0 + sill, z0 + head, "cabinet_trim", floor, collide=False)
      _seg_box(b, f"{floor}_win", axis, c, s0, s1, c - 0.035, c + 0.035, z0 + head - 0.05, z0 + head, "cabinet_trim", floor, collide=False)
    if kind == "french":  # glazed double doors standing open against the jambs (visual)
      pass


def door_leaf(b, floor, axis, c, s0, s1, side, hinge="lo", width=None):
  """An open door leaf standing perpendicular to the wall at one jamb, swung into `side`
  (+1/-1 across the wall). It collides, so robots walk around it, not through it."""
  z0 = F2 if floor == "f2" else 0.0
  w = width or min(0.85, s1 - s0)
  a = s0 + 0.02 if hinge == "lo" else s1 - 0.06
  t0 = c + side * (TI + 0.01)
  t1 = c + side * (TI + 0.01 + w)
  _seg_box(b, f"{floor}_door", axis, c, a, a + 0.04, t0, t1, z0, z0 + 2.05, "wood_dark", floor, collide=True, lint=False)


# =============================================================================================
# Primitive furniture and fixtures
# =============================================================================================

def bed(b, props, floor, x, y, face, w=1.6, l=2.1, duvet="fabric_duvet", label="bed"):
  """Double bed: headboard at the back, `face` points from headboard to foot."""
  z0 = F2 if floor == "f2" else 0.0
  c, s = math.cos(face), math.sin(face)

  def at(along, across):  # local (along = toward foot, across = right) -> world
    return x + c * along - s * across, y + s * along + c * across

  yaw = face
  hx, hy = l / 2, w / 2
  pre = f"{floor}_furn"
  b.box(pre, (*at(0, 0), z0 + 0.17), (hx, hy, 0.13), "wood_dark", yaw=yaw, collide=False)  # frame
  b.box(pre, (*at(0.02, 0), z0 + 0.41), (hx - 0.05, hy - 0.04, 0.11), "fabric_white", yaw=yaw, collide=False)  # mattress
  b.box(pre, (*at(0.28, 0), z0 + 0.53), (hx - 0.3, hy - 0.01, 0.025), duvet, yaw=yaw, collide=False)  # duvet
  b.box(pre, (*at(hx - 0.04, 0), z0 + 0.34), (0.03, hy, 0.21), duvet, yaw=yaw, collide=False)  # duvet drape at foot
  for k in (-1, 1):
    b.box(pre, (*at(-hx + 0.3, k * w / 4.2), z0 + 0.58), (0.17, w / 4.6, 0.06), "fabric_white", yaw=yaw, collide=False)
  b.box(pre, (*at(-hx - 0.04, 0), z0 + 0.6), (0.04, hy + 0.04, 0.6), "wood_dark", yaw=yaw, collide=False)  # headboard
  b.box(f"{floor}_prop", (*at(-0.02, 0), z0 + 0.3), (hx + 0.02, hy, 0.3), "collider", yaw=yaw, group=1)
  props.footprints.append(dict(name=label, floor=floor, cx=at(-0.02, 0)[0], cy=at(-0.02, 0)[1], hx=hx + 0.06, hy=hy + 0.04,
                               yaw=yaw, z0=z0, z1=z0 + 1.2))


def rug(b, floor, x0, y0, x1, y1, mat="fabric_rug"):
  z0 = F2 if floor == "f2" else 0.0
  b.box_minmax(f"{floor}_rug", (x0, y0, z0 + 0.006), (x1, y1, z0 + 0.018), mat, collide=False)


def base_run(b, props, floor, x0, y0, x1, y1, label, top="marble", sink=None, hob=None, uppers=None):
  """Kitchen base cabinets (0.86 m) with a 4 cm worktop (0.9 m). `sink`/`hob` = (x, y) centres."""
  z0 = F2 if floor == "f2" else 0.0
  pre = f"{floor}_kitchen"
  b.box_minmax(pre, (x0 + 0.03, y0 + 0.03, z0), (x1 - 0.03, y1 - 0.03, z0 + 0.1), "wood_dark_kick", collide=False)
  b.box_minmax(pre, (x0, y0, z0 + 0.1), (x1, y1, z0 + 0.86), "cabinet")
  b.box_minmax(pre, (x0 - 0.02, y0 - 0.02, z0 + 0.86), (x1 + 0.02, y1 + 0.02, z0 + 0.9), top, collide=False)
  props.footprints.append(dict(name=label, floor=floor, cx=(x0 + x1) / 2, cy=(y0 + y1) / 2, hx=(x1 - x0) / 2,
                               hy=(y1 - y0) / 2, yaw=0.0, z0=z0, z1=z0 + 0.9))
  if sink:
    sx, sy = sink
    b.box(pre, (sx, sy, z0 + 0.895), (0.36, 0.22, 0.008), "metal_steel", collide=False)
    b.box(pre, (sx, sy, z0 + 0.888), (0.32, 0.19, 0.008), "metal_dark", collide=False)
  if hob:
    hx_, hy_ = hob
    b.box(pre, (hx_, hy_, z0 + 0.905), (0.3, 0.28, 0.006), "metal_dark", collide=False)


def upper_run(b, floor, x0, y0, x1, y1):
  z0 = F2 if floor == "f2" else 0.0
  b.box_minmax(f"{floor}_kitchen", (x0, y0, z0 + 1.45), (x1, y1, z0 + 2.15), "cabinet", collide=False)


def tile_wainscot(b, floor, axis, c, a0, a1, side, h=1.2, mat="tile_wall"):
  """Thin tile layer on one face of a wall (side = +1/-1 across the wall)."""
  z0 = F2 if floor == "f2" else 0.0
  t0 = c + side * TI
  _seg_box(b, f"{floor}_tile", axis, c, a0, a1, t0, t0 + side * 0.012, z0, z0 + h, mat, floor, collide=False, lint=False)


def bathtub(b, props, floor, x0, y0, x1, y1, label="bathtub"):
  z0 = F2 if floor == "f2" else 0.0
  pre = f"{floor}_bath"
  t = 0.07
  b.box_minmax(pre, (x0, y0, z0), (x1, y1, z0 + 0.12), "marble_white")
  for lo, hi in (((x0, y0), (x0 + t, y1)), ((x1 - t, y0), (x1, y1)), ((x0, y0), (x1, y0 + t)), ((x0, y1 - t), (x1, y1))):
    b.box_minmax(pre, (*lo, z0 + 0.12), (*hi, z0 + 0.56), "marble_white", collide=False)
  b.box_minmax(pre, (x0 + t, y0 + t, z0 + 0.12), (x1 - t, y1 - t, z0 + 0.36), "water", collide=False)
  b.box_minmax(f"{floor}_prop", (x0, y0, z0), (x1, y1, z0 + 0.56), "collider", group=1)
  props.footprints.append(dict(name=label, floor=floor, cx=(x0 + x1) / 2, cy=(y0 + y1) / 2, hx=(x1 - x0) / 2,
                               hy=(y1 - y0) / 2, yaw=0.0, z0=z0, z1=z0 + 0.56))


def toilet(b, props, floor, x, y, face, label="toilet"):
  """Toilet with its tank against the wall behind; `face` = direction the user faces."""
  z0 = F2 if floor == "f2" else 0.0
  c, s = math.cos(face), math.sin(face)

  def at(a, d=0.0):
    return x + c * a - s * d, y + s * a + c * d

  pre = f"{floor}_bath"
  b.box(pre, (*at(0.05), z0 + 0.2), (0.25, 0.18, 0.2), "marble_white", yaw=face, collide=False)  # bowl
  b.box(pre, (*at(0.07), z0 + 0.41), (0.24, 0.19, 0.015), "wood_dark", yaw=face, collide=False)  # seat
  b.box(pre, (*at(-0.25), z0 + 0.6), (0.1, 0.22, 0.2), "marble_white", yaw=face, collide=False)  # tank
  b.box(f"{floor}_prop", (*at(-0.03), z0 + 0.4), (0.33, 0.22, 0.4), "collider", yaw=face, group=1)
  props.footprints.append(dict(name=label, floor=floor, cx=at(-0.03)[0], cy=at(-0.03)[1], hx=0.33, hy=0.22, yaw=face, z0=z0, z1=z0 + 0.8))


def vanity(b, props, floor, x, y, face, w=0.9, d=0.5, label="vanity", basins=1):
  """Sink vanity with its back to the wall; mirror on the wall above."""
  z0 = F2 if floor == "f2" else 0.0
  c, s = math.cos(face), math.sin(face)

  def at(a, dd=0.0):
    return x + c * a - s * dd, y + s * a + c * dd

  pre = f"{floor}_bath"
  b.box(pre, (*at(0), z0 + 0.43), (d / 2, w / 2, 0.43), "cabinet_vanity", yaw=face)
  b.box(pre, (*at(0), z0 + 0.88), (d / 2 + 0.01, w / 2 + 0.01, 0.02), "marble", yaw=face, collide=False)
  for k in range(basins):
    off = 0 if basins == 1 else (k - 0.5) * w / 2
    b.box(pre, (*at(0.02, off), z0 + 0.9), (0.16, 0.2, 0.012), "marble_white", yaw=face, collide=False)
    b.box(pre, (*at(-d / 2 + 0.06, off), z0 + 0.98), (0.02, 0.02, 0.08), "metal_steel", yaw=face, collide=False)
  b.box(pre, (*at(-d / 2 + 0.008), z0 + 1.55), (0.008, w / 2 - 0.05, 0.4), "glass_mirror", yaw=face, collide=False)
  props.footprints.append(dict(name=label, floor=floor, cx=x, cy=y, hx=d / 2, hy=w / 2, yaw=face, z0=z0, z1=z0 + 0.9))


def column(b, x, y, r, z0, z1, floor):
  b.cyl(f"{floor}_column", (x, y, (z0 + z1) / 2), r, (z1 - z0) / 2, "facade_trim")
  b.box(f"{floor}_column", (x, y, z0 + 0.06), (r + 0.06, r + 0.06, 0.06), "facade_trim", collide=False)
  b.box(f"{floor}_column", (x, y, z1 - 0.07), (r + 0.07, r + 0.07, 0.07), "facade_trim", collide=False)


def balustrade(b, prefix, x0, y0, x1, y1, z0, h=0.9, mat="facade_trim"):
  """Straight railing between two points (axis aligned), with balusters every ~0.25 m."""
  horiz = abs(x1 - x0) > abs(y1 - y0)
  if horiz:
    b.box_minmax(prefix, (min(x0, x1), y0 - 0.06, z0 + h - 0.06), (max(x0, x1), y0 + 0.06, z0 + h), mat)
    b.box_minmax(prefix, (min(x0, x1), y0 - 0.05, z0), (max(x0, x1), y0 + 0.05, z0 + 0.1), mat)
    n = max(2, int(abs(x1 - x0) / 0.28))
    for i in range(1, n):
      xx = min(x0, x1) + abs(x1 - x0) * i / n
      b.box(prefix, (xx, y0, z0 + h / 2), (0.025, 0.025, h / 2 - 0.06), mat, collide=False)
  else:
    b.box_minmax(prefix, (x0 - 0.06, min(y0, y1), z0 + h - 0.06), (x0 + 0.06, max(y0, y1), z0 + h), mat)
    b.box_minmax(prefix, (x0 - 0.05, min(y0, y1), z0), (x0 + 0.05, max(y0, y1), z0 + 0.1), mat)
    n = max(2, int(abs(y1 - y0) / 0.28))
    for i in range(1, n):
      yy = min(y0, y1) + abs(y1 - y0) * i / n
      b.box(prefix, (x0, yy, z0 + h / 2), (0.025, 0.025, h / 2 - 0.06), mat, collide=False)


# =============================================================================================

MATERIALS = {
  # floors
  "grass": "0.62 0.72 0.5 1",
  "wood_floor": "0.93 0.86 0.76 1",
  "wood_floor_hall": "0.86 0.76 0.64 1",
  "tile_floor": "0.93 0.92 0.9 1",
  "tile_floor_sun": "0.92 0.7 0.58 1",
  "tile_floor_bath": "0.9 0.92 0.94 1",
  "carpet": "0.86 0.83 0.77 1",
  "carpet_blue": "0.72 0.78 0.86 1",
  "carpet_sage": "0.78 0.83 0.74 1",
  # walls
  "facade": "0.97 0.96 0.92 1",
  "facade_trim": "1 1 0.98 1",
  "wall_paint": "0.95 0.93 0.88 1",
  "wall_paint_sage": "0.8 0.85 0.76 1",
  "wall_paint_blue": "0.8 0.86 0.92 1",
  "wall_paint_rose": "0.94 0.85 0.8 1",
  "wall_brick": "0.85 0.62 0.52 1",
  "tile_wall": "0.96 0.97 0.97 1",
  "cabinet_trim": "0.98 0.98 0.96 1",
  "glass": "0.75 0.86 0.92 0.3",
  "glass_mirror": "0.85 0.9 0.95 0.9",
  # furniture / fixtures
  "wood_dark": "0.62 0.46 0.34 1",
  "wood_dark_kick": "0.3 0.24 0.2 1",
  "cabinet": "0.88 0.9 0.86 1",
  "cabinet_vanity": "0.55 0.62 0.68 1",
  "marble": "0.95 0.94 0.92 1",
  "marble_white": "1 1 1 1",
  "metal_steel": "0.85 0.86 0.88 1",
  "metal_dark": "0.12 0.12 0.13 1",
  "fabric_white": "0.97 0.96 0.94 1",
  "fabric_duvet": "0.62 0.7 0.78 1",
  "fabric_duvet_sage": "0.68 0.75 0.62 1",
  "fabric_duvet_rose": "0.86 0.68 0.64 1",
  "fabric_rug": "0.72 0.55 0.45 1",
  "fabric_rug_blue": "0.45 0.55 0.66 1",
  "fabric_rug_cream": "0.9 0.86 0.78 1",
  "fabric_rug_green": "0.56 0.64 0.5 1",
  "water": "0.7 0.85 0.95 0.6",
  # outside
  "concrete": "0.86 0.85 0.82 1",
  "paving": "0.82 0.78 0.72 1",
  "gravel": "0.85 0.82 0.76 1",
  "asphalt": "0.4 0.4 0.42 1",
  "deck_wood": "0.75 0.62 0.5 1",
  "dirt": "0.55 0.45 0.36 1",
  "stone": "0.7 0.68 0.64 1",
  "cabinet_fence": "0.98 0.98 0.96 1",
  # alpha must be > 0: MuJoCo ray casts (LiDAR, depth) skip alpha-0 geoms; the renderer skips this material by name
  "collider": "0 0 0 0.002",
}


def build_house(kaykit: Path | None = None, models: Path | None = None) -> None:
  WALLS.clear()
  b = SceneBuilder("house")
  for k, v in MATERIALS.items():
    b.mat(k, v)
  props_dir = OUT / "house" / "props"
  props = PropLibrary(kaykit, props_dir, models=models or props_dir)
  place = props.place_model
  world = '    <geom name="ground" type="plane" size="60 60 0.1" material="grass" group="0"/>\n'

  # ---------------------------------------------------------------------------------------
  # Ground floor: finishes (visual layers over the ground plane, which does the colliding)
  # ---------------------------------------------------------------------------------------
  def floor1(x0, y0, x1, y1, mat, top=0.007):
    # Room finishes sit 3 mm above the base wood floor so overlapping slabs never z-fight.
    b.box_minmax("f1_floor", (x0, y0, 0.0), (x1, y1, top), mat, collide=False)

  floor1(XL, YF, XR, YB, "wood_floor", top=0.004)  # base: living, dining, den, halls
  floor1(XL + TE, YDN, XK, YB - TE, "tile_floor")  # pantry + kitchen
  floor1(XRP, YRH, XH, YB, "tile_floor_bath")  # lav
  floor1(XK, YDN, XH, YRH, "wood_floor_hall")  # stair hall + rear hall
  floor1(XD, YF, XH, YDN, "wood_floor_hall")  # reception hall
  floor1(SUN[0], SUN[1], SUN[2], SUN[3], "tile_floor_sun")
  # front porch: concrete slab 2 cm proud of the lawn (robots step over it)
  b.box_minmax("porch", (XL - 0.1, PORCH_Y, 0.0), (XR + 0.1, YF - TE, 0.02), "concrete")
  b.box_minmax("f1_floor", (XL, YF - TE, 0.0), (XR, YF - 0.001, 0.004), "wood_floor_hall", collide=False)  # under the front wall / door sill
  b.box_minmax("porch_floor", (XK + 0.3, PORCH_Y + 0.05, 0.02), (XH - 0.3, YF - TE, 0.024), "paving", collide=False)
  # rear porch (under the upstairs deck)
  b.box_minmax("porch", (XK, YRH, 0.0), (XRP, YB + 0.6, 0.02), "concrete")

  # ---------------------------------------------------------------------------------------
  # Ground floor walls
  # ---------------------------------------------------------------------------------------
  f = "f1"
  # front (street) wall: dining windows, front door, living windows
  wall(b, f, "x", YF, XL - TE, XR + TE, ops=[(-6.3, -5.1, "window"), (-4.4, -3.2, "window"), (-1.65, -0.6, "door"),
                                              (1.0, 2.2, "window"), (2.9, 4.1, "window")], ext=-1)
  # left wall: dining (2 narrow), pantry, kitchen (sink), breakfast booth
  wall(b, f, "y", XL, YF + TE, YB - TE, ops=[(-4.25, -3.45, "window"), (-1.95, -1.15, "window"), (3.35, 4.3, "window")], ext=-1)
  # rear wall: booth window, kitchen window, [rear porch opening], den windows
  wall(b, f, "x", YB, XL - TE, XK, ops=[(-6.55, -5.65, "window"), (-4.4, -3.5, "window")], ext=1)
  wall(b, f, "x", YB, XRP, XR + TE, ops=[(1.0, 2.0, "window"), (3.0, 4.0, "window")], ext=1)
  # right wall: sun room french doors, nook window, den window
  wall(b, f, "y", XR, YF + TE, YB - TE, ops=[(-3.6, -1.6, "french"), (2.1, 3.0, "window"), (4.3, 5.3, "window")], ext=1)
  # rear porch side walls (facade on the porch side)
  wall(b, f, "y", XK, YRH, YB + TE, ext=1)
  wall(b, f, "y", XRP, YRH, YB + TE, ext=-1)
  # interior
  wall(b, f, "y", XD, YF + TE, YDN, ops=[(-3.4, -2.2, "open")], mat="wall_paint_sage")  # dining | reception
  wall(b, f, "y", XH, YF + TE, YDN + TI, ops=[(-3.4, -2.2, "french")])  # reception | living
  wall(b, f, "y", XH, YDN + TI, YDEN)  # stair hall | living (stairs side is XK)
  wall(b, f, "x", YDN, XL + TE, XD + TI, ops=[(-4.6, -3.6, "door")], mat="wall_paint_sage")  # dining | pantry
  wall(b, f, "x", YDN, XD + TI, XH - TI, ops=[(XD + TI, XH - TI, "open")])  # reception | stair hall (cased opening)
  wall(b, f, "y", XK, YDN, YRH, ops=[(3.6, 4.6, "door")])  # pantry+kitchen | stair hall + rear hall
  wall(b, f, "x", YKP, XL + TE, XK - TI, ops=[(-6.0, -5.0, "door")])  # pantry | kitchen
  wall(b, f, "x", YRH, XK - TI, XH + TI, ops=[(-2.75, -1.75, "door"), (-1.4, -0.45, "door")])  # rear hall | porch, lav
  wall(b, f, "y", XH, YDEN, YB - TE, ops=[(3.65, 4.7, "door")])  # rear hall, lav | den
  wall(b, f, "x", YDEN, XH + TI, XR - TE)  # nook | den
  # colonnade between living room and nook: short returns + two columns
  _seg_box(b, "f1_wall", "x", YNK, XH + TI, XH + 0.45, YNK - TI, YNK + TI, 0.0, H1, "wall_paint", "f1")
  _seg_box(b, "f1_wall", "x", YNK, XR - 0.45, XR - TE, YNK - TI, YNK + TI, 0.0, H1, "wall_paint", "f1")
  _seg_box(b, "f1_wall", "x", YNK, XH + 0.45, XR - 0.45, YNK - TI, YNK + TI, 2.25, H1, "wall_paint", "f1", lint=False)
  for cx in (XH + 0.6, XR - 0.6):
    column(b, cx, YNK, 0.1, 0.0, 2.25, "f1")
  # door leaves (open, visual)
  door_leaf(b, f, "y", XK, 3.6, 4.6, side=-1, hinge="hi")  # kitchen door swings into kitchen
  door_leaf(b, f, "x", YRH, -1.4, -0.45, side=1, hinge="lo")  # lav door swings into the lav (keeps the rear hall clear)
  door_leaf(b, f, "y", XH, 3.65, 4.7, side=1, hinge="hi")  # den
  door_leaf(b, f, "x", YDN, -4.6, -3.6, side=1, hinge="lo")  # pantry door swings into pantry
  # front door: leaf open against the reception hall's right wall
  door_leaf(b, f, "x", YF + TE - TI, -1.65, -0.6, side=1, hinge="hi")

  # --- stairs: straight flight along the stair hall's left wall, rising toward the rear -----
  run = (STAIR_Y1 - STAIR_Y0) / STEPS
  rise = F2 / STEPS
  for i in range(STEPS):
    y0 = STAIR_Y0 + i * run
    top = (i + 1) * rise
    pre = "f2_stairs" if top > H1 else "stairs"
    b.box_minmax(pre, (XK + TI, y0, 0.0 if top <= H1 else top - 0.45), (XS, y0 + run + 0.02, top), "wood_dark")
    # tread nosing
    b.box_minmax(pre + "_nose", (XK + TI, y0 + run - 0.01, top - 0.02), (XS + 0.015, y0 + run + 0.03, top + 0.005), "wood_dark", collide=False)
  # stringer (closed side panel, painted) up to the slab underside only
  for i in range(STEPS):
    top = (i + 1) * rise
    if top > 2.6:
      break
    y0 = STAIR_Y0 + i * run
    b.box_minmax("stairs_side", (XS, y0, 0.0), (XS + 0.03, y0 + run + 0.02, top - 0.03), "cabinet_trim")
  # handrail (sloped) + newel post
  ang = math.atan2(rise, run)
  n_rail = 13
  y_mid = STAIR_Y0 + n_rail * run / 2
  z_mid = n_rail * rise / 2 + 0.9
  b.box("stairs_rail", (XS + 0.015, y_mid, z_mid), (0.03, (n_rail * run) / 2 / math.cos(ang), 0.03), "wood_dark",
        euler=(ang, 0.0, 0.0), collide=False)
  for i in range(0, n_rail, 2):
    yy = STAIR_Y0 + (i + 0.5) * run
    zt = (i + 1) * rise
    b.box("stairs_rail", (XS + 0.015, yy, zt + 0.45), (0.018, 0.018, 0.45), "cabinet_trim", collide=False)
  b.box("stairs_rail", (XS + 0.015, STAIR_Y0 + 0.1, 0.55), (0.06, 0.06, 0.55), "wood_dark")  # newel

  # ---------------------------------------------------------------------------------------
  # Upper floor slab (collides) with the stair opening, plus finishes
  # ---------------------------------------------------------------------------------------
  zt = F2
  z_b = zt - SLAB
  slab = [
    ((XL - TE, YF - TE), (XR + TE, OPEN_Y0)),
    ((XL - TE, OPEN_Y0), (XK, STAIR_Y1)),
    ((XS, OPEN_Y0), (XR + TE, STAIR_Y1)),
    ((XL - TE, STAIR_Y1), (XR + TE, YB + TE)),
  ]
  for (x0, y0), (x1, y1) in slab:
    b.box_minmax("f2_floor", (x0, y0, z_b), (x1, y1, zt), "wood_floor_hall")

  def floor2(x0, y0, x1, y1, mat):
    b.box_minmax("f2_finish", (x0, y0, zt), (x1, y1, zt + 0.004), mat, collide=False)

  floor2(XH, YF, XR, -0.5, "carpet")  # master
  floor2(XL, YF, XK, -1.4, "carpet_sage")  # bedroom 2
  floor2(XH, -0.5, XR, 3.6, "carpet_blue")  # bedroom 3
  floor2(XL, 1.8, XK, YB, "wood_floor")  # study
  floor2(XL, -1.4, XK, 1.8, "tile_floor_bath")  # family bath
  floor2(XH, 3.6, XR, YB, "tile_floor_bath")  # bath 2
  floor2(XK, YRH, XH, YB + TE, "deck_wood")  # rear deck
  # sun room roof (visual flat roof with balustrade; not reachable)
  b.box_minmax("f2_sunroof", (SUN[0], SUN[1] - 0.1, z_b + 0.1), (SUN[2] + 0.1, SUN[3] + 0.1, zt - 0.05), "facade_trim")
  balustrade(b, "f2_rail", SUN[0] + 0.1, SUN[1], SUN[2], SUN[1], zt - 0.05, h=0.8)
  balustrade(b, "f2_rail", SUN[2], SUN[1], SUN[2], SUN[3], zt - 0.05, h=0.8)
  balustrade(b, "f2_rail", SUN[0] + 0.1, SUN[3], SUN[2], SUN[3], zt - 0.05, h=0.8)
  # porch roof = upstairs terrace (walkable from the hall's balcony door)
  b.box_minmax("f2_porchroof", (XL - 0.1, PORCH_Y, z_b), (XR + 0.1, YF - TE, zt), "facade_trim")
  b.box_minmax("f2_porchroof", (XL, PORCH_Y + 0.1, zt), (XR, YF - TE, zt + 0.004), "deck_wood", collide=False)
  balustrade(b, "f2_rail", XL - 0.05, PORCH_Y + 0.08, XR + 0.05, PORCH_Y + 0.08, zt)
  balustrade(b, "f2_rail", XL - 0.02, PORCH_Y + 0.08, XL - 0.02, YF - TE, zt)
  balustrade(b, "f2_rail", XR + 0.02, PORCH_Y + 0.08, XR + 0.02, YF - TE, zt)
  # rear deck railing
  balustrade(b, "f2_rail", XK, YB + 0.06, XH, YB + 0.06, zt)
  # stair opening railing (arrival side y = STAIR_Y1 stays open)
  balustrade(b, "f2_rail", XS + 0.03, OPEN_Y0, XS + 0.03, STAIR_Y1, zt)
  balustrade(b, "f2_rail", XK + TI, OPEN_Y0 + 0.03, XS + 0.03, OPEN_Y0 + 0.03, zt)

  # ---------------------------------------------------------------------------------------
  # Upper floor walls
  # ---------------------------------------------------------------------------------------
  f = "f2"
  wall(b, f, "x", YF, XL - TE, XR + TE, ops=[(-6.3, -5.1, "window"), (-4.4, -3.2, "window"), (-1.65, -0.6, "french"),
                                              (1.0, 2.2, "window"), (2.9, 4.1, "window")], ext=-1)
  wall(b, f, "y", XL, YF + TE, YB - TE, ops=[(-0.4, 0.6, "window"), (3.1, 4.2, "window")], ext=-1)
  wall(b, f, "x", YB, XL - TE, XK + TI, ops=[(-4.7, -3.6, "window")], ext=1)
  wall(b, f, "x", YB, XH - TI, XR + TE, ops=[(1.1, 2.1, "window"), (3.1, 4.1, "window")], ext=1)
  wall(b, f, "y", XR, YF + TE, YB - TE, ops=[(-0.1, 0.6, "window"), (2.5, 3.2, "window")], ext=1)
  # around the rear deck: room side walls + the landing's rear wall with a french door
  wall(b, f, "x", YRH, XK + TI, XH - TI, ops=[(-1.95, -0.9, "french")], ext=1)
  wall(b, f, "y", XK, YRH, YB + TE, ext=1)
  wall(b, f, "y", XH, YRH, YB + TE, ext=-1)
  # interior
  wall(b, f, "y", XK, YF + TE, YRH, ops=[(-2.6, -1.6, "door"), (-1.25, -0.3, "door"), (3.6, 4.6, "door")])
  wall(b, f, "y", XH, YF + TE, YRH, ops=[(-1.6, -0.6, "door"), (1.0, 2.0, "door"), (3.7, 4.7, "door")])
  wall(b, f, "x", -1.4, XL + TE, XK - TI)  # bedroom 2 | bath
  wall(b, f, "x", 1.8, XL + TE, XK - TI)  # bath | study
  wall(b, f, "x", -0.5, XH + TI, XR - TE, mat="wall_paint_blue")  # master | bedroom 3
  wall(b, f, "x", 3.6, XH + TI, XR - TE)  # bedroom 3 | bath 2
  door_leaf(b, f, "y", XK, -2.6, -1.6, side=-1, hinge="lo")
  door_leaf(b, f, "y", XK, -1.25, -0.3, side=-1, hinge="hi")
  door_leaf(b, f, "y", XK, 3.6, 4.6, side=-1, hinge="hi")
  door_leaf(b, f, "y", XH, -1.6, -0.6, side=1, hinge="hi")
  door_leaf(b, f, "y", XH, 1.0, 2.0, side=1, hinge="lo")
  door_leaf(b, f, "y", XH, 3.7, 4.7, side=1, hinge="hi")

  # tiles in the bathrooms (wainscot) and the lav
  for axis, c, a0, a1, side in (("y", XL + TE - TI, -1.4 + TI, 1.8 - TI, 1), ("x", 1.8, XL + TE, XK - TI, -1),
                                ("x", -1.4, XL + TE, XK - TI, 1), ("y", XK, -1.4 + TI, -1.25, -1), ("y", XK, -0.3, 1.8 - TI, -1)):
    tile_wainscot(b, "f2", axis, c, a0, a1, side)
  for axis, c, a0, a1, side in (("x", YB - TE + TI, XH + TI, XR - TE, -1), ("y", XR - TE + TI, 3.6 + TI, YB - TE, -1),
                                ("x", 3.6, XH + TI, XR - TE, 1), ("y", XH, 3.6 + TI, 3.7, 1), ("y", XH, 4.7, YRH, 1),
                                ("y", XH + TE - TI, YRH, YB - TE, 1)):
    tile_wainscot(b, "f2", axis, c, a0, a1, side)
  for axis, c, a0, a1, side in (("x", YB - TE + TI, XRP + TI, XH - TI, -1), ("y", XH, YRH + TI, YB - TE, -1), ("y", XRP, YRH + TI, YB - TE, 1)):
    tile_wainscot(b, "f1", axis, c, a0, a1, side)

  # ---------------------------------------------------------------------------------------
  # Front porch: portico columns, terrace columns, balustrade
  # ---------------------------------------------------------------------------------------
  for cx in (-2.95, -2.35, 0.15, 0.75):  # tall portico columns (two storeys)
    column(b, cx, PORCH_Y + 0.3, 0.17, 0.02, z_b, "f1")
    column(b, cx, PORCH_Y + 0.3, 0.17, zt, zt + 2.55, "f2")
  b.box_minmax("f2_portico", (-3.25, PORCH_Y + 0.05, zt + 2.55), (1.05, PORCH_Y + 0.55, zt + 2.85), "facade_trim")
  for cx in (XL + 0.15, -5.0, 2.8, XR - 0.15):  # single-storey terrace columns
    column(b, cx, PORCH_Y + 0.2, 0.13, 0.02, z_b, "f1")
  balustrade(b, "porch_rail", XL + 0.3, PORCH_Y + 0.2, -5.15, PORCH_Y + 0.2, 0.02, h=0.8)
  balustrade(b, "porch_rail", -4.85, PORCH_Y + 0.2, -3.15, PORCH_Y + 0.2, 0.02, h=0.8)
  balustrade(b, "porch_rail", 0.95, PORCH_Y + 0.2, 2.65, PORCH_Y + 0.2, 0.02, h=0.8)
  balustrade(b, "porch_rail", 2.95, PORCH_Y + 0.2, XR - 0.3, PORCH_Y + 0.2, 0.02, h=0.8)
  balustrade(b, "porch_rail", XL + 0.15, PORCH_Y + 0.35, XL + 0.15, YF - TE, 0.02, h=0.8)
  balustrade(b, "porch_rail", XR - 0.15, PORCH_Y + 0.35, XR - 0.15, YF - TE, 0.02, h=0.8)
  WALLS.extend([
    dict(name="porch_rail_l", floor="f1", cx=-6.1, cy=PORCH_Y + 0.2, hx=1.1, hy=0.06, yaw=0, z0=0, z1=0.8),
    dict(name="porch_rail_r", floor="f1", cx=3.9, cy=PORCH_Y + 0.2, hx=1.0, hy=0.06, yaw=0, z0=0, z1=0.8),
  ])

  # sun room: glazed walls on three sides (low sills), roof slab above is f2 (cutaway)
  sx0, sy0, sx1, sy1 = SUN
  wall(b, "f1", "x", sy0, sx0 + TE, sx1 + TE, ops=[(5.5, 6.45, "tall"), (6.65, 7.6, "tall")], ext=-1)
  wall(b, "f1", "x", sy1, sx0 + TE, sx1 + TE, ops=[(5.5, 6.45, "tall"), (6.65, 7.6, "tall")], ext=1)
  wall(b, "f1", "y", sx1, sy0, sy1, ops=[(-3.8, -2.85, "tall"), (-2.6, -1.65, "tall"), (-1.4, -0.45, "tall")], ext=1)

  # ---------------------------------------------------------------------------------------
  # FURNITURE — ground floor
  # ---------------------------------------------------------------------------------------
  f = "f1"
  # Reception hall: grandfather clock, runner, mirror + side table
  rug(b, f, -1.6, -4.45, -0.6, -1.2, "fabric_rug_blue")
  place(b, "vintage_grandfather_clock_01", XD + TI + 0.22, -1.25, 0, E, f)
  place(b, "ornate_mirror_01", XH - TI - 0.015, -1.3, 1.25, W_, f, collide=False, lint=False)
  place(b, "painted_wooden_nightstand", XH - TI - 0.26, -1.3, 0, W_, f, label="hall table")

  # Living room: seating group facing the fireplace in the nook
  rug(b, f, 1.05, -1.15, 3.95, 1.15, "fabric_rug")
  place(b, "sofa_02", 2.5, -0.85, 0, N, f, label="sofa")
  place(b, "modern_coffee_table_01", 2.5, 0.32, 0, E, f, label="coffee table")
  place(b, "ArmChair_01", 0.65, 0.35, 0, E, f, label="armchair L")
  place(b, "ArmChair_01", 4.35, 0.35, 0, W_, f, label="armchair R")
  place(b, "modern_wooden_cabinet", 2.5, YF + TE + 0.27, 0, N, f, label="sideboard")
  place(b, "potted_plant_02", XH + TI + 0.4, YF + TE + 0.4, 0, N, f, label="plant living SW")
  place(b, "potted_plant_02", XR - TE - 0.4, YF + TE + 0.4, 0, N, f, label="plant living SE")
  place(b, "hanging_picture_frame_02", XH + TI + 0.017, -0.4, 1.3, E, f, collide=False, lint=False)
  place(b, "fancy_picture_frame_01", 2.5, YF + TE + 0.012, 1.3, N, f, collide=False, lint=False, label="art living")
  # Nook: fireplace (brick) on the den wall, built-in window seats
  b.box_minmax("f1_fireplace", (1.75, YDEN - TI - 0.45, 0.0), (3.25, YDEN - TI, 1.15), "wall_brick")
  b.box_minmax("f1_fireplace", (2.05, YDEN - TI - 0.46, 0.15), (2.95, YDEN - TI - 0.2, 0.85), "metal_dark", collide=False)
  b.box_minmax("f1_fireplace", (1.65, YDEN - TI - 0.55, 1.15), (3.35, YDEN - TI, 1.21), "wood_dark", collide=False)  # mantel
  b.box_minmax("f1_fireplace", (1.95, YDEN - TI - 0.3, 1.21), (3.05, YDEN - TI, H1), "wall_brick")  # chimney breast
  b.box_minmax("f1_fireplace", (1.6, YDEN - TI - 0.95, 0.0), (3.4, YDEN - TI - 0.45, 0.03), "stone", collide=False)  # hearth
  props.footprints.append(dict(name="fireplace", floor=f, cx=2.5, cy=YDEN - TI - 0.23, hx=0.85, hy=0.22, yaw=0, z0=0, z1=2.6))
  place(b, "ornate_mirror_01", 2.5, YDEN - TI - 0.315, 1.4, S, f, collide=False, lint=False)
  for sx0_ in (XH + TI, XR - TE - 0.5):
    b.box_minmax("f1_seat", (sx0_, 1.9, 0.0), (sx0_ + 0.5, 3.3, 0.45), "wood_dark")
    b.box_minmax("f1_seat", (sx0_ + 0.02, 1.92, 0.45), (sx0_ + 0.48, 3.28, 0.52), "fabric_duvet_sage", collide=False)
  props.footprints.append(dict(name="window seat L", floor=f, cx=XH + TI + 0.25, cy=2.6, hx=0.25, hy=0.7, yaw=0, z0=0, z1=0.5))
  props.footprints.append(dict(name="window seat R", floor=f, cx=XR - TE - 0.25, cy=2.6, hx=0.25, hy=0.7, yaw=0, z0=0, z1=0.5))

  # Den (study/library): desk under the rear window, bookshelf, rocking chair
  rug(b, f, 1.0, 4.0, 3.9, 5.6, "fabric_rug_green")
  place(b, "WoodenTable_03", 3.4, YB - TE - 0.3, 0, S, f, label="den desk", group="den desk")
  place(b, "gallinera_chair", 3.4, 5.25, 0, N, f, label="den chair", group="den desk")
  place(b, "wooden_bookshelf_worn", XR - TE - 0.3, 4.55, 0, W_, f, label="den bookshelf")
  place(b, "Rockingchair_01", 1.0, 5.4, 0, -PI / 4, f, label="den rocker")

  # Dining room: table for six, sideboard, plant
  rug(b, f, -6.2, -3.95, -3.2, -1.55, "fabric_rug_cream")
  tx, ty = -4.75, -2.75
  place(b, "dining_table", tx, ty, 0, S, f, label="dining table", group="dining")
  for cx in (tx - 0.6, tx + 0.6):
    place(b, "dining_chair_02", cx, ty - 0.79, 0, N, f, label="dining chair", group="dining")
    place(b, "dining_chair_02", cx, ty + 0.79, 0, S, f, label="dining chair", group="dining")
  place(b, "dining_chair_02", tx - 1.3, ty, 0, E, f, label="dining chair", group="dining")
  place(b, "dining_chair_02", tx + 1.3, ty, 0, W_, f, label="dining chair", group="dining")
  place(b, "GothicCommode_01", -6.2, YDN - TI - 0.29, 0, S, f, label="dining sideboard")
  place(b, "potted_plant_02", XL + TE + 0.4, YF + TE + 0.4, 0, N, f, label="plant dining")
  place(b, "hanging_picture_frame_02", -6.2, YDN - TI - 0.015, 1.5, S, f, collide=False, lint=False)

  # Pantry: worktop + uppers along the kitchen wall
  base_run(b, props, f, -4.7, YKP - TI - 0.55, XK - TI, YKP - TI, "pantry counter")
  upper_run(b, f, -4.7, YKP - TI - 0.33, XK - TI, YKP - TI)
  b.box_minmax("f1_kitchen", (XL + TE, YDN + TI, 0.0), (XL + TE + 0.6, YDN + TI + 0.6, 2.1), "cabinet")  # tall larder
  props.footprints.append(dict(name="larder", floor=f, cx=XL + TE + 0.3, cy=YDN + TI + 0.3, hx=0.3, hy=0.3, yaw=0, z0=0, z1=2.1))

  # Kitchen: L-run on the left wall with range + sink, fridge + run on the right, island,
  # breakfast booth in the rear-left corner (as in the 1921 plan)
  kx0, kx1, ky0, ky1 = XL + TE, XK - TI, YKP + TI, YB - TE
  base_run(b, props, f, kx0, ky0, kx0 + 0.62, 4.45, "kitchen run left", sink=(kx0 + 0.32, 3.82), hob=(kx0 + 0.32, 2.35))
  upper_run(b, f, kx0, ky0, kx0 + 0.36, 1.95)
  upper_run(b, f, kx0, 2.75, kx0 + 0.36, 3.3)
  b.box_minmax("f1_kitchen", (kx0, 2.0, 1.6), (kx0 + 0.5, 2.7, 2.1), "metal_steel", collide=False)  # hood
  b.box_minmax("f1_kitchen", (kx0 + 0.005, ky0, 0.9), (kx0 + 0.02, 4.45, 1.45), "tile_wall", collide=False)  # backsplash
  b.box_minmax("f1_kitchen", (kx1 - 0.72, ky0 + 0.02, 0.0), (kx1, ky0 + 0.92, 1.9), "metal_steel")  # fridge
  b.box_minmax("f1_kitchen", (kx1 - 0.73, ky0 + 0.46, 1.0), (kx1 - 0.72, ky0 + 0.48, 1.4), "metal_dark", collide=False)
  props.footprints.append(dict(name="fridge", floor=f, cx=kx1 - 0.36, cy=ky0 + 0.47, hx=0.36, hy=0.45, yaw=0, z0=0, z1=1.9))
  base_run(b, props, f, kx1 - 0.62, ky0 + 0.95, kx1, 3.4, "kitchen run right")
  upper_run(b, f, kx1 - 0.36, ky0 + 0.95, kx1, 3.4)
  b.box_minmax("f1_kitchen", (kx1 - 0.02, ky0 + 0.95, 0.9), (kx1 - 0.005, 3.4, 1.45), "tile_wall", collide=False)
  base_run(b, props, f, -5.45, 2.05, -4.55, 3.45, "island", top="marble")
  place(b, "round_wooden_table_02", -6.15, 5.4, 0, E, f, label="booth table", group="booth")
  place(b, "painted_wooden_bench", kx0 + 0.27, 5.4, 0, E, f, label="booth bench L", group="booth")
  place(b, "painted_wooden_bench", -5.3, 5.4, 0, W_, f, label="booth bench R", group="booth")

  # Lavatory
  toilet(b, props, f, -1.15, YB - TE - 0.37, S, label="lav toilet")
  vanity(b, props, f, XH - TI - 0.23, 5.55, W_, w=0.55, d=0.42, label="lav basin")

  # Sun room: lounge chairs, plants
  place(b, "mid_century_lounge_chair", 5.85, -0.56, 0, S, f, label="lounge chair L")
  place(b, "mid_century_lounge_chair", 7.3, -0.56, 0, S, f, label="lounge chair R")
  place(b, "potted_plant_02", sx1 - TE - 0.4, sy0 + TE + 0.4, 0, N, f, label="plant sun SE")
  place(b, "potted_plant_02", sx1 - TE - 0.4, -2.2, 0, N, f, label="plant sun E")
  rug(b, f, 5.6, -2.9, 7.5, -1.4, "fabric_rug_green")

  # Front porch: rocking chairs + planters; rear patio set
  place(b, "Rockingchair_01", -5.6, -6.2, 0.02, S, f, label="porch rocker L")
  place(b, "Rockingchair_01", -4.4, -6.2, 0.02, S, f, label="porch rocker L2")
  place(b, "painted_wooden_bench", 2.6, YF - TE - 0.3, 0.02, S, f, label="porch bench")
  place(b, "planter_box_01", -3.5, PORCH_Y + 1.1, 0.02, S, f, label="porch planter L")
  place(b, "planter_box_01", 1.6, PORCH_Y + 1.1, 0.02, S, f, label="porch planter R")

  # ---------------------------------------------------------------------------------------
  # FURNITURE — upper floor
  # ---------------------------------------------------------------------------------------
  f = "f2"
  # Master bedroom (front right): bed against the right wall, nightstands, dresser, armchair
  rug(b, f, 2.0, -3.9, 4.6, -1.4, "fabric_rug_cream")
  bed_cx = XR - TE - 1.04
  place(b, "GothicBed_01", bed_cx, -2.65, zt, W_, f, label="master bed")
  for ny in (-2.65 - 0.75 - 0.33, -2.65 + 0.75 + 0.33):
    place(b, "ClassicNightstand_01", XR - TE - 0.22, ny, zt, W_, f, label="master nightstand")
  place(b, "drawer_cabinet", 1.9, -0.5 - TI - 0.25, zt, S, f, label="master dresser")
  place(b, "ArmChair_01", 0.75, -4.05, zt, PI / 4, f, label="master armchair")
  place(b, "hanging_picture_frame_02", XR - TE - 0.018, -2.65, zt + 1.62, W_, f, collide=False, lint=False)
  place(b, "potted_plant_02", 3.4, YF + TE + 0.4, zt, N, f, label="plant master")

  # Bedroom 2 (front left)
  rug(b, f, -6.2, -4.3, -4.0, -1.9, "fabric_rug_green")
  bed(b, props, f, XL + TE + 1.15, -3.05, E, duvet="fabric_duvet_sage", label="bed 2")
  for ny in (-3.05 - 0.84 - 0.3, -3.05 + 0.84 + 0.3):
    place(b, "painted_wooden_nightstand", XL + TE + 0.27, ny, zt, E, f, label="bed2 nightstand")
  place(b, "GothicCommode_01", -4.3, -1.4 - TI - 0.3, zt, S, f, label="bed2 commode")
  place(b, "potted_plant_02", XK - TI - 0.4, YF + TE + 0.4, zt, N, f, label="plant bed2")
  place(b, "fancy_picture_frame_01", XL + TE + 0.012, -3.05, zt + 1.6, E, f, collide=False, lint=False)

  # Bedroom 3 (rear right): bed, nightstands, desk, wardrobe
  rug(b, f, 2.2, 0.3, 4.5, 2.8, "fabric_rug_blue")
  bed(b, props, f, XR - TE - 1.15, 1.55, W_, duvet="fabric_duvet", label="bed 3")
  for ny in (1.55 - 0.84 - 0.3, 1.55 + 0.84 + 0.3):
    place(b, "painted_wooden_nightstand", XR - TE - 0.27, ny, zt, W_, f, label="bed3 nightstand")
  place(b, "WoodenTable_03", 1.15, 3.6 - TI - 0.3, zt, S, f, label="bed3 desk", group="bed3 desk")
  place(b, "gallinera_chair", 1.15, 2.75, zt, N, f, label="bed3 chair", group="bed3 desk")
  place(b, "drawer_cabinet", 1.4, -0.5 + TI + 0.25, zt, N, f, label="bed3 wardrobe")

  # Study (rear left): desk at the window, bookshelves, reading chair
  rug(b, f, -6.0, 2.6, -3.6, 4.9, "fabric_rug")
  place(b, "WoodenTable_03", XL + TE + 0.3, 3.65, zt, E, f, label="study desk", group="study desk")
  place(b, "gallinera_chair", -6.2, 3.65, zt, W_, f, label="study chair", group="study desk")
  place(b, "wooden_bookshelf_worn", -6.35, YB - TE - 0.3, zt, S, f, label="study shelf")
  place(b, "wooden_bookshelf_worn", -4.6, 1.8 + TI + 0.3, zt, N, f, label="study shelf 2")
  place(b, "ArmChair_01", -3.65, 5.4, zt, S + 0.5, f, label="study armchair")
  place(b, "potted_plant_02", XK - TI - 0.4, 2.3, zt, N, f, label="plant study")

  # Family bathroom (left middle): tub under the window, vanity, toilet
  bathtub(b, props, f, XL + TE, -1.3, XL + TE + 0.78, 0.45 + 0.0, label="bath tub")
  vanity(b, props, f, -5.7, 1.8 - TI - 0.25, S, w=0.9, d=0.5, label="bath vanity")
  toilet(b, props, f, -4.5, 1.8 - TI - 0.37, S, label="bath toilet")
  rug(b, f, -6.0, -0.6, -5.2, 0.4, "fabric_white")

  # Bathroom 2 (rear right): tub along the back wall, double vanity, toilet
  bathtub(b, props, f, 3.05, YB - TE - 0.78, XR - TE, YB - TE, label="bath2 tub")
  vanity(b, props, f, XR - TE - 0.25, 4.3, W_, w=1.2, d=0.5, label="bath2 vanity", basins=2)
  toilet(b, props, f, 1.0, YB - TE - 0.37, S, label="bath2 toilet")

  # Upper hall: runner along the walkway, sitting corner at the front window
  rug(b, f, -1.3, -3.4, -0.4, 3.2, "fabric_rug_blue")
  place(b, "ArmChair_01", -2.38, -4.15, zt, E, f, label="hall armchair")
  place(b, "painted_wooden_bench", -1.4, YB - 0.35, zt, S, f, label="deck bench")

  # ---------------------------------------------------------------------------------------
  # EXTERIOR LOT
  # ---------------------------------------------------------------------------------------
  LX0, LX1, LY0, LY1 = -11.6, 11.2, -10.7, 12.6  # lot (fence / hedges)
  # street + sidewalk + curb
  b.box_minmax("street", (-40, -18.0, 0.0), (40, -11.9, 0.01), "asphalt", collide=False, group=2)
  b.box_minmax("curb", (-40, -11.9, 0.0), (40, -11.75, 0.08), "concrete", collide=False, group=2)
  b.box_minmax("sidewalk", (-40, -11.75, 0.0), (40, -10.85, 0.012), "concrete", collide=False, group=2)
  # front path, porch steps landing
  b.box_minmax("path", (-1.85, -10.85, 0.0), (-0.35, PORCH_Y, 0.008), "paving", collide=False, group=2)
  # driveway (gravel) along the left side to a parking pad
  b.box_minmax("drive", (-10.7, -11.9, 0.0), (-8.0, 4.2, 0.008), "gravel", collide=False, group=2)
  # rear patio (pavers) from the rear porch
  b.box_minmax("patio", (-5.6, YB + 0.6, 0.0), (1.6, 9.8, 0.008), "paving", collide=False, group=2)
  b.box_minmax("patio", (-3.0, YB, 0.0), (-1.45, YB + 0.6, 0.008), "paving", collide=False, group=2)
  # flower beds (mulch) — porch front, sun room side, back border, front fence
  beds = [
    (XL + 0.1, PORCH_Y - 0.9, -2.9, PORCH_Y - 0.1),
    (0.7, PORCH_Y - 0.9, XR - 0.1, PORCH_Y - 0.1),
    (SUN[2] + 0.2, -4.0, SUN[2] + 1.1, 0.0),
    (3.0, 10.2, 10.6, 11.6),
    (1.0, LY0 + 0.4, 10.4, LY0 + 1.0),
    (-7.6, LY0 + 0.4, -2.6, LY0 + 1.0),
  ]
  for x0, y0, x1, y1 in beds:
    b.box_minmax("bed", (x0, y0, 0.0), (x1, y1, 0.03), "dirt", collide=False, group=2)
  # front picket fence with gaps for the path and the drive (posts collide, pickets visual)
  fy = LY0
  segs = [(LX0, -10.75), (-7.95, -1.95), (-0.25, LX1)]
  for x0, x1 in segs:
    b.box_minmax("fence", (x0, fy - 0.02, 0.0), (x1, fy + 0.02, 0.95), "collider", group=1)
    b.box_minmax("fence_rail", (x0, fy - 0.025, 0.22), (x1, fy + 0.025, 0.3), "cabinet_fence", collide=False)
    b.box_minmax("fence_rail", (x0, fy - 0.025, 0.68), (x1, fy + 0.025, 0.76), "cabinet_fence", collide=False)
    n = int((x1 - x0) / 0.2)
    for i in range(n + 1):
      px = x0 + (x1 - x0) * i / max(n, 1)
      post = i % 9 == 0 or i == n
      b.box("fence_picket", (px, fy + 0.03, 0.47 if not post else 0.5), (0.04 if post else 0.035, 0.012 if not post else 0.04, 0.47 if not post else 0.5),
            "cabinet_fence", collide=False)
  # hedges along the sides and the back (decor draws them; boxes collide)
  hedge_path = [[LX0, LY0 + 0.3], [LX0, LY1], [LX1, LY1], [LX1, LY0 + 0.3]]
  for (x0, y0), (x1, y1) in zip(hedge_path, hedge_path[1:]):
    b.box_minmax("hedge", (min(x0, x1) - 0.3, min(y0, y1) - 0.3, 0.0), (max(x0, x1) + 0.3, max(y0, y1) + 0.3, 1.2), "collider", group=1)
  # trees: decor draws them, trunk colliders here
  trees_broad = [[-6.4, -9.4], [6.2, -9.2], [7.8, 8.4], [-7.6, 10.6]]
  trees_birch = [[9.6, 3.2], [9.7, -6.3], [2.6, 11.4]]
  trees_conifer = [[-9.4, 8.6], [-10.6, 11.6], [10.4, 11.6]]
  for x, y in trees_broad + trees_birch + trees_conifer:
    b.cyl("tree_trunk", (x, y, 1.5), 0.16, 1.5, "collider", group=1)
  # bushes (visual) and their colliders where they could block
  # Leaf cards reach about 1.4 x the bush scale, so with scale <= 0.65 keep centres >= 1.0 m off walls.
  bushes = [[XL - 1.1, 6.0], [XR + 1.3, -5.4], [XR + 1.1, 5.6], [-5.9, YB + 1.05], [2.2, YB + 1.05],
            [SUN[2] + 1.1, 0.9], [-3.4, PORCH_Y - 1.3], [0.9, PORCH_Y - 1.3]]

  # patio furniture
  place(b, "outdoor_table_chair_set_01", -2.2, 8.4, 0, E, "f1", label="patio set")
  place(b, "painted_wooden_bench", 0.6, 9.45, 0, S, "f1", label="patio bench")
  place(b, "planter_box_01", -5.0, 9.45, 0, S, "f1", label="patio planter")

  # ---------------------------------------------------------------------------------------
  # Lint: props vs props and props vs walls
  # ---------------------------------------------------------------------------------------
  issues = lint_overlaps(props.footprints, WALLS)
  for msg in issues:
    print("  LINT", msg)

  props.copy()
  b.write(OUT / "house", extra_world=world)

  # ---------------------------------------------------------------------------------------
  # Regions
  # ---------------------------------------------------------------------------------------
  def rect(x0, y0, x1, y1):
    return [[round(x0, 3), round(y0, 3)], [round(x1, 3), round(y0, 3)], [round(x1, 3), round(y1, 3)], [round(x0, 3), round(y1, 3)]]

  def reg(id_, label, floor, poly, wp, yaw, tags):
    return dict(id=id_, label=label, floor=floor, polygon=poly, waypoint=dict(x=wp[0], y=wp[1], yaw=round(yaw, 4)), tags=tags)

  regions = [
    reg("front_porch", "Front porch", "f1", rect(XL, PORCH_Y, XR, YF), (-1.1, -6.6), N, ["outdoor", "porch"]),
    reg("reception_hall", "Reception hall", "f1", rect(XD, YF, XH, YDN), (-1.1, -3.0), N, ["room", "entry"]),
    reg("stair_hall", "Stair hall", "f1", rect(XK, YDN, XH, YDEN), (-0.85, 1.4), N, ["corridor"]),
    reg("stairs_bottom", "Stairs (bottom)", "f1", rect(XS, -0.7, XH, 0.4), (-0.85, -0.2), N, ["stairs"]),
    reg("rear_hall", "Rear hall", "f1", rect(XK, YDEN, XH, YRH), (-1.4, 4.15), E, ["corridor"]),
    reg("living_room", "Living room", "f1", rect(XH, YF, XR, YNK), (2.5, -2.8), N, ["room"]),
    reg("fireplace_nook", "Fireplace nook", "f1", rect(XH, YNK, XR, YDEN), (2.5, 2.1), N, ["room"]),
    reg("den", "Den", "f1", rect(XH, YDEN, XR, YB), (1.9, 4.5), E, ["room"]),
    reg("dining_room", "Dining room", "f1", rect(XL, YF, XD, YDN), (-3.0, -1.2), W_, ["room"]),
    reg("pantry", "Butler's pantry", "f1", rect(XL, YDN, XK, YKP), (-5.5, 0.25), N, ["room"]),
    reg("kitchen", "Kitchen", "f1", rect(XL, YKP, XK, YB), (-4.0, 4.0), W_, ["room"]),
    reg("lavatory", "Lavatory", "f1", rect(XRP, YRH, XH, YB), (-0.9, 5.3), N, ["room"]),
    reg("sun_room", "Sun room", "f1", rect(*SUN), (6.0, -2.4), E, ["room"]),
    reg("rear_porch", "Rear porch", "f1", rect(XK, YRH, XRP, YB + 0.6), (-2.25, 5.6), N, ["outdoor", "porch"]),
    reg("front_yard", "Front yard", "f1", rect(LX0, LY0, LX1, PORCH_Y), (-1.1, -9.3), N, ["outdoor"]),
    reg("driveway", "Driveway", "f1", rect(-10.7, -11.9, -8.0, 4.2), (-9.35, -6.0), N, ["outdoor"]),
    reg("side_yard", "Side yard", "f1", rect(SUN[2], PORCH_Y, LX1, YB), (9.5, -2.0), N, ["outdoor"]),
    reg("back_yard", "Back yard", "f1", rect(LX0, YB, LX1, LY1), (4.5, 8.5), N, ["outdoor"]),
    reg("patio", "Patio", "f1", rect(-5.6, YB + 0.6, 1.6, 9.8), (-0.2, 7.6), N, ["outdoor"]),
    # upper floor
    reg("stairs_top", "Stairs (top)", "f2", rect(XK, STAIR_Y1, XS, YRH), (-2.3, 4.15), E, ["stairs"]),
    reg("landing", "Upstairs landing", "f2", rect(XK, STAIR_Y1, XH, YRH), (-0.85, 4.15), S, ["corridor"]),
    reg("upper_hall", "Upstairs hall", "f2", rect(XK, YF, XH, STAIR_Y1), (-0.85, 1.6), S, ["corridor"]),
    reg("master_bedroom", "Master bedroom", "f2", rect(XH, YF, XR, -0.5), (1.4, -2.4), E, ["room", "bedroom"]),
    reg("bedroom_2", "Front bedroom", "f2", rect(XL, YF, XK, -1.4), (-4.0, -3.0), W_, ["room", "bedroom"]),
    reg("bedroom_3", "Back bedroom", "f2", rect(XH, -0.5, XR, 3.6), (1.4, 1.5), E, ["room", "bedroom"]),
    reg("study", "Study", "f2", rect(XL, 1.8, XK, YB), (-4.4, 4.0), W_, ["room"]),
    reg("bathroom", "Bathroom", "f2", rect(XL, -1.4, XK, 1.8), (-4.2, 0.2), W_, ["room", "bathroom"]),
    reg("bathroom_2", "Second bathroom", "f2", rect(XH, 3.6, XR, YB), (2.2, 4.5), E, ["room", "bathroom"]),
    reg("rear_deck", "Rear deck", "f2", rect(XK, YRH, XH, YB), (-0.6, 5.3), N, ["outdoor", "balcony"]),
    reg("front_terrace", "Front terrace", "f2", rect(XL, PORCH_Y, XR, YF), (-1.1, -6.3), S, ["outdoor", "balcony"]),
  ]
  door = lambda a, b_, p, **kw: dict(**{"from": a, "to": b_}, type=kw.pop("type", "door"), point=[round(p[0], 3), round(p[1], 3)], traversable=kw.pop("traversable", True), **kw)
  connections = [
    door("front_yard", "front_porch", (-1.1, PORCH_Y), type="open"),
    door("front_porch", "reception_hall", (-1.12, YF)),
    door("reception_hall", "dining_room", (XD, -2.8), type="open"),
    door("reception_hall", "living_room", (XH, -2.8)),
    door("reception_hall", "stair_hall", (-1.1, YDN), type="open"),
    door("stair_hall", "stairs_bottom", (-0.85, -0.2), type="open"),
    door("stair_hall", "rear_hall", (-0.85, YDEN), type="open"),
    door("rear_hall", "kitchen", (XK, 4.1)),
    door("rear_hall", "lavatory", (-0.92, YRH)),
    door("rear_hall", "den", (XH, 4.17)),
    door("rear_hall", "rear_porch", (-2.25, YRH)),
    door("rear_porch", "back_yard", (-2.25, YB + 0.3), type="open"),
    door("back_yard", "patio", (-2.25, YB + 0.7), type="open"),
    door("dining_room", "pantry", (-4.1, YDN)),
    door("pantry", "kitchen", (-5.5, YKP)),
    door("living_room", "fireplace_nook", (2.5, YNK), type="open"),
    door("living_room", "sun_room", (XR, -2.6)),
    door("front_yard", "driveway", (-8.0, -9.0), type="open"),
    door("front_yard", "side_yard", (9.5, PORCH_Y), type="open"),
    door("side_yard", "back_yard", (9.5, YB), type="open"),
    door("driveway", "back_yard", (-9.35, 4.2), type="open"),
    door("stairs_bottom", "stairs_top", (-2.3, 1.5), type="stairs", traversable=False,
         note="Straight flight, 16 risers. Locomotion policies cannot climb stairs; use the teleport action."),
    door("stairs_top", "landing", (XS, 4.15), type="open"),
    door("landing", "upper_hall", (-0.85, STAIR_Y1), type="open"),
    door("landing", "study", (XK, 4.1)),
    door("landing", "bathroom_2", (XH, 4.2)),
    door("landing", "rear_deck", (-1.42, YRH)),
    door("upper_hall", "bedroom_3", (XH, 1.5)),
    door("upper_hall", "master_bedroom", (XH, -1.1)),
    door("upper_hall", "bedroom_2", (XK, -2.1)),
    door("upper_hall", "bathroom", (XK, -0.78)),
    door("upper_hall", "front_terrace", (-1.12, YF)),
  ]
  regions_doc = {
    "format": "robot-playground/regions@1",
    "scene": "house",
    "frame": "world",
    "units": "meters",
    "source": "Sears Honor Bilt 'The Magnolia' No. 2089 (1921 catalog, public domain), adapted",
    "floors": [{"id": "f1", "label": "Ground floor", "z": 0.0}, {"id": "f2", "label": "Upper floor", "z": F2}],
    "regions": regions,
    "connections": connections,
  }
  write_atomic(OUT / "house" / "regions.json", json.dumps(regions_doc, indent=2))

  # ---------------------------------------------------------------------------------------
  # Decor (vegetation, built by src/render/decor.ts)
  # ---------------------------------------------------------------------------------------
  def poly(x0, y0, x1, y1):
    return rect(x0, y0, x1, y1)

  # One grass field over the whole lot, with holes for everything that is not lawn.
  house_hole = [[XL - 0.3, PORCH_Y - 0.1], [XR + 0.3, PORCH_Y - 0.1], [XR + 0.3, SUN[1] - 0.2], [SUN[2] + 0.2, SUN[1] - 0.2],
                [SUN[2] + 0.2, SUN[3] + 0.2], [XR + 0.3, SUN[3] + 0.2], [XR + 0.3, YB + 0.3], [XL - 0.3, YB + 0.3]]
  holes = [house_hole,
           poly(-1.95, LY0 - 0.2, -0.25, PORCH_Y),  # front path
           poly(-10.8, LY0 - 0.2, -7.9, 4.3),  # driveway
           poly(-5.7, YB, 1.7, 9.9),  # patio + rear porch
           ] + [poly(x0 - 0.05, y0 - 0.05, x1 + 0.05, y1 + 0.05) for x0, y0, x1, y1 in beds]
  decor = [{"kind": "grass", "polygon": poly(LX0 + 0.35, LY0 + 0.1, LX1 - 0.35, LY1 - 0.35), "exclude": holes,
            "density": 30, "seed": 1, "height": 0.1}]
  decor += [
    {"kind": "flowers", "polygon": poly(*beds[0]), "density": 8, "seed": 21, "colors": ["#e84a5f", "#f9d56e", "#ffffff"]},
    {"kind": "flowers", "polygon": poly(*beds[1]), "density": 8, "seed": 22, "colors": ["#e84a5f", "#f9d56e", "#ffffff"]},
    {"kind": "flowers", "polygon": poly(*beds[2]), "density": 7, "seed": 23, "colors": ["#b36ae2", "#ffffff", "#f6a5c0"]},
    {"kind": "flowers", "polygon": poly(*beds[3]), "density": 7, "seed": 24, "colors": ["#ff8c42", "#f9d56e", "#d7263d"]},
    {"kind": "flowers", "polygon": poly(*beds[4]), "density": 6, "seed": 25, "colors": ["#f6a5c0", "#ffffff", "#b36ae2"]},
    {"kind": "flowers", "polygon": poly(*beds[5]), "density": 6, "seed": 26, "colors": ["#f6a5c0", "#ffffff", "#e84a5f"]},
    {"kind": "bushes", "points": bushes, "scale": [0.45, 0.65], "seed": 31},
    {"kind": "rocks", "points": [[SUN[2] + 0.4, -3.6], [SUN[2] + 0.9, -0.4], [4.0, 10.4], [9.8, 10.6], [-7.4, PORCH_Y - 0.6]], "scale": [0.15, 0.35], "seed": 41},
    {"kind": "trees", "points": trees_broad, "scale": [0.95, 1.25], "species": "broadleaf", "seed": 51},
    {"kind": "trees", "points": trees_birch, "scale": [0.85, 1.1], "species": "birch", "seed": 52},
    {"kind": "trees", "points": trees_conifer, "scale": [0.9, 1.2], "species": "conifer", "seed": 53},
    {"kind": "hedge", "path": hedge_path, "height": 1.2, "width": 0.6},
  ]

  scene = {
    "id": "house",
    "mjcf": "scene.xml",
    "assets": [],
    "regions": "regions.json",
    "spawn": {"g1": {"pos": [-1.1, -3.7, 0], "yaw": round(N, 4)}, "go2": {"pos": [-1.1, -3.7, 0], "yaw": round(N, 4)}},
    "cutaway": {"prefix": "f2_", "floor": "f2", "showAboveZ": F2 - 0.5},
    "camera": {"distance": 5.0, "height": 5.8},
    "props": b.props,
    "decor": decor,
  }
  write_atomic(OUT / "house" / "scene.json", json.dumps(scene, indent=1))
  size = sum(p.stat().st_size for p in props_dir.rglob("*") if p.is_file())
  print(f"house: {len(b.geoms)} geoms, {len(b.props)} props ({len(props.used_models)} models, {size / 1e6:.1f} MB), "
        f"{len(regions)} regions, {len(decor)} decor items, {len(issues)} lint issues")
