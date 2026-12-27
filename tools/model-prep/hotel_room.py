"""Hotel room scene: an upscale city-hotel king room (~38 m2) plus a stretch of the corridor.

Run via:  uv run python scenes.py --only hotel_room

Layout follows the standard "rectangular bay" king room of business hotels (see
attribution/hotel_room.md): door from the corridor into an entry passage with the bathroom on one
side and a joinery wall (wardrobe, luggage niche, minibar) on the other; then the main room with the
king bed against the side wall facing a TV/credenza wall, and the desk and lounge chair by a
full-width window. Bay 4.2 m x 9.0 m inside (cf. a 13'6" x 29'0" king guestroom, about 4.1 x 8.8 m).

World frame: +y = from the corridor into the room toward the window, +x = right when entering.
Room interior x [0, 4.2], y [0, 9.0]; corridor interior y [-2.25, -0.15], x [-2.4, 6.6].
Everything is on one level (z = 0): no lips, no thresholds.

The neighbouring rooms are drawn as visual-only shells capped at wall height, so the follow
camera sees a hotel floor plate cut open at this one room. Wall geoms are named *_wall_* so the
renderer fades them when they hide the robot.
"""

from __future__ import annotations

import json
import math
import random

from scene_lib import OUT, PropLibrary, SceneBuilder, lint_overlaps, write_atomic

PI = math.pi
E, N, W_, S = 0.0, PI / 2, PI, -PI / 2

SID = "hotel_room"
H = 2.7  # wall height = ceiling line (ceilings are roof_* cutaway geoms)
RX0, RX1, RY0, RY1 = 0.0, 4.2, 0.0, 9.0  # room interior
CY0, CY1, CX0, CX1 = -2.25, -0.15, -2.4, 6.6  # corridor interior (9.0 m)
TW = 0.15  # main wall thickness
BX = 2.30  # bathroom inner face (x) ; partition x [BX, BX + 0.12]
BY = 2.85  # bathroom inner face (y) ; partition y [BY, BY + 0.12]
BXW, BYW = BX + 0.12, BY + 0.12  # partition outer faces
JX = 3.6  # joinery wall front face (x); joinery x [JX, RX1]
DOOR = (2.6, 3.6)  # entry door opening along x on the corridor wall
BDOOR = (1.8, 2.75)  # bathroom door opening along y on the partition
DOOR_H = 2.15
BYC = 5.1  # bed centre line (y)
LY = 6.9  # sleeping area | lounge & work area

# neighbour guest doors (x centre): on the room-side corridor wall and on the opposite wall
NDOORS_ROOMSIDE = (-1.3, 5.45)
NDOORS_OPP = (-0.5, 4.7)
NDW, NDH = 0.5, 2.25  # half opening width, opening height

WALLS: list[dict] = []
# floor plate: corridor strip + this room + neighbour shells (visual)
PLATE = ((CX0 - TW, -10.4), (10.6, RY1 + 0.2))
# Shift everything so the scene is centred on the world origin (the map view is centred there).
OX, OY = -2.1, -3.4


def wbox(b: SceneBuilder, name: str, lo, hi, mat: str, lint: bool = True, collide: bool = True, group: int = 0) -> None:
  b.box_minmax(name, lo, hi, mat, collide=collide, group=group)
  if lint and collide:
    WALLS.append(dict(name=name, floor="f1", cx=(lo[0] + hi[0]) / 2, cy=(lo[1] + hi[1]) / 2, hx=(hi[0] - lo[0]) / 2,
                      hy=(hi[1] - lo[1]) / 2, yaw=0.0, z0=lo[2], z1=hi[2]))


def wall_run(b, axis: str, t0: float, t1: float, a0: float, a1: float, ops=(), mat="fabric_wallcover_room", h=H,
             name="hr_wall") -> None:
  """Wall slab spanning [t0, t1] across and [a0, a1] along `axis` ('x' = runs along x).

  ops: (s0, s1, z_lo, z_hi) openings (door: z_lo 0; window: z_lo = sill)."""
  def seg(s0, s1, z0, z1, lint=True):
    if s1 - s0 < 1e-3 or z1 - z0 < 1e-3:
      return
    if axis == "x":
      wbox(b, name, (s0, t0, z0), (s1, t1, z1), mat, lint=lint)
    else:
      wbox(b, name, (t0, s0, z0), (t1, s1, z1), mat, lint=lint)

  pos = a0
  for s0, s1, zl, zh in sorted(ops):
    seg(pos, s0, 0.0, h)
    seg(s0, s1, zh, h, lint=False)
    seg(s0, s1, 0.0, zl)
    pos = s1
  seg(pos, a1, 0.0, h)


def vis(b, name, lo, hi, mat, group=0):
  """Visual-only box (no collision)."""
  b.box_minmax(name, lo, hi, mat, collide=False, group=group)


def prim(b, prefix, kind, pos, size, mat, euler=None, group=0):
  """Visual-only primitive of any MuJoCo type (ellipsoid / capsule / cylinder / sphere)."""
  b._n += 1
  q = f' euler="{euler[0]:.4f} {euler[1]:.4f} {euler[2]:.4f}"' if euler else ""
  sz = " ".join(f"{v:.4f}" for v in size)
  b.geoms.append(f'    <geom name="{prefix}_{b._n}" type="{kind}" pos="{pos[0]:.3f} {pos[1]:.3f} {pos[2]:.3f}" '
                 f'size="{sz}"{q} material="{mat}" group="{group}" contype="0" conaffinity="0"/>')


ALONG_X = (0.0, PI / 2, 0.0)  # capsule/cylinder axis along world x
ALONG_Y = (PI / 2, 0.0, 0.0)  # axis along world y


def span_x(b, prefix, x0, x1, y, z, r, mat, kind="capsule"):
  prim(b, prefix, kind, ((x0 + x1) / 2, y, z), (r, (x1 - x0) / 2), mat, euler=ALONG_X)


def span_y(b, prefix, x, y0, y1, z, r, mat, kind="capsule"):
  prim(b, prefix, kind, (x, (y0 + y1) / 2, z), (r, (y1 - y0) / 2), mat, euler=ALONG_Y)


MATERIALS = {
  # floors
  "carpet_room": "0.6 0.54 0.47 1",
  "carpet_corridor": "0.3 0.33 0.44 1",
  "carpet_corridor_stripe": "0.4 0.42 0.52 1",
  "carpet_corridor_border": "0.2 0.19 0.2 1",
  "fabric_rug": "0.78 0.72 0.63 1",
  "polished_stone_bath": "0.98 0.96 0.93 1",
  "polished_stone_entry": "0.9 0.86 0.8 1",
  "polished_stone_wall": "0.98 0.96 0.92 1",
  "concrete_slab": "0.55 0.55 0.55 1",
  # walls: fine linen wallcovering in the room, flat greige paint in the corridor (no mottled plaster)
  "fabric_wallcover_room": "0.94 0.9 0.83 1",
  "finish_corridor": "0.78 0.73 0.66 1",
  "finish_ceiling": "0.95 0.94 0.91 1",
  "finish_shell_cap": "0.27 0.28 0.3 1",
  "tile_wall_shower": "0.84 0.77 0.66 1",
  # joinery / furniture: one mid walnut + one dark accent
  "wood_dark_walnut": "0.5 0.38 0.29 1",
  "wood_dark_door": "0.47 0.35 0.27 1",
  "wood_dark_slat": "0.3 0.22 0.17 1",
  "leather_headboard": "0.86 0.8 0.7 1",
  "leather_bench": "0.42 0.28 0.19 1",
  "leather_strap": "0.62 0.44 0.28 1",
  "fabric_white": "0.98 0.97 0.95 1",
  "fabric_sheet": "0.94 0.93 0.91 1",
  "fabric_throw": "0.46 0.36 0.3 1",
  "fabric_cushion": "0.7 0.6 0.48 1",
  "fabric_curtain": "0.6 0.54 0.47 1",
  "fabric_luggage": "0.24 0.27 0.31 1",
  "fabric_book_a": "0.22 0.28 0.38 1",
  "fabric_book_b": "0.6 0.36 0.26 1",
  "fabric_shade": "0.93 0.88 0.78 1",
  "marble_vanity": "0.97 0.96 0.94 1",
  "ceramic_white": "0.97 0.97 0.96 1",
  "brushed_metal_brass": "0.85 0.68 0.42 1",
  "brushed_metal_steel": "0.9 0.9 0.9 1",
  "metal_black": "0.06 0.06 0.07 1",
  "metal_plaque": "0.1 0.1 0.11 1",
  # glass / special
  "glass_window": "0.8 0.9 0.95 0.18",
  "glass_shower": "0.85 0.92 0.95 0.16",
  "glass_sheer": "0.98 0.96 0.92 0.5",
  "glass_bottle": "0.35 0.5 0.4 0.55",
  "mirror_bath": "0.95 0.95 0.95 1",
  "mirror_wardrobe": "0.95 0.95 0.95 1",
  "light_lamp": "0.85 0.75 0.6 1",
  "light_sconce": "0.85 0.7 0.5 1",
  "light_strip": "0.8 0.74 0.64 1",
  "light_cove": "0.7 0.6 0.46 1",
  "light_tv": "0.06 0.08 0.11 1",
  "light_tv_glow": "0.1 0.13 0.18 1",
  "art_canvas": "0.93 0.9 0.84 1",
  "art_terracotta": "0.72 0.4 0.28 1",
  "art_ochre": "0.85 0.66 0.36 1",
  "art_ink": "0.18 0.2 0.24 1",
  "art_sage": "0.55 0.62 0.52 1",
  # city outside (visual only)
  "facade_tower": "0.68 0.67 0.65 1",
  "facade_tower_warm": "0.78 0.7 0.6 1",
  "facade_tower_cool": "0.55 0.58 0.62 1",
  "facade_tower_sand": "0.84 0.8 0.72 1",
  "metal_tower_glass": "0.18 0.24 0.3 1",
  "metal_tower_band": "0.12 0.15 0.19 1",
  "haze_far": "0.6 0.62 0.68 1",
  "light_window_city": "1 0.78 0.48 1",
  # alpha must be > 0: MuJoCo ray casts skip alpha-0 geoms; the renderer skips this material by name
  "collider": "0 0 0 0.002",
}


# =============================================================================================
# Fixtures built from primitives
# =============================================================================================

def art(b, face, a0, a1, z0, z1, side, seed=1, style="blocks"):
  """Abstract print on a wall plane x = face: linen ground with colour blocks or stripes."""
  rnd = random.Random(seed)

  def panel(u0, u1, v0, v1, depth, mat):
    x_lo, x_hi = sorted((face, face + side * depth))
    vis(b, "art", (x_lo, u0, v0), (x_hi, u1, v1), mat)
  panel(a0, a1, z0, z1, 0.006, "art_canvas")
  w, h = a1 - a0, z1 - z0
  if style == "blocks":
    blocks = ["art_terracotta", "art_ochre", "art_ink", "art_sage"]
    rnd.shuffle(blocks)
    u = a0 + w * 0.08
    for i, mat in enumerate(blocks[:3]):
      bw = w * rnd.uniform(0.18, 0.3)
      v0 = z0 + h * rnd.uniform(0.1, 0.35)
      v1 = z1 - h * rnd.uniform(0.1, 0.3)
      panel(u, min(u + bw, a1 - w * 0.06), v0, v1, 0.008 + 0.001 * i, mat)
      u += bw * rnd.uniform(0.55, 0.85)
    panel(a0 + w * 0.06, a1 - w * 0.06, z0 + h * 0.08, z0 + h * 0.1, 0.012, "art_ink")  # horizon line
  else:  # "stripes": horizon bands, like a landscape abstraction
    bands = [("art_sage", 0.12, 0.34), ("art_ochre", 0.38, 0.46), ("art_terracotta", 0.5, 0.56)]
    for i, (mat, f0, f1) in enumerate(bands):
      panel(a0 + w * 0.1, a1 - w * 0.1, z0 + h * f0, z0 + h * f1, 0.008 + 0.001 * i, mat)
    # a sun disc
    cx = a0 + w * rnd.uniform(0.3, 0.7)
    x_c = face + side * 0.012
    prim(b, "art", "cylinder", (x_c, cx, z0 + h * 0.74), (min(w, h) * 0.11, 0.003), "art_ink", euler=ALONG_X)


def bed(b, props):
  """King bed (2.0 x 2.1 m) with its head against the left wall, foot toward +x. Soft parts are
  ellipsoids and capsules so nothing reads as a box from robot eye height."""
  x0, x1 = 0.1, 2.2
  yc, hw = BYC, 1.0
  y0, y1 = yc - hw, yc + hw
  vis(b, "bed", (x0 + 0.1, y0 + 0.1, 0.0), (x1 - 0.1, y1 - 0.1, 0.1), "metal_black")  # recessed plinth (shadow gap)
  vis(b, "bed", (x0, y0, 0.1), (x1, y1, 0.3), "wood_dark_walnut")  # walnut base
  vis(b, "bed", (x0 + 0.03, y0 + 0.03, 0.3), (x1 - 0.03, y1 - 0.03, 0.5), "fabric_sheet")  # mattress
  # duvet: top slab, rolled edges along both sides and the foot, a 15 cm drape down the sides
  dx0, dx1 = x0 + 0.55, x1 + 0.04
  r = 0.035
  vis(b, "bed", (dx0, y0 - 0.02, 0.5), (dx1 - r, y1 + 0.02, 0.57), "fabric_white")
  span_x(b, "bed", dx0, dx1 - r, y0 - 0.02, 0.535, r, "fabric_white")
  span_x(b, "bed", dx0, dx1 - r, y1 + 0.02, 0.535, r, "fabric_white")
  span_y(b, "bed", dx1 - r, y0 - 0.02, y1 + 0.02, 0.535, r, "fabric_white")
  for yy in (y0 - 0.045, y1 + 0.03):
    vis(b, "bed", (dx0, yy, 0.36), (dx1 - r, yy + 0.015, 0.53), "fabric_white")
    span_x(b, "bed", dx0, dx1 - r, yy + 0.0075, 0.36, 0.012, "fabric_white")
  vis(b, "bed", (dx1 - 0.045, y0, 0.36), (dx1 - 0.03, y1, 0.53), "fabric_white")
  # folded-back top edge of the duvet near the pillows
  span_y(b, "bed", dx0, y0 - 0.01, y1 + 0.01, 0.56, 0.05, "fabric_white")
  # 1 cm runner across the foot, draped over both sides
  rx0, rx1 = x1 - 0.62, x1 - 0.17
  vis(b, "bed", (rx0, y0 - 0.03, 0.57), (rx1, y1 + 0.03, 0.58), "fabric_throw")
  for yy in (y0 - 0.06, y1 + 0.05):
    vis(b, "bed", (rx0, yy, 0.4), (rx1, yy + 0.01, 0.575), "fabric_throw")
  # pillows: two euro standing against the headboard, two sleeping pillows, one lumbar cushion
  for yy in (yc - 0.5, yc + 0.5):
    prim(b, "bed", "ellipsoid", (x0 + 0.17, yy, 0.8), (0.07, 0.31, 0.27), "fabric_sheet", euler=(0, -0.28, 0))
    prim(b, "bed", "ellipsoid", (x0 + 0.42, yy, 0.64), (0.23, 0.36, 0.08), "fabric_white", euler=(0, 0.32, 0))
  prim(b, "bed", "ellipsoid", (x0 + 0.62, yc, 0.66), (0.07, 0.26, 0.1), "fabric_cushion", euler=(0, -0.3, 0))
  b.box_minmax("prop", (x0, y0, 0.0), (x1, y1, 0.6), "collider", group=1)
  props.footprints.append(dict(name="bed", floor="f1", cx=(x0 + x1) / 2, cy=yc, hx=(x1 - x0) / 2, hy=hw, yaw=0.0, z0=0.0, z1=0.7))


def headboard_wall(b):
  """Upholstered leather panels behind the bed on a walnut back panel, art above."""
  x0 = RX0
  ya, yb = BYC - 2.05, BYC + 2.05
  vis(b, "headboard", (x0, ya, 0.0), (x0 + 0.03, yb, 2.45), "wood_dark_walnut")
  ys = [BYC - 1.2 + k * 0.6 for k in range(5)]
  for a, c in zip(ys, ys[1:]):
    vis(b, "headboard", (x0 + 0.03, a + 0.01, 0.35), (x0 + 0.1, c - 0.01, 1.4), "leather_headboard")
  vis(b, "headboard", (x0 + 0.03, ys[0] - 0.02, 1.4), (x0 + 0.11, ys[-1] + 0.02, 1.44), "brushed_metal_brass")
  vis(b, "headboard", (x0 + 0.03, BYC - 0.75, 1.62), (x0 + 0.06, BYC + 0.75, 2.22), "wood_dark_slat")
  art(b, x0 + 0.06, BYC - 0.7, BYC + 0.7, 1.67, 2.17, +1, seed=3)
  b.box_minmax("prop", (x0, ya, 0.0), (x0 + 0.1, yb, 1.44), "collider", group=1)


def table_lamp(b, x, y, z, s=1.0):
  """Brass stem, tapered linen shade (two stacked cylinders) glowing softly."""
  b.cyl("lamp", (x, y, z + 0.01 * s), 0.065 * s, 0.01 * s, "brushed_metal_brass", collide=False)
  b.cyl("lamp", (x, y, z + 0.17 * s), 0.011 * s, 0.15 * s, "brushed_metal_brass", collide=False)
  b.cyl("lamp", (x, y, z + 0.35 * s), 0.14 * s, 0.05 * s, "light_lamp", collide=False)
  b.cyl("lamp", (x, y, z + 0.43 * s), 0.12 * s, 0.03 * s, "light_lamp", collide=False)


def nightstand(b, props, yc, side):
  """Walnut nightstand (0.45 x 0.55 x 0.55) with a drawer, marble top and a table lamp."""
  x0, x1 = 0.08, 0.53
  y0, y1 = yc - 0.275, yc + 0.275
  vis(b, "nightstand", (x0 + 0.04, y0 + 0.04, 0.0), (x1 - 0.04, y1 - 0.04, 0.08), "metal_black")
  vis(b, "nightstand", (x0, y0, 0.08), (x1, y1, 0.53), "wood_dark_walnut")
  vis(b, "nightstand", (x0 - 0.005, y0 - 0.005, 0.53), (x1 + 0.005, y1 + 0.005, 0.555), "marble_vanity")
  vis(b, "nightstand", (x1, y0 + 0.04, 0.33), (x1 + 0.004, y1 - 0.04, 0.335), "wood_dark_slat")  # drawer gap
  vis(b, "nightstand", (x1, yc - 0.08, 0.41), (x1 + 0.02, yc + 0.08, 0.425), "brushed_metal_brass")  # pull
  table_lamp(b, 0.3, yc - side * 0.06, 0.555)
  b.box_minmax("prop", (x0, y0, 0.0), (x1, y1, 0.555), "collider", group=1)
  props.footprints.append(dict(name=f"nightstand{side}", floor="f1", cx=(x0 + x1) / 2, cy=yc, hx=0.225, hy=0.275, yaw=0.0, z0=0.0, z1=1.05))


def joinery_wall(b, props):
  """Entry joinery along the right wall, full height: wardrobe (mirror door), luggage niche, minibar."""
  x0, x1 = JX, RX1
  pre = "joinery"
  top = H  # joinery runs to the ceiling line so nothing ends in mid-air
  # wardrobe y [0.3, 1.5]
  wy0, wy1 = 0.3, 1.5
  vis(b, pre, (x0, wy0, 0.0), (x1, wy1, top), "wood_dark_walnut")
  vis(b, pre, (x0 - 0.006, wy0 + 0.04, 0.1), (x0, (wy0 + wy1) / 2 - 0.005, 2.3), "wood_dark_door")
  vis(b, pre, (x0 - 0.006, (wy0 + wy1) / 2 + 0.005, 0.1), (x0, wy1 - 0.04, 2.3), "wood_dark_door")
  vis(b, pre, (x0 - 0.012, wy0 + 0.1, 0.25), (x0 - 0.006, (wy0 + wy1) / 2 - 0.07, 2.15), "mirror_wardrobe")
  for yy in ((wy0 + wy1) / 2 - 0.035, (wy0 + wy1) / 2 + 0.025):
    vis(b, pre, (x0 - 0.03, yy, 0.9), (x0 - 0.006, yy + 0.012, 1.3), "brushed_metal_brass")
  # luggage niche y [1.5, 2.1]: slatted bench + upright suitcase, cupboard above
  ly0, ly1 = wy1, 2.1
  vis(b, pre, (x0, ly0, 2.0), (x1, ly1, top), "wood_dark_walnut")
  vis(b, pre, (x1 - 0.02, ly0, 0.0), (x1, ly1, 2.0), "wood_dark_slat")  # back
  vis(b, pre, (x0 + 0.02, ly0 + 0.01, 1.985), (x0 + 0.05, ly1 - 0.01, 2.0), "light_strip")  # niche light
  for k in range(4):  # slatted bench top
    yy = ly0 + 0.04 + k * 0.13
    vis(b, pre, (x0 + 0.05, yy, 0.38), (x1 - 0.03, yy + 0.1, 0.41), "wood_dark_walnut")
  for yy in (ly0 + 0.04, ly1 - 0.07):
    vis(b, pre, (x0 + 0.08, yy, 0.0), (x0 + 0.11, yy + 0.03, 0.38), "metal_black")
    vis(b, pre, (x1 - 0.08, yy, 0.0), (x1 - 0.05, yy + 0.03, 0.38), "metal_black")
  # upright hard-shell suitcase with rounded vertical edges, a tan strap, wheels and a handle
  sx0, sx1, sy0, sy1, sz0, sz1 = x0 + 0.12, x0 + 0.37, ly0 + 0.08, ly1 - 0.08, 0.46, 1.08
  rr = 0.035
  vis(b, pre, (sx0 + rr, sy0, sz0), (sx1 - rr, sy1, sz1), "fabric_luggage")
  vis(b, pre, (sx0, sy0 + rr, sz0), (sx1, sy1 - rr, sz1), "fabric_luggage")
  for xx in (sx0 + rr, sx1 - rr):
    for yy in (sy0 + rr, sy1 - rr):
      b.cyl(pre, (xx, yy, (sz0 + sz1) / 2), rr, (sz1 - sz0) / 2, "fabric_luggage", collide=False)
  vis(b, pre, (sx0 - 0.004, sy0 + rr, 0.72), (sx1 + 0.004, sy1 - rr, 0.76), "leather_strap")
  vis(b, pre, (sx0 + 0.09, (sy0 + sy1) / 2 - 0.07, sz1), (sx0 + 0.12, (sy0 + sy1) / 2 + 0.07, sz1 + 0.03), "metal_black")
  for yy in (sy0 + 0.05, sy1 - 0.05):
    span_x(b, pre, sx0 + 0.05, sx0 + 0.08, yy, 0.435, 0.025, "metal_black", kind="cylinder")
    span_x(b, pre, sx1 - 0.08, sx1 - 0.05, yy, 0.435, 0.025, "metal_black", kind="cylinder")
  # minibar y [2.1, 2.95]: base with fridge door, stone top and splash, shelf, coffee station
  my0, my1 = ly1, 2.95
  vis(b, pre, (x0, my0, 0.0), (x1, my1, 0.88), "wood_dark_walnut")
  vis(b, pre, (x0 - 0.006, my0 + 0.03, 0.08), (x0, my0 + 0.43, 0.8), "wood_dark_door")
  vis(b, pre, (x0 - 0.006, my0 + 0.45, 0.08), (x0, my1 - 0.03, 0.8), "wood_dark_door")
  vis(b, pre, (x0 - 0.01, my0 + 0.02, 0.88), (x1, my1 - 0.02, 0.91), "marble_vanity")
  vis(b, pre, (x1 - 0.02, my0, 0.91), (x1, my1, 2.0), "marble_vanity")  # stone splash
  vis(b, pre, (x0 + 0.1, my0 + 0.02, 1.3), (x1 - 0.02, my1 - 0.02, 1.33), "wood_dark_walnut")  # shelf
  vis(b, pre, (x0, my0, 2.0), (x1, my1, top), "wood_dark_walnut")  # top cupboard
  vis(b, pre, (x0 + 0.03, my0 + 0.03, 1.988), (x0 + 0.05, my1 - 0.03, 2.0), "light_strip")  # under-cabinet LED line
  # tray (walnut) with coffee machine: body, brew head, spout, drip tray, cup
  vis(b, pre, (x0 + 0.08, my0 + 0.05, 0.91), (x0 + 0.52, my1 - 0.05, 0.925), "wood_dark_slat")
  cx0, cy0 = x0 + 0.24, my0 + 0.08
  vis(b, pre, (cx0, cy0, 0.925), (cx0 + 0.24, cy0 + 0.2, 0.96), "metal_black")  # base
  vis(b, pre, (cx0 + 0.12, cy0, 0.96), (cx0 + 0.24, cy0 + 0.2, 1.24), "metal_black")  # body (back)
  vis(b, pre, (cx0 + 0.02, cy0 + 0.02, 1.16), (cx0 + 0.12, cy0 + 0.18, 1.24), "brushed_metal_steel")  # brew head
  b.cyl(pre, (cx0 + 0.06, cy0 + 0.1, 1.135), 0.012, 0.025, "brushed_metal_steel", collide=False)  # spout
  vis(b, pre, (cx0 + 0.01, cy0 + 0.03, 0.96), (cx0 + 0.12, cy0 + 0.17, 0.97), "brushed_metal_steel")  # drip tray
  b.cyl(pre, (cx0 + 0.06, cy0 + 0.1, 1.0), 0.03, 0.03, "ceramic_white", collide=False)  # cup
  # two cups and saucers, kettle, a row of small bottles on the shelf
  for k, yy in enumerate((my0 + 0.4, my0 + 0.5)):
    b.cyl(pre, (x0 + 0.17, yy, 0.928), 0.055, 0.003, "ceramic_white", collide=False)
    b.cyl(pre, (x0 + 0.17, yy, 0.96), 0.035, 0.03, "ceramic_white", collide=False)
  b.cyl(pre, (x0 + 0.35, my0 + 0.6, 1.02), 0.07, 0.095, "brushed_metal_steel", collide=False)
  b.cyl(pre, (x0 + 0.35, my0 + 0.6, 1.12), 0.04, 0.008, "metal_black", collide=False)
  for k in range(4):
    b.cyl(pre, (x0 + 0.3, my0 + 0.15 + k * 0.09, 1.41), 0.028, 0.08, "glass_bottle", collide=False)
  for k in range(3):
    b.cyl(pre, (x0 + 0.3, my1 - 0.2 + k * 0.07 - 0.07, 1.38), 0.03, 0.05, "glass_shower", collide=False)
  b.box_minmax("prop", (x0, wy0, 0.0), (x1, my1, 2.4), "collider", group=1)
  props.footprints.append(dict(name="joinery", floor="f1", cx=(x0 + x1) / 2, cy=(wy0 + my1) / 2, hx=(x1 - x0) / 2,
                               hy=(my1 - wy0) / 2, yaw=0.0, z0=0.0, z1=2.4))


def tv_wall(b, props, place):
  """Walnut panel with dark slats, a wall-mounted TV with a dim welcome screen over a flat-front credenza."""
  x1 = RX1
  pre = "tvwall"
  ya, yb = BYC - 1.45, BYC + 1.45
  vis(b, pre, (x1 - 0.03, ya, 0.0), (x1, yb, 2.45), "wood_dark_walnut")
  n = 28
  for i in range(n):
    yy = ya + 0.05 + i * ((yb - ya - 0.1) / n)
    vis(b, pre, (x1 - 0.06, yy, 0.62), (x1 - 0.03, yy + 0.05, 2.45), "wood_dark_slat")
  # TV 55": 1.23 x 0.71
  vis(b, pre, (x1 - 0.1, BYC - 0.62, 1.0), (x1 - 0.06, BYC + 0.62, 1.72), "metal_black")
  vis(b, pre, (x1 - 0.105, BYC - 0.6, 1.02), (x1 - 0.1, BYC + 0.6, 1.70), "light_tv")
  vis(b, pre, (x1 - 0.107, BYC - 0.5, 1.28), (x1 - 0.105, BYC + 0.5, 1.5), "light_tv_glow")  # soft welcome panel
  vis(b, pre, (x1 - 0.11, BYC - 0.18, 1.37), (x1 - 0.107, BYC + 0.18, 1.4), "light_strip")  # welcome line
  b.box_minmax("prop", (x1 - 0.1, ya, 0.62), (x1, yb, 2.45), "collider", group=1)
  # credenza 2.2 x 0.45 x 0.6: thin black legs, walnut body, three flat doors, brass pulls
  cx0, cx1 = x1 - 0.06 - 0.45, x1 - 0.06
  cy0, cy1 = BYC - 1.1, BYC + 1.1
  for xx in (cx0 + 0.04, cx1 - 0.06):
    for yy in (cy0 + 0.05, cy1 - 0.07):
      vis(b, "credenza", (xx, yy, 0.0), (xx + 0.02, yy + 0.02, 0.15), "metal_black")
  vis(b, "credenza", (cx0, cy0, 0.15), (cx1, cy1, 0.6), "wood_dark_walnut")
  for k in (1, 2):
    yy = cy0 + k * (cy1 - cy0) / 3
    vis(b, "credenza", (cx0 - 0.004, yy - 0.003, 0.17), (cx0, yy + 0.003, 0.58), "wood_dark_slat")
  for k in range(3):
    yy = cy0 + (k + 0.5) * (cy1 - cy0) / 3
    vis(b, "credenza", (cx0 - 0.02, yy - 0.09, 0.53), (cx0 - 0.004, yy + 0.09, 0.545), "brushed_metal_brass")
  b.box_minmax("prop", (cx0, cy0, 0.0), (cx1, cy1, 0.6), "collider", group=1)
  props.footprints.append(dict(name="credenza", floor="f1", cx=(cx0 + cx1) / 2, cy=BYC, hx=(cx1 - cx0) / 2, hy=1.1, yaw=0.0, z0=0.0, z1=0.6))
  # styling: brass tray with two books, a vase and a small plant
  vis(b, "credenza", (cx0 + 0.1, cy0 + 0.25, 0.6), (cx0 + 0.36, cy0 + 0.6, 0.61), "brushed_metal_brass")
  vis(b, "credenza", (cx0 + 0.12, cy0 + 0.28, 0.61), (cx0 + 0.34, cy0 + 0.56, 0.635), "fabric_book_a")
  vis(b, "credenza", (cx0 + 0.14, cy0 + 0.31, 0.635), (cx0 + 0.33, cy0 + 0.53, 0.655), "fabric_book_b")
  place(b, "ceramic_vase_01", cx0 + 0.22, cy1 - 0.35, 0.6, W_, "f1", collide=False, scale=0.8, label="credenza vase")
  place(b, "potted_plant_04", cx0 + 0.22, cy1 - 0.8, 0.6, W_, "f1", collide=False, label="credenza succulent")


def bathroom(b, props):
  pre = "bath"
  t = 0.012
  vis(b, pre, (RX0, RY0, 0.0), (BX, RY0 + t, 2.45), "polished_stone_wall")
  vis(b, pre, (RX0, RY0, 0.0), (RX0 + t, BY, 2.45), "polished_stone_wall")
  vis(b, pre, (RX0, BY - t, 0.0), (BX, BY, 2.45), "polished_stone_wall")
  vis(b, pre, (BX - t, RY0, 0.0), (BX, BDOOR[0], 2.45), "polished_stone_wall")
  vis(b, pre, (BX - t, BDOOR[1], 0.0), (BX, BY, 2.45), "polished_stone_wall")
  vis(b, pre, (BX - t, BDOOR[0], DOOR_H), (BX, BDOOR[1], 2.45), "polished_stone_wall")
  # walk-in shower x [0, 1.1], y [0, 1.3]: warm sand mosaic, linear drain, glass screen, rain head
  sx1, sy1 = 1.1, 1.3
  vis(b, pre, (RX0 + t, RY0 + t, 0.0), (sx1, RY0 + 0.025, 2.3), "tile_wall_shower")
  vis(b, pre, (RX0 + t, RY0 + t, 0.0), (RX0 + 0.025, sy1, 2.3), "tile_wall_shower")
  vis(b, pre, (0.1, sy1 - 0.12, 0.004), (sx1 - 0.08, sy1 - 0.07, 0.009), "brushed_metal_steel")  # drain
  vis(b, pre, (RX0, sy1 - 0.008, 0.0), (0.85, sy1 + 0.008, 2.0), "glass_shower")
  vis(b, pre, (RX0, sy1 - 0.012, 1.98), (0.85, sy1 + 0.012, 2.0), "metal_black")
  vis(b, pre, (0.83, sy1 - 0.012, 0.0), (0.85, sy1 + 0.012, 2.0), "metal_black")
  b.box_minmax("prop", (RX0, sy1 - 0.02, 0.0), (0.85, sy1 + 0.02, 2.0), "collider", group=1)
  b.cyl(pre, (0.5, 0.65, 2.19), 0.15, 0.008, "brushed_metal_brass", collide=False)  # round rain head
  vis(b, pre, (0.49, 0.025, 2.2), (0.51, 0.65, 2.22), "brushed_metal_brass")  # arm
  vis(b, pre, (0.42, 0.025, 1.0), (0.58, 0.035, 1.2), "brushed_metal_brass")  # mixer plate
  b.cyl(pre, (0.5, 0.05, 1.1), 0.025, 0.02, "brushed_metal_brass", collide=False)
  b.cyl(pre, (0.8, 0.045, 1.3), 0.011, 0.4, "brushed_metal_brass", collide=False)  # hand-shower rail
  b.cyl(pre, (0.8, 0.07, 1.62), 0.035, 0.06, "brushed_metal_brass", collide=False)  # hand shower
  vis(b, pre, (0.025, 0.25, 1.05), (0.12, 0.9, 1.07), "marble_vanity")  # niche shelf
  WALLS.append(dict(name="shower_screen", floor="f1", cx=0.425, cy=sy1, hx=0.425, hy=0.02, yaw=0.0, z0=0.0, z1=2.0))
  # vanity: floating walnut cabinet with stone top + vessel basin, mirror with light
  vy0, vy1, vd = 1.5, 2.7, 0.55
  vc = (vy0 + vy1) / 2
  vis(b, pre, (RX0 + t, vy0, 0.45), (vd, vy1, 0.82), "wood_dark_walnut")
  vis(b, pre, (RX0 + t, vy0 - 0.01, 0.82), (vd + 0.01, vy1 + 0.01, 0.86), "marble_vanity")
  prim(b, pre, "ellipsoid", (0.31, vc, 0.9), (0.2, 0.2, 0.07), "ceramic_white")  # vessel basin
  vis(b, pre, (0.05, vc - 0.015, 0.86), (0.08, vc + 0.015, 1.12), "brushed_metal_brass")
  vis(b, pre, (0.05, vc - 0.015, 1.09), (0.18, vc + 0.015, 1.115), "brushed_metal_brass")
  vis(b, pre, (RX0 + t, vy0 + 0.05, 1.05), (RX0 + t + 0.01, vy1 - 0.05, 1.95), "mirror_bath")
  vis(b, pre, (RX0 + t, vy0 + 0.05, 1.95), (RX0 + t + 0.03, vy1 - 0.05, 1.98), "light_strip")
  vis(b, pre, (0.15, vy0 + 0.12, 0.86), (0.4, vy0 + 0.3, 0.9), "fabric_white")
  vis(b, pre, (0.16, vy0 + 0.13, 0.9), (0.39, vy0 + 0.29, 0.94), "fabric_white")
  b.box_minmax("prop", (RX0, vy0, 0.0), (vd, vy1, 0.86), "collider", group=1)
  props.footprints.append(dict(name="vanity", floor="f1", cx=vd / 2, cy=vc, hx=vd / 2, hy=(vy1 - vy0) / 2, yaw=0.0, z0=0.0, z1=0.95))
  # full-width stone ledge (concealed cistern + shelf) from the shower to the partition, wall-hung toilet
  lx0, lx1, ld = sx1, BX - t, 0.2
  vis(b, pre, (lx0, RY0 + t, 0.0), (lx1, ld, 1.15), "polished_stone_wall")
  vis(b, pre, (lx0, RY0 + t, 1.15), (lx1, ld + 0.01, 1.18), "marble_vanity")
  tx = 1.72
  vis(b, pre, (tx - 0.1, ld, 0.95), (tx + 0.1, ld + 0.006, 1.05), "brushed_metal_brass")  # flush plate
  vis(b, pre, (tx - 0.13, ld, 0.24), (tx + 0.13, ld + 0.2, 0.4), "ceramic_white")  # neck to the wall
  prim(b, pre, "ellipsoid", (tx, ld + 0.27, 0.33), (0.18, 0.27, 0.1), "ceramic_white")  # bowl
  prim(b, pre, "ellipsoid", (tx, ld + 0.28, 0.43), (0.185, 0.26, 0.018), "ceramic_white")  # seat lid
  b.box_minmax("prop", (lx0, RY0, 0.0), (lx1, ld, 1.18), "collider", group=1)
  b.box_minmax("prop", (tx - 0.19, ld, 0.0), (tx + 0.19, ld + 0.54, 0.45), "collider", group=1)
  props.footprints.append(dict(name="ledge", floor="f1", cx=(lx0 + lx1) / 2, cy=(RY0 + t + ld) / 2, hx=(lx1 - lx0) / 2,
                               hy=(ld - RY0 - t) / 2, yaw=0.0, z0=0.0, z1=1.18))
  props.footprints.append(dict(name="toilet", floor="f1", cx=tx, cy=ld + 0.27, hx=0.19, hy=0.265, yaw=0.0, z0=0.0, z1=0.45))
  # towel rail on the back partition: brass bars with a towel draped over the top bar
  rx0, rx1 = 1.2, 1.9
  for zz in (0.95, 1.1, 1.25, 1.4):
    span_x(b, pre, rx0, rx1, BY - 0.05, zz, 0.01, "brushed_metal_brass", kind="cylinder")
  for xx in (rx0 + 0.02, rx1 - 0.02):
    vis(b, pre, (xx - 0.012, BY - 0.06, 0.9), (xx + 0.012, BY - t, 1.45), "brushed_metal_brass")
  span_x(b, pre, rx0 + 0.1, rx1 - 0.1, BY - 0.05, 1.41, 0.025, "fabric_white")
  vis(b, pre, (rx0 + 0.1, BY - 0.085, 1.0), (rx1 - 0.1, BY - 0.07, 1.41), "fabric_white")
  vis(b, pre, (rx0 + 0.1, BY - 0.035, 1.12), (rx1 - 0.1, BY - 0.022, 1.41), "fabric_white")
  props.footprints.append(dict(name="towel_rail", floor="f1", cx=1.55, cy=BY - 0.05, hx=0.35, hy=0.04, yaw=0.0, z0=0.85, z1=1.5))
  # bath mat 0.6 x 0.45 by the shower opening
  vis(b, pre, (1.15, 0.8, 0.006), (1.6, 1.4, 0.014), "fabric_white")


def curtains(b):
  """Blackout panels stacked at both window ends, a sheer drawn part-way, a full-depth pelmet bulkhead."""
  pre = "curtain"
  yb = RY1 - 0.14
  vis(b, pre, (RX0, yb - 0.3, 2.45), (RX1, RY1, H), "finish_ceiling")  # bulkhead over the curtain track
  vis(b, pre, (RX0 + 0.05, yb - 0.3, 2.44), (RX1 - 0.05, yb - 0.27, 2.45), "light_cove")  # cove line
  for xa, xb in ((RX0 + 0.02, 0.5), (3.7, RX1 - 0.02)):
    n = 5
    w = (xb - xa) / n
    for i in range(n):
      off = 0.035 if i % 2 else 0.0
      vis(b, pre, (xa + i * w, yb - 0.05 + off, 0.02), (xa + (i + 1) * w + 0.01, yb + off, 2.44), "fabric_curtain")
  n = 10
  xa, xb = 0.5, 1.7
  w = (xb - xa) / n
  for i in range(n):
    off = 0.025 if i % 2 else 0.0
    vis(b, pre, (xa + i * w, yb + 0.03 + off, 0.03), (xa + (i + 1) * w + 0.005, yb + 0.034 + off, 2.44), "glass_sheer")
  b.box_minmax("prop", (RX0, yb - 0.06, 0.0), (0.5, RY1, 2.44), "collider", group=1)
  b.box_minmax("prop", (3.7, yb - 0.06, 0.0), (RX1, RY1, 2.44), "collider", group=1)
  WALLS.append(dict(name="curtain_l", floor="f1", cx=0.25, cy=RY1 - 0.1, hx=0.25, hy=0.1, yaw=0.0, z0=0.0, z1=2.44))
  WALLS.append(dict(name="curtain_r", floor="f1", cx=3.95, cy=RY1 - 0.1, hx=0.25, hy=0.1, yaw=0.0, z0=0.0, z1=2.44))


def window_wall(b):
  """Full-width window: 0.15 m upstand, glass to 2.55 m, black mullions; outside view is visual."""
  y0, y1 = RY1, RY1 + 0.2
  sill, head = 0.15, 2.55
  wall_run(b, "x", y0, y1, RX0 - TW, RX1 + TW, ops=[(RX0 + 0.05, RX1 - 0.05, sill, head)], name="hr_wall_window")
  vis(b, "window", (RX0 + 0.05, y0 + 0.09, sill), (RX1 - 0.05, y0 + 0.11, head), "glass_window")
  for xm in (RX0 + 0.05, 1.42, 2.78, RX1 - 0.09):
    vis(b, "window", (xm, y0 + 0.06, sill), (xm + 0.04, y0 + 0.14, head), "metal_black")
  vis(b, "window", (RX0 + 0.05, y0 + 0.06, head - 0.04), (RX1 - 0.05, y0 + 0.14, head), "metal_black")
  vis(b, "window", (RX0 + 0.05, y0 + 0.06, sill), (RX1 - 0.05, y0 + 0.14, sill + 0.04), "metal_black")
  vis(b, "window", (RX0 + 0.05, y0 - 0.02, sill - 0.02), (RX1 - 0.05, y0 + 0.06, sill + 0.01), "marble_vanity")


def plaque(b, x, yface, side):
  """Small dark room-number plaque with brass digits."""
  y0, y1 = sorted((yface, yface + side * 0.012))
  vis(b, "cdoor", (x - 0.08, y0, 1.42), (x + 0.08, y1, 1.56), "metal_plaque")
  y0, y1 = sorted((yface, yface + side * 0.016))
  for k in range(3):
    xx = x - 0.045 + k * 0.035
    vis(b, "cdoor", (xx, y0, 1.455), (xx + 0.012, y1, 1.525), "brushed_metal_brass")


def sconce(b, x, yface, side):
  """Slim wall sconce: brass backplate and a warm linen shade (0.10 x 0.28 m)."""
  y0, y1 = sorted((yface, yface + side * 0.012))
  vis(b, "sconce", (x - 0.04, y0, 1.6), (x + 0.04, y1, 1.92), "brushed_metal_brass")
  y0, y1 = sorted((yface + side * 0.012, yface + side * 0.09))
  vis(b, "sconce", (x - 0.05, y0, 1.62), (x + 0.05, y1, 1.9), "light_sconce")


def guest_door(b, x, yface, side):
  """Neighbour guest door set 0.12 m back in a walnut-lined niche (the wall has an opening here).

  yface: corridor-side wall face; side: +1 if the corridor is at +y of this face."""
  depth = 0.12
  into = -side  # direction into the wall
  def yr(a, c):
    return sorted((yface + into * a, yface + into * c))
  # door leaf at the back of the niche (collides: closes the opening)
  ly0, ly1 = yr(depth, TW)
  wbox(b, "hr_wall_door", (x - NDW, ly0, 0.0), (x + NDW, ly1, NDH), "wood_dark_door")
  # niche lining: jambs and head (walnut)
  jy0, jy1 = yr(0.0, depth)
  vis(b, "hr_wall_niche", (x - NDW, jy0, 0.0), (x - NDW + 0.02, jy1, NDH), "wood_dark_walnut")
  vis(b, "hr_wall_niche", (x + NDW - 0.02, jy0, 0.0), (x + NDW, jy1, NDH), "wood_dark_walnut")
  vis(b, "hr_wall_niche", (x - NDW, jy0, NDH - 0.02), (x + NDW, jy1, NDH), "wood_dark_walnut")
  # architrave on the corridor face
  ay0, ay1 = yr(-0.02, 0.0)
  vis(b, "hr_wall_niche", (x - NDW - 0.07, ay0, 0.0), (x - NDW, ay1, NDH + 0.07), "wood_dark_slat")
  vis(b, "hr_wall_niche", (x + NDW, ay0, 0.0), (x + NDW + 0.07, ay1, NDH + 0.07), "wood_dark_slat")
  vis(b, "hr_wall_niche", (x - NDW - 0.07, ay0, NDH), (x + NDW + 0.07, ay1, NDH + 0.07), "wood_dark_slat")
  # lever handle + lock plate on the leaf face
  hy0, hy1 = yr(depth - 0.025, depth)
  hx = x + side * 0.0 + 0.36
  vis(b, "cdoor", (hx - 0.02, hy0, 0.95), (hx + 0.02, hy1, 1.2), "brushed_metal_brass")
  hy0, hy1 = yr(depth - 0.05, depth - 0.025)
  vis(b, "cdoor", (hx - 0.15, hy0, 1.02), (hx + 0.02, hy1, 1.04), "brushed_metal_brass")
  plaque(b, x + NDW + 0.25, yface, side)
  sconce(b, x - NDW - 0.35, yface, side)


def wainscot(b, yface, side, x0, x1, gaps):
  """Walnut wainscot below a chair rail on a corridor wall, skipping door openings."""
  pts = [x0]
  for g0, g1 in sorted(gaps):
    pts += [g0, g1]
  pts.append(x1)
  y0, y1 = sorted((yface, yface + side * 0.02))
  ry0, ry1 = sorted((yface, yface + side * 0.035))
  for a, c in zip(pts[::2], pts[1::2]):
    if c - a < 0.01:
      continue
    vis(b, "hr_wall_wainscot", (a, y0, 0.0), (c, y1, 0.9), "wood_dark_walnut")
    vis(b, "hr_wall_wainscot", (a, ry0, 0.0), (c, ry1, 0.12), "wood_dark_slat")  # skirting
    vis(b, "hr_wall_wainscot", (a, ry0, 0.9), (c, ry1, 0.94), "wood_dark_slat")  # chair rail
  # cornice band capping the wall
  cy0, cy1 = sorted((yface, yface + side * 0.05))
  vis(b, "hr_wall_cornice", (x0, cy0, 2.42), (x1, cy1, H), "finish_ceiling")
  dy0, dy1 = sorted((yface + side * 0.05, yface + side * 0.06))
  vis(b, "hr_wall_cornice", (x0, dy0, 2.42), (x1, dy1, 2.44), "light_cove")  # warm cove line under it


def corridor(b, props, place):
  rs_gaps = [(x - NDW - 0.07, x + NDW + 0.07) for x in NDOORS_ROOMSIDE] + [(DOOR[0] - 0.08, DOOR[1] + 0.08)]
  op_gaps = [(x - NDW - 0.07, x + NDW + 0.07) for x in NDOORS_OPP]
  wainscot(b, CY1, -1, CX0, CX1, rs_gaps)
  wainscot(b, CY0, 1, CX0, CX1, op_gaps)
  # carpet: navy base with a quiet tone-on-tone stripe along the axis and a dark border
  vis(b, "cfloor", (CX0, CY0, 0.0), (CX1, CY0 + 0.22, 0.008), "carpet_corridor_border")
  vis(b, "cfloor", (CX0, CY1 - 0.22, 0.0), (CX1, CY1, 0.008), "carpet_corridor_border")
  ym = (CY0 + CY1) / 2
  for yy in (ym - 0.42, ym + 0.42):
    vis(b, "cfloor", (CX0, yy - 0.03, 0.0), (CX1, yy + 0.03, 0.0075), "carpet_corridor_stripe")
  for x in NDOORS_ROOMSIDE:
    guest_door(b, x, CY1, -1)
  for x in NDOORS_OPP:
    guest_door(b, x, CY0, 1)
  # our door: frame + plaque + sconce on the corridor side
  dx0, dx1 = DOOR
  vis(b, "cdoor", (dx0 - 0.08, CY1 - 0.035, 0.0), (dx0, CY1, DOOR_H + 0.08), "wood_dark_slat")
  vis(b, "cdoor", (dx1, CY1 - 0.035, 0.0), (dx1 + 0.08, CY1, DOOR_H + 0.08), "wood_dark_slat")
  vis(b, "cdoor", (dx0 - 0.08, CY1 - 0.035, DOOR_H), (dx1 + 0.08, CY1, DOOR_H + 0.08), "wood_dark_slat")
  plaque(b, dx1 + 0.3, CY1, -1)
  sconce(b, dx0 - 0.4, CY1, -1)
  # far end (+x): console table, mirror, vase and succulent
  cx = CX1
  vis(b, "console", (cx - 0.4, -1.75, 0.0), (cx, -0.65, 0.04), "metal_black")
  vis(b, "console", (cx - 0.38, -1.73, 0.72), (cx, -0.67, 0.76), "marble_vanity")
  for yy in (-1.7, -0.72):
    vis(b, "console", (cx - 0.36, yy, 0.04), (cx - 0.33, yy + 0.02, 0.72), "brushed_metal_brass")
  vis(b, "console", (cx - 0.03, -1.6, 0.76), (cx - 0.02, -0.8, 0.79), "brushed_metal_brass")
  vis(b, "console", (cx - 0.012, -1.65, 1.1), (cx, -0.75, 2.1), "mirror_wardrobe")
  vis(b, "console", (cx - 0.02, -1.69, 1.06), (cx - 0.012, -0.71, 2.14), "brushed_metal_brass")  # mirror frame
  b.box_minmax("prop", (cx - 0.4, -1.75, 0.0), (cx, -0.65, 0.8), "collider", group=1)
  props.footprints.append(dict(name="console", floor="f1", cx=cx - 0.2, cy=-1.2, hx=0.2, hy=0.55, yaw=0.0, z0=0.0, z1=0.76))
  place(b, "ceramic_vase_01", cx - 0.2, -1.45, 0.76, W_, "f1", collide=False, label="console vase")
  place(b, "potted_plant_04", cx - 0.2, -0.95, 0.76, W_, "f1", collide=False, label="console succulent")
  # near end (-x): framed window and a large plant
  place(b, "potted_plant_02", CX0 + 0.45, CY0 + 0.45, 0.0, E, "f1", label="corridor plant")


def end_window(b):
  """Corridor end window at -x with a black frame, centre mullion and stone sill."""
  y0, y1, z0, z1 = CY0 + 0.35, CY1 - 0.35, 0.6, 2.3
  xw = CX0 - TW
  vis(b, "window", (xw + 0.06, y0, z0), (xw + 0.08, y1, z1), "glass_window")
  for lo, hi in (((xw + 0.04, y0, z0), (xw + 0.11, y0 + 0.05, z1)), ((xw + 0.04, y1 - 0.05, z0), (xw + 0.11, y1, z1)),
                 ((xw + 0.04, y0, z1 - 0.05), (xw + 0.11, y1, z1)), ((xw + 0.04, y0, z0), (xw + 0.11, y1, z0 + 0.05)),
                 ((xw + 0.04, (y0 + y1) / 2 - 0.02, z0), (xw + 0.11, (y0 + y1) / 2 + 0.02, z1))):
    vis(b, "window", lo, hi, "metal_black")
  vis(b, "window", (xw - 0.02, y0 - 0.03, z0 - 0.04), (CX0 + 0.05, y1 + 0.03, z0), "marble_vanity")


def room_trim(b):
  """Walnut skirting on every room wall and a slim ceiling cornice with a warm cove line."""
  sk = "wood_dark_slat"
  runs_y = [  # (x_face, side, y0, y1)
    (RX0, +1, BYW, RY1), (RX1, -1, BYW, RY1), (RX1, -1, RY0, 0.3),
    (BXW, +1, BYW - 0.12, BYW),
  ]
  for xf, sd, a, c in runs_y:
    x0, x1 = sorted((xf, xf + sd * 0.012))
    vis(b, "hr_wall_skirt", (x0, a, 0.0), (x1, c, 0.1), sk)
  runs_x = [  # (y_face, side, x0, x1)
    (BYW, +1, RX0, BXW), (RY0, +1, BXW + 0.1, DOOR[0]), (RY0, +1, DOOR[1], JX), (RY1, -1, RX0, 0.02),
  ]
  for yf, sd, a, c in runs_x:
    y0, y1 = sorted((yf, yf + sd * 0.012))
    vis(b, "hr_wall_skirt", (a, y0, 0.0), (c, y1, 0.1), sk)
  # entry side of the bathroom partition, behind the parked slider / open door
  vis(b, "hr_wall_skirt", (BXW, BDOOR[1], 0.0), (BXW + 0.012, BYW, 0.1), sk)
  # cornice (room): left and right walls of the bedroom/lounge, bathroom back partition, entry walls
  for lo, hi in (((RX0, BYW, 2.62), (RX0 + 0.04, RY1 - 0.44, H)), ((RX1 - 0.04, BYW, 2.62), (RX1, RY1 - 0.44, H)),
                 ((RX0, BYW, 2.62), (BXW, BYW + 0.04, H)), ((BXW, RY0, 2.62), (BXW + 0.04, BYW, H)),
                 ((BXW, RY0, 2.62), (JX, RY0 + 0.04, H))):
    vis(b, "hr_wall_cornice", lo, hi, "finish_ceiling")


def desk_chair(b, props, x, y):
  """Modern desk chair facing +x: slim black legs, cream leather seat, curved low back."""
  pre = "chair"
  s = 0.225  # half seat
  for dx in (-s + 0.03, s - 0.03):
    for dy in (-s + 0.03, s - 0.03):
      b.cyl(pre, (x + dx, y + dy, 0.21), 0.011, 0.21, "metal_black", collide=False)
  vis(b, pre, (x - s + 0.01, y - s + 0.01, 0.41), (x + s - 0.01, y + s - 0.01, 0.43), "metal_black")
  vis(b, pre, (x - s, y - s, 0.43), (x + s, y + s, 0.45), "leather_headboard")
  prim(b, pre, "ellipsoid", (x, y, 0.455), (s, s, 0.03), "leather_headboard")
  # back: three panels on a shallow arc behind the seat (-x), plus two posts
  bx = x - s + 0.02
  vis(b, pre, (bx - 0.02, y - 0.12, 0.58), (bx + 0.02, y + 0.12, 0.82), "leather_headboard")
  for sd in (-1, 1):
    b.box(pre, (bx + 0.05, y + sd * 0.18, 0.7), (0.02, 0.07, 0.12), "leather_headboard", yaw=-sd * 0.6, collide=False)
    b.cyl(pre, (bx + 0.02, y + sd * 0.12, 0.52), 0.01, 0.08, "metal_black", collide=False)
  # collider: only the part of the chair outside the desk (the rest is tucked under the top)
  b.box_minmax("prop", (bx - 0.03, y - s, 0.0), (min(x + s, 3.6), y + s, 0.82), "collider", group=1)
  props.footprints.append(dict(name="desk chair", floor="f1", cx=(bx - 0.03 + 3.6) / 2, cy=y, hx=(3.6 - bx + 0.03) / 2,
                               hy=s, yaw=0.0, z0=0.0, z1=0.82))


def lounge(b, props, place):
  # rug centred under the armchair + side table
  vis(b, "rug", (0.4, 7.3, 0.006), (2.2, 8.7, 0.014), "fabric_rug")
  place(b, "modern_arm_chair_01", 1.0, 7.85, 0.0, -0.75, "f1", label="armchair")
  # side table: round marble top on a brass pedestal
  tx, ty = 1.75, 8.35
  b.cyl("sidetable", (tx, ty, 0.015), 0.17, 0.015, "brushed_metal_brass", collide=False)
  b.cyl("sidetable", (tx, ty, 0.27), 0.022, 0.24, "brushed_metal_brass", collide=False)
  b.cyl("sidetable", (tx, ty, 0.525), 0.25, 0.015, "marble_vanity", collide=False)
  b.box_minmax("prop", (tx - 0.24, ty - 0.24, 0.0), (tx + 0.24, ty + 0.24, 0.54), "collider", group=1)
  props.footprints.append(dict(name="side table", floor="f1", cx=tx, cy=ty, hx=0.25, hy=0.25, yaw=0.0, z0=0.0, z1=0.54))
  place(b, "potted_plant_04", tx + 0.08, ty + 0.05, 0.54, S, "f1", collide=False, label="side table succulent", lint=False)
  vis(b, "sidetable", (tx - 0.15, ty - 0.12, 0.54), (tx + 0.0, ty + 0.08, 0.565), "fabric_book_b")
  # floor lamp behind the armchair (in the corner by the curtain stack)
  fx, fy = 0.35, 8.45
  b.cyl("floorlamp", (fx, fy, 0.012), 0.15, 0.012, "metal_black", collide=False)
  b.cyl("floorlamp", (fx, fy, 0.75), 0.012, 0.74, "brushed_metal_brass", collide=False)
  b.cyl("floorlamp", (fx, fy, 1.47), 0.2, 0.08, "light_lamp", collide=False)
  b.cyl("floorlamp", (fx, fy, 1.58), 0.17, 0.03, "light_lamp", collide=False)
  b.box_minmax("prop", (fx - 0.15, fy - 0.15, 0.0), (fx + 0.15, fy + 0.15, 1.6), "collider", group=1)
  props.footprints.append(dict(name="floor lamp", floor="f1", cx=fx, cy=fy, hx=0.15, hy=0.15, yaw=0.0, z0=0.0, z1=1.6))
  # work desk against the right wall by the window: walnut, brass lamp, leather pad, diptych above
  dx0, dx1, dy0, dy1 = 3.62, RX1, 7.05, 8.55
  vis(b, "desk", (dx0, dy0, 0.72), (dx1, dy1, 0.76), "wood_dark_walnut")
  for yy in (dy0, dy1 - 0.04):
    vis(b, "desk", (dx0 + 0.02, yy, 0.0), (dx1, yy + 0.04, 0.72), "wood_dark_slat")
  vis(b, "desk", (dx0 + 0.25, dy0 + 0.04, 0.6), (dx1, dy1 - 0.04, 0.72), "wood_dark_walnut")
  b.box_minmax("prop", (dx0, dy0, 0.0), (dx1, dy1, 0.76), "collider", group=1)
  props.footprints.append(dict(name="desk", floor="f1", cx=(dx0 + dx1) / 2, cy=(dy0 + dy1) / 2, hx=(dx1 - dx0) / 2, hy=(dy1 - dy0) / 2, yaw=0.0, z0=0.0, z1=0.76))
  table_lamp(b, 4.0, 8.3, 0.76, s=0.95)
  vis(b, "desk", (3.75, 7.45, 0.76), (4.1, 8.0, 0.765), "leather_bench")
  for a0, a1, seed in ((7.25, 7.75, 5), (7.85, 8.35, 8)):
    vis(b, "desk", (RX1 - 0.03, a0, 1.25), (RX1, a1, 1.95), "metal_black")
    art(b, RX1 - 0.03, a0 + 0.03, a1 - 0.03, 1.28, 1.92, -1, seed=seed, style="stripes")
  desk_chair(b, props, 3.53, 7.75)


def city(b):
  """Visual-only skyline in front of and beside the window wall. The room is on a high floor."""
  rnd = random.Random(11)
  pre = "city"
  (px0, py0), (px1, py1) = PLATE
  # our own tower: slab edge and a banded curtain-wall facade dropping away below the floor plate
  vis(b, pre, (px0, py0, -0.35), (px1, py1, -0.02), "concrete_slab", group=2)
  vis(b, pre, (px0 + 0.1, py0 + 0.1, -60.0), (px1 - 0.1, py1 - 0.1, -0.35), "facade_tower", group=2)
  for k in range(12):
    zt = -1.2 - k * 3.6
    vis(b, pre, (px0, py0, zt - 1.9), (px1, py1, zt), "metal_tower_glass", group=2)
  # towers: >= 30 m from the facade, only in front (+y) and to the sides, never behind the corridor
  ref = (2.1, RY1 + 0.2)
  placed = []
  tints = ["facade_tower", "facade_tower_warm", "facade_tower_cool", "facade_tower_sand"]
  for _ in range(600):
    if len(placed) >= 22:
      break
    ang = rnd.uniform(math.radians(8), math.radians(172))
    r = rnd.uniform(38, 210)
    cx, cy = ref[0] + r * math.cos(ang), ref[1] + r * math.sin(ang)
    w, d = rnd.uniform(14, 30), rnd.uniform(14, 30)
    gx = max(px0 - (cx + w / 2), (cx - w / 2) - px1, 0.0)
    gy = max(py0 - (cy + d / 2), (cy - d / 2) - py1, 0.0)
    if math.hypot(gx, gy) < 30 or cy - d / 2 < RY1 - 4:  # >= 30 m from the facade, nothing beside the corridor
      continue
    if any(abs(cx - p[0]) < (w + p[2]) / 2 + 8 and abs(cy - p[1]) < (d + p[3]) / 2 + 8 for p in placed):
      continue
    top = rnd.uniform(-32, -8) if r < 80 else (rnd.uniform(-14, 18) if r < 140 else rnd.uniform(0, 42))
    placed.append((cx, cy, w, d, top))
  n_geoms = 0
  for cx, cy, w, d, top in placed:
    glassy = rnd.random() < 0.35
    body = "metal_tower_glass" if glassy else rnd.choice(tints)
    z0 = -80.0
    vis(b, pre, (cx - w / 2, cy - d / 2, z0), (cx + w / 2, cy + d / 2, top), body, group=2)
    # setback crown + rooftop plant box
    if rnd.random() < 0.6:
      sw, sd, sh = w * rnd.uniform(0.55, 0.8), d * rnd.uniform(0.55, 0.8), rnd.uniform(3.5, 8)
      vis(b, pre, (cx - sw / 2, cy - sd / 2, top), (cx + sw / 2, cy + sd / 2, top + sh), body, group=2)
      vis(b, pre, (cx - sw / 5, cy - sd / 5, top + sh), (cx + sw / 5, cy + sd / 5, top + sh + 2.2), "facade_tower", group=2)
    else:
      vis(b, pre, (cx - w / 4, cy - d / 4, top), (cx + w / 4, cy + d / 4, top + 2.4), "facade_tower", group=2)
    # floor-by-floor window ribbons wrapping the tower (dark glass on masonry, dark spandrels on glass)
    band = "metal_tower_band" if glassy else "metal_tower_glass"
    zz = top - 1.0
    k = 0
    face_y = cy - d / 2  # the face looking at our room
    while zz > -40 and k < 9:
      h = 0.5 if glassy else 1.7
      vis(b, pre, (cx - w / 2 - 0.1, cy - d / 2 - 0.1, zz - h), (cx + w / 2 + 0.1, cy + d / 2 + 0.1, zz), band, group=2)
      # a few lit rooms on the face toward us
      for _ in range(rnd.choice((0, 1, 1, 2))):
        lw = rnd.uniform(1.6, 4.5)
        lx = rnd.uniform(cx - w / 2 + 1, cx + w / 2 - 1 - lw)
        lz0 = zz - (1.55 if not glassy else 2.6)
        vis(b, pre, (lx, face_y - 0.16, lz0), (lx + lw, face_y - 0.12, lz0 + 1.3), "light_window_city", group=2)
      zz -= 3.6
      k += 1
  # far haze ring all round: low blocks that fade into the sky
  for i in range(26):
    ang = 2 * PI * i / 26 + rnd.uniform(-0.08, 0.08)
    r = rnd.uniform(290, 340)
    cx, cy = ref[0] + r * math.cos(ang), ref[1] + r * math.sin(ang)
    w = rnd.uniform(30, 60)
    vis(b, pre, (cx - w / 2, cy - w / 2, -80.0), (cx + w / 2, cy + w / 2, rnd.uniform(-25, 10)), "haze_far", group=2)
  return len(placed)


def shells(b):
  """Neighbour rooms as visual shells capped at ceiling height (dark cap), so the floor plate reads
  as a real hotel floor cut open at our room. Named *_wall so they fade when they hide the robot."""
  (px0, py0), (px1, py1) = PLATE
  cap = "finish_shell_cap"
  boxes = [
    ((px0, RY0), (RX0 - TW, py1)),  # left neighbour
    ((RX1 + TW, RY0), (px1, py1)),  # right neighbour
    ((px0, py0), (px1, CY0 - TW)),  # rooms across the corridor
    ((CX1 + TW, CY0 - TW), (px1, RY0)),  # beyond the corridor's far end (service core)
  ]
  for (x0, y0), (x1, y1) in boxes:
    vis(b, "hr_shell_wall", (x0, y0, -0.02), (x1, y1, H), cap, group=2)


def ceilings(b):
  """Real ceilings over the room and corridor, named roof_* and listed as the scene's cutaway: the
  orbit, follow and map views look in from above, while the robot's eye view sees the ceiling.
  Recessed downlight discs (light_*) sit just under the slab."""
  c = "roof_ceiling"
  z0, z1 = H, H + 0.04
  vis(b, c, (RX0 - TW, RY0, z0), (RX1 + TW, RY1 + 0.2, z1), "finish_ceiling")  # room (bath, entry, bedroom)
  vis(b, c, (BX, RY0 - 0.02, 2.4), (RX1, BYW, z0), "finish_ceiling")  # entry drop ceiling (services)
  vis(b, c, (RX0, RY0, 2.45), (BX, BY, z0), "finish_ceiling")  # bathroom drop ceiling
  vis(b, c, (CX0 - TW, CY0 - TW, z0), (CX1 + TW, RY0, z1), "finish_ceiling")  # corridor
  dl = [(1.1, 1.5, 2.45), (3.0, 0.9, 2.4), (3.0, 2.1, 2.4), (2.9, 3.6, H), (2.9, 6.4, H), (1.4, 7.6, H - 0.0),
        (2.8, 8.0, H)]
  dl += [(x, (CY0 + CY1) / 2, H) for x in (-1.5, 0.0, 1.5, 3.1, 4.6, 6.0)]
  for x, y, z in dl:
    b.cyl("roof_downlight", (x, y, z - 0.004), 0.06, 0.004, "light_strip", collide=False)


# =============================================================================================

def build_hotel_room() -> None:
  WALLS.clear()
  b = SceneBuilder(SID)
  for k, v in MATERIALS.items():
    b.mat(k, v)
  props_dir = OUT / SID / "props"
  props = PropLibrary(None, props_dir, models=props_dir)
  place = props.place_model
  world = '    <geom name="ground" type="plane" size="40 40 0.1" material="collider" group="1"/>\n'

  # ---------------------------------------------------------------------------------------
  # Floor finishes (visual, 0..6 mm over the plane)
  # ---------------------------------------------------------------------------------------
  vis(b, "floor", (CX0, CY0, 0.0), (CX1, CY1, 0.006), "carpet_corridor")
  vis(b, "floor", (DOOR[0], CY1 - 0.01, 0.0), (DOOR[1], RY0 + 0.01, 0.007), "polished_stone_entry")
  vis(b, "floor", (BXW, RY0, 0.0), (RX1, BYW, 0.006), "polished_stone_entry")
  vis(b, "floor", (RX0, RY0, 0.0), (BX, BY, 0.006), "polished_stone_bath")
  vis(b, "floor", (RX0, BYW, 0.0), (RX1, RY1, 0.006), "carpet_room")
  vis(b, "floor", (BX, BDOOR[0], 0.0), (BXW, BDOOR[1], 0.0065), "polished_stone_bath")

  # ---------------------------------------------------------------------------------------
  # Walls
  # ---------------------------------------------------------------------------------------
  rs_ops = [(DOOR[0], DOOR[1], 0.0, DOOR_H)] + [(x - NDW, x + NDW, 0.0, NDH) for x in NDOORS_ROOMSIDE]
  wall_run(b, "x", CY1, RY0, CX0 - TW, CX1 + TW, ops=rs_ops, mat="finish_corridor", name="hr_wall_corr")
  vis(b, "hr_wall_lintel", (DOOR[0], CY1 + 0.002, DOOR_H), (DOOR[1], RY0 - 0.002, H), "fabric_wallcover_room")
  wall_run(b, "y", RX0 - TW, RX0, RY0, RY1 + 0.2, name="hr_wall_party_l")
  wall_run(b, "y", RX1, RX1 + TW, RY0, RY1 + 0.2, name="hr_wall_party_r")
  window_wall(b)
  vis(b, "hr_wall_face", (BXW, RY0 - 0.004, 0.0), (DOOR[0], RY0, H), "fabric_wallcover_room")
  vis(b, "hr_wall_face", (DOOR[1], RY0 - 0.004, 0.0), (RX1, RY0, H), "fabric_wallcover_room")
  op_ops = [(x - NDW, x + NDW, 0.0, NDH) for x in NDOORS_OPP]
  wall_run(b, "x", CY0 - TW, CY0, CX0 - TW, CX1 + TW, ops=op_ops, mat="finish_corridor", name="hr_wall_corr_opp")
  wall_run(b, "y", CX0 - TW, CX0, CY0, CY1, ops=[(CY0 + 0.35, CY1 - 0.35, 0.6, 2.3)], mat="finish_corridor", name="hr_wall_end_w")
  end_window(b)
  wall_run(b, "y", CX1, CX1 + TW, CY0, CY1, mat="finish_corridor", name="hr_wall_end_e")
  # bathroom partitions
  wall_run(b, "y", BX, BXW, RY0, BYW, ops=[(BDOOR[0], BDOOR[1], 0.0, DOOR_H)], name="hr_wall_bath")
  wall_run(b, "x", BY, BYW, RX0, BX, name="hr_wall_bath_back")
  # bathroom sliding door (walnut), parked open over the solid wall on the entry side
  vis(b, "bdoor", (BXW, BDOOR[0] - 0.98, 0.0), (BXW + 0.035, BDOOR[0] + 0.03, DOOR_H + 0.02), "wood_dark_door")
  vis(b, "bdoor", (BXW, BDOOR[0] - 1.0, DOOR_H + 0.03), (BXW + 0.05, BDOOR[1] + 0.05, DOOR_H + 0.07), "metal_black")
  vis(b, "bdoor", (BXW + 0.035, BDOOR[0] - 0.1, 0.9), (BXW + 0.05, BDOOR[0] - 0.07, 1.3), "brushed_metal_brass")
  props.footprints.append(dict(name="bath_slider", floor="f1", cx=BXW + 0.025, cy=BDOOR[0] - 0.47, hx=0.025, hy=0.5, yaw=0.0, z0=0.0, z1=2.2))
  # entry door leaf, open into the passage against the bathroom wall (collides)
  wbox(b, "door_leaf", (BXW + 0.05, RY0 + 0.02, 0.0), (BXW + 0.095, RY0 + 0.94, 2.12), "wood_dark_door", lint=False)
  room_trim(b)

  # ---------------------------------------------------------------------------------------
  # Furniture
  # ---------------------------------------------------------------------------------------
  bathroom(b, props)
  joinery_wall(b, props)
  headboard_wall(b)
  bed(b, props)
  nightstand(b, props, BYC - 1.35, -1)
  nightstand(b, props, BYC + 1.35, 1)
  tv_wall(b, props, place)
  # bench at the foot of the bed (brown leather on walnut legs)
  bx0, bx1, by0, by1 = 2.27, 2.67, BYC - 0.65, BYC + 0.65
  for xx in (bx0 + 0.03, bx1 - 0.06):
    for yy in (by0 + 0.04, by1 - 0.07):
      vis(b, "bench", (xx, yy, 0.0), (xx + 0.03, yy + 0.03, 0.3), "metal_black")
  vis(b, "bench", (bx0, by0, 0.3), (bx1, by1, 0.42), "leather_bench")
  span_y(b, "bench", bx0 + 0.04, by0, by1, 0.42, 0.04, "leather_bench")
  span_y(b, "bench", bx1 - 0.04, by0, by1, 0.42, 0.04, "leather_bench")
  vis(b, "bench", (bx0 + 0.04, by0, 0.42), (bx1 - 0.04, by1, 0.46), "leather_bench")
  b.box_minmax("prop", (bx0, by0, 0.0), (bx1, by1, 0.46), "collider", group=1)
  props.footprints.append(dict(name="bench", floor="f1", cx=(bx0 + bx1) / 2, cy=BYC, hx=0.2, hy=0.65, yaw=0.0, z0=0.0, z1=0.46))
  lounge(b, props, place)
  curtains(b)
  # ---------------------------------------------------------------------------------------
  corridor(b, props, place)
  shells(b)
  ceilings(b)
  n_towers = city(b)

  issues = lint_overlaps(props.footprints, WALLS)
  for msg in issues:
    print("  LINT", msg)

  import re

  def _shift_pos(m):
    x, y, z = (float(v) for v in m.group(1).split())
    return f'pos="{x + OX:.3f} {y + OY:.3f} {z:.3f}"'

  b.geoms = [re.sub(r'pos="([^"]+)"', _shift_pos, g) for g in b.geoms]
  for pr in b.props:
    pr["pos"] = [round(pr["pos"][0] + OX, 4), round(pr["pos"][1] + OY, 4), pr["pos"][2]]

  props.copy()
  b.write(OUT / SID, extra_world=world)

  # ---------------------------------------------------------------------------------------
  # Regions + labels
  # ---------------------------------------------------------------------------------------
  def P(x, y):
    return [round(x + OX, 3), round(y + OY, 3)]

  def rect(x0, y0, x1, y1):
    return [P(x0, y0), P(x1, y0), P(x1, y1), P(x0, y1)]

  def reg(id_, label, poly, wp, yaw, tags):
    return dict(id=id_, label=label, floor="f1", polygon=poly, waypoint=dict(x=P(*wp)[0], y=P(*wp)[1], yaw=round(yaw, 4)), tags=tags)

  regions = [
    reg("corridor", "Hotel corridor", rect(CX0, CY0, CX1, CY1), (3.1, -1.2), W_, ["corridor"]),
    reg("entry", "Room entry", rect(BXW, RY0, RX1, BYW), (3.05, 1.6), N, ["room", "entry"]),
    reg("bathroom", "Bathroom", rect(RX0, RY0, BX, BY), (1.4, 2.1), W_, ["room", "bathroom"]),
    reg("bedroom", "Bedroom", rect(RX0, BYW, RX1, LY), (3.0, 3.6), W_, ["room", "bedroom"]),
    reg("lounge", "Lounge and desk", rect(RX0, LY, RX1, RY1), (2.4, 7.5), N, ["room", "office"]),
  ]
  conn = lambda a, b_, p, **kw: dict(**{"from": a, "to": b_}, type=kw.pop("type", "door"), point=P(*p),
                                     traversable=True, **kw)
  connections = [
    conn("corridor", "entry", ((DOOR[0] + DOOR[1]) / 2, (CY1 + RY0) / 2), width=round(DOOR[1] - DOOR[0], 2)),
    conn("entry", "bathroom", ((BX + BXW) / 2, (BDOOR[0] + BDOOR[1]) / 2), width=round(BDOOR[1] - BDOOR[0], 2), note="sliding door, open"),
    conn("entry", "bedroom", ((BXW + JX) / 2, BYW), type="open"),
    conn("bedroom", "lounge", (2.8, LY), type="open"),
  ]
  regions_doc = {
    "format": "robot-playground/regions@1",
    "scene": SID,
    "frame": "world",
    "units": "meters",
    "source": "Typical upscale city-hotel king room (rectangular bay, ~4.2 x 9.0 m) plus corridor; see attribution/hotel_room.md",
    "floors": [{"id": "f1", "label": "Guest floor", "z": 0.0}],
    "regions": regions,
    "connections": connections,
  }
  write_atomic(OUT / SID / "regions.json", json.dumps(regions_doc, indent=2))

  pins = {
    "corridor": (2.0, -1.2), "entry": (3.0, 1.4), "bathroom": (1.3, 1.9), "bedroom": (2.1, 4.9), "lounge": (2.1, 7.9),
  }
  labels = {
    "format": "robot-playground/labels@1",
    "scene": SID,
    "source": "Operator name pins: one point (roughly the middle of the room) and a name per room, placed on the robot's map.",
    "floor_labels": {"f1": "Guest floor"},
    "floors": {"f1": [dict(id=r["id"], label=r["label"], point=P(*pins[r["id"]]), tags=r["tags"]) for r in regions]},
  }
  write_atomic(OUT / SID / "labels.json", json.dumps(labels, indent=1))

  scene = {
    "id": SID,
    "mjcf": "scene.xml",
    "assets": [],
    "regions": "regions.json",
    # in the corridor, facing along it toward our open door (the follow camera stays inside the corridor)
    "spawn": {"g1": {"pos": [*P(0.9, -1.2), 0], "yaw": round(E, 4)}, "go2": {"pos": [*P(0.9, -1.2), 0], "yaw": round(E, 4)}},
    "camera": {"distance": 4.2, "height": 4.4},
    # ceilings are roof_*: hidden in the orbit/follow/map views, shown in the robot's eye view
    "cutaway": {"prefix": "roof_", "floor": "roof", "showAboveZ": 50.0},
    "props": b.props,
    "decor": [],
    # golden hour: low warm sun, dimmer fill so the lamps and sconces read as light sources
    "sky": True,
    "sun": {"intensity": 1.5, "color": "#ffbe82"},
    "exposure": 0.98,
    "ambient": 0.62,
    "lights": [
      {"type": "point", "pos": [2.1, 4.9, 2.5], "color": "#ffe9d0", "intensity": 5, "distance": 5.5},
      {"type": "point", "pos": [2.4, 7.9, 2.4], "color": "#ffe9d0", "intensity": 3.5, "distance": 4},
      {"type": "point", "pos": [3.0, 1.4, 2.5], "color": "#ffe9d0", "intensity": 3.5, "distance": 3},
      {"type": "point", "pos": [1.1, 1.5, 2.5], "color": "#fff1e4", "intensity": 4.5, "distance": 3},
      {"type": "point", "pos": [0.68, BYC - 1.35, 1.0], "color": "#ffd29a", "intensity": 1.0, "distance": 1.6},
      {"type": "point", "pos": [0.68, BYC + 1.35, 1.0], "color": "#ffd29a", "intensity": 1.0, "distance": 1.6},
      {"type": "point", "pos": [0.0, -1.2, 2.45], "color": "#ffdcb0", "intensity": 4.5, "distance": 5},
      {"type": "point", "pos": [4.6, -1.2, 2.45], "color": "#ffdcb0", "intensity": 4.5, "distance": 5},
    ],
  }
  for lt in scene["lights"]:
    lt["pos"] = [*P(lt["pos"][0], lt["pos"][1]), lt["pos"][2]]
  write_atomic(OUT / SID / "scene.json", json.dumps(scene, indent=1))
  size = sum(p.stat().st_size for p in (OUT / SID).rglob("*") if p.is_file())
  ncol = sum(1 for g in b.geoms if 'contype="0"' not in g)
  print(f"{SID}: {len(b.geoms)} geoms ({ncol} colliding), {len(b.props)} props ({len(props.used_models)} models), "
        f"{n_towers} towers, {size / 1e6:.1f} MB, {len(regions)} regions, {len(issues)} lint issues")


if __name__ == "__main__":
  build_hotel_room()
