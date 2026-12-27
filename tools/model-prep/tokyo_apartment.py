"""Tokyo high-rise apartment (tower mansion), 30th floor, 3LDK, ~85 m2. Dusk.

Run via:  uv run python scenes.py --only tokyo_apartment

Layout: a typical "centre-corridor" tower-mansion 3LDK (see attribution/tokyo_apartment.md for the
listings and guides it was based on). World frame: +y = balcony / city view (north in the plan),
-y = the building's inner common corridor with the front door. Interior faces (metres):

  x  -4.5 ............................................. 3.6
  y   5.4 +-------------+------------------------------+   floor-to-ceiling glass, balcony to y 7.4
          |  Washitsu   |      Living / dining         |
          |  7.5 jo     |   (sofa, TV, dining table)   |
      0.9 +------+------+-------+----+-----------------+
          | bath | washroom     | co |  kitchen        |   counter (peninsula) kitchen facing the LD
     -0.9 +------+--------------+ rr |  (back run +    |
          | WIC  | toilet       | id |   peninsula)    |
     -2.4 +------+------+-------+ or +-----------------+ -1.9
          | main bedroom        |    | bedroom 2       |
     -5.1 +---------------------+ genkan ---+----------+   front door (closed) to the common corridor

Floors are flat everywhere (the genkan step is drawn as a tile/wood change, flush), doorways on the
robot route are >= 0.9 m, the corridor is 1.2 m clear. The bath door is a real 0.6 m unit-bath door
(not traversable). Furniture: CC0 Poly Haven glTF props + primitives (kitchen, beds, sofa, washitsu).
The city outside is visual only (group 2): our tower's lower balconies and a dusk skyline with lit
windows (light_* emissive strips), fading into the background via the indoor fog.
"""

from __future__ import annotations

import json
import math
import random

from scene_lib import OUT, PropLibrary, SceneBuilder, lint_overlaps, write_atomic

SID = "tokyo_apartment"
PI = math.pi
E, N, W_, S = 0.0, PI / 2, PI, -PI / 2

H = 2.5  # ceiling height
TI = 0.06  # partition half thickness
TE = 0.2  # exterior wall thickness (outside the interior face)
DOOR_H = 2.1

# interior faces of the unit
X0, X1, Y0, Y1 = -4.5, 3.6, -5.1, 5.4
XCW, XCE = -0.66, 0.66  # corridor partition centrelines (clear 1.2 m)
XWA = -1.8  # washitsu | living (fusuma line), multiple of 0.9 for the tatami
XBA = -2.7  # bath, WIC | washroom, toilet
YLD = 0.9  # LD band south line (multiple of 0.9)
YBW = -0.9  # bath | WIC
YWT = -0.5  # washroom | toilet
YTB = -1.9  # toilet | main bedroom nook ; kitchen | bedroom 2
YWB = -2.4  # WIC | main bedroom
XGE = 0.9  # genkan | bedroom 2
YGE = -3.6  # genkan north line (east part)
YBAL0, YBAL1 = 5.6, 7.4  # balcony floor (glass line 5.4..5.6)

WALLS: list[dict] = []


def _lint_wall(name, lo, hi):
  WALLS.append(dict(name=f"{name}@{(lo[0] + hi[0]) / 2:.2f},{(lo[1] + hi[1]) / 2:.2f}", floor="f1",
                    cx=(lo[0] + hi[0]) / 2, cy=(lo[1] + hi[1]) / 2, hx=(hi[0] - lo[0]) / 2, hy=(hi[1] - lo[1]) / 2,
                    yaw=0.0, z0=lo[2], z1=hi[2]))


def seg(b, name, axis, a0, a1, t0, t1, z0, z1, mat, collide=True, lint=True):
  if a1 - a0 < 1e-3 or z1 - z0 < 1e-3 or abs(t1 - t0) < 1e-4:
    return
  if axis == "x":
    lo, hi = (a0, min(t0, t1), z0), (a1, max(t0, t1), z1)
  else:
    lo, hi = (min(t0, t1), a0, z0), (max(t0, t1), a1, z1)
  b.box_minmax(name, lo, hi, mat, collide=collide)
  if collide and lint:
    _lint_wall(name, lo, hi)


def wall(b, axis, c, a0, a1, ops=(), mats=("wall_paint", "wall_paint"), t=TI, ext=0, trim="trim_white"):
  """Partition along `axis` ('x': runs along x at y=c; 'y': along y at x=c), a0..a1.

  mats = (finish on the low side of c, finish on the high side). ext=+1/-1: exterior wall whose
  interior face is at c and which extends TE toward +/- (finish mats[0] inside, facade outside).
  ops: (s0, s1, kind), kind = door | open | window | full."""
  if ext:
    layers = [(c, c + ext * 0.02, mats[0]), (c + ext * 0.02, c + ext * TE, "facade")]
    lo_t, hi_t = sorted((c, c + ext * TE))
  else:
    layers = [(c - t, c, mats[0]), (c, c + t, mats[1])]
    lo_t, hi_t = c - t, c + t
  cuts = sorted(ops)
  for t0, t1, m in layers:
    pos = a0
    for s0, s1, kind in cuts:
      seg(b, "f1_wall", axis, pos, s0, t0, t1, 0, H, m)
      head = {"door": DOOR_H, "open": 2.3, "window": 2.1, "full": H}[kind]
      seg(b, "f1_wall", axis, s0, s1, t0, t1, head, H, m, lint=False)
      if kind == "window":
        seg(b, "f1_wall", axis, s0, s1, t0, t1, 0, 0.9, m)
      pos = s1
    seg(b, "f1_wall", axis, pos, a1, t0, t1, 0, H, m)
  # door / opening casings (thin trim around the jambs and head) and windows
  for s0, s1, kind in cuts:
    if kind in ("door", "open"):
      head = DOOR_H if kind == "door" else 2.3
      for a in (s0, s1 - 0.03):
        seg(b, "f1_trim", axis, a, a + 0.03, lo_t - 0.008, hi_t + 0.008, 0, head, trim, collide=False)
      seg(b, "f1_trim", axis, s0, s1, lo_t - 0.008, hi_t + 0.008, head - 0.03, head, trim, collide=False)
    if kind == "window":
      seg(b, "f1_win", axis, s0, s1, (lo_t + hi_t) / 2 - 0.006, (lo_t + hi_t) / 2 + 0.006, 0.9, 2.1, "glass_frosted_corridor", collide=False)
      seg(b, "f1_win", axis, s0 - 0.03, s1 + 0.03, lo_t - 0.03, hi_t + 0.01, 0.87, 0.9, "alu", collide=False)
      for a in (s0, s1 - 0.035, (s0 + s1) / 2 - 0.0175):
        seg(b, "f1_win", axis, a, a + 0.035, (lo_t + hi_t) / 2 - 0.025, (lo_t + hi_t) / 2 + 0.025, 0.9, 2.1, "alu", collide=False)


# ---------------------------------------------------------------------------------------------
# primitive furniture
# ---------------------------------------------------------------------------------------------

class Furn:
  def __init__(self, b: SceneBuilder, props: PropLibrary):
    self.b, self.props = b, props

  def fp(self, name, x0, y0, x1, y1, z1, group=None):
    self.props.footprints.append(dict(name=name, floor="f1", cx=(x0 + x1) / 2, cy=(y0 + y1) / 2, hx=(x1 - x0) / 2,
                                      hy=(y1 - y0) / 2, yaw=0.0, z0=0.0, z1=z1, group=group))

  def collider(self, x0, y0, x1, y1, z1):
    self.b.box_minmax("f1_prop", (x0, y0, 0.0), (x1, y1, z1), "collider", group=1)

  def vbox(self, lo, hi, mat):
    self.b.box_minmax("f1_furn", lo, hi, mat, collide=False)

  def solid(self, name, x0, y0, x1, y1, z1, mat, group=None):
    """Visible box that also collides (cabinet carcasses, fixtures)."""
    self.b.box_minmax("f1_fix", (x0, y0, 0.0), (x1, y1, z1), mat)
    self.fp(name, x0, y0, x1, y1, z1, group)

  # --- seating / tables ----------------------------------------------------------------------
  def sofa(self, x0, y0, x1, y1, back: str, mat="fabric_sofa", name="sofa"):
    """Boxy modern sofa in [x0,x1]x[y0,y1]; `back` = side of the backrest: 'w','e','n','s'."""
    v = self.vbox
    v((x0 + 0.04, y0 + 0.04, 0.0), (x1 - 0.04, y1 - 0.04, 0.08), "wood_dark_leg")
    v((x0, y0, 0.08), (x1, y1, 0.3), mat)
    arm = 0.16
    if back in ("w", "e"):
      bx0, bx1 = (x0, x0 + 0.2) if back == "w" else (x1 - 0.2, x1)
      v((bx0, y0, 0.3), (bx1, y1, 0.74), mat)
      v((x0, y0, 0.3), (x1, y0 + arm, 0.58), mat)
      v((x0, y1 - arm, 0.3), (x1, y1, 0.58), mat)
      sx0, sx1 = (bx1, x1) if back == "w" else (x0, bx0)
      ym = (y0 + y1) / 2
      for a, c in ((y0 + arm, ym - 0.01), (ym + 0.01, y1 - arm)):
        v((sx0 + 0.01, a, 0.3), (sx1 - 0.02, c, 0.44), mat + "_cushion")
        bb = (bx1, bx1 + 0.16) if back == "w" else (bx0 - 0.16, bx0)
        v((bb[0], a + 0.02, 0.44), (bb[1], c - 0.02, 0.7), mat + "_cushion")
    else:
      by0, by1 = (y0, y0 + 0.2) if back == "s" else (y1 - 0.2, y1)
      v((x0, by0, 0.3), (x1, by1, 0.74), mat)
      v((x0, y0, 0.3), (x0 + arm, y1, 0.58), mat)
      v((x1 - arm, y0, 0.3), (x1, y1, 0.58), mat)
      sy0, sy1 = (by1, y1) if back == "s" else (y0, by0)
      xm = (x0 + x1) / 2
      for a, c in ((x0 + arm, xm - 0.01), (xm + 0.01, x1 - arm)):
        v((a, sy0 + 0.01, 0.3), (c, sy1 - 0.02, 0.44), mat + "_cushion")
    self.collider(x0, y0, x1, y1, 0.74)
    self.fp(name, x0, y0, x1, y1, 0.74)

  def table(self, x0, y0, x1, y1, h=0.72, top="light_oak_furn", leg="light_oak_furn", name="table", group=None, leg_w=0.045, inset=0.06):
    v = self.vbox
    v((x0, y0, h - 0.03), (x1, y1, h), top)
    for lx in (x0 + inset, x1 - inset - leg_w):
      for ly in (y0 + inset, y1 - inset - leg_w):
        v((lx, ly, 0.0), (lx + leg_w, ly + leg_w, h - 0.03), leg)
    self.collider(x0 + inset, y0 + inset, x1 - inset, y1 - inset, h)
    self.fp(name, x0, y0, x1, y1, h, group)

  def chair(self, x, y, face, name="chair", group=None, seat="fabric_seat"):
    """Simple Scandinavian dining chair, 0.44 x 0.48, seat 0.44 high, back opposite `face`."""
    c, s = math.cos(face), math.sin(face)
    b = self.b

    def at(a, d):  # local (a = toward the front, d = left) -> world
      return x + c * a - s * d, y + s * a + c * d

    for la in (-0.19, 0.19):
      for ld in (-0.19, 0.19):
        b.box("f1_furn", (*at(la, ld), 0.21), (0.017, 0.017, 0.21), "light_oak_furn", yaw=face, collide=False)
    b.box("f1_furn", (*at(0, 0), 0.43), (0.22, 0.22, 0.02), "light_oak_furn", yaw=face, collide=False)
    b.box("f1_furn", (*at(0.01, 0), 0.46), (0.2, 0.2, 0.015), seat, yaw=face, collide=False)
    for ld in (-0.19, 0.19):
      b.box("f1_furn", (*at(-0.2, ld), 0.62), (0.017, 0.017, 0.2), "light_oak_furn", yaw=face, collide=False)
    b.box("f1_furn", (*at(-0.205, 0), 0.74), (0.014, 0.21, 0.07), "light_oak_furn", yaw=face, collide=False)
    b.box("f1_prop", (*at(0, 0), 0.4), (0.22, 0.22, 0.4), "collider", yaw=face, group=1)
    self.props.footprints.append(dict(name=name, floor="f1", cx=x, cy=y, hx=0.22, hy=0.22, yaw=face, z0=0, z1=0.84, group=group))

  def bed(self, x0, y0, x1, y1, head: str, duvet="fabric_duvet", name="bed"):
    """Low platform bed (light oak frame, 0.3 m), headboard on side `head` ('w','e','n','s')."""
    v = self.vbox
    v((x0 + 0.05, y0 + 0.05, 0.0), (x1 - 0.05, y1 - 0.05, 0.06), "wood_dark_leg")
    v((x0, y0, 0.06), (x1, y1, 0.26), "light_oak_furn")
    v((x0 + 0.04, y0 + 0.04, 0.26), (x1 - 0.04, y1 - 0.04, 0.46), "fabric_white")
    hb = 0.06
    if head in ("w", "e"):
      hx0, hx1 = (x0 - hb, x0) if head == "w" else (x1, x1 + hb)
      v((hx0, y0, 0.06), (hx1, y1, 0.9), "light_oak_furn")
      # duvet over the foot two thirds, folded edge; pillows at the head
      dx0, dx1 = (x0 + 0.55, x1 - 0.02) if head == "w" else (x0 + 0.02, x1 - 0.55)
      v((dx0, y0 + 0.02, 0.46), (dx1, y1 - 0.02, 0.5), duvet)
      v((dx0 if head == "w" else dx1 - 0.25, y0 + 0.02, 0.5), (dx0 + 0.25 if head == "w" else dx1, y1 - 0.02, 0.52), duvet)
      px0, px1 = (x0 + 0.08, x0 + 0.45) if head == "w" else (x1 - 0.45, x1 - 0.08)
      w = y1 - y0
      n = 2 if w > 1.2 else 1
      for k in range(n):
        a = y0 + 0.08 + k * (w - 0.16) / n
        v((px0, a + 0.02, 0.46), (px1, a + (w - 0.16) / n - 0.02, 0.58), "fabric_pillow")
    else:
      hy0, hy1 = (y0 - hb, y0) if head == "s" else (y1, y1 + hb)
      v((x0, hy0, 0.06), (x1, hy1, 0.9), "light_oak_furn")
      dy0, dy1 = (y0 + 0.55, y1 - 0.02) if head == "s" else (y0 + 0.02, y1 - 0.55)
      v((x0 + 0.02, dy0, 0.46), (x1 - 0.02, dy1, 0.5), duvet)
      py0, py1 = (y0 + 0.08, y0 + 0.45) if head == "s" else (y1 - 0.45, y1 - 0.08)
      w = x1 - x0
      n = 2 if w > 1.2 else 1
      for k in range(n):
        a = x0 + 0.08 + k * (w - 0.16) / n
        v((a + 0.02, py0, 0.46), (a + (w - 0.16) / n - 0.02, py1, 0.58), "fabric_pillow")
    hx0, hx1, hy0, hy1 = x0, x1, y0, y1
    if head == "w": hx0 -= hb
    if head == "e": hx1 += hb
    if head == "s": hy0 -= hb
    if head == "n": hy1 += hb
    self.collider(hx0, hy0, hx1, hy1, 0.55)
    self.fp(name, hx0, hy0, hx1, hy1, 0.9)

  def rug(self, x0, y0, x1, y1, mat="fabric_rug"):
    self.b.box_minmax("f1_rug", (x0, y0, 0.004), (x1, y1, 0.014), mat, collide=False)

  def panel_fronts(self, axis, c, a0, a1, z0, z1, n, mat, side, depth=0.018, gap=0.004):
    """n door/drawer fronts on the face at c (side = +1/-1: which way the face looks)."""
    w = (a1 - a0) / n
    for k in range(n):
      s0, s1 = a0 + k * w + gap, a0 + (k + 1) * w - gap
      t0, t1 = sorted((c, c + side * depth))
      if axis == "x":
        self.vbox((s0, t0, z0 + gap), (s1, t1, z1 - gap), mat)
      else:
        self.vbox((t0, s0, z0 + gap), (t1, s1, z1 - gap), mat)


# ---------------------------------------------------------------------------------------------

MATERIALS = {
  # floors
  "light_oak_floor": "1 0.98 0.95 1",
  "tile_floor_genkan": "0.62 0.6 0.58 1",
  "tile_floor_wet": "0.82 0.82 0.8 1",
  "tatami_floor": "1 1 1 1",
  "tile_floor_balcony": "0.66 0.66 0.64 1",
  "concrete_slab": "0.7 0.7 0.69 1",
  # walls
  "wall_paint": "0.96 0.95 0.93 1",
  "wall_paint_juraku": "0.88 0.82 0.7 1",
  "wall_paint_greige": "0.86 0.84 0.8 1",
  "tile_wall_bath": "0.9 0.9 0.88 1",
  "facade": "0.78 0.78 0.76 1",
  "facade_dark": "0.32 0.34 0.37 1",
  "trim_white": "0.97 0.97 0.95 1",
  "alu": "0.62 0.64 0.66 1",
  "metal_alu_dark": "0.28 0.29 0.3 1",
  "glass_window": "0.8 0.9 0.95 0.16",
  "glass_rail": "0.82 0.9 0.94 0.22",
  "glass_frosted_corridor": "0.92 0.94 0.95 0.7",
  "glass_frosted_bath": "0.95 0.96 0.97 0.6",
  "mirror_wash": "0.95 0.95 0.95 1",
  "mirror_genkan": "0.95 0.95 0.95 1",
  # furniture / fixtures
  "light_oak_furn": "0.95 0.9 0.82 1",
  "oak_panel": "0.92 0.87 0.78 1",
  "wood_dark": "0.42 0.3 0.22 1",
  "wood_dark_leg": "0.22 0.18 0.15 1",
  "wood_dark_door": "0.36 0.3 0.25 1",
  "cabinet_greige": "0.86 0.84 0.8 1",
  "cabinet_white": "0.95 0.95 0.94 1",
  "marble_top": "0.97 0.96 0.94 1",
  "stainless_sink": "0.85 0.86 0.87 1",
  "brushed_metal_hood": "0.88 0.88 0.88 1",
  "metal_dark": "0.07 0.07 0.08 1",
  "metal_steel": "0.8 0.81 0.83 1",
  "fabric_sofa": "0.62 0.6 0.56 1",
  "fabric_sofa_cushion": "0.68 0.66 0.62 1",
  "fabric_seat": "0.42 0.44 0.42 1",
  "fabric_white": "0.97 0.96 0.94 1",
  "fabric_pillow": "0.93 0.92 0.89 1",
  "fabric_duvet": "0.74 0.76 0.72 1",
  "fabric_duvet_blue": "0.56 0.62 0.7 1",
  "fabric_rug": "0.83 0.8 0.74 1",
  "fabric_rug_grey": "0.6 0.6 0.58 1",
  "fabric_zabuton": "0.36 0.4 0.5 1",
  "fabric_clothes_a": "0.3 0.32 0.36 1",
  "fabric_clothes_b": "0.78 0.74 0.66 1",
  "fabric_clothes_c": "0.55 0.6 0.66 1",
  "fabric_fusuma": "0.93 0.9 0.82 1",
  "shoji_paper": "1 0.98 0.94 1",
  "marble_white": "1 1 1 1",
  "water": "0.7 0.85 0.95 0.6",
  "light_panel": "1 0.97 0.92 1",
  "light_strip": "1 0.95 0.85 1",
  "light_andon": "1 0.85 0.6 1",
  "light_tv": "0.05 0.06 0.08 1",
  # city
  "facade_tower": "0.24 0.26 0.3 1",
  "facade_tower_b": "0.34 0.35 0.38 1",
  "facade_tower_c": "0.18 0.2 0.24 1",
  "light_win_warm": "0.85 0.62 0.36 1",
  "light_win_dim": "0.5 0.38 0.24 1",
  "light_win_cool": "0.55 0.66 0.8 1",
  "light_win_white": "0.8 0.82 0.85 1",
  "light_beacon": "1 0.12 0.08 1",
  "light_street": "1 0.7 0.35 1",
  "collider": "0 0 0 0.002",
}


def build_tokyo_apartment() -> None:
  WALLS.clear()
  b = SceneBuilder(SID)
  for k, v in MATERIALS.items():
    b.mat(k, v)
  out = OUT / SID
  props_dir = out / "props"
  props = PropLibrary(None, props_dir, models=props_dir)
  place = props.place_model
  f = Furn(b, props)
  v = f.vbox

  # ---------------------------------------------------------------------------------------
  # Structure: slab (collides), finishes (visual)
  # ---------------------------------------------------------------------------------------
  b.box_minmax("slab", (X0 - TE, Y0 - TE, -0.3), (X1 + TE, YBAL1, 0.0), "concrete_slab")

  def fin(x0, y0, x1, y1, mat, top=0.004):
    b.box_minmax("f1_floor", (x0, y0, 0.0), (x1, y1, top), mat, collide=False)

  fin(X0, YTB, X1, Y1, "light_oak_floor")  # LD, kitchen band (wet rooms overlay)
  fin(X0, Y0, X1, YTB, "light_oak_floor")
  fin(XWA, Y1, X1 - 0.0, YBAL0, "light_oak_floor", top=0.0035)  # under the glass line
  fin(X0, YLD, XWA, Y1, "tatami_floor", top=0.006)  # washitsu (7.5 jo, edges on 0.9 m)
  fin(X0, Y1, XWA, YBAL0, "wood_dark", top=0.0035)  # shikii (sill) under the shoji / glass
  fin(X0, YBW, XBA, YLD, "tile_floor_wet", top=0.006)  # unit bath
  fin(XBA, YWT, XCW, YLD, "tile_floor_wet", top=0.006)  # washroom
  fin(XBA, YTB, XCW, YWT, "tile_floor_wet", top=0.006)  # toilet
  # genkan: tile up to the agarikamachi line (flush), then wood
  YKAMA = -4.15
  fin(XCW, Y0, XGE, YKAMA, "tile_floor_genkan", top=0.006)
  b.box_minmax("f1_floor", (XCW + TI, YKAMA - 0.01, 0.0), (XCE - TI, YKAMA + 0.07, 0.008), "wood_dark", collide=False)
  fin(X0 - TE, YBAL0, X1 + TE, YBAL1, "tile_floor_balcony", top=0.006)

  # ---------------------------------------------------------------------------------------
  # Walls
  # ---------------------------------------------------------------------------------------
  # exterior: west and east (neighbour units), south (common corridor) with frosted windows
  wall(b, "y", X0, Y0 - TE, Y1, ext=-1)
  wall(b, "y", X1, Y0 - TE, Y1, ext=1)
  wall(b, "x", Y0, X0, X1, ext=-1, ops=[(-3.4, -1.9, "window"), (1.4, 2.6, "window")])
  # front door (closed): leaf on the inside face of the south wall
  v((-0.5, Y0 + 0.0, 0.0), (0.42, Y0 + 0.03, 2.1), "wood_dark_door")
  v((0.3, Y0 + 0.03, 0.95), (0.33, Y0 + 0.09, 1.1), "metal_steel")
  v((-0.53, Y0, 0.0), (0.45, Y0 + 0.02, 2.13), "alu")

  # corridor walls
  wall(b, "y", XCW, Y0, YLD, ops=[(-2.95, -2.0, "door"), (-1.72, -0.77, "door"), (-0.22, 0.73, "door")],
       mats=("wall_paint", "wall_paint"))
  wall(b, "y", XCE, YGE, YLD, ops=[(-2.95, -2.0, "door")])
  wall(b, "x", YGE, XCE - TI, XGE + TI)  # genkan | bedroom-2 nook
  wall(b, "y", XGE, Y0, YGE)  # genkan | bedroom 2
  wall(b, "x", YTB, XCE + TI, X1)  # bedroom 2 | kitchen
  # west block
  wall(b, "x", YLD, X0, XWA, mats=("tile_wall_bath", "wall_paint_juraku"))  # bath, washroom | washitsu
  wall(b, "x", YLD, XWA, XCW + TI, mats=("tile_wall_bath", "wall_paint"))  # washroom | LD
  wall(b, "y", XBA, YWB, YLD, ops=[(-0.44, 0.16, "door")], mats=("tile_wall_bath", "wall_paint"))  # bath, WIC | washroom, toilet
  wall(b, "x", YBW, X0, XBA - TI, mats=("wall_paint", "tile_wall_bath"))  # WIC | bath
  wall(b, "x", YWT, XBA + TI, XCW - TI)  # toilet | washroom
  wall(b, "x", YTB, XBA + TI, XCW - TI)  # toilet | bedroom nook
  wall(b, "x", YWB, X0, XBA + TI, ops=[(-3.66, -2.76, "door")])  # WIC | bedroom
  # washitsu | LD: fusuma stack on a short wall at the south end, wide opening to the window
  YFU = 2.1
  seg(b, "f1_wall", "y", YLD + TI, YFU, XWA - TI, XWA + TI, 0, H, "wall_paint_juraku")
  seg(b, "f1_wall", "y", YFU, Y1, XWA - 0.05, XWA + 0.05, 1.95, H, "wall_paint_juraku", lint=False)  # small wall over the opening
  v((XWA - 0.055, YFU, 1.9), (XWA + 0.055, Y1, 1.95), "wood_dark")  # kamoi (lintel)
  # fusuma panels (slid back over the stub wall, both faces)
  for side in (-1, 1):
    xf = XWA + side * (TI + 0.012)
    for k in range(2):
      a0 = YLD + TI + 0.02 + k * 0.52
      v((min(xf, xf + side * 0.018), a0, 0.0), (max(xf, xf + side * 0.018), a0 + 0.5, 1.9), "fabric_fusuma")
      v((min(xf, xf + side * 0.022), a0, 0.0), (max(xf, xf + side * 0.022), a0 + 0.02, 1.9), "wood_dark")
      v((min(xf, xf + side * 0.022), a0 + 0.38, 0.85), (max(xf, xf + side * 0.024), a0 + 0.43, 0.93), "metal_dark")
  # the LD / corridor entrance: glazed sliding door, slid open into a pocket (frame only)
  for a in (-0.6, 0.57):
    v((a, YLD - TI - 0.01, 0.0), (a + 0.03, YLD + TI + 0.01, DOOR_H), "trim_white")
  v((-0.6, YLD - TI - 0.01, DOOR_H - 0.03), (0.6, YLD + TI + 0.01, DOOR_H), "trim_white")
  seg(b, "f1_wall", "x", -0.6, 0.6, YLD - 0.03, YLD + 0.03, DOOR_H, H, "wall_paint", lint=False)

  # glass line (y 5.4 .. 5.6): floor-to-ceiling glass, aluminium mullions, one slider open
  GY = 5.5
  seg(b, "f1_wall", "x", X0 - TE, X1 + TE, Y1, YBAL0, 2.4, H, "facade")  # head beam
  mull = [X0, -3.15, XWA, -0.5, 0.5, 1.55, 2.6, X1]
  OPEN = (-0.5, 0.5)
  for a0, a1 in zip(mull, mull[1:]):
    if (a0, a1) != OPEN:
      seg(b, "f1_glass", "x", a0, a1, GY - 0.006, GY + 0.006, 0.0, 2.4, "glass_window", collide=False)
      b.box_minmax("f1_glasscol", (a0, GY - 0.03, 0.0), (a1, GY + 0.03, 2.4), "collider", group=1)
      _lint_wall("glass", (a0, GY - 0.03, 0), (a1, GY + 0.03, 2.4))
  for a in mull:
    v((a - 0.03, Y1, 0.0), (a + 0.03, YBAL0, 2.4), "alu")
  v((X0, Y1, 2.36), (X1, YBAL0, 2.4), "alu")
  v((X0, GY - 0.05, 0.0), (X1, GY + 0.05, 0.01), "alu")  # flush track
  # the open slider sits in front of the next fixed pane
  v((0.5, GY - 0.06, 0.0), (1.55, GY - 0.048, 2.36), "glass_window")
  v((0.5, GY - 0.075, 0.0), (0.55, GY - 0.035, 2.36), "alu")
  v((1.5, GY - 0.075, 0.0), (1.55, GY - 0.035, 2.36), "alu")
  # exterior side walls of the glass line
  seg(b, "f1_wall", "y", Y1, YBAL0, X0 - TE, X0, 0, H, "facade")
  seg(b, "f1_wall", "y", Y1, YBAL0, X1, X1 + TE, 0, H, "facade")

  # wet-room wall tiles (unit bath panels) and kitchen backsplash
  def tile_layer(axis, c, a0, a1, side, z1=H, mat="tile_wall_bath"):
    t0 = c + side * TI
    seg(b, "f1_tile", axis, a0, a1, t0, t0 + side * 0.01, 0, z1, mat, collide=False)

  # ---------------------------------------------------------------------------------------
  # Genkan + corridor
  # ---------------------------------------------------------------------------------------
  # shoe cabinet (getabako), floating 0.25 m with an indirect light, mirror above
  sx0, sx1, sy0, sy1 = XCW + TI, XCW + TI + 0.38, Y0 + 0.02, -4.2
  v((sx0, sy0, 0.25), (sx1, sy1, 1.05), "cabinet_greige")
  f.panel_fronts("y", sx1, sy0, sy1, 0.25, 1.05, 2, "oak_panel", 1)
  v((sx0, sy0, 1.05), (sx1 + 0.005, sy1, 1.08), "marble_top")
  v((sx0 + 0.05, sy0 + 0.05, 0.22), (sx1 - 0.05, sy1 - 0.05, 0.25), "light_strip")
  v((sx0, sy0 + 0.1, 1.25), (sx0 + 0.006, sy1 - 0.1, 2.0), "mirror_genkan")
  f.collider(sx0, sy0, sx1, sy1, 1.08)
  f.fp("shoe cabinet", sx0, sy0, sx1, sy1, 1.08)
  place(b, "potted_plant_04", sx0 + 0.19, sy1 - 0.2, 1.08, E, "f1", collide=False, label="genkan succulent")
  # corridor: runner of downlights is the scene light; small art at the corridor end
  place(b, "hanging_picture_frame_01", XCE - TI - 0.017, -0.6, 1.0, W_, "f1", collide=False, lint=False, fit=("w", 0.45))

  # ---------------------------------------------------------------------------------------
  # Main bedroom (x -4.5..-0.66, y -5.1..-2.4 + nook)
  # ---------------------------------------------------------------------------------------
  f.rug(-3.3, -4.95, -1.3, -3.3, "fabric_rug")
  f.bed(X0 + 0.06, -5.04, -2.5, -3.64, "w", duvet="fabric_duvet", name="main bed")
  place(b, "side_table_01", X0 + 0.2, -3.4, 0, E, "f1", fit=("w", 0.42), label="main nightstand")
  place(b, "hanging_picture_frame_01", X0 + 0.017, -4.34, 1.2, E, "f1", collide=False, lint=False, fit=("w", 0.5))
  # low chest under the window
  f.solid("main chest", -2.25, Y0, -1.05, Y0 + 0.42, 0.62, "light_oak_furn")
  f.panel_fronts("x", Y0 + 0.42, -2.25, -1.05, 0.06, 0.62, 3, "oak_panel", 1)
  place(b, "standing_picture_frame_01", -1.4, Y0 + 0.22, 0.62, N, "f1", collide=False, lint=False)

  # walk-in closet: hanging rails on the west wall, shelves on the north wall
  wx0, wx1, wy0, wy1 = X0, XBA - TI, YWB + TI, YBW - TI
  v((wx0, wy0, 1.7), (wx0 + 0.6, wy1, 1.72), "light_oak_furn")  # shelf over the rail
  v((wx0 + 0.29, wy0, 1.6), (wx0 + 0.31, wy1, 1.62), "metal_steel")  # rail
  rng = random.Random(7)
  yy = wy0 + 0.05
  while yy < wy1 - 0.08:
    w = rng.uniform(0.04, 0.09)
    mat = rng.choice(["fabric_clothes_a", "fabric_clothes_b", "fabric_clothes_c"])
    v((wx0 + 0.07, yy, 0.75 + rng.uniform(0, 0.25)), (wx0 + 0.53, yy + w, 1.58), mat)
    yy += w + 0.012
  f.collider(wx0, wy0, wx0 + 0.6, wy1, 1.75)
  f.fp("wic rail", wx0, wy0, wx0 + 0.6, wy1, 1.75)
  f.solid("wic shelves", wx0 + 0.6, wy1 - 0.45, wx1, wy1, 1.8, "cabinet_white")
  for z in (0.45, 0.9, 1.35):
    v((wx0 + 0.62, wy1 - 0.452, z), (wx1 - 0.02, wy1 - 0.44, z + 0.02), "light_oak_furn")

  # ---------------------------------------------------------------------------------------
  # Toilet room, washroom, unit bath
  # ---------------------------------------------------------------------------------------
  tile_layer("y", XBA, YBW + TI, -0.44, -1)
  tile_layer("y", XBA, 0.16, YLD - TI, -1)
  v((X0, YBW + TI, 0.0), (X0 + 0.01, YLD - TI, H), "tile_wall_bath")
  # toilet (tankless, wall at the west), small hand-wash counter on the north wall
  tx, ty = XBA + TI + 0.36, (YTB + YWT) / 2
  v((tx - 0.3, ty - 0.19, 0.0), (tx + 0.28, ty + 0.19, 0.4), "marble_white")
  v((tx - 0.28, ty - 0.2, 0.4), (tx + 0.3, ty + 0.2, 0.43), "marble_white")
  v((XBA + TI, ty - 0.22, 0.0), (XBA + TI + 0.14, ty + 0.22, 0.9), "cabinet_greige")
  f.collider(XBA + TI, ty - 0.22, tx + 0.3, ty + 0.22, 0.6)
  f.fp("toilet", XBA + TI, ty - 0.22, tx + 0.3, ty + 0.22, 0.9)
  f.solid("toilet counter", -1.75, YWT - TI - 0.25, -1.05, YWT - TI, 0.8, "cabinet_greige")
  v((-1.75, YWT - TI - 0.26, 0.8), (-1.05, YWT - TI, 0.83), "marble_top")
  v((-1.55, YWT - TI - 0.22, 0.83), (-1.25, YWT - TI - 0.04, 0.86), "marble_white")
  # washroom: vanity + mirror cabinet on the north wall, washing machine in the NW corner
  vx0, vx1, vy0, vy1 = -1.85, -0.95, YLD - TI - 0.52, YLD - TI
  f.solid("vanity", vx0, vy0, vx1, vy1, 0.8, "cabinet_white")
  f.panel_fronts("x", vy0, vx0, vx1, 0.08, 0.8, 2, "oak_panel", -1)
  v((vx0 - 0.01, vy0 - 0.01, 0.8), (vx1 + 0.01, vy1, 0.84), "marble_top")
  v((vx0 + 0.2, vy0 + 0.08, 0.84), (vx1 - 0.2, vy1 - 0.1, 0.85), "marble_white")
  v((vx0, vy1 - 0.16, 1.15), (vx1, vy1, 1.95), "cabinet_white")
  v((vx0 + 0.02, vy1 - 0.161, 1.18), (vx1 - 0.02, vy1 - 0.155, 1.92), "mirror_wash")
  v((vx0, vy1 - 0.2, 1.95), (vx1, vy1, 1.98), "light_strip")
  mx0, mx1, my0, my1 = XBA + TI + 0.02, XBA + TI + 0.66, YLD - TI - 0.64, YLD - TI
  v((mx0, my0, 0.0), (mx1, my1, 0.08), "marble_white")  # waterproof pan
  f.solid("washer", mx0 + 0.02, my0 + 0.02, mx1 - 0.02, my1 - 0.02, 0.9, "cabinet_white")
  v((mx0 + 0.1, my0 + 0.012, 0.35), (mx1 - 0.1, my0 + 0.02, 0.8), "metal_dark")
  # unit bath: tub on the west, wash place, frosted folding door folded at the jamb
  bx0, by0, by1 = X0 + 0.01, YBW + TI, YLD - TI
  v((bx0, by0, 0.0), (bx0 + 0.78, by1, 0.55), "marble_white")
  v((bx0 + 0.07, by0 + 0.07, 0.25), (bx0 + 0.71, by1 - 0.07, 0.5), "water")
  f.collider(bx0, by0, bx0 + 0.78, by1, 0.55)
  f.fp("bathtub", bx0, by0, bx0 + 0.78, by1, 0.55)
  v((XBA - TI - 0.25, by1 - 0.01, 0.9), (XBA - TI - 0.1, by1, 1.9), "metal_steel")  # shower rail
  v((XBA - TI - 0.12, -0.44, 0.0), (XBA - TI - 0.02, -0.3, 1.95), "glass_frosted_bath")

  # ---------------------------------------------------------------------------------------
  # Bedroom 2 (x 1.26..3.6 + nook, y -5.1..-1.9)
  # ---------------------------------------------------------------------------------------
  f.bed(XGE + TI + 0.04, Y0 + 0.06, XGE + TI + 1.01, -3.04, "s", duvet="fabric_duvet_blue", name="bed 2")
  place(b, "side_table_01", 2.22, Y0 + 0.24, 0, N, "f1", fit=("w", 0.42), label="bed2 nightstand")
  # built-in closet on the east wall
  cx0, cx1, cy0, cy1 = X1 - 0.6, X1, Y0, -3.1
  f.solid("closet 2", cx0, cy0, cx1, cy1, H, "cabinet_white")
  f.panel_fronts("y", cx0, cy0, cy1, 0.0, H - 0.05, 3, "oak_panel", -1)
  # desk on the kitchen wall (east end), chair, lamp
  f.table(2.45, YTB - TI - 0.5, X1 - 0.02, YTB - TI, h=0.72, name="desk", group="desk")
  f.chair(3.0, YTB - TI - 0.4, N, name="desk chair", group="desk")
  place(b, "desk_lamp_arm_01", 3.3, YTB - TI - 0.18, 0.72, S, "f1", collide=False, lint=False)
  f.rug(2.05, -4.5, 2.95, -3.2, "fabric_rug_grey")

  # ---------------------------------------------------------------------------------------
  # Kitchen (x 0.66..3.6, y -1.9..0.9): back run + peninsula facing the living-dining
  # ---------------------------------------------------------------------------------------
  kx0, kx1 = XCE + TI, X1
  ky0 = YTB + TI
  # fridge + tall pantry at the west end of the back wall
  f.solid("fridge", kx0, ky0, kx0 + 0.68, ky0 + 0.68, 1.82, "brushed_metal_hood")
  v((kx0 + 0.02, ky0 + 0.68, 1.05), (kx0 + 0.66, ky0 + 0.69, 1.06), "metal_dark")
  v((kx0 + 0.6, ky0 + 0.69, 1.15), (kx0 + 0.62, ky0 + 0.72, 1.7), "metal_steel")
  v((kx0, ky0, 1.82), (kx0 + 0.68, ky0 + 0.68, H), "cabinet_greige")
  # back counter: base, worktop, hob, uppers, hood, backsplash
  bx0, bx1, bd = kx0 + 0.7, kx1, 0.65
  f.solid("back counter", bx0, ky0, bx1, ky0 + bd, 0.85, "cabinet_greige")
  v((bx0 + 0.03, ky0 + bd - 0.03, 0.0), (bx1, ky0 + bd, 0.1), "wood_dark_leg")
  f.panel_fronts("x", ky0 + bd, bx0, bx1, 0.1, 0.85, 4, "cabinet_greige", 1, depth=0.012, gap=0.003)
  v((bx0, ky0, 0.85), (bx1, ky0 + bd + 0.01, 0.88), "marble_top")
  v((2.55, ky0 + 0.1, 0.88), (3.2, ky0 + 0.58, 0.885), "metal_dark")  # IH hob
  v((bx0, ky0, 0.88), (bx1, ky0 + 0.012, 1.45), "tile_wall_bath")  # backsplash panel
  v((bx0, ky0, 1.5), (bx1, ky0 + 0.36, 2.2), "cabinet_greige")  # uppers
  f.panel_fronts("x", ky0 + 0.36, bx0, 2.5, 1.5, 2.2, 3, "cabinet_greige", 1, depth=0.01, gap=0.003)
  v((2.5, ky0, 1.62), (3.25, ky0 + 0.5, 1.75), "brushed_metal_hood")  # slim hood
  v((bx0, ky0 + 0.3, 1.48), (bx1, ky0 + 0.36, 1.5), "light_strip")  # under-cabinet light
  v((1.55, ky0 + 0.1, 0.88), (2.05, ky0 + 0.48, 1.16), "cabinet_white")  # microwave
  v((1.6, ky0 + 0.48, 0.92), (1.9, ky0 + 0.485, 1.12), "metal_dark")
  # peninsula: sink, attached to the east wall, oak panel on the living side
  px0, px1, py0, py1 = 1.75, X1, -0.05, 0.65
  f.solid("peninsula", px0, py0, px1, py1, 0.85, "cabinet_greige")
  f.panel_fronts("x", py0, px0, px1, 0.1, 0.85, 3, "cabinet_greige", -1, depth=0.012, gap=0.003)
  v((px0 - 0.01, py1, 0.0), (px1, py1 + 0.02, 0.85), "oak_panel")
  v((px0 - 0.02, py0 - 0.01, 0.85), (px1, py1 + 0.05, 0.89), "marble_top")
  v((2.35, py0 + 0.12, 0.885), (3.05, py0 + 0.55, 0.892), "stainless_sink")
  v((2.42, py0 + 0.16, 0.88), (2.98, py0 + 0.51, 0.886), "metal_steel")
  v((2.68, py0 + 0.57, 0.89), (2.72, py0 + 0.61, 1.15), "metal_steel")  # faucet
  v((2.68, py0 + 0.45, 1.11), (2.72, py0 + 0.61, 1.15), "metal_steel")
  place(b, "potted_plant_04", 1.95, 0.4, 0.89, N, "f1", collide=False, lint=False)

  # ---------------------------------------------------------------------------------------
  # Living / dining (x -1.8..3.6, y 0.9..5.4)
  # ---------------------------------------------------------------------------------------
  # dining table for four in front of the counter, pendant above
  dx, dy = 2.45, 1.95
  f.table(dx - 0.7, dy - 0.4, dx + 0.7, dy + 0.4, name="dining table", group="dining")
  for cx in (dx - 0.35, dx + 0.35):
    f.chair(cx, dy - 0.62, N, name="dining chair", group="dining")
    f.chair(cx, dy + 0.62, S, name="dining chair", group="dining")
  place(b, "modern_ceiling_lamp_01", dx, dy, H - (1.173 - 0.221), N, "f1", collide=False, lint=False)
  # living: sofa facing the TV on the east wall, low table, rug, armchair by the window
  f.rug(0.75, 3.05, 3.05, 5.2, "fabric_rug")
  f.sofa(0.95, 3.25, 1.85, 5.05, "w", name="sofa")
  f.table(2.2, 3.75, 2.85, 4.55, h=0.36, top="light_oak_furn", leg="wood_dark_leg", name="low table", leg_w=0.035, inset=0.04)
  place(b, "modern_wooden_cabinet", X1 - 0.2, 4.15, 0, W_, "f1", fit=("w", 1.8), label="tv board")
  tvx = X1 - 0.2
  v((tvx - 0.06, 4.0, 0.5), (tvx + 0.06, 4.3, 0.52), "metal_dark")
  v((tvx - 0.01, 4.12, 0.52), (tvx + 0.01, 4.18, 0.62), "metal_dark")
  v((tvx - 0.02, 3.54, 0.6), (tvx + 0.02, 4.76, 1.31), "metal_dark")
  v((tvx - 0.022, 3.56, 0.62), (tvx - 0.02, 4.74, 1.29), "light_tv")
  place(b, "standing_picture_frame_01", X1 - 0.2, 4.95, 0.5, W_, "f1", collide=False, lint=False)
  place(b, "modern_arm_chair_01", -1.2, 4.6, 0, E, "f1", label="reading chair")
  # floor lamp (shoji-paper shade) next to the reading chair
  v((-1.6, 5.08, 0.0), (-1.4, 5.28, 0.03), "metal_dark")
  v((-1.51, 5.17, 0.03), (-1.49, 5.19, 1.3), "metal_dark")
  v((-1.62, 5.06, 1.3), (-1.38, 5.3, 1.62), "shoji_lamp")
  b.mat("shoji_lamp", "1 0.93 0.82 1")
  f.collider(-1.62, 5.06, -1.38, 5.3, 1.6)
  f.fp("floor lamp", -1.62, 5.06, -1.38, 5.3, 1.62)
  place(b, "potted_plant_02", -1.35, 1.35, 0, E, "f1", fit=("h", 0.9), label="living plant")
  place(b, "wall_clock", -1.15, YLD + TI + 0.025, 1.85, N, "f1", collide=False, lint=False, fit=("w", 0.3))

  # ---------------------------------------------------------------------------------------
  # Washitsu (x -4.5..-1.8, y 0.9..5.4): tokonoma, oshiire, zataku + zabuton, shoji at the glass
  # ---------------------------------------------------------------------------------------
  # walls get juraku (clay) finish: west exterior wall inner layer
  v((X0, YLD + TI, 0.0), (X0 + 0.012, Y1, H), "wall_paint_juraku")
  # tokonoma in the SW corner
  tk0, tk1, tky0, tky1 = X0 + 0.012, X0 + 1.2, YLD + TI, YLD + TI + 0.6
  v((tk0, tky0, 0.0), (tk1, tky1, 0.1), "wood_dark")  # toko-ita
  v((tk1 - 0.06, tky0, 0.0), (tk1, tky1 + 0.0, 1.95), "wood_dark")  # toko-bashira
  v((tk0, tky0, 1.85), (tk1, tky1, 1.95), "wall_paint_juraku")  # otoshi-gake
  v((tk0 + 0.3, tky0 + 0.004, 0.65), (tk0 + 0.82, tky0 + 0.012, 1.75), "shoji_scroll")  # kakejiku
  b.mat("shoji_scroll", "0.95 0.92 0.84 1")
  v((tk0 + 0.27, tky0 + 0.004, 0.62), (tk0 + 0.85, tky0 + 0.02, 0.65), "wood_dark")
  v((tk0 + 0.27, tky0 + 0.004, 1.75), (tk0 + 0.85, tky0 + 0.02, 1.78), "wood_dark")
  f.collider(tk0, tky0, tk1, tky1, 0.1)
  f.fp("tokonoma", tk0, tky0, tk1, tky1, 1.95)
  place(b, "ceramic_vase_01", tk0 + 0.58, tky0 + 0.3, 0.1, N, "f1", collide=False, lint=False, fit=("h", 0.32))
  # oshiire (closet) with fusuma doors along the south wall
  ox0, ox1, oy0, oy1 = X0 + 1.2, XWA - TI, YLD + TI, YLD + TI + 0.75
  f.solid("oshiire", ox0, oy0, ox1, oy1, 1.95, "wall_paint_juraku")
  f.panel_fronts("x", oy1, ox0, ox1, 0.0, 1.9, 2, "fabric_fusuma", 1, depth=0.02, gap=0.004)
  v((ox0, oy1, 1.9), (ox1, oy1 + 0.03, 1.95), "wood_dark")
  for k in range(2):
    xm = ox0 + (ox1 - ox0) * (k + 0.5) / 2 + (0.3 if k == 0 else -0.3)
    v((xm - 0.03, oy1 + 0.02, 0.85), (xm + 0.03, oy1 + 0.026, 0.93), "metal_dark")
  # zataku (low table) and four zabuton
  zx, zy = -3.15, 3.35
  f.table(zx - 0.6, zy - 0.38, zx + 0.6, zy + 0.38, h=0.34, top="wood_dark", leg="wood_dark", name="zataku", group="zataku",
          leg_w=0.06, inset=0.05)
  for px, py in ((zx - 0.3, zy - 0.66), (zx + 0.3, zy - 0.66), (zx - 0.3, zy + 0.66), (zx + 0.3, zy + 0.66)):
    v((px - 0.27, py - 0.25, 0.006), (px + 0.27, py + 0.25, 0.08), "fabric_zabuton")
  f.collider(zx - 0.6, zy - 0.91, zx + 0.6, zy + 0.91, 0.12)  # cushions (low collider)
  # andon (paper floor lamp) in the NW corner
  ax, ay = X0 + 0.3, Y1 - 0.45
  v((ax - 0.15, ay - 0.15, 0.006), (ax + 0.15, ay + 0.15, 0.04), "wood_dark")
  v((ax - 0.13, ay - 0.13, 0.04), (ax + 0.13, ay + 0.13, 0.62), "shoji_lamp")
  for dx_, dy_ in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
    v((ax + dx_ * 0.13 - 0.012, ay + dy_ * 0.13 - 0.012, 0.04), (ax + dx_ * 0.13 + 0.012, ay + dy_ * 0.13 + 0.012, 0.64), "wood_dark")
  f.collider(ax - 0.15, ay - 0.15, ax + 0.15, ay + 0.15, 0.64)
  f.fp("andon", ax - 0.15, ay - 0.15, ax + 0.15, ay + 0.15, 0.64)
  # shoji screens in front of the glass: 4 panels on two tracks, the middle pair slid apart
  SY = Y1 - 0.06
  panels = [(X0 + 0.01, X0 + 0.69, 0), (X0 + 0.66, X0 + 1.34, 1), (XWA - 1.34, XWA - 0.66, 1), (XWA - 0.69, XWA - 0.01, 0)]
  v((X0, SY - 0.07, 1.98), (XWA, SY + 0.05, 2.04), "wood_dark")  # kamoi over the shoji
  for p0, p1, track in panels:
    yy0 = SY - track * 0.04
    v((p0, yy0 - 0.006, 0.02), (p1, yy0 + 0.006, 1.98), "shoji_paper")
    for a in (p0, p1 - 0.03):
      v((a, yy0 - 0.018, 0.0), (a + 0.03, yy0 + 0.018, 1.98), "light_oak_furn")
    for z in (0.0, 0.3, 1.95):
      v((p0, yy0 - 0.018, z), (p1, yy0 + 0.018, z + 0.035), "light_oak_furn")
    for k in range(1, 4):  # kumiko lattice (room side)
      a = p0 + (p1 - p0) * k / 4
      v((a - 0.008, yy0 - 0.016, 0.3), (a + 0.008, yy0 - 0.006, 1.95), "light_oak_furn")
    for k in range(1, 6):
      z = 0.3 + (1.95 - 0.3) * k / 6
      v((p0, yy0 - 0.016, z - 0.008), (p1, yy0 - 0.006, z + 0.008), "light_oak_furn")

  # ---------------------------------------------------------------------------------------
  # Balcony (y 5.6..7.4): glass railing, partition boards to the neighbours, AC units, plants
  # ---------------------------------------------------------------------------------------
  RY = YBAL1 - 0.08
  v((X0 - TE, RY - 0.05, 0.0), (X1 + TE, RY + 0.05, 0.12), "facade")  # upstand
  seg(b, "bal_rail", "x", X0 - TE, X1 + TE, RY - 0.01, RY + 0.01, 0.12, 1.05, "glass_rail", collide=False)
  v((X0 - TE, RY - 0.035, 1.05), (X1 + TE, RY + 0.035, 1.12), "alu")
  nposts = 7
  for k in range(nposts + 1):
    px = X0 - TE + (X1 - X0 + 2 * TE) * k / nposts
    v((px - 0.025, RY - 0.03, 0.12), (px + 0.025, RY + 0.03, 1.05), "alu")
  b.box_minmax("bal_railcol", (X0 - TE, RY - 0.06, 0.0), (X1 + TE, RY + 0.06, 1.2), "collider", group=1)
  _lint_wall("rail", (X0 - TE, RY - 0.06, 0), (X1 + TE, RY + 0.06, 1.2))
  for px in (X0 - TE, X1 + TE):  # partition boards (break through in an emergency)
    seg(b, "bal_partition", "y", YBAL0, RY - 0.05, px - 0.02, px + 0.02, 0.0, 2.2, "facade_board")
    v((px - 0.03, YBAL0, 2.2), (px + 0.03, RY - 0.05, 2.24), "alu")
  b.mat("facade_board", "0.86 0.86 0.84 1")
  place(b, "exterior_aircon_unit", -3.55, YBAL0 + 0.22, 0.006, N, "f1", fit=("w", 1.6), label="ac units")
  place(b, "potted_plant_02", 2.95, 6.6, 0.006, S, "f1", fit=("h", 0.85), label="balcony plant")

  # ---------------------------------------------------------------------------------------
  # Outside (visual): neighbour units, our tower's lower floors, dusk skyline
  # ---------------------------------------------------------------------------------------
  g = dict(collide=False, group=2)
  # neighbour unit masses on both sides and the common corridor block (cut at our ceiling)
  b.box_minmax("ext_nb", (-13.0, Y0 - TE, -0.3), (X0 - TE, Y1, H), "facade_dark", **g)
  b.box_minmax("ext_nb", (X1 + TE, Y0 - TE, -0.3), (12.5, Y1, H), "facade_dark", **g)
  b.box_minmax("ext_nb", (-13.0, Y0 - TE - 2.0, -0.3), (12.5, Y0 - TE, 0.0), "concrete_slab", **g)  # common corridor floor
  b.box_minmax("ext_nb", (-13.0, Y0 - TE - 2.2, -0.3), (12.5, Y0 - TE - 2.0, 1.2), "facade", **g)  # corridor parapet
  # neighbours' glass lines + balconies at our level
  for x0_, x1_ in ((-13.0, X0 - TE), (X1 + TE, 12.5)):
    b.box_minmax("ext_nbglass", (x0_, Y1, 0.0), (x1_, YBAL0, 2.4), "light_win_dim", **g)
    b.box_minmax("ext_nbbal", (x0_, YBAL0, -0.3), (x1_, YBAL1, 0.006), "tile_floor_balcony", **g)
    b.box_minmax("ext_nbbal", (x0_, RY - 0.01, 0.12), (x1_, RY + 0.01, 1.05), "glass_rail", **g)
    b.box_minmax("ext_nbbal", (x0_, RY - 0.035, 1.05), (x1_, RY + 0.035, 1.12), "alu", **g)
    b.box_minmax("ext_nbbal", (x0_, RY - 0.05, 0.0), (x1_, RY + 0.05, 0.12), "facade", **g)
  # our tower below: facade and the balcony slabs of the floors below (3.1 m storeys)
  TX0, TX1 = -13.0, 12.5
  b.box_minmax("ext_tower", (TX0, Y0 - TE - 2.2, -96.0), (TX1, YBAL0, -0.3), "facade_tower_b", **g)
  rng = random.Random(30)
  for k in range(1, 9):
    z = -3.1 * k
    b.box_minmax("ext_tower", (TX0, YBAL0, z - 0.3), (TX1, YBAL1, z), "facade", **g)
    b.box_minmax("ext_tower", (TX0, RY - 0.01, z + 0.12), (TX1, RY + 0.01, z + 1.05), "glass_rail", **g)
    b.box_minmax("ext_tower", (TX0, RY - 0.035, z + 1.05), (TX1, RY + 0.035, z + 1.12), "alu", **g)
    for _ in range(2):  # a couple of lit units per floor
      ux = rng.uniform(TX0 + 1, TX1 - 5)
      b.box_minmax("ext_tower", (ux, YBAL0 - 0.02, z), (ux + rng.uniform(2.5, 5.0), YBAL0, z + 2.4),
                   rng.choice(["light_win_warm", "light_win_dim"]), **g)

  # skyline: towers 28-85 m away (indoor fog fades them into the dusk background beyond ~60 m)
  rng = random.Random(1)
  placed = []
  n_bld = 0
  tries = 0
  while n_bld < 58 and tries < 4000:
    tries += 1
    ang = rng.uniform(-0.15 * PI, 1.15 * PI)  # mostly in front (north) and to the sides
    dist = rng.uniform(26, 85)
    cx, cy = dist * math.cos(ang), dist * math.sin(ang) + 4.0
    if cy < 10 and abs(cx) < 30:
      continue
    w, d = rng.uniform(14, 34), rng.uniform(14, 30)
    if any(abs(cx - px) < (w + pw) / 2 + 4 and abs(cy - py) < (d + pd) / 2 + 4 for px, py, pw, pd in placed):
      continue
    placed.append((cx, cy, w, d))
    n_bld += 1
    near = dist < 50
    top = rng.uniform(-60, 45) if rng.random() < 0.75 else rng.uniform(45, 80)
    mat = rng.choice(["facade_tower", "facade_tower_b", "facade_tower_c"])
    b.box_minmax("ext_city", (cx - w / 2, cy - d / 2, -96.0), (cx + w / 2, cy + d / 2, top), mat, **g)
    # lit window bands on the faces looking at us
    faces = []
    if abs(cy - 4) > abs(cx) * 0.4:
      faces.append(("y", cy - d / 2 if cy > 4 else cy + d / 2, -1 if cy > 4 else 1, cx - w / 2, cx + w / 2))
    if abs(cx) > 12:
      faces.append(("x", cx - w / 2 if cx > 0 else cx + w / 2, -1 if cx > 0 else 1, cy - d / 2, cy + d / 2))
    for axis, c, side, a0, a1 in faces:
      nb = rng.randint(5, 10) if near else rng.randint(3, 6)
      for _ in range(nb):
        z = rng.uniform(max(-40.0, top - 60), top - 3)
        z = math.floor(z / 3.4) * 3.4 + 1.0
        span = (a1 - a0)
        s0 = a0 + rng.uniform(0.05, 0.5) * span
        s1 = min(a1 - 0.5, s0 + rng.uniform(0.2, 0.6) * span)
        hgt = 3.4 * rng.choice([1, 1, 1, 2, 3]) - 1.6
        lm = rng.choice(["light_win_warm", "light_win_warm", "light_win_dim", "light_win_cool", "light_win_white"])
        t0, t1 = sorted((c, c + side * 0.15))
        if axis == "y":
          b.box_minmax("ext_city", (s0, t0, z), (s1, t1, z + hgt), lm, **g)
        else:
          b.box_minmax("ext_city", (t0, s0, z), (t1, s1, z + hgt), lm, **g)
    if top > 20:  # aircraft warning lights
      b.box_minmax("ext_city", (cx - 0.5, cy - 0.5, top), (cx + 0.5, cy + 0.5, top + 0.8), "light_beacon", **g)

  # ---------------------------------------------------------------------------------------
  issues = lint_overlaps(props.footprints, WALLS)
  for msg in issues:
    print("  LINT", msg)
  props.copy()
  b.write(out)

  # ---------------------------------------------------------------------------------------
  # Regions + labels
  # ---------------------------------------------------------------------------------------
  def rect(x0, y0, x1, y1):
    return [[round(x0, 3), round(y0, 3)], [round(x1, 3), round(y0, 3)], [round(x1, 3), round(y1, 3)], [round(x0, 3), round(y1, 3)]]

  def reg(id_, label, poly, wp, yaw, tags):
    return dict(id=id_, label=label, floor="f1", polygon=poly, waypoint=dict(x=wp[0], y=wp[1], yaw=round(yaw, 4)), tags=tags)

  main_poly = [[X0, Y0], [XCW, Y0], [XCW, YTB], [XBA, YTB], [XBA, YWB], [X0, YWB]]
  bed2_poly = [[XGE, Y0], [X1, Y0], [X1, YTB], [XCE, YTB], [XCE, YGE], [XGE, YGE]]
  genkan_poly = [[XCW, Y0], [XGE, Y0], [XGE, YGE], [XCE, YGE], [XCE, -4.15], [XCW, -4.15]]
  regions = [
    reg("genkan", "Genkan (entry)", genkan_poly, (0.0, -4.55), N, ["room", "entry"]),
    reg("corridor", "Hallway", rect(XCW, -4.15, XCE, YLD), (0.0, -1.6), N, ["corridor"]),
    reg("main_bedroom", "Main bedroom", main_poly, (-1.75, -2.75), W_, ["room", "bedroom"]),
    reg("walk_in_closet", "Walk-in closet", rect(X0, YWB, XBA, YBW), (-3.25, -1.7), N, ["room", "storage"]),
    reg("toilet", "Toilet", rect(XBA, YTB, XCW, YWT), (-1.2, -1.2), W_, ["room", "bathroom", "toilet"]),
    reg("washroom", "Washroom", rect(XBA, YWT, XCW, YLD), (-1.3, 0.0), W_, ["room", "bathroom"]),
    reg("bathroom", "Bathroom (unit bath)", rect(X0, YBW, XBA, YLD), (-3.3, 0.0), W_, ["room", "bathroom"]),
    reg("bedroom_2", "Second bedroom", bed2_poly, (2.4, -3.0), S, ["room", "bedroom"]),
    reg("kitchen", "Kitchen", rect(XCE, YTB, X1, 0.65), (1.4, -0.7), E, ["room", "kitchen"]),
    reg("living_dining", "Living-dining room", rect(XWA, 0.65, X1, Y1), (0.2, 2.6), N, ["room", "living", "dining"]),
    reg("washitsu", "Washitsu (tatami room)", rect(X0, YLD, XWA, Y1), (-3.0, 2.25), W_, ["room", "japanese"]),
    reg("balcony", "Balcony", rect(X0 - TE, YBAL0, X1 + TE, RY), (0.0, 6.4), N, ["outdoor", "balcony"]),
  ]
  conn = lambda a, b_, p, **kw: dict(**{"from": a, "to": b_}, type=kw.pop("type", "door"), point=[round(p[0], 3), round(p[1], 3)],
                                     traversable=kw.pop("traversable", True), **kw)
  connections = [
    conn("genkan", "corridor", (0.0, -4.15), type="open", width=1.2, note="flush step line (agarikamachi), no level change"),
    conn("corridor", "main_bedroom", (XCW, -2.47), width=0.95),
    conn("corridor", "bedroom_2", (XCE, -2.47), width=0.95),
    conn("corridor", "toilet", (XCW, -1.24), width=0.95),
    conn("corridor", "washroom", (XCW, 0.25), width=0.95),
    conn("washroom", "bathroom", (XBA, -0.14), width=0.6, traversable=False, note="0.6 m unit-bath folding door"),
    conn("main_bedroom", "walk_in_closet", (-3.21, YWB), width=0.9),
    conn("corridor", "living_dining", (0.0, YLD), width=1.14, note="glazed sliding door, open"),
    conn("living_dining", "kitchen", (1.2, 0.65), type="open", width=1.0),
    conn("living_dining", "washitsu", (XWA, 3.7), type="open", width=3.2, note="fusuma slid open"),
    conn("living_dining", "balcony", (0.0, 5.5), width=0.94, note="sliding glass door, open, flush track"),
  ]
  regions_doc = {
    "format": "robot-playground/regions@1",
    "scene": SID,
    "frame": "world",
    "units": "meters",
    "source": "Typical Tokyo tower-mansion 3LDK (centre corridor, LDK + washitsu on the balcony side), ~85 m2; see attribution/tokyo_apartment.md",
    "floors": [{"id": "f1", "label": "30th floor", "z": 0.0}],
    "regions": regions,
    "connections": connections,
  }
  write_atomic(out / "regions.json", json.dumps(regions_doc, indent=2))
  pins = {
    "genkan": (0.1, -4.6), "corridor": (0.0, -1.6), "main_bedroom": (-2.1, -3.9), "walk_in_closet": (-3.4, -1.65),
    "toilet": (-1.4, -1.2), "washroom": (-1.5, 0.05), "bathroom": (-3.4, 0.0), "bedroom_2": (2.45, -3.3),
    "kitchen": (1.6, -0.65), "living_dining": (1.0, 2.6), "washitsu": (-3.15, 2.6), "balcony": (0.0, 6.45),
  }
  labels = {
    "format": "robot-playground/labels@1",
    "scene": SID,
    "source": "Operator name pins: one point (roughly the middle of the room) and a name per room, placed on the robot's map. Room extents and doorways are worked out from the SLAM map at run time (src/agent/roomMap.ts).",
    "floor_labels": {"f1": "30th floor"},
    "floors": {"f1": [dict(id=r["id"], label=r["label"], point=list(pins[r["id"]]), tags=r["tags"]) for r in regions]},
  }
  write_atomic(out / "labels.json", json.dumps(labels, indent=1))

  warm = "#ffe9d0"
  scene = {
    "id": SID,
    "mjcf": "scene.xml",
    "assets": [],
    "regions": "regions.json",
    "spawn": {"g1": {"pos": [-0.1, 2.5, 0], "yaw": round(N, 4)}, "go2": {"pos": [-0.1, 2.5, 0], "yaw": round(N, 4)}},
    "camera": {"distance": 4.5, "height": 5.0},
    "props": b.props,
    "decor": [],
    "sky": False,
    "sun": {"intensity": 0.7, "color": "#ffb48a"},
    "exposure": 1.1,
    "ambient": 0.75,
    "lights": [
      {"type": "point", "pos": [0.9, 3.4, 2.4], "color": warm, "intensity": 8, "distance": 7},
      {"type": "spot", "pos": [dx, dy, 1.5], "target": [dx, dy, 0.7], "angle": 55, "penumbra": 0.7, "color": "#ffdcb0", "intensity": 14, "distance": 4},
      {"type": "point", "pos": [2.2, -0.7, 2.4], "color": "#fff6ea", "intensity": 5, "distance": 3.5},
      {"type": "point", "pos": [-3.15, 3.1, 2.3], "color": "#ffdcb0", "intensity": 4.5, "distance": 5},
      {"type": "point", "pos": [-2.6, -3.8, 2.35], "color": warm, "intensity": 4.5, "distance": 4.5},
      {"type": "point", "pos": [2.2, -3.5, 2.35], "color": warm, "intensity": 4, "distance": 4},
      {"type": "point", "pos": [-0.6, -1.6, 2.4], "color": warm, "intensity": 4, "distance": 4.5},
    ],
  }
  write_atomic(out / "scene.json", json.dumps(scene, indent=1))
  size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
  ncol = sum(1 for gg in b.geoms if 'contype="0"' not in gg)
  print(f"{SID}: {len(b.geoms)} geoms ({ncol} colliding), {len(b.props)} props ({len(props.used_models)} models), "
        f"{size / 1e6:.1f} MB, {len(regions)} regions, {len(issues)} lint issues")


if __name__ == "__main__":
  build_tokyo_apartment()
