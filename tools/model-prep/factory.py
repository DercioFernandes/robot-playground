"""Factory scene: a modern light-manufacturing hall (40 x 30 m, 9 m to the eaves).

Run via:  uv run python scenes.py --only factory

PLAN (MuJoCo world, z up, metres; hall interior x [-20, 20], y [-15, 15])
-----------------------------------------------------------------------------------------------
  y 15 +------------------------------------------------------------------------------+
       | maintenance bay        |   | pallet racking: row D (against the wall)        |
       |  (bench, tool chest)   |   |   rack aisle 2.9 m                               |
  10.5 |  +--cell 1--+ +--cell 2--+ | row C + row B back to back                      |
       |  | palletise| | machine  | |   rack aisle 3.2 m                               |
       |  |  robot   | | tending  | | row A (faces the north aisle)                   |
   4.5 |  +---door---+ +---door---+ |                                                 |
   3.0 |-- north aisle (3 m, forklift + pedestrians) ----------------------------------|
   0.0 |  assembly line: 2 conveyor segments, 12 workstations | packing / | loading    |
       |  (pedestrian crossing in the gap at x -5.0 .. -3.6)  | wrapper   | bay staging |
  -4.8 |-- main aisle (3 m, forklift) ---------------------------------------|  3 doors  |
  -7.8 |-- green pedestrian walkway (1.2 m) ---------------------------------|  in the   |
  -9.0 | open office | meeting | break room |   QC area (CMM, benches)  | fork|  east wall|
       |             |         |            |   quarantine bay          | park|           |
 -15.0 +------------------------------------------------------------------------------+
       x -20                  -4           -3                          8    13          20

* Structure: steel portal frames every 8 m (x = -20 .. 20), tubular roof trusses, purlins, roof
  liner with rooflight strips in every bay, high-bay lamps. The liner, rooflights and the office
  ceiling are downward-facing planes (single-sided in three.js): solid from inside the building,
  invisible from the map / high orbit camera, so no cut-away is needed and the steelwork stays.
* Walls: 2.4 m painted plinth with white insulated sandwich panels above (horizontal joints every
  1 m), high-level ribbon glazing, office windows. All exterior doors are closed: the robots stay
  inside.
* Floor: grey epoxy, painted green walkway, yellow aisle / zone lines, yellow-black hatching in
  front of the dock doors, electrical panels and the robot-cell doors; red quarantine bay.
* Walkability: flat everywhere (ground plane), aisles 2.9-3.2 m, walkway 1.2 m, line crossing
  1.4 m, every doorway 1.0 m. Robot cells are fenced (closed doors), so they are not walkable.

References (see attribution/factory.md): WBDG "Light Industrial" building type, OSHA 29 CFR
1910.22 / 1910.176 / 1910.144 floor marking and aisles, BITO selective pallet racking (2.7 m bay,
1.1 m frame, 3 Euro pallets per level), ISO 10218-2 / ISO 13857 robot-cell guarding.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from scene_lib import OUT, PropLibrary, SceneBuilder, lint_overlaps, write_atomic

PI = math.pi
E, N, W_, S = 0.0, PI / 2, PI, -PI / 2

SID = "factory"
X0, X1, Y0, Y1 = -20.0, 20.0, -15.0, 15.0  # hall interior faces
WT = 0.25  # exterior wall thickness (outward of the interior face)
EAVE, RIDGE = 9.0, 10.2
PLINTH = 2.4
FRAMES = [-20.0, -12.0, -4.0, 4.0, 12.0, 20.0]  # portal frame lines (x)
GABLE_POSTS = [-5.0, 5.0]  # gable wind posts (y) on the east and west walls
COL_D = 0.4  # column depth into the hall

# zones
OFF_Y = -9.0  # office / QC front line
OFF_X1 = -4.0  # office block east end
WALK_Y = (-9.0, -7.8)  # pedestrian walkway
AISLE_Y = (-7.8, -4.8)  # main forklift aisle
LINE_Y = -2.4  # conveyor centre line
NAISLE_Y = (0.0, 3.0)  # north aisle
CELL_Y = (4.5, 10.5)
CELLS = [(-18.5, -12.5), (-10.5, -4.5)]
RACK_X0, RACK_BAYS, BAY_W = 1.0, 5, 2.7
DOORS_E = [(-14.0, -11.0, 4.0, "dock"), (-9.5, -6.5, 4.0, "dock"), (-4.2, -0.4, 4.5, "drive")]

WALLS: list[dict] = []


# =============================================================================================
# geometry helpers
# =============================================================================================

class G:
  """Thin wrapper over SceneBuilder with the three kinds of geometry this scene uses."""

  def __init__(self, b: SceneBuilder, props: PropLibrary):
    self.b = b
    self.props = props

  # visual only (group 2, no contacts)
  def v(self, pre, lo, hi, mat, yaw=0.0):
    if yaw:
      c = [(a + b_) / 2 for a, b_ in zip(lo, hi)]
      h = [(b_ - a) / 2 for a, b_ in zip(lo, hi)]
      self.b.box(pre, c, h, mat, yaw=yaw, group=2, collide=False)
    else:
      self.b.box_minmax(pre, lo, hi, mat, group=2, collide=False)

  def vc(self, pre, c, h, mat, yaw=0.0, euler=None):
    self.b.box(pre, c, h, mat, yaw=yaw, group=2, collide=False, euler=euler)

  # solid: visible and colliding (group 0)
  def s(self, pre, lo, hi, mat, wall=True):
    self.b.box_minmax(pre, lo, hi, mat)
    if wall:
      WALLS.append(dict(name=f"{pre}@{(lo[0] + hi[0]) / 2:.1f},{(lo[1] + hi[1]) / 2:.1f}", floor="f1",
                        cx=(lo[0] + hi[0]) / 2, cy=(lo[1] + hi[1]) / 2, hx=(hi[0] - lo[0]) / 2, hy=(hi[1] - lo[1]) / 2,
                        yaw=0.0, z0=lo[2], z1=hi[2]))

  # invisible collider (group 1)
  def c(self, lo, hi, yaw=0.0, pre="col"):
    if yaw:
      c = [(a + b_) / 2 for a, b_ in zip(lo, hi)]
      h = [(b_ - a) / 2 for a, b_ in zip(lo, hi)]
      self.b.box(pre, c, h, "collider", yaw=yaw, group=1)
    else:
      self.b.box_minmax(pre, lo, hi, "collider", group=1)

  def ft(self, pre, p0, p1, r, mat, kind="cylinder"):
    """Visual cylinder/capsule between two points (MJCF fromto)."""
    self.b._n += 1
    f = " ".join(f"{v:.3f}" for v in (*p0, *p1))
    self.b.geoms.append(f'    <geom name="{pre}_{self.b._n}" type="{kind}" fromto="{f}" size="{r:.3f}" material="{mat}" '
                        f'group="2" contype="0" conaffinity="0"/>')

  def cylz(self, pre, x, y, z0, z1, r, mat):
    self.ft(pre, (x, y, z0), (x, y, z1), r, mat)

  def fp(self, name, lo, hi, group=None):
    """Register a primitive object's footprint for the overlap lint."""
    self.props.footprints.append(dict(name=name, floor="f1", cx=(lo[0] + hi[0]) / 2, cy=(lo[1] + hi[1]) / 2,
                                      hx=(hi[0] - lo[0]) / 2, hy=(hi[1] - lo[1]) / 2, yaw=0.0, z0=lo[2], z1=hi[2], group=group))


def frame_local(x, y, face):
  """Local frame: `along` = facing direction, `across` = left of it. Returns at(along, across)."""
  c, s = math.cos(face), math.sin(face)

  def at(a, d=0.0):
    return x + c * a - s * d, y + s * a + c * d

  return at


# =============================================================================================
# building shell
# =============================================================================================

def wall_piece(g: G, axis, a0, a1, t0, t1, z0, z1, wall=True):
  """Exterior wall chunk: precast concrete plinth below PLINTH, metal cladding above."""
  if a1 - a0 < 1e-3 or z1 - z0 < 1e-3:
    return
  def box(za, zb, mat):
    if zb - za < 1e-3:
      return
    lo = (a0, t0, za) if axis == "x" else (t0, a0, za)
    hi = (a1, t1, zb) if axis == "x" else (t1, a1, zb)
    g.s("wall", lo, hi, mat, wall=wall)
  box(z0, min(z1, PLINTH), "wall_paint_plinth")
  box(max(z0, PLINTH), z1, "wall_paint_clad")


def ext_wall(g: G, axis, c, a0, a1, out, ops):
  """Exterior wall on line c (axis 'x': along x at y=c), interior face at c, outside toward `out`.
  ops: (s0, s1, z0, z1, kind) openings, kind = window | door (door = filled with a shutter elsewhere)."""
  t0, t1 = sorted((c, c + out * WT))
  pos = a0
  for s0, s1, z0, z1, kind in sorted(ops):
    wall_piece(g, axis, pos, s0, t0, t1, 0, EAVE)
    wall_piece(g, axis, s0, s1, t0, t1, z1, EAVE, wall=False)
    if z0 > 0:  # up to the underside of the 3 cm window sill
      wall_piece(g, axis, s0, s1, t0, t1, 0, z0 - 0.03 if kind == "window" else z0)
    if kind == "window":
      window(g, axis, c + out * WT / 2, s0, s1, z0, z1, depth=WT, mull=3.0 if z0 > 3 else 1.3)
    pos = s1
  wall_piece(g, axis, pos, a1, t0, t1, 0, EAVE)


def window(g: G, axis, c, s0, s1, z0, z1, depth=0.1, mull=1.5, mat="glass_window", frame="painted_metal_dark"):
  """Glazing on wall line c with a dark aluminium frame and mullions every ~mull m."""
  def bx(a0, a1, t0, t1, za, zb, m):
    lo = (a0, t0, za) if axis == "x" else (t0, a0, za)
    hi = (a1, t1, zb) if axis == "x" else (t1, a1, zb)
    g.v("win", lo, hi, m)
  bx(s0, s1, c - 0.01, c + 0.01, z0, z1, mat)
  f = 0.04
  bx(s0, s1, c - depth / 2 - 0.01, c + depth / 2 + 0.01, z0 - 0.03, z0, frame)  # sill
  bx(s0, s1, c - 0.03, c + 0.03, z1 - f, z1, frame)
  n = max(1, round((s1 - s0) / mull))
  for i in range(n + 1):
    a = s0 + (s1 - s0) * i / n
    bx(max(s0, a - f / 2), min(s1, a + f / 2), c - 0.03, c + 0.03, z0, z1, frame)


def shell(g: G):
  # ribbon glazing (high level) in every bay of the long walls; office windows low on the south wall
  hi_win = []
  for xa, xb in zip(FRAMES, FRAMES[1:]):
    hi_win.append((xa + 0.9, xb - 0.9, 6.2, 7.6, "window"))
  south = [w for w in hi_win]
  for s0, s1 in ((-19.0, -16.4), (-15.6, -13.0), (-11.2, -8.8), (-7.4, -5.0)):
    south.append((s0, s1, 0.9, 2.2, "window"))
  ext_wall(g, "x", Y0, X0 - WT, X1 + WT, -1, south)
  ext_wall(g, "x", Y1, X0 - WT, X1 + WT, +1, hi_win)
  # west gable: high glazing between the posts
  ext_wall(g, "y", X0, Y0, Y1, -1, [(-13.0, -6.5, 6.2, 7.6, "window"), (-3.5, 3.5, 6.2, 7.6, "window"), (6.5, 13.0, 6.2, 7.6, "window")])
  # east gable: loading doors (closed roller shutters) + high glazing
  ops = [(a, b_, 0.0, h, "door") for a, b_, h, _ in DOORS_E]
  ops += [(6.5, 13.0, 6.2, 7.6, "window"), (0.8, 3.5, 6.2, 7.6, "window")]
  ext_wall(g, "y", X1, Y0, Y1, +1, ops)
  for a, b_, h, kind in DOORS_E:
    roller_shutter(g, a, b_, h, kind)

  # gable tops (triangle under the roof, eye view only)
  ang = math.atan2(RIDGE - EAVE, Y1)
  for x in (X0 - WT / 2, X1 + WT / 2):
    for sgn in (-1, 1):
      yc = sgn * Y1 / 2
      zt = EAVE + (RIDGE - EAVE) * 0.5  # slope height at the middle of this half
      g.vc("gable", (x, yc, zt + 0.35 - 0.8), (WT / 2 - 0.005, Y1 / 2 / math.cos(ang) + 0.1, 0.8), "wall_paint_clad", euler=(-sgn * ang, 0, 0))

  # columns: I-sections on the frame lines along both long walls, gable posts on the end walls
  for x in FRAMES:
    for side in (-1, 1):
      yw = side * Y1
      yi = yw - side * COL_D
      xa, xb = max(X0, x - 0.2), min(X1, x + 0.2)
      lo, hi = (xa, min(yw, yi), 0), (xb, max(yw, yi), EAVE)
      g.c(lo, hi, pre="col")
      WALLS.append(dict(name=f"column@{x:.0f},{yw:.0f}", floor="f1", cx=(xa + xb) / 2, cy=(yw + yi) / 2, hx=(xb - xa) / 2,
                        hy=COL_D / 2, yaw=0.0, z0=0, z1=EAVE))
      for fx in (xa, xb - 0.025):  # flanges
        g.v("col", (fx, min(yw, yi), 0), (fx + 0.025, max(yw, yi), EAVE + 0.3), "painted_metal_steel")
      g.v("col", (xa + 0.025, min(yw, yi) + 0.03, 0), (xb - 0.025, max(yw, yi) - 0.03, EAVE + 0.3), "painted_metal_steel_web")
      g.v("col", (xa - 0.08, min(yw, yi) - 0.02, 0), (xb + 0.08, max(yw, yi) + 0.02, 0.03), "painted_metal_dark")  # base plate
  for y in GABLE_POSTS:
    for side in (-1, 1):
      xw = side * X1
      xi = xw - side * 0.3
      lo, hi = (min(xw, xi), y - 0.15, 0), (max(xw, xi), y + 0.15, EAVE + 0.6)
      g.c(lo, hi, pre="col")
      WALLS.append(dict(name=f"post@{xw:.0f},{y:.0f}", floor="f1", cx=(xw + xi) / 2, cy=y, hx=0.15, hy=0.15, yaw=0.0, z0=0, z1=EAVE))
      g.v("col", lo, hi, "painted_metal_steel")


def roller_shutter(g: G, a, b_, h, kind):
  """Closed roller shutter in the east wall opening y [a, b_], with box housing, guides, bollards
  and (docks) a dock leveller plate and bumpers."""
  x = X1
  g.s("shutter", (x + 0.06, a, 0), (x + 0.12, b_, h), "painted_metal_shutter", wall=False)
  for z in [0.25 + 0.3 * i for i in range(int((h - 0.3) / 0.3))]:  # slat grooves
    g.v("shutter", (x + 0.05, a, z), (x + 0.06, b_, z + 0.025), "painted_metal_shutter_dark")
  g.v("shutter", (x + 0.03, a, 0.0), (x + 0.06, b_, 0.12), "painted_metal_dark")  # bottom rail
  g.v("shutter", (x - 0.35, a - 0.15, h), (x + 0.02, b_ + 0.15, h + 0.6), "painted_metal_shutter")  # roll housing
  for y in (a - 0.12, b_):
    g.v("shutter", (x - 0.1, y, 0), (x, y + 0.12, h), "painted_metal_dark")  # guide rails (in front of the wall)
  # yellow bollards inside, either side of the opening
  for y in (a - 0.45, b_ + 0.45):
    g.cylz("bollard", x - 0.45, y, 0, 1.1, 0.09, "painted_metal_yellow")
    for z in (0.75, 0.95):
      g.cylz("bollard", x - 0.45, y, z, z + 0.07, 0.092, "painted_metal_black")
    g.c((x - 0.55, y - 0.1, 0), (x - 0.35, y + 0.1, 1.1), pre="bollard")
  # vision panes in the curtain
  n = max(3, round((b_ - a) / 0.75))
  for i in range(n):
    ya_ = a + (b_ - a) * (i + 0.2) / n
    yb_ = a + (b_ - a) * (i + 0.8) / n
    g.v("shutter", (x + 0.045, ya_, 1.55), (x + 0.057, yb_, 1.75), "glass_vision")  # clear of the curtain face
  # door number panel above the roll housing (7-segment digit, read from inside the hall)
  door_number(g, x, (a + b_) / 2, h + 0.85, DOORS_E.index(next(d for d in DOORS_E if d[0] == a)) + 1)
  if kind == "dock":
    g.v("leveller", (x - 2.6, a + 0.2, 0.004), (x, b_ - 0.2, 0.012), "painted_metal_leveler")
    g.v("leveller", (x - 2.6, a + 0.2, 0.012), (x - 2.5, b_ - 0.2, 0.014), "painted_metal_yellow")
    for y in (a + 0.25, b_ - 0.5):  # dock bumpers on the wall outside? (inside: wheel guides)
      g.v("leveller", (x - 2.4, y, 0.012), (x - 0.2, y + 0.25, 0.022), "painted_metal_yellow")
    # dock control box beside the door
    g.v("dockctl", (x - 0.14, b_ + 0.75, 1.2), (x, b_ + 1.05, 1.6), "painted_metal_grey")
    g.v("dockctl", (x - 0.145, b_ + 0.85, 1.42), (x - 0.14, b_ + 0.9, 1.47), "light_green")
    g.v("dockctl", (x - 0.145, b_ + 0.93, 1.42), (x - 0.14, b_ + 0.98, 1.47), "light_red")


def plane_down(g: G, pre, c, half, mat, tilt=0.0):
  """Visual plane facing down (normal -z, then tilted about x by `tilt`). three.js draws planes
  single-sided, so it is a solid ceiling from inside the hall and invisible from the map / high
  orbit camera above: no cut-away needed."""
  g.b._n += 1
  g.b.geoms.append(f'    <geom name="{pre}_{g.b._n}" type="plane" pos="{c[0]:.3f} {c[1]:.3f} {c[2]:.3f}" '
                   f'size="{half[0]:.3f} {half[1]:.3f} 0.5" euler="{PI + tilt:.4f} 0 0" material="{mat}" '
                   f'group="2" contype="0" conaffinity="0"/>')


def shell_finish(g: G):
  """Interior finish of the exterior walls: dark skirting, a flashing line on the plinth top,
  horizontal sandwich-panel joints every 1 m in the cladding, wall caps up to the roof liner."""
  doors = [(a, b_, h) for a, b_, h, _ in DOORS_E]

  def run(side, z0, z1, proud, mat, skip_doors=False):
    # side: S, N, W, E. Pieces along the interior face, split around the east doors if asked
    if side in ("S", "N"):
      y = Y0 if side == "S" else Y1
      lo_t, hi_t = (y, y + proud) if side == "S" else (y - proud, y)
      g.v("wfin", (X0, lo_t, z0), (X1, hi_t, z1), mat)
      return
    x = X0 if side == "W" else X1
    lo_t, hi_t = (x, x + proud) if side == "W" else (x - proud, x)
    segs = [(Y0, Y1)]
    if skip_doors:
      segs, pos = [], Y0
      for a, b_, h in sorted(doors):
        if z0 < h:
          segs.append((pos, a - 0.15))
          pos = b_ + 0.15
      segs.append((pos, Y1))
    for a, b_ in segs:
      if b_ - a > 0.01:
        g.v("wfin", (lo_t, a, z0), (hi_t, b_, z1), mat)

  for side in ("S", "N", "W", "E"):
    run(side, 0.0, 0.1, 0.025, "wall_paint_skirt", skip_doors=True)
    run(side, PLINTH - 0.02, PLINTH + 0.03, 0.012, "wall_paint_skirt", skip_doors=True)
    for z in (3.4, 4.4, 5.4, 8.4):
      run(side, z - 0.012, z + 0.012, 0.006, "wall_paint_joint", skip_doors=True)
  # long-wall caps up to the roof liner (the liner meets the outer wall face at ~9.25 m)
  for y0, y1 in ((Y0 - WT, Y0), (Y1, Y1 + WT)):
    g.v("wcap", (X0 - WT, y0, EAVE), (X1 + WT, y1, EAVE + 0.35), "wall_paint_clad")


SEGS = {1: "bc", 2: "abged", 3: "abgcd", 4: "fgbc", 5: "afgcd", 6: "afgedc"}


def door_number(g: G, x, yc, z0, num):
  """Dark-blue sign with a white 7-segment digit on the east wall's inside face (viewer looks +x,
  so the viewer's right is -y)."""
  W, H, T = 0.45, 0.75, 0.08
  g.v("sign", (x - 0.03, yc - 0.45, z0), (x, yc + 0.45, z0 + 1.0), "painted_metal_sign")
  zc = z0 + 0.5
  xs = x - 0.04
  seg = {
    "a": ((yc - W / 2, zc + H / 2 - T), (yc + W / 2, zc + H / 2)),
    "d": ((yc - W / 2, zc - H / 2), (yc + W / 2, zc - H / 2 + T)),
    "g": ((yc - W / 2, zc - T / 2), (yc + W / 2, zc + T / 2)),
    "b": ((yc - W / 2, zc), (yc - W / 2 + T, zc + H / 2)),
    "c": ((yc - W / 2, zc - H / 2), (yc - W / 2 + T, zc)),
    "f": ((yc + W / 2 - T, zc), (yc + W / 2, zc + H / 2)),
    "e": ((yc + W / 2 - T, zc - H / 2), (yc + W / 2, zc)),
  }
  for k in SEGS[num]:
    (y0, za), (y1, zb) = seg[k]
    g.v("sign", (xs, y0, za), (x - 0.03, y1, zb), "painted_metal_white")


def column_guard(g: G, x, y0, y1):
  """1.2 m yellow/black impact guard wrapped round a column foot."""
  g.v("cguard", (x - 0.26, y0, 0), (x + 0.26, y1, 1.2), "painted_metal_yellow")
  for z in (0.3, 0.75):
    g.v("cguard", (x - 0.262, y0 - 0.002, z), (x + 0.262, y1 + 0.002, z + 0.18), "painted_metal_black")


def roof(g: G):
  """Trusses, purlins, roof liner with rooflights, high-bay lamps, services.
  Nothing here is cut away: the liner and rooflights are downward-facing planes (see plane_down),
  so the steelwork and lamps stay visible from every camera while the map still looks in."""
  pitch = math.atan2(RIDGE - EAVE, Y1)
  yi = Y1 - COL_D  # truss bearing
  def z_top(y):
    return EAVE + (RIDGE - EAVE) * (1 - abs(y) / Y1)
  bot = EAVE - 0.6
  for x in FRAMES:
    xx = min(max(x, X0 + 0.2), X1 - 0.2)
    for sgn in (-1, 1):  # top chords
      y_mid = sgn * yi / 2
      L = yi / math.cos(pitch)
      g.vc("truss", (xx, y_mid, (z_top(yi) + z_top(0)) / 2 + 0.05), (0.08, L / 2, 0.1), "painted_metal_truss", euler=(-sgn * pitch, 0, 0))
    if abs(x) > 19:  # end frames: rafters only (the gable wall carries the rest)
      continue
    g.vc("truss", (xx, 0, bot), (0.07, yi, 0.07), "painted_metal_truss")  # bottom chord
    n = 8
    pts = [(-yi + 2 * yi * i / n) for i in range(n + 1)]
    for i, y in enumerate(pts):
      g.ft("truss", (xx, y, bot), (xx, y, z_top(y) - 0.02), 0.035, "painted_metal_truss")
      if i < n:
        y2 = pts[i + 1]
        if (i < n / 2) == (i % 2 == 0):
          g.ft("truss", (xx, y, bot), (xx, y2, z_top(y2) - 0.02), 0.03, "painted_metal_truss")
        else:
          g.ft("truss", (xx, y, z_top(y) - 0.02), (xx, y2, bot), 0.03, "painted_metal_truss")
  # purlins
  for k in range(9):
    for sgn in (-1, 1):
      y = sgn * (0.4 + k * 1.75)
      z = z_top(y) + 0.14
      g.v("purlin", (X0, y - 0.035, z - 0.1), (X1, y + 0.035, z + 0.1), "painted_metal_truss")
  # roof liner (one plane per slope, out to the outer wall face) + a rooflight strip per bay
  for sgn in (-1, 1):
    half_run = (Y1 + WT) / 2
    yc = sgn * half_run
    plane_down(g, "ceil", (0.0, yc, z_top(half_run) + 0.26), ((X1 - X0) / 2 + WT, half_run / math.cos(pitch)), "wall_paint_liner",
               tilt=-sgn * pitch)
    for xa, xb in zip(FRAMES, FRAMES[1:]):
      xm = (xa + xb) / 2
      plane_down(g, "ceil_sky", (xm, sgn * 7.5, z_top(7.5) + 0.25), (1.0, 6.5 / math.cos(pitch)), "light_skylight", tilt=-sgn * pitch)
  # high-bay LED lamps on drop rods, 4 rows, 5 bays
  for xa, xb in zip(FRAMES, FRAMES[1:]):
    xm = (xa + xb) / 2
    for y in (-6.4, -1.2, 4.0, 9.5):
      z = 7.95
      g.ft("lamp", (xm, y, z + 0.25), (xm, y, z_top(y) + 0.04), 0.008, "metal_dark")  # drop rod
      g.ft("lamp", (xm, y, z), (xm, y, z + 0.25), 0.25, "painted_metal_dark")
      g.ft("lamp", (xm, y, z - 0.02), (xm, y, z), 0.22, "light_highbay")
  # services: spiral supply duct along the hall, sprinkler mains
  g.ft("duct", (X0 + 0.4, 2.0, 7.9), (X1 - 0.4, 2.0, 7.9), 0.38, "brushed_metal_duct")
  for x in range(-16, 17, 4):
    g.ft("duct", (x, 2.0, 7.55), (x, 2.0, 7.2), 0.2, "brushed_metal_duct")
  for y in (-8.0, 6.0, 12.0):
    g.ft("sprk", (X0 + 0.3, y, 8.2), (X1 - 0.3, y, 8.2), 0.05, "painted_metal_red")
  # cable tray over the assembly line with drops to the stations
  g.v("tray", (-16.0, LINE_Y - 0.25, 3.3), (7.0, LINE_Y + 0.25, 3.38), "painted_metal_grey")


# =============================================================================================
# floor finishes and markings
# =============================================================================================

def floor(g: G):
  g.v("floor", (X0, Y0, 0), (X1, Y1, 0.004), "epoxy_floor")
  # offices
  g.v("floor_off", (X0, Y0, 0.004), (-8.0, OFF_Y, 0.008), "carpet_office")
  g.v("floor_off", (-8.0, Y0, 0.004), (OFF_X1, OFF_Y, 0.008), "vinyl_break")
  # Paint layers, each top a whole millimetre apart (the MJCF keeps 3 decimals) so crossing
  # markings never share a plane (coplanar tops z-fight / flicker): fills (walkway, zebras, hatch
  # base) top at 6 mm, lines at 8 mm, hatch borders at 10 mm, hatch stripes / chevrons at 11 mm.
  z = (0.004, 0.006)
  ZL, ZH = 0.008, 0.010

  def line(x0, y0, x1, y1, w=0.12, mat="epoxy_yellow", top=ZL):
    if abs(x1 - x0) > abs(y1 - y0):
      g.v("mark", (min(x0, x1), y0 - w / 2, z[0]), (max(x0, x1), y0 + w / 2, top), mat)
    else:
      g.v("mark", (x0 - w / 2, min(y0, y1), z[0]), (x0 + w / 2, max(y0, y1), top), mat)

  def outline(x0, y0, x1, y1, w=0.12, mat="epoxy_yellow", top=ZL):
    line(x0, y0, x1, y0, w, mat, top)
    line(x0, y1, x1, y1, w, mat, top)
    line(x0, y0, x0, y1, w, mat, top)
    line(x1, y0, x1, y1, w, mat, top)

  def hatch(x0, y0, x1, y1, step=0.4, w=0.12, base="epoxy_yellow"):
    g.v("hatch", (x0, y0, z[0]), (x1, y1, z[1]), base)
    # 45 deg black stripes clipped to the rectangle (line x - y = k)
    k0, k1 = x0 - y1, x1 - y0
    k = k0 + step / 2
    while k < k1:
      # intersection of x - y = k with the rectangle
      pts = []
      for yy in (y0, y1):
        xx = k + yy
        if x0 <= xx <= x1:
          pts.append((xx, yy))
      for xx in (x0, x1):
        yy = xx - k
        if y0 < yy < y1:
          pts.append((xx, yy))
      if len(pts) >= 2:
        (ax, ay), (bx, by) = pts[0], pts[1]
        L = math.hypot(bx - ax, by - ay)
        if L > w:
          g.vc("hatch", ((ax + bx) / 2, (ay + by) / 2, 0.009), (L / 2 - w * 0.5, w / 2, 0.002), "epoxy_black", yaw=PI / 4)
      k += step
    outline(x0, y0, x1, y1, 0.06, "epoxy_black", top=ZH)

  # pedestrian walkway along the office / QC front, with yellow edges and a zebra at the line gap
  g.v("walk", (X0, WALK_Y[0], z[0]), (13.0, WALK_Y[1], z[1]), "epoxy_green")
  line(X0, WALK_Y[1], 13.0, WALK_Y[1], 0.1)
  # main aisle edge (north side) and north aisle edges
  line(X0 + 0.5, AISLE_Y[1], -17.6, AISLE_Y[1])
  line(-17.6, AISLE_Y[1] + 0.2, 13.0, AISLE_Y[1] + 0.2)
  line(X0 + 0.5, NAISLE_Y[0], 16.0, NAISLE_Y[0])
  line(-19.4, NAISLE_Y[1], -3.2, NAISLE_Y[1])
  # assembly line zone and the green crossing through its gap
  outline(-17.4, -4.4, 7.8, -0.4)
  for i in range(8):
    y = -4.3 + i * 0.5
    g.v("zebra", (-4.95, y, z[0]), (-3.65, y + 0.25, z[1]), "epoxy_green")
  # packing zone
  outline(8.2, -4.4, 12.8, -0.4)
  # loading bay: staging lanes and hatched dock aprons
  for a, b_, h, kind in DOORS_E:
    if kind == "dock":
      hatch(X1 - 3.4, a, X1 - 2.62, b_)
    else:
      hatch(X1 - 1.4, a, X1 - 0.6, b_)
  for ya, yb in ((-14.2, -10.8), (-9.7, -6.3)):
    for k in range(3):
      outline(13.3 + k * 1.1, ya + 0.2, 13.3 + k * 1.1 + 0.95, yb - 0.2, 0.06, "epoxy_white")
  # forklift parking + charging bay
  outline(9.0, -14.55, 12.6, -11.6)
  hatch(12.6, -14.55, 13.2, -11.6)
  # QC area (green), quarantine bay (red)
  outline(-2.8, -14.55, 8.6, -9.2, 0.1, "epoxy_green_line")
  outline(-2.4, -11.6, -0.2, -9.6, 0.1, "epoxy_red")
  # robot cell door aprons and electrical panel keep-clear zones
  for xa, xb in CELLS:
    hatch(xa + 0.3, CELL_Y[0] - 1.0, xa + 1.6, CELL_Y[0] - 0.05)
  hatch(-3.0, 14.0, -1.4, 14.55)  # main distribution board on the north wall
  # rack aisles: rack fronts
  rx1 = RACK_X0 + RACK_BAYS * BAY_W
  for y in (5.15, 8.25, 10.45, 13.35):
    line(RACK_X0, y, rx1, y, 0.08)
  outline(-19.4, 11.0, -12.9, 14.5, 0.08, "epoxy_white")  # maintenance bay
  outline(15.0, 10.6, 19.85, 14.5, 0.08, "epoxy_white")  # recycling corner
  # walkway direction chevrons (white), alternating east / west
  yw = (WALK_Y[0] + WALK_Y[1]) / 2
  for i, xc in enumerate(range(-16, 13, 6)):
    d = 1 if i % 2 == 0 else -1
    for sy in (-1, 1):
      g.vc("chev", (xc - d * 0.14, yw + sy * 0.14, 0.009), (0.2, 0.04, 0.002), "epoxy_white", yaw=-sy * d * PI / 4)
  # zebra crossings over the main (forklift) aisle, lined up with the line-gap crossing and packing
  for xa, xb in ((-4.95, -3.65), (9.35, 10.65)):
    for i in range(6):
      y = AISLE_Y[0] + 0.15 + i * 0.5
      g.v("zebra", (xa, y, z[0]), (xb, y + 0.25, z[1]), "epoxy_white")
  # AGV charging bay and finished-goods staging grid
  outline(-2.7, 10.9, -0.9, 12.1, 0.08, "epoxy_white")
  hatch(-2.7, 10.57, -0.9, 10.83, step=0.3, w=0.08)  # its border ends at the bay outline's outer edge
  for j, yc in enumerate((4.3, 5.7)):
    for k, xc in enumerate((16.0, 17.3, 18.6)):
      outline(xc - 0.65, yc - 0.48, xc + 0.65, yc + 0.48, 0.06, "epoxy_white")
  outline(17.95, 6.95, 19.25, 7.85, 0.06, "epoxy_white")
  # kanban supermarket footprint
  outline(-4.45, 4.75, -3.15, 10.25, 0.08)


# =============================================================================================
# office block
# =============================================================================================

def partition(g: G, axis, c, a0, a1, ops=(), h=3.0, t=0.06, face=0):
  """Office partition (plasterboard) along `axis` at c from a0 to a1. ops: (s0, s1, kind) with kind
  door (1.0 m, 2.1 m head) or window (sill 1.0, head 2.1)."""
  def bx(s0, s1, z0, z1, wall=True):
    if s1 - s0 < 1e-3 or z1 - z0 < 1e-3:
      return
    lo = (s0, c - t, z0) if axis == "x" else (c - t, s0, z0)
    hi = (s1, c + t, z1) if axis == "x" else (c + t, s1, z1)
    g.s("f1_wall", lo, hi, "office_wall", wall=wall)
    if face and z0 == 0:  # dark base band on the hall face
      flo = (s0, c + face * t, 0.0) if axis == "x" else (c + face * t, s0, 0.0)
      fhi = (s1, c + face * (t + 0.008), 0.3) if axis == "x" else (c + face * (t + 0.008), s1, 0.3)
      g.v("band", [min(p, q) for p, q in zip(flo, fhi)], [max(p, q) for p, q in zip(flo, fhi)], "trim_dark")
  if face:  # accent stripe (brand colour) along the whole hall face
    flo = (a0, c + face * t, 2.5) if axis == "x" else (c + face * t, a0, 2.5)
    fhi = (a1, c + face * (t + 0.008), 2.66) if axis == "x" else (c + face * (t + 0.008), a1, 2.66)
    g.v("band", [min(p, q) for p, q in zip(flo, fhi)], [max(p, q) for p, q in zip(flo, fhi)], "trim_accent")
  pos = a0
  for s0, s1, kind in sorted(ops):
    bx(pos, s0, 0, h)
    if kind == "door":
      bx(s0, s1, 2.1, h, wall=False)
      # frame
      for a in (s0, s1 - 0.04):
        lo = (a, c - t - 0.01, 0) if axis == "x" else (c - t - 0.01, a, 0)
        hi = (a + 0.04, c + t + 0.01, 2.1) if axis == "x" else (c + t + 0.01, a + 0.04, 2.1)
        g.v("dframe", lo, hi, "trim_dark")
    else:
      bx(s0, s1, 0, 0.97)  # the window sill (0.97 .. 1.0) caps it
      bx(s0, s1, 2.1, h, wall=False)
      window(g, axis, c, s0, s1, 1.0, 2.1, depth=2 * t, mull=1.2, mat="glass_office")
    pos = s1
  bx(pos, a1, 0, h)
  # skirting
  lo = (a0, c - t - 0.01, 0.0) if axis == "x" else (c - t - 0.01, a0, 0.0)
  hi = (a1 + 0.01, c + t + 0.01, 0.08) if axis == "x" else (c + t + 0.01, a1 + 0.01, 0.08)
  g.v("skirt", lo, hi, "trim_dark")


def door_leaf(g: G, axis, c, s0, hinge_side, swing):
  """Open door leaf (0.92 m) at hinge position s0 on the wall line, swung 90 deg toward `swing`."""
  if axis == "x":
    lo, hi = (s0 - 0.02, c + swing * 0.07, 0), (s0 + 0.02, c + swing * 0.99, 2.06)
  else:
    lo, hi = (c + swing * 0.07, s0 - 0.02, 0), (c + swing * 0.99, s0 + 0.02, 2.06)
  lo, hi = [min(a, b_) for a, b_ in zip(lo, hi)], [max(a, b_) for a, b_ in zip(lo, hi)]
  g.b.box_minmax("f1_door", lo, hi, "light_oak_door")


def desk(g: G, x, y, face, w=1.6, d=0.8, label="desk", chair=True, monitor=True):
  at = frame_local(x, y, face)
  yaw = face
  g.vc("desk", (*at(0), 0.725), (d / 2, w / 2, 0.015), "light_oak_desk", yaw=yaw)
  for sd in (-1, 1):  # sled legs
    g.vc("desk", (*at(0, sd * (w / 2 - 0.04)), 0.36), (d / 2 - 0.05, 0.02, 0.35), "painted_metal_white", yaw=yaw)
  g.vc("desk", (*at(-d / 2 + 0.05), 0.55), (0.012, w / 2 - 0.06, 0.15), "light_oak_desk", yaw=yaw)  # modesty panel
  g.b.box("col", (*at(0), 0.37), (d / 2, w / 2, 0.37), "collider", yaw=yaw, group=1)
  hx, hy = (d / 2, w / 2) if abs(math.sin(face)) < 0.5 else (w / 2, d / 2)
  g.fp(label, (x - hx, y - hy, 0), (x + hx, y + hy, 0.75))
  if monitor:
    # the chair is at +along: panel 0.185..0.215, screen on its chair side, neck behind it
    g.vc("monitor", (*at(-d / 2 + 0.2), 1.05), (0.015, 0.3, 0.19), "metal_dark", yaw=yaw)
    g.vc("monitor", (*at(-d / 2 + 0.218), 1.05), (0.002, 0.28, 0.17), "light_screen", yaw=yaw)
    g.vc("monitor", (*at(-d / 2 + 0.155), 0.8), (0.03, 0.02, 0.07), "metal_dark", yaw=yaw)
    g.vc("monitor", (*at(-d / 2 + 0.19), 0.745), (0.1, 0.12, 0.006), "metal_dark", yaw=yaw)
    g.vc("kbd", (*at(0.05), 0.745), (0.07, 0.22, 0.006), "metal_dark", yaw=yaw)
  if chair:
    office_chair(g, *at(d / 2 + 0.35), face + PI)


def office_chair(g: G, x, y, face, label=None):
  """Task chair: 5-star base, gas column, seat, backrest. `face` = direction the sitter faces."""
  at = frame_local(x, y, face)
  g.vc("chair", (x, y, 0.05), (0.3, 0.025, 0.02), "metal_dark", yaw=face + 0.4)
  g.vc("chair", (x, y, 0.05), (0.3, 0.025, 0.02), "metal_dark", yaw=face + 0.4 + PI / 2)
  g.cylz("chair", x, y, 0.06, 0.42, 0.03, "metal_dark")
  g.vc("chair", (x, y, 0.46), (0.24, 0.24, 0.04), "fabric_chair", yaw=face)
  g.vc("chair", (*at(-0.25), 0.78), (0.03, 0.22, 0.24), "fabric_chair", yaw=face)
  g.b.box("col", (x, y, 0.3), (0.28, 0.28, 0.3), "collider", yaw=face, group=1)


def offices(g: G, place):
  # front wall (faces the hall) with windows and three doors; internal walls; east return
  partition(g, "x", OFF_Y, X0, OFF_X1 + 0.06, ops=[
    (-19.2, -16.2, "window"), (-15.4, -14.4, "door"), (-13.6, -12.6, "window"),
    (-11.4, -10.4, "door"), (-9.6, -8.6, "window"),
    (-7.4, -6.4, "door"), (-5.6, -4.4, "window")], face=1)
  partition(g, "y", -12.0, Y0, OFF_Y)
  partition(g, "y", -8.0, Y0, OFF_Y)
  partition(g, "y", OFF_X1, Y0, OFF_Y, face=1)
  door_leaf(g, "x", OFF_Y, -15.36, 1, -1)
  door_leaf(g, "x", OFF_Y, -11.36, 1, -1)
  door_leaf(g, "x", OFF_Y, -7.36, 1, -1)
  # exit sign over each door (hall side)
  for xa in (-15.4, -11.4, -7.4):
    g.v("exit", (xa + 0.3, OFF_Y + 0.065, 2.25), (xa + 0.7, OFF_Y + 0.08, 2.42), "light_exit")
  # suspended ceiling + light panels: downward planes, so eye-level cameras see a finished room
  # while the follow / map cameras above look straight in
  cx0, cx1, cy0, cy1 = X0, OFF_X1 + 0.06, Y0, OFF_Y + 0.06
  plane_down(g, "ceil_off", ((cx0 + cx1) / 2, (cy0 + cy1) / 2, 3.0), ((cx1 - cx0) / 2, (cy1 - cy0) / 2), "office_ceiling")
  for x in (-18.0, -14.0, -10.0, -6.0):
    for y in (-13.4, -10.8):
      plane_down(g, "ceil_panel", (x, y, 2.995), (0.6, 0.3), "light_panel")
  # line the hall's exterior walls inside the offices (white plaster up to the ceiling), roller blinds
  wins = [(-19.0, -16.4), (-15.6, -13.0), (-11.2, -8.8), (-7.4, -5.0)]
  pos = X0
  for s0, s1 in wins:
    g.v("lining", (pos, Y0, 0.1), (s0, Y0 + 0.02, 3.0), "office_wall")
    g.v("lining", (s0, Y0, 0.1), (s1, Y0 + 0.02, 0.87), "office_wall")  # under the sill
    g.v("lining", (s0, Y0, 2.2), (s1, Y0 + 0.02, 3.0), "office_wall")
    g.v("blind", (s0 + 0.02, Y0 + 0.03, 1.72), (s1 - 0.02, Y0 + 0.04, 2.2), "fabric_blind")
    g.v("blind", (s0, Y0 + 0.02, 2.2), (s1, Y0 + 0.09, 2.28), "painted_metal_white")  # cassette
    pos = s1
  g.v("lining", (pos, Y0, 0.1), (OFF_X1, Y0 + 0.02, 3.0), "office_wall")
  g.v("lining", (X0, Y0, 0.1), (X0 + 0.02, OFF_Y, 3.0), "office_wall")
  # pin board in the open office (west face of the meeting-room wall)
  g.v("pinboard", (-12.06 - 0.02, -14.3, 1.0), (-12.06, -13.1, 1.85), "fabric_pinboard")
  g.v("pinboard", (-12.06 - 0.025, -14.33, 0.97), (-12.06, -13.07, 1.0), "light_oak_desk")

  # --- open office x [-20, -12]: 2 x 2 bench desks, storage, plants
  # two pairs of back-to-back desks (monitors meet in the middle, chairs outside)
  for (x, y, f) in ((-17.6, -12.3, S), (-17.6, -11.5, N), (-14.4, -12.3, S), (-14.4, -11.5, N)):
    desk(g, x, y, f, label="office desk")
  place(g.b, "drawer_cabinet", -19.6 + 0.25, -9.95 - 0.6, 0, E, "f1", label="office cabinet")
  place(g.b, "steel_frame_shelves_01", -12.06 - 0.06 - 0.25, -12.0, 0, W_, "f1", fit=("h", 1.8), label="office shelves")
  place(g.b, "potted_plant_02", -19.45, -14.15, 0, N, "f1", label="office plant")
  place(g.b, "potted_plant_02", -12.75, -9.75, 0, S, "f1", label="office plant 2")
  # wall screen (production KPIs) on the west wall
  g.v("screen", (X0 + 0.02, -12.9, 1.3), (X0 + 0.06, -11.3, 2.2), "metal_dark")
  g.v("screen", (X0 + 0.06, -12.85, 1.35), (X0 + 0.065, -11.35, 2.15), "light_screen")

  # --- meeting room x [-12, -8]: table for 6, wall screen
  tx, ty = -10.0, -12.4
  g.v("mtable", (tx - 0.5, ty - 1.1, 0.72), (tx + 0.5, ty + 1.1, 0.75), "light_oak_desk")
  g.v("mtable", (tx - 0.15, ty - 0.8, 0), (tx + 0.15, ty + 0.8, 0.72), "painted_metal_white")
  g.c((tx - 0.5, ty - 1.1, 0), (tx + 0.5, ty + 1.1, 0.75))
  g.fp("meeting table", (tx - 0.5, ty - 1.1, 0), (tx + 0.5, ty + 1.1, 0.75), group="meet")
  for dy in (-0.7, 0.0, 0.7):
    office_chair(g, tx - 0.85, ty + dy, E)
    office_chair(g, tx + 0.85, ty + dy, W_)
  wx = -12.0 + 0.06  # meeting-room face of the x = -12 partition
  g.v("screen", (wx, ty - 0.75, 1.1), (wx + 0.05, ty + 0.75, 1.95), "metal_dark")
  g.v("screen", (wx + 0.052, ty - 0.72, 1.13), (wx + 0.056, ty + 0.72, 1.92), "light_screen_dim")
  # whiteboard on the internal wall
  g.v("wb", (-8.06 - 0.02, -12.6, 0.95), (-8.06, -10.2, 2.0), "painted_metal_white")

  # --- break room x [-8, -4]: kitchenette along the east wall, two tables, fridge
  kx = OFF_X1 - 0.06
  g.s("kitchen", (kx - 0.62, -14.4, 0.1), (kx, -10.6, 0.88), "cabinet_kitchen", wall=False)
  g.v("kitchen", (kx - 0.58, -14.4, 0), (kx, -10.6, 0.1), "metal_dark")
  g.v("kitchen", (kx - 0.64, -14.4, 0.88), (kx, -10.6, 0.92), "brushed_metal_top")
  g.v("kitchen", (kx - 0.5, -12.9, 0.905), (kx - 0.12, -12.4, 0.922), "metal_dark")  # sink
  g.v("kitchen", (kx - 0.35, -11.7, 0.92), (kx - 0.05, -11.4, 1.3), "metal_dark")  # coffee machine
  g.v("kitchen", (kx - 0.36, -11.69, 1.1), (kx - 0.35, -11.41, 1.25), "light_screen_dim")
  g.v("kitchen", (kx - 0.35, -14.4, 1.45), (kx, -10.6, 2.15), "cabinet_kitchen")
  g.fp("kitchenette", (kx - 0.64, -14.4, 0), (kx, -10.6, 0.92))
  g.s("fridge", (kx - 0.7, -10.55, 0), (kx, -9.85, 1.85), "brushed_metal_fridge", wall=False)
  g.fp("fridge", (kx - 0.7, -10.55, 0), (kx, -9.85, 1.85))
  for ty in (-13.4, -11.6):
    tx = -6.6
    g.v("btable", (tx - 0.6, ty - 0.4, 0.72), (tx + 0.6, ty + 0.4, 0.75), "light_oak_desk")
    g.cylz("btable", tx, ty, 0.0, 0.72, 0.04, "painted_metal_white")
    g.v("btable", (tx - 0.3, ty - 0.3, 0), (tx + 0.3, ty + 0.3, 0.02), "painted_metal_white")
    g.c((tx - 0.6, ty - 0.4, 0), (tx + 0.6, ty + 0.4, 0.75))
    g.fp("break table", (tx - 0.6, ty - 0.4, 0), (tx + 0.6, ty + 0.4, 0.75), group=f"bt{ty}")
    for dx in (-0.35, 0.35):
      for sd in (-1, 1):
        cafe_chair(g, tx + dx, ty + sd * 0.62, -sd * N)
  place(g.b, "potted_plant_02", -7.58, -10.45, 0, S, "f1", label="break plant")  # clear of the door leaf


def cafe_chair(g: G, x, y, face):
  at = frame_local(x, y, face)
  g.vc("cchair", (x, y, 0.45), (0.21, 0.21, 0.02), "painted_metal_benchtop", yaw=face)
  g.vc("cchair", (*at(-0.2), 0.68), (0.015, 0.2, 0.2), "painted_metal_benchtop", yaw=face)
  for d in (-0.17, 0.17):
    g.vc("cchair", (*at(0, d), 0.22), (0.18, 0.012, 0.22), "metal_dark", yaw=face)
  g.b.box("col", (x, y, 0.25), (0.22, 0.22, 0.25), "collider", yaw=face, group=1)


# =============================================================================================
# assembly line
# =============================================================================================

def conveyor(g: G, x0, x1, y, label):
  zt = 0.85
  hw = 0.35
  g.v("conv", (x0, y - hw, zt - 0.12), (x1, y - hw + 0.05, zt + 0.04), "brushed_metal_frame")
  g.v("conv", (x0, y + hw - 0.05, zt - 0.12), (x1, y + hw, zt + 0.04), "brushed_metal_frame")
  g.v("conv", (x0 + 0.05, y - hw + 0.05, zt - 0.03), (x1 - 0.05, y + hw - 0.05, zt), "belt_rubber")
  g.ft("conv", (x0 + 0.06, y - hw + 0.05, zt - 0.05), (x0 + 0.06, y + hw - 0.05, zt - 0.05), 0.055, "brushed_metal_frame")
  g.ft("conv", (x1 - 0.06, y - hw + 0.05, zt - 0.05), (x1 - 0.06, y + hw - 0.05, zt - 0.05), 0.055, "brushed_metal_frame")
  n = max(2, int((x1 - x0) / 1.8) + 1)
  for i in range(n):
    x = x0 + 0.15 + (x1 - x0 - 0.3) * i / (n - 1)
    g.v("conv", (x - 0.03, y - hw + 0.02, 0), (x + 0.03, y + hw - 0.02, zt - 0.12), "brushed_metal_frame")
    g.v("conv", (x - 0.1, y - hw, 0), (x + 0.1, y + hw, 0.015), "metal_dark")
  # products on the belt, progressing along the line: bare base plate -> assembled housing -> boxed
  x = x0 + 0.6
  while x < x1 - 0.4:
    t = (x + 16.0) / 23.0  # 0 at the line start (x -16), 1 at the packing table (x 7)
    if t < 0.4:
      g.v("product", (x - 0.18, y - 0.14, zt), (x + 0.18, y + 0.14, zt + 0.03), "painted_metal_product")
      g.v("product", (x - 0.06, y - 0.06, zt + 0.03), (x + 0.06, y + 0.06, zt + 0.06), "painted_metal_pcb")
    elif t < 0.8:
      g.v("product", (x - 0.18, y - 0.14, zt), (x + 0.18, y + 0.14, zt + 0.16), "painted_metal_product")
      g.v("product", (x - 0.1, y - 0.145, zt + 0.06), (x + 0.1, y - 0.135, zt + 0.12), "metal_dark")
    else:
      g.v("product", (x - 0.21, y - 0.16, zt), (x + 0.21, y + 0.16, zt + 0.2), "carton")
      g.v("product", (x - 0.21, y - 0.03, zt + 0.2), (x + 0.21, y + 0.03, zt + 0.203), "carton_tape")
    x += 1.5
  g.c((x0, y - hw, 0), (x1, y + hw, zt + 0.05))
  g.fp(label, (x0, y - hw, 0), (x1, y + hw, zt + 0.2))


def workstation(g: G, place, x, side, idx, tool=None):
  """Workbench abutting the conveyor on `side` (-1 south, +1 north). The operator stands on
  the outer side; tool rail, task light and work-instruction screen on an aluminium frame."""
  yc = LINE_Y + side * 0.35
  y_in, y_out = (yc, yc + side * 0.75)
  ya, yb = sorted((y_in, y_out))
  x0, x1 = x - 0.8, x + 0.8
  zt = 0.9
  g.v("bench", (x0, ya, zt - 0.04), (x1, yb, zt), "light_oak_bench")  # laminate top
  for xx in (x0 + 0.02, x1 - 0.06):
    g.v("bench", (xx, ya + 0.03, 0), (xx + 0.04, yb - 0.03, zt - 0.04), "brushed_metal_frame")
  g.v("bench", (x0 + 0.05, ya + 0.05, 0.15), (x1 - 0.05, yb - 0.05, 0.17), "brushed_metal_frame")  # bottom shelf
  # frame uprights at the conveyor-side edge, top beam with light, bin rail
  ye = y_in + side * 0.04
  for xx in (x0 + 0.02, x1 - 0.06):
    g.v("bench", (xx, ye - 0.02, zt), (xx + 0.04, ye + 0.02, 2.05), "brushed_metal_frame")
  g.v("bench", (x0 + 0.02, ye - 0.03, 2.0), (x1 - 0.02, ye + 0.03, 2.06), "brushed_metal_frame")
  g.v("bench", (x0 + 0.1, ye + side * 0.02 - 0.05, 1.93), (x1 - 0.1, ye + side * 0.02 + 0.05, 1.99), "painted_metal_grey")
  g.v("bench", (x0 + 0.12, ye + side * 0.02 - 0.04, 1.925), (x1 - 0.12, ye + side * 0.02 + 0.04, 1.93), "light_task")
  # angled bin shelf: 5 small bins
  g.v("bench", (x0 + 0.05, ye - 0.03 if side > 0 else ye - 0.2, 1.18), (x1 - 0.05, ye + 0.2 if side > 0 else ye + 0.03, 1.2), "brushed_metal_frame")
  cols = ["bin_blue", "bin_blue", "bin_red", "bin_blue", "bin_yellow"]
  for k in range(5):
    bx = x0 + 0.18 + k * 0.31
    y0b = ye + side * 0.03
    y1b = ye + side * 0.2
    g.v("bin", (bx - 0.12, min(y0b, y1b), 1.2), (bx + 0.12, max(y0b, y1b), 1.33), cols[(k + idx) % 5])
  # work-instruction screen on an arm
  sx = x1 - 0.3
  g.v("screen", (sx - 0.22, ye + side * 0.06 - 0.01, 1.45), (sx + 0.22, ye + side * 0.06 + 0.01, 1.73), "metal_dark")
  g.v("screen", (sx - 0.2, ye + side * 0.07 - 0.002, 1.47), (sx + 0.2, ye + side * 0.07 + 0.002, 1.71), "light_screen")
  # hanging tools on the rail (torque driver on a balancer cable)
  g.ft("tool", (x - 0.2, ye + side * 0.15, 1.92), (x - 0.2, ye + side * 0.15, 1.45), 0.004, "metal_dark")
  g.ft("tool", (x - 0.2, ye + side * 0.15, 1.45), (x - 0.2, ye + side * 0.15, 1.2), 0.025, "painted_metal_tool")
  # part on the bench + anti-fatigue mat for the operator
  ym = (ya + yb) / 2
  g.v("part", (x - 0.15, ym - 0.12, zt), (x + 0.15, ym + 0.12, zt + 0.12), "painted_metal_product")
  kind = idx % 4
  ex = x0 + 0.3
  if kind == 1:  # small bench press
    g.v("equip", (ex - 0.15, ym - 0.15, zt), (ex + 0.15, ym + 0.15, zt + 0.04), "painted_metal_machine")
    g.v("equip", (ex - 0.05, ym + side * 0.08 - 0.05, zt + 0.04), (ex + 0.05, ym + side * 0.08 + 0.05, zt + 0.42), "painted_metal_machine")
    ha, hb = sorted((ym - side * 0.08, ym + side * 0.13))
    g.v("equip", (ex - 0.08, ha, zt + 0.42), (ex + 0.08, hb, zt + 0.55), "painted_metal_accent")
    g.ft("equip", (ex, ym, zt + 0.42), (ex, ym, zt + 0.25), 0.02, "metal_steel")
  elif kind == 2:  # test fixture with a lit screen
    g.v("equip", (ex - 0.18, ym - 0.14, zt), (ex + 0.18, ym + 0.14, zt + 0.1), "painted_metal_charcoal")
    g.v("equip", (ex - 0.16, ym - 0.12, zt + 0.1), (ex + 0.16, ym + 0.12, zt + 0.11), "painted_metal_accent")
    g.v("equip", (ex - 0.12, ym + side * 0.13 - 0.01, zt + 0.1), (ex + 0.12, ym + side * 0.13 + 0.01, zt + 0.28), "metal_dark")
    g.v("equip", (ex - 0.1, ym + side * 0.13 - side * 0.012 - 0.002, zt + 0.12), (ex + 0.1, ym + side * 0.13 - side * 0.012 + 0.002, zt + 0.26), "light_screen")
  elif kind == 3:  # label printer
    g.v("equip", (ex - 0.12, ym - 0.1, zt), (ex + 0.12, ym + 0.1, zt + 0.16), "painted_metal_white")
    g.v("equip", (ex - 0.06, ym - side * 0.1 - 0.005, zt + 0.08), (ex + 0.06, ym - side * 0.1 + 0.005, zt + 0.09), "metal_dark")
  stack_light(g, x1 - 0.04, ye, 2.06)
  m0, m1 = sorted((y_out + side * 0.02, y_out + side * 0.72))
  g.v("mat", (x0 + 0.1, m0, 0.004), (x1 - 0.1, m1, 0.016), "rubber_mat")
  if tool:
    place(g.b, tool, x + 0.35, (ya + yb) / 2, zt, side * N, "f1", collide=False, lint=False)
  g.c((x0, ya, 0), (x1, yb, zt))
  g.fp(f"station {idx}", (x0, ya, 0), (x1, yb, 2.06))


def assembly_line(g: G, place):
  conveyor(g, -16.0, -5.0, LINE_Y, "conveyor A")
  conveyor(g, -3.6, 7.0, LINE_Y, "conveyor B")
  i = 0
  for x in (-14.2, -10.9, -7.6, -1.6, 1.7, 5.0):
    for side in (-1, 1):
      workstation(g, place, x, side, i, tool="Drill_01" if i % 3 == 0 else None)
      i += 1
  # line-side parts carts with yellow crates (north side, between stations)
  for x in (-12.55, -9.25, 0.05, 3.35):
    cart_y = LINE_Y + 1.85
    g.v("lcart", (x - 0.55, cart_y - 0.3, 0.12), (x + 0.55, cart_y + 0.3, 0.14), "brushed_metal_frame")
    g.v("lcart", (x - 0.55, cart_y - 0.3, 0.6), (x + 0.55, cart_y + 0.3, 0.62), "brushed_metal_frame")
    for xx in (x - 0.53, x + 0.51):
      for yy in (cart_y - 0.28, cart_y + 0.26):
        g.v("lcart", (xx, yy, 0.05), (xx + 0.02, yy + 0.02, 0.95), "brushed_metal_frame")
        g.cylz("lcart", xx + 0.01, yy + 0.01, 0.0, 0.05, 0.04, "rubber_tyre")
    for dx in (-0.27, 0.27):
      place(g.b, "plastic_crate_02", x + dx, cart_y, 0.62, N, "f1", collide=False, lint=False)
      place(g.b, "plastic_crate_02", x + dx, cart_y, 0.14, N, "f1", collide=False, lint=False)
    g.c((x - 0.56, cart_y - 0.31, 0), (x + 0.56, cart_y + 0.31, 0.95))
    g.fp("parts cart", (x - 0.56, cart_y - 0.31, 0), (x + 0.56, cart_y + 0.31, 0.95))
  # line start: goods-in table with crates (west end)
  place(g.b, "plastic_crate_02", -16.6, LINE_Y - 0.25, 0, E, "f1", label="crate stack")
  place(g.b, "plastic_crate_02", -16.6, LINE_Y - 0.25, 0.254, E, "f1", collide=False, lint=False)
  place(g.b, "plastic_crate_02", -16.6, LINE_Y + 0.25, 0, E, "f1", label="crate stack 2")
  # line-head visual management: andon / KPI board on a stand, facing the operators (east)
  ax, ay = -16.7, -0.95
  g.v("andon", (ax - 0.3, ay - 0.3, 0), (ax + 0.3, ay + 0.3, 0.04), "painted_metal_dark")
  g.cylz("andon", ax, ay, 0.04, 2.1, 0.04, "painted_metal_grey")
  g.v("andon", (ax + 0.02, ay - 0.6, 1.55), (ax + 0.08, ay + 0.6, 2.25), "metal_dark")
  g.v("andon", (ax + 0.08, ay - 0.57, 1.58), (ax + 0.085, ay + 0.57, 2.22), "light_screen")
  for k, m in enumerate(("light_green", "light_green", "light_amber", "light_green")):
    g.v("andon", (ax + 0.086, ay - 0.5 + k * 0.26, 1.62), (ax + 0.09, ay - 0.3 + k * 0.26, 1.7), m)
  g.c((ax - 0.3, ay - 0.6, 0), (ax + 0.3, ay + 0.6, 2.25))
  g.fp("andon board", (ax - 0.3, ay - 0.6, 0), (ax + 0.3, ay + 0.6, 2.25))
  # 5S shadow board on the west wall by the line head
  g.v("shadow", (X0 + 0.02, -4.4, 1.0), (X0 + 0.05, -3.0, 1.9), "painted_metal_white")
  g.v("shadow", (X0 + 0.02, -4.43, 1.9), (X0 + 0.06, -2.97, 2.0), "painted_metal_accent")
  for k in range(5):
    yy = -4.2 + k * 0.27
    g.v("shadow", (X0 + 0.05, yy - 0.04, 1.15), (X0 + 0.052, yy + 0.04, 1.65), "metal_dark")  # tool outline
    g.v("shadow", (X0 + 0.052, yy - 0.025, 1.2), (X0 + 0.07, yy + 0.025, 1.6 - k * 0.05), "painted_metal_tool" if k % 2 else "metal_steel")


# =============================================================================================
# packing, pallets, racking, loading bay, forklift
# =============================================================================================

def pallet(g: G, x, y, along_x=True, z=0.0, load=None, wrapped=False, label=None, collide=True, h=None, simple=False):
  """Euro pallet 1.2 x 0.8 x 0.144 with an optional carton load (height h). simple = 2 geoms (racks)."""
  hx, hy = (0.6, 0.4) if along_x else (0.4, 0.6)
  if simple:
    g.v("pallet", (x - hx, y - hy, z + 0.02), (x + hx, y + hy, z + 0.144), "wood_pallet")
    top = z + 0.144
    if load:
      g.v("load", (x - hx + 0.02, y - hy + 0.02, top), (x + hx - 0.02, y + hy - 0.02, top + h),
          {"carton": "carton", "white": "carton_white"}[load] if not wrapped else ("carton_wrap" if load == "carton" else "carton_white_wrap"))
    return top + (h or 0)
  g.v("pallet", (x - hx, y - hy, z + 0.1), (x + hx, y + hy, z + 0.144), "wood_pallet")
  for k in (-1, 0, 1):
    if along_x:
      g.v("pallet", (x - hx, y + k * (hy - 0.05) - 0.05, z), (x + hx, y + k * (hy - 0.05) + 0.05, z + 0.1), "wood_pallet_dark")
    else:
      g.v("pallet", (x + k * (hx - 0.05) - 0.05, y - hy, z), (x + k * (hx - 0.05) + 0.05, y + hy, z + 0.1), "wood_pallet_dark")
  top = z + 0.144
  if load:
    lh = h or 0.9
    mat = {"carton": "carton", "white": "carton_white", "drum": None}[load]
    if mat:
      g.v("load", (x - hx + 0.02, y - hy + 0.02, top), (x + hx - 0.02, y + hy - 0.02, top + lh), mat)
      # carton seams so it reads as a stack of boxes
      for zz in [top + lh * k / 3 for k in (1, 2)]:
        g.v("load", (x - hx + 0.015, y - hy + 0.015, zz - 0.006), (x + hx - 0.015, y + hy - 0.015, zz + 0.006), "carton_seam")
      if wrapped:
        g.v("load", (x - hx + 0.008, y - hy + 0.008, top + 0.003), (x + hx - 0.008, y + hy - 0.008, top + lh + 0.01), "glass_wrap")
    top += lh
  if collide:
    g.c((x - hx, y - hy, z), (x + hx, y + hy, top))
  if label:
    g.fp(label, (x - hx, y - hy, z), (x + hx, y + hy, top))
  return top


RACK_LEVELS = (0.0, 1.75, 3.5, 5.25)
RACK_H = 6.6


def rack_load(g: G, x, y, top, kind, rnd, front):
  """Unit load on a rack pallet (pallet short side to the aisle: 0.8 wide in x, 1.2 deep in y).
  kind: cartons (stacked boxes with seams + a label), wrapped (stretch-wrapped stack), crates
  (plastic crate stack), drums (two steel drums). `front` = sign of the aisle side in y."""
  hx, hy = 0.38, 0.58
  if kind == "drums":
    for dy in (-0.29, 0.29):
      g.cylz("load", x, y + dy, top, top + 0.88, 0.28, "painted_metal_drum")
    return
  if kind == "crates":
    h = rnd.choice((0.66, 0.99))
    g.v("load", (x - hx, y - hy, top), (x + hx, y + hy, top + h), "plastic_crate")
    zr = top + h - 0.33  # rim of the top crate (one groove line keeps it reading as a stack)
    g.v("load", (x - hx - 0.006, y - hy - 0.006, zr - 0.012), (x + hx + 0.006, y + hy + 0.006, zr), "plastic_crate_rim")
    return
  h = rnd.choice((0.8, 1.0, 1.2))
  mat = rnd.choice(("carton", "carton", "carton_white"))
  g.v("load", (x - hx, y - hy, top), (x + hx, y + hy, top + h), mat)
  if kind == "wrapped":
    g.v("load", (x - hx - 0.01, y - hy - 0.01, top + 0.003), (x + hx + 0.01, y + hy + 0.01, top + h + 0.01), "glass_wrap")
    return
  g.v("load", (x - hx - 0.004, y - hy - 0.004, top + h / 2 - 0.006), (x + hx + 0.004, y + hy + 0.004, top + h / 2 + 0.006), "carton_seam")
  # pick label on the aisle face
  fy = y + front * (hy + 0.012)
  g.v("load", (x - 0.1, min(fy, fy - front * 0.008), top + h * 0.55), (x + 0.1, max(fy, fy - front * 0.008), top + h * 0.55 + 0.14), "carton_label")


def racking(g: G):
  """Selective pallet racking: rows along x, 2.7 m bays, 1.1 m frames, 4 beam levels (top load at
  ~6.2 m). Steel-blue uprights, orange beams, 3 Euro pallets (short side to the aisle) per level,
  mixed unit loads, ~18 % empty slots, bay ID plates on the bottom beams, upright protectors."""
  rows = [(4.05, 5.15, -1), (8.25, 9.35, -1), (9.35, 10.45, 1), (13.35, 14.45, -1)]
  x0 = RACK_X0
  x1 = x0 + RACK_BAYS * BAY_W
  import random
  rnd = random.Random(7)
  for ri, (ya, yb, front) in enumerate(rows):
    fy = ya if front < 0 else yb  # aisle face
    for i in range(RACK_BAYS + 1):
      x = x0 + i * BAY_W
      for y in (ya + 0.05, yb - 0.05):
        g.v("rack", (x - 0.05, y - 0.04, 0), (x + 0.05, y + 0.04, RACK_H), "painted_metal_upright")
        g.v("rack", (x - 0.12, y - 0.08, 0), (x + 0.12, y + 0.08, 0.01), "painted_metal_dark")
      for zz in (1.0, 3.4, 5.6):
        g.ft("rack", (x, ya + 0.08, zz - 0.8), (x, yb - 0.08, zz + 0.8), 0.015, "painted_metal_upright")
      # upright protector on the aisle-side leg of every frame, double at the row ends
      py = fy + (-front) * 0.05
      g.v("rack", (x - 0.1, min(py, py + front * 0.14), 0), (x + 0.1, max(py, py + front * 0.14), 0.4), "painted_metal_yellow")
      if i in (0, RACK_BAYS):
        for y in (ya + 0.05, yb - 0.05):
          xe = x - 0.12 if i == 0 else x + 0.12
          g.v("rack", (min(xe, x) - 0.03, y - 0.1, 0), (max(xe, x) + 0.03, y + 0.1, 0.6), "painted_metal_yellow")
          g.v("rack", (min(xe, x) - 0.031, y - 0.101, 0.35), (max(xe, x) + 0.031, y + 0.101, 0.45), "painted_metal_black")
    for zb in RACK_LEVELS[1:]:
      for y in (ya + 0.02, yb - 0.08):
        g.v("rack", (x0, y, zb - 0.12), (x1, y + 0.06, zb), "painted_metal_beam")
    # bay ID plates on the aisle face of the first beam
    for bi in range(RACK_BAYS):
      xm = x0 + (bi + 0.5) * BAY_W
      pa, pb = fy - front * 0.02, fy - front * 0.008
      g.v("rack", (xm - 0.15, min(pa, pb), 1.65), (xm + 0.15, max(pa, pb), 1.73), "carton_label")
    for bi in range(RACK_BAYS):
      for lvl, z in enumerate(RACK_LEVELS):
        for k in range(3):
          r = rnd.random()
          x = x0 + bi * BAY_W + 0.1 + 0.42 + k * 0.84
          y = (ya + yb) / 2
          if r < 0.13:
            continue  # empty slot
          if r < 0.18:
            pallet(g, x, y, along_x=False, z=z, collide=False, simple=True)  # empty pallet
            continue
          top = pallet(g, x, y, along_x=False, z=z, collide=False, simple=True)
          kind = rnd.choices(("cartons", "wrapped", "crates", "drums"), (4, 3, 2, 1 if lvl == 0 else 0))[0]
          rack_load(g, x, y, top, kind, rnd, front)
    g.c((x0 - 0.05, ya, 0), (x1 + 0.05, yb, RACK_H), pre="rackcol")
    WALLS.append(dict(name=f"rack row {ri}", floor="f1", cx=(x0 + x1) / 2, cy=(ya + yb) / 2, hx=(x1 - x0) / 2 + 0.05,
                      hy=(yb - ya) / 2, yaw=0.0, z0=0, z1=RACK_H))
  # end barrier between the rack ends and the north aisle crossing
  for ya, yb in ((4.05, 5.15),):
    g.v("rack", (x0 - 0.35, ya, 0.0), (x0 - 0.25, yb, 0.5), "painted_metal_yellow")


def forklift(g: G, x, y, face, label="forklift"):
  """Counterbalance forklift (1.5 t class): yellow body, black overhead guard, mast, forks down."""
  at = frame_local(x, y, face)
  yaw = face
  L, W = 2.2, 1.1  # body without forks
  # body + counterweight
  g.vc("fork", (*at(-0.1), 0.55), (0.75, W / 2, 0.35), "painted_metal_yellow", yaw=yaw)
  g.vc("fork", (*at(-0.95), 0.62), (0.15, W / 2 + 0.005, 0.45), "painted_metal_counter", yaw=yaw)
  g.vc("fork", (*at(-0.45), 0.95), (0.25, 0.3, 0.05), "painted_metal_counter", yaw=yaw)  # seat base
  g.vc("fork", (*at(-0.45), 1.05), (0.2, 0.24, 0.06), "leather_seat", yaw=yaw)
  g.vc("fork", (*at(-0.62), 1.3), (0.05, 0.24, 0.25), "leather_seat", yaw=yaw)
  # dash + steering wheel
  g.vc("fork", (*at(0.45), 1.0), (0.12, W / 2 - 0.05, 0.12), "painted_metal_counter", yaw=yaw)
  g.ft("fork", (*at(0.3), 1.05), (*at(0.15), 1.25), 0.02, "metal_dark")
  g.ft("fork", (*at(0.16), 1.24), (*at(0.12), 1.26), 0.16, "metal_dark")
  # overhead guard: 4 posts + roof grid
  for a, d in ((0.5, 0.5), (0.5, -0.5), (-0.85, 0.5), (-0.85, -0.5)):
    g.ft("fork", (*at(a, d), 0.9), (*at(a * 0.9, d), 2.1), 0.035, "painted_metal_black")
  g.vc("fork", (*at(-0.15), 2.12), (0.72, 0.55, 0.03), "painted_metal_black", yaw=yaw)
  for k in range(-2, 3):
    g.vc("fork", (*at(-0.15 + k * 0.25), 2.16), (0.02, 0.53, 0.02), "painted_metal_black", yaw=yaw)
  g.ft("fork", (*at(-0.5, 0.3), 2.15), (*at(-0.5, 0.3), 2.3), 0.05, "light_amber")  # beacon
  # wheels
  for a, r in ((0.45, 0.32), (-0.75, 0.26)):
    for d in (-W / 2 + 0.05, W / 2 - 0.05):
      p0, p1 = at(a, d - 0.11 * (1 if d > 0 else -1) * -1), at(a, d + 0.11 * (1 if d > 0 else -1))
      g.ft("fork", (*at(a, d - 0.1), r), (*at(a, d + 0.1), r), r, "rubber_tyre")
  # mast (two channels + cross ties) and carriage + forks resting on the floor
  for d in (-0.35, 0.35):
    g.vc("fork", (*at(0.78, d), 1.25), (0.05, 0.05, 1.25), "painted_metal_black", yaw=yaw)
  for z in (0.3, 2.45):
    g.vc("fork", (*at(0.78), z), (0.05, 0.4, 0.04), "painted_metal_black", yaw=yaw)
  g.vc("fork", (*at(0.86), 0.45), (0.03, 0.45, 0.35), "painted_metal_black", yaw=yaw)
  for d in (-0.3, 0.3):
    g.vc("fork", (*at(0.9, d), 0.4), (0.02, 0.06, 0.4), "metal_steel", yaw=yaw)
    g.vc("fork", (*at(1.48, d), 0.025), (0.6, 0.06, 0.025), "metal_steel", yaw=yaw)
  # collider and footprint (body + forks)
  ca = at(0.25)
  g.b.box("col", (*ca, 1.1), (1.35, W / 2 + 0.02, 1.1), "collider", yaw=yaw, group=1)
  hx, hy = (1.35, W / 2) if abs(math.cos(face)) > 0.5 else (W / 2, 1.35)
  g.fp(label, (ca[0] - hx, ca[1] - hy, 0), (ca[0] + hx, ca[1] + hy, 2.3))


def stretch_wrapper(g: G, place, x, y):
  """Turntable pallet stretch wrapper with a pallet of finished goods on it."""
  g.cylz("wrap", x, y, 0.0, 0.08, 1.05, "painted_metal_green")
  g.cylz("wrap", x, y, 0.08, 0.09, 1.0, "metal_dark")
  # mast with film carriage beside the turntable
  mx = x + 1.35
  g.v("wrap", (mx - 0.15, y - 0.2, 0), (mx + 0.15, y + 0.2, 0.05), "painted_metal_green")
  g.v("wrap", (mx - 0.1, y - 0.1, 0), (mx + 0.1, y + 0.1, 2.4), "painted_metal_green")
  g.v("wrap", (mx - 0.28, y - 0.18, 1.1), (mx - 0.1, y + 0.18, 1.4), "painted_metal_grey")
  g.ft("wrap", (mx - 0.32, y, 1.08), (mx - 0.32, y, 1.42), 0.06, "glass_wrap")
  g.v("wrap", (mx + 0.1, y - 0.25, 0.9), (mx + 0.35, y + 0.25, 1.5), "painted_metal_grey")  # control box
  g.v("wrap", (mx + 0.35, y - 0.12, 1.3), (mx + 0.355, y + 0.12, 1.45), "light_screen")
  pallet(g, x, y, along_x=True, z=0.09, load="carton", wrapped=True, collide=False, h=1.1)
  g.c((x - 1.05, y - 1.05, 0), (x + 1.05, y + 1.05, 1.4))
  g.c((mx - 0.15, y - 0.25, 0), (mx + 0.35, y + 0.25, 2.4))
  g.fp("stretch wrapper", (x - 1.05, y - 1.05, 0), (mx + 0.35, y + 1.05, 2.4))


def packing_and_loading(g: G, place):
  # packing table at the end of conveyor B, then the wrapper
  g.v("pack", (7.3, LINE_Y - 0.6, 0.86), (8.1, LINE_Y + 0.6, 0.9), "painted_metal_benchtop")
  for xx in (7.32, 8.04):
    g.v("pack", (xx, LINE_Y - 0.55, 0), (xx + 0.04, LINE_Y + 0.55, 0.86), "brushed_metal_frame")
  g.c((7.3, LINE_Y - 0.6, 0), (8.1, LINE_Y + 0.6, 0.9))
  g.fp("packing table", (7.3, LINE_Y - 0.6, 0), (8.1, LINE_Y + 0.6, 0.9))
  place(g.b, "cardboard_box_01", 7.7, LINE_Y + 0.25, 0.9, W_, "f1", collide=False, lint=False)
  place(g.b, "cardboard_box_01", 7.7, LINE_Y - 0.28, 0.9, W_, "f1", collide=False, lint=False)
  stretch_wrapper(g, place, 9.6, LINE_Y)
  # finished pallets waiting for dispatch
  pallet(g, 12.0, -3.6, along_x=False, load="carton", wrapped=True, h=1.1, label="dispatch pallet")
  pallet(g, 12.0, -1.3, along_x=False, load="white", wrapped=True, h=0.9, label="dispatch pallet 2")
  # loading bay staging lanes: outbound pallets
  import random
  rnd = random.Random(3)
  for ya, yb in ((-14.2, -10.8), (-9.7, -6.3)):
    for k in range(3):
      xc = 13.3 + k * 1.1 + 0.475
      for j in range(2):
        y = ya + 0.95 + j * 1.4
        if (k, j) == (2, 1) and ya > -10:
          continue
        pallet(g, xc, y + 0.05, along_x=False, load=rnd.choice(["carton", "white"]), wrapped=True, h=rnd.choice((0.9, 1.1, 1.3)),
               label="staged pallet")
  # empty pallet stack against the east wall between the docks
  for k in range(7):
    pallet(g, 19.3, -10.25, along_x=False, z=k * 0.144, collide=False, simple=True)
  g.c((18.9, -10.85, 0), (19.7, -9.65, 7 * 0.144))
  g.fp("empty pallets", (18.9, -10.85, 0), (19.7, -9.65, 1.0))
  # hand pallet truck parked by the drive-in door
  pt_x, pt_y = 17.4, 0.6
  g.v("ptruck", (pt_x - 0.75, pt_y - 0.28, 0.02), (pt_x + 0.4, pt_y - 0.12, 0.08), "painted_metal_red")
  g.v("ptruck", (pt_x - 0.75, pt_y + 0.12, 0.02), (pt_x + 0.4, pt_y + 0.28, 0.08), "painted_metal_red")
  g.v("ptruck", (pt_x + 0.4, pt_y - 0.3, 0.02), (pt_x + 0.6, pt_y + 0.3, 0.3), "painted_metal_red")
  g.ft("ptruck", (pt_x + 0.5, pt_y, 0.3), (pt_x + 0.75, pt_y, 1.15), 0.02, "metal_dark")
  g.ft("ptruck", (pt_x + 0.75, pt_y - 0.15, 1.15), (pt_x + 0.75, pt_y + 0.15, 1.15), 0.02, "metal_dark")
  g.c((pt_x - 0.75, pt_y - 0.3, 0), (pt_x + 0.8, pt_y + 0.3, 1.15))
  g.fp("pallet truck", (pt_x - 0.75, pt_y - 0.3, 0), (pt_x + 0.8, pt_y + 0.3, 1.15))
  # forklift in its parking bay with the charger on the south wall
  forklift(g, 10.6, -13.0, N)
  g.v("charger", (12.65, Y0 + 0.0, 0.0), (13.15, Y0 + 0.45, 1.5), "painted_metal_grey")
  g.v("charger", (12.7, Y0 + 0.45, 1.1), (13.1, Y0 + 0.455, 1.3), "light_screen_dim")
  g.c((12.65, Y0, 0), (13.15, Y0 + 0.45, 1.5))
  g.fp("charger", (12.65, Y0, 0), (13.15, Y0 + 0.45, 1.5))


# =============================================================================================
# robot cells
# =============================================================================================

def arm(g: G, x, y, base_z, yaw, color, pose=(0.0, 0.6, -0.9, 0.0), k=1.0, carton=False):
  """6-axis industrial arm (visual): base, turret, upper arm, forearm, wrist, gripper.
  pose = (j1 yaw offset, j2 shoulder pitch from vertical, j3 elbow, wrist pitch); k = size scale.
  carton = hold a carton under the gripper (palletiser)."""
  j1, j2, j3, j5 = pose
  a = yaw + j1
  ca, sa = math.cos(a), math.sin(a)
  g.cylz("arm", x, y, base_z, base_z + 0.25 * k, 0.32 * k, color)
  g.cylz("arm", x, y, base_z + 0.25 * k, base_z + 0.28 * k, 0.3 * k, "painted_metal_dark")
  g.cylz("arm", x, y, base_z + 0.28 * k, base_z + 0.62 * k, 0.26 * k, color)  # turret
  sh = (x + 0.15 * k * ca, y + 0.15 * k * sa, base_z + 0.68 * k)
  r = 0.22 * k
  g.ft("arm", (sh[0] - r * sa, sh[1] + r * ca, sh[2]), (sh[0] + r * sa, sh[1] - r * ca, sh[2]), 0.2 * k, color)
  L1, L2 = 0.95 * k, 0.9 * k
  el = (sh[0] + L1 * math.sin(j2) * ca, sh[1] + L1 * math.sin(j2) * sa, sh[2] + L1 * math.cos(j2))
  g.ft("arm", sh, el, 0.13 * k, color, kind="capsule")
  r = 0.17 * k
  g.ft("arm", (el[0] - r * sa, el[1] + r * ca, el[2]), (el[0] + r * sa, el[1] - r * ca, el[2]), 0.15 * k, color)
  t = j2 + PI / 2 + j3  # forearm direction from vertical
  wr = (el[0] + L2 * math.sin(t) * ca, el[1] + L2 * math.sin(t) * sa, el[2] + L2 * math.cos(t))
  g.ft("arm", el, wr, 0.09 * k, color, kind="capsule")
  back = (el[0] - 0.25 * k * math.sin(t) * ca, el[1] - 0.25 * k * math.sin(t) * sa, el[2] - 0.25 * k * math.cos(t))
  g.ft("arm", el, back, 0.12 * k, color)
  tool = (wr[0], wr[1], wr[2] - 0.22 * k)
  g.ft("arm", wr, tool, 0.07 * k, "painted_metal_dark")
  if carton:  # vacuum gripper plate + the carton it is placing
    g.vc("arm", (tool[0], tool[1], tool[2] - 0.03), (0.22, 0.17, 0.03), "brushed_metal_frame", yaw=a)
    g.vc("arm", (tool[0], tool[1], tool[2] - 0.06 - 0.13), (0.2, 0.15, 0.13), "carton", yaw=a)
    g.vc("arm", (tool[0], tool[1], tool[2] - 0.06 + 0.0015), (0.2, 0.03, 0.0015), "carton_tape", yaw=a)
    return tool
  g.vc("arm", (tool[0], tool[1], tool[2] - 0.05), (0.12, 0.12, 0.05), "brushed_metal_frame", yaw=a)
  for d in (-0.08, 0.08):
    g.vc("arm", (tool[0] - d * sa, tool[1] + d * ca, tool[2] - 0.16), (0.02, 0.025, 0.08), "metal_dark", yaw=a)
  return tool


def fence_run(g: G, axis, c, a0, a1, door=None):
  """Machine guard fence (2.2 m): yellow posts every ~1.4 m, black mesh panels, kick plate.
  `door` = (s0, s1) for a closed hinged door with an interlock."""
  H = 2.2
  segs = [(a0, a1)] if not door else [(a0, door[0]), (door[1], a1)]
  def bx(s0, s1, t0, t1, z0, z1, mat, vis=True):
    lo = (s0, t0, z0) if axis == "x" else (t0, s0, z0)
    hi = (s1, t1, z1) if axis == "x" else (t1, s1, z1)
    g.v("fence", lo, hi, mat)
  pts = []
  for s0, s1 in segs + ([door] if door else []):
    n = max(1, round((s1 - s0) / 1.4))
    for i in range(n + 1):
      pts.append(s0 + (s1 - s0) * i / n)
    bx(s0, s1, c - 0.01, c + 0.01, 0.603, H - 0.05, "glass_poly")
    bx(s0, s1, c - 0.012, c + 0.012, 0.15, 0.6, "painted_metal_black")  # solid lower panel
    bx(s0, s1, c - 0.025, c + 0.025, H - 0.05, H, "painted_metal_yellow")
    bx(s0, s1, c - 0.025, c + 0.025, 1.08, 1.13, "painted_metal_yellow")  # mid rail
    bx(s0, s1, c - 0.025, c + 0.025, 0.12, 0.17, "painted_metal_yellow")
  for p in sorted(set(round(v, 3) for v in pts)):
    bx(p - 0.03, p + 0.03, c - 0.03, c + 0.03, 0, H, "painted_metal_yellow")
  if door:
    s0, s1 = door
    bx(s1 - 0.1, s1 - 0.02, c - 0.08, c - 0.03 if c > 0 else c + 0.08, 1.0, 1.2, "painted_metal_red")  # interlock
  # collider for the whole run (door closed)
  lo = (a0, c - 0.05, 0) if axis == "x" else (c - 0.05, a0, 0)
  hi = (a1, c + 0.05, H) if axis == "x" else (c + 0.05, a1, H)
  g.c(lo, hi, pre="fencecol")
  WALLS.append(dict(name=f"fence@{(lo[0] + hi[0]) / 2:.1f},{(lo[1] + hi[1]) / 2:.1f}", floor="f1", cx=(lo[0] + hi[0]) / 2,
                    cy=(lo[1] + hi[1]) / 2, hx=(hi[0] - lo[0]) / 2, hy=(hi[1] - lo[1]) / 2, yaw=0.0, z0=0, z1=H))


def stack_light(g: G, x, y, z):
  g.cylz("stack", x, y, z, z + 0.3, 0.012, "metal_dark")
  for k, m in enumerate(("light_green", "painted_metal_amber", "painted_metal_redlamp")):
    g.cylz("stack", x, y, z + 0.3 + k * 0.07, z + 0.36 + k * 0.07, 0.04, m)


def robot_cells(g: G, place):
  ya, yb = CELL_Y
  for ci, (xa, xb) in enumerate(CELLS):
    cx, cy = (xa + xb) / 2, (ya + yb) / 2
    fence_run(g, "x", ya, xa, xb, door=(xa + 0.45, xa + 1.45))
    fence_run(g, "x", yb, xa, xb)
    fence_run(g, "y", xa, ya, yb)
    fence_run(g, "y", xb, ya, yb)
    # robot pedestal
    px, py = cx, cy + 0.4
    g.v("cell", (px - 0.45, py - 0.45, 0), (px + 0.45, py + 0.45, 0.5), "painted_metal_grey")
    g.v("cell", (px - 0.55, py - 0.55, 0), (px + 0.55, py + 0.55, 0.03), "painted_metal_dark")
    g.c((px - 0.55, py - 0.55, 0), (px + 0.55, py + 0.55, 2.5))
    g.fp(f"robot {ci + 1}", (px - 0.55, py - 0.55, 0), (px + 0.55, py + 0.55, 2.5), group=f"cell{ci}")
    if ci == 0:
      # palletising cell: infeed conveyor (roller) from the west, pallet station east
      color = "painted_metal_robot"
      rx0, rx1 = xa + 0.25, px - 0.75
      g.v("cell", (rx0, py - 0.3, 0.7), (rx1, py - 0.26, 0.78), "brushed_metal_frame")
      g.v("cell", (rx0, py + 0.26, 0.7), (rx1, py + 0.3, 0.78), "brushed_metal_frame")
      xr = rx0 + 0.05
      while xr < rx1:
        g.ft("cell", (xr, py - 0.26, 0.76), (xr, py + 0.26, 0.76), 0.025, "brushed_metal_frame")
        xr += 0.12
      for xl in (rx0 + 0.1, rx1 - 0.1):
        g.v("cell", (xl - 0.03, py - 0.28, 0), (xl + 0.03, py + 0.28, 0.7), "brushed_metal_frame")
      place(g.b, "cardboard_box_01", rx0 + 0.5, py, 0.79, E, "f1", collide=False, lint=False)
      place(g.b, "cardboard_box_01", rx0 + 1.2, py, 0.79, E, "f1", collide=False, lint=False)
      g.c((rx0, py - 0.3, 0), (rx1, py + 0.3, 0.9))
      g.fp("infeed", (rx0, py - 0.3, 0), (rx1, py + 0.3, 0.9), group=f"cell{ci}")
      pallet(g, px + 1.5, py - 0.2, along_x=False, load="carton", h=0.75, label="cell pallet")
      pallet(g, px + 1.5, py + 1.45, along_x=False, collide=True, label="cell pallet 2")
      # palletiser (reach ~2.6 m) placing a carton on the pallet east of it
      arm(g, px, py, 0.5, E, color, pose=(-0.13, 0.45, 0.41, 0.0), k=1.3, carton=True)
    else:
      # machine-tending cell: CNC machining centre along the back fence, part table in front
      color = "painted_metal_robot2"
      mx0, mx1, my0, my1 = xa + 0.6, xb - 0.6, yb - 2.0, yb - 0.4
      g.v("cnc", (mx0, my0, 0.9), (mx1, my1, 2.3), "painted_metal_machine")  # white upper body
      g.v("cnc", (mx0, my0, 0.12), (mx1, my1, 0.9), "painted_metal_charcoal")  # charcoal lower body
      g.v("cnc", (mx0 - 0.01, my0 - 0.01, 0), (mx1 + 0.01, my1 + 0.01, 0.12), "painted_metal_dark")  # plinth
      g.v("cnc", (mx0 - 0.005, my0 - 0.012, 2.02), (mx1 + 0.005, my0, 2.12), "painted_metal_accent")  # brand stripe
      g.v("cnc", (cx - 1.35, my0 - 0.03, 0.7), (cx + 1.05, my0, 2.0), "painted_metal_charcoal")  # sliding door
      g.v("cnc", (cx - 1.25, my0 - 0.047, 0.82), (cx + 0.95, my0 - 0.036, 1.88), "glass_window")  # big window
      g.v("cnc", (cx - 1.24, my0 - 0.033, 0.83), (cx + 0.94, my0 - 0.03, 1.87), "light_cnc")  # lit interior
      g.v("cnc", (cx - 0.2, my0 - 0.085, 1.2), (cx - 0.15, my0 - 0.049, 1.5), "brushed_metal_frame")  # door handle
      g.v("cnc", (mx1 - 0.6, my0 - 0.15, 1.0), (mx1 - 0.1, my0, 1.7), "painted_metal_charcoal")  # control pendant
      g.v("cnc", (mx1 - 0.55, my0 - 0.155, 1.1), (mx1 - 0.15, my0 - 0.15, 1.6), "light_screen")
      # chip conveyor (west end) and coolant tank (east end)
      g.v("cnc", (mx0 - 0.4, my0 + 0.3, 0), (mx0, my1 - 0.3, 0.55), "painted_metal_charcoal")
      g.v("cnc", (mx0 - 0.3, my0 + 0.4, 0.55), (mx0, my1 - 0.4, 1.25), "painted_metal_charcoal")
      g.v("cnc", (mx0 - 0.4, my0 - 0.5, 0), (mx0 - 0.05, my0 - 0.08, 0.45), "painted_metal_red")  # chip bin
      g.v("cnc", (mx1, my0 + 0.25, 0), (mx1 + 0.4, my1 - 0.25, 0.75), "painted_metal_green")
      g.cylz("cnc", mx1 + 0.2, my0 + 0.5, 0.75, 0.95, 0.06, "metal_dark")  # pump
      stack_light(g, mx1 - 0.2, my1 - 0.2, 2.3)
      g.c((mx0, my0, 0), (mx1, my1, 2.3))
      g.fp("CNC machine", (mx0, my0, 0), (mx1, my1, 2.3), group=f"cell{ci}")
      # part table
      g.v("cell", (px + 1.0, py - 1.6, 0.8), (px + 2.0, py - 0.9, 0.85), "painted_metal_green")
      for xx in (px + 1.05, px + 1.9):
        g.v("cell", (xx, py - 1.55, 0), (xx + 0.05, py - 0.95, 0.8), "painted_metal_green")
      for k in range(3):
        g.v("cell", (px + 1.1 + k * 0.3, py - 1.4, 0.85), (px + 1.3 + k * 0.3, py - 1.15, 0.95), "painted_metal_product")
      g.c((px + 1.0, py - 1.6, 0), (px + 2.0, py - 0.9, 0.95))
      g.fp("part table", (px + 1.0, py - 1.6, 0), (px + 2.0, py - 0.9, 0.95), group=f"cell{ci}")
      # pose solved so the gripper hangs ~5 cm over the first part on the table (px + 1.2, py - 1.28)
      arm(g, px, py, 0.5, N, color, pose=(-2.386, 0.914, -0.576, 0.0))
    # control cabinet + HMI outside the front fence (east of the door)
    kx = xa + 2.3
    g.v("ctl", (kx, ya - 0.55, 0.1), (kx + 1.2, ya - 0.06, 2.1), "painted_metal_grey")
    g.v("ctl", (kx, ya - 0.55, 0), (kx + 1.2, ya - 0.06, 0.1), "painted_metal_dark")
    g.v("ctl", (kx + 0.595, ya - 0.56, 0.15), (kx + 0.605, ya - 0.55, 2.0), "painted_metal_dark")  # door split
    for xx in (kx + 0.5, kx + 0.7):
      g.v("ctl", (xx - 0.01, ya - 0.58, 1.0), (xx + 0.01, ya - 0.55, 1.2), "metal_dark")  # handles
    stack_light(g, kx + 1.05, ya - 0.3, 2.1)
    g.c((kx, ya - 0.55, 0), (kx + 1.2, ya - 0.06, 2.1))
    g.fp(f"cabinet {ci + 1}", (kx, ya - 0.55, 0), (kx + 1.2, ya - 0.06, 2.1))
    hx = kx + 1.7  # HMI pedestal
    g.cylz("hmi", hx, ya - 0.3, 0, 1.2, 0.04, "painted_metal_grey")
    g.v("hmi", (hx - 0.22, ya - 0.36, 1.2), (hx + 0.22, ya - 0.24, 1.5), "painted_metal_grey")
    g.v("hmi", (hx - 0.19, ya - 0.365, 1.23), (hx + 0.19, ya - 0.36, 1.47), "light_screen")
    g.v("hmi", (hx - 0.25, ya - 0.55, 0), (hx + 0.25, ya - 0.05, 0.02), "painted_metal_dark")
    g.c((hx - 0.25, ya - 0.4, 0), (hx + 0.25, ya - 0.2, 1.5))
    g.fp(f"hmi {ci + 1}", (hx - 0.25, ya - 0.4, 0), (hx + 0.25, ya - 0.2, 1.5))


# =============================================================================================
# QC area and maintenance bay
# =============================================================================================

def qc_area(g: G, place):
  # coordinate measuring machine (bridge type, ~1.0 x 1.2 m table): white base, black granite table
  # at 0.85 m, slim white bridge (top ~1.95 m) with a Z-ram and a ruby probe, controller PC cart
  cx, cy = 1.6, -12.2
  g.v("cmm", (cx - 0.55, cy - 0.45, 0), (cx + 0.55, cy + 0.45, 0.6), "painted_metal_white")
  g.v("cmm", (cx - 0.6, cy - 0.5, 0), (cx + 0.6, cy + 0.5, 0.06), "painted_metal_dark")
  g.v("cmm", (cx - 0.6, cy - 0.5, 0.6), (cx + 0.6, cy + 0.5, 0.85), "granite_cmm")
  bxp = cx - 0.15  # bridge position along x
  for sy in (-1, 1):
    g.v("cmm", (bxp - 0.06, cy + sy * 0.47 - 0.06, 0.85), (bxp + 0.06, cy + sy * 0.47 + 0.06, 1.85), "painted_metal_white")
    g.v("cmm", (bxp - 0.09, cy + sy * 0.47 - 0.08, 0.85), (bxp + 0.09, cy + sy * 0.47 + 0.08, 0.91), "painted_metal_charcoal")
  g.v("cmm", (bxp - 0.07, cy - 0.55, 1.85), (bxp + 0.07, cy + 0.55, 1.97), "painted_metal_white")  # bridge beam
  g.v("cmm", (bxp - 0.12, cy + 0.02, 1.78), (bxp + 0.12, cy + 0.22, 2.02), "painted_metal_charcoal")  # carriage
  g.v("cmm", (bxp - 0.03, cy + 0.09, 1.22), (bxp + 0.03, cy + 0.15, 2.12), "brushed_metal_cmm")  # Z ram
  g.ft("cmm", (bxp, cy + 0.12, 1.22), (bxp, cy + 0.12, 1.12), 0.012, "painted_metal_charcoal")  # probe head
  g.ft("cmm", (bxp, cy + 0.12, 1.12), (bxp, cy + 0.12, 1.04), 0.003, "metal_steel")  # stylus
  g.ft("cmm", (bxp, cy + 0.12, 1.035), (bxp, cy + 0.12, 1.025), 0.008, "light_red")  # ruby tip
  g.v("cmm", (cx + 0.05, cy - 0.15, 0.85), (cx + 0.35, cy + 0.15, 0.95), "painted_metal_product")  # part
  g.c((cx - 0.6, cy - 0.55, 0), (cx + 0.6, cy + 0.55, 2.12))
  g.fp("CMM", (cx - 0.6, cy - 0.55, 0), (cx + 0.6, cy + 0.55, 2.12))
  # controller PC cart beside the machine
  px_, py_ = cx + 1.05, cy - 0.2
  g.v("cmmpc", (px_ - 0.3, py_ - 0.25, 0.08), (px_ + 0.3, py_ + 0.25, 0.75), "painted_metal_grey")
  g.v("cmmpc", (px_ - 0.32, py_ - 0.27, 0.75), (px_ + 0.32, py_ + 0.27, 0.78), "light_oak_bench")
  for dx in (-0.25, 0.25):
    for dy in (-0.2, 0.2):
      g.cylz("cmmpc", px_ + dx, py_ + dy, 0.0, 0.08, 0.035, "rubber_tyre")
  g.v("cmmpc", (px_ - 0.25, py_ + 0.18, 0.8), (px_ + 0.25, py_ + 0.2, 1.12), "metal_dark")
  g.v("cmmpc", (px_ - 0.23, py_ + 0.175, 0.82), (px_ + 0.23, py_ + 0.178, 1.1), "light_screen")
  g.v("cmmpc", (px_ - 0.04, py_ + 0.2, 0.78), (px_ + 0.04, py_ + 0.23, 0.82), "metal_dark")
  g.c((px_ - 0.32, py_ - 0.27, 0), (px_ + 0.32, py_ + 0.27, 1.12))
  g.fp("CMM controller", (px_ - 0.32, py_ - 0.27, 0), (px_ + 0.32, py_ + 0.27, 1.12))
  # CMM operator desk
  desk(g, cx, cy + 1.75, S, w=1.4, d=0.7, label="CMM desk", chair=False)
  office_chair(g, cx + 0.2, cy + 2.55, S)
  # inspection benches along the south wall, with magnifier lamps
  for bx in (5.1, 7.1):
    y0b, y1b = Y0 + 0.05, Y0 + 0.85
    g.v("qcb", (bx - 0.85, y0b, 0.86), (bx + 0.85, y1b, 0.9), "light_oak_bench")
    g.v("qcb", (bx - 0.8, y0b + 0.05, 1.32), (bx + 0.8, y0b + 0.32, 1.35), "painted_metal_white")  # shelf
    g.v("qcb", (bx - 0.75, y0b + 0.2, 1.315), (bx + 0.75, y0b + 0.26, 1.32), "light_task")  # strip under it
    # stereo microscope block
    g.v("qcb", (bx - 0.75, y0b + 0.35, 0.9), (bx - 0.45, y0b + 0.6, 0.93), "painted_metal_white")
    g.v("qcb", (bx - 0.63, y0b + 0.38, 0.93), (bx - 0.57, y0b + 0.44, 1.25), "painted_metal_white")
    g.v("qcb", (bx - 0.68, y0b + 0.4, 1.12), (bx - 0.52, y0b + 0.56, 1.22), "painted_metal_charcoal")
    g.ft("qcb", (bx - 0.6, y0b + 0.5, 1.22), (bx - 0.6, y0b + 0.42, 1.32), 0.02, "metal_dark")
    for xx in (bx - 0.83, bx + 0.79):
      g.v("qcb", (xx, y0b + 0.03, 0), (xx + 0.04, y1b - 0.03, 0.86), "brushed_metal_frame")
    g.v("qcb", (bx - 0.8, y0b, 0.9), (bx + 0.8, y0b + 0.05, 1.6), "painted_metal_grey")  # back panel
    g.v("qcb", (bx - 0.25, y0b + 0.3, 0.9), (bx + 0.05, y0b + 0.5, 1.02), "painted_metal_product")
    place(g.b, "desk_lamp_arm_01", bx + 0.55, y0b + 0.3, 0.9, N, "f1", collide=False, lint=False)
    g.c((bx - 0.85, y0b, 0), (bx + 0.85, y1b, 1.6))
    g.fp("inspection bench", (bx - 0.85, y0b, 0), (bx + 0.85, y1b, 1.6))
    office_chair(g, bx - 0.1, y1b + 0.45, S)
  # surface plate (granite on a steel stand) with a height gauge, for first-article checks
  sx, sy = 5.9, -11.0
  g.v("plate", (sx - 0.75, sy - 0.5, 0), (sx + 0.75, sy + 0.5, 0.65), "painted_metal_grey")
  g.v("plate", (sx - 0.8, sy - 0.55, 0.65), (sx + 0.8, sy + 0.55, 0.85), "granite_cmm")
  g.cylz("plate", sx + 0.3, sy + 0.1, 0.85, 0.88, 0.08, "metal_steel")
  g.cylz("plate", sx + 0.3, sy + 0.1, 0.88, 1.3, 0.015, "metal_steel")
  g.v("plate", (sx + 0.22, sy + 0.02, 1.0), (sx + 0.38, sy + 0.18, 1.08), "metal_dark")
  g.v("plate", (sx - 0.4, sy - 0.2, 0.85), (sx - 0.05, sy + 0.1, 0.97), "painted_metal_product")
  g.c((sx - 0.8, sy - 0.55, 0), (sx + 0.8, sy + 0.55, 0.88))
  g.fp("surface plate", (sx - 0.8, sy - 0.55, 0), (sx + 0.8, sy + 0.55, 1.3))
  # sample shelves against the office return wall
  place(g.b, "steel_frame_shelves_01", -2.45, -13.6, 0, E, "f1", fit=("h", 1.8), label="QC shelves")
  # quarantine pallet in the red bay
  pallet(g, -1.3, -10.6, along_x=True, load="carton", h=0.7, wrapped=False, label="quarantine pallet")
  place(g.b, "WetFloorSign_01", -0.5, -9.9, 0, N, "f1", label="quarantine sign")


def maintenance(g: G, place):
  # workbench + tool chest + shelves + drums along the north wall, west end
  y1 = Y1 - COL_D
  bx0, bx1 = -19.2, -17.0
  g.v("mbench", (bx0, y1 - 0.75, 0.86), (bx1, y1, 0.92), "wood_dark")
  for xx in (bx0 + 0.02, bx1 - 0.06):
    g.v("mbench", (xx, y1 - 0.72, 0), (xx + 0.04, y1 - 0.03, 0.86), "painted_metal_grey")
  g.v("mbench", (bx0, y1 - 0.05, 0.92), (bx1, y1, 1.9), "painted_metal_pegboard")
  g.c((bx0, y1 - 0.75, 0), (bx1, y1, 1.9))
  g.fp("workbench", (bx0, y1 - 0.75, 0), (bx1, y1, 1.9))
  place(g.b, "Drill_01", -18.5, y1 - 0.4, 0.92, S, "f1", collide=False, lint=False)
  place(g.b, "metal_tool_chest", -16.4, y1 - 0.25, 0, S, "f1", label="tool chest")
  place(g.b, "steel_frame_shelves_01", -15.1, y1 - 0.26, 0, S, "f1", fit=("h", 1.8), label="spares shelves")
  place(g.b, "Barrel_02", -13.65, y1 - 0.3, 0, S, "f1", label="drum 1")
  place(g.b, "Barrel_02", -13.65, y1 - 0.85, 0, S, "f1", label="drum 2")
  # spill pallet under the drums
  g.v("spill", (-14.0, y1 - 1.2, 0), (-13.3, y1, 0.12), "painted_metal_yellow")
  # main distribution board + panels on the north wall (keep-clear zone painted in front)
  place(g.b, "utility_box_01", -2.6, Y1 - 0.24, 0.0, S, "f1", label="distribution board")
  place(g.b, "utility_box_01", -1.85, Y1 - 0.24, 0.0, S, "f1", label="distribution board 2")
  # first-aid / fire point on the column at x -4 (north)
  fire_point(g, -4.0 + 0.45, Y1 - 0.12)


def recycling(g: G):
  """Waste / recycling corner (NE): vertical cardboard baler, two mesh cages, wheelie bins."""
  y1 = Y1 - COL_D
  # baler
  bx0, bx1 = 17.0, 18.3
  g.v("baler", (bx0, y1 - 1.0, 0), (bx1, y1 - 0.05, 2.7), "painted_metal_green")
  g.v("baler", (bx0 + 0.1, y1 - 1.012, 0.25), (bx1 - 0.1, y1 - 1.0, 1.3), "painted_metal_dark")  # bale door
  g.v("baler", (bx0 + 0.1, y1 - 1.014, 1.45), (bx1 - 0.1, y1 - 1.004, 2.0), "glass_mesh")  # loading gate
  g.v("baler", (bx1 - 0.35, y1 - 1.13, 1.2), (bx1 - 0.05, y1 - 1.0, 1.55), "painted_metal_grey")  # controls
  g.c((bx0, y1 - 1.13, 0), (bx1, y1 - 0.05, 2.7))
  g.fp("baler", (bx0, y1 - 1.13, 0), (bx1, y1 - 0.05, 2.7))
  # two mesh cages along the east wall
  for k, fill in enumerate(("carton", "carton_white")):
    cy = 12.3 - k * 1.35
    cx0, cx1 = X1 - 0.3 - 1.0, X1 - 0.3
    g.v("cage", (cx0 + 0.05, cy - 0.55, 0.05), (cx1 - 0.05, cy + 0.55, 0.85), fill)
    for (a, b_) in (((cx0, cy - 0.6), (cx1, cy - 0.58)), ((cx0, cy + 0.58), (cx1, cy + 0.6)), ((cx0, cy - 0.6), (cx0 + 0.02, cy + 0.6))):
      g.v("cage", (*a, 0.0), (*b_, 1.2), "glass_mesh")
    for (px, py) in ((cx0, cy - 0.6), (cx0, cy + 0.56), (cx1 - 0.04, cy - 0.6), (cx1 - 0.04, cy + 0.56)):
      g.v("cage", (px, py, 0), (px + 0.04, py + 0.04, 1.22), "painted_metal_yellow")
    g.c((cx0, cy - 0.6, 0), (cx1, cy + 0.6, 1.22))
    g.fp("cage", (cx0, cy - 0.6, 0), (cx1, cy + 0.6, 1.22))
  # wheelie bins (general waste, mixed recycling)
  for k, mat in enumerate(("painted_metal_dark", "painted_metal_tool")):
    x = 15.4 + k * 0.75
    g.v("wbin", (x - 0.3, y1 - 0.75, 0.05), (x + 0.3, y1 - 0.05, 1.0), mat)
    g.v("wbin", (x - 0.32, y1 - 0.8, 1.0), (x + 0.32, y1 - 0.03, 1.06), mat)
    g.c((x - 0.32, y1 - 0.8, 0), (x + 0.32, y1 - 0.03, 1.06))
    g.fp("wheelie bin", (x - 0.32, y1 - 0.8, 0), (x + 0.32, y1 - 0.03, 1.06))


def fire_point(g: G, x, y, wall_axis="x"):
  """Fire extinguisher on a wall bracket with a red sign board above."""
  g.cylz("fire", x, y - 0.1, 0.5, 1.1, 0.085, "painted_metal_red")
  g.cylz("fire", x, y - 0.1, 1.1, 1.18, 0.03, "metal_dark")
  g.v("fire", (x - 0.15, y - 0.02, 1.5), (x + 0.15, y + 0.0, 1.8), "painted_metal_red")
  g.v("fire", (x - 0.1, y - 0.025, 0.0), (x + 0.1, y + 0.0, 0.02), "painted_metal_red")


def wall_details(g: G, place):
  """Small fixtures that make the hall read as real: panels, cameras, extinguishers."""
  # electrical sub-panels on columns (south face of the north columns) and the west wall
  for x in (4.0, 12.0):
    fire_point(g, x - 0.45, Y1 - 0.02)
  for x in (4.0, 12.0):
    place(g.b, "power_box_01", x, -Y1 + COL_D + 0.2, 1.3, N, "f1", collide=False, lint=False)
  place(g.b, "power_box_01", X0 + 0.21, -2.4 + 0.0, 1.3, E, "f1", collide=False, lint=False)
  fire_point_y(g, X0 + 0.02, 1.2)
  fire_point_y(g, X0 + 0.02, -7.0)
  # CCTV cameras high on columns
  for x, y, f in ((-12.0, Y1 - COL_D, S), (12.0, Y1 - COL_D, S), (4.0, -Y1 + COL_D, N)):
    place(g.b, "security_camera_01", x, y + (0.28 if f == N else -0.28), 5.5, f, "f1", collide=False, lint=False)


def fire_point_y(g: G, x, y):
  g.cylz("fire", x + 0.1, y, 0.5, 1.1, 0.085, "painted_metal_red")
  g.cylz("fire", x + 0.1, y, 1.1, 1.18, 0.03, "metal_dark")
  g.v("fire", (x, y - 0.15, 1.5), (x + 0.02, y + 0.15, 1.8), "painted_metal_red")


def flow_rack(g: G, x0, x1, y0, y1):
  """Gravity flow rack (kanban supermarket), pick face toward +x: 3 sloped lanes of blue bins."""
  for xx in (x0, x1 - 0.05):
    for yy in (y0, y1 - 0.05):
      g.v("flow", (xx, yy, 0), (xx + 0.05, yy + 0.05, 2.0), "brushed_metal_frame")
  for yy in (y0, y1 - 0.04):
    g.v("flow", (x0, yy, 1.96), (x1, yy + 0.04, 2.0), "brushed_metal_frame")
  pitch = 0.18  # lanes slope down toward the pick face
  for k, z in enumerate((0.35, 0.95, 1.55)):
    zc = z + 0.0
    L = (x1 - x0) / math.cos(pitch)
    g.vc("flow", ((x0 + x1) / 2, (y0 + y1) / 2, zc), (L / 2, (y1 - y0) / 2 - 0.03, 0.012), "brushed_metal_frame", euler=(0, pitch, 0))
    # bins (two deep), sitting on the sloped lane
    n = int((y1 - y0 - 0.1) / 0.42)
    for i in range(n):
      yc = y0 + 0.08 + 0.21 + i * 0.42
      for j, frac in enumerate((0.27, 0.73)):
        xc = x1 - (x1 - x0) * frac
        zb = zc + 0.012 + (xc - (x0 + x1) / 2) * -math.tan(pitch)
        mat = ("bin_blue", "bin_blue", "bin_yellow", "bin_blue", "bin_red")[(i + k * 2 + j) % 5]
        g.vc("bin", (xc, yc, zb + 0.09), (0.25, 0.18, 0.09), mat, euler=(0, pitch, 0))
    g.v("flow", (x1 - 0.02, y0, zc - 0.12), (x1 + 0.02, y1, zc - 0.05), "carton_label")  # lane label strip
  g.c((x0, y0, 0), (x1 + 0.02, y1, 2.0))
  g.fp("flow rack", (x0, y0, 0), (x1 + 0.02, y1, 2.0))


def agv(g: G, x, y):
  """Parked AGV (low-deck automated cart) in a marked charging bay with a wall charger."""
  g.v("agv", (x - 0.6, y - 0.4, 0.08), (x + 0.6, y + 0.4, 0.33), "painted_metal_machine")
  g.v("agv", (x - 0.6, y - 0.4, 0.03), (x + 0.6, y + 0.4, 0.08), "painted_metal_charcoal")
  g.v("agv", (x - 0.61, y - 0.41, 0.24), (x + 0.61, y + 0.41, 0.27), "painted_metal_accent")
  g.cylz("agv", x + 0.45, y, 0.33, 0.42, 0.05, "metal_dark")  # lidar
  g.v("agv", (x - 0.5, y - 0.3, 0.33), (x + 0.3, y + 0.3, 0.345), "rubber_mat")  # deck mat
  for sx in (-1, 1):
    g.v("agv", (x + sx * 0.61 - 0.005, y - 0.15, 0.12), (x + sx * 0.61 + 0.005, y + 0.15, 0.18), "light_green" if sx > 0 else "light_red")
  g.c((x - 0.62, y - 0.42, 0), (x + 0.62, y + 0.42, 0.45))
  g.fp("AGV", (x - 0.62, y - 0.42, 0), (x + 0.62, y + 0.42, 0.45))


def logistics(g: G, place):
  """Line-side logistics and finished-goods staging that a real plant has in its 'empty' zones."""
  # kanban supermarket: two gravity flow racks against cell 2's east fence, pick face east
  flow_rack(g, -4.4, -3.2, 4.8, 7.4)
  flow_rack(g, -4.4, -3.2, 7.6, 10.2)
  # AGV charging bay (x -2.6 .. -1.0) south of the maintenance / racking crossing
  agv(g, -1.8, 11.5)
  # finished-goods staging grid at the east end, 2 x 3 lanes, wrapped pallets + empty pallet stack
  import random
  rnd = random.Random(11)
  for j, yc in enumerate((4.3, 5.7)):
    for k, xc in enumerate((16.0, 17.3, 18.6)):
      if (j, k) == (1, 2):
        continue
      pallet(g, xc, yc, along_x=True, load=rnd.choice(["carton", "white"]), wrapped=True, h=rnd.choice((1.0, 1.2)), label="FG pallet")
  for k in range(9):
    pallet(g, 18.6, 7.4, along_x=True, z=k * 0.144, collide=False, simple=True)
  g.c((18.0, 7.0, 0), (19.2, 7.8, 9 * 0.144))
  g.fp("empty pallets 2", (18.0, 7.0, 0), (19.2, 7.8, 1.3))
  # first-aid point and an extra extinguisher on the north columns
  fx = -5.0  # first-aid cabinet on the north wall by the maintenance bay
  g.v("firstaid", (fx - 0.2, Y1 - 0.12, 1.3), (fx + 0.2, Y1, 1.75), "painted_metal_firstaid")
  g.v("firstaid", (fx - 0.04, Y1 - 0.125, 1.45), (fx + 0.04, Y1 - 0.12, 1.6), "painted_metal_white")
  g.v("firstaid", (fx - 0.08, Y1 - 0.125, 1.49), (fx + 0.08, Y1 - 0.12, 1.56), "painted_metal_white")
  for x, y0, y1 in ((4.0, Y0, Y0 + 0.46), (12.0, Y0, Y0 + 0.46), (-4.0, Y1 - 0.46, Y1), (-12.0, Y1 - 0.46, Y1)):
    column_guard(g, x, y0, y1)


# =============================================================================================

MATERIALS = {
  # floors
  "asphalt_yard": "0.52 0.52 0.54 1",
  "concrete_apron": "0.7 0.7 0.68 1",
  "concrete_kerb": "0.78 0.78 0.76 1",
  "gravel_strip": "0.72 0.71 0.68 1",
  "epoxy_floor": "0.55 0.58 0.57 1",
  "epoxy_green": "0.42 0.6 0.47 1",
  "epoxy_green_line": "0.3 0.62 0.4 1",
  "epoxy_yellow": "0.95 0.75 0.12 1",
  "epoxy_black": "0.1 0.1 0.1 1",
  "epoxy_white": "0.92 0.92 0.9 1",
  "epoxy_red": "0.8 0.15 0.12 1",
  "carpet_office": "0.5 0.53 0.58 1",
  "vinyl_break": "0.92 0.92 0.9 1",
  # shell
  "wall_paint_plinth": "0.86 0.87 0.88 1",
  "wall_paint_skirt": "0.3 0.31 0.33 1",
  "wall_paint_joint": "0.66 0.68 0.7 1",
  "wall_paint_liner": "0.9 0.91 0.92 1",
  "wall_paint_clad": "0.92 0.93 0.94 1",
  "painted_metal_steel": "0.32 0.4 0.5 1",
  "painted_metal_steel_web": "0.3 0.38 0.48 1",
  "painted_metal_truss": "0.86 0.87 0.88 1",
  "painted_metal_roof": "0.78 0.8 0.82 1",
  "painted_metal_dark": "0.22 0.23 0.25 1",
  "painted_metal_grey": "0.62 0.64 0.67 1",
  "painted_metal_white": "0.92 0.92 0.91 1",
  "painted_metal_shutter": "0.74 0.76 0.78 1",
  "painted_metal_shutter_dark": "0.5 0.52 0.55 1",
  "painted_metal_leveler": "0.36 0.37 0.39 1",
  "light_skylight": "0.78 0.82 0.86 1",
  "light_highbay": "1 0.98 0.94 1",
  "brushed_metal_duct": "0.85 0.86 0.88 1",
  "glass_window": "0.8 0.9 0.95 0.25",
  "glass_office": "0.82 0.9 0.95 0.2",
  # safety / equipment colours
  "painted_metal_yellow": "0.95 0.75 0.15 1",
  "painted_metal_black": "0.12 0.12 0.13 1",
  "painted_metal_red": "0.78 0.12 0.1 1",
  "painted_metal_redlamp": "0.85 0.15 0.12 1",
  "painted_metal_amber": "0.95 0.6 0.1 1",
  "painted_metal_green": "0.35 0.55 0.45 1",
  "painted_metal_machine": "0.93 0.93 0.92 1",
  "painted_metal_charcoal": "0.2 0.21 0.23 1",
  "painted_metal_accent": "0.08 0.52 0.58 1",
  "trim_accent": "0.08 0.52 0.58 1",  # untextured (unknown prefix): office partition stripe
  "trim_dark": "0.22 0.23 0.25 1",  # untextured: office partition base band + skirting
  "painted_metal_sign": "0.1 0.18 0.36 1",
  "painted_metal_firstaid": "0.1 0.55 0.3 1",
  "painted_metal_pcb": "0.12 0.4 0.22 1",
  "painted_metal_drum": "0.16 0.3 0.55 1",
  "painted_metal_drum_rib": "0.12 0.24 0.45 1",
  "painted_metal_robot": "0.95 0.48 0.12 1",
  "painted_metal_robot2": "0.95 0.75 0.15 1",
  "painted_metal_product": "0.55 0.58 0.62 1",
  "painted_metal_tool": "0.15 0.35 0.65 1",
  "painted_metal_benchtop": "0.52 0.6 0.66 1",
  "painted_metal_pegboard": "0.6 0.64 0.66 1",
  "painted_metal_counter": "0.25 0.26 0.28 1",
  "painted_metal_upright": "0.22 0.34 0.55 1",
  "painted_metal_beam": "0.95 0.45 0.1 1",
  "glass_mesh": "0.15 0.16 0.17 0.45",
  "glass_poly": "0.9 0.93 0.94 0.12",
  "glass_vision": "0.3 0.36 0.42 0.6",
  "glass_wrap": "0.92 0.94 0.96 0.3",
  "light_green": "0.2 0.9 0.35 1",
  "light_red": "0.95 0.2 0.15 1",
  "light_amber": "1 0.6 0.1 1",
  "light_exit": "0.15 0.8 0.35 1",
  "light_task": "1 0.98 0.94 1",
  "light_screen": "0.35 0.5 0.62 1",
  "light_screen_dim": "0.15 0.2 0.26 1",
  "light_panel": "1 0.98 0.94 1",
  "light_cnc": "0.55 0.6 0.62 1",
  "brushed_metal_frame": "0.86 0.87 0.89 1",
  "brushed_metal_top": "0.9 0.9 0.9 1",
  "brushed_metal_fridge": "0.9 0.9 0.9 1",
  "brushed_metal_cmm": "0.88 0.89 0.9 1",
  "granite_cmm": "0.3 0.3 0.32 1",
  "belt_rubber": "0.13 0.13 0.14 1",
  "rubber_mat": "0.1 0.1 0.1 1",
  "rubber_tyre": "0.07 0.07 0.07 1",
  "bin_blue": "0.15 0.35 0.7 1",
  "bin_red": "0.75 0.2 0.15 1",
  "bin_yellow": "0.88 0.72 0.2 1",
  "metal_dark": "0.1 0.1 0.11 1",
  "metal_steel": "0.6 0.62 0.64 1",
  "leather_seat": "0.15 0.15 0.16 1",
  "wood_pallet": "0.86 0.76 0.6 1",
  "wood_pallet_dark": "0.74 0.63 0.48 1",
  "wood_dark": "0.62 0.46 0.34 1",
  "carton": "0.72 0.56 0.38 1",
  "carton_white": "0.9 0.88 0.84 1",
  "carton_seam": "0.6 0.46 0.3 1",
  "carton_wrap": "0.78 0.64 0.48 1",
  "carton_white_wrap": "0.93 0.92 0.9 1",
  "carton_label": "0.96 0.96 0.95 1",
  "carton_tape": "0.82 0.7 0.5 1",
  "plastic_crate": "0.2 0.38 0.62 1",
  "plastic_crate_rim": "0.15 0.3 0.52 1",
  # office
  "office_wall": "0.93 0.93 0.91 1",  # untextured on purpose: the plaster set reads as concrete
  "office_ceiling": "0.96 0.96 0.95 1",
  "light_oak_desk": "1 1 1 1",
  "light_oak_bench": "0.95 0.95 0.93 1",
  "fabric_blind": "0.88 0.88 0.86 1",
  "fabric_pinboard": "0.62 0.48 0.34 1",
  "light_oak_door": "0.95 0.95 0.95 1",
  "fabric_chair": "0.2 0.22 0.25 1",
  "cabinet_kitchen": "0.9 0.9 0.88 1",
  "collider": "0 0 0 0.002",
}


def _check_compiles(path: Path) -> None:
  """Compile the MJCF (without the robot include) so bad geoms fail the build, not the browser."""
  try:
    import mujoco
  except ImportError:
    return
  xml = path.read_text(encoding="utf-8").replace('<include file="robot.xml"/>', "")
  m = mujoco.MjModel.from_xml_string(xml)
  thin = [i for i in range(m.ngeom) if m.geom_size[i][: (3 if m.geom_type[i] == 6 else 1)].min() <= 0]
  assert not thin, f"degenerate geoms: {thin[:5]}"


def build_factory() -> None:
  WALLS.clear()
  b = SceneBuilder(SID)
  for k, v in MATERIALS.items():
    b.mat(k, v)
  out = OUT / SID
  props_dir = out / "props"
  props = PropLibrary(None, props_dir, models=props_dir)
  place = props.place_model
  g = G(b, props)
  world = '    <geom name="ground" type="plane" size="60 60 0.1" material="asphalt_yard" group="0"/>\n'

  shell(g)
  shell_finish(g)
  roof(g)
  floor(g)
  offices(g, place)
  assembly_line(g, place)
  packing_and_loading(g, place)
  robot_cells(g, place)
  racking(g)
  qc_area(g, place)
  maintenance(g, place)
  wall_details(g, place)
  recycling(g)
  logistics(g, place)

  # outside: truck apron in front of the docks and a footpath to the office entrance (visual)
  g.v("yard", (X1 + WT, -16.0, 0), (X1 + 14.0, 1.5, 0.004), "concrete_apron")
  for a, b_, h, _ in DOORS_E:  # truck lane lines between the docks
    for yy in (a - 0.3, b_ + 0.3):
      g.v("yard", (X1 + WT + 1.0, yy - 0.06, 0.004), (X1 + 13.0, yy + 0.06, 0.007), "epoxy_white")
  # gravel strip + kerb round the other walls
  for lo, hi in (((X0 - WT - 1.0, Y0 - WT - 1.0, 0), (X1 + WT, Y0 - WT, 0.01)),
                 ((X0 - WT - 1.0, Y1 + WT, 0), (X1 + WT + 1.0, Y1 + WT + 1.0, 0.01)),
                 ((X0 - WT - 1.0, Y0 - WT, 0), (X0 - WT, Y1 + WT, 0.01))):
    g.v("yard", lo, hi, "gravel_strip")
  for lo, hi in (((X0 - WT - 1.15, Y0 - WT - 1.15, 0), (X1 + WT, Y0 - WT - 1.0, 0.12)),
                 ((X0 - WT - 1.15, Y1 + WT + 1.0, 0), (X1 + WT + 1.15, Y1 + WT + 1.15, 0.12)),
                 ((X0 - WT - 1.15, Y0 - WT - 1.15, 0), (X0 - WT - 1.0, Y1 + WT + 1.15, 0.12)),
                 ((X1 + WT, Y1 + WT - 0.0, 0), (X1 + WT + 1.15, Y1 + WT + 1.15, 0.12))):
    g.v("yard", lo, hi, "concrete_kerb")

  issues = lint_overlaps(props.footprints, WALLS)
  for msg in issues:
    print("  LINT", msg)
  props.copy()
  b.write(out, extra_world=world)
  _check_compiles(out / "scene.xml")

  # ---------------------------------------------------------------------------------------
  # regions + labels
  # ---------------------------------------------------------------------------------------
  def rect(x0, y0, x1, y1):
    return [[round(x0, 3), round(y0, 3)], [round(x1, 3), round(y0, 3)], [round(x1, 3), round(y1, 3)], [round(x0, 3), round(y1, 3)]]

  def reg(id_, label, poly, wp, yaw, tags, pin=None):
    return dict(id=id_, label=label, floor="f1", polygon=poly, waypoint=dict(x=wp[0], y=wp[1], yaw=round(yaw, 4)), tags=tags,
                _pin=pin or wp)

  cell_aisle = [[-20, 3], [-3, 3], [-3, 10.5], [-4.5, 10.5], [-4.5, 4.5], [-10.5, 4.5], [-10.5, 10.5], [-12.5, 10.5],
                [-12.5, 4.5], [-18.5, 4.5], [-18.5, 10.5], [-20, 10.5]]
  regions = [
    reg("open_office", "Open-plan office", rect(X0, Y0, -12.0, OFF_Y), (-16.0, -11.5), S, ["room", "office"], (-16.0, -11.5)),
    reg("meeting_room", "Meeting room", rect(-12.0, Y0, -8.0, OFF_Y), (-10.0, -10.0), S, ["room", "office"], (-10.0, -12.0)),
    reg("break_room", "Break room", rect(-8.0, Y0, OFF_X1, OFF_Y), (-5.6, -12.2), S, ["room", "kitchen"], (-6.0, -12.0)),
    reg("qc_area", "Quality control", rect(-3.0, Y0, 8.6, OFF_Y), (4.6, -11.0), S, ["room", "inspection"], (2.8, -12.0)),
    reg("forklift_bay", "Forklift parking", rect(8.6, Y0, 13.0, OFF_Y), (11.0, -10.0), S, ["parking"], (10.8, -12.6)),
    reg("main_aisle", "Main aisle", rect(X0, OFF_Y, 13.0, AISLE_Y[1]), (-8.0, -6.3), E, ["corridor", "aisle"], (-4.3, -6.6)),
    reg("assembly_line", "Assembly line", rect(X0, AISLE_Y[1], 7.0, 0.0), (-4.3, -1.0), N, ["room", "production"], (-10.0, -2.4)),
    reg("packing", "Packing", rect(7.0, AISLE_Y[1], 13.0, 0.0), (11.0, -2.4), E, ["room", "production"], (10.0, -2.4)),
    reg("loading_bay", "Loading bay", rect(13.0, Y0, X1, 0.0), (14.8, -5.0), E, ["room", "logistics"], (16.5, -7.5)),
    reg("north_aisle", "North aisle", rect(X0, 0.0, X1, 3.0), (-4.0, 1.5), E, ["corridor", "aisle"], (0.0, 1.5)),
    reg("cell_aisle", "Robot cell aisle", cell_aisle, (-11.5, 3.75), E, ["corridor"], (-11.5, 3.8)),
    reg("robot_cell_1", "Robot cell 1 (palletising)", rect(CELLS[0][0], CELL_Y[0], CELLS[0][1], CELL_Y[1]), (-15.5, 6.0), N,
        ["room", "robot_cell", "restricted"], (-15.5, 7.5)),
    reg("robot_cell_2", "Robot cell 2 (machine tending)", rect(CELLS[1][0], CELL_Y[0], CELLS[1][1], CELL_Y[1]), (-8.6, 6.0), N,
        ["room", "robot_cell", "restricted"], (-7.5, 7.5)),
    reg("maintenance", "Maintenance bay", rect(X0, 10.5, -3.0, Y1), (-15.0, 12.0), N, ["room", "workshop"], (-15.5, 12.8)),
    reg("racking", "Pallet racking", rect(-3.0, 3.0, X1, Y1), (17.5, 9.0), N, ["room", "storage"], (8.0, 11.9)),
  ]
  door = lambda a, b_, p, **kw: dict(**{"from": a, "to": b_}, type=kw.pop("type", "door"), point=[round(p[0], 3), round(p[1], 3)],
                                     traversable=kw.pop("traversable", True), **kw)
  connections = [
    door("main_aisle", "open_office", (-14.9, OFF_Y)),
    door("main_aisle", "meeting_room", (-10.9, OFF_Y)),
    door("main_aisle", "break_room", (-6.9, OFF_Y)),
    door("main_aisle", "qc_area", (2.8, OFF_Y), type="open"),
    door("main_aisle", "forklift_bay", (10.8, OFF_Y), type="open"),
    door("main_aisle", "assembly_line", (-18.8, AISLE_Y[1]), type="open"),
    door("main_aisle", "packing", (10.0, AISLE_Y[1]), type="open"),
    door("main_aisle", "loading_bay", (13.0, -6.3), type="open"),
    door("forklift_bay", "loading_bay", (13.0, -10.0), type="open"),
    door("assembly_line", "north_aisle", (-18.8, 0.0), type="open"),
    door("assembly_line", "north_aisle", (-4.3, 0.0), type="open", note="pedestrian crossing through the line gap (x -5.0 .. -3.6)"),
    door("packing", "north_aisle", (10.0, 0.0), type="open"),
    door("loading_bay", "north_aisle", (16.5, 0.0), type="open"),
    door("north_aisle", "cell_aisle", (-11.5, 3.0), type="open"),
    door("north_aisle", "racking", (0.0, 3.0), type="open"),
    door("cell_aisle", "maintenance", (-11.5, 10.5), type="open"),
    door("cell_aisle", "racking", (-3.0, 3.8), type="open"),
    door("maintenance", "racking", (-3.0, 12.5), type="open"),
    door("cell_aisle", "robot_cell_1", (CELLS[0][0] + 0.95, CELL_Y[0]), traversable=False, note="guard door, interlocked and closed"),
    door("cell_aisle", "robot_cell_2", (CELLS[1][0] + 0.95, CELL_Y[0]), traversable=False, note="guard door, interlocked and closed"),
  ]
  pins = [(r["id"], r["label"], r["_pin"], r["tags"]) for r in regions]
  for r in regions:
    r.pop("_pin")
  regions_doc = {
    "format": "robot-playground/regions@1",
    "scene": SID,
    "frame": "world",
    "units": "meters",
    "source": "Generic light-manufacturing hall built for this project (see tools/model-prep/attribution/factory.md)",
    "floors": [{"id": "f1", "label": "Factory floor", "z": 0.0}],
    "regions": regions,
    "connections": connections,
  }
  write_atomic(out / "regions.json", json.dumps(regions_doc, indent=2))
  labels = {
    "format": "robot-playground/labels@1",
    "scene": SID,
    "source": "Operator name pins: one point (roughly the middle of the room) and a name per room, placed on the robot's map. "
              "Room extents and doorways are worked out from the SLAM map at run time (src/agent/roomMap.ts).",
    "floor_labels": {"f1": "Factory floor"},
    "floors": {"f1": [{"id": i, "label": l, "point": [round(p[0], 2), round(p[1], 2)], "tags": t} for i, l, p, t in pins]},
  }
  write_atomic(out / "labels.json", json.dumps(labels, indent=1))

  # ---------------------------------------------------------------------------------------
  # scene.json (lighting: windowless-feel hall lit by high bays; no sun, sky behind the glazing)
  # ---------------------------------------------------------------------------------------
  # point lights only (rect area lights are far too costly per pixel for a 40 x 30 m hall: the
  # software renderer could not draw a frame in 30 s with 10 of them). 6 high-bay groups + 2 office.
  lights = []
  for x in (-13.0, 0.0, 13.0):
    for y in (-4.0, 8.0):
      lights.append({"type": "point", "pos": [x, y, 7.8], "color": "#f4f7ff", "intensity": 32, "distance": 0})
  lights += [
    {"type": "point", "pos": [-15.0, -12.0, 2.85], "color": "#fff3e6", "intensity": 7, "distance": 9},
    {"type": "point", "pos": [-7.0, -12.0, 2.85], "color": "#fff3e6", "intensity": 6, "distance": 7},
  ]
  spawn = {"pos": [-9.0, -6.3, 0], "yaw": 0.0}  # follow camera (6 m behind) stays inside the hall
  scene = {
    "id": SID,
    "mjcf": "scene.xml",
    "assets": [],
    "regions": "regions.json",
    "spawn": {"g1": spawn, "go2": spawn},
    "camera": {"distance": 6.0, "height": 4.5},
    # soft, cool, high "skylight" sun: gives the contact shadows the point lights can't afford
    "sun": {"intensity": 1.0, "color": "#eef4ff"},
    "sky": True,
    "exposure": 1.0,
    "ambient": 1.4,
    "lights": lights,
    "props": b.props,
    "decor": [],
  }
  write_atomic(out / "scene.json", json.dumps(scene, indent=1))
  size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file() and "maps" not in p.parts)
  ncol = sum(1 for gg in b.geoms if 'contype="0"' not in gg)
  print(f"factory: {len(b.geoms)} geoms ({ncol} colliding), {len(b.props)} props ({len(props.used_models)} models), "
        f"{size / 1e6:.1f} MB, {len(regions)} regions, {len(issues)} lint issues")


if __name__ == "__main__":
  build_factory()
