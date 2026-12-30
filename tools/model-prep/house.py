"""House scene: a contemporary two-storey family house (scenes-v2 rebuild).

Run via:  uv run python scenes.py --only house

Footprint 12.0 m x 11.0 m (x [-6, 6], y [-5.5, 5.5]); street at -y. World frame: +x = plan right,
+y = toward the back garden. Layout modelled on current Australian / NZ / US volume-builder
two-storey plans (see attribution/house.md): entry hall with a straight stair, front study,
powder room + laundry off the hall, front living room, and a full-width open kitchen / dining /
family space across the back that opens onto the garden. Upstairs: master suite (walk-in robe +
ensuite) on the right, two bedrooms on the left, family bathroom, landing and a homework nook.

Style: warm contemporary (pale oak floors, warm-white walls, black window frames, white
handleless kitchen with an oak island, charcoal / oatmeal fabrics, cognac and black leather).
Furniture: CC0 Poly Haven glTF where a modern model exists (props/<id>/, visual + invisible box
collider); everything else (kitchen, beds, sofa, tables, bathrooms, wardrobes) is built from
primitives with the contract materials.
"""

from __future__ import annotations

import json
import math
import shutil

from scene_lib import OUT, PropLibrary, SceneBuilder, lint_overlaps, write_atomic

PI = math.pi
E, N, W_, S = 0.0, PI / 2, PI, -PI / 2  # facing directions (world): +x, +y, -x, -y

H1 = 2.8  # ground-floor wall height (meets the slab underside)
F2 = 3.0  # upper floor level
SLAB = 0.2
H2 = 2.6  # upper wall height (no roof: the camera looks in from above)
TE = 0.1  # exterior wall half thickness
TI = 0.06  # interior wall half thickness

# Opening kinds: (sill, head). door / open have no sill.
OPEN = {"door": (0.0, 2.1), "front": (0.0, 2.3), "open": (0.0, 2.4), "window": (0.9, 2.3), "tall": (0.3, 2.4),
        "kitchen": (1.05, 2.2), "high": (1.5, 2.2), "slider": (0.0, 2.4)}

XL, XR, YF, YB = -6.0, 6.0, -5.5, 5.5
# ground floor plan lines
XH = -2.6  # study, powder | hall
XLP = -3.9  # laundry | powder
YST = -1.8  # study | laundry, powder
YR = 0.2  # front band | open-plan back band
XLV = 0.5  # hall / stair | living ; upstairs void | master
STAIR_X0, STAIR_X1 = -0.5, XLV - TI  # flight between the hall walkway and the living-room wall
STAIR_Y0, STEPS, RISE, RUN = -4.15, 14, 0.2, 0.25  # 14 treads + the landing riser = 15 risers
STAIR_Y1 = STAIR_Y0 + STEPS * RUN  # -0.65: top riser / landing edge
# regions.json note on the stair connection (results: NOTES.md "Multi-floor navigation")
STAIR_NOTE = ("Straight flight, 15 risers of 0.2 m, 0.25 m treads with a 2 cm nosing. traversable is false because not every "
              "locomotion policy can climb it; the classical navigator plans through it when the active policy is stair-capable "
              "(catalog.ts `stairs`: Go2 MoE-CTS, G1 FPM), using the entry/exit poses in `stairs`.")
# upper floor plan lines
YC0, YC1 = STAIR_Y1, 0.95  # landing corridor
XB3 = -2.0  # bedroom 3 | nook
XRB = 3.0  # walk-in robe | ensuite
XLN = -4.2  # bed-2 robe | corridor
XBA = -0.56  # bathroom | stair void

WALLS: list[dict] = []
CAP = "wall_cap"


# =============================================================================================
# Walls, windows, doors
# =============================================================================================

def _box(b, name, lo, hi, mat, **kw):
  b.box_minmax(name, lo, hi, mat, **kw)


def _seg(b, name, axis, a0, a1, t0, t1, z0, z1, mat, floor, collide=True, lint=True):
  """Box spanning [a0,a1] along the wall axis and [t0,t1] across it."""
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


def wall(b, floor, axis, c, a0, a1, ops=(), ext=0, mat="paint_white", outer="facade", h=None):
  """Wall along `axis` ('x': runs along x at y=c; 'y': along y at x=c) from a0 to a1.

  ops: (s0, s1, kind) openings, kinds in OPEN. ext: 0 = interior (one box, `mat` both sides);
  +1/-1 = exterior wall whose outside faces +/- the cross axis (outer layer `outer`, inner `mat`)."""
  z0 = F2 if floor == "f2" else 0.0
  h = h or (H2 if floor == "f2" else H1)
  name = f"{floor}_wall"
  if ext:
    layers = [(c, c + ext * TE, outer), (c - ext * TE, c, mat)]
    t_lo, t_hi = c - TE, c + TE
  else:
    layers = [(c - TI, c + TI, mat)]
    t_lo, t_hi = c - TI, c + TI
  cuts = sorted(ops)
  for t0, t1, m in layers:
    pos = a0
    for s0, s1, kind in cuts:
      sill, head = OPEN[kind]
      _seg(b, name, axis, pos, s0, t0, t1, z0, z0 + h, m, floor)
      _seg(b, name, axis, s0, s1, t0, t1, z0 + head, z0 + h, m, floor, lint=False)
      if sill > 0:
        _seg(b, name, axis, s0, s1, t0, t1, z0, z0 + sill, m, floor)
      pos = s1
    _seg(b, name, axis, pos, a1, t0, t1, z0, z0 + h, m, floor)
  # crisp plan-view cap over the full wall thickness
  _seg(b, f"{floor}_cap", axis, a0, a1, t_lo - 0.002, t_hi + 0.002, z0 + h, z0 + h + 0.012, CAP, floor, collide=False)
  for s0, s1, kind in cuts:
    sill, head = OPEN[kind]
    if kind in ("window", "tall", "kitchen", "high"):
      glazing(b, floor, axis, c, s0, s1, z0 + sill, z0 + head, frosted=(kind == "high"))
      # window board inside
      if sill > 0.2:
        inner = c - ext * TE if ext else c
        side = -ext if ext else 1
        _seg(b, f"{floor}_win", axis, s0, s1, inner, inner + side * 0.04, z0 + sill - 0.03, z0 + sill, "cabinet_white", floor, collide=False)
    elif kind == "slider":
      slider(b, floor, axis, c, s0, s1, z0, z0 + head)


def glazing(b, floor, axis, c, s0, s1, z0, z1, frosted=False, collide=True):
  """Black aluminium frame + glass pane (+ an invisible collider so robots can't walk through)."""
  pre = f"{floor}_win"
  fw = 0.045
  glass = "glass_frosted_win" if frosted else "glass_win"
  _seg(b, pre, axis, s0, s1, c - 0.008, c + 0.008, z0, z1, glass, floor, collide=False, lint=False)
  for a in (s0, s1 - fw):
    _seg(b, pre, axis, a, a + fw, c - 0.03, c + 0.03, z0, z1, "metal_frame", floor, collide=False, lint=False)
  for z in (z0, z1 - fw):
    _seg(b, pre, axis, s0, s1, c - 0.03, c + 0.03, z, z + fw, "metal_frame", floor, collide=False, lint=False)
  if s1 - s0 > 1.5:  # mullion
    m = (s0 + s1) / 2
    _seg(b, pre, axis, m - 0.02, m + 0.02, c - 0.03, c + 0.03, z0, z1, "metal_frame", floor, collide=False, lint=False)
  if collide:
    lo_t, hi_t = c - 0.02, c + 0.02
    if axis == "x":
      b.box_minmax(f"{floor}_glasscol", (s0, lo_t, z0), (s1, hi_t, z1), "collider", group=1)
    else:
      b.box_minmax(f"{floor}_glasscol", (lo_t, s0, z0), (hi_t, s1, z1), "collider", group=1)


def slider(b, floor, axis, c, s0, s1, z0, z1):
  """Sliding glass door: the low half is a fixed pane, the high half stands open (walkable)."""
  mid = (s0 + s1) / 2
  glazing(b, floor, axis, c - 0.03, s0, mid + 0.05, z0, z1)  # fixed pane
  glazing(b, floor, axis, c + 0.03, s0 + 0.05, mid, z0, z1, collide=False)  # open leaf parked behind it
  _seg(b, f"{floor}_win", axis, s0, s1, c - TE, c + TE, z0, z0 + 0.012, "metal_frame", floor, collide=False, lint=False)


def door(b, props, floor, axis, c, s0, s1, side, hinge="lo", label="door", park=False):
  """Open door leaf (white, recessed panel line, black lever handle on a rose), swung into `side`.

  park=False: leaf stands at 90 deg against one jamb. park=True: leaf swung right round (~175 deg)
  and lying flat against the wall face beside the opening, on the hinge side, so it does not
  screen the room from the doorway."""
  z0 = F2 if floor == "f2" else 0.0
  w = s1 - s0 - 0.06
  pre = f"{floor}_door"
  if park:
    # leaf along the wall axis, 2 cm off the wall face
    a0 = s0 - 0.02 - w if hinge == "lo" else s1 + 0.02
    a1 = a0 + w
    t0, t1 = c + side * (TI + 0.012), c + side * (TI + 0.052)
    _seg(b, pre, axis, a0, a1, t0, t1, z0, z0 + 2.04, "cabinet_door", floor, lint=False)
    tf = t1 + side * 0.002  # visible face
    for zz in (0.35, 1.25):  # shallow panel grooves
      _seg(b, pre, axis, a0 + 0.12, a1 - 0.12, tf - 0.002, tf + 0.002, z0 + zz, z0 + zz + 0.006, "cabinet_groove", floor, collide=False, lint=False)
    ah = a0 + 0.08 if hinge == "lo" else a1 - 0.08  # handle at the free edge
    _seg(b, pre, axis, ah - 0.03, ah + 0.03, tf, tf + side * 0.01, z0 + 0.97, z0 + 1.03, "metal_frame", floor, collide=False, lint=False)
    lv0, lv1 = (ah, ah + 0.13) if hinge == "lo" else (ah - 0.13, ah)
    _seg(b, pre, axis, lv0, lv1, tf + side * 0.04, tf + side * 0.06, z0 + 0.99, z0 + 1.01, "metal_frame", floor, collide=False, lint=False)
    _seg(b, pre, axis, ah - 0.008, ah + 0.008, tf, tf + side * 0.05, z0 + 0.992, z0 + 1.008, "metal_frame", floor, collide=False, lint=False)
    if axis == "x":
      cx, cy, hx, hy = (a0 + a1) / 2, (t0 + t1) / 2, w / 2, 0.03
    else:
      cx, cy, hx, hy = (t0 + t1) / 2, (a0 + a1) / 2, 0.03, w / 2
    props.footprints.append(dict(name=label, floor=floor, cx=cx, cy=cy, hx=hx, hy=hy, yaw=0.0, z0=z0, z1=z0 + 2.0))
    return
  a = s0 + 0.02 if hinge == "lo" else s1 - 0.06
  t0 = c + side * (TI + 0.005)
  t1 = c + side * (TI + 0.005 + w)
  _seg(b, pre, axis, a, a + 0.04, t0, t1, z0, z0 + 2.04, "cabinet_door", floor, lint=False)
  for zz in (0.35, 1.25):  # shallow panel grooves on both faces
    _seg(b, pre, axis, a - 0.002, a + 0.042, t0 + side * 0.12, t1 - side * 0.12, z0 + zz, z0 + zz + 0.006, "cabinet_groove", floor, collide=False, lint=False)
  hz = z0 + 1.0
  tm = t1 - side * 0.08
  # lever handles: rose + horizontal bar pointing toward the hinge, both faces
  for f_ in (-1, 1):
    fa = a + 0.02 + f_ * 0.02
    _seg(b, pre, axis, min(fa, fa + f_ * 0.012), max(fa, fa + f_ * 0.012), tm - 0.03, tm + 0.03, hz - 0.03, hz + 0.03, "metal_frame", floor, collide=False, lint=False)
    fb = fa + f_ * 0.055
    _seg(b, pre, axis, min(fb, fb + f_ * 0.02), max(fb, fb + f_ * 0.02), min(tm, tm - side * 0.13), max(tm, tm - side * 0.13), hz - 0.01, hz + 0.01, "metal_frame", floor, collide=False, lint=False)
    _seg(b, pre, axis, min(fa, fb), max(fa, fb), tm - 0.008, tm + 0.008, hz - 0.008, hz + 0.008, "metal_frame", floor, collide=False, lint=False)
  if axis == "x":
    cx, cy, hx, hy = a + 0.02, (t0 + t1) / 2, 0.03, abs(t1 - t0) / 2
  else:
    cx, cy, hx, hy = (t0 + t1) / 2, a + 0.02, abs(t1 - t0) / 2, 0.03
  props.footprints.append(dict(name=label, floor=floor, cx=cx, cy=cy, hx=hx, hy=hy, yaw=0.0, z0=z0, z1=z0 + 2.0))


# =============================================================================================
# Primitive furniture and fixtures
# =============================================================================================

def zf(floor):
  return F2 if floor == "f2" else 0.0


def fp(props, name, floor, x0, y0, x1, y1, h, group=None):
  z0 = zf(floor)
  props.footprints.append(dict(name=name, floor=floor, cx=(x0 + x1) / 2, cy=(y0 + y1) / 2, hx=(x1 - x0) / 2,
                               hy=(y1 - y0) / 2, yaw=0.0, z0=z0, z1=z0 + h, group=group))


def col(b, floor, x0, y0, x1, y1, h, z=0.0):
  z0 = zf(floor) + z
  b.box_minmax(f"{floor}_prop", (x0, y0, z0), (x1, y1, z0 + h), "collider", group=1)


def tbox(b, prefix, center, half, mat, yaw=0.0, pitch=0.0):
  """Visual box yawed about z, then tilted about its own y axis (pitch > 0 tips local +z toward local +x)."""
  b._n += 1
  cz, sz = math.cos(yaw / 2), math.sin(yaw / 2)
  cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
  q = (cz * cp, -sz * sp, cz * sp, sz * cp)
  b.geoms.append(
    f'    <geom name="{prefix}_{b._n}" type="box" pos="{center[0]:.3f} {center[1]:.3f} {center[2]:.3f}" '
    f'size="{half[0]:.3f} {half[1]:.3f} {half[2]:.3f}" quat="{q[0]:.4f} {q[1]:.4f} {q[2]:.4f} {q[3]:.4f}" '
    f'material="{mat}" group="0" contype="0" conaffinity="0"/>')


def sphere(b, prefix, center, r, mat):
  b._n += 1
  b.geoms.append(f'    <geom name="{prefix}_{b._n}" type="sphere" pos="{center[0]:.3f} {center[1]:.3f} {center[2]:.3f}" '
                 f'size="{r:.3f}" material="{mat}" group="0" contype="0" conaffinity="0"/>')


def local(x, y, face):
  """(along, across) -> world for a piece whose front faces `face` (along = toward the front)."""
  c, s = math.cos(face), math.sin(face)
  return lambda a, d=0.0: (x + c * a - s * d, y + s * a + c * d)


def rug(b, floor, x0, y0, x1, y1, mat="fabric_rug"):
  z0 = zf(floor)
  _box(b, f"{floor}_rug", (x0, y0, z0 + 0.006), (x1, y1, z0 + 0.016), mat, collide=False)


def grooves(b, floor, x0, y0, x1, y1, z0, z1, front, pitch=0.6, mat="cabinet_groove"):
  """Thin shadow-gap lines on a cabinet front (`front` in +x,-x,+y,-y) every `pitch` metres."""
  pre = f"{floor}_kitchen"
  if front in ("+y", "-y"):
    yy = y1 if front == "+y" else y0
    n = max(1, round((x1 - x0) / pitch))
    for i in range(1, n):
      x = x0 + (x1 - x0) * i / n
      _box(b, pre, (x - 0.004, yy - 0.003, z0), (x + 0.004, yy + 0.003, z1), mat, collide=False)
  else:
    xx = x1 if front == "+x" else x0
    n = max(1, round((y1 - y0) / pitch))
    for i in range(1, n):
      y = y0 + (y1 - y0) * i / n
      _box(b, pre, (xx - 0.003, y - 0.004, z0), (xx + 0.003, y + 0.004, z1), mat, collide=False)


def base_run(b, props, floor, x0, y0, x1, y1, front, label, body="cabinet_white", top="quartz_top", group=None):
  """Handleless base cabinets (0.1 kick, body to 0.88, 4 cm worktop to 0.92)."""
  z0 = zf(floor)
  pre = f"{floor}_kitchen"
  inset = {"+x": (0, 0, -0.06, 0), "-x": (0.06, 0, 0, 0), "+y": (0, 0, 0, -0.06), "-y": (0, 0.06, 0, 0)}[front]
  _box(b, pre, (x0 + inset[0], y0 + inset[1], z0), (x1 + inset[2], y1 + inset[3], z0 + 0.1), "kick_dark", collide=False)
  _box(b, pre, (x0, y0, z0 + 0.1), (x1, y1, z0 + 0.88), body)
  _box(b, pre, (x0 - 0.01, y0 - 0.01, z0 + 0.88), (x1 + 0.01, y1 + 0.01, z0 + 0.92), top, collide=False)
  grooves(b, floor, x0, y0, x1, y1, z0 + 0.1, z0 + 0.88, front)
  # drawer line
  if front in ("+y", "-y"):
    yy = y1 if front == "+y" else y0
    _box(b, pre, (x0, yy - 0.003, z0 + 0.68), (x1, yy + 0.003, z0 + 0.688), "cabinet_groove", collide=False)
  else:
    xx = x1 if front == "+x" else x0
    _box(b, pre, (xx - 0.003, y0, z0 + 0.68), (xx + 0.003, y1, z0 + 0.688), "cabinet_groove", collide=False)
  fp(props, label, floor, x0, y0, x1, y1, 0.92, group)


def tall_unit(b, props, floor, x0, y0, x1, y1, front, label, mat="cabinet_white", h=2.3):
  z0 = zf(floor)
  _box(b, f"{floor}_kitchen", (x0, y0, z0), (x1, y1, z0 + h), mat)
  if mat.startswith("cabinet"):
    grooves(b, floor, x0, y0, x1, y1, z0 + 0.05, z0 + h - 0.02, front, pitch=0.6)
  fp(props, label, floor, x0, y0, x1, y1, h)


def tap(b, floor, x, y, face):
  z0 = zf(floor)
  at = local(x, y, face)
  b.cyl(f"{floor}_tap", (x, y, z0 + 1.07), 0.014, 0.15, "metal_chrome", collide=False)
  b.box(f"{floor}_tap", (*at(0.09), z0 + 1.21), (0.1, 0.012, 0.012), "metal_chrome", yaw=face, collide=False)


def sink(b, floor, x, y, face, w=0.7, d=0.42, ztop=0.92):
  z0 = zf(floor)
  b.box(f"{floor}_sink", (x, y, z0 + ztop + 0.002), (d / 2, w / 2, 0.003), "brushed_metal_sink", yaw=face, collide=False)
  b.box(f"{floor}_sink", (x, y, z0 + ztop + 0.004), (d / 2 - 0.03, w / 2 - 0.03, 0.002), "metal_dark", yaw=face, collide=False)
  bx, by = local(x, y, face)(-d / 2 - 0.04)
  tap(b, floor, bx, by, face)


def table(b, props, floor, x0, y0, x1, y1, h=0.75, top="oak_table", legs="metal_frame", label="table", group=None):
  """Table: top + 4 square legs; colliders on legs and top only (a Go2 can walk underneath)."""
  z0 = zf(floor)
  pre = f"{floor}_furn"
  _box(b, pre, (x0, y0, z0 + h - 0.035), (x1, y1, z0 + h), top, collide=False)
  col(b, floor, x0, y0, x1, y1, 0.035, z=h - 0.035)
  i = 0.07
  for lx, ly in ((x0 + i, y0 + i), (x1 - i, y0 + i), (x0 + i, y1 - i), (x1 - i, y1 - i)):
    _box(b, pre, (lx - 0.022, ly - 0.022, z0), (lx + 0.022, ly + 0.022, z0 + h - 0.035), legs, collide=False)
    col(b, floor, lx - 0.025, ly - 0.025, lx + 0.025, ly + 0.025, h - 0.035)
  fp(props, label, floor, x0, y0, x1, y1, h, group)


def sofa(b, props, floor, x, y, face, length=2.5, depth=0.95, mat="fabric_sofa", label="sofa", group=None):
  """Contemporary low sofa: plinth, two seat cushions, back cushions, slim square arms."""
  z0 = zf(floor)
  at = local(x, y, face)
  pre = f"{floor}_furn"
  hl, hd = length / 2, depth / 2
  # short oak legs under a slim frame
  for la in (-hd + 0.06, hd - 0.06):
    for ld in (-hl + 0.06, hl - 0.06):
      b.box(pre, (*at(la, ld), z0 + 0.05), (0.02, 0.02, 0.05), "oak_leg", yaw=face, collide=False)
  b.box(pre, (*at(0.02), z0 + 0.26), (hd - 0.03, hl - 0.15, 0.15), mat, yaw=face, collide=False)  # seat base
  n = 2 if length < 2.2 else 3
  cw = (length - 0.3) / n
  for i in range(n):
    off = -hl + 0.15 + cw * (i + 0.5)
    # seat cushion (two layers: a slightly smaller crown reads as a soft rounded edge)
    b.box(pre, (*at(0.05, off), z0 + 0.46), (hd - 0.13, cw / 2 - 0.012, 0.05), mat, yaw=face, collide=False)
    b.box(pre, (*at(0.05, off), z0 + 0.505), (hd - 0.15, cw / 2 - 0.03, 0.012), mat, yaw=face, collide=False)
    # back cushion, leaning back a little
    tbox(b, pre, (*at(-hd + 0.2, off), z0 + 0.68), (0.09, cw / 2 - 0.015, 0.18), mat, yaw=face, pitch=-0.16)
  b.box(pre, (*at(-hd + 0.06), z0 + 0.45), (0.06, hl - 0.15, 0.34), mat, yaw=face, collide=False)  # back frame
  for k in (-1, 1):
    b.box(pre, (*at(0, k * (hl - 0.075)), z0 + 0.38), (hd - 0.01, 0.075, 0.27), mat, yaw=face, collide=False)
    b.box(pre, (*at(0, k * (hl - 0.075)), z0 + 0.655), (hd - 0.03, 0.06, 0.012), mat, yaw=face, collide=False)
  # accent cushions: sage, terracotta, oatmeal
  for off, m, rot in ((-hl + 0.4, "fabric_sage", 0.25), (-hl + 0.72, "fabric_terracotta", -0.1), (hl - 0.42, "fabric_sage", -0.2)):
    tbox(b, pre, (*at(-hd + 0.36, off), z0 + 0.66), (0.06, 0.21, 0.2), m, yaw=face + rot * 0.3, pitch=-0.35)
  b.box(f"{floor}_prop", (*at(0), z0 + 0.4), (hd, hl, 0.4), "collider", yaw=face, group=1)
  c, s = abs(math.cos(face)), abs(math.sin(face))
  props.footprints.append(dict(name=label, floor=floor, cx=x, cy=y, hx=hd * c + hl * s, hy=hd * s + hl * c, yaw=0.0,
                               z0=z0, z1=z0 + 0.8, group=group))


def bed(b, props, floor, x, y, face, w=1.55, l=2.05, duvet="fabric_white", throw="fabric_throw",
        head="fabric_headboard", label="bed"):
  """Upholstered platform bed; headboard at the back, `face` points from headboard to foot."""
  z0 = zf(floor)
  at = local(x, y, face)
  pre = f"{floor}_furn"
  hl, hw = l / 2, w / 2
  b.box(pre, (*at(0), z0 + 0.03), (hl - 0.1, hw - 0.1, 0.03), "metal_frame", yaw=face, collide=False)
  b.box(pre, (*at(0), z0 + 0.19), (hl, hw, 0.13), head, yaw=face, collide=False)  # base
  b.box(pre, (*at(0.01), z0 + 0.42), (hl - 0.03, hw - 0.03, 0.1), "fabric_white", yaw=face, collide=False)  # mattress
  b.box(pre, (*at(0.2), z0 + 0.535), (hl - 0.2, hw - 0.005, 0.02), duvet, yaw=face, collide=False)  # duvet
  b.box(pre, (*at(hl - 0.01), z0 + 0.4), (0.015, hw - 0.005, 0.15), duvet, yaw=face, collide=False)
  b.box(pre, (*at(hl - 0.33), z0 + 0.56), (0.24, hw + 0.01, 0.012), throw, yaw=face, collide=False)  # throw
  for k in (-1, 1):
    b.box(pre, (*at(hl - 0.33, k * (hw + 0.012)), z0 + 0.46), (0.24, 0.006, 0.1), throw, yaw=face, collide=False)  # throw drape
  for k in (-1, 1):
    # two layers of white pillows: a flat sleeping pillow and a taller one leaning on the headboard
    b.box(pre, (*at(-hl + 0.3, k * w / 4.1), z0 + 0.585), (0.17, w / 4.6, 0.055), "fabric_pillow", yaw=face, collide=False)
    tbox(b, pre, (*at(-hl + 0.14, k * w / 4.1), z0 + 0.7), (0.06, w / 4.8, 0.17), "fabric_pillow", yaw=face, pitch=-0.3)
  # one accent cushion in front, centred
  tbox(b, pre, (*at(-hl + 0.36), z0 + 0.66), (0.05, min(0.24, w / 6), 0.13), throw, yaw=face, pitch=-0.4)
  # upholstered headboard: frame + a padded panel with a vertical channel every ~0.3 m
  b.box(pre, (*at(-hl - 0.05), z0 + 0.6), (0.05, hw + 0.06, 0.55), head, yaw=face, collide=False)
  b.box(pre, (*at(-hl + 0.005), z0 + 0.75), (0.008, hw + 0.02, 0.38), head, yaw=face, collide=False)
  nch = max(2, round(w / 0.3))
  for i in range(1, nch):
    b.box(pre, (*at(-hl + 0.014, -hw - 0.02 + (w + 0.04) * i / nch), z0 + 0.75), (0.002, 0.004, 0.37), "fabric_channel", yaw=face, collide=False)
  b.box(f"{floor}_prop", (*at(-0.03), z0 + 0.3), (hl + 0.03, hw, 0.3), "collider", yaw=face, group=1)
  c, s = abs(math.cos(face)), abs(math.sin(face))
  cx, cy = at(-0.05)
  props.footprints.append(dict(name=label, floor=floor, cx=cx, cy=cy, hx=(hl + 0.05) * c + (hw + 0.06) * s,
                               hy=(hl + 0.05) * s + (hw + 0.06) * c, yaw=0.0, z0=z0, z1=z0 + 1.15))


def chair(b, props, floor, x, y, face, label="chair", group=None, seat="fabric_seat", frame="oak_table"):
  """Contemporary dining chair: slim oak frame, upholstered seat pad and back (Scandinavian
  style). `face` = direction the sitter faces (the back is on the opposite side)."""
  z0 = zf(floor)
  at = local(x, y, face)
  pre = f"{floor}_furn"
  hw, hd = 0.23, 0.24
  for a in (-hd + 0.04, hd - 0.04):
    for d in (-hw + 0.035, hw - 0.035):
      top = 0.43 if a > 0 else 0.6
      b.box(pre, (*at(a, d), z0 + top / 2), (0.013, 0.013, top / 2), frame, yaw=face, collide=False)
  b.box(pre, (*at(0), z0 + 0.425), (hd - 0.02, hw - 0.02, 0.01), frame, yaw=face, collide=False)  # seat frame
  b.box(pre, (*at(0.005), z0 + 0.462), (hd - 0.015, hw - 0.01, 0.028), seat, yaw=face, collide=False)  # pad
  b.box(pre, (*at(0.005), z0 + 0.492), (hd - 0.035, hw - 0.03, 0.006), seat, yaw=face, collide=False)  # soft crown
  # upholstered back pad, slightly reclined, same fabric as the seat
  tbox(b, pre, (*at(-hd + 0.02), z0 + 0.7), (0.025, hw - 0.01, 0.13), seat, yaw=face, pitch=-0.13)
  b.box(f"{floor}_prop", (*at(0), z0 + 0.43), (hd, hw, 0.43), "collider", yaw=face, group=1)
  c, s = abs(math.cos(face)), abs(math.sin(face))
  props.footprints.append(dict(name=label, floor=floor, cx=x, cy=y, hx=hd * c + hw * s, hy=hd * s + hw * c,
                               yaw=0.0, z0=z0, z1=z0 + 0.86, group=group))


def counter_stool(b, props, floor, x, y, face, label="counter stool", group=None):
  """Counter stool in the dining-chair language: slim black steel legs with a footrest ring,
  oak seat shell, oatmeal cushion (seat 0.66 m), low upholstered back. `face` = sitter faces."""
  z0 = zf(floor)
  at = local(x, y, face)
  pre = f"{floor}_furn"
  r = 0.155
  for a in (-r, r):
    for d in (-r, r):
      b.box(pre, (*at(a, d), z0 + 0.31), (0.011, 0.011, 0.31), "metal_frame", yaw=face, collide=False)
  for k in (-1, 1):  # footrest ring at 0.25 m
    b.box(pre, (*at(k * r, 0), z0 + 0.25), (0.009, r, 0.009), "metal_frame", yaw=face, collide=False)
    b.box(pre, (*at(0, k * r), z0 + 0.25), (r, 0.009, 0.009), "metal_frame", yaw=face, collide=False)
  b.box(pre, (*at(0), z0 + 0.632), (0.195, 0.195, 0.014), "oak_table", yaw=face, collide=False)
  b.box(pre, (*at(0.005), z0 + 0.665), (0.185, 0.185, 0.02), "fabric_seat", yaw=face, collide=False)
  for d in (-0.14, 0.14):
    b.box(pre, (*at(-0.17, d), z0 + 0.73), (0.009, 0.009, 0.09), "metal_frame", yaw=face, collide=False)
  tbox(b, pre, (*at(-0.18), z0 + 0.79), (0.02, 0.17, 0.065), "fabric_seat", yaw=face, pitch=-0.15)
  b.box(f"{floor}_prop", (*at(0), z0 + 0.43), (0.19, 0.19, 0.43), "collider", yaw=face, group=1)
  props.footprints.append(dict(name=label, floor=floor, cx=x, cy=y, hx=0.2, hy=0.2, yaw=0.0, z0=z0, z1=z0 + 0.86, group=group))


def bedside(b, props, floor, x, y, face, w=0.46, d=0.4, h=0.5, lamp=True, label="bedside"):
  """Oak bedside unit (one drawer line) with a ceramic table lamp; back against the wall behind."""
  z0 = zf(floor)
  at = local(x, y, face)
  pre = f"{floor}_furn"
  b.box(pre, (*at(0), z0 + 0.02), (d / 2 - 0.03, w / 2 - 0.03, 0.02), "kick_dark", yaw=face, collide=False)
  b.box(pre, (*at(0), z0 + 0.04 + (h - 0.04) / 2), (d / 2, w / 2, (h - 0.04) / 2), "oak_bedside", yaw=face, collide=False)
  for zz in (h - 0.16,):
    b.box(pre, (*at(d / 2), z0 + zz), (0.003, w / 2 - 0.01, 0.003), "cabinet_groove", yaw=face, collide=False)
  b.box(pre, (*at(d / 2, 0), z0 + h - 0.08), (0.006, 0.06, 0.006), "metal_frame", yaw=face, collide=False)  # pull
  if lamp:
    lx, ly = at(-0.03, 0.07)
    b.cyl(pre, (lx, ly, z0 + h + 0.11), 0.065, 0.11, "ceramic_terra", collide=False)
    b.cyl(pre, (lx, ly, z0 + h + 0.25), 0.008, 0.04, "metal_frame", collide=False)
    b.cyl(pre, (lx, ly, z0 + h + 0.36), 0.15, 0.09, "light_shade", collide=False)
    bx, by = at(0.05, -0.12)
    b.box(pre, (bx, by, z0 + h + 0.03), (0.08, 0.11, 0.03), "book_b", yaw=face, collide=False)
  b.box(f"{floor}_prop", (*at(0), z0 + h / 2), (d / 2, w / 2, h / 2), "collider", yaw=face, group=1)
  c, s = abs(math.cos(face)), abs(math.sin(face))
  props.footprints.append(dict(name=label, floor=floor, cx=x, cy=y, hx=d / 2 * c + w / 2 * s, hy=d / 2 * s + w / 2 * c,
                               yaw=0.0, z0=z0, z1=z0 + h + 0.45))


def art(b, floor, axis, c, side, a_mid, zc, w, h, bg, block, line=None):
  """Framed abstract canvas on a wall face at `c` (side = direction into the room).

  Thin oak frame, `bg` canvas with one `block` colour field and an optional thin `line`."""
  z0 = zf(floor)
  pre = f"{floor}_art"
  _seg(b, pre, axis, a_mid - w / 2, a_mid + w / 2, c, c + side * 0.03, z0 + zc - h / 2, z0 + zc + h / 2, "oak_frame", floor, collide=False, lint=False)
  t = c + side * 0.03
  _seg(b, pre, axis, a_mid - w / 2 + 0.03, a_mid + w / 2 - 0.03, t, t + side * 0.003, z0 + zc - h / 2 + 0.03, z0 + zc + h / 2 - 0.03, bg, floor, collide=False, lint=False)
  t2 = t + side * 0.003
  _seg(b, pre, axis, a_mid - w / 2 + 0.09, a_mid + w * 0.12, t2, t2 + side * 0.002, z0 + zc - h / 2 + 0.09, z0 + zc + h * 0.08, block, floor, collide=False, lint=False)
  if line:
    _seg(b, pre, axis, a_mid - w * 0.05, a_mid + w / 2 - 0.1, t2, t2 + side * 0.002, z0 + zc + h * 0.18, z0 + zc + h * 0.18 + 0.025, line, floor, collide=False, lint=False)


def open_robe(b, props, floor, x0, y0, x1, y1, front, label="open robe", seed=0, h=2.3):
  """Open walk-in-robe joinery: white carcass, top shelf with folded stacks and boxes, hanging
  rail with clothes, shoe shelf. `front` = open side ('+x', '-x', '+y', '-y')."""
  import random
  rnd = random.Random(seed)
  z0 = zf(floor)
  pre = f"{floor}_robe"
  along_x = front in ("+y", "-y")
  a0, a1 = (x0, x1) if along_x else (y0, y1)
  d0, d1 = (y0, y1) if along_x else (x0, x1)
  back = (d1 if front in ("-y", "-x") else d0)
  sgn = -1 if front in ("-y", "-x") else 1  # from the back toward the open side

  def B(aa0, aa1, dd0, dd1, zz0, zz1, m):
    lo_d, hi_d = min(dd0, dd1), max(dd0, dd1)
    if along_x:
      _box(b, pre, (aa0, lo_d, z0 + zz0), (aa1, hi_d, z0 + zz1), m, collide=False)
    else:
      _box(b, pre, (lo_d, aa0, z0 + zz0), (hi_d, aa1, z0 + zz1), m, collide=False)

  dep = abs(d1 - d0)
  B(a0, a1, back, back + sgn * 0.02, 0, h, "cabinet_white")  # back panel
  for aa in (a0, a1 - 0.025):
    B(aa, aa + 0.025, back, back + sgn * dep, 0, h, "cabinet_white")  # end panels
  B(a0, a1, back, back + sgn * dep, h - 0.025, h, "cabinet_white")  # top
  B(a0, a1, back, back + sgn * dep, 1.8, 1.825, "cabinet_white")  # top shelf
  B(a0, a1, back, back + sgn * dep, 0.0, 0.08, "kick_dark")
  B(a0, a1, back, back + sgn * dep, 0.25, 0.27, "cabinet_white")  # shoe shelf
  # rail
  rm = back + sgn * dep / 2
  B(a0 + 0.025, a1 - 0.025, rm - 0.01, rm + 0.01, 1.7, 1.72, "metal_chrome")
  cols = ["fabric_white", "fabric_sage", "fabric_terracotta", "fabric_navy", "fabric_seat", "fabric_charcoal"]
  aa = a0 + 0.08
  while aa < a1 - 0.12:
    t = rnd.uniform(0.035, 0.06)
    ln = rnd.uniform(0.55, 1.05)
    B(aa, aa + t, rm - 0.22, rm + 0.22, 1.69 - ln, 1.69, rnd.choice(cols))
    aa += t + rnd.uniform(0.005, 0.03)
  # folded stacks / storage boxes on the top shelf
  aa = a0 + 0.08
  while aa < a1 - 0.35:
    wdt = rnd.uniform(0.28, 0.36)
    hh = rnd.uniform(0.12, 0.26)
    B(aa, aa + wdt, back + sgn * 0.06, back + sgn * (dep - 0.05), 1.825, 1.825 + hh, rnd.choice(["fabric_seat", "fabric_white", "oak_bedside", "fabric_sage"]))
    aa += wdt + 0.06
  # shoes
  aa = a0 + 0.1
  while aa < a1 - 0.25:
    B(aa, aa + 0.1, back + sgn * 0.1, back + sgn * 0.38, 0.27, 0.36, rnd.choice(["metal_dark", "leather_cognac", "fabric_white"]))
    aa += 0.24
  if along_x:
    col(b, floor, x0, y0, x1, y1, h)
  else:
    col(b, floor, x0, y0, x1, y1, h)
  fp(props, label, floor, x0, y0, x1, y1, h)


def wardrobe(b, props, floor, x0, y0, x1, y1, front, label="wardrobe", h=2.4):
  tall_unit(b, props, floor, x0, y0, x1, y1, front, label, mat="cabinet_white", h=h)


def toilet(b, props, floor, x, y, face, label="toilet"):
  """Close-coupled toilet, cistern against the wall behind; `face` = direction the user faces."""
  z0 = zf(floor)
  at = local(x, y, face)
  pre = f"{floor}_bath"
  b.box(pre, (*at(0.06), z0 + 0.19), (0.24, 0.17, 0.19), "ceramic_white", yaw=face, collide=False)
  b.box(pre, (*at(0.07), z0 + 0.395), (0.25, 0.185, 0.015), "ceramic_white", yaw=face, collide=False)
  b.box(pre, (*at(-0.24), z0 + 0.6), (0.09, 0.19, 0.2), "ceramic_white", yaw=face, collide=False)
  b.box(pre, (*at(-0.24), z0 + 0.805), (0.02, 0.04, 0.006), "metal_chrome", yaw=face, collide=False)
  b.box(f"{floor}_prop", (*at(-0.02), z0 + 0.4), (0.32, 0.2, 0.4), "collider", yaw=face, group=1)
  c, s = abs(math.cos(face)), abs(math.sin(face))
  cx, cy = at(-0.02)
  props.footprints.append(dict(name=label, floor=floor, cx=cx, cy=cy, hx=0.33 * c + 0.2 * s, hy=0.33 * s + 0.2 * c,
                               yaw=0.0, z0=z0, z1=z0 + 0.8))


def vanity(b, props, floor, x, y, face, w=1.0, d=0.5, basins=1, label="vanity", mirror=True, wall_h=1.0):
  """Floating oak vanity with a white top and vessel basins, mirror above (back to the wall)."""
  z0 = zf(floor)
  at = local(x, y, face)
  pre = f"{floor}_bath"
  b.box(pre, (*at(0), z0 + 0.62), (d / 2, w / 2, 0.22), "oak_vanity", yaw=face)
  b.box(pre, (*at(0), z0 + 0.855), (d / 2 + 0.005, w / 2 + 0.005, 0.015), "ceramic_white", yaw=face, collide=False)
  for k in range(basins):
    off = 0 if basins == 1 else (k - (basins - 1) / 2) * w / basins
    b.box(pre, (*at(0.03, off), z0 + 0.91), (0.17, 0.2, 0.05), "ceramic_white", yaw=face, collide=False)
    b.box(pre, (*at(0.03, off), z0 + 0.958), (0.14, 0.17, 0.003), "ceramic_shadow", yaw=face, collide=False)
    tx, ty = at(-d / 2 + 0.07, off)
    tap(b, floor, tx, ty, face)
  if mirror:
    b.box(pre, (*at(-d / 2 + 0.006), z0 + 1.55), (0.005, w / 2 - 0.04, 0.42), "mirror_" + label.replace(" ", "_"),
          yaw=face, collide=False, group=2)
  b.box(f"{floor}_prop", (*at(0), z0 + 0.44), (d / 2, w / 2, 0.44), "collider", yaw=face, group=1)
  c, s = abs(math.cos(face)), abs(math.sin(face))
  props.footprints.append(dict(name=label, floor=floor, cx=x, cy=y, hx=d / 2 * c + w / 2 * s, hy=d / 2 * s + w / 2 * c,
                               yaw=0.0, z0=z0, z1=z0 + 0.95))


def bathtub(b, props, floor, x0, y0, x1, y1, label="bathtub", skirt="tile_wall_bath"):
  z0 = zf(floor)
  pre = f"{floor}_bath"
  t = 0.08
  _box(b, pre, (x0, y0, z0), (x1, y1, z0 + 0.54), skirt)
  _box(b, pre, (x0, y0, z0 + 0.54), (x1, y1, z0 + 0.56), "ceramic_white", collide=False)
  _box(b, pre, (x0 + t, y0 + t, z0 + 0.4), (x1 - t, y1 - t, z0 + 0.562), "ceramic_shadow", collide=False)
  _box(b, pre, (x0 + t + 0.02, y0 + t + 0.02, z0 + 0.4), (x1 - t - 0.02, y1 - t - 0.02, z0 + 0.564), "water", collide=False)
  fp(props, label, floor, x0, y0, x1, y1, 0.56)


def shower(b, props, floor, x0, y0, x1, y1, screens, label="shower"):
  """Flush tiled shower tray, frosted screens along the given edges, black rain head."""
  z0 = zf(floor)
  pre = f"{floor}_bath"
  _box(b, pre, (x0, y0, z0 + 0.004), (x1, y1, z0 + 0.01), "tile_floor_shower", collide=False)
  for edge, a0, a1 in screens:  # edge: ("x", y) or ("y", x)
    axis, cc = edge
    if axis == "x":
      _box(b, pre, (a0, cc - 0.005, z0), (a1, cc + 0.005, z0 + 2.0), "glass_frosted_shower", collide=False, group=2)
      _box(b, pre, (a0, cc - 0.012, z0 + 1.98), (a1, cc + 0.012, z0 + 2.0), "metal_frame", collide=False)
      b.box_minmax(f"{floor}_prop", (a0, cc - 0.02, z0), (a1, cc + 0.02, z0 + 2.0), "collider", group=1)
    else:
      _box(b, pre, (cc - 0.005, a0, z0), (cc + 0.005, a1, z0 + 2.0), "glass_frosted_shower", collide=False, group=2)
      _box(b, pre, (cc - 0.012, a0, z0 + 1.98), (cc + 0.012, a1, z0 + 2.0), "metal_frame", collide=False)
      b.box_minmax(f"{floor}_prop", (cc - 0.02, a0, z0), (cc + 0.02, a1, z0 + 2.0), "collider", group=1)
  fp(props, label, floor, x0, y0, x1, y1, 2.0)


def tile_wall(b, floor, axis, c, a0, a1, side, h=1.2, mat="tile_wall_bath", z=0.0):
  """Thin tile layer on one face of an interior wall (side = +1/-1 across the wall)."""
  z0 = zf(floor) + z
  t0 = c + side * TI
  _seg(b, f"{floor}_tile", axis, a0, a1, t0, t0 + side * 0.01, z0, z0 + h, mat, floor, collide=False, lint=False)


def floor_lamp(b, props, floor, x, y, label="floor lamp"):
  z0 = zf(floor)
  pre = f"{floor}_furn"
  b.cyl(pre, (x, y, z0 + 0.012), 0.15, 0.012, "metal_frame", collide=False)
  b.cyl(pre, (x, y, z0 + 0.75), 0.012, 0.74, "metal_frame", collide=False)
  b.cyl(pre, (x, y, z0 + 1.48), 0.2, 0.14, "fabric_shade", collide=False)
  col(b, floor, x - 0.15, y - 0.15, x + 0.15, y + 0.15, 1.6)
  fp(props, label, floor, x - 0.2, y - 0.2, x + 0.2, y + 0.2, 1.62)


def tv(b, floor, axis, c, a_mid, side, z=1.05, w=1.45, h=0.83):
  """Wall-mounted TV on an interior wall face (side = +1/-1 across the wall)."""
  z0 = zf(floor)
  t0 = c + side * TI
  _seg(b, f"{floor}_tv", axis, a_mid - w / 2, a_mid + w / 2, t0, t0 + side * 0.035, z0 + z, z0 + z + h, "metal_dark", floor, collide=False, lint=False)
  _seg(b, f"{floor}_tv", axis, a_mid - w / 2 + 0.012, a_mid + w / 2 - 0.012, t0 + side * 0.035, t0 + side * 0.037,
       z0 + z + 0.012, z0 + z + h - 0.012, "tv_screen", floor, collide=False, lint=False)


def shelf_books(b, floor, x0, y0, x1, y1, z, seed=0):
  """A row of book spines standing on a shelf at height z (visual)."""
  import random
  rnd = random.Random(seed)
  z0 = zf(floor) + z
  along_x = (x1 - x0) > (y1 - y0)
  a, a1 = (x0, x1) if along_x else (y0, y1)
  cols = ["book_a", "book_b", "book_c", "book_d"]
  while a < a1 - 0.05:
    t = rnd.uniform(0.025, 0.05)
    hgt = rnd.uniform(0.18, 0.27)
    m = rnd.choice(cols)
    if along_x:
      _box(b, f"{floor}_books", (a, y0, z0), (a + t, y1, z0 + hgt), m, collide=False)
    else:
      _box(b, f"{floor}_books", (x0, a, z0), (x1, a + t, z0 + hgt), m, collide=False)
    a += t + 0.003
    if rnd.random() < 0.12:
      a += rnd.uniform(0.1, 0.25)


# =============================================================================================

MATERIALS = {
  # floors
  "grass": "0.62 0.72 0.5 1",
  "light_oak_floor": "0.8 0.66 0.5 1",  # mid natural oak: clearly darker than walls and joinery
  "carpet_bed": "0.8 0.74 0.66 1",  # warm greige
  "tile_floor_wet": "0.9 0.9 0.89 1",
  "polished_stone_bath": "1 1 1 1",
  "tile_floor_shower": "0.78 0.78 0.77 1",
  # walls: flat warm-white paint (plain material, no plaster texture), two accent colours
  "facade": "0.97 0.96 0.93 1",
  "light_oak_clad": "0.78 0.64 0.5 1",
  "paint_white": "0.95 0.94 0.91 1",
  "paint_greige": "0.84 0.79 0.72 1",
  "paint_sage": "0.7 0.77 0.68 1",
  "wall_cap": "0.4 0.4 0.41 1",
  "plinth_dark": "0.22 0.22 0.23 1",
  "tile_wall_bath": "0.97 0.97 0.96 1",
  "tile_wall_kitchen": "0.98 0.98 0.97 1",
  "glass_win": "0.8 0.9 0.95 0.25",
  "glass_frosted_win": "0.95 0.97 0.98 0.6",
  "glass_frosted_shower": "0.95 0.97 0.98 0.55",
  "glass_balustrade": "0.85 0.92 0.95 0.18",
  "metal_frame": "0.13 0.13 0.14 1",
  "mirror_hall": "0.95 0.95 0.95 1",
  "mirror_powder_vanity": "0.95 0.95 0.95 1",
  "mirror_bath_vanity": "0.95 0.95 0.95 1",
  "mirror_ensuite_vanity": "0.95 0.95 0.95 1",
  # joinery / furniture
  "cabinet_white": "0.95 0.95 0.93 1",
  "cabinet_door": "0.97 0.97 0.95 1",
  "cabinet_groove": "0.55 0.55 0.54 1",
  "kick_dark": "0.25 0.25 0.26 1",
  "light_oak_island": "0.95 0.92 0.88 1",
  "oak_table": "0.95 0.9 0.84 1",
  "oak_dining": "0.66 0.52 0.4 1",
  "oak_leg": "0.7 0.56 0.42 1",
  "oak_frame": "0.85 0.74 0.6 1",
  "oak_bedside": "0.9 0.8 0.68 1",
  "oak_vanity": "0.95 0.9 0.84 1",
  "oak_tread": "0.92 0.86 0.78 1",
  "quartz_top": "0.95 0.95 0.94 1",
  "brushed_metal_appl": "0.9 0.9 0.9 1",
  "brushed_metal_sink": "0.85 0.85 0.85 1",
  "metal_chrome": "0.88 0.89 0.9 1",
  "metal_dark": "0.07 0.07 0.08 1",
  "tv_screen": "0.03 0.035 0.04 1",
  "ceramic_white": "0.97 0.97 0.97 1",
  "ceramic_shadow": "0.86 0.87 0.88 1",
  "ceramic_terra": "0.76 0.46 0.34 1",
  "ceramic_sage": "0.6 0.68 0.58 1",
  "appliance_white": "0.96 0.96 0.96 1",
  "light_shade": "0.62 0.55 0.44 1",
  "fruit_orange": "0.95 0.55 0.15 1",
  "fruit_green": "0.6 0.75 0.3 1",
  "fabric_sofa": "0.88 0.84 0.76 1",
  "fabric_seat": "0.9 0.84 0.74 1",
  "fabric_white": "0.97 0.96 0.94 1",
  "fabric_pillow": "0.99 0.99 0.98 1",
  "fabric_channel": "0.5 0.46 0.42 1",
  "fabric_sage": "0.52 0.62 0.5 1",
  "fabric_terracotta": "0.8 0.46 0.33 1",
  "fabric_navy": "0.3 0.35 0.45 1",
  "fabric_charcoal": "0.3 0.3 0.31 1",
  "fabric_curtain": "0.94 0.91 0.85 1",
  "fabric_throw": "0.55 0.65 0.52 1",
  "fabric_throw_rust": "0.8 0.48 0.34 1",
  "fabric_throw_blue": "0.48 0.56 0.66 1",
  "fabric_headboard": "0.78 0.7 0.6 1",
  "fabric_headboard_grey": "0.6 0.62 0.6 1",
  "fabric_shade": "0.95 0.92 0.86 1",
  "fabric_rug": "0.93 0.9 0.84 1",
  "fabric_rug_stone": "0.78 0.76 0.72 1",
  "fabric_rug_sage": "0.66 0.74 0.62 1",
  "fabric_rug_terra": "0.82 0.6 0.48 1",
  "fabric_runner": "0.55 0.53 0.5 1",
  "leather_cognac": "0.45 0.3 0.2 1",
  "art_cream": "0.93 0.9 0.83 1",
  "art_sage": "0.55 0.65 0.53 1",
  "art_terra": "0.8 0.47 0.34 1",
  "art_ochre": "0.85 0.67 0.32 1",
  "art_ink": "0.18 0.2 0.25 1",
  "book_a": "0.78 0.74 0.66 1",
  "book_b": "0.35 0.42 0.5 1",
  "book_c": "0.62 0.38 0.3 1",
  "book_d": "0.9 0.89 0.86 1",
  "water": "0.75 0.87 0.94 0.55",
  # outside
  "stone_paving": "0.95 0.95 0.94 1",
  "stone_paving_drive": "0.8 0.8 0.78 1",
  "concrete": "0.88 0.87 0.84 1",
  "asphalt": "0.42 0.42 0.44 1",
  "dirt": "0.45 0.37 0.3 1",
  "deck_wood": "0.78 0.66 0.54 1",
  "metal_post": "0.2 0.2 0.21 1",
  # alpha must be > 0: MuJoCo ray casts (LiDAR, depth) skip alpha-0 geoms; the renderer skips this material by name
  "collider": "0 0 0 0.002",
}

USED_MODELS = {"modern_arm_chair_01", "side_table_01", "steel_frame_shelves_03",
               "modern_ceiling_lamp_01", "potted_plant_02", "potted_plant_04", "ceramic_vase_01",
               "standing_picture_frame_01", "Ottoman_01", "modern_wooden_cabinet",
               "drawer_cabinet", "mid_century_lounge_chair"}


def build_house(kaykit=None, models=None) -> None:
  WALLS.clear()
  b = SceneBuilder("house")
  for k, v in MATERIALS.items():
    b.mat(k, v)
  props_dir = OUT / "house" / "props"
  props = PropLibrary(None, props_dir, models=models or props_dir)
  place = props.place_model
  world = '    <geom name="ground" type="plane" size="60 60 0.1" material="grass" group="0"/>\n'

  # =========================================================================================
  # GROUND FLOOR
  # =========================================================================================
  f = "f1"

  def fin1(x0, y0, x1, y1, mat, top=0.007):
    b.box_minmax("f1_floor", (x0, y0, 0.0), (x1, y1, top), mat, collide=False)

  fin1(XL - TE, YF - TE, XR + TE, YB + TE, "light_oak_floor", top=0.004)  # base, under every wall
  fin1(XL + TE, YST + TI, XH - TI, YR - TI, "tile_floor_wet")  # laundry + powder

  # exterior walls
  wall(b, f, "x", YF, XL - TE, XR + TE, ext=-1,
       ops=[(-5.2, -3.4, "window"), (-2.0, -1.0, "front"), (-0.35, 0.3, "tall"), (1.4, 5.0, "tall")])
  wall(b, f, "y", XL, YF + TE, YB - TE, ext=-1,
       ops=[(-4.3, -2.9, "window"), (-1.3, -0.5, "high"), (2.4, 4.1, "kitchen")])
  wall(b, f, "x", YB, XL - TE, XR + TE, ext=1,
       ops=[(-3.4, -2.0, "tall"), (-0.8, 1.8, "slider"), (3.0, 5.2, "tall")])
  wall(b, f, "y", XR, YF + TE, YB - TE, ext=1, ops=[(2.6, 4.4, "tall")])
  # interior walls
  wall(b, f, "y", XH, YF + TE, YR - TI, ops=[(-3.4, -2.5, "door"), (-1.35, -0.45, "door")])
  wall(b, f, "x", YST, XL + TE, XH - TI)
  wall(b, f, "y", XLP, YST + TI, YR - TI)
  wall(b, f, "x", YR, XL + TE, XR - TE, ops=[(-5.3, -4.4, "door"), (XH + TI, STAIR_X0, "open"), (1.6, 4.4, "open")])
  wall(b, f, "y", XLV, YF + TE, YR - TI, ops=[(-5.35, -4.45, "door")])
  door(b, props, f, "y", XH, -3.4, -2.5, side=-1, hinge="lo", label="study door", park=True)
  door(b, props, f, "y", XH, -1.35, -0.45, side=-1, hinge="hi", label="powder door")
  door(b, props, f, "x", YR, -5.3, -4.4, side=-1, hinge="hi", label="laundry door")
  door(b, props, f, "y", XLV, -5.35, -4.45, side=1, hinge="hi", label="living door", park=True)
  # front door (oak, 1 m) swung into the hall against the study wall side
  _seg(b, "f1_door", "x", -1.98, -1.94, YF + TE + 0.005, YF + TE + 0.94, 0.0, 2.24, "light_oak_island", f, lint=False)
  _seg(b, "f1_door", "x", -2.0, -1.9, YF + TE + 0.84, YF + TE + 0.86, 0.75, 1.65, "metal_frame", f, collide=False, lint=False)  # pull bar
  fp(props, "front door", f, -1.99, YF + TE, -1.93, YF + TE + 0.94, 2.2)

  # --- stairs: straight flight along the living-room wall, rising toward the back ----------
  for i in range(STEPS):
    y0 = STAIR_Y0 + i * RUN
    top = (i + 1) * RISE
    _box(b, "stairs", (STAIR_X0, y0, 0.0), (STAIR_X1, y0 + RUN + 0.01, top - 0.03), "cabinet_white")
    _box(b, "stairs_tread", (STAIR_X0 - 0.015, y0 - 0.02, top - 0.04), (STAIR_X1, y0 + RUN + 0.01, top), "oak_tread")
  # glass balustrade + black handrail along the open (hall) side
  ang = math.atan2(RISE, RUN)
  L = math.hypot(STEPS * RUN, STEPS * RISE)
  ym, zm = STAIR_Y0 + STEPS * RUN / 2, STEPS * RISE / 2
  b.box("stairs_rail", (STAIR_X0 + 0.02, ym, zm + 0.92), (0.022, L / 2, 0.022), "metal_frame", euler=(ang, 0.0, 0.0), collide=False)
  for i in range(STEPS):
    yy = STAIR_Y0 + (i + 0.5) * RUN
    zt = (i + 1) * RISE
    _box(b, "stairs_glass", (STAIR_X0 + 0.015, yy - RUN / 2 + 0.005, zt), (STAIR_X0 + 0.025, yy + RUN / 2 - 0.005, zt + 0.88),
         "glass_balustrade", collide=False, group=2)
    # the glass is a real barrier: an invisible collider so a robot that drifts toward the
    # open side meets the balustrade instead of stepping off the flight
    b.box_minmax(f"{f}_stairglass_col", (STAIR_X0 + 0.012, yy - RUN / 2, zt), (STAIR_X0 + 0.028, yy + RUN / 2, zt + 0.88),
                 "collider", group=1)
  b.box("stairs_rail", (STAIR_X0 + 0.02, STAIR_Y0 + 0.03, 0.5), (0.025, 0.025, 0.5), "metal_frame", collide=False)
  fp(props, "stairs", f, STAIR_X0, STAIR_Y0, STAIR_X1, STAIR_Y1, 2.8)

  # --- HALL: console + mirror, runner ---------------------------------------------------------
  hx0 = XH + TI
  rug(b, f, -2.05, -4.9, -0.95, -0.6, "fabric_runner")
  _box(b, "f1_furn", (hx0, -2.3, 0.78), (hx0 + 0.34, -1.55, 0.82), "light_oak_island")  # floating console
  _box(b, "f1_furn", (hx0, -2.3, 0.62), (hx0 + 0.34, -1.55, 0.64), "light_oak_island", collide=False)
  fp(props, "hall console", f, hx0, -2.3, hx0 + 0.34, -1.55, 0.82)
  b.box("f1_furn", (hx0 + 0.006, -1.925, 1.5), (0.005, 0.3, 0.45), "mirror_hall", collide=False, group=2)
  place(b, "ceramic_vase_01", hx0 + 0.17, -2.1, 0.82, E, f, collide=False, lint=False)
  place(b, "potted_plant_04", hx0 + 0.17, -1.72, 0.82, E, f, collide=False, lint=False)

  # --- STUDY ----------------------------------------------------------------------------------
  sx0, sy0, sx1, sy1 = XL + TE, YF + TE, XH - TI, YST - TI
  rug(b, f, -5.3, -4.6, -3.3, -2.5, "fabric_rug_sage")
  table(b, props, f, sx0, -4.3, sx0 + 0.7, -2.7, label="study desk", group="study desk")
  chair(b, props, f, sx0 + 1.02, -3.5, W_, label="study chair", group="study desk")
  place(b, "standing_picture_frame_01", sx0 + 0.12, -3.0, 0.75, E, f, collide=False, lint=False)
  b.box("f1_furn", (sx0 + 0.18, -3.85, 0.765), (0.1, 0.16, 0.012), "metal_dark", collide=False)  # laptop
  place(b, "steel_frame_shelves_03", -4.25, sy1 - 0.29, 0, S, f, fit=("w", 1.8), label="study shelves")
  for k, zz in enumerate((0.77, 1.17)):
    shelf_books(b, f, -5.0, sy1 - 0.34, -4.35, sy1 - 0.16, zz, seed=k)
  place(b, "modern_arm_chair_01", -3.4, -4.65, 0, N + PI / 5, f, label="study armchair")
  place(b, "potted_plant_02", sx0 + 0.4, sy0 + 0.4, 0, N, f, fit=("h", 0.9), label="plant study")
  art(b, f, "y", XH - TI, -1, -4.8, 1.55, 0.6, 0.8, "art_cream", "art_sage", "art_ink")

  # --- POWDER ROOM ---------------------------------------------------------------------------
  px0, px1, py0, py1 = XLP + TI, XH - TI, YST + TI, YR - TI
  toilet(b, props, f, px0 + 0.37, -0.95, E, label="powder toilet")
  vanity(b, props, f, -3.05, py0 + 0.2, N, w=0.6, d=0.4, label="powder vanity")
  for axis, c, a0, a1, side in (("y", XLP, py0, py1, 1), ("x", YST, px0, px1, 1)):
    tile_wall(b, f, axis, c, a0, a1, side)

  # --- LAUNDRY -------------------------------------------------------------------------------
  lx0, lx1, ly0, ly1 = XL + TE, XLP - TI, YST + TI, YR - TI
  for k, yy in enumerate((ly0, ly0 + 0.62)):
    _box(b, "f1_laundry", (lx0 + 0.02, yy + 0.01, 0.0), (lx0 + 0.62, yy + 0.61, 0.85), "appliance_white")
    b.geoms.append(f'    <geom name="f1_ldoor_{k}" type="cylinder" pos="{lx0 + 0.625:.3f} {yy + 0.31:.3f} 0.45" size="0.17 0.006" '
                   f'euler="0 1.5708 0" material="metal_dark" group="0" contype="0" conaffinity="0"/>')
    b.geoms.append(f'    <geom name="f1_lring_{k}" type="cylinder" pos="{lx0 + 0.622:.3f} {yy + 0.31:.3f} 0.45" size="0.2 0.004" '
                   f'euler="0 1.5708 0" material="metal_chrome" group="0" contype="0" conaffinity="0"/>')
  _box(b, "f1_laundry", (lx0, ly0, 0.88), (lx0 + 0.64, ly0 + 1.24, 0.92), "quartz_top", collide=False)
  base_run(b, props, f, lx0 + 0.64, ly0, lx1 - 0.25, ly0 + 0.6, "+y", "laundry run")
  sink(b, f, lx0 + 1.25, ly0 + 0.3, N, w=0.45, d=0.36)
  _box(b, "f1_laundry", (lx0, ly0, 1.5), (lx1 - 0.25, ly0 + 0.35, 2.2), "cabinet_white", collide=False)  # uppers
  fp(props, "washer dryer", f, lx0, ly0, lx0 + 0.64, ly0 + 1.24, 0.92)
  tile_wall(b, f, "x", YST, lx0, lx1 - 0.25, 1, h=0.6, z=0.92, mat="tile_wall_kitchen")

  # --- LIVING ROOM (front right) -------------------------------------------------------------
  vx0, vx1, vy0, vy1 = XLV + TI, XR - TE, YF + TE, YR - TI
  rug(b, f, 1.75, -4.15, 5.35, -0.55, "fabric_rug")
  # sage accent wall behind the sofa
  _seg(b, "f1_paint", "y", -4.7, -0.05, XR - TE - 0.004, XR - TE, 0.0, H1, "paint_sage", f, collide=False, lint=False)
  place(b, "modern_wooden_cabinet", vx0 + 0.22, -2.35, 0, E, f, fit=("w", 2.0), label="media unit")
  tv(b, f, "y", XLV, -2.35, 1, z=1.05)
  sofa(b, props, f, vx1 - 0.48, -2.35, W_, length=2.7, label="sofa")
  # low oak coffee table with books and a bowl
  table(b, props, f, 3.15, -2.9, 3.75, -1.8, h=0.38, top="oak_dining", legs="metal_frame", label="coffee table")
  for k, (m, hh) in enumerate((("book_b", 0.03), ("art_cream", 0.025), ("fabric_terracotta", 0.02))):
    zb_ = 0.38 + sum(x[1] for x in (("", 0.03), ("", 0.025), ("", 0.02))[:k])
    b.box("f1_furn", (3.4 + k * 0.01, -2.6, zb_ + hh / 2), (0.12 - k * 0.015, 0.16 - k * 0.02, hh / 2), m, yaw=0.1 * k, collide=False)
  b.cyl("f1_furn", (3.48, -2.05, 0.41), 0.13, 0.03, "ceramic_sage", collide=False)
  place(b, "modern_arm_chair_01", 2.85, -3.75, 0, N, f, label="armchair L", group="armchairs")
  place(b, "modern_arm_chair_01", 3.95, -3.75, 0, N, f, label="armchair R", group="armchairs")
  place(b, "side_table_01", vx1 - 0.3, -4.1, 0, W_, f, label="sofa side table")
  floor_lamp(b, props, f, vx1 - 0.3, -0.6, label="living lamp")
  place(b, "potted_plant_02", vx0 + 0.45, vy0 + 0.45, 0, N, label="plant living", floor=f)
  art(b, f, "y", XR - TE - 0.004, -1, -2.95, 1.6, 0.9, 1.1, "art_cream", "art_terra", "art_ink")
  art(b, f, "y", XR - TE - 0.004, -1, -1.85, 1.6, 0.9, 1.1, "art_cream", "art_ochre", "art_sage")

  # --- KITCHEN (back left) -------------------------------------------------------------------
  kx0, ky1 = XL + TE, YB - TE
  run_y0, run_y1, bank_y0 = 0.9, ky1 - 0.62, ky1 - 0.62
  base_run(b, props, f, kx0, run_y0, kx0 + 0.62, run_y1, "+x", "kitchen run")
  _box(b, "f1_kitchen", (kx0, run_y0, 0.92), (kx0 + 0.012, run_y1, 1.45), "tile_wall_kitchen", collide=False)
  b.box("f1_kitchen", (kx0 + 0.31, 1.75, 0.925), (0.27, 0.3, 0.004), "metal_dark", collide=False)  # induction hob
  _box(b, "f1_kitchen", (kx0, 1.42, 1.55), (kx0 + 0.5, 2.08, 1.75), "brushed_metal_appl", collide=False)  # hood
  _box(b, "f1_kitchen", (kx0, 1.6, 1.75), (kx0 + 0.3, 1.9, 2.3), "brushed_metal_appl", collide=False)  # flue, capped level with the uppers
  _box(b, "f1_kitchen", (kx0, 1.57, 2.3), (kx0 + 0.33, 1.93, 2.33), "brushed_metal_appl", collide=False)
  sink(b, f, kx0 + 0.33, 3.25, E, w=0.75)
  _box(b, "f1_kitchen", (kx0, 0.9, 1.55), (kx0 + 0.35, 1.35, 2.3), "cabinet_white", collide=False)  # upper by the hood
  # tall bank on the back wall: fridge, oven tower, pantry
  tall_unit(b, props, f, kx0, bank_y0, kx0 + 0.9, ky1, "-y", "fridge", mat="brushed_metal_appl")
  _box(b, "f1_kitchen", (kx0 + 0.445, bank_y0 - 0.004, 0.05), (kx0 + 0.455, bank_y0, 2.25), "metal_dark", collide=False)
  for hx_ in (kx0 + 0.4, kx0 + 0.5):
    _box(b, "f1_kitchen", (hx_ - 0.01, bank_y0 - 0.04, 0.9), (hx_ + 0.01, bank_y0 - 0.02, 1.5), "metal_frame", collide=False)
  tall_unit(b, props, f, kx0 + 0.9, bank_y0, kx0 + 2.4, ky1, "-y", "oven tower")
  for z0_, z1_ in ((0.85, 1.45), (1.5, 1.95)):
    _box(b, "f1_kitchen", (kx0 + 0.95, bank_y0 - 0.006, z0_), (kx0 + 1.55, bank_y0, z1_), "metal_dark", collide=False)
  _box(b, "f1_kitchen", (kx0 + 0.9, bank_y0, 2.3), (kx0 + 2.4, ky1, H1), "cabinet_white", collide=False)
  _box(b, "f1_kitchen", (kx0, bank_y0, 2.3), (kx0 + 0.9, ky1, H1), "cabinet_white", collide=False)
  # island: white body, oak waterfall, stone top, overhang toward the stools
  ix0, ix1, iy0, iy1 = -4.2, -3.42, 1.45, 3.6
  _box(b, "f1_kitchen", (ix0 + 0.06, iy0 + 0.06, 0.0), (ix1, iy1 - 0.06, 0.1), "kick_dark", collide=False)
  _box(b, "f1_kitchen", (ix0, iy0 + 0.05, 0.1), (ix1, iy1 - 0.05, 0.88), "light_oak_island")
  grooves(b, f, ix0, iy0 + 0.05, ix1, iy1 - 0.05, 0.1, 0.88, "-x")
  for yy in (iy0, iy1 - 0.05):
    _box(b, "f1_kitchen", (ix0, yy, 0.0), (ix1 + 0.25, yy + 0.05, 0.88), "quartz_top")  # waterfall ends
  _box(b, "f1_kitchen", (ix0 - 0.01, iy0, 0.88), (ix1 + 0.25, iy1, 0.92), "quartz_top", collide=False)
  col(b, f, ix1, iy0, ix1 + 0.25, iy1, 0.04, z=0.88)
  fp(props, "island", f, ix0, iy0, ix1 + 0.25, iy1, 0.92, group="island")
  for yy in (1.95, 2.53, 3.11):
    counter_stool(b, props, f, -2.98, yy, W_, label="counter stool", group="island")
  # fruit bowl on the island
  b.cyl("f1_kitchen", (-3.8, 2.2, 0.945), 0.15, 0.025, "ceramic_white", collide=False)
  for dx_, dy_, m in ((0.04, 0.03, "fruit_orange"), (-0.05, 0.02, "fruit_orange"), (0.0, -0.06, "fruit_green"), (-0.01, 0.0, "fruit_orange")):
    sphere(b, "f1_kitchen", (-3.8 + dx_, 2.2 + dy_, 0.995 + (0.04 if (dx_, dy_) == (-0.01, 0.0) else 0)), 0.04, m)
  for yy in (2.0, 3.05):
    place(b, "modern_ceiling_lamp_01", -3.75, yy, H1 - 0.95, E, f, collide=False, lint=False)
  place(b, "potted_plant_04", -3.85, 3.25, 0.92, E, f, collide=False, lint=False)

  # --- DINING --------------------------------------------------------------------------------
  tx, ty = 0.4, 3.0
  rug(b, f, tx - 1.75, ty - 1.4, tx + 1.75, ty + 1.4, "fabric_rug_stone")
  table(b, props, f, tx - 1.0, ty - 0.475, tx + 1.0, ty + 0.475, top="oak_dining", label="dining table", group="dining")
  for cx in (tx - 0.5, tx + 0.5):
    chair(b, props, f, cx, ty - 0.66, N, label="dining chair", group="dining")
    chair(b, props, f, cx, ty + 0.66, S, label="dining chair", group="dining")
  chair(b, props, f, tx - 1.2, ty, E, label="dining chair", group="dining")
  chair(b, props, f, tx + 1.2, ty, W_, label="dining chair", group="dining")
  place(b, "ceramic_vase_01", tx, ty, 0.75, E, f, collide=False, lint=False)
  for xx in (tx - 0.45, tx + 0.45):
    place(b, "modern_ceiling_lamp_01", xx, ty, H1 - 0.95, E, f, collide=False, lint=False)
  # sideboard + print centred on the solid wall between the hall opening (x -0.5) and the living
  # opening (x 1.6), so neither overhangs the opening
  sbc = (STAIR_X0 + 1.6) / 2
  place(b, "modern_wooden_cabinet", sbc, YR + TI + 0.2, 0, N, f, fit=("w", 1.8), label="sideboard")
  art(b, f, "x", YR + TI, 1, sbc, 1.65, 1.4, 0.7, "art_cream", "art_sage", "art_terra")

  # --- FAMILY SITTING AREA (back right) ------------------------------------------------------
  rug(b, f, 3.0, 2.3, 5.6, 4.9, "fabric_rug_terra")
  place(b, "steel_frame_shelves_03", XR - TE - 0.29, 1.4, 0, W_, f, fit=("w", 1.8), label="family shelves")
  for k, zz in enumerate((0.77, 1.17)):
    shelf_books(b, f, XR - TE - 0.34, 0.75, XR - TE - 0.16, 1.35, zz, seed=10 + k)
  place(b, "mid_century_lounge_chair", 4.95, 4.35, 0, -3 * PI / 4, f, label="lounge chair")
  place(b, "Ottoman_01", 3.95, 3.35, 0, N, f, fit=("w", 0.7), label="ottoman")
  place(b, "modern_arm_chair_01", 3.45, 4.45, 0, -PI / 4 - 0.15, f, label="family armchair")
  place(b, "side_table_01", 4.25, 4.95, 0, S, f, label="family side table")
  place(b, "potted_plant_02", XR - TE - 0.4, 2.75, 0, N, f, fit=("h", 0.8), label="plant family")
  place(b, "potted_plant_02", -2.25, YB - TE - 0.4, 0, N, f, fit=("h", 0.75), label="plant dining")

  # =========================================================================================
  # UPPER FLOOR
  # =========================================================================================
  zt, zb = F2, F2 - SLAB
  vx_0, vx_1 = STAIR_X0, XLV - TI  # stair void x range
  slab = [((XL - TE, YF - TE), (vx_0, YB + TE)), ((vx_0, STAIR_Y1), (vx_1, YB + TE)),
          ((vx_0, YF - TE), (vx_1, YF + TE)), ((vx_1, YF - TE), (XR + TE, YB + TE))]
  for (x0, y0), (x1, y1) in slab:
    b.box_minmax("f2_floor", (x0, y0, zb), (x1, y1, zt), "light_oak_floor")
  # ground-floor ceiling: downward-facing planes just under the slab. three.js draws planes
  # single-sided, so they are a solid white ceiling from inside the ground floor (robot eye,
  # low orbit) and invisible from the cameras above. Not f2_, so the cutaway keeps them.
  for (x0, y0), (x1, y1) in slab:
    b._n += 1
    b.geoms.append(
      f'    <geom name="ceil1_{b._n}" type="plane" pos="{(x0 + x1) / 2:.3f} {(y0 + y1) / 2:.3f} {zb - 0.003:.3f}" '
      f'size="{(x1 - x0) / 2:.3f} {(y1 - y0) / 2:.3f} 0.5" euler="{PI:.4f} 0 0" material="paint_white" '
      f'group="2" contype="0" conaffinity="0"/>')
  # soffit under the slab (white ceiling seen from the stair hall). Only over the foot of the
  # flight: further up it would leave no headroom (the robot's head and depth camera pass it
  # from the 4th tread on), so the rest of the void stays open to the upper floor.
  b.box_minmax("f2_soffit", (vx_0, YF + TE, zb - 0.01), (vx_1, STAIR_Y0 + 3 * RUN, zb), "cabinet_white", collide=False)

  def fin2(x0, y0, x1, y1, mat):
    b.box_minmax("f2_finish", (x0, y0, zt), (x1, y1, zt + 0.005), mat, collide=False)

  fin2(XL + TE, YF + TE, XH - TI, YC0 - TI, "carpet_bed")  # bedroom 2
  fin2(XL + TE, YC0 + TI, XLN - TI, YC1 - TI, "carpet_bed")  # bed-2 robe
  fin2(XL + TE, YC1 + TI, XB3 - TI, YB - TE, "carpet_bed")  # bedroom 3
  fin2(XLV + TI, YF + TE, XR - TE, YC1 - TI, "carpet_bed")  # master
  fin2(XLV + TI, YC1 + TI, XRB - TI, YB - TE, "carpet_bed")  # walk-in robe
  fin2(XH + TI, YF + TE, XBA - TI, YC0 - TI, "polished_stone_bath")  # bathroom
  fin2(XRB + TI, YC1 + TI, XR - TE, YB - TE, "polished_stone_bath")  # ensuite

  f = "f2"
  wall(b, f, "x", YF, XL - TE, XR + TE, ext=-1, outer="light_oak_clad",
       ops=[(-5.0, -3.4, "window"), (-2.1, -1.0, "high"), (-0.35, 0.3, "tall"), (1.7, 4.7, "window")])
  wall(b, f, "y", XL, YF + TE, YB - TE, ext=-1, ops=[(-3.7, -2.5, "window"), (2.6, 3.8, "window")])
  wall(b, f, "x", YB, XL - TE, XR + TE, ext=1,
       ops=[(-5.0, -3.4, "window"), (-1.5, 0.0, "window"), (1.3, 2.2, "window"), (3.4, 4.4, "window")])
  wall(b, f, "y", XR, YF + TE, YB - TE, ext=1, ops=[(-0.6, 0.4, "window"), (2.1, 2.9, "high")])
  # interior
  wall(b, f, "y", XH, YF + TE, YC0 - TI)  # bed 2 | bathroom
  wall(b, f, "x", YC0, XL + TE, XBA + TI, ops=[(-5.6, -4.6, "open"), (-3.8, -2.9, "door"), (-2.35, -1.45, "door")])
  wall(b, f, "y", XBA, YF + TE, YC0 - TI)  # bathroom | void
  wall(b, f, "y", XLV, YF + TE, YB - TE, ops=[(-0.3, 0.6, "door")])  # void, landing, nook | master, robe
  wall(b, f, "y", XLN, YC0 + TI, YC1 - TI)  # bed-2 robe | landing
  wall(b, f, "x", YC1, XL + TE, XR - TE,
       ops=[(-3.7, -2.8, "door"), (XB3 + TI, XLV - TI, "open"), (1.4, 2.3, "door"), (4.4, 5.3, "door")])
  wall(b, f, "y", XB3, YC1 + TI, YB - TE)  # bed 3 | nook
  wall(b, f, "y", XRB, YC1 + TI, YB - TE)  # robe | ensuite
  door(b, props, f, "x", YC0, -3.8, -2.9, side=-1, hinge="lo", label="bed2 door", park=True)
  door(b, props, f, "x", YC0, -2.35, -1.45, side=-1, hinge="lo", label="bath door")
  door(b, props, f, "y", XLV, -0.3, 0.6, side=1, hinge="lo", label="master door", park=True)
  door(b, props, f, "x", YC1, -3.7, -2.8, side=1, hinge="lo", label="bed3 door", park=True)
  door(b, props, f, "x", YC1, 1.4, 2.3, side=1, hinge="lo", label="robe door")
  door(b, props, f, "x", YC1, 4.4, 5.3, side=1, hinge="hi", label="ensuite door")
  # landing guard where the flight arrives: glass panels on the void's open end are not needed
  # (the stair arrives there); the bathroom and master walls close the void's sides.

  # --- BEDROOM 2 (front left) ----------------------------------------------------------------
  b2x0, b2x1, b2y0, b2y1 = XL + TE, XH - TI, YF + TE, YC0 - TI
  rug(b, f, -5.0, -4.6, -3.25, -1.95, "fabric_rug_sage")
  bed(b, props, f, b2x0 + 1.14, -3.3, E, duvet="fabric_white", throw="fabric_throw", head="fabric_headboard", label="bed 2")
  for ny in (-4.46, -2.14):
    bedside(b, props, f, b2x0 + 0.2, ny, E, label="bed2 nightstand")
  place(b, "modern_arm_chair_01", -3.35, -4.7, zt, N + PI / 4, f, label="bed2 chair")
  art(b, f, "y", b2x0, 1, -3.3, 1.65, 1.1, 0.6, "art_cream", "art_terra", "art_sage")
  # bed-2 walk-in robe
  wardrobe(b, props, f, XL + TE, YC0 + TI, XL + TE + 0.6, YC1 - TI, "+x", label="bed2 robe")

  # --- BEDROOM 3 (back left) -----------------------------------------------------------------
  b3x0, b3x1, b3y0, b3y1 = XL + TE, XB3 - TI, YC1 + TI, YB - TE
  rug(b, f, -5.0, 2.2, -3.4, 4.6, "fabric_rug_terra")
  bed(b, props, f, b3x0 + 1.14, 3.4, E, w=1.4, duvet="fabric_white", throw="fabric_throw_blue",
      head="fabric_headboard_grey", label="bed 3")
  for ny in (2.3, 4.5):
    bedside(b, props, f, b3x0 + 0.2, ny, E, label="bed3 nightstand")
  art(b, f, "y", b3x0, 1, 3.4, 1.65, 1.0, 0.6, "art_cream", "art_sage", "art_ochre")
  place(b, "drawer_cabinet", -5.2, b3y0 + 0.25, zt, N, f, label="bed3 storage")
  table(b, props, f, b3x1 - 0.6, 3.4, b3x1, 4.7, label="bed3 desk", group="bed3 desk")
  chair(b, props, f, b3x1 - 0.85, 4.05, E, label="bed3 chair", group="bed3 desk")
  place(b, "standing_picture_frame_01", b3x1 - 0.12, 4.5, zt + 0.75, W_, f, collide=False, lint=False)

  # --- HOMEWORK NOOK (open off the landing, back middle) -------------------------------------
  nx0, nx1 = XB3 + TI, XLV - TI
  table(b, props, f, -1.5, YB - TE - 0.6, 0.0, YB - TE, label="nook desk", group="nook desk")
  chair(b, props, f, -0.75, YB - TE - 0.85, N, label="nook chair", group="nook desk")
  place(b, "steel_frame_shelves_03", nx0 + 0.27, 3.0, zt, E, f, fit=("w", 1.6), label="nook shelves")
  for k, zz in enumerate((0.69, 1.04)):
    shelf_books(b, f, nx0 + 0.16, 2.4, nx0 + 0.34, 3.55, zz, seed=20 + k)
  rug(b, f, -1.3, 1.5, 0.1, 3.9, "fabric_rug_sage")
  place(b, "potted_plant_02", nx1 - 0.4, 1.6, zt, N, f, fit=("h", 0.8), label="plant nook")
  rug(b, f, -3.9, -0.3, -0.7, 0.6, "fabric_runner")  # landing runner

  # --- FAMILY BATHROOM (front middle) --------------------------------------------------------
  bx0, bx1, by0, by1 = XH + TI, XBA - TI, YF + TE, YC0 - TI
  bathtub(b, props, f, bx0, by0, bx1, by0 + 0.75, label="bath tub")
  shower(b, props, f, bx1 - 0.95, by0 + 0.8, bx1, by0 + 1.85, [(("y", bx1 - 0.95), by0 + 0.8, by0 + 1.85)], label="bath shower")
  vanity(b, props, f, bx0 + 0.25, -2.75, E, w=1.0, d=0.48, label="bath vanity")
  toilet(b, props, f, bx1 - 0.37, -1.75, W_, label="bath toilet")
  for axis, c, a0, a1, side in (("y", XH, by0, by1, 1), ("y", XBA, by0, by1, -1), ("x", YC0, bx0, -2.35, -1), ("x", YC0, -1.45, bx1, -1)):
    tile_wall(b, f, axis, c, a0, a1, side, h=1.2)
  tile_wall(b, f, "y", XBA, by0 + 0.8, by0 + 1.85, -1, h=0.9, z=1.2)  # shower to 2.1

  # --- MASTER BEDROOM (front right) ----------------------------------------------------------
  mx0, mx1, my0, my1 = XLV + TI, XR - TE, YF + TE, YC1 - TI
  rug(b, f, 2.6, -4.5, 5.75, -0.7, "fabric_rug_sage")
  bed(b, props, f, mx1 - 1.17, -2.6, W_, w=1.9, l=2.1, duvet="fabric_white", throw="fabric_throw_rust",
      head="fabric_headboard", label="master bed")
  _seg(b, "f2_paint", "y", -4.3, -0.9, XR - TE - 0.004, XR - TE, zt, zt + H2, "paint_greige", f, collide=False, lint=False)
  for ny in (-4.0, -1.2):
    bedside(b, props, f, mx1 - 0.2, ny, W_, w=0.5, label="master nightstand")
  # upholstered bed-end bench
  _box(b, "f2_furn", (3.13, -3.3, zt + 0.36), (3.55, -1.9, zt + 0.46), "leather_cognac", collide=False)
  for bx_ in (3.17, 3.51):
    for by_ in (-3.25, -1.95):
      _box(b, "f2_furn", (bx_ - 0.015, by_ - 0.015, zt), (bx_ + 0.015, by_ + 0.015, zt + 0.36), "metal_frame", collide=False)
  col(b, f, 3.13, -3.3, 3.55, -1.9, 0.46)
  fp(props, "bed bench", f, 3.13, -3.3, 3.55, -1.9, 0.46)
  # built-in wardrobe wall along the west side (handleless white, oak plinth line)
  wardrobe(b, props, f, mx0, YF + TE, mx0 + 0.6, -1.25, "+x", label="master wardrobe")
  # reading corner at the front window: armchair, floor lamp, side table, curtains
  place(b, "modern_arm_chair_01", 2.07, -4.62, zt, N, f, label="master chair")
  floor_lamp(b, props, f, 1.4, -5.05, label="master lamp")
  bedside(b, props, f, 2.75, -5.15, N, w=0.42, d=0.4, h=0.48, lamp=False, label="reading side table")
  b.cyl("f2_furn", (2.7, -5.12, zt + 0.5), 0.06, 0.02, "ceramic_terra", collide=False)
  for cx0, cx1 in ((1.42, 1.68), (4.72, 4.98)):
    _box(b, "f2_furn", (cx0, YF + TE + 0.02, zt + 0.02), (cx1, YF + TE + 0.11, zt + 2.5), "fabric_curtain", collide=False)
  _box(b, "f2_furn", (1.35, YF + TE + 0.06, zt + 2.5), (5.05, YF + TE + 0.08, zt + 2.52), "metal_frame", collide=False)
  place(b, "potted_plant_02", 5.45, -5.0, zt, N, f, fit=("h", 0.85), label="plant master")
  art(b, f, "y", mx1 - 0.004, -1, -2.6, 1.72, 1.5, 0.55, "art_cream", "art_terra", "art_sage")

  # --- WALK-IN ROBE --------------------------------------------------------------------------
  rx0, rx1, ry0, ry1 = XLV + TI, XRB - TI, YC1 + TI, YB - TE
  open_robe(b, props, f, rx0, 1.45, rx0 + 0.6, ry1, "+x", label="robe left", seed=3)
  open_robe(b, props, f, rx0 + 0.6, ry1 - 0.6, rx1, ry1, "-y", label="robe back", seed=4)
  place(b, "Ottoman_01", 2.15, 3.0, zt, W_, f, fit=("w", 0.7), label="robe ottoman")

  # --- ENSUITE -------------------------------------------------------------------------------
  ex0, ex1, ey0, ey1 = XRB + TI, XR - TE, YC1 + TI, YB - TE
  vanity(b, props, f, ex0 + 0.25, 2.65, E, w=1.6, d=0.5, basins=2, label="ensuite vanity")
  bathtub(b, props, f, ex0, ey1 - 0.78, ex0 + 1.65, ey1, label="ensuite tub")
  shower(b, props, f, ex1 - 1.15, ey1 - 1.3, ex1, ey1, [(("x", ey1 - 1.3), ex1 - 1.15, ex1 - 0.45),
                                                        (("y", ex1 - 1.15), ey1 - 1.3, ey1)], label="ensuite shower")
  toilet(b, props, f, ex1 - 0.37, 2.3, W_, label="ensuite toilet")
  for axis, c, a0, a1, side in (("y", XRB, ey0, ey1, 1), ("x", YC1, ex0, 4.4, 1), ("x", YC1, 5.3, ex1, 1)):
    tile_wall(b, f, axis, c, a0, a1, side, h=1.2)
  place(b, "potted_plant_04", ex0 + 0.25, 3.35, zt + 0.86, E, f, collide=False, lint=False)

  # front door: slim dark steel porch canopy at door height (ground floor, so it stays visible
  # in the cutaway), vertical timber-look cladding panel beside the door, dark plinth band
  _box(b, "porch_canopy", (-2.6, YF - 1.2, 2.45), (-0.45, YF - TE, 2.52), "metal_frame", collide=False)
  _box(b, "porch_clad", (-3.3, YF - TE - 0.025, 0.25), (-2.05, YF - TE, 2.8), "light_oak_clad", collide=False)
  for xx in [-3.3 + 0.125 * i for i in range(1, 10)]:
    _box(b, "porch_clad", (xx - 0.006, YF - TE - 0.03, 0.25), (xx + 0.006, YF - TE - 0.024, 2.8), "metal_frame", collide=False)
  pl = 0.22  # plinth height
  for x0, x1 in ((XL - TE, -2.05), (-0.95, XR + TE)):
    _box(b, "plinth", (x0, YF - TE - 0.02, 0.0), (x1, YF - TE, pl), "plinth_dark", collide=False)
  for x0, x1 in ((XL - TE, -0.85), (1.85, XR + TE)):
    _box(b, "plinth", (x0, YB + TE, 0.0), (x1, YB + TE + 0.02, pl), "plinth_dark", collide=False)
  _box(b, "plinth", (XL - TE - 0.02, YF - TE, 0.0), (XL - TE, YB + TE, pl), "plinth_dark", collide=False)
  _box(b, "plinth", (XR + TE, YF - TE, 0.0), (XR + TE + 0.02, YB + TE, pl), "plinth_dark", collide=False)

  # =========================================================================================
  # EXTERIOR LOT
  # =========================================================================================
  LX0, LX1, LY0, LY1 = -12.0, 12.0, -11.5, 14.0
  b.box_minmax("street", (-40, -19.0, 0.0), (40, -13.2, 0.01), "asphalt", collide=False, group=2)
  b.box_minmax("curb", (-40, -13.2, 0.0), (40, -13.05, 0.08), "concrete", collide=False, group=2)
  b.box_minmax("sidewalk", (-40, -13.05, 0.0), (40, -11.6, 0.012), "concrete", collide=False, group=2)
  for x in range(-36, 40, 6):  # lane dashes
    b.box_minmax("street_line", (x, -16.15, 0.0), (x + 3, -16.05, 0.012), "fabric_white", collide=False, group=2)
  # front path + landing, side path to the drive
  b.box_minmax("path", (-2.05, -11.6, 0.0), (-0.95, YF - TE, 0.009), "stone_paving", collide=False, group=2)
  b.box_minmax("path", (-2.6, -6.8, 0.0), (-0.4, YF - TE, 0.01), "stone_paving", collide=False, group=2)
  b.box_minmax("path", (-0.4, -7.6, 0.0), (6.6, -6.8, 0.009), "stone_paving", collide=False, group=2)
  # driveway (concrete) on the right
  DX0, DX1, DY1 = 6.6, 9.8, -0.6
  b.box_minmax("drive", (DX0, -13.05, 0.0), (DX1, DY1, 0.008), "stone_paving_drive", collide=False, group=2)
  # side path from the drive to the back garden along the house
  b.box_minmax("path", (6.6, DY1, 0.0), (7.6, 5.8, 0.009), "stone_paving", collide=False, group=2)
  # back patio
  PX0, PX1, PY1 = -2.2, 3.6, 9.2
  b.box_minmax("patio", (PX0, YB + TE, 0.0), (PX1, PY1, 0.009), "stone_paving", collide=False, group=2)
  b.box_minmax("path", (PX1, 5.8, 0.0), (7.6, 6.8, 0.009), "stone_paving", collide=False, group=2)
  # planting beds along the house front
  beds = [(XL + 0.1, YF - 1.0, -2.75, YF - TE - 0.05), (-0.25, YF - 1.0, XR - 0.1, YF - TE - 0.05),
          (LX0 + 0.5, 11.6, -4.0, 13.2),
          (LX0 + 0.5, -4.5, LX0 + 1.6, 9.5),  # west boundary bed along the hedge
          (7.8, 9.8, 9.8, 11.8)]  # tree bed in the back lawn
  for x0, y0, x1, y1 in beds:
    b.box_minmax("bed", (x0, y0, 0.0), (x1, y1, 0.03), "dirt", collide=False, group=2)

  # patio dining set (teak) + two loungers
  pz = 0.009
  _box(b, "patio_furn", (-0.6, 7.0, 0.72 + pz), (1.2, 7.9, 0.76 + pz), "deck_wood", collide=False)
  for lx, ly in ((-0.5, 7.08), (1.1, 7.08), (-0.5, 7.82), (1.1, 7.82)):
    _box(b, "patio_furn", (lx - 0.03, ly - 0.03, pz), (lx + 0.03, ly + 0.03, 0.72 + pz), "deck_wood", collide=False)
    b.box_minmax("f1_prop", (lx - 0.03, ly - 0.03, pz), (lx + 0.03, ly + 0.03, 0.72 + pz), "collider", group=1)
  b.box_minmax("f1_prop", (-0.6, 7.0, 0.72), (1.2, 7.9, 0.76 + pz), "collider", group=1)
  for by in (6.55, 8.35):
    _box(b, "patio_furn", (-0.5, by - 0.18, 0.4 + pz), (1.1, by + 0.18, 0.45 + pz), "deck_wood", collide=False)
    for lx in (-0.42, 1.02):
      _box(b, "patio_furn", (lx - 0.03, by - 0.15, pz), (lx + 0.03, by + 0.15, 0.4 + pz), "deck_wood", collide=False)
    b.box_minmax("f1_prop", (-0.5, by - 0.18, pz), (1.1, by + 0.18, 0.45 + pz), "collider", group=1)
  fp(props, "patio table", "f1", -0.6, 6.37, 1.2, 8.53, 0.76, group="patio")
  for lx in (2.3, 3.1):  # sun loungers
    _box(b, "patio_furn", (lx - 0.3, 7.0, 0.28 + pz), (lx + 0.3, 8.9, 0.33 + pz), "deck_wood", collide=False)
    b.box("patio_furn", (lx, 7.15, 0.5 + pz), (0.3, 0.22, 0.03), "deck_wood", euler=(-0.9, 0, 0), collide=False)
    _box(b, "patio_furn", (lx - 0.27, 7.3, 0.33 + pz), (lx + 0.27, 8.85, 0.38 + pz), "fabric_white", collide=False)
    _box(b, "patio_furn", (lx - 0.3, 7.0, pz), (lx + 0.3, 8.9, 0.28 + pz), "metal_post", collide=False)
    b.box_minmax("f1_prop", (lx - 0.3, 7.0, pz), (lx + 0.3, 8.9, 0.6), "collider", group=1)
    fp(props, "lounger", "f1", lx - 0.3, 7.0, lx + 0.3, 8.9, 0.6)
  place(b, "potted_plant_02", PX0 + 0.45, YB + 0.55, 0.009, N, "f1", label="plant patio L")
  place(b, "potted_plant_02", PX1 - 0.45, YB + 0.55, 0.009, N, "f1", label="plant patio R")

  # boundary: hedges on the sides and back, low hedge across the front with gaps
  hedge_side = [[LX0, LY0], [LX0, LY1], [LX1, LY1], [LX1, LY0]]
  for (x0, y0), (x1, y1) in zip(hedge_side, hedge_side[1:]):
    b.box_minmax("hedge", (min(x0, x1) - 0.3, min(y0, y1) - 0.3, 0.0), (max(x0, x1) + 0.3, max(y0, y1) + 0.3, 1.4), "collider", group=1)
  front_hedges = [[[LX0, LY0], [-2.6, LY0]], [[-0.4, LY0], [DX0 - 0.4, LY0]], [[DX1 + 0.4, LY0], [LX1, LY0]]]
  for (x0, y0), (x1, y1) in front_hedges:
    b.box_minmax("hedge", (x0, y0 - 0.25, 0.0), (x1, y0 + 0.25, 0.8), "collider", group=1)
  # letterbox + house number post by the path
  _box(b, "letterbox", (-3.0, -11.0, 0.0), (-2.8, -10.8, 1.0), "metal_post")
  _box(b, "letterbox", (-3.12, -11.06, 1.0), (-2.68, -10.74, 1.25), "metal_post")
  # trees (decor draws them; trunk colliders here)
  trees_broad = [[-10.0, -9.9], [4.9, -10.6], [-8.6, 10.4], [8.8, 10.8]]
  trees_birch = [[-9.3, 1.0], [-9.0, 4.6], [10.8, 3.4], [11.0, -6.0]]
  trees_conifer = [[-10.8, 12.8], [10.9, 12.9]]
  for x, y in trees_broad + trees_birch + trees_conifer:
    b.cyl("tree_trunk", (x, y, 1.5), 0.16, 1.5, "collider", group=1)
  bushes_front = [[-5.4, -6.0], [-3.4, -6.0], [0.5, -6.0], [2.6, -6.0], [4.7, -6.0]]

  # =========================================================================================
  issues = lint_overlaps(props.footprints, WALLS)
  for msg in issues:
    print("  LINT", msg)

  # remove props this builder no longer uses
  for d in props_dir.iterdir():
    if d.is_dir() and d.name not in props.used_models:
      shutil.rmtree(d)
  props.copy()
  b.write(OUT / "house", extra_world=world)

  # =========================================================================================
  # Regions + labels
  # =========================================================================================
  def rect(x0, y0, x1, y1):
    return [[round(x0, 3), round(y0, 3)], [round(x1, 3), round(y0, 3)], [round(x1, 3), round(y1, 3)], [round(x0, 3), round(y1, 3)]]

  def reg(id_, label, floor, poly, wp, yaw, tags, pin=None):
    return dict(id=id_, label=label, floor=floor, polygon=poly, waypoint=dict(x=wp[0], y=wp[1], yaw=round(yaw, 4)),
                tags=tags, _pin=pin or wp)

  regions = [
    reg("entry_hall", "Entry hall", "f1", rect(XH, YF, XLV, YR), (-1.5, -3.0), N, ["room", "entry"], (-1.5, -2.6)),
    reg("stairs_bottom", "Stairs (bottom)", "f1", rect(STAIR_X0, YF, XLV, STAIR_Y0), (-0.05, -4.75), N, ["stairs"]),
    reg("study", "Study", "f1", rect(XL, YF, XH, YST), (-3.9, -3.1), W_, ["room", "office"], (-4.2, -3.5)),
    reg("powder_room", "Powder room", "f1", rect(XLP, YST, XH, YR), (-2.95, -0.95), W_, ["room", "bathroom"], (-3.2, -0.8)),
    reg("laundry", "Laundry", "f1", rect(XL, YST, XLP, YR), (-4.65, -0.85), W_, ["room", "utility"], (-4.9, -0.8)),
    reg("living_room", "Living room", "f1", rect(XLV, YF, XR, YR), (1.75, -0.95), E, ["room"], (3.3, -2.4)),
    reg("kitchen", "Kitchen", "f1", rect(XL, YR, XH, YB), (-4.0, 4.2), W_, ["room", "kitchen"], (-4.3, 2.5)),
    reg("dining_room", "Dining area", "f1", rect(XH, YR, 2.2, YB), (0.4, 1.4), N, ["room", "dining"], (0.4, 3.0)),
    reg("family_room", "Family area", "f1", rect(2.2, YR, XR, YB), (3.4, 1.6), N, ["room"], (4.1, 3.0)),
    reg("front_yard", "Front yard", "f1", rect(LX0, LY0, DX0, YF), (-1.5, -8.6), N, ["outdoor"], (-5.0, -8.6)),
    reg("driveway", "Driveway", "f1", rect(DX0, -13.05, LX1, DY1), (8.2, -6.0), N, ["outdoor"], (8.2, -6.0)),
    reg("side_yard_west", "West side yard", "f1", rect(LX0, YF, XL, YB), (-8.5, -2.0), N, ["outdoor"], (-8.5, 0.0)),
    reg("side_yard_east", "East side path", "f1", rect(XR, DY1, LX1, YB), (7.1, 2.5), N, ["outdoor"], (8.5, 2.5)),
    reg("patio", "Patio", "f1", rect(PX0, YB, PX1, PY1), (-1.4, 6.6), N, ["outdoor"], (0.3, 7.5)),
    reg("back_garden", "Back garden", "f1",
        [[LX0, YB], [PX0, YB], [PX0, PY1], [PX1, PY1], [PX1, YB], [LX1, YB], [LX1, LY1], [LX0, LY1]],
        (5.5, 10.5), N, ["outdoor"], (5.5, 10.5)),
    # upper floor
    reg("stairs_top", "Stairs (top)", "f2", rect(STAIR_X0, YC0, XLV, YC1), (-0.03, 0.15), N, ["stairs"]),
    reg("landing", "Landing", "f2", rect(XLN, YC0, XLV, YC1), (-1.3, 0.15), W_, ["corridor"], (-2.3, 0.15)),
    reg("homework_nook", "Homework nook", "f2", rect(XB3, YC1, XLV, YB), (-0.75, 2.8), N, ["room", "office"], (-0.75, 3.2)),
    reg("bedroom_2", "Front bedroom", "f2", rect(XL, YF, XH, YC0), (-3.25, -2.0), W_, ["room", "bedroom"], (-4.2, -3.0)),
    reg("bedroom_2_robe", "Front bedroom robe", "f2", rect(XL, YC0, XLN, YC1), (-4.8, 0.15), W_, ["room", "closet"]),
    reg("bedroom_3", "Back bedroom", "f2", rect(XL, YC1, XB3, YB), (-3.4, 2.0), W_, ["room", "bedroom"], (-4.0, 3.4)),
    reg("bathroom", "Family bathroom", "f2", rect(XH, YF, XBA, YC0), (-1.6, -2.6), S, ["room", "bathroom"], (-1.6, -2.6)),
    reg("master_bedroom", "Master bedroom", "f2", rect(XLV, YF, XR, YC1), (2.3, -1.0), E, ["room", "bedroom"], (3.0, -2.6)),
    reg("walk_in_robe", "Walk-in robe", "f2", rect(XLV, YC1, XRB, YB), (1.95, 2.0), N, ["room", "closet"], (1.9, 3.2)),
    reg("ensuite", "Ensuite", "f2", rect(XRB, YC1, XR, YB), (4.4, 2.0), N, ["room", "bathroom"], (4.4, 3.0)),
  ]
  def pose(x, y, yaw):
    return dict(x=round(x, 3), y=round(y, 3), yaw=round(yaw, 4))

  def stair_flight():
    """Annotated-map data for the classical navigator's stair traversal (src/nav/stairs.ts).
    Clear width runs from the inner face of the glass balustrade collider to the living-room
    wall. entry: where a robot on that floor lines up to start the flight (on the centre line,
    facing it); exit: where it stops after arriving on that floor from the other one.
    rise / run / nosing are the flight's geometry: navigation compares them with the range
    each walking policy handles (catalog.ts `stairs.limits`) before sending a robot up or down."""
    x0 = STAIR_X0 + 0.028  # inner face of f1_stairglass_col
    cx = (x0 + STAIR_X1) / 2
    return dict(
      width=round(STAIR_X1 - x0, 3), risers=STEPS + 1, rise=RISE, run=RUN, nosing=0.02, height=F2,
      flight=dict(bottom=[round(cx, 3), round(STAIR_Y0, 3)], top=[round(cx, 3), round(STAIR_Y1, 3)]),
      floors={
        "f1": dict(entry=pose(cx, STAIR_Y0 - 0.6, N), exit=pose(cx, STAIR_Y0 - 0.45, S)),
        "f2": dict(entry=pose(cx, STAIR_Y1 + 0.5, S), exit=pose(cx, STAIR_Y1 + 0.35, N)),
      })

  door_ = lambda a, b_, p, **kw: dict(**{"from": a, "to": b_}, type=kw.pop("type", "door"), point=[round(p[0], 3), round(p[1], 3)],
                                      traversable=kw.pop("traversable", True), **kw)
  connections = [
    door_("front_yard", "entry_hall", (-1.5, YF), type="door"),
    door_("entry_hall", "stairs_bottom", (-0.05, -4.6), type="open"),
    door_("entry_hall", "study", (XH, -2.95)),
    door_("entry_hall", "powder_room", (XH, -0.9)),
    door_("entry_hall", "living_room", (XLV, -4.9)),
    door_("entry_hall", "dining_room", (-1.52, YR), type="open"),
    door_("dining_room", "kitchen", (XH, 3.0), type="open"),
    door_("dining_room", "family_room", (2.2, 2.5), type="open"),
    door_("living_room", "family_room", (3.0, YR), type="open"),
    door_("kitchen", "laundry", (-4.85, YR)),
    door_("dining_room", "patio", (1.15, YB), type="sliding_door"),
    door_("patio", "back_garden", (PX1, 7.5), type="open"),
    door_("front_yard", "driveway", (DX0, -8.0), type="open"),
    door_("front_yard", "side_yard_west", (-9.0, YF), type="open"),
    door_("side_yard_west", "back_garden", (-9.0, YB), type="open"),
    door_("driveway", "side_yard_east", (7.1, DY1), type="open"),
    door_("side_yard_east", "back_garden", (7.1, YB), type="open"),
    door_("stairs_bottom", "stairs_top", (-0.03, -2.4), type="stairs", traversable=False, stairs=stair_flight(),
          note=STAIR_NOTE),
    door_("stairs_top", "landing", (STAIR_X0, 0.15), type="open"),
    door_("landing", "bedroom_2", (-3.35, YC0)),
    door_("landing", "bathroom", (-1.9, YC0)),
    door_("landing", "master_bedroom", (XLV, 0.15)),
    door_("landing", "bedroom_3", (-3.25, YC1)),
    door_("landing", "homework_nook", (-0.75, YC1), type="open"),
    door_("bedroom_2", "bedroom_2_robe", (-5.1, YC0), type="open"),
    door_("master_bedroom", "walk_in_robe", (1.85, YC1)),
    door_("master_bedroom", "ensuite", (4.85, YC1)),
  ]
  pins = {r["id"]: r.pop("_pin") for r in regions}
  regions_doc = {
    "format": "robot-playground/regions@1",
    "scene": "house",
    "frame": "world",
    "units": "meters",
    "source": "Contemporary two-storey family house, modelled on current volume-builder plans (see attribution/house.md)",
    "floors": [{"id": "f1", "label": "Ground floor", "z": 0.0}, {"id": "f2", "label": "Upper floor", "z": F2}],
    "regions": regions,
    "connections": connections,
  }
  write_atomic(OUT / "house" / "regions.json", json.dumps(regions_doc, indent=2))
  labels = {
    "format": "robot-playground/labels@1",
    "scene": "house",
    "source": "Operator name pins: one point (roughly the middle of the room) and a name per room, placed on the robot's map. "
              "Room extents and doorways are worked out from the SLAM map at run time (src/agent/roomMap.ts).",
    "floor_labels": {"f1": "Ground floor", "f2": "Upper floor"},
    "floors": {fl: [dict(id=r["id"], label=r["label"], point=[round(pins[r["id"]][0], 2), round(pins[r["id"]][1], 2)], tags=r["tags"])
                    for r in regions if r["floor"] == fl] for fl in ("f1", "f2")},
  }
  write_atomic(OUT / "house" / "labels.json", json.dumps(labels, indent=1))

  # =========================================================================================
  # Decor
  # =========================================================================================
  house_hole = rect(XL - 0.25, YF - 0.25, XR + 0.25, YB + 0.25)
  holes = [house_hole,
           rect(-2.15, LY0 - 0.2, -0.85, YF),  # front path
           rect(-2.7, -6.9, -0.3, YF),
           rect(-0.5, -7.7, 6.7, -6.7),
           rect(DX0 - 0.1, LY0 - 0.2, DX1 + 0.1, DY1 + 0.1),  # drive
           rect(6.5, DY1, 7.7, 6.9),  # side path
           rect(PX0 - 0.1, YB, PX1 + 0.1, PY1 + 0.1),  # patio
           rect(PX1, 5.7, 7.7, 6.9),
           ] + [rect(x0 - 0.05, y0 - 0.05, x1 + 0.05, y1 + 0.05) for x0, y0, x1, y1 in beds]
  decor = [{"kind": "grass", "polygon": rect(LX0 + 0.35, LY0 + 0.3, LX1 - 0.35, LY1 - 0.35), "exclude": holes,
            "density": 30, "seed": 1, "height": 0.09, "colors": ["#4f7a35", "#86ad55", "#a9b36a"]}]
  decor += [
    {"kind": "bushes", "points": bushes_front, "scale": [0.42, 0.55], "seed": 31},
    {"kind": "flowers", "polygon": rect(*beds[0]), "density": 5, "seed": 21, "colors": ["#ffffff", "#c9b8e8", "#e8e4f0"]},
    {"kind": "flowers", "polygon": rect(*beds[1]), "density": 5, "seed": 22, "colors": ["#ffffff", "#c9b8e8", "#e8e4f0"]},
    {"kind": "flowers", "polygon": rect(*beds[2]), "density": 6, "seed": 23, "colors": ["#ffffff", "#f3c6d0", "#c9b8e8"]},
    {"kind": "bushes", "points": [[-10.0, 12.4], [-7.5, 12.6], [-5.2, 12.4]], "scale": [0.5, 0.7], "seed": 32},
    {"kind": "bushes", "points": [[-10.9, -3.6], [-10.9, -1.2], [-11.0, 2.6], [-10.9, 6.4], [-11.0, 8.6]], "scale": [0.45, 0.65], "seed": 33},
    {"kind": "flowers", "polygon": rect(*beds[3]), "density": 4, "seed": 24, "colors": ["#ffffff", "#c9b8e8", "#f3c6d0"]},
    {"kind": "flowers", "polygon": rect(*beds[4]), "density": 5, "seed": 25, "colors": ["#ffffff", "#e8e4f0", "#f9d56e"]},
    {"kind": "trees", "points": trees_broad, "scale": [0.95, 1.2], "species": "broadleaf", "seed": 51},
    {"kind": "trees", "points": trees_birch, "scale": [0.85, 1.05], "species": "birch", "seed": 52},
    {"kind": "trees", "points": trees_conifer, "scale": [0.9, 1.1], "species": "conifer", "seed": 53},
    {"kind": "hedge", "path": hedge_side, "height": 1.4, "width": 0.6},
  ] + [{"kind": "hedge", "path": p, "height": 0.8, "width": 0.5} for p in front_hedges]

  scene = {
    "id": "house",
    "mjcf": "scene.xml",
    "assets": [],
    "regions": "regions.json",
    "spawn": {"g1": {"pos": [-1.7, 1.9, 0], "yaw": round(N, 4)}, "go2": {"pos": [-1.7, 1.9, 0], "yaw": round(N, 4)}},
    "cutaway": {"prefix": "f2_", "floor": "f2", "showAboveZ": F2 - 0.5},
    "camera": {"distance": 3.6, "height": 5.4},
    "ambient": 1.25,
    "lights": [
      {"type": "point", "pos": [3.2, -2.4, 2.5], "color": "#fff1e0", "intensity": 10, "distance": 7},  # living
      {"type": "point", "pos": [-4.2, 2.7, 2.5], "color": "#fff1e0", "intensity": 6, "distance": 7},  # kitchen
      {"type": "point", "pos": [2.0, 3.0, 2.5], "color": "#fff1e0", "intensity": 9, "distance": 7.5},  # dining / family
      {"type": "point", "pos": [-2.6, -3.0, 2.5], "color": "#fff1e0", "intensity": 6, "distance": 6},  # hall + study
      {"type": "point", "pos": [3.0, -2.4, 5.4], "color": "#fff1e0", "intensity": 8, "distance": 6},  # master
      {"type": "point", "pos": [-4.2, -2.6, 5.4], "color": "#fff1e0", "intensity": 5, "distance": 5},  # bedroom 2 + bath
      {"type": "point", "pos": [-3.0, 3.2, 5.4], "color": "#fff1e0", "intensity": 5, "distance": 5},  # bedroom 3 + nook
      {"type": "point", "pos": [3.6, 3.0, 5.4], "color": "#fff1e0", "intensity": 5, "distance": 5},  # robe + ensuite
    ],
    "props": b.props,
    "decor": decor,
  }
  write_atomic(OUT / "house" / "scene.json", json.dumps(scene, indent=1))
  size = sum(p.stat().st_size for p in (OUT / "house").rglob("*") if p.is_file())
  ncol = sum(1 for g in b.geoms if 'contype="0"' not in g)
  print(f"house: {len(b.geoms)} geoms ({ncol} colliding), {len(b.props)} props ({len(props.used_models)} models), "
        f"{size / 1e6:.1f} MB, {len(regions)} regions, {len(decor)} decor items, {len(issues)} lint issues")
