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
import tokyo_assets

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


def wall(b, axis, c, a0, a1, ops=(), mats=("paint_cloth", "paint_cloth"), t=TI, ext=0, trim="trim_white"):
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
      seg(b, "f1_win", axis, s0 - 0.03, s1 + 0.03, lo_t - 0.03, hi_t + 0.01, 0.87, 0.904, "alu", collide=False)  # sill, 4 mm above the wall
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
    """Low Japanese-profile sofa in [x0,x1]x[y0,y1] (backrest on side `back`, 'w' or 'e'): slim oak
    legs, thin arms, separate seat and back cushions, two scatter cushions."""
    v, b = self.vbox, self.b
    assert back in ("w", "e")
    for lx in (x0 + 0.05, x1 - 0.08):
      for ly in (y0 + 0.05, y1 - 0.08):
        v((lx, ly, 0.0), (lx + 0.03, ly + 0.03, 0.14), "veneer_oak")
    v((x0, y0, 0.14), (x1, y1, 0.3), mat)  # base
    arm = 0.1
    bx0, bx1 = (x0, x0 + 0.16) if back == "w" else (x1 - 0.16, x1)
    v((bx0, y0, 0.3), (bx1, y1, 0.6), mat)  # low back frame
    v((x0, y0, 0.3), (x1, y0 + arm, 0.52), mat)  # arms
    v((x0, y1 - arm, 0.3), (x1, y1, 0.52), mat)
    sx0, sx1 = (bx1, x1) if back == "w" else (x0, bx0)
    ym = (y0 + y1) / 2
    for a, c in ((y0 + arm, ym - 0.008), (ym + 0.008, y1 - arm)):
      v((sx0 + 0.01, a + 0.005, 0.3), (sx1 - 0.015, c - 0.005, 0.43), mat + "_cushion")  # seat cushion
      bb = (bx1, bx1 + 0.14) if back == "w" else (bx0 - 0.14, bx0)
      tilt = -0.2 if back == "w" else 0.2
      b.box("f1_furn", ((bb[0] + bb[1]) / 2 + (0.03 if back == "w" else -0.03), (a + c) / 2, 0.6),
            (0.07, (c - a) / 2 - 0.02, 0.17), mat + "_cushion", collide=False, euler=(0.0, tilt, 0.0))
    # scatter cushions leaning in the corners
    for yy, m, sgn in ((y0 + arm + 0.24, "fabric_indigo", 1), (y1 - arm - 0.24, "fabric_sage", -1)):
      xx = bx1 + 0.24 if back == "w" else bx0 - 0.24
      b.box("f1_furn", (xx, yy, 0.6), (0.06, 0.2, 0.17), m, collide=False,
            euler=(0.25 * sgn, -0.25 if back == "w" else 0.25, 0.3 * sgn))
    self.collider(x0, y0, x1, y1, 0.74)
    self.fp(name, x0, y0, x1, y1, 0.74)

  def table(self, x0, y0, x1, y1, h=0.72, top="veneer_oak", leg="veneer_oak", name="table", group=None, leg_w=0.045, inset=0.06):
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
        b.box("f1_furn", (*at(la, ld), 0.21), (0.017, 0.017, 0.21), "veneer_oak", yaw=face, collide=False)
    b.box("f1_furn", (*at(0, 0), 0.43), (0.22, 0.22, 0.02), "veneer_oak", yaw=face, collide=False)
    b.box("f1_furn", (*at(0.01, 0), 0.46), (0.2, 0.2, 0.015), seat, yaw=face, collide=False)
    for ld in (-0.19, 0.19):
      b.box("f1_furn", (*at(-0.2, ld), 0.62), (0.017, 0.017, 0.2), "veneer_oak", yaw=face, collide=False)
    b.box("f1_furn", (*at(-0.205, 0), 0.74), (0.014, 0.21, 0.07), "veneer_oak", yaw=face, collide=False)
    b.box("f1_prop", (*at(0, 0), 0.4), (0.22, 0.22, 0.4), "collider", yaw=face, group=1)
    self.props.footprints.append(dict(name=name, floor="f1", cx=x, cy=y, hx=0.22, hy=0.22, yaw=face, z0=0, z1=0.84, group=group))

  def bed(self, x0, y0, x1, y1, head: str, duvet="fabric_duvet", name="bed"):
    """Low platform bed (light oak frame, 0.3 m), headboard on side `head` ('w','e','n','s')."""
    v = self.vbox
    v((x0 + 0.05, y0 + 0.05, 0.0), (x1 - 0.05, y1 - 0.05, 0.06), "wood_dark_leg")
    v((x0, y0, 0.06), (x1, y1, 0.26), "veneer_oak")
    v((x0 + 0.04, y0 + 0.04, 0.26), (x1 - 0.04, y1 - 0.04, 0.46), "fabric_white")
    hb = 0.06
    if head in ("w", "e"):
      hx0, hx1 = (x0 - hb, x0) if head == "w" else (x1, x1 + hb)
      v((hx0, y0, 0.06), (hx1, y1, 0.9), "veneer_oak")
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
      v((x0, hy0, 0.06), (x1, hy1, 0.9), "veneer_oak")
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
  "vinyl_bath": "0.4 0.41 0.43 1",  # unit-bath floor: fine dark-grey matte grid
  "vinyl_wash": "0.9 0.89 0.86 1",  # washroom / toilet cushion floor
  "tatami_floor": "1 1 1 1",
  "vinyl_balcony": "0.66 0.66 0.64 1",
  "vinyl_corridor": "0.56 0.56 0.55 1",
  "concrete_slab": "0.7 0.7 0.69 1",
  # walls: flat off-white cloth wallpaper (plain material, no blotchy plaster texture)
  "paint_cloth": "0.95 0.94 0.92 1",
  "paint_juraku": "0.8 0.74 0.62 1",
  "paint_greige": "0.84 0.81 0.76 1",
  "panel_bath": "0.94 0.94 0.93 1",
  "panel_bath_accent": "0.62 0.66 0.68 1",
  "tile_wall_kitchen": "0.95 0.95 0.94 1",
  "facade": "0.78 0.78 0.76 1",
  "section_grey": "0.66 0.66 0.64 1",
  "trim_white": "0.99 0.99 0.98 1",
  "alu": "0.62 0.64 0.66 1",
  "metal_alu_dark": "0.28 0.29 0.3 1",
  "glass_window": "0.86 0.9 0.92 0.08",
  "glass_rail": "0.86 0.9 0.92 0.08",
  "glass_frosted_corridor": "0.36 0.4 0.48 0.85",
  "glass_frosted_bath": "0.95 0.96 0.97 0.6",
  "mirror_wash": "0.95 0.95 0.95 1",
  # furniture / fixtures: flush oak veneer (plain, no plank joints), white lacquer
  "veneer_oak": "0.8 0.67 0.5 1",
  "veneer_oak_pale": "0.85 0.75 0.6 1",
  "lacquer_white": "0.94 0.94 0.92 1",
  "wood_dark": "0.5 0.42 0.35 1",
  "wood_dark_leg": "0.22 0.18 0.15 1",
  "wood_dark_door": "0.6 0.48 0.4 1",
  "cabinet_greige": "0.86 0.84 0.8 1",
  "cabinet_white": "0.95 0.95 0.94 1",
  "appliance_white": "0.95 0.95 0.95 1",
  "marble_top": "0.97 0.96 0.94 1",
  "stainless_sink": "0.85 0.86 0.87 1",
  "brushed_metal_hood": "0.88 0.88 0.88 1",
  "metal_dark": "0.07 0.07 0.08 1",
  "metal_steel": "0.8 0.81 0.83 1",
  "fabric_sofa": "0.74 0.7 0.64 1",
  "fabric_sofa_cushion": "0.79 0.76 0.7 1",
  "fabric_indigo": "0.26 0.31 0.44 1",
  "fabric_sage": "0.55 0.6 0.5 1",
  "fabric_seat": "0.62 0.6 0.55 1",
  "fabric_white": "0.97 0.96 0.94 1",
  "fabric_pillow": "0.93 0.92 0.89 1",
  "fabric_pillow_b": "0.7 0.74 0.72 1",
  "fabric_duvet": "0.74 0.76 0.72 1",
  "fabric_duvet_blue": "0.56 0.62 0.7 1",
  "fabric_rug": "0.83 0.8 0.74 1",
  "fabric_rug_grey": "0.6 0.6 0.58 1",
  "fabric_zabuton": "0.3 0.34 0.42 1",
  "fabric_zabuton_top": "0.34 0.38 0.46 1",
  "fabric_sheer": "0.97 0.96 0.93 0.78",
  "fabric_clothes_a": "0.3 0.32 0.36 1",
  "fabric_clothes_b": "0.78 0.74 0.66 1",
  "fabric_clothes_c": "0.55 0.6 0.66 1",
  "fabric_fusuma": "0.93 0.9 0.82 1",
  "shoji_paper": "1 0.98 0.94 1",
  "ceramic_white": "0.97 0.97 0.96 1",
  "water": "0.7 0.85 0.95 0.6",
  "light_panel": "1 0.97 0.92 1",
  "light_strip": "1 0.86 0.66 1",
  "light_andon": "1 0.85 0.6 1",
  "light_tv": "0.05 0.06 0.08 1",
  # our tower's lit units (the skyline itself is the generated city/skyline.gltf prop)
  "light_win_warm": "0.85 0.62 0.36 1",
  "light_win_dim": "0.5 0.38 0.24 1",
  "collider": "0 0 0 0.002",
}


def _strip_transmission(props_dir) -> None:
  """KHR_materials_transmission (the wall clock's glass) makes three.js render a whole extra
  transmission pass of the scene every frame; in software rendering that stalls the page.
  Replace it with plain alpha-blended glass."""
  for p in props_dir.glob("*/*.gltf"):
    d = json.loads(p.read_text())
    changed = False
    for m in d.get("materials", []):
      e = m.get("extensions", {})
      if "KHR_materials_transmission" in e:
        e.pop("KHR_materials_transmission")
        e.pop("KHR_materials_volume", None)
        pbr = m.setdefault("pbrMetallicRoughness", {})
        pbr["baseColorFactor"] = pbr.get("baseColorFactor", [1, 1, 1, 1])[:3] + [0.15]
        m["alphaMode"] = "BLEND"
        if not e:
          m.pop("extensions")
        changed = True
    for k in ("extensionsUsed", "extensionsRequired"):
      if k in d:
        d[k] = [x for x in d[k] if x not in ("KHR_materials_transmission", "KHR_materials_volume")]
        if not d[k]:
          d.pop(k)
    if changed:
      p.write_text(json.dumps(d))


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
  art_built: set[str] = set()

  def art(x, y, z, face, art_id, w, h, frame="oak"):
    """Generated framed print, back flat on the wall surface at (x, y), centre height z."""
    if art_id not in art_built:
      tokyo_assets.build_art(props_dir / "art", art_id, w, h, frame)
      art_built.add(art_id)
    b.props.append({"url": f"props/art/{art_id}.gltf", "pos": [round(x, 4), round(y, 4), z], "yaw": round(face, 4),
                    "scale": 1.0, "floor": "f1"})

  def nightstand(x0, y0, x1, y1, name, lamp_at=None):
    """Light-oak nightstand with a drawer, optional small washi bedside lamp."""
    v((x0, y0, 0.0), (x1, y1, 0.04), "wood_dark_leg")
    v((x0, y0, 0.04), (x1, y1, 0.46), "veneer_oak")
    cx_, cy_ = (x0 + x1) / 2, (y0 + y1) / 2
    f.collider(x0, y0, x1, y1, 0.46)
    f.fp(name, x0, y0, x1, y1, 0.46)
    if lamp_at:
      b.cyl("f1_furn", (cx_, cy_, 0.47), 0.06, 0.01, "veneer_oak", collide=False)
      b.cyl("f1_furn", (cx_, cy_, 0.56), 0.008, 0.09, "metal_dark", collide=False)
      b.cyl("f1_furn", (cx_, cy_, 0.69), 0.09, 0.08, "shoji_lamp", collide=False)
    return cx_, cy_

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
  fin(X0, YBW, XBA, YLD, "vinyl_bath", top=0.006)  # unit bath
  fin(XBA, YWT, XCW, YLD, "vinyl_wash", top=0.006)  # washroom
  fin(XBA, YTB, XCW, YWT, "vinyl_wash", top=0.006)  # toilet
  # genkan: tile up to the agarikamachi line (flush), then wood
  YKAMA = -4.15
  fin(XCW, Y0, XGE, YKAMA, "tile_floor_genkan", top=0.006)
  b.box_minmax("f1_floor", (XCW + TI, YKAMA - 0.01, 0.0), (XCE - TI, YKAMA + 0.07, 0.008), "wood_dark", collide=False)
  fin(X0 - TE, YBAL0, X1 + TE, YBAL1, "vinyl_balcony", top=0.006)

  # ---------------------------------------------------------------------------------------
  # Walls
  # ---------------------------------------------------------------------------------------
  # exterior: west and east (neighbour units), south (common corridor) with frosted windows
  wall(b, "y", X0, Y0 - TE, Y1, ext=-1)
  wall(b, "y", X1, Y0 - TE, Y1, ext=1)
  wall(b, "x", Y0, X0, X1, ext=-1, ops=[(-3.4, -1.9, "window"), (1.4, 2.6, "window")])
  # front door (closed): leaf on the inside face of the south wall. It sits east of the shoe
  # cabinet (which runs along the west wall of the genkan, front face at x -0.22), hinged on the
  # east jamb with the pull handle on the free (west) edge.
  DL, DR = -0.12, 0.74  # leaf edges (0.86 m steel door), 80 mm frame each side
  v((DL, Y0 + 0.0, 0.0), (DR, Y0 + 0.03, 2.1), "wood_dark_door")  # walnut-veneer steel door
  v((DL - 0.08, Y0, 0.0), (DL, Y0 + 0.05, 2.18), "metal_alu_dark")  # frame
  v((DR, Y0, 0.0), (DR + 0.08, Y0 + 0.05, 2.18), "metal_alu_dark")
  v((DL - 0.08, Y0, 2.1), (DR + 0.08, Y0 + 0.05, 2.18), "metal_alu_dark")
  hx_ = DL + 0.095  # long pull handle near the free edge
  v((hx_, Y0 + 0.07, 0.7), (hx_ + 0.025, Y0 + 0.095, 1.5), "metal_steel")
  v((hx_, Y0 + 0.03, 0.72), (hx_ + 0.025, Y0 + 0.07, 0.75), "metal_steel")
  v((hx_, Y0 + 0.03, 1.45), (hx_ + 0.025, Y0 + 0.07, 1.48), "metal_steel")
  v((hx_ + 0.045, Y0 + 0.03, 1.0), (hx_ + 0.075, Y0 + 0.05, 1.14), "metal_dark")  # lock
  dc_ = (DL + DR) / 2
  v((dc_ - 0.02, Y0 + 0.03, 1.48), (dc_ + 0.02, Y0 + 0.04, 1.52), "metal_steel")  # door viewer
  v((dc_ - 0.18, Y0 + 0.03, 0.84), (dc_ + 0.18, Y0 + 0.045, 0.9), "metal_steel")  # letter slot flap

  # corridor walls
  wall(b, "y", XCW, Y0, YLD, ops=[(-2.95, -2.0, "door"), (-1.72, -0.77, "door"), (-0.22, 0.73, "door")],
       mats=("paint_cloth", "paint_cloth"))
  wall(b, "y", XCE, YGE, YLD, ops=[(-2.95, -2.0, "door")])
  wall(b, "x", YGE, XCE - TI, XGE + TI)  # genkan | bedroom-2 nook
  wall(b, "y", XGE, Y0, YGE)  # genkan | bedroom 2
  wall(b, "x", YTB, XCE + TI, X1)  # bedroom 2 | kitchen

  # interior door leaves (light oak flush doors, steel levers), swung 90 deg into the room and
  # resting flat against the adjacent side wall, so they never narrow the opening
  def door_leaf(x_wall, y_hinge, sx, sy, w=0.9):
    """Leaf hinged at (x_wall, y_hinge) on a y-running wall, opened toward sx (+1 east / -1 west),
    lying on the side sy (+1: leaf at y_hinge..+0.04, -1: y_hinge-0.04..y_hinge)."""
    x0, x1 = sorted((x_wall + sx * TI, x_wall + sx * (TI + w)))
    y0, y1 = sorted((y_hinge, y_hinge + sy * 0.04))
    v((x0, y0, 0.005), (x1, y1, DOOR_H - 0.01), "veneer_oak_pale")
    lx = x1 - 0.06 if sx > 0 else x0 + 0.06  # lever at the free edge, both faces
    v((lx - 0.06, y0 - 0.025, 0.98), (lx + 0.06, y1 + 0.025, 1.0), "metal_steel")
    f.collider(x0, y0, x1, y1, DOOR_H)

  door_leaf(XCW, -2.0, -1, 1)  # main bedroom: rests on the toilet wall of the nook
  door_leaf(XCE, -2.0, 1, 1)  # bedroom 2: rests on the kitchen wall
  door_leaf(XCW, -1.72, -1, -1)  # toilet: rests on the south wall
  door_leaf(XCW, -0.22, -1, -1)  # washroom: rests on the south wall
  # west block
  wall(b, "x", YLD, X0, XWA, mats=("panel_bath", "paint_juraku"))  # bath, washroom | washitsu
  wall(b, "x", YLD, XWA, XCW + TI, mats=("panel_bath", "paint_cloth"))  # washroom | LD
  wall(b, "y", XBA, YWB, YLD, ops=[(-0.44, 0.16, "door")], mats=("panel_bath", "paint_cloth"))  # bath, WIC | washroom, toilet
  wall(b, "x", YBW, X0, XBA - TI, mats=("paint_cloth", "panel_bath"))  # WIC | bath
  wall(b, "x", YWT, XBA + TI, XCW - TI)  # toilet | washroom
  wall(b, "x", YTB, XBA + TI, XCW - TI)  # toilet | bedroom nook
  wall(b, "x", YWB, X0, XBA + TI, ops=[(-3.66, -2.76, "door")])  # WIC | bedroom
  # washitsu | LD: fusuma stack on a short wall at the south end, wide opening to the window
  YFU = 2.1
  seg(b, "f1_wall", "y", YLD + TI, YFU, XWA - TI, XWA + TI, 0, H, "paint_juraku")
  seg(b, "f1_wall", "y", YFU, Y1, XWA - 0.05, XWA + 0.05, 1.95, H, "paint_juraku", lint=False)  # small wall over the opening
  v((XWA - 0.055, YFU, 1.9), (XWA + 0.055, Y1, 1.95), "wood_dark")  # kamoi (lintel)
  # fusuma panels (slid back over the stub wall, both faces)
  for side in (-1, 1):
    xf = XWA + side * (TI + 0.012)
    for k in range(2):
      a0 = YLD + TI + 0.02 + k * 0.52
      v((min(xf, xf + side * 0.018), a0, 0.0), (max(xf, xf + side * 0.018), a0 + 0.5, 1.9), "fabric_fusuma")
      v((min(xf, xf + side * 0.022) - 0.002, a0 - 0.002, 0.0), (max(xf, xf + side * 0.022) + 0.002, a0 + 0.02, 1.902), "wood_dark")
      v((min(xf, xf + side * 0.022), a0 + 0.38, 0.85), (max(xf, xf + side * 0.024), a0 + 0.43, 0.93), "metal_dark")
  # the LD / corridor entrance: glazed sliding door, slid open into a pocket (frame only)
  for a in (-0.6, 0.57):
    v((a, YLD - TI - 0.01, 0.0), (a + 0.03, YLD + TI + 0.01, DOOR_H), "trim_white")
  v((-0.6, YLD - TI - 0.01, DOOR_H - 0.03), (0.6, YLD + TI + 0.01, DOOR_H), "trim_white")
  seg(b, "f1_wall", "x", -0.6, 0.6, YLD - 0.03, YLD + 0.03, DOOR_H, H, "paint_cloth", lint=False)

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
  for a in mull:  # slim 45 mm mullions, one full-height sheet per bay (no transom)
    v((a - 0.0225, GY - 0.05, 0.0), (a + 0.0225, GY + 0.05, 2.4), "metal_alu_dark")
  v((X0, GY - 0.05, 2.36), (X1, GY + 0.05, 2.4), "metal_alu_dark")
  v((X0, GY - 0.05, 0.0), (X1, GY + 0.05, 0.01), "alu")  # flush track
  # the open slider sits in front of the next fixed pane
  v((0.5, GY - 0.06, 0.0), (1.55, GY - 0.048, 2.36), "glass_window")
  v((0.5, GY - 0.075, 0.0), (0.53, GY - 0.051, 2.36), "metal_alu_dark")
  v((1.52, GY - 0.075, 0.0), (1.55, GY - 0.051, 2.36), "metal_alu_dark")
  # exterior side walls of the glass line
  seg(b, "f1_wall", "y", Y1, YBAL0, X0 - TE, X0, 0, H, "facade")
  seg(b, "f1_wall", "y", Y1, YBAL0, X1, X1 + TE, 0, H, "facade")

  # wet-room wall tiles (unit bath panels) and kitchen backsplash
  def tile_layer(axis, c, a0, a1, side, z1=H, mat="panel_bath"):
    t0 = c + side * TI
    seg(b, "f1_tile", axis, a0, a1, t0, t0 + side * 0.01, 0, z1, mat, collide=False)

  # ---------------------------------------------------------------------------------------
  # Genkan + corridor
  # ---------------------------------------------------------------------------------------
  # shoe cabinet (getabako), floating 0.25 m with an indirect light, mirror above
  sx0, sx1, sy0, sy1 = XCW + TI, XCW + TI + 0.36, Y0 + 0.02, -4.2  # clear of the door frame (x -0.2)
  v((sx0, sy0, 0.25), (sx1, sy1, 1.05), "cabinet_greige")
  f.panel_fronts("y", sx1, sy0, sy1, 0.25, 1.05, 2, "veneer_oak_pale", 1)
  v((sx0, sy0, 1.05), (sx1 + 0.005, sy1, 1.08), "marble_top")
  v((sx0 + 0.05, sy0 + 0.05, 0.22), (sx1 - 0.05, sy1 - 0.05, 0.25), "light_strip")
  # framed art above the cabinet (a mirror here would cost a second reflection capture)
  art(sx0, (sy0 + sy1) / 2, 1.55, E, "art_bamboo", 0.42, 0.56)
  f.collider(sx0, sy0, sx1, sy1, 1.08)
  f.fp("shoe cabinet", sx0, sy0, sx1, sy1, 1.08)
  # a few pairs of shoes on the tile under the floating cabinet, slippers at the step line
  for k, (yy, mat) in enumerate(((-4.95, "metal_dark"), (-4.72, "fabric_clothes_b"), (-4.5, "wood_dark_leg"))):
    for dy_ in (0.0, 0.11):
      v((sx0 + 0.06, yy + dy_, 0.006), (sx0 + 0.33, yy + dy_ + 0.09, 0.075 if k != 1 else 0.06), mat)
  for dx_ in (-0.12, 0.02):
    v((dx_, YKAMA + 0.1, 0.004), (dx_ + 0.1, YKAMA + 0.36, 0.03), "fabric_indigo")  # slippers (house side)
  # umbrella stand against the east wall of the genkan, beside (not in front of) the door
  ux_, uy_ = XGE - TI - 0.12, -4.5
  b.cyl("f1_furn", (ux_, uy_, 0.25), 0.11, 0.25, "ceramic_white", collide=False)
  f.collider(ux_ - 0.11, uy_ - 0.11, ux_ + 0.11, uy_ + 0.11, 0.5)
  f.fp("umbrella stand", ux_ - 0.11, uy_ - 0.11, ux_ + 0.11, uy_ + 0.11, 0.5)
  for ang_, c_ in ((0.1, "fabric_indigo"), (-0.12, "metal_dark")):
    b.box("f1_furn", (ux_ + 0.03 * math.sin(ang_ * 10), uy_, 0.62), (0.012, 0.012, 0.36), c_, collide=False,
          euler=(ang_, 0.0, 0.0))
  place(b, "potted_plant_04", sx0 + 0.19, sy1 - 0.2, 1.08, E, "f1", collide=False, label="genkan succulent")
  # corridor: runner of downlights is the scene light; small art at the corridor end
  art(XCE - TI, -0.6, 1.45, W_, "art_enso", 0.45, 0.6, frame="black")

  # ---------------------------------------------------------------------------------------
  # Main bedroom (x -4.5..-0.66, y -5.1..-2.4 + nook)
  # ---------------------------------------------------------------------------------------
  f.rug(-3.2, -4.53, -1.5, -3.1, "fabric_rug")
  f.bed(X0 + 0.06, -5.04, -2.5, -3.64, "w", duvet="fabric_duvet", name="main bed")
  nightstand(X0 + 0.02, -3.58, X0 + 0.44, -3.18, "main nightstand", lamp_at=True)
  art(X0, -4.34, 1.45, E, "art_fields", 0.6, 0.8)
  # low chest under the window
  f.solid("main chest", -2.25, Y0, -1.05, Y0 + 0.42, 0.62, "veneer_oak")
  f.panel_fronts("x", Y0 + 0.42, -2.25, -1.05, 0.06, 0.62, 3, "veneer_oak_pale", 1)
  place(b, "standing_picture_frame_01", -1.4, Y0 + 0.22, 0.62, N, "f1", collide=False, lint=False)

  # walk-in closet: hanging rails on the west wall, shelves on the north wall
  wx0, wx1, wy0, wy1 = X0, XBA - TI, YWB + TI, YBW - TI
  v((wx0, wy0, 1.7), (wx0 + 0.6, wy1, 1.72), "veneer_oak")  # shelf over the rail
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
    v((wx0 + 0.62, wy1 - 0.452, z), (wx1 - 0.02, wy1 - 0.44, z + 0.02), "veneer_oak")

  # ---------------------------------------------------------------------------------------
  # Toilet room, washroom, unit bath
  # ---------------------------------------------------------------------------------------
  tile_layer("y", XBA, YBW + TI, -0.44, -1)
  tile_layer("y", XBA, 0.16, YLD - TI, -1)
  v((X0, YBW + TI, 0.0), (X0 + 0.01, YLD - TI, H), "panel_bath")
  # toilet (tankless, wall at the west), small hand-wash counter on the north wall
  tx, ty = XBA + TI + 0.36, (YTB + YWT) / 2
  v((tx - 0.3, ty - 0.19, 0.0), (tx + 0.28, ty + 0.19, 0.4), "ceramic_white")
  v((tx - 0.28, ty - 0.2, 0.4), (tx + 0.3, ty + 0.2, 0.43), "ceramic_white")
  v((XBA + TI, ty - 0.22, 0.0), (XBA + TI + 0.14, ty + 0.22, 0.9), "cabinet_greige")
  f.collider(XBA + TI, ty - 0.22, tx + 0.3, ty + 0.22, 0.6)
  f.fp("toilet", XBA + TI, ty - 0.22, tx + 0.3, ty + 0.22, 0.9)
  f.solid("toilet counter", -1.75, YWT - TI - 0.25, -1.05, YWT - TI, 0.8, "cabinet_greige")
  v((-1.75, YWT - TI - 0.26, 0.8), (-1.05, YWT - TI, 0.83), "marble_top")
  v((-1.55, YWT - TI - 0.22, 0.83), (-1.25, YWT - TI - 0.04, 0.86), "ceramic_white")
  # washroom: vanity + mirror cabinet on the north wall, washing machine in the NW corner
  vx0, vx1, vy0, vy1 = -1.85, -0.95, YLD - TI - 0.52, YLD - TI
  f.solid("vanity", vx0, vy0, vx1, vy1, 0.8, "cabinet_white")
  f.panel_fronts("x", vy0, vx0, vx1, 0.08, 0.8, 2, "veneer_oak_pale", -1)
  v((vx0 - 0.01, vy0 - 0.01, 0.8), (vx1 + 0.01, vy1, 0.84), "marble_top")
  v((vx0 + 0.2, vy0 + 0.08, 0.84), (vx1 - 0.2, vy1 - 0.1, 0.85), "ceramic_white")
  v((vx0, vy1 - 0.16, 1.15), (vx1, vy1, 1.95), "cabinet_white")
  v((vx0 + 0.02, vy1 - 0.161, 1.18), (vx1 - 0.02, vy1 - 0.155, 1.92), "mirror_wash")
  v((vx0, vy1 - 0.2, 1.95), (vx1, vy1, 1.98), "light_strip")
  mx0, mx1, my0, my1 = XBA + TI + 0.02, XBA + TI + 0.66, YLD - TI - 0.64, YLD - TI
  v((mx0, my0, 0.0), (mx1, my1, 0.08), "ceramic_white")  # waterproof pan
  f.solid("washer", mx0 + 0.02, my0 + 0.02, mx1 - 0.02, my1 - 0.02, 0.9, "appliance_white")
  wcx = (mx0 + mx1) / 2
  b.geoms.append(f'    <geom name="f1_furn_washer_door" type="cylinder" pos="{wcx:.3f} {my0 + 0.012:.3f} 0.48" size="0.17 0.012" '
                 'euler="1.5708 0 0" material="metal_alu_dark" group="0" contype="0" conaffinity="0"/>')
  b.geoms.append(f'    <geom name="f1_furn_washer_glass" type="cylinder" pos="{wcx:.3f} {my0 + 0.005:.3f} 0.48" size="0.12 0.012" '
                 'euler="1.5708 0 0" material="metal_dark" group="0" contype="0" conaffinity="0"/>')
  v((mx0 + 0.04, my0 + 0.012, 0.8), (mx1 - 0.04, my0 + 0.02, 0.87), "metal_alu_dark")  # control strip
  # unit bath: tub on the west, wash place, frosted folding door folded at the jamb
  bx0, by0, by1 = X0 + 0.01, YBW + TI, YLD - TI
  v((bx0, by0, 0.0), (bx0 + 0.78, by1, 0.5), "ceramic_white")
  v((bx0 - 0.005, by0, 0.5), (bx0 + 0.785, by1, 0.55), "ceramic_white")  # rounded-look rim
  v((bx0 + 0.07, by0 + 0.07, 0.25), (bx0 + 0.71, by1 - 0.07, 0.52), "water")
  v((X0 + 0.01, by0, 0.0), (X0 + 0.012, by1, 2.2), "panel_bath_accent")  # accent panel behind the tub
  f.collider(bx0, by0, bx0 + 0.78, by1, 0.55)
  f.fp("bathtub", bx0, by0, bx0 + 0.78, by1, 0.55)
  v((XBA - TI - 0.25, by1 - 0.01, 0.9), (XBA - TI - 0.1, by1, 1.9), "metal_steel")  # shower rail
  v((XBA - TI - 0.12, -0.44, 0.0), (XBA - TI - 0.02, -0.3, 1.95), "glass_frosted_bath")

  # ---------------------------------------------------------------------------------------
  # Bedroom 2 (x 1.26..3.6 + nook, y -5.1..-1.9)
  # ---------------------------------------------------------------------------------------
  f.bed(XGE + TI + 0.04, Y0 + 0.06, XGE + TI + 1.01, -3.04, "s", duvet="fabric_duvet_blue", name="bed 2")
  nightstand(2.03, Y0 + 0.02, 2.43, Y0 + 0.42, "bed2 nightstand", lamp_at=True)
  art(XGE + TI, -4.3, 1.4, E, "art_fields_warm", 0.5, 0.66)
  # built-in closet on the east wall
  cx0, cx1, cy0, cy1 = X1 - 0.6, X1, Y0, -3.1
  f.solid("closet 2", cx0, cy0, cx1, cy1, H, "lacquer_white")
  f.panel_fronts("y", cx0, cy0, cy1, 0.0, H - 0.04, 4, "lacquer_white", -1, depth=0.02, gap=0.002)
  v((cx0 - 0.024, cy0, H - 0.04), (cx0, cy1, H), "veneer_oak_pale")  # oak fascia at the ceiling
  for k in range(4):  # slim vertical pulls at the meeting edges
    yk = cy0 + (cy1 - cy0) * k / 4 + (0.06 if k % 2 == 0 else (cy1 - cy0) / 4 - 0.075)
    v((cx0 - 0.045, yk, 0.85), (cx0 - 0.02, yk + 0.015, 1.35), "metal_steel")
  # desk on the kitchen wall (east end), chair, lamp
  f.table(2.45, YTB - TI - 0.5, X1 - 0.02, YTB - TI, h=0.72, name="desk", group="desk")
  f.chair(3.0, YTB - TI - 0.4, N, name="desk chair", group="desk")
  # slim desk lamp (primitives): round base, stem, cylindrical shade
  b.cyl("f1_furn", (3.3, YTB - TI - 0.15, 0.73), 0.07, 0.01, "metal_dark", collide=False)
  b.cyl("f1_furn", (3.3, YTB - TI - 0.15, 0.95), 0.008, 0.21, "metal_dark", collide=False)
  b.cyl("f1_furn", (3.3, YTB - TI - 0.15, 1.2), 0.09, 0.07, "shoji_lamp", collide=False)
  f.rug(2.05, -4.5, 2.85, -3.25, "fabric_rug_grey")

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
  v((bx0 + 0.03, ky0 + bd - 0.03, 0.0), (bx1, ky0 + bd + 0.003, 0.1), "wood_dark_leg")  # plinth, 3 mm proud (no coplanar face)
  f.panel_fronts("x", ky0 + bd, bx0, bx1, 0.1, 0.85, 4, "cabinet_greige", 1, depth=0.012, gap=0.003)
  v((bx0, ky0, 0.85), (bx1, ky0 + bd + 0.01, 0.88), "marble_top")
  v((2.55, ky0 + 0.1, 0.88), (3.2, ky0 + 0.58, 0.885), "metal_dark")  # IH hob
  v((bx0, ky0, 0.88), (bx1, ky0 + 0.012, 1.45), "tile_wall_kitchen")  # backsplash panel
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
  v((px0 - 0.01, py1, 0.0), (px1, py1 + 0.02, 0.85), "veneer_oak_pale")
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
  f.table(2.2, 3.75, 2.85, 4.55, h=0.36, top="veneer_oak", leg="wood_dark_leg", name="low table", leg_w=0.035, inset=0.04)
  place(b, "modern_wooden_cabinet", X1 - 0.2, 4.15, 0, W_, "f1", fit=("w", 1.8), label="tv board")
  tvx = X1 - 0.2
  v((tvx - 0.06, 4.0, 0.5), (tvx + 0.06, 4.3, 0.52), "metal_dark")
  v((tvx - 0.01, 4.12, 0.52), (tvx + 0.01, 4.18, 0.62), "metal_dark")
  v((tvx - 0.02, 3.54, 0.6), (tvx + 0.02, 4.76, 1.31), "metal_dark")
  v((tvx - 0.022, 3.56, 0.62), (tvx - 0.02, 4.74, 1.29), "light_tv")
  place(b, "standing_picture_frame_01", X1 - 0.2, 4.95, 0.5, W_, "f1", collide=False, lint=False)
  place(b, "modern_arm_chair_01", -1.2, 4.6, 0, E, "f1", label="reading chair")
  # floor lamp (washi drum shade) beside the reading chair
  FLX, FLY = -1.6, 3.92
  b.cyl("f1_furn", (FLX, FLY, 0.012), 0.12, 0.012, "metal_dark", collide=False)
  b.cyl("f1_furn", (FLX, FLY, 0.68), 0.011, 0.66, "metal_dark", collide=False)
  b.cyl("f1_furn", (FLX, FLY, 1.47), 0.17, 0.15, "shoji_lamp", collide=False)
  b.mat("shoji_lamp", "1 0.93 0.82 1")
  f.collider(FLX - 0.17, FLY - 0.17, FLX + 0.17, FLY + 0.17, 1.6)
  f.fp("floor lamp", FLX - 0.17, FLY - 0.17, FLX + 0.17, FLY + 0.17, 1.62)
  place(b, "potted_plant_02", 1.4, 2.92, 0, W_, "f1", fit=("h", 0.8), label="living plant")
  # low oak sideboard on the wall between the hallway door and the washitsu, clock above
  sbx0, sbx1, sby0, sby1 = XWA + 0.08, XCW - TI - 0.1, YLD + TI, YLD + TI + 0.4
  v((sbx0 + 0.04, sby0 + 0.04, 0.0), (sbx1 - 0.04, sby1 - 0.04, 0.08), "wood_dark_leg")
  v((sbx0, sby0, 0.08), (sbx1, sby1, 0.5), "veneer_oak")
  f.panel_fronts("x", sby1, sbx0, sbx1, 0.1, 0.48, 2, "veneer_oak_pale", 1, depth=0.012, gap=0.003)
  f.collider(sbx0, sby0, sbx1, sby1, 0.5)
  f.fp("sideboard", sbx0, sby0, sbx1, sby1, 0.5)
  place(b, "ceramic_vase_01", sbx0 + 0.22, sby0 + 0.2, 0.5, N, "f1", collide=False, lint=False, fit=("h", 0.26))
  for k, (m, th) in enumerate((("fabric_indigo", 0.03), ("fabric_clothes_b", 0.025), ("fabric_sage", 0.03))):
    z0_ = 0.5 + sum(t for _, t in (("", 0.03), ("", 0.025), ("", 0.03))[:k])
    v((sbx1 - 0.36 + 0.01 * k, sby0 + 0.08, z0_), (sbx1 - 0.1 - 0.01 * k, sby0 + 0.3, z0_ + th), m)  # books
  place(b, "wall_clock", (sbx0 + sbx1) / 2, YLD + TI + 0.025, 1.5, N, "f1", collide=False, lint=False, fit=("w", 0.3))
  # one large calm print over the dining table on the east wall
  art(X1, dy, 1.55, W_, "art_mountains", 1.1, 0.74)
  # sheer curtains stacked at both ends of the glass line, on a ceiling track
  v((XWA, 5.29, 2.45), (X1, 5.33, 2.49), "alu")
  for cx0_, cx1_ in ((XWA + 0.02, XWA + 0.36), (X1 - 0.36, X1 - 0.02)):
    n_ = 4
    for k in range(n_):
      a0_ = cx0_ + (cx1_ - cx0_) * k / n_
      off = 0.035 if k % 2 else 0.0
      v((a0_, 5.25 + off, 0.015), (a0_ + (cx1_ - cx0_) / n_ + 0.01, 5.29 + off, 2.45), "fabric_sheer")
    f.collider(cx0_, 5.24, cx1_, 5.34, 2.4)
    f.fp("curtain", cx0_, 5.24, cx1_, 5.34, 2.45)

  # ---------------------------------------------------------------------------------------
  # Washitsu (x -4.5..-1.8, y 0.9..5.4): tokonoma, oshiire, zataku + zabuton, shoji at the glass
  # ---------------------------------------------------------------------------------------
  # walls get juraku (clay) finish: west exterior wall inner layer
  v((X0, YLD + TI, 0.0), (X0 + 0.012, Y1, H), "paint_juraku")
  # tokonoma in the SW corner
  tk0, tk1, tky0, tky1 = X0 + 0.012, X0 + 1.2, YLD + TI, YLD + TI + 0.6
  v((tk0, tky0, 0.0), (tk1, tky1, 0.1), "wood_dark")  # toko-ita
  v((tk1 - 0.06, tky0, 0.0), (tk1, tky1 + 0.0, 1.95), "wood_dark")  # toko-bashira
  # otoshi-gake: stops at the post (overlapping the post's top shared its top/front faces: z-fighting)
  v((tk0, tky0, 1.85), (tk1 - 0.06, tky1, 1.95), "paint_juraku")
  v((tk0 + 0.3, tky0 + 0.004, 0.65), (tk0 + 0.82, tky0 + 0.012, 1.75), "shoji_scroll")  # kakejiku
  b.mat("shoji_scroll", "0.95 0.92 0.84 1")
  v((tk0 + 0.27, tky0 + 0.004, 0.62), (tk0 + 0.85, tky0 + 0.02, 0.65), "wood_dark")
  v((tk0 + 0.27, tky0 + 0.004, 1.75), (tk0 + 0.85, tky0 + 0.02, 1.78), "wood_dark")
  f.collider(tk0, tky0, tk1, tky1, 0.1)
  f.fp("tokonoma", tk0, tky0, tk1, tky1, 1.95)
  place(b, "ceramic_vase_01", tk0 + 0.58, tky0 + 0.3, 0.1, N, "f1", collide=False, lint=False, fit=("h", 0.32))
  # ikebana: a few thin branches and leaves rising from the vase
  for ang_, ln, lean in ((0.0, 0.42, 0.35), (2.1, 0.32, 0.5), (4.0, 0.26, 0.6)):
    cx_, cy_ = tk0 + 0.58, tky0 + 0.3
    b.box("f1_furn", (cx_ + 0.5 * ln * math.sin(lean) * math.cos(ang_), cy_ + 0.5 * ln * math.sin(lean) * math.sin(ang_),
                      0.4 + 0.5 * ln * math.cos(lean)), (0.004, 0.004, ln / 2), "wood_dark_leg", collide=False,
          euler=(-lean * math.sin(ang_), lean * math.cos(ang_), 0.0))
    b.box("f1_furn", (cx_ + ln * math.sin(lean) * math.cos(ang_), cy_ + ln * math.sin(lean) * math.sin(ang_),
                      0.4 + ln * math.cos(lean)), (0.035, 0.02, 0.004), "fabric_sage", collide=False, euler=(0.3, lean, ang_))
  # oshiire (closet) with fusuma doors along the south wall
  ox0, ox1, oy0, oy1 = X0 + 1.2, XWA - TI, YLD + TI, YLD + TI + 0.75
  f.solid("oshiire", ox0, oy0, ox1, oy1, 1.95, "paint_juraku")
  f.panel_fronts("x", oy1, ox0, ox1, 0.0, 1.9, 2, "fabric_fusuma", 1, depth=0.02, gap=0.004)
  v((ox0, oy1, 1.9), (ox1, oy1 + 0.03, 1.95), "wood_dark")
  hw_ = (ox1 - ox0) / 2
  for k in range(2):  # fuchi (thin dark lacquer frames) and small round hikite pulls
    p0_, p1_ = ox0 + k * hw_ + 0.004, ox0 + (k + 1) * hw_ - 0.004
    for a in (p0_, p1_ - 0.018):
      v((a, oy1 + 0.02, 0.0), (a + 0.018, oy1 + 0.028, 1.9), "wood_dark_leg")
    v((p0_, oy1 + 0.02, 0.0), (p1_, oy1 + 0.028, 0.03), "wood_dark_leg")
    v((p0_, oy1 + 0.02, 1.87), (p1_, oy1 + 0.028, 1.9), "wood_dark_leg")
    xm = p0_ + 0.1 if k == 1 else p1_ - 0.1
    b.geoms.append(f'    <geom name="f1_furn_hikite_{k}" type="cylinder" pos="{xm:.3f} {oy1 + 0.022:.3f} 0.85" size="0.028 0.004" '
                   'euler="1.5708 0 0" material="metal_dark" group="0" contype="0" conaffinity="0"/>')
  # zataku (low table) and four zabuton
  zx, zy = -3.15, 3.35
  f.table(zx - 0.6, zy - 0.38, zx + 0.6, zy + 0.38, h=0.34, top="wood_dark", leg="wood_dark", name="zataku", group="zataku",
          leg_w=0.06, inset=0.05)
  for px, py in ((zx - 0.3, zy - 0.66), (zx + 0.3, zy - 0.66), (zx - 0.3, zy + 0.66), (zx + 0.3, zy + 0.66)):
    v((px - 0.27, py - 0.25, 0.006), (px + 0.27, py + 0.25, 0.05), "fabric_zabuton")
    v((px - 0.25, py - 0.23, 0.05), (px + 0.25, py + 0.23, 0.075), "fabric_zabuton_top")
    v((px - 0.012, py - 0.012, 0.075), (px + 0.012, py + 0.012, 0.082), "wood_dark_leg")  # centre tuft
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
    v((p0 + 0.002, yy0 - 0.006, 0.02), (p1 - 0.002, yy0 + 0.006, 1.98), "shoji_paper")  # inset: no face shared with the stiles
    for a in (p0, p1 - 0.03):
      v((a, yy0 - 0.018, 0.0), (a + 0.03, yy0 + 0.018, 1.98), "veneer_oak")
    for z in (0.0, 0.3, 1.95):
      v((p0, yy0 - 0.018, z), (p1, yy0 + 0.018, z + 0.035), "veneer_oak")
    for k in range(1, 4):  # kumiko lattice (room side)
      a = p0 + (p1 - p0) * k / 4
      v((a - 0.008, yy0 - 0.016, 0.3), (a + 0.008, yy0 - 0.006, 1.95), "veneer_oak")
    for k in range(1, 6):
      z = 0.3 + (1.95 - 0.3) * k / 6
      v((p0, yy0 - 0.016, z - 0.008), (p1, yy0 - 0.006, z + 0.008), "veneer_oak")

  # ---------------------------------------------------------------------------------------
  # Balcony (y 5.6..7.4): glass railing, partition boards to the neighbours, AC units, plants
  # ---------------------------------------------------------------------------------------
  RY = YBAL1 - 0.08
  v((X0 - TE, RY - 0.05, 0.0), (X1 + TE, RY + 0.05, 0.12), "facade")  # upstand
  seg(b, "bal_rail", "x", X0 - TE, X1 + TE, RY - 0.01, RY + 0.01, 0.12, 1.05, "glass_rail", collide=False)
  v((X0 - TE, RY - 0.02, 1.05), (X1 + TE, RY + 0.02, 1.09), "metal_steel")  # slim steel top rail, frameless glass
  for px in (X0 - TE + 0.02, X1 + TE - 0.02):
    v((px - 0.02, RY - 0.02, 0.12), (px + 0.02, RY + 0.02, 1.05), "metal_steel")
  b.box_minmax("bal_railcol", (X0 - TE, RY - 0.06, 0.0), (X1 + TE, RY + 0.06, 1.2), "collider", group=1)
  _lint_wall("rail", (X0 - TE, RY - 0.06, 0), (X1 + TE, RY + 0.06, 1.2))
  for px in (X0 - TE, X1 + TE):  # partition boards (break through in an emergency)
    seg(b, "bal_partition", "y", YBAL0, RY - 0.05, px - 0.02, px + 0.02, 0.0, 2.2, "facade_board")
    v((px - 0.03, YBAL0, 2.2), (px + 0.03, RY - 0.05, 2.24), "alu")
  b.mat("facade_board", "0.86 0.86 0.84 1")
  place(b, "exterior_aircon_unit", -3.55, YBAL0 + 0.22, 0.006, N, "f1", fit=("w", 1.6), label="ac units")

  # ---------------------------------------------------------------------------------------
  # Outside (visual): neighbour units, our tower's lower floors, night skyline
  # ---------------------------------------------------------------------------------------
  g = dict(collide=False, group=2)
  # neighbour unit masses on both sides and the common corridor block, cut at our ceiling and kept
  # to a narrow 1.6 m band around the unit so the map view frames the apartment, not the slabs
  NBX0, NBX1 = X0 - TE - 1.6, X1 + TE + 1.6
  b.box_minmax("ext_nb", (NBX0, Y0 - TE, -0.3), (X0 - TE, Y1, H), "section_grey", **g)
  b.box_minmax("ext_nb", (X1 + TE, Y0 - TE, -0.3), (NBX1, Y1, H), "section_grey", **g)
  b.box_minmax("ext_nb", (NBX0, Y0 - TE - 1.6, -0.3), (NBX1, Y0 - TE, 0.0), "vinyl_corridor", **g)  # common corridor floor
  b.box_minmax("ext_nb", (NBX0, Y0 - TE - 1.8, -0.3), (NBX1, Y0 - TE - 1.6, 1.2), "facade", **g)  # corridor parapet
  # neighbours' glass lines + balconies at our level
  for x0_, x1_ in ((NBX0, X0 - TE), (X1 + TE, NBX1)):
    b.box_minmax("ext_nbglass", (x0_, Y1, 0.0), (x1_, YBAL0, 2.4), "light_win_dim", **g)
    b.box_minmax("ext_nbbal", (x0_, YBAL0, -0.3), (x1_, YBAL1, 0.006), "vinyl_balcony", **g)
    b.box_minmax("ext_nbbal", (x0_, RY - 0.01, 0.12), (x1_, RY + 0.01, 1.05), "glass_rail", **g)
    b.box_minmax("ext_nbbal", (x0_, RY - 0.02, 1.05), (x1_, RY + 0.02, 1.09), "metal_steel", **g)
    b.box_minmax("ext_nbbal", (x0_, RY - 0.05, 0.0), (x1_, RY + 0.05, 0.12), "facade", **g)
  # our tower below: facade and the balcony slabs of the floors below (3.1 m storeys)
  TX0, TX1 = NBX0, NBX1
  b.box_minmax("ext_tower", (TX0, Y0 - TE - 1.8, -96.0), (TX1, YBAL0, -0.3), "facade", **g)
  rng = random.Random(30)
  for k in range(1, 9):
    z = -3.1 * k
    b.box_minmax("ext_tower", (TX0, YBAL0, z - 0.3), (TX1, YBAL1, z), "facade", **g)
    b.box_minmax("ext_tower", (TX0, RY - 0.01, z + 0.12), (TX1, RY + 0.01, z + 1.05), "glass_rail", **g)
    b.box_minmax("ext_tower", (TX0, RY - 0.02, z + 1.05), (TX1, RY + 0.02, z + 1.09), "metal_steel", **g)
    ux = rng.uniform(TX0 + 0.5, TX1 - 4.5)  # a lit unit per floor
    uw = rng.uniform(2.5, 4.0)
    # the lit glass sits 4 mm proud of the tower face (a coplanar face z-fought into hatched stripes)
    b.box_minmax("ext_tower", (ux, YBAL0 - 0.02, z), (ux + uw, YBAL0 + 0.004, z + 2.4),
                 rng.choice(["light_win_warm", "light_win_dim"]), **g)
    for k2 in range(int(uw / 0.9) + 2):  # slim dark mullions in front of the glass
      mx = min(ux + k2 * uw / max(1, int(uw / 0.9) + 1), ux + uw - 0.045)
      b.box_minmax("ext_tower", (mx, YBAL0 + 0.004, z), (mx + 0.045, YBAL0 + 0.03, z + 2.4), "metal_alu_dark", **g)

  # night skyline: one generated glTF prop (window-grid emissive texture, far silhouette band,
  # Tokyo-Tower-style landmark, beacons, horizon glow); see tokyo_assets.build_skyline
  sky_info = tokyo_assets.build_skyline(props_dir / "city")
  b.props.append({"url": "props/city/skyline.gltf", "pos": [0.0, 0.0, 0.0], "yaw": 0.0, "scale": 1.0, "floor": "city"})

  # ---------------------------------------------------------------------------------------
  # Ceilings (roof_*: the scene's cutaway, hidden in the orbit/follow/map views, seen by the
  # robot's eye camera). One slab over the whole unit at 2.5 m, a lowered 2.3 m ceiling over the
  # wet core and the corridor (ducts), recessed downlights (light_*) in every room.
  # ---------------------------------------------------------------------------------------
  b.mat("finish_ceiling", "0.97 0.96 0.94 1")
  rc = dict(collide=False)
  b.box_minmax("roof_ceiling", (X0 - TE, Y0 - TE, H), (X1 + TE, YBAL0, H + 0.04), "finish_ceiling", **rc)
  HD = 2.3  # lowered ceiling (bulkhead) over the wet core and corridor
  b.box_minmax("roof_ceiling", (XBA + TI, YTB + TI, HD), (XCW - TI, YLD - TI, H), "finish_ceiling", **rc)  # toilet + washroom
  b.box_minmax("roof_ceiling", (X0, YBW + TI, 2.2), (XBA - TI, YLD - TI, H), "finish_ceiling", **rc)  # unit bath (2.2 m panel ceiling)
  b.box_minmax("roof_ceiling", (XCW + TI, Y0, HD), (XCE - TI, YLD - TI, H), "finish_ceiling", **rc)  # corridor + genkan
  b.box_minmax("roof_ceiling", (XCE + TI, YTB + TI, 2.35), (X1, 0.68, H), "finish_ceiling", **rc)  # kitchen soffit
  # the balcony soffit (the slab of the floor above)
  b.box_minmax("roof_soffit", (X0 - TE, YBAL0, H + 0.1), (X1 + TE, YBAL1, H + 0.35), "facade", **rc)
  dls = [  # (x, y, ceiling z)
    (0.0, -4.6, HD), (0.0, -3.2, HD), (0.0, -1.6, HD), (0.0, 0.0, HD),  # genkan + corridor
    (-2.6, -3.8, H), (-1.6, -2.15, H),  # main bedroom
    (-3.6, -1.65, H),  # WIC
    (-1.2, -1.2, HD), (-1.3, 0.2, HD), (-3.6, 0.0, 2.2),  # toilet, washroom, bath
    (2.25, -3.5, H), (1.1, -2.75, H),  # bedroom 2
    (1.4, -0.6, 2.35), (2.6, -0.6, 2.35),  # kitchen
    (0.0, 2.0, H), (0.0, 3.7, H), (1.9, 2.0, H), (2.6, 3.2, H), (2.6, 4.6, H), (1.0, 5.0, H),  # LD
  ]
  for x, y, z in dls:
    b.cyl("roof_downlight", (x, y, z - 0.004), 0.05, 0.004, "light_downlight", collide=False)
  b.mat("light_downlight", "1 0.95 0.86 1")
  # washitsu: a square wooden ceiling light with a washi diffuser (instead of downlights)
  b.box_minmax("roof_washitsu_light", (-3.45, 2.85, H - 0.1), (-2.85, 3.45, H), "wood_dark", **rc)
  b.box_minmax("roof_washitsu_light", (-3.42, 2.88, H - 0.12), (-2.88, 3.42, H - 0.1), "shoji_lamp", **rc)
  # sawobuchi-style wood ceiling strips (saobuchi) in the washitsu
  for k in range(1, 6):
    xx = X0 + (XWA - X0) * k / 6
    b.box_minmax("roof_washitsu_sao", (xx - 0.015, YLD + TI, H - 0.03), (xx + 0.015, Y1, H), "veneer_oak", **rc)
  # the dining pendant hangs from the ceiling: hide it with the ceiling in the cutaway views
  for p in b.props:
    if "modern_ceiling_lamp_01" in p["url"]:
      p["floor"] = "roof"

  # ---------------------------------------------------------------------------------------
  issues = lint_overlaps(props.footprints, WALLS)
  for msg in issues:
    print("  LINT", msg)
  props.copy()
  _strip_transmission(props_dir)
  tokyo_assets.retint_props(props_dir)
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
    "kitchen": (1.6, -0.65), "living_dining": (1.0, 2.6), "washitsu": (-3.0, 2.2), "balcony": (0.0, 6.45),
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
    # ceilings are roof_*: hidden in the orbit/follow/map views, shown in the robot's eye view
    "cutaway": {"prefix": "roof_", "floor": "roof", "showAboveZ": 50.0},
    "props": b.props,
    "decor": [],
    "sky": False,
    # night: no sun (no shadow pass), a dark navy sky over a magenta/sodium city glow, light haze
    # so the far towers still read, low cool ambient and warm 2700-3000 K lamps inside
    "sun": False,
    "exposure": 1.1,
    "ambient": 0.3,
    "skyGradient": [[90, "#03050c"], [40, "#070b1c"], [14, "#0f1330"], [4, "#1d1a3a"], [0, "#2a1f3a"],
                    [-6, "#2a1a26"], [-90, "#07070b"]],
    "fog": {"color": "#16142a", "near": 120, "far": 1300},
    # the real-scale city reaches ~780 m (Tokyo Tower at ~380 m in Shiba park, the glow ring at 780 m)
    "viewDistance": 1500,
    "lights": [
      {"type": "point", "pos": [1.2, 3.6, 2.35], "color": warm, "intensity": 4.5, "distance": 5.5},  # living downlights
      {"type": "spot", "pos": [dx, dy, 1.5], "target": [dx, dy, 0.7], "angle": 55, "penumbra": 0.7, "color": "#ffd29a", "intensity": 16, "distance": 4},
      {"type": "point", "pos": [FLX, FLY, 1.45], "color": "#ffc98a", "intensity": 2.2, "distance": 3.2},  # floor lamp
      {"type": "point", "pos": [2.2, -1.2, 1.4], "color": "#ffe0b8", "intensity": 2.5, "distance": 2.6},  # under-cabinet
      {"type": "point", "pos": [-3.15, 3.15, 2.25], "color": "#ffd4a0", "intensity": 3.5, "distance": 4.2},  # washitsu light
      {"type": "point", "pos": [X0 + 0.3, Y1 - 0.45, 0.45], "color": "#ffbf80", "intensity": 1.3, "distance": 2.2},  # andon
      {"type": "point", "pos": [-2.6, -3.9, 2.25], "color": warm, "intensity": 3.2, "distance": 4.2},  # main bedroom
      {"type": "point", "pos": [2.3, -3.6, 2.25], "color": warm, "intensity": 2.8, "distance": 3.6},  # bedroom 2
      {"type": "point", "pos": [0.0, -1.8, 2.2], "color": warm, "intensity": 1.8, "distance": 3.2},  # hallway
      {"type": "point", "pos": [-0.42, -4.65, 0.14], "color": "#ffc790", "intensity": 0.9, "distance": 1.3},  # genkan cabinet glow
      {"type": "point", "pos": [-1.3, 0.0, 2.2], "color": "#fff1e0", "intensity": 2.2, "distance": 2.4},  # washroom
    ],
  }
  write_atomic(out / "scene.json", json.dumps(scene, indent=1))
  size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
  ncol = sum(1 for gg in b.geoms if 'contype="0"' not in gg)
  print("  skyline", sky_info)
  print(f"{SID}: {len(b.geoms)} geoms ({ncol} colliding), {len(b.props)} props ({len(props.used_models)} models), "
        f"{size / 1e6:.1f} MB, {len(regions)} regions, {len(issues)} lint issues")


if __name__ == "__main__":
  build_tokyo_apartment()
