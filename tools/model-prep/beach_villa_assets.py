"""Assets for the beach_villa scene: procedural textures (sand, forest canopy, glazed kawara, a sign /
lantern / pattern atlas), the small household props drawn into the merged house-detail glTFs, the
terrain (sand cove, forested hill, rocks, black pines), the festival (lantern strings, yatai stalls,
torii and shrine, beach things) and the house shell (roofs + upper-floor facade seen from outside).

Everything is original procedural work (CC0); text on signs is generic Japanese words, no brands.
Coordinates are MuJoCo world (z up, metres); +y = inland, -y = sea.
"""

from __future__ import annotations

import math
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from beach_villa_gltf import (Mesh, canopy_texture, fbm_tile, hexc, jp_font, kawara_texture, material, mincho_font,
                              sand_texture, tile_noise, write_gltf)

PI = math.pi
F2 = 2.9  # upper floor level (mirrors beach_villa.F2)
S = -PI / 2

# =============================================================================================
# atlas (1024 x 1024): name -> pixel rect (x0, y0, x1, y1); glTF UV origin is top-left
# =============================================================================================
AW = AH = 1024
ATLAS = {
  "scroll": (0, 0, 128, 384),
  "shoji": (128, 0, 384, 256),
  "lantern_red": (384, 0, 512, 128),
  "lantern_white": (512, 0, 640, 128),
  "lantern_band": (640, 0, 768, 128),
  "kori": (768, 0, 896, 128),
  "uchiwa": (896, 0, 1024, 128),
  "noren_kitchen": (384, 128, 640, 256),
  "sign_takoyaki": (640, 128, 1024, 192),
  "sign_kakigori": (640, 192, 1024, 256),
  "sign_kingyo": (640, 256, 1024, 320),
  "sign_yakisoba": (640, 320, 1024, 384),
  "melon_flesh": (128, 256, 256, 384),
  "melon_rind": (256, 256, 384, 384),
  "umbrella": (384, 256, 512, 384),
  "mat": (512, 256, 640, 384),
  "books": (0, 384, 256, 512),
  "plaque": (256, 384, 384, 512),
  "saisen": (384, 384, 512, 512),
  "goldfish": (512, 384, 640, 512),
  "noren_yu": (0, 768, 256, 1024),
  "poster": (768, 384, 896, 576),
  "menu": (896, 384, 1024, 512),
  "screen": (0, 512, 128, 608),
  "boards": (128, 512, 384, 768),
  "ranma": (384, 512, 640, 576),
  "window_lit": (384, 576, 640, 768),
  "shimenawa": (640, 512, 768, 576),
  "bamboo": (896, 576, 1024, 704),
  "shoji_dim": (256, 768, 512, 1024),
}


def uvr(name: str, inset: float = 1.5) -> tuple[float, float, float, float]:
  x0, y0, x1, y1 = ATLAS[name]
  return ((x0 + inset) / AW, (y0 + inset) / AH, (x1 - inset) / AW, (y1 - inset) / AH)


def aquad(m: Mesh, ps, name: str, c=(255, 255, 255, 255), out=None, sub=None) -> None:
  """Quad (bottom-left, bottom-right, top-right, top-left as seen from the front) mapped onto an atlas
  cell. sub = (fu0, fv0, fu1, fv1) fraction of the cell (v from the top)."""
  u0, v0, u1, v1 = uvr(name)
  if sub:
    du, dv = u1 - u0, v1 - v0
    u0, v0, u1, v1 = u0 + du * sub[0], v0 + dv * sub[1], u0 + du * sub[2], v0 + dv * sub[3]
  m.quad(ps, c, [(u0, v1), (u1, v1), (u1, v0), (u0, v0)], out)


def abox(m: Mesh, lo, hi, name: str, c=(255, 255, 255, 255), faces="xXyYzZ") -> None:
  """Box with every face showing the whole atlas cell."""
  x0, y0, z0 = lo
  x1, y1, z1 = hi
  F = {
    "y": ([(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)], (0, -1, 0)),
    "Y": ([(x1, y1, z0), (x0, y1, z0), (x0, y1, z1), (x1, y1, z1)], (0, 1, 0)),
    "x": ([(x0, y1, z0), (x0, y0, z0), (x0, y0, z1), (x0, y1, z1)], (-1, 0, 0)),
    "X": ([(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)], (1, 0, 0)),
    "z": ([(x0, y1, z0), (x1, y1, z0), (x1, y0, z0), (x0, y0, z0)], (0, 0, -1)),
    "Z": ([(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)], (0, 0, 1)),
  }
  for f in faces:
    ps, out = F[f]
    aquad(m, ps, name, c, out)


def lathe(m: Mesh, ctr, prof, c, n=10, uvname: str | None = None, caps=True) -> None:
  """Surface of revolution about a vertical axis. prof: [(r, z), ...] bottom to top (z absolute).
  uvname: wrap that atlas cell around (u = angle, v = profile index)."""
  base = len(m.P)
  rows = len(prof)
  if uvname:
    u0, v0, u1, v1 = uvr(uvname)
  for j, (r, z) in enumerate(prof):
    for i in range(n + 1):
      a = 2 * PI * i / n
      if uvname:
        uv = (u0 + (u1 - u0) * i / n, v1 - (v1 - v0) * j / max(1, rows - 1))
      else:
        uv = (i / n, j / max(1, rows - 1))
      m.v((ctr[0] + r * math.cos(a), ctr[1] + r * math.sin(a), z), uv, c)
  for j in range(rows - 1):
    for i in range(n):
      a0 = base + j * (n + 1) + i
      b0 = a0 + n + 1
      m.I += [a0, a0 + 1, b0 + 1, a0, b0 + 1, b0]
  if caps:
    for j, up in ((rows - 1, True), (0, False)):
      r, z = prof[j]
      if r < 1e-4:
        continue
      cc = m.v((ctr[0], ctr[1], z), (0.5, 0.5) if not uvname else (u0, v0), c)
      ring = base + j * (n + 1)
      for i in range(n):
        a, b = ring + i, ring + i + 1
        m.I += [cc, a, b] if up else [cc, b, a]


def rot(px, py, yaw):
  c, s = math.cos(yaw), math.sin(yaw)
  return px * c - py * s, px * s + py * c


def zf(floor: str) -> float:
  return F2 if floor == "f2" else 0.0


def colname(floor: str) -> str:
  return "f2_prop" if floor == "f2" else "f1_prop"


def collider(b, floor, x0, y0, x1, y1, h, z=0.0) -> None:
  z0 = zf(floor) + z
  b.box_minmax(colname(floor), (x0, y0, z0), (x1, y1, z0 + h), "collider", group=1)


def save_jpg(img: Image.Image, path: Path, q: int = 86) -> None:
  img.convert("RGB").save(path, quality=q, optimize=True)


# =============================================================================================
# textures
# =============================================================================================

def build_textures(tex: Path) -> None:
  tex.mkdir(parents=True, exist_ok=True)
  sand_texture(tex / "sand.jpg", 512)
  canopy_texture(tex / "canopy.jpg", 256)
  kawara_texture(tex / "kawara.jpg", tex / "kawara_n.png", 256)
  _boards_texture(tex / "boards.jpg")
  atlas = _atlas()
  atlas.save(tex / "atlas.png", optimize=True)


def _boards_texture(path: Path, n: int = 256) -> None:
  """Vertical cedar boards (shitami-ita), 1.2 m tile = 8 boards, greyscale-warm, tinted per use."""
  x = np.arange(n)[None, :] / n
  y = np.arange(n)[:, None] / n
  per = 8
  u = (x * per) % 1.0
  idx = np.floor(x * per).astype(int)
  rng = np.random.default_rng(12)
  shade = rng.uniform(0.82, 1.08, per)[idx % per]
  grain = tile_noise(n, 64, 5)[:, :] * 0.5 + fbm_tile(n, 7) * 0.5
  streak = 0.5 + 0.5 * np.sin((x * 90 + grain * 6) * 2 * np.pi)
  gap = np.clip(1 - (np.minimum(u, 1 - u) / 0.035), 0, 1)
  v = (0.72 + 0.1 * (grain - 0.5) + 0.06 * streak) * shade
  v = v * (1 - 0.65 * gap)
  v = np.broadcast_to(v, (n, n))
  rgb = np.clip(np.stack([v * 1.0, v * 0.86, v * 0.7], -1), 0, 1)
  save_jpg(Image.fromarray((rgb * 255).astype(np.uint8)), path, 85)


def _txt(d: ImageDraw.ImageDraw, xy, s, font, fill, anchor="mm", stroke=0, stroke_fill=None, vertical=False, gap=0):
  if not vertical:
    d.text(xy, s, font=font, fill=fill, anchor=anchor, stroke_width=stroke, stroke_fill=stroke_fill)
    return
  x, y = xy
  h = font.size + gap
  y0 = y - h * (len(s) - 1) / 2
  for i, ch in enumerate(s):
    d.text((x, y0 + i * h), ch, font=font, fill=fill, anchor="mm", stroke_width=stroke, stroke_fill=stroke_fill)


def _glow_fill(img: Image.Image, rect, top, bot, spot=(0.5, 0.7), spot_gain=0.35, spot_r=0.45, scale=1.0) -> None:
  """Vertical colour gradient (top -> bot) times `scale`, plus a soft lamp hotspot at `spot` (cell fractions)."""
  x0, y0, x1, y1 = rect
  w, h = x1 - x0, y1 - y0
  yy, xx = np.mgrid[0:h, 0:w]
  t = (yy / max(1, h - 1))[..., None]
  col = np.asarray(top, float) * (1 - t) + np.asarray(bot, float) * t
  r2 = ((xx / w - spot[0]) ** 2 + ((yy / h - spot[1]) * 1.3) ** 2) / spot_r ** 2
  col = col * scale * (1.0 + spot_gain * np.exp(-r2 * 2.5))[..., None]
  img.paste(Image.fromarray(np.clip(col, 0, 255).astype(np.uint8)), (x0, y0))


def _atlas() -> Image.Image:
  img = Image.new("RGB", (AW, AH), (128, 128, 128))
  d = ImageDraw.Draw(img)
  rng = random.Random(4)

  def R(name):
    return ATLAS[name]

  # --- hanging scroll: ink mountains, moon and a vertical poem ----------------------------------
  x0, y0, x1, y1 = R("scroll")
  d.rectangle((x0, y0, x1, y1), fill=(92, 70, 48))
  d.rectangle((x0 + 10, y0 + 46, x1 - 10, y1 - 46), fill=(226, 214, 188))
  w = x1 - x0 - 20
  pts = [(x0 + 10, y0 + 250)]
  for i in range(13):
    pts.append((x0 + 10 + w * i / 12, y0 + 205 + 30 * math.sin(i * 1.3) + rng.uniform(-14, 14)))
  pts += [(x1 - 10, y0 + 320), (x0 + 10, y0 + 320)]
  d.polygon(pts, fill=(120, 118, 112))
  pts2 = [(x0 + 10, y0 + 300)] + [(x0 + 10 + w * i / 10, y0 + 262 + 18 * math.sin(i * 2.1 + 1)) for i in range(11)] + [(x1 - 10, y0 + 330), (x0 + 10, y0 + 330)]
  d.polygon(pts2, fill=(62, 60, 58))
  d.ellipse((x1 - 50, y0 + 70, x1 - 22, y0 + 98), fill=(196, 72, 52))
  _txt(d, (x0 + 34, y0 + 140), "夏の月", mincho_font(20), (30, 28, 26), vertical=True, gap=2)
  d.rectangle((x0 + 26, y0 + 192, x0 + 40, y0 + 206), fill=(170, 40, 30))
  d.rectangle((x0, y0, x1, y0 + 8), fill=(40, 30, 22))
  d.rectangle((x0, y1 - 8, x1, y1), fill=(40, 30, 22))

  # --- lit shoji (seen from outside at night): warm paper, kumiko lattice shadows ----------------
  # "shoji_dim" is the same screen in a room lit only by a low andon (two of the upper bays)
  for name, scale, spot, gain in (("shoji", 1.0, (0.5, 0.35), 0.18), ("shoji_dim", 0.5, (0.3, 0.78), 0.9)):
    x0, y0, x1, y1 = R(name)
    _glow_fill(img, (x0, y0, x1, y1), (248, 210, 150), (222, 170, 112), spot=spot, spot_gain=gain, scale=scale)
    for k in range(1, 4):
      xx = x0 + (x1 - x0) * k // 4
      d.rectangle((xx - 2, y0, xx + 2, y1), fill=(92, 62, 36))
    for k in range(1, 6):
      yy = y0 + (y1 - y0) * k // 6
      d.rectangle((x0, yy - 2, x1, yy + 2), fill=(92, 62, 36))
    d.rectangle((x0, y0, x1, y0 + 6), fill=(70, 46, 28))
    d.rectangle((x0, y1 - 40, x1, y1), fill=(84, 56, 32))  # koshi board
    d.rectangle((x0, y0, x0 + 6, y1), fill=(70, 46, 28))
    d.rectangle((x1 - 6, y0, x1, y1), fill=(70, 46, 28))

  # --- chochin lanterns (texture wraps once around; v = bottom..top) -------------------------------
  def lantern(name, base, ink, text, band=None):
    x0, y0, x1, y1 = R(name)
    d.rectangle((x0, y0, x1, y1), fill=base)
    for k in range(9):  # ribs
      yy = y0 + 8 + k * (y1 - y0 - 16) / 8
      d.line((x0, yy, x1, yy), fill=tuple(int(c * 0.78) for c in base), width=2)
    if band:
      d.rectangle((x0, y0, x1, y0 + 18), fill=band)
      d.rectangle((x0, y1 - 18, x1, y1), fill=band)
    if text:
      f = jp_font(44)
      _txt(d, (x0 + 32, (y0 + y1) / 2), text, f, ink)
      _txt(d, (x0 + 96, (y0 + y1) / 2), text, f, ink)

  lantern("lantern_red", (226, 52, 38), (30, 18, 14), "祭", band=(40, 22, 16))
  lantern("lantern_white", (250, 238, 214), (200, 36, 30), "祭", band=(200, 36, 30))
  lantern("lantern_band", (252, 226, 170), None, None, band=(214, 54, 40))

  # --- kakigori flag: red 氷 on white with blue waves ------------------------------------------------
  x0, y0, x1, y1 = R("kori")
  d.rectangle((x0, y0, x1, y1), fill=(250, 250, 246))
  for k in range(4):
    yy = y1 - 14 - k * 9
    for xx in range(x0, x1, 16):
      d.arc((xx, yy - 8, xx + 16, yy + 8), 180, 360, fill=(40, 96, 200), width=3)
  _txt(d, ((x0 + x1) / 2, y0 + 50), "氷", mincho_font(78), (214, 30, 30))

  # --- uchiwa face: goldfish and ripples ------------------------------------------------------------
  x0, y0, x1, y1 = R("uchiwa")
  d.rectangle((x0, y0, x1, y1), fill=(236, 246, 250))
  for r in (18, 34, 50):
    d.ellipse((x0 + 64 - r, y0 + 70 - r * 0.5, x0 + 64 + r, y0 + 70 + r * 0.5), outline=(120, 170, 220), width=2)
  for (fx, fy, s) in ((44, 50, 1.0), (82, 86, 0.8)):
    d.ellipse((x0 + fx - 14 * s, y0 + fy - 8 * s, x0 + fx + 14 * s, y0 + fy + 8 * s), fill=(232, 64, 40))
    d.polygon([(x0 + fx + 12 * s, y0 + fy), (x0 + fx + 28 * s, y0 + fy - 12 * s), (x0 + fx + 28 * s, y0 + fy + 12 * s)], fill=(240, 96, 60))
  d.rectangle((x0, y0, x1, y0 + 4), fill=(40, 40, 40))

  # --- noren: indigo with white seigaiha waves (kitchen), and the bath "ゆ" ---------------------------
  x0, y0, x1, y1 = R("noren_kitchen")
  d.rectangle((x0, y0, x1, y1), fill=(30, 42, 92))
  for row in range(7):
    for col in range(9):
      cx = x0 + col * 30 + (15 if row % 2 else 0)
      cy = y0 + 22 + row * 16
      for r in (13, 9, 5):
        d.arc((cx - r, cy - r, cx + r, cy + r), 180, 360, fill=(220, 228, 240), width=2)
  for k in (1, 2):  # slits between the panels
    xx = x0 + (x1 - x0) * k // 3
    d.rectangle((xx - 1, y0 + 26, xx + 1, y1), fill=(14, 18, 40))
  x0, y0, x1, y1 = R("noren_yu")
  d.rectangle((x0, y0, (x0 + x1) // 2, y1), fill=(34, 50, 110))
  d.rectangle(((x0 + x1) // 2, y0, x1, y1), fill=(190, 44, 46))
  _txt(d, ((x0 + x1) / 2, (y0 + y1) / 2 + 12), "ゆ", jp_font(168), (250, 248, 240))
  d.rectangle(((x0 + x1) // 2 - 1, y0 + 80, (x0 + x1) // 2 + 1, y1), fill=(20, 20, 30))

  # --- yatai signs (long red/white boards with black or red lettering) -------------------------------
  def sign(name, text, bg, fg, deco=None):
    x0, y0, x1, y1 = R(name)
    d.rectangle((x0, y0, x1, y1), fill=bg)
    d.rectangle((x0, y0, x1, y0 + 5), fill=(40, 26, 18))
    d.rectangle((x0, y1 - 5, x1, y1), fill=(40, 26, 18))
    _txt(d, ((x0 + x1) / 2, (y0 + y1) / 2 + 2), text, jp_font(42), fg, stroke=2, stroke_fill=(255, 255, 255) if bg != (250, 246, 236) else (250, 246, 236))
    if deco:
      for xx in (x0 + 26, x1 - 26):
        d.ellipse((xx - 12, (y0 + y1) / 2 - 12, xx + 12, (y0 + y1) / 2 + 12), fill=deco)

  sign("sign_takoyaki", "たこ焼き", (214, 40, 34), (255, 240, 210), deco=(250, 200, 60))
  sign("sign_kakigori", "かき氷", (250, 246, 236), (34, 80, 200), deco=(214, 40, 34))
  sign("sign_kingyo", "金魚すくい", (250, 246, 236), (214, 40, 34), deco=(250, 140, 40))
  sign("sign_yakisoba", "やきそば", (240, 180, 40), (120, 30, 20), deco=(214, 40, 34))

  # --- watermelon -------------------------------------------------------------------------------------
  x0, y0, x1, y1 = R("melon_flesh")
  d.rectangle((x0, y0, x1, y1), fill=(232, 60, 64))
  d.rectangle((x0, y1 - 26, x1, y1 - 14), fill=(236, 246, 214))
  d.rectangle((x0, y1 - 14, x1, y1), fill=(40, 110, 50))
  for _ in range(26):
    sx, sy = rng.uniform(x0 + 8, x1 - 8), rng.uniform(y0 + 10, y1 - 40)
    d.ellipse((sx - 2, sy - 3.5, sx + 2, sy + 3.5), fill=(26, 20, 18))
  x0, y0, x1, y1 = R("melon_rind")
  d.rectangle((x0, y0, x1, y1), fill=(60, 138, 60))
  for k in range(8):
    xx = x0 + k * 16
    pts = [(xx + 6 + 4 * math.sin(yy * 0.12 + k), y0 + yy) for yy in range(0, 129, 8)]
    d.line(pts, fill=(22, 62, 28), width=6)

  # --- beach umbrella panels (alternate red / white), mat stripes ------------------------------------
  x0, y0, x1, y1 = R("umbrella")
  d.rectangle((x0, y0, (x0 + x1) // 2, y1), fill=(222, 50, 46))
  d.rectangle(((x0 + x1) // 2, y0, x1, y1), fill=(248, 244, 232))
  x0, y0, x1, y1 = R("mat")
  for k in range(8):
    d.rectangle((x0 + k * 16, y0, x0 + k * 16 + 16, y1), fill=(40, 110, 200) if k % 2 else (246, 244, 236))

  # --- books (spines), shrine plaque, offering box, goldfish tub -------------------------------------
  x0, y0, x1, y1 = R("books")
  xx = x0
  cols = [(150, 40, 40), (40, 70, 130), (200, 170, 90), (60, 110, 70), (230, 226, 214), (110, 60, 120), (30, 30, 34)]
  while xx < x1:
    wd = rng.randint(10, 22)
    c = rng.choice(cols)
    d.rectangle((xx, y0, xx + wd, y1), fill=c)
    d.rectangle((xx + 2, y0 + 14, xx + wd - 2, y0 + 18), fill=(220, 190, 90))
    xx += wd
  x0, y0, x1, y1 = R("plaque")
  d.rectangle((x0, y0, x1, y1), fill=(30, 24, 22))
  d.rectangle((x0 + 8, y0 + 8, x1 - 8, y1 - 8), outline=(200, 160, 70), width=4)
  _txt(d, ((x0 + x1) / 2, (y0 + y1) / 2), "浜宮", mincho_font(44), (226, 186, 90), vertical=True, gap=4)
  x0, y0, x1, y1 = R("saisen")
  d.rectangle((x0, y0, x1, y1), fill=(120, 76, 40))
  for k in range(7):
    d.rectangle((x0, y0 + 10 + k * 8, x1, y0 + 13 + k * 8), fill=(60, 36, 20))
  _txt(d, ((x0 + x1) / 2, y0 + 100), "奉納", mincho_font(30), (236, 220, 180))
  x0, y0, x1, y1 = R("goldfish")
  d.rectangle((x0, y0, x1, y1), fill=(70, 150, 190))
  for _ in range(14):
    fx, fy = rng.uniform(x0 + 12, x1 - 12), rng.uniform(y0 + 12, y1 - 12)
    a = rng.uniform(0, 6.28)
    d.ellipse((fx - 7, fy - 4, fx + 7, fy + 4), fill=(240, 80, 30) if rng.random() < 0.8 else (30, 30, 30))
    d.polygon([(fx - 6 * math.cos(a), fy), (fx - 13, fy - 5), (fx - 13, fy + 5)], fill=(250, 120, 60))

  # --- festival poster (genkan): fireworks over the sea --------------------------------------------
  x0, y0, x1, y1 = R("poster")
  for yy in range(y0, y1):
    t = (yy - y0) / (y1 - y0)
    d.line((x0, yy, x1, yy), fill=(int(10 + 30 * t), int(16 + 40 * t), int(52 + 60 * t)))
  for (cx, cy, r, c) in ((x0 + 40, y0 + 60, 30, (255, 90, 80)), (x0 + 92, y0 + 44, 22, (255, 220, 90)), (x0 + 70, y0 + 100, 18, (120, 220, 255))):
    for k in range(18):
      a = 2 * PI * k / 18
      d.line((cx + math.cos(a) * r * 0.3, cy + math.sin(a) * r * 0.3, cx + math.cos(a) * r, cy + math.sin(a) * r), fill=c, width=2)
  d.rectangle((x0, y1 - 40, x1, y1), fill=(20, 40, 80))
  _txt(d, ((x0 + x1) / 2, y0 + 150), "花火大会", jp_font(26), (255, 246, 220))
  _txt(d, ((x0 + x1) / 2, y1 - 20), "八月十五日", jp_font(18), (255, 230, 160))

  # --- stall menu board -----------------------------------------------------------------------------
  x0, y0, x1, y1 = R("menu")
  d.rectangle((x0, y0, x1, y1), fill=(246, 238, 216))
  d.rectangle((x0, y0, x1, y1), outline=(60, 40, 26), width=5)
  for i, s in enumerate(("いちご", "メロン", "ブルーハワイ", "レモン")):
    d.ellipse((x0 + 10, y0 + 16 + i * 26, x0 + 24, y0 + 30 + i * 26), fill=[(226, 40, 50), (90, 200, 80), (40, 130, 230), (240, 220, 60)][i])
    d.text((x0 + 30, y0 + 23 + i * 26), s, font=jp_font(14), fill=(40, 30, 24), anchor="lm")

  # --- old TV screen glow (soft blue scene) ----------------------------------------------------------
  x0, y0, x1, y1 = R("screen")
  for yy in range(y0, y1):
    t = (yy - y0) / (y1 - y0)
    d.line((x0, yy, x1, yy), fill=(int(60 + 60 * t), int(110 + 50 * t), int(170 - 20 * t)))

  # --- wooden facade boards with battens (shell, upper floor) ----------------------------------------
  x0, y0, x1, y1 = R("boards")
  for xx in range(x0, x1):
    k = (xx - x0) % 32
    base = 128 + int(14 * math.sin((xx - x0) * 0.9)) + rng.randint(-4, 4)
    for yy in range(y0, y1, 4):
      g = base + rng.randint(-6, 6)
      d.line((xx, yy, xx, yy + 3), fill=(g, int(g * 0.78), int(g * 0.58)))
    if k < 2:
      d.line((xx, y0, xx, y1), fill=(54, 36, 24))
  for k in range(0, 256, 64):
    d.rectangle((x0 + k + 28, y0, x0 + k + 36, y1), fill=(74, 50, 32))

  # --- ranma (transom lattice, lit) -----------------------------------------------------------------
  x0, y0, x1, y1 = R("ranma")
  d.rectangle((x0, y0, x1, y1), fill=(255, 206, 140))
  for xx in range(x0, x1, 12):
    d.rectangle((xx, y0, xx + 3, y1), fill=(80, 52, 30))
  d.rectangle((x0, y0, x1, y0 + 6), fill=(70, 46, 28))
  d.rectangle((x0, y1 - 6, x1, y1), fill=(70, 46, 28))

  # --- lit glazed window: glass reflection over a warm room, half-drawn shoji -------------------------
  x0, y0, x1, y1 = R("window_lit")
  _glow_fill(img, (x0, y0, x1, y1), (236, 176, 104), (150, 96, 56), spot=(0.32, 0.28), spot_gain=0.55, spot_r=0.5)
  half = (x0 + x1) // 2
  for k in range(1, 3):
    xx = half + (x1 - half) * k // 3
    d.rectangle((xx - 2, y0, xx + 2, y1), fill=(100, 66, 40))
  for k in range(1, 5):
    yy = y0 + (y1 - y0) * k // 5
    d.rectangle((half, yy - 2, x1, yy + 2), fill=(100, 66, 40))
  d.polygon([(x0 + 10, y1 - 40), (x0 + 60, y0 + 70), (x0 + 74, y0 + 70), (x0 + 24, y1 - 40)], fill=(255, 226, 170))
  for xx in (x0, half - 3, x1 - 7):
    d.rectangle((xx, y0, xx + 7, y1), fill=(60, 40, 26))
  d.rectangle((x0, y0, x1, y0 + 7), fill=(60, 40, 26))
  d.rectangle((x0, y1 - 7, x1, y1), fill=(60, 40, 26))

  # --- shimenawa (twisted straw rope) ---------------------------------------------------------------
  x0, y0, x1, y1 = R("shimenawa")
  d.rectangle((x0, y0, x1, y1), fill=(210, 190, 130))
  for xx in range(x0 - 64, x1, 14):
    d.line((xx, y1, xx + 40, y0), fill=(150, 130, 80), width=5)

  # --- bamboo ------------------------------------------------------------------------------------------
  x0, y0, x1, y1 = R("bamboo")
  d.rectangle((x0, y0, x1, y1), fill=(170, 176, 96))
  for yy in range(y0 + 20, y1, 42):
    d.rectangle((x0, yy, x1, yy + 4), fill=(120, 120, 60))

  return img


# =============================================================================================
# local builder: author a prop around its own origin, then drop it into a Vis with (x, y, z, yaw)
# =============================================================================================

class Loc:
  def __init__(self):
    self.m: dict[str, Mesh] = {}

  def __getitem__(self, key: str) -> Mesh:
    if key not in self.m:
      self.m[key] = Mesh()
    return self.m[key]

  def box(self, lo, hi, key, c="#ffffff", tile=None, faces="xXyYzZ"):
    self[key].box(lo, hi, hexc(c), tile, faces)

  def commit(self, vis, x, y, z, yaw=0.0):
    cy, sy = math.cos(yaw), math.sin(yaw)
    for key, src in self.m.items():
      dst = vis.mesh(key)
      base = len(dst.P)
      has_n = len(src.N) == len(src.P)
      for i, p in enumerate(src.P):
        px, py, pz = p
        n = None
        if has_n:
          nx, ny, nz = src.N[i]
          n = (nx * cy - ny * sy, nx * sy + ny * cy, nz)
        dst.v((x + px * cy - py * sy, y + px * sy + py * cy, z + pz), src.U[i], src.C[i], n)
      dst.I += [base + k for k in src.I]


def disc(m: Mesh, ctr, r, z, c, n=16, uvname=None, up=True):
  """Horizontal disc (fan), optionally mapped onto an atlas cell (planar)."""
  if uvname:
    u0, v0, u1, v1 = uvr(uvname)
  def uv(px, py):
    if not uvname:
      return (0.5, 0.5)
    return (u0 + (u1 - u0) * (0.5 + px / (2 * r)), v0 + (v1 - v0) * (0.5 - py / (2 * r)))
  cc = m.v((ctr[0], ctr[1], z), uv(0, 0), c)
  ring = []
  for i in range(n):
    a = 2 * PI * i / n
    px, py = r * math.cos(a), r * math.sin(a)
    ring.append(m.v((ctr[0] + px, ctr[1] + py, z), uv(px, py), c))
  for i in range(n):
    a, b = ring[i], ring[(i + 1) % n]
    m.I += [cc, a, b] if up else [cc, b, a]


# =============================================================================================
# small props (house details)
# =============================================================================================

def scroll(vis, x, y, z, w=0.55, h=1.45, face=S):
  """Kakejiku on the tokonoma back wall (wall plane at y, scroll faces -y). z: alcove floor + gap."""
  zb = z + 0.3
  L = Loc()
  aquad(L["atlas"], [(-w / 2, -0.004, zb), (w / 2, -0.004, zb), (w / 2, -0.004, zb + h), (-w / 2, -0.004, zb + h)], "scroll", out=(0, -1, 0))
  L.box((-w / 2 - 0.035, -0.03, zb - 0.03), (w / 2 + 0.035, -0.004, zb + 0.005), "lacquer")  # jiku roller
  L.box((-w / 2 - 0.01, -0.02, zb + h - 0.01), (w / 2 + 0.01, -0.004, zb + h + 0.012), "timber")
  L.box((-0.004, -0.008, zb + h + 0.012), (0.004, -0.004, zb + h + 0.3), "black")
  L.commit(vis, x, y, 0.0)


def ikebana(vis, x, y, z):
  L = Loc()
  lathe(L["vc"], (0, 0), [(0.09, 0.0), (0.11, 0.04), (0.09, 0.1), (0.05, 0.16), (0.06, 0.2)], hexc("#2c3e3a"), n=10)
  L.box((-0.16, -0.12, 0.0), (0.16, 0.12, 0.012), "lacquer")
  m = L["vc"]
  rr = random.Random(12)
  # three curving branches (shin, soe, hikae) with small slender leaves, plus sprays of tiny blossoms
  for (ex, ey, ez, bend) in ((0.06, 0.02, 0.74, 0.1), (-0.22, 0.02, 0.5, -0.06), (0.24, -0.04, 0.36, 0.05)):
    pts = []
    for k in range(5):
      t = k / 4
      pts.append((ex * t + bend * math.sin(PI * t), ey * t, 0.18 + (ez - 0.18) * t))
    for p0, p1 in zip(pts, pts[1:]):
      m.beam(p0, p1, 0.005, hexc("#5b4632"))
    for k in range(1, 5):
      px, py, pz = pts[k]
      for side in (-1, 1):
        lx = px + side * 0.035
        m.blob((lx, py + rr.uniform(-0.01, 0.01), pz - 0.01), (0.032, 0.011, 0.007), hexc("#4c6b3a" if side > 0 else "#5d7c40"),
               rr, sub=0, jitter=0.1)
  for (cx, cy, cz, c) in ((0.08, -0.02, 0.48, "#f2eef4"), (-0.07, 0.03, 0.37, "#d2577a"), (0.13, 0.02, 0.31, "#d2577a"),
                          (0.02, 0.0, 0.42, "#f2eef4")):
    m.beam((0, 0, 0.18), (cx, cy, cz), 0.003, hexc("#4a6a30"))
    for k in range(5):
      a = 2 * PI * k / 5
      m.blob((cx + 0.018 * math.cos(a), cy + 0.018 * math.sin(a), cz + rr.uniform(-0.01, 0.01)), (0.011, 0.011, 0.008), hexc(c), rr,
             sub=0, jitter=0.1)
  L.commit(vis, x, y, z)


def tea_set(vis, x, y, z):
  L = Loc()
  L.box((-0.2, -0.13, 0.0), (0.2, 0.13, 0.014), "lacquer")
  lathe(L["vc"], (0.0, 0.0), [(0.0, 0.014), (0.055, 0.016), (0.07, 0.05), (0.06, 0.1), (0.035, 0.11), (0.0, 0.112)], hexc("#3b3a36"), n=12)
  L["vc"].beam((0.07, 0.0, 0.07), (0.12, 0.0, 0.1), 0.008, hexc("#3b3a36"))  # spout
  L.box((-0.012, -0.075, 0.105), (0.012, 0.075, 0.12), "kumiko")  # bamboo handle
  for (cx, cy) in ((-0.14, -0.07), (-0.14, 0.07), (0.14, -0.07), (0.14, 0.07)):
    lathe(L["vc"], (cx, cy), [(0.0, 0.014), (0.022, 0.015), (0.03, 0.065), (0.0, 0.062)], hexc("#e8e2d2"), n=10, caps=False)
    disc(L["vc"], (cx, cy), 0.026, 0.055, hexc("#7a9a3a"), n=10)
  L.commit(vis, x, y, z)


def _wedge(L, cx, cy, z, yaw, r=0.11, t=0.035):
  """Watermelon wedge: half disc standing on its rind, flesh faces mapped to the atlas."""
  m = L["atlas"]
  n = 8
  pts = [(r * math.cos(PI * i / n), r * math.sin(PI * i / n)) for i in range(n + 1)]
  c, s = math.cos(yaw), math.sin(yaw)
  def P(u, h, side):
    return (cx + u * c - side * s, cy + u * s + side * c, z + h)
  u0, v0, u1, v1 = uvr("melon_flesh")
  for side, sgn in ((-t / 2, -1), (t / 2, 1)):
    ctr = m.v(P(0, 0, side), ((u0 + u1) / 2, v1), (255, 255, 255, 255))
    ring = [m.v(P(px, py, side), ((u0 + u1) / 2 + (u1 - u0) / 2 * px / r, v0 + (v1 - v0) * (1 - py / r) * 0.8), (255, 255, 255, 255)) for px, py in pts]
    for i in range(n):
      a, b = ring[i], ring[i + 1]
      m.I += [ctr, a, b] if sgn > 0 else [ctr, b, a]
  ru0, rv0, ru1, rv1 = uvr("melon_rind")
  for i in range(n):
    (ax, ay), (bx, by) = pts[i], pts[i + 1]
    m.quad([P(ax, ay, -t / 2), P(bx, by, -t / 2), P(bx, by, t / 2), P(ax, ay, t / 2)], (255, 255, 255, 255),
           [(ru0, rv1), (ru1, rv1), (ru1, rv0), (ru0, rv0)], out=(ax * c, ax * s, ay))


def watermelon_plate(vis, x, y, z):
  L = Loc()
  lathe(L["vc"], (0, 0), [(0.0, 0.0), (0.12, 0.002), (0.17, 0.018), (0.16, 0.022), (0.0, 0.01)], hexc("#f1eee6"), n=16, caps=False)
  for i, yaw in enumerate((0.3, 0.9, 1.6, 2.3)):
    _wedge(L, 0.06 * math.cos(yaw * 2), 0.05 * math.sin(yaw * 2), 0.012, yaw, r=0.09)
  L.commit(vis, x, y, z)


def uchiwa(vis, x, y, z, yaw=0.0):
  L = Loc()
  disc(L["atlas"], (0.0, 0.0), 0.13, 0.006, (255, 255, 255, 255), n=16, uvname="uchiwa")
  disc(L["vc"], (0.0, 0.0), 0.13, 0.004, hexc("#e8e4da"), n=16, up=False)
  L.box((0.12, -0.009, 0.0), (0.3, 0.009, 0.012), "kumiko")
  L.commit(vis, x, y, z, yaw)


def barley_tea(vis, x, y, z):
  """Mugicha jug and two glasses."""
  L = Loc()
  lathe(L["vc"], (0, 0), [(0.0, 0.0), (0.06, 0.0), (0.065, 0.2), (0.05, 0.24), (0.0, 0.24)], hexc("#8a5226"), n=12)
  L.box((0.05, -0.012, 0.06), (0.09, 0.012, 0.2), "vc", c="#d8d4cc")
  for (cx, cy) in ((0.17, 0.08), (-0.16, -0.1)):
    lathe(L["vc"], (cx, cy), [(0.0, 0.0), (0.03, 0.0), (0.034, 0.1), (0.0, 0.1)], hexc("#9a6230"), n=10)
  L.commit(vis, x, y, z)


def senpuki(b, vis, floor, x, y, yaw=0.0):
  """Stand fan (retro pale blue) aimed at the room."""
  z0 = zf(floor)
  L = Loc()
  m = L["vc"]
  col = hexc("#bcd8e0")
  lathe(m, (0, 0), [(0.17, 0.0), (0.18, 0.03), (0.12, 0.06), (0.03, 0.07)], col, n=14)
  m.cyl((0, 0), 0.016, 0.06, 0.82, hexc("#d8dcde"), n=8)
  m.blob((0.0, 0.03, 0.88), (0.07, 0.09, 0.07), col, random.Random(2), sub=1, jitter=0.02)
  # guard (a flat ring of wires) and the blades
  for r in (0.08, 0.15, 0.2):
    for i in range(12):
      a0, a1 = 2 * PI * i / 12, 2 * PI * (i + 1) / 12
      m.beam((r * math.cos(a0), -0.09, 0.88 + r * math.sin(a0)), (r * math.cos(a1), -0.09, 0.88 + r * math.sin(a1)), 0.004, hexc("#e8ecee"))
  for i in range(12):
    a = 2 * PI * i / 12
    m.beam((0.03 * math.cos(a), -0.1, 0.88 + 0.03 * math.sin(a)), (0.2 * math.cos(a), -0.09, 0.88 + 0.2 * math.sin(a)), 0.003, hexc("#e8ecee"))
  for i in range(3):
    a = 2 * PI * i / 3 + 0.4
    m.obox((0.1 * math.cos(a), -0.07, 0.88 + 0.1 * math.sin(a)), (0.075, 0.004, 0.045), 0.0, hexc("#9cc4d4"))
  L.box((-0.03, -0.1, 0.85), (0.03, -0.06, 0.91), "vc", c="#f0f0f0")
  L.commit(vis, x, y, z0, yaw)
  collider(b, floor, x - 0.2, y - 0.2, x + 0.2, y + 0.2, 1.1)


def katori_buta(vis, x, y, z):
  """Mosquito-coil pig (terracotta) with a thin smoke-less coil inside."""
  L = Loc()
  m = L["vc"]
  m.blob((0, 0, 0.075), (0.1, 0.075, 0.07), hexc("#b4643a"), random.Random(7), sub=2, jitter=0.0)
  m.blob((0.095, 0.0, 0.075), (0.012, 0.048, 0.048), hexc("#2a160e"), random.Random(6), sub=1, jitter=0.0)
  for (dx, dy) in ((0.05, 0.04), (0.05, -0.04), (-0.05, 0.04), (-0.05, -0.04)):
    m.cyl((dx, dy, 0.0), 0.014, 0.0, 0.025, hexc("#9a5030"), n=6)
  m.blob((0.03, 0.05, 0.14), (0.02, 0.012, 0.025), hexc("#b4643a"), random.Random(8), sub=0, jitter=0.0)
  m.blob((0.03, -0.05, 0.14), (0.02, 0.012, 0.025), hexc("#b4643a"), random.Random(9), sub=0, jitter=0.0)
  L.commit(vis, x, y, z)


def oke(vis, x, y, z, r=0.15):
  """Wooden bath bucket (hinoki) with two dark bands."""
  L = Loc()
  h = r * 0.95
  lathe(L["kumiko"], (0, 0), [(0.0, 0.0), (r * 0.9, 0.0), (r, h), (r * 0.92, h), (r * 0.82, 0.02), (0.0, 0.02)], hexc("#ffffff"), n=14, caps=False)
  for zz in (h * 0.2, h * 0.75):
    L["black"].cyl((0, 0), r * 0.93 + (r * 0.07) * zz / h + 0.003, zz, zz + 0.012, hexc("#444444"), n=14, caps=False)
  L.commit(vis, x, y, z)


def kitchen_bits(vis, kx0, ky1):
  """Pots and kettle on the gas stove, rice cooker, cutting board with vegetables, dish rack."""
  z = 0.86
  yb = ky1 - 0.32
  L = Loc()
  m = L["vc"]
  lathe(m, (-0.75, yb), [(0.0, 0.015), (0.11, 0.015), (0.115, 0.13), (0.0, 0.13)], hexc("#7a7c80"), n=14)  # pot
  m.beam((-0.865, yb, 0.11), (-0.98, yb, 0.11), 0.008, hexc("#2a2a2a"))
  lathe(m, (-0.42, yb), [(0.0, 0.015), (0.09, 0.015), (0.095, 0.09), (0.06, 0.12), (0.015, 0.13), (0.0, 0.135)], hexc("#c9b26a"), n=12)  # kettle
  m.beam((-0.33, yb, 0.08), (-0.27, yb, 0.12), 0.01, hexc("#c9b26a"))
  # rice cooker (cream) at the west end
  lathe(m, (kx0 + 0.3, ky1 - 0.3), [(0.0, 0.0), (0.14, 0.0), (0.15, 0.17), (0.12, 0.22), (0.0, 0.23)], hexc("#efe8d8"), n=14)
  L.box((kx0 + 0.25, ky1 - 0.46, 0.08), (kx0 + 0.35, ky1 - 0.44, 0.13), "vc", c="#d06040")
  # cutting board with a daikon and tomatoes, knife
  L.box((1.1, ky1 - 0.45, 0.0), (1.55, ky1 - 0.2, 0.02), "kumiko")
  m.obox((1.3, ky1 - 0.32, 0.05), (0.15, 0.03, 0.03), 0.2, hexc("#f2efe6"))
  for (dx, dy) in ((1.45, ky1 - 0.38), (1.5, ky1 - 0.3)):
    m.blob((dx, dy, 0.05), (0.03, 0.03, 0.028), hexc("#d03a2a"), random.Random(int(dx * 100)), sub=1, jitter=0.05)
  L.box((1.12, ky1 - 0.24, 0.02), (1.32, ky1 - 0.22, 0.025), "black")
  # dish rack by the sink
  L.box((-0.05, ky1 - 0.5, 0.0), (0.0, ky1 - 0.15, 0.12), "vc", c="#d8d8d8")
  for k in range(4):
    lathe(m, (1.85 + k * 0.0, ky1 - 0.32), [(0.0, 0.0 + k * 0.022), (0.1, 0.004 + k * 0.022), (0.12, 0.02 + k * 0.022), (0.0, 0.012 + k * 0.022)], hexc("#f4f2ec"), n=12, caps=False)
  # bottles: soy sauce, oil
  for (bx, c) in ((2.2, "#2a1410"), (2.3, "#d8b84a"), (2.4, "#f0f0f0")):
    lathe(m, (bx, ky1 - 0.12), [(0.0, 0.0), (0.03, 0.0), (0.03, 0.16), (0.012, 0.21), (0.012, 0.24), (0.0, 0.24)], hexc(c), n=8)
  # hanging utensils on the backsplash rail
  L.box((-1.2, ky1 - 0.03, 0.62), (-0.2, ky1 - 0.015, 0.635), "vc", c="#aaaaaa")
  for k in range(5):
    xx = -1.1 + k * 0.2
    L.box((xx - 0.004, ky1 - 0.03, 0.38), (xx + 0.004, ky1 - 0.022, 0.63), "vc", c="#9a9a9a")
    L.box((xx - 0.03, ky1 - 0.035, 0.32), (xx + 0.03, ky1 - 0.022, 0.4), "vc", c="#b0b0b0" if k % 2 else "#6a4a30")
  L.commit(vis, 0.0, 0.0, z)


def noren(vis, x, y, ztop, w, h, label, face=S):
  """Split curtain hanging from a rod across a doorway. label: 'kitchen' | 'yu'."""
  name = {"kitchen": "noren_kitchen", "yu": "noren_yu"}.get(label, "noren_kitchen")
  L = Loc()
  t = 0.004
  for side in (-1, 1):  # front and back faces (both readable)
    yy = side * t
    ps = [(-w / 2, yy, -h), (w / 2, yy, -h), (w / 2, yy, 0.0), (-w / 2, yy, 0.0)]
    if side > 0:
      ps = [ps[1], ps[0], ps[3], ps[2]]
    aquad(L["atlas"], ps, name, out=(0, side, 0))
  L.box((-w / 2 - 0.05, -0.012, 0.0), (w / 2 + 0.05, 0.012, 0.024), "timber")
  L.commit(vis, x, y, ztop, 0.0 if face in (S, PI / 2) else PI / 2)


def dinner(vis, x, y, z):
  """Summer dinner for six: rice, miso soup, grilled fish, a big bowl of somen on ice, chopsticks."""
  L = Loc()
  m = L["vc"]
  seats = [(-0.5, -0.3), (0.0, -0.3), (0.5, -0.3), (-0.5, 0.3), (0.0, 0.3), (0.5, 0.3)]
  for (sx, sy) in seats:
    s = 1 if sy > 0 else -1
    L.box((sx - 0.17, sy - 0.11, 0.0), (sx + 0.17, sy + 0.11, 0.004), "vc", c="#d9c9a4")  # placemat
    lathe(m, (sx - 0.07, sy - 0.03 * s), [(0.0, 0.004), (0.03, 0.005), (0.055, 0.06), (0.0, 0.055)], hexc("#f4f2ea"), n=10, caps=False)
    disc(m, (sx - 0.07, sy - 0.03 * s), 0.05, 0.052, hexc("#fbfaf6"), n=10)
    lathe(m, (sx + 0.07, sy - 0.03 * s), [(0.0, 0.004), (0.03, 0.005), (0.052, 0.058), (0.0, 0.053)], hexc("#5a1a14"), n=10, caps=False)
    disc(m, (sx + 0.07, sy - 0.03 * s), 0.047, 0.05, hexc("#a8783a"), n=10)
    L.box((sx - 0.1, sy + 0.035 * s - 0.04, 0.004), (sx + 0.1, sy + 0.035 * s + 0.04, 0.016), "vc", c="#e8e8e0")  # fish plate
    m.blob((sx, sy + 0.035 * s, 0.03), (0.075, 0.02, 0.014), hexc("#8a6a3a"), random.Random(int(sx * 10 + sy * 7 + 20)), sub=1, jitter=0.05)
    L.box((sx + 0.13, sy - 0.08, 0.004), (sx + 0.14, sy + 0.08, 0.012), "lacquer")
  lathe(m, (0.0, 0.0), [(0.0, 0.0), (0.08, 0.0), (0.16, 0.08), (0.0, 0.07)], hexc("#e6eef4"), n=16, caps=False)
  disc(m, (0.0, 0.0), 0.15, 0.072, hexc("#f2f0e8"), n=16)
  for k in range(5):
    a = k * 1.25
    m.blob((0.08 * math.cos(a), 0.08 * math.sin(a), 0.08), (0.02, 0.02, 0.012), hexc("#dff0f8"), random.Random(k + 40), sub=0, jitter=0.1)
  L.commit(vis, x, y, z)


def telescope(b, vis, floor, x, y, z):
  """Small refractor on a wooden tripod pointed at the sky over the sea."""
  L = Loc()
  m = L["vc"]
  for a in (0.0, 2.1, 4.2):
    m.beam((0.0, 0.0, 1.0), (0.32 * math.cos(a), 0.32 * math.sin(a), 0.0), 0.014, hexc("#8a6a48"))
  m.cyl((0, 0), 0.04, 0.98, 1.05, hexc("#202020"), n=8)
  m.beam((0.18, -0.4, 1.32), (-0.12, 0.2, 1.02), 0.045, hexc("#eeeeee"))
  m.beam((0.2, -0.44, 1.34), (0.17, -0.38, 1.31), 0.055, hexc("#1c1c1c"))
  L.commit(vis, x, y, z)
  collider(b, floor, x - 0.33, y - 0.33, x + 0.33, y + 0.33, 1.2)


def suitcase(b, vis, floor, x, y):
  """Holiday suitcase standing by the wall with a straw hat hung on it."""
  z0 = zf(floor)
  L = Loc()
  L.box((-0.3, -0.13, 0.0), (0.3, 0.13, 0.66), "vc", c="#4a8ab0")
  L.box((-0.31, -0.135, 0.3), (0.31, 0.135, 0.33), "vc", c="#2e5a76")
  L.box((-0.08, -0.03, 0.66), (0.08, 0.03, 0.7), "black")
  for zz in (0.02, 0.62):
    L.box((-0.305, -0.135, zz), (0.305, 0.135, zz + 0.02), "vc", c="#d6d2c4")
  m = L["vc"]
  lathe(m, (0.0, 0.0), [(0.0, 0.7), (0.22, 0.705), (0.2, 0.72), (0.1, 0.73), (0.095, 0.82), (0.0, 0.83)], hexc("#e7cf8c"), n=16)
  m.cyl((0, 0), 0.1, 0.73, 0.76, hexc("#c43a2a"), n=16, caps=False)
  L.commit(vis, x, y, z0)
  collider(b, floor, x - 0.32, y - 0.15, x + 0.32, y + 0.15, 0.8)


def zaisu(b, vis, floor, x, y, yaw=0.0):
  """Legless floor chair (zaisu) with a cushion; yaw = direction it faces."""
  z0 = zf(floor)
  L = Loc()
  L.box((-0.22, -0.22, 0.0), (0.22, 0.22, 0.05), "lacquer")
  L.box((-0.2, -0.2, 0.05), (0.2, 0.2, 0.09), "vc", c="#7c2a24")
  L["lacquer"].obox((-0.21, 0.0, 0.3), (0.03, 0.21, 0.27), 0.0, (255, 255, 255, 255), pitch=-0.25)
  L.commit(vis, x, y, z0, yaw)
  b.box(colname(floor), (x, y, z0 + 0.25), (0.23, 0.23, 0.25), "collider", yaw=yaw, group=1)


def mirror_stand(vis, x, y, z):
  """Kyodai: low dresser with a tall mirror against the back wall (faces -y)."""
  L = Loc()
  L.box((-0.3, -0.17, 0.0), (0.3, 0.17, 0.32), "lacquer")
  for zz in (0.1, 0.22):
    L.box((-0.27, -0.175, zz - 0.003), (0.27, -0.17, zz + 0.003), "timber")
  L.box((-0.2, 0.0, 0.32), (0.2, 0.08, 1.02), "lacquer")
  L.box((-0.17, -0.004, 0.36), (0.17, 0.0, 0.98), "vc", c="#b8c8d0")
  L.commit(vis, x, y, z)


def desk_bits(vis, x, y, z):
  """Summer-homework clutter: books, an open workbook, a pencil cup, a desk lamp, a fan."""
  L = Loc()
  abox(L["atlas"], (-0.62, 0.1, 0.0), (-0.3, 0.24, 0.24), "books", faces="yZ")
  L.box((-0.15, -0.15, 0.0), (0.2, 0.08, 0.012), "vc", c="#f4f2ec")
  L.box((0.0, -0.15, 0.012), (0.2, 0.08, 0.014), "vc", c="#ffffff")
  L.box((-0.15, -0.12, 0.014), (0.0, -0.11, 0.016), "vc", c="#3a5aa0")
  lathe(L["vc"], (0.35, 0.12), [(0.0, 0.0), (0.04, 0.0), (0.04, 0.11), (0.0, 0.11)], hexc("#3a6a5a"), n=10)
  for k in range(3):
    L["vc"].beam((0.35 + 0.01 * k, 0.12, 0.1), (0.34 + 0.02 * k, 0.12 + 0.01 * k, 0.2), 0.004, hexc(["#d0a040", "#c03030", "#3050a0"][k]))
  lathe(L["vc"], (0.55, 0.1), [(0.0, 0.0), (0.07, 0.0), (0.07, 0.02), (0.0, 0.02)], hexc("#e6e2d8"), n=10)
  L["vc"].beam((0.55, 0.1, 0.02), (0.5, 0.05, 0.4), 0.008, hexc("#e6e2d8"))
  lathe(L["glow"], (0.45, 0.0), [(0.0, 0.33), (0.08, 0.33), (0.04, 0.42), (0.0, 0.43)], hexc("#ffffff"), n=10)
  uchiwa(_LocVis(L), 0.1, 0.2, 0.0, 2.6)
  L.commit(vis, x, y, z)


class _LocVis:
  """Lets a prop function draw into a Loc (for nesting: uchiwa on the desk)."""

  def __init__(self, L: Loc):
    self.L = L

  def mesh(self, key):
    return self.L[key]


# =============================================================================================
# terrain: sand cove, forested hill (heightfield collider + mesh), rocks, black pines
# =============================================================================================

def _hash(ix, iy, seed):
  h = (np.asarray(ix, np.int64) * 374761393 + np.asarray(iy, np.int64) * 668265263 + seed * 2147483647) & 0xFFFFFFFF
  h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
  return ((h ^ (h >> 16)) & 0xFFFF) / 65535.0


def vnoise(x, y, seed=0):
  """Smooth value noise in [0, 1] (numpy broadcasting)."""
  x = np.asarray(x, float)
  y = np.asarray(y, float)
  ix, iy = np.floor(x), np.floor(y)
  fx, fy = x - ix, y - iy
  ux, uy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
  ix, iy = ix.astype(np.int64), iy.astype(np.int64)
  a, b = _hash(ix, iy, seed), _hash(ix + 1, iy, seed)
  c, d = _hash(ix, iy + 1, seed), _hash(ix + 1, iy + 1, seed)
  return (a * (1 - ux) + b * ux) * (1 - uy) + (c * (1 - ux) + d * ux) * uy


HILL_MAX = 34.0


def hill_height(x, y, foot_y):
  """Hill surface (m) at world (x, y); 0 seaward of the hill foot. Vectorised."""
  x = np.asarray(x, float)
  y = np.asarray(y, float)
  e = y - np.vectorize(foot_y)(x)
  ep = np.maximum(e, 0.0)
  ridge = 0.75 + 0.5 * vnoise(x / 28.0, 0.5, 11)
  h = HILL_MAX * ridge * (1 - np.exp(-ep / 17.0)) ** 1.35
  h += 2.2 * (vnoise(x / 9.0, y / 9.0, 3) - 0.5) * np.clip(ep / 6.0, 0, 1)
  h += 0.18 * ep * np.clip((y - 70) / 60, 0, 1)  # far ridges keep climbing
  return np.where(e > 0, np.maximum(h, 0.0), 0.0)


def hill_field(foot_y) -> dict:
  """MuJoCo heightfield of the hill (collision for decor ground rays, LiDAR and the robots' fence)."""
  rx, ry = 52.0, 38.0
  cx, cy = 0.0, 7.0
  ncol, nrow = int(2 * rx) + 1, int(2 * ry) + 1
  xs = np.linspace(cx - rx, cx + rx, ncol)
  ys = np.linspace(cy - ry, cy + ry, nrow)
  X, Y = np.meshgrid(xs, ys)  # row index = y
  H = hill_height(X, Y, foot_y)
  zmax = float(H.max())
  elev = " ".join(f"{v:.4f}" for v in np.flipud(H / zmax).flatten())
  return dict(cx=cx, cy=cy, rx=rx, ry=ry, nrow=nrow, ncol=ncol, zmax=zmax, elev=elev, xs=xs, ys=ys, H=H)


def _lerp_hex(a: str, b: str, t: float) -> tuple[int, int, int, int]:
  ca, cb = hexc(a), hexc(b)
  t = min(1.0, max(0.0, t))
  return tuple(int(round(ca[i] + (cb[i] - ca[i]) * t)) for i in range(3)) + (255,)


def _grid(m: Mesh, xs, ys, zfn, cfn, uvs: float, keep=None) -> None:
  """Structured grid into a smooth mesh. keep(x0, y0, x1, y1) -> bool drops cells. UV v follows the
  slope (y + z) so steep faces are not stretched."""
  base = len(m.P)
  nx = len(xs)
  for y in ys:
    for x in xs:
      z = float(zfn(x, y))
      m.v((float(x), float(y), z), (x / uvs, (y + max(z, 0.0)) / uvs), cfn(x, y))
  for j in range(len(ys) - 1):
    for i in range(nx - 1):
      if keep and not keep(xs[i], ys[j], xs[i + 1], ys[j + 1]):
        continue
      a = base + j * nx + i
      b, c, d = a + 1, a + nx, a + nx + 1
      m.I += [a, b, d, a, d, c]


def _rock(m: Mesh, rng, x, y, r, z=0.0, sub=2, sink=0.35, tint="#8f8a80", squash=0.7):
  def cfn(v):
    k = 0.82 + 0.25 * v[2] + rng.uniform(-0.05, 0.05)
    c = hexc(tint)
    return (min(255, int(c[0] * k)), min(255, int(c[1] * k)), min(255, int(c[2] * k)), 255)
  m.blob((x, y, z + r * squash * (1 - sink) - r * 0.05), (r * rng.uniform(0.85, 1.2), r * rng.uniform(0.75, 1.1), r * squash),
         hexc(tint), rng, sub=sub, jitter=0.2, cfn=cfn)


def _pine(trunk: Mesh, crown: Mesh, rng, x, y, h=6.5, lean=(0.0, -1.0), z0=0.0):
  """Japanese black pine: a leaning, kinked trunk and flat cloud-like needle pads."""
  lx, ly = lean
  pts = [(x, y, z0 - 0.1)]
  px, py, pz = x, y, z0 - 0.1
  segs = 5
  for k in range(1, segs + 1):
    t = k / segs
    px += lx * h * 0.09 * (1.2 - t) + rng.uniform(-0.25, 0.25)
    py += ly * h * 0.09 * (1.2 - t) + rng.uniform(-0.25, 0.25)
    pz = z0 + h * t * 0.9
    pts.append((px, py, pz))
  for k in range(segs):
    r0 = 0.2 * (1 - 0.65 * k / segs)
    trunk.beam(pts[k], pts[k + 1], r0, hexc("#ffffff"))
  # branches + pads
  pads = []
  for k in range(2, segs + 1):
    bx, by, bz = pts[k]
    for _ in range(1 if k < segs else 3):
      a = rng.uniform(0, 2 * PI)
      L = rng.uniform(1.0, 2.2) * (1.1 - 0.15 * k / segs)
      ex, ey, ez = bx + math.cos(a) * L, by + math.sin(a) * L, bz + rng.uniform(-0.2, 0.5)
      trunk.beam((bx, by, bz), (ex, ey, ez), 0.06, hexc("#ffffff"))
      pads.append((ex, ey, ez + 0.15, rng.uniform(0.9, 1.5)))
  pads.append((pts[-1][0], pts[-1][1], pts[-1][2] + 0.4, 1.6))
  for (cx, cy, cz, r) in pads:
    col = _lerp_hex("#2a4a26", "#456c36", rng.random())
    crown.blob((cx, cy, cz), (r, r * rng.uniform(0.8, 1.1), r * 0.38), col, rng, sub=1, jitter=0.22, flat_bottom=True)


def build_terrain(d: Path, shore_y, foot_y, level: float, hf: dict, house=(-7.3, -1.75, 7.3, 9.1)) -> dict:
  d.mkdir(parents=True, exist_ok=True)
  rng = random.Random(21)
  sand = Mesh(smooth=True)
  hill = Mesh(smooth=True)
  canopy = Mesh(smooth=True)
  stone = Mesh(smooth=True)
  bark = Mesh()
  glow = Mesh()
  hx0, hy0, hx1, hy1 = house

  # ---------------------------------------------------------------- sand
  def sand_z(x, y):
    dd = y - shore_y(x)
    e = y - foot_y(x)
    if dd >= 1.0:
      z = -0.003
    elif dd >= -0.6:
      t = (dd + 0.6) / 1.6
      t = t * t * (3 - 2 * t)
      z = (level - 0.045) + (-0.003 - (level - 0.045)) * t
    else:
      z = max(-1.8, (level - 0.045) - 0.085 * (-0.6 - dd))
    z -= max(0.0, e + 1.0) * 0.15
    if hx0 <= x <= hx1 and hy0 <= y <= hy1:
      z = -0.05
    return z

  def garden(x, y):
    """0 = beach sand .. 1 = grassy garden (east garden, back yard, hill foot strip)."""
    e = y - foot_y(x)
    wob = 1.4 * (float(vnoise(x / 2.5, y / 2.5, 17)) - 0.5)
    g = min(1.0, max(0.0, (e + 3.5 + wob) / 2.5))
    if 7.6 < x < 19.5 and -1.6 < y < 13:
      g = max(g, 0.85 * min(1.0, max(0.0, (y + 1.0 + wob) / 3.0), max(0.0, (x - 7.6 + wob) / 2.5)))
    if -6.8 < x < 7.0 and 9.3 < y < 13:
      g = max(g, min(1.0, max(0.0, (y - 9.3 + wob * 0.5) / 1.5)))
    if -26 < x < -7.4 and -2.0 < y < 13:
      g = max(g, 0.5 * min(1.0, max(0.0, (y + 2.0 + wob) / 3.0), max(0.0, (-7.4 - x + wob) / 3.0)))
    return g

  def sand_c(x, y):
    dd = y - shore_y(x)
    n = float(vnoise(x / 3.0, y / 3.0, 5))
    if dd < -0.6:
      w = min(1.0, (-0.6 - dd) / 14.0)
      c = _lerp_hex("#cfc6a6", "#5f9c94", w)
      if dd < -14.0:
        c = _lerp_hex("#5f9c94", "#123a52", (-14.0 - dd) / 22.0)
    elif dd < 2.2:
      c = _lerp_hex("#a99c80", "#e3d4b2", (dd + 0.6) / 2.8)
    else:
      c = _lerp_hex("#e3d4b2", "#f2e6c8", n)
    g = garden(x, y)
    if g > 0:
      gc = _lerp_hex("#5d7040", "#7b8a4c", n)
      c = tuple(int(c[i] + (gc[i] - c[i]) * g) for i in range(3)) + (255,)
    return c

  xs = np.concatenate([np.arange(-56, -30, 1.5), np.arange(-30, 30, 0.6), np.arange(30, 56.1, 1.5)])
  ys = np.concatenate([np.arange(-52.0, -26.0, 1.0), np.arange(-26.0, 15.01, 0.5)])

  def keep_sand(x0, y0, x1, y1):
    if y0 > max(foot_y(x0), foot_y(x1)) + 1.0:
      return False
    if y1 < min(shore_y(x0), shore_y(x1)) - 40:
      return False
    return True

  _grid(sand, xs, ys, sand_z, sand_c, 3.0, keep_sand)

  # stepping stones (tobi-ishi) from the beach to the genkan, and along the side of the house
  stones = [(-6.0, -0.55), (-6.25, -1.25), (-5.95, -1.95), (-6.2, -2.65), (-5.8, -3.35), (-5.3, -4.0), (-4.6, -4.5),
            (-3.8, -4.85), (-3.0, -5.1)]
  stones += [(7.9, 0.4), (8.15, 1.1), (7.95, 1.8), (8.2, 2.5), (8.0, 3.2), (8.1, 3.9), (7.95, 4.6), (8.0, 5.25)]
  for i, (sx, sy) in enumerate(stones):
    r = 0.27 + 0.05 * math.sin(i * 1.7)
    n = 9
    base = len(stone.P)
    stone.v((sx, sy, 0.014), (sx * 0.6, sy * 0.6), hexc("#a8a399"))
    for k in range(n):
      a = 2 * PI * k / n + i
      rr = r * (0.85 + 0.25 * math.sin(a * 2 + i))
      p = (sx + rr * math.cos(a) * 1.15, sy + rr * math.sin(a), 0.01)
      stone.v(p, (p[0] * 0.6, p[1] * 0.6), hexc("#9a958b"))
    for k in range(n):
      stone.I += [base, base + 1 + k, base + 1 + (k + 1) % n]
    ring = base + 1
    low = len(stone.P)
    for k in range(n):
      p = stone.P[ring + k]
      stone.v((p[0] * 1.0, p[1], -0.03), (p[0] * 0.6, p[1] * 0.6 + 0.1), hexc("#7a756c"))
    for k in range(n):
      a, b = ring + k, ring + (k + 1) % n
      stone.I += [a, low + k, low + (k + 1) % n, a, low + (k + 1) % n, b]

  # ---------------------------------------------------------------- hill (same 1 m grid as the hfield inside it)
  hxs, hys = hf["xs"], hf["ys"]
  xs_h = np.concatenate([np.array([-150, -125, -105, -90, -78, -68, -60]), hxs, np.array([60, 68, 78, 90, 105, 125, 150])])
  ys_h = np.concatenate([hys, np.array([50, 56, 63, 72, 84, 100, 120, 145, 175, 210])])

  def hz(x, y):
    e = y - foot_y(x)
    if e <= -0.7:
      return -0.15
    if e <= 0:
      return -0.08 + 0.1 * (e + 0.7) / 0.7
    return float(hill_height(x, y, foot_y)) + 0.02

  def hc(x, y):
    e = y - foot_y(x)
    n = float(vnoise(x / 5.0, y / 5.0, 9))
    c = _lerp_hex("#18301f", "#28442c", n)
    if e < 2.5:
      c = _lerp_hex("#4f5a34", "#2c4626", e / 2.5)
    if abs(x) > 40 and e < 4.0:  # rocky shore where the headlands reach the sea
      c = _lerp_hex("#6a665c", "#36522a", max(0.0, e) / 4.0)
    return c

  def keep_hill(x0, y0, x1, y1):
    return max(y0 - foot_y(x0), y1 - foot_y(x1), y1 - foot_y(x0), y0 - foot_y(x1)) > -1.6

  hill_xs = [float(v) for v in xs_h]
  hill_ys = [float(v) for v in ys_h if v >= -32]
  _grid(hill, hill_xs, hill_ys, hz, hc, 2.5, keep_hill)

  # canopy clumps over the hill: dense near the cove, sparser and bigger on the far slopes. Each vertex is
  # shaded by its height on the clump (cool moonlit top, dark underside) and gets a planar UV at a 3 m tile.
  crng = random.Random(77)
  n_clumps = 0
  moon_top = hexc("#7fb8a8")

  def clump_cfn(base, rz):
    def f(v):
      up = v[2]
      k = 0.55 + 0.45 * min(1.0, max(0.0, (up + 0.6) / 1.2))
      c = [base[i] * k for i in range(3)]
      w = 0.45 * max(0.0, up) ** 1.5
      c = [c[i] + (moon_top[i] - c[i]) * w for i in range(3)]
      return (int(min(255, c[0])), int(min(255, c[1])), int(min(255, c[2])), 255)
    return f

  n_fine = 0  # finer clumps capped so the canopy stays under 65k vertices (16-bit indices)
  for near, count, xr, yr, rr in ((True, 800, (-64, 64), (-32, 62), (1.4, 3.6)), (False, 520, (-150, 150), (-32, 200), (3.8, 7.0))):
    placed = tries = 0
    while placed < count and tries < count * 10:
      tries += 1
      x, y = crng.uniform(*xr), crng.uniform(*yr)
      if not near and abs(x) < 62 and y < 60:
        continue
      r = crng.uniform(*rr)
      if y - foot_y(x) < r + 2.5:  # keep clumps on the slope (no overhang over the beach or headland)
        continue
      z = float(hill_height(x, y, foot_y)) + r * 0.1
      t = crng.random()
      base = _lerp_hex("#24503a", "#4f8a58", t ** 1.2) if crng.random() > 0.12 else _lerp_hex("#3c5a30", "#62844a", t)
      # finer clumps where the camera sees them up close (front of the hill near the house)
      fine = near and n_fine < 90 and abs(x) < 30 and y - foot_y(x) < 12
      n_fine += fine
      sub = 2 if fine else (1 if near else 0)
      b0 = len(canopy.P)
      canopy.blob((x, y, z), (r, r * crng.uniform(0.8, 1.15), r * crng.uniform(0.6, 0.85)), base, crng, sub=sub, jitter=0.18,
                  cfn=clump_cfn(base, r))
      for i in range(b0, len(canopy.P)):  # planar UV (front/top), 3 m tile
        px, py, pz = canopy.P[i]
        canopy.U[i] = ((px + 0.35 * py) / 3.0, (pz + 0.6 * py) / 3.0)
      placed += 1
    n_clumps += placed

  # ---------------------------------------------------------------- rocks
  rock_colliders = []
  def rock_cluster(cx, cy, n, rmax, collide=True, spread=2.2, seed=0):
    rr = random.Random(seed)
    for _ in range(n):
      x = cx + rr.uniform(-spread, spread)
      y = cy + rr.uniform(-spread * 0.6, spread * 0.6)
      r = rr.uniform(0.25, rmax)
      _rock(stone, rr, x, y, r, sub=2 if r > 0.7 else 1, tint=rr.choice(["#8f8a80", "#9b9387", "#7f7b73", "#a09484"]))
      if collide and r > 0.22:
        rock_colliders.append((round(x, 2), round(y, 2), round(r * 0.95, 2)))

  rock_cluster(-23.5, shore_y(-23.5) + 1.8, 9, 1.1, seed=1)
  rock_cluster(-19.5, shore_y(-19.5) + 0.9, 5, 0.7, seed=2)
  rock_cluster(23.0, shore_y(23.0) + 1.6, 8, 1.0, seed=3)
  rock_cluster(25.5, 3.0, 5, 0.9, seed=4)
  rock_cluster(-25.5, 8.0, 5, 1.0, seed=5)
  rock_cluster(4.0, shore_y(4.0) + 0.3, 2, 0.35, seed=6, spread=0.8)
  # big boulders at the rocky points (outside the walkable fence) and a few in the water
  brng = random.Random(9)
  for side in (-1, 1):
    for _ in range(26):
      x = side * brng.uniform(27.6, 46)
      y = brng.uniform(shore_y(abs(x)) - 4.0, min(foot_y(x) + 1.0, shore_y(abs(x)) + 9.0))
      _rock(stone, brng, x, y, brng.uniform(0.8, 2.4), sub=1, sink=0.45, tint=brng.choice(["#8a857b", "#7a766e", "#948b7d"]))
  for (x, y, r) in ((-12.0, -17.5, 0.8), (-10.5, -18.4, 0.5), (16.0, -19.0, 1.0), (31.0, -12.0, 1.6), (-33.0, -10.5, 1.8)):
    _rock(stone, brng, x, y, r, sub=2, sink=0.5, tint="#6f6c66")
  # a small rocky islet with pines out in the bay: low, wide, sunk into the water
  IX, IY = -55.0, -95.0
  for k in range(8):
    a = 2 * PI * k / 8
    _rock(stone, brng, IX + 9 * math.cos(a) * brng.uniform(0.6, 1.0), IY + 5 * math.sin(a) * brng.uniform(0.6, 1.0),
          brng.uniform(3.0, 5.5), sub=2, sink=0.7, squash=0.45, tint="#57544f")
  _rock(stone, brng, IX, IY, 6.5, sub=2, sink=0.7, squash=0.45, tint="#4f4c47")
  canopy.blob((IX + 0.5, IY + 0.8, 1.9), (5.2, 3.4, 1.4), hexc("#2c4a2e"), brng, sub=2, jitter=0.2, flat_bottom=True)
  for (ox, oy, hh) in ((-2.5, 0.6, 6.5), (1.2, -0.8, 7.5), (3.6, 1.2, 5.6), (-0.4, 1.8, 6.0)):
    _pine(bark, canopy, brng, IX + ox, IY + oy, h=hh, lean=(brng.uniform(-0.5, 0.5), -0.8), z0=1.6)

  # ---------------------------------------------------------------- black pines
  pines = [(-10.5, 4.5), (-14.0, 7.6), (-17.6, 3.0), (-13.6, -0.6), (-20.2, 6.8), (-23.6, 1.2), (20.6, 0.6),
           (24.2, 6.4), (8.6, 11.2), (-9.2, 11.4)]
  prng = random.Random(31)
  for (x, y) in pines:
    lean = (prng.uniform(-0.6, 0.6), -1.0)
    _pine(bark, canopy, prng, x, y, h=prng.uniform(5.5, 8.0), lean=lean)

  # ---------------------------------------------------------------- squid-boat lights on the horizon
  # each boat: a row of bare bulbs on a line over a dark hull
  hull = Mesh()
  for (x, y) in ((-230, -400), (-150, -445), (-70, -385), (110, -430), (190, -395), (275, -450)):
    hull.box((x - 4.5, y - 0.9, -0.2), (x + 4.5, y + 0.9, 0.9), hexc("#1c1e24"))
    for k in range(7):
      bx = x - 3.6 + k * 1.2
      glow.box((bx - 0.25, y - 0.25, 2.6), (bx + 0.25, y + 0.25, 3.1), hexc("#ffffff"))

  images = ["../tex/sand.jpg", "../tex/canopy.jpg", "../../../textures/stone/albedo.jpg", "../../../textures/bark/albedo.jpg"]
  prims = [
    (sand, material("sand", "#ffffff", 0.95, tex=0)),
    (hill, material("hill", "#ffffff", 0.95, tex=1)),
    (canopy, material("canopy", "#ffffff", 0.9, tex=1)),
    (stone, material("rock", "#ffffff", 0.9, tex=2)),
    (bark, material("bark", "#6a5646", 0.95, tex=3)),
    (glow, material("boatlight", "#ffd9a0", 0.8, emissive="#ffb85a", estr=14.0)),
    (hull, material("boathull", "#1c1e24", 0.9)),
  ]
  size = write_gltf(d / "terrain.gltf", prims, images)
  print(f"  terrain: {size / 1e6:.2f} MB, {n_clumps} canopy clumps, {len(rock_colliders)} rock colliders")
  return {"rock_colliders": rock_colliders, "pines": pines}


# =============================================================================================
# festival: lantern strings, yatai stalls, torii + shrine, beach things, a boat
# =============================================================================================

def chochin(m: Mesh, cap: Mesh, x, y, z, kind="lantern_red", h=0.32, r=0.11):
  """Hanging paper lantern centred at (x, y, z): bulging lathe wrapped with an atlas cell, black caps."""
  prof = []
  for k in range(7):
    t = k / 6
    prof.append((r * (0.62 + 0.38 * math.sin(PI * t)), z - h / 2 + h * t))
  lathe(m, (x, y), prof, (255, 255, 255, 255), n=10, uvname=kind, caps=False)
  cap.cyl((x, y), r * 0.64, z - h / 2 - 0.035, z - h / 2 + 0.005, hexc("#3a2418"), n=10)
  cap.cyl((x, y), r * 0.64, z + h / 2 - 0.005, z + h / 2 + 0.035, hexc("#3a2418"), n=10)


def lantern_string(F, p, q, sag=0.35, step=0.72, kinds=("lantern_red", "lantern_white")):
  """Rope from p to q (3D) sagging by `sag`, lanterns hung every `step` m."""
  p, q = np.asarray(p, float), np.asarray(q, float)
  L = float(np.linalg.norm(q[:2] - p[:2]))
  n = max(2, int(L / 0.5))
  pts = []
  for i in range(n + 1):
    t = i / n
    pt = p + (q - p) * t
    pt[2] -= 4 * sag * t * (1 - t)
    pts.append(pt)
  for a, b in zip(pts, pts[1:]):
    F["vc"].beam(tuple(a), tuple(b), 0.007, hexc("#2a2420"))
  k = max(1, int(L / step))
  for i in range(1, k):
    t = i / k
    pt = p + (q - p) * t
    pt[2] -= 4 * sag * t * (1 - t)
    F["vc"].box((pt[0] - 0.004, pt[1] - 0.004, pt[2] - 0.1), (pt[0] + 0.004, pt[1] + 0.004, pt[2]), hexc("#2a2420"))
    chochin(F["atlas_glow"], F["vc"], pt[0], pt[1], pt[2] - 0.27, kinds[i % len(kinds)], h=0.3, r=0.1)


def pole(F, b, x, y, h=2.9, r=0.06):
  F["timber"].cyl((x, y), r, 0.0, h, hexc("#ffffff"), n=8, uv=(0, 1, 0, h))
  b.cyl("fest_pole", (x, y, h / 2), r + 0.02, h / 2, "collider", group=1)


def yatai(F, b, x, y_front, kind, w=2.3, dpt=1.6):
  """Food stall facing -y: counter, posts, striped awning, lit sign, bulbs and the goods."""
  y0, y1 = y_front, y_front + dpt
  x0, x1 = x - w / 2, x + w / 2
  vc = F["vc"]
  wood = "#9a7350"
  # counter (front) and back table
  F["timber"].box((x0 + 0.05, y0, 0.0), (x1 - 0.05, y0 + 0.55, 0.88), hexc("#c89a6a"), 1.0)
  vc.box((x0 + 0.02, y0 - 0.03, 0.88), (x1 - 0.02, y0 + 0.6, 0.92), hexc("#d9c09a"))
  aquad(F["atlas"], [(x0 + 0.1, y0 - 0.004, 0.12), (x1 - 0.1, y0 - 0.004, 0.12), (x1 - 0.1, y0 - 0.004, 0.62), (x0 + 0.1, y0 - 0.004, 0.62)],
        "sign_" + kind, out=(0, -1, 0))
  F["timber"].box((x0 + 0.1, y1 - 0.55, 0.0), (x1 - 0.1, y1 - 0.05, 0.8), hexc("#a8805a"), 1.0)
  # posts
  for px in (x0, x1):
    for py, h in ((y0, 2.25), (y1, 2.5)):
      vc.box((px - 0.04, py - 0.04, 0.0), (px + 0.04, py + 0.04, h), hexc(wood))
  # awning: alternating red / white strips sloping to the front
  nst = 8
  for i in range(nst):
    a0 = x0 - 0.15 + (w + 0.3) * i / nst
    a1 = x0 - 0.15 + (w + 0.3) * (i + 1) / nst
    c = hexc("#d6322c" if i % 2 == 0 else "#f4efe4")
    vc.quad([(a0, y0 - 0.35, 2.2), (a1, y0 - 0.35, 2.2), (a1, y1 + 0.1, 2.56), (a0, y1 + 0.1, 2.56)], c, out=(0, -0.3, 1))
    vc.quad([(a0, y0 - 0.35, 2.19), (a1, y0 - 0.35, 2.19), (a1, y1 + 0.1, 2.55), (a0, y1 + 0.1, 2.55)], c, out=(0, 0.3, -1))
    # scalloped valance
    vc.quad([(a0, y0 - 0.351, 2.0), (a1, y0 - 0.351, 2.0), (a1, y0 - 0.351, 2.2), (a0, y0 - 0.351, 2.2)], c, out=(0, -1, 0))
  # lit sign board above the counter, under the awning
  aquad(F["atlas_glow"], [(x0 + 0.15, y0 - 0.03, 1.72), (x1 - 0.15, y0 - 0.03, 1.72), (x1 - 0.15, y0 - 0.03, 1.98), (x0 + 0.15, y0 - 0.03, 1.98)],
        "sign_" + kind, out=(0, -1, 0))
  vc.box((x0 + 0.12, y0 - 0.02, 1.7), (x1 - 0.12, y0 + 0.0, 2.0), hexc("#3a2a20"))
  # bulbs
  for k in range(3):
    bx = x0 + w * (k + 1) / 4
    vc.box((bx - 0.003, y0 + 0.2 - 0.003, 1.9), (bx + 0.003, y0 + 0.2 + 0.003, 2.3), hexc("#222222"))
    F["glow"].blob((bx, y0 + 0.2, 1.84), (0.075, 0.075, 0.09), hexc("#ffffff"), random.Random(k), sub=1, jitter=0.0)
  ztop = 0.92
  rng = random.Random(hash(kind) & 0xFFFF)
  if kind == "takoyaki":
    vc.box((x - 0.55, y0 + 0.1, ztop), (x + 0.15, y0 + 0.5, ztop + 0.06), hexc("#1c1c1c"))
    for i in range(6):
      for j in range(3):
        vc.blob((x - 0.5 + i * 0.11, y0 + 0.18 + j * 0.12, ztop + 0.07), (0.035, 0.035, 0.03), hexc("#b8782e"), rng, sub=0, jitter=0.05)
    for i in range(4):
      vc.box((x + 0.3 + (i % 2) * 0.2, y0 + 0.15 + (i // 2) * 0.2, ztop), (x + 0.45 + (i % 2) * 0.2, y0 + 0.3 + (i // 2) * 0.2, ztop + 0.03), hexc("#e8dcc0"))
  elif kind == "kakigori":
    lathe(vc, (x - 0.4, y0 + 0.3), [(0.12, ztop), (0.12, ztop + 0.25), (0.06, ztop + 0.3), (0.06, ztop + 0.5), (0.13, ztop + 0.55), (0.0, ztop + 0.58)],
          hexc("#d8e4ec"), n=10)
    for i, c in enumerate(("#e0303a", "#4cc860", "#2f86e0", "#f0dc40")):
      lathe(vc, (x + 0.05 + i * 0.13, y0 + 0.4), [(0.0, ztop), (0.04, ztop), (0.04, ztop + 0.2), (0.015, ztop + 0.26), (0.0, ztop + 0.27)], hexc(c), n=8)
    for i in range(3):
      cx = x + 0.15 + i * 0.18
      lathe(vc, (cx, y0 + 0.18), [(0.0, ztop), (0.035, ztop), (0.05, ztop + 0.08), (0.0, ztop + 0.08)], hexc("#ffffff"), n=8, caps=False)
      vc.blob((cx, y0 + 0.18, ztop + 0.1), (0.05, 0.05, 0.05), hexc(["#ff6070", "#80e090", "#70b0ff"][i]), rng, sub=1, jitter=0.1)
    aquad(F["atlas_glow"], [(x1 - 0.5, y0 - 0.02, 1.1), (x1 - 0.2, y0 - 0.02, 1.1), (x1 - 0.2, y0 - 0.02, 1.5), (x1 - 0.5, y0 - 0.02, 1.5)], "menu", out=(0, -1, 0))
  elif kind == "kingyo":
    for (cx, r) in ((x - 0.45, 0.42), (x + 0.45, 0.42)):
      lathe(vc, (cx, y0 - 0.7), [(0.0, 0.0), (r, 0.0), (r + 0.02, 0.32), (r - 0.02, 0.32), (r - 0.04, 0.05), (0.0, 0.05)], hexc("#3a7fc8"), n=14, caps=False)
      disc(F["atlas"], (cx, y0 - 0.7), r - 0.03, 0.26, (255, 255, 255, 255), n=14, uvname="goldfish")
      b.cyl("fest_tub", (cx, y0 - 0.7, 0.18), r + 0.03, 0.18, "collider", group=1)
    for i in range(5):
      vc.blob((x - 0.6 + i * 0.25, y0 + 0.3, ztop + 0.09), (0.07, 0.07, 0.09), hexc("#cfe8f4"), rng, sub=1, jitter=0.02)
      vc.blob((x - 0.6 + i * 0.25, y0 + 0.3, ztop + 0.07), (0.02, 0.012, 0.012), hexc("#f06030"), rng, sub=0, jitter=0.0)
  b.box_minmax("fest_stall", (x0 - 0.05, y0 - 0.05, 0.0), (x1 + 0.05, y1 + 0.05, 2.3), "collider", group=1)
  return (x0, y0, x1, y1)


def torii(F, b, x, y, span=2.1, h=3.1):
  vc = F["vc"]
  red, blk = hexc("#c8381e"), hexc("#1c1614")
  for sx in (-1, 1):
    px = x + sx * span / 2
    vc.cyl((px, y), 0.15, 0.0, h, red, n=12, r1=0.13)
    vc.cyl((px, y), 0.19, 0.0, 0.35, blk, n=12)  # kamaki
    b.cyl("torii", (px, y, h / 2), 0.17, h / 2, "collider", group=1)
  # nuki (tie beam) and kasagi + shimaki (top beams, ends swept up)
  vc.box((x - span / 2 - 0.35, y - 0.07, h - 0.7), (x + span / 2 + 0.35, y + 0.07, h - 0.55), red)
  vc.box((x - span / 2 - 0.45, y - 0.12, h - 0.12), (x + span / 2 + 0.45, y + 0.12, h + 0.06), red)
  segs = 8
  L = span + 1.4
  for i in range(segs):
    t0, t1 = i / segs, (i + 1) / segs
    xa, xb = x - L / 2 + L * t0, x - L / 2 + L * t1
    lift = lambda t: 0.16 * (2 * t - 1) ** 4
    vc.quad([(xa, y - 0.16, h + 0.06 + lift(t0)), (xb, y - 0.16, h + 0.06 + lift(t1)), (xb, y - 0.16, h + 0.24 + lift(t1)), (xa, y - 0.16, h + 0.24 + lift(t0))], blk, out=(0, -1, 0))
    vc.quad([(xa, y + 0.16, h + 0.06 + lift(t0)), (xb, y + 0.16, h + 0.06 + lift(t1)), (xb, y + 0.16, h + 0.24 + lift(t1)), (xa, y + 0.16, h + 0.24 + lift(t0))], blk, out=(0, 1, 0))
    vc.quad([(xa, y - 0.16, h + 0.24 + lift(t0)), (xb, y - 0.16, h + 0.24 + lift(t1)), (xb, y + 0.16, h + 0.24 + lift(t1)), (xa, y + 0.16, h + 0.24 + lift(t0))], blk, out=(0, 0, 1))
    vc.quad([(xa, y - 0.16, h + 0.06 + lift(t0)), (xb, y - 0.16, h + 0.06 + lift(t1)), (xb, y + 0.16, h + 0.06 + lift(t1)), (xa, y + 0.16, h + 0.06 + lift(t0))], blk, out=(0, 0, -1))
  for sx in (-1, 1):
    xe = x + sx * L / 2
    vc.quad([(xe, y - 0.16, h + 0.22), (xe, y + 0.16, h + 0.22), (xe, y + 0.16, h + 0.4), (xe, y - 0.16, h + 0.4)], blk, out=(sx, 0, 0))
  # gakuzuka strut with the name plaque
  vc.box((x - 0.06, y - 0.06, h - 0.55), (x + 0.06, y + 0.06, h - 0.12), red)
  abox(F["atlas"], (x - 0.17, y - 0.09, h - 0.52), (x + 0.17, y - 0.07, h - 0.14), "plaque", faces="y")
  # shimenawa rope with shide (paper zigzags) on the nuki
  for i in range(10):
    t0, t1 = i / 10, (i + 1) / 10
    xa, xb = x - span / 2 + span * t0, x - span / 2 + span * t1
    za, zb = h - 0.8 - 0.12 * math.sin(PI * t0), h - 0.8 - 0.12 * math.sin(PI * t1)
    vc.beam((xa, y - 0.1, za), (xb, y - 0.1, zb), 0.035, hexc("#cdb57a"))
  for t in (0.25, 0.5, 0.75):
    xx = x - span / 2 + span * t
    zz = h - 0.8 - 0.12 * math.sin(PI * t)
    for k in range(3):
      vc.box((xx - 0.03 + (k % 2) * 0.02, y - 0.14, zz - 0.08 - k * 0.07), (xx + 0.03 + (k % 2) * 0.02, y - 0.135, zz - 0.02 - k * 0.07), hexc("#f8f6f0"))


def toro(F, b, x, y, glow_on=True):
  """Stone lantern (kasuga style, simplified) with a lit fire box."""
  st = F["stone"]
  st.box((x - 0.28, y - 0.28, 0.0), (x + 0.28, y + 0.28, 0.12), hexc("#b0aaa0"), 0.6)
  st.cyl((x, y), 0.09, 0.12, 0.85, hexc("#aaa49a"), n=8)
  st.box((x - 0.24, y - 0.24, 0.85), (x + 0.24, y + 0.24, 0.95), hexc("#b0aaa0"), 0.6)
  st.box((x - 0.17, y - 0.17, 0.95), (x + 0.17, y + 0.17, 1.25), hexc("#aaa49a"), 0.6)
  if glow_on:
    F["glow"].box((x - 0.1, y - 0.175, 1.0), (x + 0.1, y + 0.175, 1.2), hexc("#ffffff"))
    F["glow"].box((x - 0.175, y - 0.1, 1.0), (x + 0.175, y + 0.1, 1.2), hexc("#ffffff"))
  lathe(st, (x, y), [(0.36, 1.25), (0.38, 1.3), (0.12, 1.5), (0.06, 1.52)], hexc("#a39d93"), n=6)
  st.blob((x, y, 1.58), (0.07, 0.07, 0.09), hexc("#a39d93"), random.Random(int(x * 10)), sub=0, jitter=0.0)
  b.cyl("toro", (x, y, 0.75), 0.3, 0.75, "collider", group=1)


def hokora(F, b, x, y):
  """Small shrine on a stone plinth, facing -y, with offering box, bell rope and paper lanterns."""
  st, vc, tm = F["stone"], F["vc"], F["timber"]
  st.box((x - 1.0, y - 0.9, 0.0), (x + 1.0, y + 0.9, 0.45), hexc("#9e988e"), 0.8)
  tm.box((x - 0.7, y - 0.55, 0.45), (x + 0.7, y + 0.6, 1.7), hexc("#b08a64"), 1.0)
  vc.box((x - 0.5, y - 0.555, 0.5), (x + 0.5, y - 0.55, 1.5), hexc("#3a2418"))
  for k in range(1, 4):  # lattice doors
    xx = x - 0.5 + k * 0.25
    vc.box((xx - 0.012, y - 0.565, 0.5), (xx + 0.012, y - 0.555, 1.5), hexc("#c8a070"))
  for zz in (0.8, 1.15):
    vc.box((x - 0.5, y - 0.565, zz - 0.012), (x + 0.5, y - 0.555, zz + 0.012), hexc("#c8a070"))
  # copper-green gable roof (ridge along y)
  for sx in (-1, 1):
    vc.quad([(x + sx * 1.0, y - 1.05, 1.62), (x + sx * 1.0, y + 0.95, 1.62), (x, y + 0.95, 2.25), (x, y - 1.05, 2.25)],
            hexc("#4f8a74"), out=(sx * 0.6, 0, 1))
    vc.quad([(x + sx * 1.0, y - 1.05, 1.6), (x + sx * 1.0, y + 0.95, 1.6), (x, y + 0.95, 2.23), (x, y - 1.05, 2.23)],
            hexc("#5a3a26"), out=(-sx * 0.6, 0, -1))
  vc.box((x - 0.05, y - 1.08, 2.2), (x + 0.05, y + 0.98, 2.32), hexc("#2c4a40"))
  for sx in (-1, 1):  # chigi
    vc.beam((x, y - 1.06, 2.22), (x + sx * 0.25, y - 1.1, 2.6), 0.03, hexc("#2c4a40"))
  # offering box, bell rope, lanterns
  abox(F["atlas"], (x - 0.4, y - 1.45, 0.0), (x + 0.4, y - 1.05, 0.5), "saisen", faces="yxXZ")
  vc.box((x - 0.012, y - 1.0, 0.7), (x + 0.012, y - 0.98, 1.85), hexc("#e8dcc0"))
  for k in range(8):
    vc.box((x - 0.03, y - 1.0, 0.75 + k * 0.13), (x + 0.03, y - 0.98, 0.81 + k * 0.13), hexc("#d02a24" if k % 2 else "#f4f0e6"))
  vc.blob((x, y - 0.99, 1.88), (0.07, 0.07, 0.07), hexc("#c8a040"), random.Random(5), sub=1, jitter=0.0)
  for sx in (-1, 1):
    vc.box((x + sx * 0.7 - 0.004, y - 0.6, 1.4), (x + sx * 0.7 + 0.004, y - 0.596, 1.6), hexc("#222222"))
    chochin(F["atlas_glow"], vc, x + sx * 0.7, y - 0.65, 1.22, "lantern_white", h=0.34, r=0.12)
  b.box_minmax("shrine", (x - 1.0, y - 1.5, 0.0), (x + 1.0, y + 0.95, 2.3), "collider", group=1)


def umbrella(F, b, x, y, tilt=0.18):
  """Beach parasol (red / white panels) over a striped mat, with a cooler, a ball and a watermelon."""
  vc = F["vc"]
  top = (x + 0.4 * tilt, y + 0.25 * tilt, 2.25)
  vc.beam((x, y, 0.0), top, 0.02, hexc("#f0f0f0"))
  n = 10
  R = 1.15
  cx, cy, cz = top
  for i in range(n):
    a0, a1 = 2 * PI * i / n, 2 * PI * (i + 1) / n
    p0 = (cx + R * math.cos(a0), cy + R * math.sin(a0), cz - 0.42 + 0.2 * tilt * math.cos(a0))
    p1 = (cx + R * math.cos(a1), cy + R * math.sin(a1), cz - 0.42 + 0.2 * tilt * math.cos(a1))
    c = hexc("#d8322c" if i % 2 == 0 else "#f6f1e4")
    vc.tri(vc.v((cx, cy, cz + 0.02), (0, 0), c), vc.v(p0, (0, 0), c), vc.v(p1, (0, 0), c))
    vc.tri(vc.v((cx, cy, cz + 0.01), (0, 0), c), vc.v(p1, (0, 0), c), vc.v(p0, (0, 0), c))
  b.cyl("fest_umbrella", (x, y, 1.0), 0.07, 1.0, "collider", group=1)
  # mat
  m = (x - 0.4, y - 0.9)
  aquad(F["atlas"], [(m[0] - 0.9, m[1] - 0.5, 0.006), (m[0] + 0.9, m[1] - 0.5, 0.006), (m[0] + 0.9, m[1] + 0.5, 0.006), (m[0] - 0.9, m[1] + 0.5, 0.006)],
        "mat", out=(0, 0, 1))
  # cooler box
  vc.box((x + 0.55, y - 0.3, 0.0), (x + 1.05, y + 0.05, 0.36), hexc("#2f7ac8"))
  vc.box((x + 0.53, y - 0.32, 0.36), (x + 1.07, y + 0.07, 0.42), hexc("#f2f2ee"))
  b.box_minmax("fest_cooler", (x + 0.53, y - 0.32, 0.0), (x + 1.07, y + 0.07, 0.42), "collider", group=1)
  # beach ball (coloured segments) and a whole watermelon with a stick (suikawari)
  rng = random.Random(3)
  cols = ["#e8382c", "#ffffff", "#2f7ae0", "#ffd030", "#ffffff", "#40b050"]
  vc.blob((x - 1.5, y - 1.7, 0.17), (0.17, 0.17, 0.17), hexc("#ffffff"), rng, sub=2, jitter=0.0,
          cfn=lambda v: hexc(cols[int((math.atan2(v[1], v[0]) + PI) / (2 * PI) * 6) % 6]))
  vc.blob((x + 1.6, y - 2.2, 0.15), (0.17, 0.17, 0.155), hexc("#3f8a3c"), rng, sub=2, jitter=0.0,
          cfn=lambda v: hexc("#2a5a26" if int((math.atan2(v[1], v[0]) + PI) * 4) % 2 else "#4f9a46"))
  vc.beam((x + 1.2, y - 2.5, 0.02), (x + 0.4, y - 2.75, 0.06), 0.018, hexc("#c8a86a"))
  for (sx, sy, c) in ((x - 0.6, y - 0.1, "#e84050"), (x - 0.25, y - 0.05, "#3070d0")):  # beach sandals
    for d_ in (-0.06, 0.06):
      vc.box((sx + d_ - 0.045, sy - 0.12, 0.0), (sx + d_ + 0.045, sy + 0.12, 0.02), hexc(c))


def boat(F, b, x, y, yaw):
  """Small white fishing boat pulled up on the sand (bow toward the sea)."""
  L = Loc()
  m = L["vc"]
  half = 2.1
  stations = [(-half, 0.42, 0.62), (-half * 0.6, 0.62, 0.6), (0.0, 0.66, 0.6), (half * 0.55, 0.52, 0.66), (half * 0.9, 0.2, 0.74), (half, 0.02, 0.78)]
  rings = []
  for (sx, w, hgt) in stations:
    rings.append([(sx, -w, hgt), (sx, -w * 0.85, 0.22), (sx, 0.0, 0.0), (sx, w * 0.85, 0.22), (sx, w, hgt)])
  white, blue = hexc("#eef0ee"), hexc("#2f5f9a")
  for r0, r1 in zip(rings, rings[1:]):
    for k in range(4):
      c = blue if k in (0, 3) else white
      a, bb = r0[k], r0[k + 1]
      cc, dd = r1[k + 1], r1[k]
      m.quad([a, bb, cc, dd], c)
      m.quad([dd, cc, bb, a], hexc("#9a8a72"))
  for (sx, w, hgt) in stations[1:4]:
    L.box((sx - 0.1, -w * 0.9, hgt - 0.2), (sx + 0.1, w * 0.9, hgt - 0.16), "timber")
  L.box((-half - 0.02, -0.42, 0.2), (-half + 0.02, 0.42, 0.62), "vc", c="#d8dad8")
  L.commit(_LocVis(F), x, y, 0.08, yaw)
  b.box("fest_boat", (x, y, 0.4), (half, 0.66, 0.4), "collider", yaw=yaw, group=1)


def clothesline(F, b, xa, xb, y):
  vc = F["vc"]
  for x in (xa, xb):
    vc.cyl((x, y), 0.03, 0.0, 1.9, hexc("#8a8a8a"), n=6)
    b.cyl("fest_pole", (x, y, 0.95), 0.06, 0.95, "collider", group=1)
  vc.beam((xa, y, 1.82), (xb, y, 1.82), 0.006, hexc("#e0e0e0"))
  items = [("#f2f2f0", 0.6, 0.9), ("#e86a8a", 0.35, 0.4), ("#6aa8e0", 0.6, 0.85), ("#2a3a7a", 0.3, 0.35), ("#ffd25a", 0.55, 0.8)]
  x = xa + 0.4
  for c, wd, hg in items:
    for side in (-1, 1):
      ps = [(x, y + side * 0.004, 1.82 - hg), (x + wd, y + side * 0.004, 1.82 - hg), (x + wd, y + side * 0.004, 1.82), (x, y + side * 0.004, 1.82)]
      vc.quad(ps, hexc(c), out=(0, side, 0))
    x += wd + 0.15


def sandcastle(F, x, y):
  vc = F["vc"]
  sc = hexc("#cdb88e")
  vc.box((x - 0.3, y - 0.3, 0.0), (x + 0.3, y + 0.3, 0.16), sc)
  for (dx, dy) in ((-0.25, -0.25), (0.25, -0.25), (-0.25, 0.25), (0.25, 0.25)):
    vc.cyl((x + dx, y + dy), 0.08, 0.0, 0.3, sc, n=8, r1=0.065)
  vc.cyl((x, y), 0.13, 0.16, 0.48, sc, n=8, r1=0.09)
  vc.box((x - 0.004, y - 0.004, 0.48), (x + 0.004, y + 0.004, 0.66), hexc("#8a6a4a"))
  vc.quad([(x, y, 0.58), (x + 0.12, y, 0.58), (x + 0.12, y, 0.66), (x, y, 0.66)], hexc("#e03030"))
  vc.quad([(x + 0.12, y, 0.58), (x, y, 0.58), (x, y, 0.66), (x + 0.12, y, 0.66)], hexc("#e03030"))
  lathe(vc, (x + 0.55, y - 0.15), [(0.0, 0.0), (0.09, 0.0), (0.11, 0.16), (0.0, 0.16)], hexc("#ff8a1a"), n=8)  # bucket


def build_festival(d: Path, b) -> dict:
  d.mkdir(parents=True, exist_ok=True)
  F = Loc()
  # --- lantern string along the beach front of the house, to the stalls ---------------------------
  ly = -3.2
  poles = [(-9.0, ly), (-4.8, ly), (3.2, ly), (7.6, ly)]
  for (x, y) in poles:
    pole(F, b, x, y)
  for (p, q) in zip(poles, poles[1:]):
    lantern_string(F, (p[0], p[1], 2.85), (q[0], q[1], 2.85), sag=0.45 if q[0] - p[0] > 6 else 0.3)
  # engawa eave: a short string between the posts at the corners
  lantern_string(F, (-4.5, -1.75, 2.12), (-4.8, ly, 2.85), sag=0.12)
  lantern_string(F, (7.2, -1.75, 2.12), (7.6, ly, 2.85), sag=0.12)
  # strings fanning out from the house front toward the water
  fan = [(-9.0, -8.6), (0.6, -9.6), (9.0, -8.6)]
  for (x, y) in fan:
    pole(F, b, x, y)
  lantern_string(F, (-4.8, ly, 2.85), (-9.0, -8.6, 2.85), sag=0.35)
  lantern_string(F, (-4.8, ly, 2.85), (0.6, -9.6, 2.85), sag=0.4)
  lantern_string(F, (3.2, ly, 2.85), (0.6, -9.6, 2.85), sag=0.35)
  lantern_string(F, (7.6, ly, 2.85), (9.0, -8.6, 2.85), sag=0.3)
  # toro-nagashi: floating paper lanterns drifting out on the bay
  frng = random.Random(55)
  for k in range(14):
    t = k / 13
    x = -7.0 + 20.0 * t + frng.uniform(-0.8, 0.8)
    y = -15.2 - 6.5 * math.sin(PI * t * 0.9) - frng.uniform(0.0, 1.4)
    a = frng.uniform(0, PI)
    ca, sa = math.cos(a), math.sin(a)
    def rp(u, v, z):
      return (x + u * ca - v * sa, y + u * sa + v * ca, z)
    hb, hp = 0.2, 0.15
    F["vc"].quad([rp(-hb, -hb, -0.02), rp(hb, -hb, -0.02), rp(hb, hb, -0.02), rp(-hb, hb, -0.02)], hexc("#3a2a1e"), out=(0, 0, 1))
    for (u0, v0, u1, v1) in ((-hp, -hp, hp, -hp), (hp, -hp, hp, hp), (hp, hp, -hp, hp), (-hp, hp, -hp, -hp)):
      ps = [rp(u0, v0, -0.02), rp(u1, v1, -0.02), rp(u1, v1, 0.3), rp(u0, v0, 0.3)]
      aquad(F["atlas_glow"], ps, "lantern_white" if k % 3 else "lantern_red", sub=(0.2, 0.25, 0.8, 0.75))
      aquad(F["atlas_glow"], [ps[1], ps[0], ps[3], ps[2]], "lantern_white" if k % 3 else "lantern_red", sub=(0.2, 0.25, 0.8, 0.75))
    F["vc"].quad([rp(-hp, -hp, 0.3), rp(hp, -hp, 0.3), rp(hp, hp, 0.3), rp(-hp, hp, 0.3)], hexc("#3a2418"), out=(0, 0, 1))
  # --- yatai row (fronts face the beach) -----------------------------------------------------------
  sy = -3.7
  stalls = [(10.0, "takoyaki"), (12.65, "kakigori"), (15.3, "kingyo")]
  rects = [yatai(F, b, x, sy, k) for x, k in stalls]
  lantern_string(F, (7.6, ly, 2.85), (rects[0][0] - 0.15, sy - 0.35, 2.2), sag=0.15)
  for r0, r1 in zip(rects, rects[1:]):
    lantern_string(F, (r0[2] + 0.15, sy - 0.35, 2.2), (r1[0] - 0.15, sy - 0.35, 2.2), sag=0.06, step=0.3)
  pole(F, b, 18.6, ly)
  lantern_string(F, (rects[-1][2] + 0.15, sy - 0.35, 2.2), (18.6, ly, 2.85), sag=0.15)
  # kakigori flag on a bamboo pole beside the stall
  fx, fy = 13.9, sy - 0.55
  F["vc"].cyl((fx, fy), 0.02, 0.0, 2.0, hexc("#b8b070"), n=6)
  for side in (-1, 1):
    ps = [(fx, fy + side * 0.003, 1.35), (fx + 0.5, fy + side * 0.003, 1.35), (fx + 0.5, fy + side * 0.003, 1.95), (fx, fy + side * 0.003, 1.95)]
    if side > 0:
      ps = [ps[1], ps[0], ps[3], ps[2]]
    aquad(F["atlas"], ps, "kori", out=(0, side, 0))
  b.cyl("fest_pole", (fx, fy, 1.0), 0.05, 1.0, "collider", group=1)
  # --- shrine approach: torii, stone lanterns, small shrine ------------------------------------------
  tx, ty = 15.75, 7.4
  torii(F, b, tx, ty)
  toro(F, b, tx - 1.55, ty + 1.3)
  toro(F, b, tx + 1.55, ty + 1.3)
  hokora(F, b, tx, ty + 3.3)
  for k in range(5):  # stepping stones of the approach
    yy = ty - 3.0 + k * 1.15
    F["stone"].box((tx - 0.45, yy - 0.3, 0.0), (tx + 0.45, yy + 0.3, 0.014), hexc("#b4aea4"), 0.6)
  for k in range(2):
    yy = ty + 1.0 + k * 0.6
    F["stone"].box((tx - 0.45, yy - 0.25, 0.0), (tx + 0.45, yy + 0.25, 0.014), hexc("#b4aea4"), 0.6)
  # lantern stands along the approach
  for yy in (1.2, 3.6):
    for sx in (-1, 1):
      x = tx + sx * 1.45
      F["timber"].box((x - 0.04, yy - 0.04, 0.0), (x + 0.04, yy + 0.04, 2.1), hexc("#ffffff"), 1.0)
      F["timber"].box((x - 0.04, yy - 0.04, 2.05), (x + 0.04 - sx * 0.4, yy + 0.04, 2.12), hexc("#ffffff"), 1.0)
      chochin(F["atlas_glow"], F["vc"], x - sx * 0.3, yy, 1.78, "lantern_red", h=0.36, r=0.13)
      b.cyl("fest_pole", (x, yy, 1.05), 0.08, 1.05, "collider", group=1)
  # --- beach -------------------------------------------------------------------------------------------
  umbrella(F, b, -5.6, -7.6)
  boat(F, b, -15.6, -9.2, 0.35 + PI / 2)
  clothesline(F, b, -5.6, -2.0, 11.4)
  sandcastle(F, 3.2, -10.2)
  b.box_minmax("fest_castle", (2.85, -10.55, 0.0), (3.85, -9.85, 0.5), "collider", group=1)

  images = ["../../../textures/wood_dark/albedo.jpg", "../../../textures/stone/albedo.jpg", "../tex/atlas.png"]
  mats = {
    "vc": material("fest_vc", "#ffffff", 0.75),
    "timber": material("fest_timber", "#8a6446", 0.8, tex=0),
    "stone": material("fest_stone", "#ffffff", 0.92, tex=1),
    "atlas": material("fest_atlas", "#ffffff", 0.8, tex=2, double=True),
    "atlas_glow": material("fest_lantern", "#ffffff", 0.7, tex=2, emissive="#ffffff", etex=2, estr=4.5),
    "glow": material("fest_bulb", "#fff2d0", 0.6, emissive="#ffd9a0", estr=5.0),
  }
  prims = [(F.m[k], mats[k]) for k in F.m]
  size = write_gltf(d / "festival.gltf", prims, images)
  print(f"  festival: {size / 1e6:.2f} MB")
  return {"torii": (tx, ty), "stalls": [(x, sy) for x, _ in stalls]}


# =============================================================================================
# shell: roofs (irimoya main roof, lean-to and pent roofs) + the upper floor seen from outside
# =============================================================================================

def _wq(m: Mesh, axis, c, a0, a1, z0, z1, out, col=(255, 255, 255, 255), tile=None, atlas=None):
  """Vertical quad on a wall plane. axis 'x': wall along x at y=c, facing (0, out, 0); 'y': along y at x=c."""
  if a1 - a0 < 1e-4 or z1 - z0 < 1e-4:
    return
  if axis == "x":
    P = lambda a, z: (a, c, z)
    n = (0, out, 0)
    left_to_right = out < 0  # viewer at -y looking +y sees +x to the right
  else:
    P = lambda a, z: (c, a, z)
    n = (out, 0, 0)
    left_to_right = out > 0  # viewer at +x looking -x sees +y to the right
  l, r = (a0, a1) if left_to_right else (a1, a0)
  ps = [P(l, z0), P(r, z0), P(r, z1), P(l, z1)]
  if atlas:
    aquad(m, ps, atlas, col, out=n)
  else:
    uvs = [(p_a / tile, -z / tile) for p_a, z in ((l, z0), (r, z0), (r, z1), (l, z1))] if tile else None
    m.quad(ps, col, uvs, out=n)


def _facade(M, axis, c, a0, a1, out, z0, z1, ops, band=0.42):
  """Outer skin of an upper-floor wall: boards below, plaster band at the top, lit windows.
  ops: (s0, s1, sill, head, atlas) with sill/head absolute z."""
  zb = z1 - band
  ops = sorted(ops)
  pos = a0
  for s0, s1, sill, head, cell in ops:
    _wq(M["boards"], axis, c, pos, s0, z0, zb, out, tile=1.2)
    if sill > z0:
      _wq(M["boards"], axis, c, s0, s1, z0, sill, out, tile=1.2)
    if head < zb:
      _wq(M["boards"], axis, c, s0, s1, head, zb, out, tile=1.2)
    # lit fill, split into panels about 0.9 m wide
    npan = max(1, round((s1 - s0) / 0.9))
    for k in range(npan):
      q0 = s0 + (s1 - s0) * k / npan
      q1 = s0 + (s1 - s0) * (k + 1) / npan
      _wq(M["glow"], axis, c, q0, q1, sill, min(head, zb), out, atlas=cell)
    # frame (proud of the skin)
    t0, t1 = (c, c + out * 0.035)
    lo_t, hi_t = min(t0, t1), max(t0, t1)
    def bx(a_0, a_1, z_0, z_1):
      if axis == "x":
        M["timber"].box((a_0, lo_t, z_0), (a_1, hi_t, z_1), (255, 255, 255, 255), 1.0)
      else:
        M["timber"].box((lo_t, a_0, z_0), (hi_t, a_1, z_1), (255, 255, 255, 255), 1.0)
    bx(s0 - 0.05, s1 + 0.05, head, head + 0.06)
    bx(s0 - 0.05, s1 + 0.05, sill - 0.05, sill)
    for k in range(npan + 1):
      a = s0 + (s1 - s0) * k / npan
      bx(a - 0.025, a + 0.025, sill, head)
    pos = s1
  _wq(M["boards"], axis, c, pos, a1, z0, zb, out, tile=1.2)
  _wq(M["plaster"], axis, c, a0, a1, zb, z1, out)
  # corner posts and the band beam
  t0, t1 = (c, c + out * 0.05)
  lo_t, hi_t = min(t0, t1), max(t0, t1)
  for a in (a0, a1):
    if axis == "x":
      M["timber"].box((a - 0.07, lo_t, z0), (a + 0.07, hi_t, z1), (255, 255, 255, 255), 1.0)
    else:
      M["timber"].box((lo_t, a - 0.07, z0), (hi_t, a + 0.07, z1), (255, 255, 255, 255), 1.0)
  if axis == "x":
    M["timber"].box((a0, lo_t, zb - 0.05), (a1, hi_t, zb), (255, 255, 255, 255), 1.0)
  else:
    M["timber"].box((lo_t, a0, zb - 0.05), (hi_t, a1, zb), (255, 255, 255, 255), 1.0)


def _slab(M, pts, th=0.1, fascia=(0,), roof="roof", tile=0.9, soffit_tile=0.6):
  """Roof plane from 4 corner points (eave-left, eave-right, top-right, top-left): tiled top, timber
  underside offset by th, fascia boards on the listed edges (0 = eave edge, 1 = right, 3 = left)."""
  P = [np.asarray(p, float) for p in pts]
  n = np.cross(P[1] - P[0], P[3] - P[0])
  n /= np.linalg.norm(n)
  if n[2] < 0:
    n = -n
  ax = (P[1] - P[0]) / np.linalg.norm(P[1] - P[0])
  up = np.cross(n, ax)
  uv = [(float(np.dot(p, ax)) / tile, float(np.dot(p, up)) / tile) for p in P]
  M[roof].quad([tuple(p) for p in P], (255, 255, 255, 255), uv, out=tuple(n))
  Q = [p - np.array([0, 0, th]) for p in P]
  uvs = [(float(np.dot(p, ax)) / soffit_tile, float(np.dot(p, up)) / soffit_tile) for p in P]
  M["soffit"].quad([tuple(q) for q in Q], (255, 255, 255, 255), uvs, out=tuple(-n))
  for e in fascia:
    a, b = e, (e + 1) % 4
    out = np.cross(P[b] - P[a], n)
    M["fascia"].quad([tuple(Q[a]), tuple(Q[b]), tuple(P[b]), tuple(P[a])], (255, 255, 255, 255), out=tuple(out))


def _gable_tri(M, x, ya, yb, zb, yc, zt, out):
  """Vertical gable triangle at x (white plaster with a timber grid), facing (out, 0, 0)."""
  m = M["plaster"]
  ps = [(x, ya, zb), (x, yb, zb), (x, yc, zt)]
  i0 = len(m.P)
  for p in ps:
    m.v(p, (0, 0), (255, 255, 255, 255))
  nrm = np.cross(np.subtract(ps[1], ps[0]), np.subtract(ps[2], ps[0]))
  m.I += [i0, i0 + 1, i0 + 2] if nrm[0] * out > 0 else [i0, i0 + 2, i0 + 1]
  t0, t1 = sorted((x, x + out * 0.04))
  tm = M["timber"]
  tm.box((t0, ya, zb), (t1, yb, zb + 0.12), (255, 255, 255, 255), 1.0)
  for k in range(1, 6):
    y = ya + (yb - ya) * k / 6
    h = (zt - zb) * (1 - abs(y - yc) / (yc - ya))
    if h > 0.15:
      tm.box((t0, y - 0.025, zb + 0.12), (t1, y + 0.025, zb + h - 0.05), (255, 255, 255, 255), 1.0)
  zm = zb + (zt - zb) * 0.45
  half = (yc - ya) * (1 - 0.45)
  tm.box((t0, yc - half, zm - 0.03), (t1, yc + half, zm + 0.03), (255, 255, 255, 255), 1.0)


def build_shell(d: Path, D: dict) -> None:
  d.mkdir(parents=True, exist_ok=True)
  XL, XR, YF, YB, X2R, Y2F = D["XL"], D["XR"], D["YF"], D["YB"], D["X2R"], D["Y2F"]
  F2_, H2, SLAB0, TE = D["F2"], D["H2"], D["SLAB0"], D["TE"]
  YENG = D["YENG"]
  M = Loc()
  o = 0.03  # skin offset outside the MJCF wall faces (no coplanar faces when both draw)
  ztop = F2_ + H2 + 0.1

  # ---------------------------------------------------------------- upper-floor skin
  xa, xb = XL - TE - o, X2R + TE + o
  ya, yb = Y2F - TE - o, YB + TE + o
  z0 = SLAB0
  zw = lambda h: F2_ + h
  front_bays = [XL, D["XST"], -4.5, -2.7, D["XB12"], 1.2, 3.3, X2R]
  ops = []
  for i, (p0, p1) in enumerate(zip(front_bays, front_bays[1:])):
    if i == 0:
      continue  # stair well: solid wall
    ops.append((p0 + 0.08, p1 - 0.08, zw(0.05), zw(2.1), {2: "shoji_dim", 5: "shoji_dim", 3: "shoji", 6: "shoji"}.get(i, "window_lit")))
  _facade(M, "x", ya, xa, xb, -1, z0, ztop, ops)
  _facade(M, "x", yb, xa, xb, 1, z0, ztop, [(-6.3, -3.6, zw(0.8), zw(1.9), "shoji"), (-1.35, -0.45, zw(1.45), zw(1.95), "window_lit"),
                                            (1.2, 4.5, zw(0.8), zw(1.9), "window_lit")])
  _facade(M, "y", xa, ya, yb, -1, z0, ztop, [(6.3, 8.1, zw(0.8), zw(1.9), "shoji")])
  _facade(M, "y", xb, ya, yb, 1, z0, ztop, [(2.25, 3.75, zw(0.8), zw(1.9), "window_lit"), (6.6, 8.1, zw(0.8), zw(1.9), "shoji")])

  # ---------------------------------------------------------------- balcony (deck, fascia, railing) as seen from outside
  by0 = YF + 0.06
  M["deck"].box((XL - TE, YF - TE - o, F2_ + 0.035), (X2R + TE, ya, F2_ + 0.05), (255, 255, 255, 255), 1.2, faces="Z")
  M["timber"].box((XL - TE - o, YF - TE - o - 0.02, SLAB0 - 0.02), (X2R + TE + o, YF - TE - o, F2_ + 0.06), (255, 255, 255, 255), 1.0,
                  faces="yxXz")
  ry = YF + 0.08 - 0.03
  rail = M["timber"]
  for (p, q) in (((XL, ry), (X2R, ry)), ((XL - 0.03, ry), (XL - 0.03, ya)), ((X2R + 0.03, ry), (X2R + 0.03, ya))):
    x0_, y0_ = min(p[0], q[0]) - 0.045, min(p[1], q[1]) - 0.045
    x1_, y1_ = max(p[0], q[0]) + 0.045, max(p[1], q[1]) + 0.045
    rail.box((x0_, y0_, F2_ + 0.83), (x1_, y1_, F2_ + 0.9), (255, 255, 255, 255), 1.0)
    rail.box((x0_, y0_, F2_ + 0.05), (x1_, y1_, F2_ + 0.12), (255, 255, 255, 255), 1.0)
    L_ = math.hypot(q[0] - p[0], q[1] - p[1])
    nb = max(2, int(L_ / 0.24))
    for i in range(nb + 1):
      t = i / nb
      x, y = p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t
      w = 0.05 if i % 8 == 0 else 0.017
      rail.box((x - w, y - w, F2_ + 0.05), (x + w, y + w, F2_ + 0.85 + (0.12 if i % 8 == 0 else 0)), (255, 255, 255, 255), 1.0)

  # ---------------------------------------------------------------- main irimoya roof
  ov, p = 0.95, math.tan(math.radians(27))
  zwl = ztop  # roof meets the wall line here
  xe0, xe1 = xa - ov, xb + ov
  ye0, ye1 = ya - ov, yb + ov
  yc, half = (ya + yb) / 2, (yb - ya) / 2
  ze = zwl - ov * p
  zr = zwl + half * p
  gi = 1.6
  zg = ze + gi * p
  xg0, xg1 = xe0 + gi, xe1 - gi
  _slab(M, [(xe0, ye0, ze), (xe1, ye0, ze), (xg1, ye0 + gi, zg), (xg0, ye0 + gi, zg)], fascia=(0,))
  _slab(M, [(xe1, ye1, ze), (xe0, ye1, ze), (xg0, ye1 - gi, zg), (xg1, ye1 - gi, zg)], fascia=(0,))
  _slab(M, [(xe0, ye1, ze), (xe0, ye0, ze), (xg0, ye0 + gi, zg), (xg0, ye1 - gi, zg)], fascia=(0,))
  _slab(M, [(xe1, ye0, ze), (xe1, ye1, ze), (xg1, ye1 - gi, zg), (xg1, ye0 + gi, zg)], fascia=(0,))
  lift, ext = 0.07, 0.4
  ys0 = ye0 + gi - 0.25
  zs0 = ze + (gi - 0.25) * p + lift
  _slab(M, [(xg0 - ext, ys0, zs0), (xg1 + ext, ys0, zs0), (xg1 + ext, yc, zr + lift), (xg0 - ext, yc, zr + lift)], fascia=(0, 1, 3))
  ys1 = ye1 - gi + 0.25
  _slab(M, [(xg1 + ext, ys1, zs0), (xg0 - ext, ys1, zs0), (xg0 - ext, yc, zr + lift), (xg1 + ext, yc, zr + lift)], fascia=(0, 1, 3))
  _gable_tri(M, xg0, ye0 + gi, ye1 - gi, zg, yc, zr, -1)
  _gable_tri(M, xg1, ye0 + gi, ye1 - gi, zg, yc, zr, 1)
  ridge = M["ridge"]
  c = (255, 255, 255, 255)
  ridge.box((xg0 - ext - 0.05, yc - 0.18, zr + lift - 0.05), (xg1 + ext + 0.05, yc + 0.18, zr + lift + 0.3), c)
  ridge.box((xg0 - ext - 0.05, yc - 0.12, zr + lift + 0.3), (xg1 + ext + 0.05, yc + 0.12, zr + lift + 0.38), c)
  for xx in (xg0 - ext - 0.12, xg1 + ext - 0.24):
    ridge.box((xx, yc - 0.24, zr + lift - 0.05), (xx + 0.36, yc + 0.24, zr + lift + 0.62), c)  # onigawara
  for (x0_, y0_), (x1_, y1_) in (((xe0, ye0), (xg0, ye0 + gi)), ((xe1, ye0), (xg1, ye0 + gi)), ((xe0, ye1), (xg0, ye1 - gi)),
                                 ((xe1, ye1), (xg1, ye1 - gi))):
    ridge.beam((x0_, y0_, ze + 0.06), (x1_, y1_, zg + 0.06), 0.1, c, 0.08)
  for xx in (xg0, xg1):
    ridge.beam((xx, ye0 + gi, zg + 0.06), (xx, ye1 - gi, zg + 0.06), 0.08, c)
  # bargeboards (hafu) under the gable roof edges, with a hanging gegyo at the apex
  for xx in (xg0 - ext, xg1 + ext):
    for (ys, yt) in ((ys0, yc), (ys1, yc)):
      M["fascia"].beam((xx, ys, zs0 - 0.12), (xx, yt, zr + lift - 0.06), 0.05, c, 0.12)
    M["fascia"].box((xx - 0.05, yc - 0.18, zr + lift - 0.55), (xx + 0.05, yc + 0.18, zr + lift - 0.05), c)

  # ---------------------------------------------------------------- lower roofs
  # front lean-to over the engawa and the genkan, tucked under the balcony slab edge
  yt, zt_ = YF - 0.06, SLAB0 - 0.015
  ye_, zel = YENG - 0.6, 2.22
  _slab(M, [(XL - 0.75, ye_, zel), (XR + 0.75, ye_, zel), (XR + 0.75, yt, zt_), (XL - 0.75, yt, zt_)], th=0.08, fascia=(0, 1, 3))
  for k in range(int((XR - XL + 1.5) / 0.45) + 1):  # rafters under the eave
    xx = XL - 0.75 + 0.45 * k
    M["soffit"].beam((xx, ye_ + 0.02, zel - 0.1), (xx, yt, zt_ - 0.1), 0.025, c, 0.03)
  # east lean-to over the single-storey strip
  xw, ztw = X2R + TE + o, 3.6
  xe_, zee = XR + 0.75, 2.67
  ys_e0, ys_e1 = YF - 0.3, YB + 0.75
  _slab(M, [(xe_, ys_e1, zee), (xe_, ys_e0, zee), (xw, ys_e0, ztw), (xw, ys_e1, ztw)], th=0.1, fascia=(0, 1, 3))
  for yy, out in ((ys_e0 + 0.002, -1), (ys_e1 - 0.002, 1)):  # close the ends under the roof
    m = M["boards"]
    pts = [(xw, yy, SLAB0), (XR + TE, yy, SLAB0), (XR + TE, yy, ztw - (XR + TE - xw) * (ztw - zee) / (xe_ - xw) - 0.1), (xw, yy, ztw - 0.1)]
    m.quad(pts, c, [(pp[0] / 1.2, -pp[2] / 1.2) for pp in pts], out=(0, out, 0))
  # pent roofs (hisashi) where the two floors share a wall: back and west
  zh0, zh1, dh = 3.35, 2.98, 0.75
  _slab(M, [(xw, yb + dh, zh1), (XL - TE - dh, yb + dh, zh1), (XL - TE - dh, yb, zh0), (xw, yb, zh0)], th=0.08, fascia=(0, 1))
  _slab(M, [(xa - dh, yb + dh, zh1), (xa - dh, YF - 0.06, zh1), (xa, YF - 0.06, zh0), (xa, yb, zh0)], th=0.08, fascia=(0, 1))

  images = ["../../../textures/wood_dark/albedo.jpg", "../tex/kawara.jpg", "../tex/kawara_n.png", "../tex/boards.jpg", "../tex/atlas.png"]
  mats = {
    "roof": material("kawara", "#2f6f55", 0.28, tex=1, ntex=2, nscale=1.5),
    "ridge": material("ridge", "#234a3a", 0.3),
    "soffit": material("soffit", "#9a7454", 0.85, tex=0),
    "fascia": material("fascia", "#5a3e2a", 0.8, tex=0),
    "timber": material("shell_timber", "#6e4a32", 0.8, tex=0),
    "boards": material("boards", "#a07a58", 0.85, tex=3),
    "plaster": material("plaster", "#ece6d8", 0.9),
    "deck": material("deck", "#8a6446", 0.8, tex=0),
    "glow": material("shell_glow", "#ffffff", 0.8, tex=4, emissive="#ffd9a0", etex=4, estr=1.3),
  }
  for k in mats:
    mats[k]["_novc"] = True
  prims = [(M.m[k], mats[k]) for k in M.m]
  size = write_gltf(d / "shell.gltf", prims, images)
  print(f"  shell: {size / 1e6:.2f} MB")
