"""The city around the hotel_room scene: a dense Tokyo district at blue hour, with the hotel on the
corner of a big scramble crossing (Shibuya-like, but generic: invented shop words, no brands, no real
buildings). Everything here is original procedural work (CC0).

Writes ``<out>/district.gltf`` (+ ``.bin`` and ``textures/``): ONE glTF prop with ~8 draw calls.

* Ground: asphalt roads with lane lines, zebra crossings (straight + the scramble diagonals) and stop
  lines; raised paving sidewalks with kerbs; a pocket park with a fountain, a station-square plaza
  and a bigger park further out; a far street-grid plane (night streets texture) to the horizon.
* Buildings: merged boxes with a world-scaled facade atlas (8 styles: hotel, glass office, ribbon
  windows, tiled mixed-use, dark fins, residential balconies, lit shopfronts, plain) on every face,
  per-building tints (vertex colours), lit windows in the emissive map, rooftop plant, beacons.
* Our hotel: a podium with a roof garden and a tower whose facade wraps the cut-open guest floor
  (skins round the neighbour rooms, holes for the room window and the corridor end window).
* Life: blade signs, rooftop billboards and big screens (invented words), cars and buses waiting at
  the scramble while a crowd crosses, street lamps, traffic signals, street trees (winter
  illumination on the avenue).

Frame: hotel_room's unshifted frame (room x 0..4.2, y 0..9, floor z = 0; +y = out of the window);
hotel_room.py places the prop at (OX, OY, 0). glTF is y-up: (x, y, z) -> (x, z, -y).
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from tokyo_assets import street_texture  # read-only reuse: tileable night street grid (far ground)

GROUND = -40.0  # street level (the guest floor is ~12 storeys up)
CURB = 0.18  # sidewalk / block slab height
SW = 4.5  # sidewalk width along roads >= 10 m wide
R = 250.0  # half size of the detailed district (beyond: far blocks on a textured street plane)
SCR = (35.0, 36.0)  # scramble crossing centre
SCR_BOX = (24.0, 24.0, 46.0, 48.0)
PLATE = (-2.55, -10.4, 10.6, 9.2)  # guest floor plate (hotel_room PLATE)
FLOOR_H = 2.7
PODIUM = (-8.0, -18.0, 17.0, 13.0)
PODIUM_H = 16.0

# roads: (centre, width). X_ROADS run along y (constant x), Y_ROADS run along x (constant y).
X_ROADS = [(-232, 12), (-172, 10), (-112, 12), (-75, 7), (-40, 12), (35, 22), (70, 7), (105, 14), (140, 7),
           (172, 12), (232, 12)]
Y_ROADS = [(-232, 12), (-190, 12), (-125, 10), (-95, 7), (-62, 12), (-32, 7), (36, 24), (78, 7), (112, 12),
           (150, 7), (190, 14), (232, 12)]

PARKS = {  # name: (x0, y0, x1, y1)
  "pocket": (-29.5, 52.5, -6.0, 73.3),  # across the avenue, front-left of the window
  "square": (50.5, 1.0, 65.3, 19.5),  # station-square plaza at the scramble's SE corner
  "park": (-101.5, 122.5, -50.5, 178.5),  # a real park further out (covers two lanes)
}
RESERVED = [  # no generated buildings here (hotel complex, feature buildings)
  (-9.5, -19.5, 19.5, 19.5),
  (-4.0, 52.5, 19.5, 73.3),
  (50.5, 52.5, 65.3, 73.3),
  (50.5, -27.3, 65.3, -1.0),
  (74.7, 52.5, 93.5, 73.3),
]

# ---------------------------------------------------------------------------------------------
# facade atlas: 8 vertical bands (styles) of 16 bays x 32 storeys, 16 x 32 px per cell
# ---------------------------------------------------------------------------------------------
NB, NS, CW, CH = 16, 32, 16, 32
NBANDS = 8
TEX_W, TEX_H = NBANDS * NB * CW, NS * CH  # 2048 x 1024
STY = {  # band: (bay width m, storey height m)
  0: (1.5, 3.05),  # hotel: punched windows, warm rooms
  1: (1.6, 3.8),  # glass office curtain wall
  2: (1.6, 3.6),  # ribbon windows on concrete
  3: (1.3, 3.3),  # tiled mixed-use ("zakkyo") building, bars and shops upstairs
  4: (1.4, 4.0),  # dark glass with vertical fins
  5: (1.5, 3.0),  # residential with balconies
  6: (2.5, 4.5),  # lit shopfronts (ground floor only)
  7: (2.0, 3.4),  # plain concrete, few windows
}

WARM = [(255, 190, 115), (255, 206, 140), (255, 222, 172), (250, 176, 100), (255, 236, 205)]
COOL = [(196, 218, 255), (222, 234, 255), (240, 246, 255)]
BAR = [(255, 90, 170), (90, 220, 255), (170, 110, 255), (255, 120, 80), (120, 255, 170)]


def facade_textures(tex_dir: Path, seed: int = 7) -> None:
  rng = random.Random(seed)
  nrng = np.random.default_rng(seed)
  base = np.zeros((TEX_H, TEX_W, 3), np.float32)
  emit = np.zeros((TEX_H, TEX_W, 3), np.float32)

  def cell(b, i, j):
    """(x0, y0) of bay i, storey j (j = 0 is the TOP row of the image)."""
    return b * NB * CW + i * CW, j * CH

  def lit(col, k=1.0):
    return np.array(col, np.float32) * k

  def window(b, i, j, x0, x1, y0, y1, glass, light):
    cx, cy = cell(b, i, j)
    base[cy + y0:cy + y1, cx + x0:cx + x1] = glass
    if light is not None:
      h = y1 - y0
      grad = np.linspace(1.0, 0.72, h, dtype=np.float32)[:, None, None]  # ceiling light: brighter on top
      emit[cy + y0:cy + y1, cx + x0:cx + x1] = light[None, None, :] * grad
      if rng.random() < 0.35:  # furniture / curtain silhouette low in the window
        yy = cy + y1 - max(2, h // 3)
        xa = cx + x0 + rng.randint(0, max(0, x1 - x0 - 4))
        emit[yy:cy + y1, xa:xa + rng.randint(2, 6)] *= 0.35

  for b in range(NBANDS):
    bx = b * NB * CW
    band = (slice(None), slice(bx, bx + NB * CW))
    if b == 0:  # hotel
      base[band] = (196, 186, 170)
      for j in range(NS):
        for i in range(NB):
          on = rng.random() < 0.55
          window(b, i, j, 3, 13, 6, 25, (36, 44, 58), lit(rng.choice(WARM), rng.uniform(0.6, 1.0)) if on else None)
          cx, cy = cell(b, i, j)
          base[cy + 28:cy + 32, cx:cx + CW] = (172, 162, 148)  # floor band
    elif b == 1:  # glass office
      base[band] = (40, 54, 70)
      for j in range(NS):
        floor_on = rng.random() < 0.5
        fcol = rng.choice(COOL + WARM[2:])
        for i in range(NB):
          on = floor_on and rng.random() < 0.85 or (not floor_on and rng.random() < 0.12)
          col = fcol if floor_on else rng.choice(COOL + WARM)
          window(b, i, j, 1, 16, 7, 32, (44, 60, 78), lit(col, rng.uniform(0.55, 0.95)) if on else None)
          cx, cy = cell(b, i, j)
          base[cy:cy + 7, cx:cx + CW] = (28, 34, 44)  # spandrel
          base[cy:cy + CH, cx:cx + 1] = (70, 78, 88)  # mullion
    elif b == 2:  # ribbon windows
      base[band] = (178, 176, 170)
      for j in range(NS):
        floor_on = rng.random() < 0.35
        fcol = rng.choice(COOL + WARM)
        for i in range(NB):
          on = floor_on and rng.random() < 0.9 or rng.random() < 0.2
          window(b, i, j, 0, 16, 10, 25, (40, 50, 62), lit(fcol if floor_on else rng.choice(COOL + WARM), rng.uniform(0.55, 0.95)) if on else None)
          cx, cy = cell(b, i, j)
          base[cy + 10:cy + 25, cx:cx + 1] = (120, 124, 128)
    elif b == 3:  # tiled mixed-use
      base[band] = (188, 176, 160)
      for j in range(NS):
        for i in range(NB):
          r = rng.random()
          light = None
          if r < 0.45:
            light = lit(rng.choice(WARM + COOL), rng.uniform(0.6, 1.0))
          elif r < 0.6:
            light = lit(rng.choice(BAR), rng.uniform(0.6, 0.95))
          window(b, i, j, 2, 14, 8, 23, (38, 42, 52), light)
          cx, cy = cell(b, i, j)
          base[cy + 26:cy + 28, cx:cx + CW] = (160, 148, 132)
    elif b == 4:  # dark glass with fins
      base[band] = (34, 38, 46)
      for j in range(NS):
        floor_on = rng.random() < 0.3
        for i in range(NB):
          on = (floor_on and rng.random() < 0.8) or rng.random() < 0.25
          window(b, i, j, 3, 16, 3, 30, (30, 40, 54), lit(rng.choice(COOL + WARM), rng.uniform(0.5, 0.9)) if on else None)
          cx, cy = cell(b, i, j)
          base[cy:cy + CH, cx:cx + 3] = (96, 100, 106)
    elif b == 5:  # residential with balconies
      base[band] = (214, 210, 202)
      for j in range(NS):
        for i in range(NB):
          on = rng.random() < 0.5
          window(b, i, j, 2, 14, 5, 22, (40, 46, 56), lit(rng.choice(WARM), rng.uniform(0.55, 0.95)) if on else None)
          cx, cy = cell(b, i, j)
          base[cy + 22:cy + 27, cx:cx + CW] = (150, 156, 160)  # balcony railing (frosted)
          emit[cy + 22:cy + 27, cx:cx + CW] *= 0.0
          base[cy + 27:cy + 32, cx:cx + CW] = (228, 226, 220)  # balcony slab edge
          if i % 4 == 0:
            base[cy:cy + 32, cx:cx + 1] = (180, 176, 170)  # unit divider
    elif b == 6:  # shopfronts: each row is a different street of shops
      base[band] = (60, 58, 56)
      for j in range(NS):
        i = 0
        while i < NB:
          n = min(NB - i, rng.randint(2, 5))
          cx0, cy = cell(b, i, j)
          w = n * CW
          if rng.random() < 0.14:  # shuttered
            base[cy + 6:cy + 30, cx0 + 1:cx0 + w - 1] = (96, 96, 98)
            base[cy + 6:cy + 30:3, cx0 + 1:cx0 + w - 1] = (70, 70, 72)
          else:
            sign = np.array(rng.choice([(255, 255, 255), (255, 80, 60), (255, 210, 60), (60, 170, 255), (80, 220, 120),
                                        (255, 120, 190), (250, 150, 40)]), np.float32)
            base[cy + 1:cy + 8, cx0 + 1:cx0 + w - 1] = sign * 0.6
            emit[cy + 1:cy + 8, cx0 + 1:cx0 + w - 1] = sign * rng.uniform(0.75, 1.0)
            for _ in range(rng.randint(1, 3)):  # "lettering" blocks on the fascia
              lx = cx0 + rng.randint(3, max(4, w - 10))
              emit[cy + 3:cy + 6, lx:lx + rng.randint(3, 8)] = (30, 30, 30) if sign.mean() > 170 else (255, 255, 255)
            inside = np.array(rng.choice(WARM + COOL + [(255, 255, 255)]), np.float32) * rng.uniform(0.7, 1.0)
            base[cy + 9:cy + 30, cx0 + 1:cx0 + w - 1] = (60, 66, 72)
            emit[cy + 9:cy + 30, cx0 + 1:cx0 + w - 1] = inside
            for sx in range(cx0 + 1, cx0 + w - 1, rng.randint(5, 9)):  # mullions
              emit[cy + 9:cy + 30, sx:sx + 1] *= 0.25
            for sy in (cy + 16, cy + 22):  # shelves / goods
              emit[sy:sy + 2, cx0 + 2:cx0 + w - 2] *= 0.55
          base[cy + 30:cy + 32, cx0:cx0 + w] = (90, 88, 84)
          i += n
    else:  # plain concrete
      base[band] = (150, 150, 148)
      for j in range(NS):
        for i in range(NB):
          on = rng.random() < 0.3
          if i % 2 == 0:
            window(b, i, j, 5, 11, 10, 21, (44, 48, 56), lit(rng.choice(WARM + COOL), rng.uniform(0.5, 0.85)) if on else None)
  # weathering noise on the wall colour, kept off the glass
  noise = nrng.normal(0, 5.0, (TEX_H, TEX_W, 1)).astype(np.float32)
  streak = np.repeat(nrng.normal(0, 4.0, (1, TEX_W, 1)), TEX_H, axis=0).astype(np.float32)
  base = base + noise * 0.6 + streak
  tex_dir.mkdir(parents=True, exist_ok=True)
  Image.fromarray(np.clip(base, 0, 255).astype(np.uint8)).save(tex_dir / "facade_base.jpg", quality=70)
  Image.fromarray(np.clip(emit, 0, 255).astype(np.uint8)).save(tex_dir / "facade_emit.jpg", quality=80)


# ---------------------------------------------------------------------------------------------
# signs atlas (1024 x 1536): 8 vertical blade signs, 4 horizontal signs, 6 big-screen ads
# ---------------------------------------------------------------------------------------------
SIGN_V = ["カラオケ", "居酒屋", "ラーメン", "古着", "焼肉", "ゲーム", "ホテル", "喫茶"]
SIGN_H = ["CAFE & BAR", "ゲームセンター", "24H  OPEN", "ドラッグ", "カラオケ", "SALE 50%", "居酒屋 にぎわい", "VINTAGE 古着"]
HOTEL_SIGN = 6


def _font(names: list[str], size: int):
  for n in names:
    for root in ("C:/Windows/Fonts/", "/usr/share/fonts/opentype/noto/", "/usr/share/fonts/truetype/dejavu/"):
      try:
        return ImageFont.truetype(root + n, size)
      except OSError:
        continue
  return ImageFont.load_default()


JP = ["YuGothB.ttc", "msgothic.ttc", "NotoSansCJK-Bold.ttc"]
LAT = ["bahnschrift.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"]
IMPACT = ["impact.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"]


def _fit(d: ImageDraw.ImageDraw, text: str, names: list[str], size: int, max_w: float):
  while size > 10:
    f = _font(names, size)
    x0, _, x1, _ = d.textbbox((0, 0), text, font=f)
    if x1 - x0 <= max_w:
      return f
    size -= 4
  return _font(names, size)


def _grad(w, h, c0, c1, diag=False):
  t = np.linspace(0, 1, h, dtype=np.float32)[:, None]
  if diag:
    t = (t + np.linspace(0, 1, w, dtype=np.float32)[None, :]) / 2
  else:
    t = np.repeat(t, w, axis=1)
  a = np.array(c0, np.float32)[None, None] * (1 - t[..., None]) + np.array(c1, np.float32)[None, None] * t[..., None]
  return Image.fromarray(a.clip(0, 255).astype(np.uint8))


def _ads() -> list[Image.Image]:
  W, H = 512, 256
  out = []
  # 0 citrus soda
  im = _grad(W, H, (255, 150, 30), (255, 214, 80))
  d = ImageDraw.Draw(im)
  d.ellipse((330, 30, 520, 220), fill=(255, 120, 10))
  d.ellipse((370, 60, 420, 100), fill=(255, 200, 120))
  for k in range(14):
    x, y, r = 300 - k * 17 % 260, 30 + (k * 53) % 200, 5 + k % 4 * 3
    d.ellipse((x - r, y - r, x + r, y + r), outline=(255, 255, 255), width=3)
  d.text((26, 40), "MIKAN", font=_font(IMPACT, 84), fill=(255, 255, 255))
  d.text((26, 128), "SODA", font=_font(IMPACT, 84), fill=(140, 40, 0))
  d.text((30, 220), "みかんソーダ 新発売", font=_font(JP, 22), fill=(255, 255, 255))
  out.append(im)
  # 1 fashion season
  im = _grad(W, H, (220, 40, 140), (90, 30, 200), diag=True)
  d = ImageDraw.Draw(im)
  for k, x in enumerate((300, 370, 440)):
    h = 150 + k * 18
    d.rounded_rectangle((x, 250 - h, x + 52, 256), radius=22, fill=(30, 10, 50))
    d.ellipse((x + 8, 250 - h - 44, x + 44, 250 - h - 8), fill=(30, 10, 50))
  d.text((28, 50), "NEW", font=_font(LAT, 70), fill=(255, 255, 255))
  d.text((28, 122), "SEASON", font=_font(LAT, 58), fill=(255, 220, 245))
  d.text((30, 196), "25 AW  COLLECTION", font=_font(LAT, 22), fill=(255, 255, 255))
  out.append(im)
  # 2 night festival
  im = _grad(W, H, (10, 14, 48), (40, 20, 70))
  d = ImageDraw.Draw(im)
  for cx, cy, col in ((120, 90, (255, 90, 160)), (390, 70, (255, 210, 90)), (270, 150, (90, 220, 255))):
    for k in range(24):
      a = 2 * math.pi * k / 24
      d.line((cx + 12 * math.cos(a), cy + 12 * math.sin(a), cx + 62 * math.cos(a), cy + 62 * math.sin(a)), fill=col, width=3)
  f = _fit(d, "TOKYO NIGHT FES", LAT, 52, 470)
  d.text((256, 205), "TOKYO NIGHT FES", font=f, fill=(255, 255, 255), anchor="mm")
  out.append(im)
  # 3 phone
  im = _grad(W, H, (20, 190, 220), (20, 80, 170))
  d = ImageDraw.Draw(im)
  d.rounded_rectangle((330, 24, 450, 240), radius=18, fill=(15, 20, 30))
  d.rounded_rectangle((338, 34, 442, 230), radius=12, fill=(255, 140, 90))
  d.ellipse((350, 70, 430, 150), fill=(255, 220, 120))
  d.text((28, 60), "SORAMI", font=_font(LAT, 66), fill=(255, 255, 255))
  d.text((30, 140), "5G  ULTRA", font=_font(LAT, 40), fill=(220, 250, 255))
  d.text((30, 200), "あたらしい毎日へ", font=_font(JP, 26), fill=(255, 255, 255))
  out.append(im)
  # 4 ramen
  im = _grad(W, H, (200, 20, 20), (120, 0, 10))
  d = ImageDraw.Draw(im)
  d.pieslice((300, 60, 490, 250), 0, 180, fill=(250, 240, 230))
  d.ellipse((300, 130, 490, 190), fill=(220, 150, 60))
  for k in range(3):
    x = 350 + k * 40
    d.arc((x - 15, 20, x + 15, 120), 100, 260, fill=(255, 255, 255), width=4)
  d.text((30, 40), "ラーメン", font=_font(JP, 70), fill=(255, 255, 255))
  d.text((30, 140), "¥790", font=_font(IMPACT, 80), fill=(255, 220, 60))
  out.append(im)
  # 5 clock / weather panel
  im = _grad(W, H, (12, 24, 60), (8, 40, 90))
  d = ImageDraw.Draw(im)
  d.text((30, 26), "17:48", font=_font(LAT, 110), fill=(255, 255, 255))
  d.text((330, 50), "12°C", font=_font(LAT, 60), fill=(255, 210, 120))
  d.text((340, 126), "晴れ", font=_font(JP, 44), fill=(255, 255, 255))
  d.rectangle((0, 206, W, H), fill=(240, 180, 40))
  d.text((20, 231), "ニュース  ・  きょうの天気  ・  イベント情報", font=_font(JP, 24), fill=(20, 20, 30), anchor="lm")
  out.append(im)
  # 6 conveyor-belt sushi
  im = _grad(W, H, (245, 240, 228), (220, 210, 190))
  d = ImageDraw.Draw(im)
  d.rectangle((0, 180, W, 214), fill=(60, 60, 66))
  for k in range(6):
    x = 30 + k * 82
    d.ellipse((x, 150, x + 62, 190), fill=(250, 250, 250), outline=(180, 40, 40), width=4)
    d.rounded_rectangle((x + 12, 140, x + 50, 166), radius=10, fill=[(240, 110, 80), (250, 200, 80), (220, 60, 60)][k % 3])
  d.text((30, 30), "回転寿司", font=_font(JP, 64), fill=(160, 20, 20))
  d.text((340, 40), "¥120", font=_font(IMPACT, 70), fill=(20, 20, 20))
  out.append(im)
  # 7 concert tour (invented band)
  im = _grad(W, H, (8, 8, 20), (60, 10, 60))
  d = ImageDraw.Draw(im)
  for k in range(7):
    x = 40 + k * 70
    d.polygon([(x, 0), (x + 30, 0), (x + 90, 256), (x + 40, 256)], fill=(80 + k * 20, 30, 140))
  d.text((256, 90), "NEON BLOOM", font=_fit(d, "NEON BLOOM", LAT, 80, 470), fill=(255, 240, 255), anchor="mm")
  d.text((256, 170), "LIVE TOUR 2026", font=_font(LAT, 40), fill=(120, 230, 255), anchor="mm")
  out.append(im)
  return out


def signs_atlas(path: Path) -> dict:
  W, H = 1024, 2048
  img = Image.new("RGB", (W, H), (8, 8, 12))
  glow = Image.new("RGB", (W, H), (0, 0, 0))
  di, dg = ImageDraw.Draw(img), ImageDraw.Draw(glow)
  rects: dict[str, list] = {"v": [], "h": [], "s": []}
  cols = [(255, 60, 150), (60, 230, 255), (255, 70, 60), (255, 200, 60), (170, 90, 255), (80, 255, 140),
          (255, 255, 255), (255, 120, 40)]

  def uvr(box):
    return (box[0] / W, box[1] / H, box[2] / W, box[3] / H)

  for i, t in enumerate(SIGN_V):
    box = (i * 128, 0, (i + 1) * 128, 512)
    x0, y0, x1, y1 = box
    col = cols[i % len(cols)]
    lightbox = i % 2 == 0 or i == HOTEL_SIGN
    chars = list(t)
    step = (y1 - y0 - 40) / max(len(chars), 1)
    f = _font(JP, min(96, int(step * 0.82)))
    if lightbox:
      bg = col if i != HOTEL_SIGN else (250, 246, 236)
      fg = (255, 255, 255) if sum(bg) < 520 else (20, 20, 26)
      if i == HOTEL_SIGN:
        fg = (150, 30, 30)
      di.rectangle((x0 + 6, y0 + 6, x1 - 6, y1 - 6), fill=bg)
      di.rectangle((x0 + 6, y0 + 6, x1 - 6, y1 - 6), outline=tuple(int(c * 0.6) for c in bg), width=4)
      for k, ch in enumerate(chars):
        di.text(((x0 + x1) / 2, y0 + 20 + step * (k + 0.5)), ch, font=f, fill=fg, anchor="mm")
    else:
      di.rectangle((x0 + 6, y0 + 6, x1 - 6, y1 - 6), fill=tuple(int(c * 0.1) for c in col))
      for d in (di, dg):
        d.rectangle((x0 + 12, y0 + 12, x1 - 12, y1 - 12), outline=col, width=5)
        for k, ch in enumerate(chars):
          d.text(((x0 + x1) / 2, y0 + 20 + step * (k + 0.5)), ch, font=f, fill=col, anchor="mm")
    rects["v"].append(uvr(box))
  for i, t in enumerate(SIGN_H):
    x0, y0 = (i % 2) * 512, 512 + (i // 2) * 128
    box = (x0, y0, x0 + 512, y0 + 128)
    col = cols[(i * 3 + 1) % len(cols)]
    f = _fit(di, t, JP if any(ord(c) > 255 for c in t) else LAT, 80, 440)
    if i % 2:
      di.rectangle((x0 + 6, y0 + 6, x0 + 506, y0 + 122), fill=col)
      di.text((x0 + 256, y0 + 64), t, font=f, fill=(255, 255, 255) if sum(col) < 520 else (20, 20, 26), anchor="mm")
    else:
      di.rectangle((x0 + 6, y0 + 6, x0 + 506, y0 + 122), fill=tuple(int(c * 0.1) for c in col))
      for d in (di, dg):
        d.rectangle((x0 + 12, y0 + 12, x0 + 500, y0 + 116), outline=col, width=5)
        d.text((x0 + 256, y0 + 64), t, font=f, fill=col, anchor="mm")
    rects["h"].append(uvr(box))
  for i, ad in enumerate(_ads()):
    x0, y0 = (i % 2) * 512, 1024 + (i // 2) * 256
    img.paste(ad, (x0, y0))
    di.rectangle((x0, y0, x0 + 511, y0 + 255), outline=(10, 10, 12), width=4)
    rects["s"].append(uvr((x0 + 4, y0 + 4, x0 + 508, y0 + 252)))
  halo = glow.filter(ImageFilter.GaussianBlur(8))
  out = np.clip(np.asarray(img, np.float32) + np.asarray(halo, np.float32) * 0.8, 0, 255).astype(np.uint8)
  path.parent.mkdir(parents=True, exist_ok=True)
  Image.fromarray(out).save(path, quality=86)
  return rects


def asphalt_texture(path: Path, n: int = 256, seed: int = 1) -> None:
  rng = np.random.default_rng(seed)
  a = 70 + rng.normal(0, 10, (n, n))
  low = np.array(Image.fromarray(((rng.normal(0, 1, (8, 8)) * 30) + 128).clip(0, 255).astype(np.uint8)).resize((n, n), Image.BICUBIC), np.float32)
  a += (low - 128) * 0.25
  specks = rng.random((n, n)) < 0.02
  a[specks] += 40
  img = np.stack([a, a, a * 1.04], axis=-1)
  Image.fromarray(img.clip(0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.5)).save(path, quality=80)


def paving_texture(path: Path, n: int = 256, seed: int = 2) -> None:
  """4 m tile of 0.5 m granite-grey pavers (32 px each)."""
  rng = np.random.default_rng(seed)
  img = np.zeros((n, n, 3), np.float32)
  for i in range(8):
    for j in range(8):
      t = rng.uniform(-14, 14)
      img[j * 32:(j + 1) * 32, i * 32:(i + 1) * 32] = (150 + t, 147 + t, 140 + t)
  img += rng.normal(0, 6, (n, n, 1))
  img[::32, :] = (92, 90, 86)
  img[:, ::32] = (92, 90, 86)
  Image.fromarray(img.clip(0, 255).astype(np.uint8)).save(path, quality=80)


# ---------------------------------------------------------------------------------------------
# meshes + glTF writer
# ---------------------------------------------------------------------------------------------

def _cross(a, b):
  return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _sub(a, b):
  return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


class Mesh:
  """Positions + optional UVs + optional RGBA8 colours. No normals: the loader flat-shades."""

  def __init__(self, uv: bool = False, color: bool = False) -> None:
    self.P: list = []
    self.U: list | None = [] if uv else None
    self.C: list | None = [] if color else None
    self.I: list = []

  def _add(self, p, uv=None, c=None) -> int:
    self.P.append(p)
    if self.U is not None:
      self.U.append(uv or (0.0, 0.0))
    if self.C is not None:
      self.C.append(c or (255, 255, 255, 255))
    return len(self.P) - 1

  def quad(self, ps, uvs=None, c=None, out=None) -> None:
    uvs = uvs or [None] * 4
    if out is not None:
      n = _cross(_sub(ps[1], ps[0]), _sub(ps[3], ps[0]))
      if n[0] * out[0] + n[1] * out[1] + n[2] * out[2] < 0:
        ps, uvs = ps[::-1], uvs[::-1]
    b = len(self.P)
    for p, uv in zip(ps, uvs):
      self._add(p, uv, c)
    self.I += [b, b + 1, b + 2, b, b + 2, b + 3]

  BOX_FACES = {"z": (0, 3, 2, 1), "Z": (4, 5, 6, 7), "y": (0, 1, 5, 4), "Y": (3, 7, 6, 2), "x": (0, 4, 7, 3),
               "X": (1, 2, 6, 5)}

  def box(self, lo, hi, c, faces: str = "xXyYZ") -> None:
    """Axis-aligned box; by default without the (never seen) bottom face. Only used corners are stored."""
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    if x1 <= x0 or y1 <= y0 or z1 <= z0:
      return
    corners = ((x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0), (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1))
    vid: dict[int, int] = {}
    for f in faces:
      q = []
      for k in self.BOX_FACES[f]:
        if k not in vid:
          vid[k] = self._add(corners[k], None, c)
        q.append(vid[k])
      self.I += [q[0], q[1], q[2], q[0], q[2], q[3]]

  def flat(self, x0, y0, x1, y1, z, c, uvscale=None) -> None:
    uv = None
    if uvscale:
      uv = [(x0 / uvscale, y0 / uvscale), (x1 / uvscale, y0 / uvscale), (x1 / uvscale, y1 / uvscale), (x0 / uvscale, y1 / uvscale)]
    self.quad([(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)], uv, c)

  def ico(self, ctr, r, c, rng, squash=0.85, jitter=0.14) -> None:
    t = (1 + 5 ** 0.5) / 2
    vs = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1),
          (-t, 0, -1), (-t, 0, 1)]
    fs = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
          (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    b = len(self.P)
    norm = math.sqrt(1 + t * t)
    pts = []
    for (x, y, z) in vs:  # icosahedron in (x, y, z) with y and z swapped so a vertex is not on top
      k = r * (1 + rng.uniform(-jitter, jitter)) / norm
      p = (ctr[0] + x * k, ctr[1] + z * k, ctr[2] + y * k * squash)
      pts.append(p)
      self._add(p, None, c)
    for f in fs:
      p0, p1, p2 = (pts[i] for i in f)
      n = _cross(_sub(p1, p0), _sub(p2, p0))
      cen = ((p0[0] + p1[0] + p2[0]) / 3 - ctr[0], (p0[1] + p1[1] + p2[1]) / 3 - ctr[1], (p0[2] + p1[2] + p2[2]) / 3 - ctr[2])
      if n[0] * cen[0] + n[1] * cen[1] + n[2] * cen[2] < 0:
        f = (f[0], f[2], f[1])
      self.I += [b + f[0], b + f[1], b + f[2]]


def write_gltf(path: Path, prims: list[tuple[Mesh, dict]], images: list[tuple[str, int]], samplers: list[dict]) -> int:
  """prims: (mesh, material); images: (uri, sampler index) -> texture i. Returns .bin size."""
  path.parent.mkdir(parents=True, exist_ok=True)
  buf = bytearray()
  views, accs, prim_js, mats = [], [], [], []

  def add(arr: np.ndarray, comp: int, typ: str, target: int, minmax: bool = False, normalized: bool = False) -> int:
    while len(buf) % 4:
      buf.append(0)
    data = arr.tobytes()
    views.append({"buffer": 0, "byteOffset": len(buf), "byteLength": len(data), "target": target})
    buf.extend(data)
    a = {"bufferView": len(views) - 1, "componentType": comp, "count": int(arr.shape[0]), "type": typ}
    if normalized:
      a["normalized"] = True
    if minmax:
      a["min"] = arr.min(axis=0).tolist()
      a["max"] = arr.max(axis=0).tolist()
    accs.append(a)
    return len(accs) - 1

  for mesh, mat in prims:
    if not mesh.I:
      continue
    mats.append(mat)
    mi = len(mats) - 1
    # split into chunks of < 65536 vertices so indices stay 16-bit
    P_all = np.array(mesh.P, np.float32)
    I_all = np.array(mesh.I, np.int64).reshape(-1, 3)
    U_all = np.array(mesh.U, np.float32) if mesh.U is not None else None
    C_all = np.array(mesh.C, np.uint8) if mesh.C is not None else None
    tri_lo = 0
    ntri = len(I_all)
    while tri_lo < ntri:
      vmin = int(I_all[tri_lo].min())
      tri_hi = tri_lo
      vmax = vmin
      while tri_hi < ntri:
        mx = int(I_all[tri_hi].max())
        mn = int(I_all[tri_hi].min())
        if max(vmax, mx) - min(vmin, mn) >= 65535:
          break
        vmax, vmin = max(vmax, mx), min(vmin, mn)
        tri_hi += 1
      tris = I_all[tri_lo:tri_hi] - vmin
      sl = slice(vmin, vmax + 1)
      P = P_all[sl]
      P = np.stack([P[:, 0], P[:, 2], -P[:, 1]], axis=1).astype(np.float32)
      attrs = {"POSITION": add(P, 5126, "VEC3", 34962, True)}
      if U_all is not None:
        attrs["TEXCOORD_0"] = add(U_all[sl], 5126, "VEC2", 34962)
      if C_all is not None:
        attrs["COLOR_0"] = add(C_all[sl], 5121, "VEC4", 34962, normalized=True)
      idx = add(tris.reshape(-1).astype(np.uint16), 5123, "SCALAR", 34963)
      prim_js.append({"attributes": attrs, "indices": idx, "material": mi})
      tri_lo = tri_hi

  bin_name = path.stem + ".bin"
  (path.parent / bin_name).write_bytes(bytes(buf))
  g = {
    "asset": {"version": "2.0", "generator": "hotel_city.py"},
    "scene": 0,
    "scenes": [{"nodes": [0]}],
    "nodes": [{"mesh": 0, "name": path.stem}],
    "meshes": [{"name": path.stem, "primitives": prim_js}],
    "materials": mats,
    "buffers": [{"uri": bin_name, "byteLength": len(buf)}],
    "bufferViews": views,
    "accessors": accs,
  }
  used = sorted({k for m in mats for k in m.get("extensions", {})})
  if used:
    g["extensionsUsed"] = used
  if images:
    g["images"] = [{"uri": u} for u, _ in images]
    g["samplers"] = samplers
    g["textures"] = [{"sampler": s, "source": i} for i, (_, s) in enumerate(images)]
  path.write_text(json.dumps(g))
  return len(buf)


# ---------------------------------------------------------------------------------------------
# colours (sRGB, RGBA8) for the vertex-coloured solid / glow meshes
# ---------------------------------------------------------------------------------------------

def _lin(v: int) -> int:
  c = v / 255.0
  c = c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
  return round(c * 255)


def C(r, g, b, a=255):
  """sRGB colour -> RGBA8 vertex colour. glTF COLOR_0 is linear, so convert (else everything looks washed out)."""
  return (_lin(r), _lin(g), _lin(b), a)


COL = {
  "roof": C(72, 74, 78), "roof2": C(96, 98, 100), "unit": C(150, 152, 150), "tank": C(176, 176, 170), "pole": C(48, 50, 54),
  "white": C(228, 228, 222), "yellow": C(232, 180, 40), "median": C(110, 110, 104), "lawn": C(54, 92, 46),
  "lawn2": C(66, 100, 50), "path": C(160, 150, 130), "water": C(28, 52, 72), "bench": C(110, 78, 52), "trunk": C(66, 50, 38),
  "leaf": [C(42, 82, 40), C(56, 96, 44), C(36, 72, 52), C(76, 102, 42), C(48, 88, 60)], "hedge": C(44, 78, 40),
  "frame": C(30, 30, 34), "planter": C(90, 88, 84), "deck": C(124, 100, 76), "glass": C(34, 42, 54),
  "car": [C(226, 226, 226), C(226, 226, 226), C(164, 168, 172), C(24, 24, 28), C(24, 24, 28), C(150, 30, 30), C(40, 60, 124),
          C(120, 130, 110), C(200, 190, 160)],
  "taxi": [C(18, 18, 20), C(230, 176, 30), C(40, 110, 80), C(200, 200, 196)],
  "bus": C(210, 210, 200), "truck": C(232, 232, 228),
  "clothes": [C(22, 22, 24), C(22, 22, 24), C(30, 36, 56), C(100, 100, 106), C(186, 166, 134), C(214, 214, 208),
              C(150, 40, 40), C(60, 80, 124), C(82, 86, 60), C(40, 40, 44)],
  "hair": [C(26, 20, 18), C(26, 20, 18), C(70, 50, 36), C(120, 96, 70)],
}
GLOW = {
  "lamp": C(255, 222, 176), "lamp_cool": C(226, 238, 255), "head": C(255, 248, 230), "tail": C(255, 36, 26),
  "red": C(255, 40, 34), "green": C(60, 255, 170), "beacon": C(255, 26, 18), "illum": C(196, 140, 60),
  "illum2": C(150, 180, 255), "crown": C(200, 226, 255), "lobby": C(255, 214, 160), "buswin": C(236, 224, 190),
  "taxi_lamp": C(255, 236, 150), "fountain": C(170, 220, 255), "screen_edge": C(255, 255, 255),
}
ROOFS = [C(72, 74, 78), C(96, 98, 100), C(120, 118, 112), C(64, 70, 66), C(84, 80, 76), C(140, 140, 136)]
TINTS = [C(255, 255, 255), C(255, 244, 226), C(232, 240, 255), C(220, 220, 220), C(250, 230, 214), C(206, 214, 222),
         C(255, 236, 200), C(190, 190, 196), C(240, 226, 230)]


# ---------------------------------------------------------------------------------------------
# district
# ---------------------------------------------------------------------------------------------

def _intervals(roads):
  out, prev, prev_w = [], -R, 0.0
  for c, w in sorted(roads):
    a = c - w / 2
    if a > prev:
      out.append((prev, a, prev_w, w))
    prev, prev_w = c + w / 2, w
  if R > prev:
    out.append((prev, R, prev_w, 0.0))
  return out


def _sd(w):
  return SW if w >= 10 else (1.2 if w > 0 else 0.0)


def _overlap(a, b, pad=0.0):
  return a[0] < b[2] + pad and b[0] < a[2] + pad and a[1] < b[3] + pad and b[1] < a[3] + pad


def _inside(x, y, r, pad=0.0):
  return r[0] - pad <= x <= r[2] + pad and r[1] - pad <= y <= r[3] + pad


LANES = {  # width: [(offset from centre, travel sign along +axis for a Y_ROAD)] (left-hand traffic)
  24: [(2.25, 1), (5.75, 1), (9.25, 1), (-2.25, -1), (-5.75, -1), (-9.25, -1)],
  22: [(1.75, 1), (5.25, 1), (8.75, 1), (-1.75, -1), (-5.25, -1), (-8.75, -1)],
  14: [(2.5, 1), (-2.5, -1)], 12: [(2.0, 1), (-2.0, -1)], 10: [(1.75, 1), (-1.75, -1)], 7: [(0.0, 1)],
}


class District:
  def __init__(self, seed: int = 21) -> None:
    self.rng = random.Random(seed)
    self.F = Mesh(uv=True, color=True)  # facades
    self.S = Mesh(color=True)  # solid, vertex coloured
    self.G = Mesh(color=True)  # glow, unlit vertex coloured
    self.SG = Mesh(uv=True)  # signs atlas, unlit
    self.A = Mesh(uv=True)  # asphalt
    self.PV = Mesh(uv=True)  # paving
    self.FS = Mesh(uv=True)  # far night streets
    self.xi = _intervals(X_ROADS)
    self.yi = _intervals(Y_ROADS)
    self.blocks = []
    for (x0, x1, wl, wr) in self.xi:
      for (y0, y1, wb, wt) in self.yi:
        inner = (x0 + _sd(wl), y0 + _sd(wb), x1 - _sd(wr), y1 - _sd(wt))
        self.blocks.append(dict(rect=(x0, y0, x1, y1), inner=inner, w=(wl, wb, wr, wt)))
    self.stats = dict(buildings=0, far=0, signs=0, screens=0, cars=0, people=0, trees=0, lamps=0)

  # -- helpers -----------------------------------------------------------------------------
  def block_at(self, x, y):
    for b in self.blocks:
      if _inside(x, y, b["rect"]):
        return b
    return None

  def on_sidewalk(self, x, y, margin=0.4):
    b = self.block_at(x, y)
    if not b:
      return False
    r, i = b["rect"], b["inner"]
    if not _inside(x, y, r, -margin):
      return False
    return not _inside(x, y, i, -0.01)

  def in_park(self, x, y, pad=0.0, big_only=False):
    for name, r in PARKS.items():
      if big_only and name != "park":
        continue
      if _inside(x, y, r, pad):
        return True
    return False

  def near_crossing(self, axis, t, extra):
    """t along a road running along `axis`: within `extra` of a crossing road's edge."""
    for c, w in (X_ROADS if axis == "x" else Y_ROADS):
      if abs(t - c) < w / 2 + extra:
        return True
    return False

  # -- facades -------------------------------------------------------------------------------
  def face(self, start, out, W, z0, z1, style, tint, zref, offs=None, clips=None, off=0.0, one_seg=False):
    bay0, sh = STY[style]
    k = max(1, round(W / bay0))
    if one_seg:
      k = min(k, NB)
    bay = W / k
    nseg = -(-k // NB)
    chunks = [k // nseg + (1 if s < k % nseg else 0) for s in range(nseg)]
    if offs is None:
      offs = [self.rng.randrange(NS) for _ in range(nseg)]
    rx, ry = -out[1], out[0]
    half = 0.5 / TEX_W
    a = 0
    for s, nb in enumerate(chunks):
      a0, a1 = a * bay, (a + nb) * bay
      u0 = style / NBANDS + half
      u1 = style / NBANDS + nb / NB / NBANDS - half

      def vz(z, s=s):
        return 1.0 - ((z - zref) / sh + offs[s]) / NS

      for (c0, c1, cz0, cz1) in (clips or [(0.0, W, z0, z1)]):
        lo, hi, zl, zh = max(a0, c0), min(a1, c1), max(z0, cz0), min(z1, cz1)
        if hi - lo < 1e-3 or zh - zl < 1e-3:
          continue
        ua = u0 + (lo - a0) / (a1 - a0) * (u1 - u0)
        ub = u0 + (hi - a0) / (a1 - a0) * (u1 - u0)

        def p(aa, zz):
          return (start[0] + rx * aa + out[0] * off, start[1] + ry * aa + out[1] * off, zz)

        self.F.quad([p(lo, zl), p(hi, zl), p(hi, zh), p(lo, zh)], [(ua, vz(zl)), (ub, vz(zl)), (ub, vz(zh)), (ua, vz(zh))], tint)
      a += nb
    return offs

  @staticmethod
  def faces_of(x0, y0, x1, y1):
    return [((x0, y0), (0, -1), x1 - x0), ((x1, y0), (1, 0), y1 - y0), ((x1, y1), (0, 1), x1 - x0), ((x0, y1), (-1, 0), y1 - y0)]

  def building(self, x0, y0, x1, y1, base, top, style, tint, shop=True, roof=True, units=True, far=False):
    zs = base + (STY[6][1] if shop else 0.0)
    cx, cy = (x0 + x1) / 2 - 4.0, (y0 + y1) / 2
    for st, out, W in self.faces_of(x0, y0, x1, y1):
      if far and out[0] * cx + out[1] * cy > 0:
        continue  # far blocks: only the faces turned toward the hotel
      if shop:
        self.face(st, out, W, base, zs, 6, (255, 255, 255, 255), zref=base)
      self.face(st, out, W, zs, top, style, tint, zref=zs, one_seg=far)
    if roof:
      self.S.flat(x0, y0, x1, y1, top, self.rng.choice(ROOFS))
    if units and top - base > 8:
      rng = self.rng
      for _ in range(rng.randint(1, 3)):
        w, d = rng.uniform(1.5, min(6, (x1 - x0) * 0.4)), rng.uniform(1.5, min(5, (y1 - y0) * 0.4))
        ux, uy = rng.uniform(x0 + 0.5, x1 - 0.5 - w), rng.uniform(y0 + 0.5, y1 - 0.5 - d)
        self.S.box((ux, uy, top), (ux + w, uy + d, top + rng.uniform(1.0, 2.6)), rng.choice([COL["unit"], COL["tank"], COL["roof2"]]))
    self.stats["buildings"] += 1

  def beacons(self, x0, y0, x1, y1, top):
    for (x, y) in ((x0 + 0.6, y0 + 0.6), (x1 - 0.6, y1 - 0.6)):
      self.G.box((x - 0.5, y - 0.5, top + 0.5), (x + 0.5, y + 0.5, top + 1.3), GLOW["beacon"])

  def crown(self, x0, y0, x1, y1, z0, z1, col):
    self.G.box((x0 - 0.25, y0 - 0.25, z0), (x1 + 0.25, y1 + 0.25, z1), col, faces="xXyY")

  # -- signs ---------------------------------------------------------------------------------
  def sign_quad(self, c, out, hw, hh, uv):
    """Flat sign centred at c (x, y, z) facing `out` (2-D), half sizes hw x hh."""
    rx, ry = -out[1], out[0]
    u0, v0, u1, v1 = uv
    ps = [(c[0] - rx * hw, c[1] - ry * hw, c[2] - hh), (c[0] + rx * hw, c[1] + ry * hw, c[2] - hh),
          (c[0] + rx * hw, c[1] + ry * hw, c[2] + hh), (c[0] - rx * hw, c[1] - ry * hw, c[2] + hh)]
    self.SG.quad(ps, [(u0, v1), (u1, v1), (u1, v0), (u0, v0)])
    self.stats["signs"] += 1

  def blade(self, fx, fy, out, z, hh, uv):
    """Vertical blade sign sticking out of a facade point (fx, fy) along `out`, readable both ways."""
    hw = hh / 4.0
    cx, cy = fx + out[0] * (0.25 + hw), fy + out[1] * (0.25 + hw)
    rx, ry = -out[1], out[0]
    for sgn in (1, -1):
      n = (rx * sgn, ry * sgn)
      self.sign_quad((cx + n[0] * 0.12, cy + n[1] * 0.12, z), n, hw, hh, uv)
    self.S.box((cx - abs(rx) * 0.03 - abs(out[0]) * hw, cy - abs(ry) * 0.03 - abs(out[1]) * hw, z - hh),
               (cx + abs(rx) * 0.03 + abs(out[0]) * hw, cy + abs(ry) * 0.03 + abs(out[1]) * hw, z + hh), COL["frame"])

  def screen(self, x0, y0, x1, y1, out, zc, w, uv):
    """Big video screen on a building face (the face of rect x0..y1 looking `out`), centred on it."""
    h = w / 2
    if out[1] != 0:
      fy = y0 if out[1] < 0 else y1
      cx, cy = (x0 + x1) / 2, fy
    else:
      fx = x0 if out[0] < 0 else x1
      cx, cy = fx, (y0 + y1) / 2
    rx, ry = abs(out[1]), abs(out[0])
    self.S.box((cx - rx * (w / 2 + 0.4) - abs(out[0]) * 0.3, cy - ry * (w / 2 + 0.4) - abs(out[1]) * 0.3, zc - h / 2 - 0.4),
               (cx + rx * (w / 2 + 0.4) + abs(out[0]) * 0.3, cy + ry * (w / 2 + 0.4) + abs(out[1]) * 0.3, zc + h / 2 + 0.4), COL["frame"])
    self.sign_quad((cx + out[0] * 0.45, cy + out[1] * 0.45, zc), out, w / 2, h / 2, uv)
    self.stats["screens"] += 1

  # -- ground --------------------------------------------------------------------------------
  def ground(self):
    z = GROUND
    self.A.quad([(-R, -R, z), (R, -R, z), (R, R, z), (-R, R, z)], [(-R / 8, -R / 8), (R / 8, -R / 8), (R / 8, R / 8), (-R / 8, R / 8)])
    zt = GROUND + CURB
    for b in self.blocks:
      x0, y0, x1, y1 = b["rect"]
      self.PV.flat(x0, y0, x1, y1, zt, None, uvscale=4.0)
      for st, out, W in self.faces_of(x0, y0, x1, y1):
        rx, ry = -out[1], out[0]
        p0 = (st[0], st[1], z)
        p1 = (st[0] + rx * W, st[1] + ry * W, z)
        self.PV.quad([p0, p1, (p1[0], p1[1], zt), (p0[0], p0[1], zt)], [(0, 0), (W / 4, 0), (W / 4, CURB / 4), (0, CURB / 4)])
    # far street grid (night streets texture, 160 m tile) under everything, to the horizon
    G2, gx = 960.0, -960.0
    zf = GROUND - 0.4
    self.FS.quad([(gx, gx, zf), (gx + 2 * G2, gx, zf), (gx + 2 * G2, gx + 2 * G2, zf), (gx, gx + 2 * G2, zf)],
                 [(0, 0), (2 * G2 / 160, 0), (2 * G2 / 160, 2 * G2 / 160), (0, 2 * G2 / 160)])

  def mark(self, x0, y0, x1, y1, col="white"):
    if math.hypot((x0 + x1) / 2 - 4, (y0 + y1) / 2) > 200:
      return  # beyond this a 8 cm offset can't win the depth test reliably (flicker)
    self.S.flat(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1), GROUND + 0.08, COL[col])

  def mark_rot(self, c, d, along, across, col="white"):
    """Rotated marking rectangle: centre c, unit direction d, half sizes along d / across d."""
    nx, ny = -d[1], d[0]
    z = GROUND + 0.08
    ps = [(c[0] - d[0] * along - nx * across, c[1] - d[1] * along - ny * across, z),
          (c[0] + d[0] * along - nx * across, c[1] + d[1] * along - ny * across, z),
          (c[0] + d[0] * along + nx * across, c[1] + d[1] * along + ny * across, z),
          (c[0] - d[0] * along + nx * across, c[1] - d[1] * along + ny * across, z)]
    self.S.quad(ps, None, COL[col], out=(0, 0, 1))

  def cw_len(self, xc, yc):
    return 7.0 if (xc, yc) == (SCR[0], SCR[1]) else 4.0

  def road_lines(self):
    for axis, roads, crossers in (("x", Y_ROADS, X_ROADS), ("y", X_ROADS, Y_ROADS)):
      for c, w in roads:
        if abs(c) > R:
          continue
        gaps = []
        for cc, cwid in crossers:
          m = cwid / 2
          if cwid >= 10 and w >= 10:
            xc, yc = (cc, c) if axis == "x" else (c, cc)
            m += 0.8 + self.cw_len(xc, yc) + 2.6
          gaps.append((cc - m, cc + m))
        for name, pr in PARKS.items():
          if name != "park":
            continue
          lo_o, hi_o = (pr[1], pr[3]) if axis == "x" else (pr[0], pr[2])
          if lo_o - 5 < c < hi_o + 5:
            gaps.append(((pr[0], pr[2]) if axis == "x" else (pr[1], pr[3])))
        gaps.sort()
        runs, pos = [], -R
        for g0, g1 in gaps:
          if g0 > pos:
            runs.append((pos, g0))
          pos = max(pos, g1)
        if pos < R:
          runs.append((pos, R))
        spec = {  # (offset, kind) kind: solid / dash / yellow
          24: [(4.0, "dash"), (7.5, "dash"), (11.0, "solid")],
          22: [(0.15, "yellow"), (3.5, "dash"), (7.0, "dash"), (10.5, "solid")],
          14: [(0.0, "yellow"), (6.0, "solid")], 12: [(0.0, "yellow"), (5.0, "solid")], 10: [(0.0, "dash"), (4.2, "solid")],
          7: [(3.0, "solid")],
        }[w]
        for t0, t1 in runs:
          for off, kind in spec:
            for sgn in ((1, -1) if off > 0 else (1,)):
              o = c + sgn * off
              segs = [(t0, t1)]
              if kind == "dash":
                segs = [(t, min(t + 5.0, t1)) for t in np.arange(t0 + 1.0, t1, 10.0)]
              for a, bb in segs:
                if bb - a < 0.5:
                  continue
                hw = 0.075
                col = "yellow" if kind == "yellow" else "white"
                if axis == "x":
                  self.mark(a, o - hw, bb, o + hw, col)
                else:
                  self.mark(o - hw, a, o + hw, bb, col)
          if w == 24:  # raised median with a clipped hedge
            if axis == "x":
              self.S.box((t0 + 2, c - 0.5, GROUND), (t1 - 2, c + 0.5, GROUND + 0.2), COL["median"])
              self.S.box((t0 + 3, c - 0.3, GROUND + 0.2), (t1 - 3, c + 0.3, GROUND + 0.75), COL["hedge"])
            else:
              self.S.box((c - 0.5, t0 + 2, GROUND), (c + 0.5, t1 - 2, GROUND + 0.2), COL["median"])
              self.S.box((c - 0.3, t0 + 3, GROUND + 0.2), (c + 0.3, t1 - 3, GROUND + 0.75), COL["hedge"])

  def crosswalks(self):
    for xc, xw in X_ROADS:
      for yc, yw in Y_ROADS:
        if xw < 10 or yw < 10 or abs(xc) > R or abs(yc) > R or self.in_park(xc, yc, 6, big_only=True):
          continue
        L = self.cw_len(xc, yc)
        for side in (-1, 1):
          # across the road running along x (pedestrians walk along y), west / east legs
          xa = xc + side * (xw / 2 + 0.8)
          xb = xa + side * L
          y = yc - yw / 2 + 0.7
          while y + 0.45 < yc + yw / 2 - 0.5:
            self.mark(xa, y, xb, y + 0.45)
            y += 0.9
          xs = xb + side * 1.8
          ys = (yc + (0.6 if yw == 24 else 0.0), yc + yw / 2 - 0.6) if side < 0 else (yc - yw / 2 + 0.6, yc - (0.6 if yw == 24 else 0.0))
          self.mark(xs - 0.225, ys[0], xs + 0.225, ys[1])
          # across the road running along y, south / north legs
          ya = yc + side * (yw / 2 + 0.8)
          yb = ya + side * L
          x = xc - xw / 2 + 0.7
          while x + 0.45 < xc + xw / 2 - 0.5:
            self.mark(x, ya, x + 0.45, yb)
            x += 0.9
          ysl = yb + side * 1.8
          xsr = (xc - xw / 2 + 0.6, xc) if side < 0 else (xc, xc + xw / 2 - 0.6)
          self.mark(xsr[0], ysl - 0.225, xsr[1], ysl + 0.225)
    # the scramble diagonals
    x0, y0, x1, y1 = SCR_BOX
    for (a, b) in (((x0 + 1.5, y0 + 1.5), (x1 - 1.5, y1 - 1.5)), ((x1 - 1.5, y0 + 1.5), (x0 + 1.5, y1 - 1.5))):
      L = math.hypot(b[0] - a[0], b[1] - a[1])
      d = ((b[0] - a[0]) / L, (b[1] - a[1]) / L)
      s = 2.5
      while s < L - 2.5:
        self.mark_rot((a[0] + d[0] * s, a[1] + d[1] * s), d, 0.225, 3.0)
        s += 0.9

  # -- street furniture ----------------------------------------------------------------------
  def lamp(self, x, y, out):
    """Street lamp at the kerb; `out` points over the road."""
    z0 = GROUND + CURB
    self.S.box((x - 0.09, y - 0.09, z0), (x + 0.09, y + 0.09, z0 + 8.0), COL["pole"])
    ax, ay = x + out[0] * 1.6, y + out[1] * 1.6
    self.S.box((min(x, ax) - 0.06, min(y, ay) - 0.06, z0 + 7.85), (max(x, ax) + 0.06, max(y, ay) + 0.06, z0 + 8.0), COL["pole"])
    self.G.box((ax - 0.35, ay - 0.2, z0 + 7.7), (ax + 0.35, ay + 0.2, z0 + 7.85), GLOW["lamp"])
    self.stats["lamps"] += 1

  def tree(self, x, y, z0, r=None, illum=False):
    rng = self.rng
    r = r or rng.uniform(1.7, 2.5)
    th = rng.uniform(1.8, 2.6)
    self.S.box((x - 0.13, y - 0.13, z0), (x + 0.13, y + 0.13, z0 + th + r * 0.5), COL["trunk"])
    ctr = (x, y, z0 + th + r * 0.8)
    if illum:
      self.G.ico(ctr, r, GLOW["illum"], rng)
    else:
      self.S.ico(ctr, r, rng.choice(COL["leaf"]), rng)
    self.stats["trees"] += 1

  def person(self, x, y, z0):
    rng = self.rng
    h = rng.uniform(1.5, 1.8)
    hw, hd = rng.uniform(0.17, 0.22), rng.uniform(0.11, 0.15)
    if rng.random() < 0.5:
      hw, hd = hd, hw
    self.S.box((x - hw, y - hd, z0), (x + hw, y + hd, z0 + h - 0.24), rng.choice(COL["clothes"]))
    self.S.box((x - 0.1, y - 0.1, z0 + h - 0.24), (x + 0.1, y + 0.1, z0 + h), rng.choice(COL["hair"]))
    self.stats["people"] += 1

  def bench(self, x, y, along_x=True):
    z0 = GROUND + CURB
    hx, hy = (0.9, 0.25) if along_x else (0.25, 0.9)
    self.S.box((x - hx, y - hy, z0 + 0.38), (x + hx, y + hy, z0 + 0.46), COL["bench"])
    self.S.box((x - hx + 0.1, y - hy + 0.05, z0), (x + hx - 0.1, y + hy - 0.05, z0 + 0.38), COL["pole"])

  VEH_L = {"car": 4.5, "taxi": 4.6, "van": 4.8, "bus": 10.5, "truck": 7.2}

  def vehicle(self, axis, s, c_off, dr, z0, kind=None):
    rng = self.rng
    kind = kind or rng.choices(["car", "taxi", "van", "bus", "truck"], [52, 26, 10, 6, 6])[0]
    L, W, col = {"car": (4.5, 1.76, rng.choice(COL["car"])), "taxi": (4.6, 1.7, rng.choice(COL["taxi"])),
                 "van": (4.8, 1.8, rng.choice(COL["car"])), "bus": (10.5, 2.5, COL["bus"]), "truck": (7.2, 2.2, COL["truck"])}[kind]

    def bx(f0, f1, a0, a1, zz0, zz1, colr, mesh=None):
      # local f (forward), a (across) -> world box
      fa, fb = s + dr * f0, s + dr * f1
      if axis == "x":
        lo, hi = (min(fa, fb), c_off + a0, z0 + zz0), (max(fa, fb), c_off + a1, z0 + zz1)
      else:
        lo, hi = (c_off + a0, min(fa, fb), z0 + zz0), (c_off + a1, max(fa, fb), z0 + zz1)
      (mesh or self.S).box(lo, hi, colr)

    hl = L / 2
    if kind in ("car", "taxi"):
      bx(-hl, hl, -W / 2, W / 2, 0.28, 0.92, col)
      bx(-hl * 0.55, hl * 0.25, -W / 2 + 0.1, W / 2 - 0.1, 0.92, 1.4, COL["glass"])
      bx(-hl * 0.5, hl * 0.2, -W / 2 + 0.12, W / 2 - 0.12, 1.4, 1.46, col)
      if kind == "taxi":
        bx(-0.15, 0.15, -0.25, 0.25, 1.46, 1.66, GLOW["taxi_lamp"], self.G)
      zl = (0.6, 0.76)
    elif kind == "van":
      bx(-hl, hl, -W / 2, W / 2, 0.3, 1.95, col)
      bx(hl - 1.0, hl + 0.01, -W / 2 + 0.1, W / 2 - 0.1, 1.15, 1.75, COL["glass"])
      zl = (0.6, 0.78)
    elif kind == "bus":
      bx(-hl, hl, -W / 2, W / 2, 0.35, 3.0, col)
      bx(-hl + 0.8, hl - 0.6, -W / 2 - 0.01, W / 2 + 0.01, 1.45, 2.4, GLOW["buswin"], self.G)
      zl = (0.7, 0.9)
    else:
      bx(hl - 1.8, hl, -W / 2, W / 2, 0.4, 2.4, COL["car"][0])
      bx(hl - 1.0, hl + 0.01, -W / 2 + 0.1, W / 2 - 0.1, 1.5, 2.2, COL["glass"])
      bx(-hl, hl - 1.9, -W / 2, W / 2, 0.6, 3.0, col)
      zl = (0.7, 0.9)
    bx(hl - 0.04, hl + 0.03, -W / 2 + 0.12, W / 2 - 0.12, zl[0], zl[1], GLOW["head"], self.G)
    bx(-hl - 0.03, -hl + 0.04, -W / 2 + 0.12, W / 2 - 0.12, zl[0], zl[1], GLOW["tail"], self.G)
    self.stats["cars"] += 1
    return L

  def traffic(self):
    rng = self.rng
    sx0, sy0, sx1, sy1 = SCR_BOX
    stops = {  # (axis, travel sign): stop-line coordinate along the road for the scramble approaches
      ("x", 1): sx0 - 0.8 - 7.0 - 1.8, ("x", -1): sx1 + 0.8 + 7.0 + 1.8,
      ("y", 1): sy0 - 0.8 - 7.0 - 1.8, ("y", -1): sy1 + 0.8 + 7.0 + 1.8,
    }
    for axis, roads in (("x", Y_ROADS), ("y", X_ROADS)):
      for c, w in roads:
        if abs(c) > R:
          continue
        scr_road = (axis == "x" and c == SCR[1]) or (axis == "y" and c == SCR[0])
        for off, sgn in LANES[w]:
          dr = sgn if axis == "x" else -sgn  # along-y roads: +y traffic keeps to the -x side
          if w == 7:
            dr = rng.choice((1, -1))
          lane = c + off if axis == "x" else c - off
          queue_zone = None
          if scr_road:
            stop = stops[(axis, dr)]
            # queue: bumper to bumper back from the stop line, 5-9 vehicles
            t = stop - dr * 1.2
            for _ in range(rng.randint(5, 9)):
              kind = rng.choices(["car", "taxi", "van", "bus"], [50, 34, 10, 6])[0]
              L = self.VEH_L[kind]
              self.vehicle(axis, t - dr * L / 2, lane, dr, GROUND, kind=kind)
              t -= dr * (L + rng.uniform(1.4, 2.4))
            queue_zone = (min(stop, t), max(stop, t))
          dens = 0.35 if w >= 14 else (0.2 if w >= 10 else 0.08)
          t = -R + rng.uniform(0, 30)
          while t < R:
            gap = rng.uniform(6, 30) / dens * 0.25
            mid = t + 2.5
            ok = not self.near_crossing(axis, mid, 3.0 + (9.6 if w >= 10 else 0))
            if queue_zone and queue_zone[0] - 12 < mid < queue_zone[1] + 12:
              ok = False
            if scr_road and abs(mid - (SCR[0] if axis == "x" else SCR[1])) < 40:
              ok = False  # all-walk phase: nobody in or just past the junction
            xw, yw = (mid, lane) if axis == "x" else (lane, mid)
            if self.in_park(xw, yw, 5, big_only=True) or math.hypot(xw - 4, yw) > R * 0.95:
              ok = False
            if ok:
              L = self.vehicle(axis, mid, lane, dr, GROUND)
              t += L
            t += gap

  def signals(self):
    x0, y0, x1, y1 = SCR_BOX
    z0 = GROUND + CURB
    for (cx, cy, ox, oy) in ((x0 - 1.0, y0 - 1.0, 1, 1), (x1 + 1.0, y0 - 1.0, -1, 1), (x1 + 1.0, y1 + 1.0, -1, -1), (x0 - 1.0, y1 + 1.0, 1, -1)):
      self.S.box((cx - 0.1, cy - 0.1, z0), (cx + 0.1, cy + 0.1, z0 + 5.6), COL["pole"])
      self.S.box((cx - 0.2, cy - 0.2, z0 + 4.6), (cx + 0.2, cy + 0.2, z0 + 5.6), COL["frame"])
      self.G.box((cx - 0.22, cy - 0.22, z0 + 5.25), (cx + 0.22, cy + 0.22, z0 + 5.45), GLOW["red"])
      self.G.box((cx - 0.16, cy - 0.16, z0 + 2.5), (cx + 0.16, cy + 0.16, z0 + 2.9), GLOW["green"])  # walk
      # overhead arm with a car signal over the road
      ax = cx + ox * 7.0
      self.S.box((min(cx, ax), cy - 0.07, z0 + 5.5), (max(cx, ax), cy + 0.07, z0 + 5.64), COL["pole"])
      self.S.box((ax - 0.7, cy - 0.18, z0 + 5.1), (ax + 0.7, cy + 0.18, z0 + 5.5), COL["frame"])
      self.G.box((ax + 0.3, cy - 0.2, z0 + 5.18), (ax + 0.6, cy + 0.2, z0 + 5.42), GLOW["red"])

  def street_trees_and_lamps(self):
    rng = self.rng
    for axis, roads in (("x", Y_ROADS), ("y", X_ROADS)):
      for c, w in roads:
        if w < 10 or abs(c) > R:
          continue
        for side in (-1, 1):
          # lamps at the kerb
          t = -R + rng.uniform(0, 12)
          while t < R:
            x, y = (t, c + side * (w / 2 + 0.5)) if axis == "x" else (c + side * (w / 2 + 0.5), t)
            if self.on_sidewalk(x, y) and not self.near_crossing(axis, t, 10.5 if w >= 10 else 2) and math.hypot(x - 4, y) < 230:
              self.lamp(x, y, (0, -side) if axis == "x" else (-side, 0))
            t += 26.0
          # trees in the sidewalk
          main = (axis == "x" and c == SCR[1]) or (axis == "y" and c == SCR[0])
          t = -R + 13 + rng.uniform(0, 4)
          while t < R:
            x, y = (t, c + side * (w / 2 + 1.4)) if axis == "x" else (c + side * (w / 2 + 1.4), t)
            d = math.hypot(x - 4, y)
            if (self.on_sidewalk(x, y) and not self.near_crossing(axis, t, 12.5) and d < 200 and (main or rng.random() < 0.75)
                    and not _inside(x, y, PODIUM, 2.5)):
              self.tree(x, y, GROUND + CURB, illum=main and math.hypot(x - SCR[0], y - SCR[1]) < 170)
            t += 9.0 if main else 11.0

  def crowd(self):
    rng = self.rng
    x0, y0, x1, y1 = SCR_BOX
    # on the scramble: along the diagonals and straight crossings, plus milling about
    for _ in range(150):
      r = rng.random()
      if r < 0.45:
        s = rng.random()
        if rng.random() < 0.5:
          x, y = x0 + 1.5 + s * (x1 - x0 - 3), y0 + 1.5 + s * (y1 - y0 - 3)
        else:
          x, y = x1 - 1.5 - s * (x1 - x0 - 3), y0 + 1.5 + s * (y1 - y0 - 3)
        x += rng.gauss(0, 1.4)
        y += rng.gauss(0, 1.4)
      else:
        x, y = rng.uniform(x0 + 0.5, x1 - 0.5), rng.uniform(y0 + 0.5, y1 - 0.5)
      self.person(x, y, GROUND)
    for side in (-1, 1):  # straight crossings outside the box
      for _ in range(16):
        self.person(SCR[0] + side * (11 + 0.8 + rng.uniform(0.5, 6.5)), rng.uniform(y0 - 0.0, y1), GROUND)
        self.person(rng.uniform(x0, x1), SCR[1] + side * (12 + 0.8 + rng.uniform(0.5, 6.5)), GROUND)
    n = 0
    tries = 0
    while n < 160 and tries < 20000:  # sidewalks around the crossing
      tries += 1
      a, rr = rng.uniform(0, 2 * math.pi), rng.uniform(13, 75) ** 1.0
      x, y = SCR[0] + rr * math.cos(a), SCR[1] + rr * math.sin(a)
      if self.on_sidewalk(x, y, 0.5):
        self.person(x, y, GROUND + CURB)
        n += 1
    n = tries = 0
    while n < 110 and tries < 20000:  # the rest of the district
      tries += 1
      x, y = rng.uniform(-200, 200), rng.uniform(-150, 220)
      if self.on_sidewalk(x, y, 0.5):
        self.person(x, y, GROUND + CURB)
        n += 1

  # -- parks ---------------------------------------------------------------------------------
  def park_area(self, rect, kind):
    rng = self.rng
    x0, y0, x1, y1 = rect
    z = GROUND + CURB + 0.1
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    paths = []
    if kind == "square":  # paved plaza: planters with trees, benches, a few people
      for x in np.arange(x0 + 2.5, x1 - 1, 4.2):
        for y in np.arange(y0 + 3.0, y1 - 1, 5.5):
          self.S.box((x - 0.8, y - 0.8, GROUND + CURB), (x + 0.8, y + 0.8, GROUND + CURB + 0.5), COL["planter"])
          self.tree(x, y, GROUND + CURB + 0.5, r=rng.uniform(1.4, 2.0))
          self.bench(x + 2.0, y, along_x=False)
      for _ in range(40):
        self.person(rng.uniform(x0, x1), rng.uniform(y0, y1), GROUND + CURB)
      return
    self.S.flat(x0, y0, x1, y1, z, COL["lawn"])
    pw = 2.0 if kind == "pocket" else 3.2
    paths = [("x", cy, x0, x1), ("y", cx, y0, y1)]
    ring = 3.5 if kind == "park" else 2.2
    paths += [("x", y0 + ring, x0 + ring, x1 - ring), ("x", y1 - ring, x0 + ring, x1 - ring), ("y", x0 + ring, y0 + ring, y1 - ring),
              ("y", x1 - ring, y0 + ring, y1 - ring)]
    for ax, o, a, b in paths:
      if ax == "x":
        self.S.flat(a, o - pw / 2, b, o + pw / 2, z + 0.08, COL["path"])
      else:
        self.S.flat(o - pw / 2, a, o + pw / 2, b, z + 0.08, COL["path"])
    # centre: fountain (pocket park) or pond (park)
    rad = 3.2 if kind == "pocket" else 9.0
    pts = [(cx + rad * math.cos(2 * math.pi * k / 16), cy + rad * math.sin(2 * math.pi * k / 16)) for k in range(16)]
    self.S.flat(cx - rad - 1.2, cy - rad - 1.2, cx + rad + 1.2, cy + rad + 1.2, z + 0.16, COL["path"])
    for k in range(16):
      p0, p1 = pts[k], pts[(k + 1) % 16]
      self.S.quad([(cx, cy, z + 0.25), (p0[0], p0[1], z + 0.25), (p1[0], p1[1], z + 0.25), (cx, cy, z + 0.25)], None, COL["water"], out=(0, 0, 1))
      self.S.box((min(p0[0], p1[0]) - 0.15, min(p0[1], p1[1]) - 0.15, z), (max(p0[0], p1[0]) + 0.15, max(p0[1], p1[1]) + 0.15, z + 0.45), COL["planter"])
    if kind == "pocket":
      self.G.box((cx - 0.15, cy - 0.15, z), (cx + 0.15, cy + 0.15, z + 2.2), GLOW["fountain"])
      for k in range(6):
        a = 2 * math.pi * k / 6
        fx, fy = cx + 1.6 * math.cos(a), cy + 1.6 * math.sin(a)
        self.G.box((fx - 0.06, fy - 0.06, z), (fx + 0.06, fy + 0.06, z + 1.1), GLOW["fountain"])
    # trees off the paths and the water
    area = (x1 - x0) * (y1 - y0)
    n_target = int(area / (48 if kind == "park" else 30))
    n = tries = 0
    while n < n_target and tries < 6000:
      tries += 1
      x, y = rng.uniform(x0 + 1.2, x1 - 1.2), rng.uniform(y0 + 1.2, y1 - 1.2)
      if math.hypot(x - cx, y - cy) < rad + 3.5:
        continue
      if any(abs((y if ax == "x" else x) - o) < pw / 2 + 1.6 for ax, o, a, b in paths):
        continue
      self.tree(x, y, z, r=rng.uniform(2.0, 3.6) if kind == "park" else rng.uniform(1.6, 2.4))
      n += 1
    # lamps and benches along the paths, a few strollers
    for ax, o, a, b in paths:
      for t in np.arange(a + 4, b - 2, 14.0):
        x, y = (t, o + pw / 2 + 0.4) if ax == "x" else (o + pw / 2 + 0.4, t)
        self.S.box((x - 0.06, y - 0.06, z), (x + 0.06, y + 0.06, z + 3.6), COL["pole"])
        self.G.box((x - 0.2, y - 0.2, z + 3.6), (x + 0.2, y + 0.2, z + 4.0), GLOW["lamp"])
        bx, by = (t + 3, o - pw / 2 - 0.5) if ax == "x" else (o - pw / 2 - 0.5, t + 3)
        self.bench(bx, by, along_x=ax == "x")
    for _ in range(int(area / 90)):
      ax, o, a, b = rng.choice(paths)
      t = rng.uniform(a, b)
      x, y = (t, o + rng.uniform(-pw / 2, pw / 2)) if ax == "x" else (o + rng.uniform(-pw / 2, pw / 2), t)
      self.person(x, y, z + 0.08)

  # -- the hotel -----------------------------------------------------------------------------
  def hotel(self, sign_rects):
    rng = self.rng
    base = GROUND + CURB
    px0, py0, px1, py1 = PODIUM
    ptop = base + PODIUM_H
    tint_t = C(255, 240, 222)
    # podium: shopfronts + glass office floors, roof deck with a garden
    self.building(px0, py0, px1, py1, base, ptop, 1, C(230, 236, 246), shop=True, roof=False, units=False)
    self.S.box((px0, py0, ptop - 0.4), (px1, py1, ptop), COL["deck"], faces="Z")
    self.S.box((px0, py0, ptop), (px1, py1, ptop + 1.0), C(150, 170, 180, 255), faces="xXyY")  # glass balustrade (opaque)
    x0, y0, x1, y1 = PLATE
    zr = ptop + 0.06
    for (a0, b0, a1, b1) in ((px0 + 0.8, y1 + 0.8, px1 - 0.8, py1 - 0.8), (x1 + 0.8, py0 + 0.8, px1 - 0.8, y1 - 0.2),
                             (px0 + 0.8, py0 + 0.8, x0 - 0.8, y1 - 0.2)):
      self.S.flat(a0, b0, a1, b1, zr, COL["lawn2"])
      w, d = a1 - a0, b1 - b0
      for k in range(int(max(w, d) / 4.5)):
        t = (k + 0.5) / max(1, int(max(w, d) / 4.5))
        x, y = (a0 + w * t, (b0 + b1) / 2) if w > d else ((a0 + a1) / 2, b0 + d * t)
        self.tree(x, y, zr, r=rng.uniform(1.0, 1.5))
        self.G.box((x + 1.2, y - 0.12, zr), (x + 1.45, y + 0.12, zr + 0.6), GLOW["lobby"])
    # tower: hotel facade from the podium roof up to the cut guest floor, wrapping the floor itself
    zref = -0.35 - 13 * STY[0][1]
    for st, out, W in self.faces_of(x0, y0, x1, y1):
      offs = self.face(st, out, W, ptop, -0.35, 0, tint_t, zref=zref, off=0.0)
      # skins round the neighbour rooms at floor level (holes for our room window and the corridor end window)
      zl, zh = -0.35, FLOOR_H
      if out == (0, 1):  # north face runs x1 -> x0: a = x1 - x
        clips = [(x1 - (-0.15), x1 - x0, zl, zh), (0.0, x1 - 4.35, zl, zh)]
      elif out == (-1, 0):  # west face runs y1 -> y0: a = y1 - y
        a = lambda y: y1 - y
        clips = [(a(9.2), a(0.0), zl, zh), (a(-2.4), a(-10.4), zl, zh),
                 (a(0.0), a(-0.5), zl, zh), (a(-1.9), a(-2.4), zl, zh), (a(-0.5), a(-1.9), zl, 0.6), (a(-0.5), a(-1.9), 2.3, zh)]
      else:
        clips = [(0.0, W, zl, zh)]
      self.face(st, out, W, zl, zh, 0, tint_t, zref=zref, offs=offs, clips=clips, off=0.04)
    # entrance canopy + lobby glow on the forecourt, planters with trees, two taxis at the kerb
    self.S.box((0.0, py1, base + 4.4), (11.0, py1 + 3.6, base + 4.75), COL["frame"])
    self.G.box((0.3, py1 + 0.2, base + 4.36), (10.7, py1 + 3.4, base + 4.4), GLOW["lobby"])
    for x in np.arange(px0 + 1.5, px1 - 1.0, 5.0):
      if 0.0 < x < 11.0:
        continue
      self.S.box((x - 0.8, 17.0, base), (x + 0.8, 18.6, base + 0.55), COL["planter"])
      self.tree(x, 17.8, base + 0.55, r=rng.uniform(1.3, 1.7))
    for _ in range(14):
      self.person(rng.uniform(px0, px1), rng.uniform(py1 + 0.5, 19.0), base)
    # vertical hotel sign on the north-east corner (generic word only)
    self.blade(x1, y1 - 1.0, (1, 0), -14.0, 6.0, sign_rects["v"][HOTEL_SIGN])
    # podium signs
    self.sign_quad(((px0 + px1) / 2 + 3, py1 + 0.12, base + 10.5), (0, 1), 5.0, 1.25, sign_rects["h"][0])
    self.sign_quad((px1 + 0.12, 0.0, base + 10.5), (1, 0), 5.0, 1.25, sign_rects["h"][2])

  # -- feature buildings round the crossing ---------------------------------------------------
  def features(self, sr):
    base = GROUND + CURB
    rng = self.rng
    # F1: glass corner building across the avenue, big screens facing the hotel and the crossing
    r = (-4.0, 52.5, 19.5, 73.3)
    self.building(*r, base, base + 34.6, 1, C(220, 232, 255))
    self.screen(*r, (0, -1), base + 21.0, 17.0, sr["s"][0])
    self.screen(*r, (1, 0), base + 14.0, 13.0, sr["s"][1])
    self.crown(*r, base + 33.4, base + 34.0, GLOW["crown"])
    for k, z in enumerate((base + 9.0, base + 9.0)):
      self.blade(r[0] + 2.0 + k * 9.0, r[1], (0, -1), z, 4.0, sr["v"][k])
    # F2: tiled mixed-use block on the NE corner, screens to the crossing
    r = (50.5, 52.5, 65.3, 73.3)
    self.building(*r, base, base + 34.0, 3, C(255, 232, 214))
    self.screen(*r, (-1, 0), base + 18.0, 15.0, sr["s"][2])
    self.screen(*r, (0, -1), base + 26.0, 11.0, sr["s"][3])
    for k in range(3):
      self.blade(r[0] + 2.5 + k * 4.5, r[1], (0, -1), base + 9.5, rng.uniform(3.5, 4.5), sr["v"][(k * 3 + 1) % 8])
    # F3: dark tower on the SE corner behind the station square
    r = (50.5, -27.3, 65.3, -1.0)
    self.building(*r, base, base + 64.6, 4, C(220, 224, 232))
    self.screen(*r, (0, 1), base + 33.0, 12.0, sr["s"][4])
    self.crown(*r, base + 63.2, base + 63.8, GLOW["crown"])
    self.beacons(*r, base + 64.6)
    # F4: landmark tower (shops in a podium, slim glass tower, lit crown, aircraft lights)
    r = (74.7, 52.5, 93.5, 73.3)
    self.building(*r, base, base + 22.0, 3, C(240, 236, 230))
    self.screen(*r, (0, -1), base + 14.0, 13.0, sr["s"][5])
    t = (77.0, 55.0, 91.2, 71.0)
    top = base + 176.0
    self.building(*t, base + 22.0, top, 1, C(214, 228, 255), shop=False)
    for k in range(3):
      self.crown(*t, top - 1.6 - k * 1.4, top - 1.2 - k * 1.4, GLOW["crown"])
    self.beacons(*t, top)

  # -- generated blocks ----------------------------------------------------------------------
  def lots(self):
    rng = self.rng
    out = []
    for b in self.blocks:
      ix0, iy0, ix1, iy1 = b["inner"]
      if ix1 - ix0 < 4 or iy1 - iy0 < 4:
        continue
      stack = [(ix0, iy0, ix1, iy1)]
      while stack:
        x0, y0, x1, y1 = stack.pop()
        w, d = x1 - x0, y1 - y0
        lim = rng.uniform(14, 30)
        if w > lim or d > lim:
          if w >= d:
            m = x0 + w * rng.uniform(0.35, 0.65)
            stack += [(x0, y0, m, y1), (m, y0, x1, y1)]
          else:
            m = y0 + d * rng.uniform(0.35, 0.65)
            stack += [(x0, y0, x1, m), (x0, m, x1, y1)]
          continue
        out.append(((x0, y0, x1, y1), b))
    return out

  def blocks_and_buildings(self, sr):
    rng = self.rng
    base = GROUND + CURB
    for (lot, b) in self.lots():
      x0, y0, x1, y1 = lot
      if any(_overlap(lot, rr, -0.01) for rr in RESERVED) or any(_overlap(lot, pr, 0.5) for pr in PARKS.values()):
        continue
      ix0, iy0, ix1, iy1 = b["inner"]
      wl, wb, wr, wt = b["w"]
      front = {(0, -1): abs(y0 - iy0) < 0.05 and wb >= 7, (1, 0): abs(x1 - ix1) < 0.05 and wr >= 7,
               (0, 1): abs(y1 - iy1) < 0.05 and wt >= 7, (-1, 0): abs(x0 - ix0) < 0.05 and wl >= 7}
      g = 0.35
      bx0 = x0 + (0 if front[(-1, 0)] else g)
      by0 = y0 + (0 if front[(0, -1)] else g)
      bx1 = x1 - (0 if front[(1, 0)] else g)
      by1 = y1 - (0 if front[(0, 1)] else g)
      if bx1 - bx0 < 3 or by1 - by0 < 3:
        continue
      cxl, cyl = (bx0 + bx1) / 2, (by0 + by1) / 2
      d_scr = math.hypot(cxl - SCR[0], cyl - SCR[1])
      r = rng.random()
      if d_scr < 130:
        n = rng.randint(4, 11) if r < 0.68 else (rng.randint(11, 20) if r < 0.9 else rng.randint(22, 40))
      else:
        n = rng.randint(3, 9) if r < 0.7 else (rng.randint(9, 17) if r < 0.93 else rng.randint(18, 34))
      if n >= 18:
        style = rng.choice([1, 1, 4])
      elif n >= 9:
        style = rng.choice([1, 2, 3, 4, 5, 7])
      else:
        style = rng.choice([2, 3, 3, 5, 7])
      sh = STY[style][1]
      top = base + STY[6][1] + (n - 1) * sh + 0.6
      # keep the hotel's floor and its windows clear
      dxp = max(PLATE[0] - bx1, bx0 - PLATE[2], 0.0)
      dyp = max(PLATE[1] - by1, by0 - PLATE[3], 0.0)
      if math.hypot(dxp, dyp) < 30:
        top = min(top, -4.0)
      if bx1 < -9 and by0 < 22 and by1 > -32 and bx0 > -36:
        top = min(top, -14.0)  # under the corridor end window's view
      elif bx1 < -34 and bx0 > -120 and by0 < 30 and by1 > -40:
        top = min(top, -9.0 + (-36 - bx1) * 0.25)  # the corridor window looks over these to the city beyond
      if top - base < 6:
        top = base + 6.6
      shop = d_scr < 180
      tint = rng.choice(TINTS)
      self.building(bx0, by0, bx1, by1, base, top, style, tint, shop=shop)
      if top - base > 70:
        self.beacons(bx0, by0, bx1, by1, top)
        if rng.random() < 0.6:
          self.crown(bx0, by0, bx1, by1, top - 1.3, top - 0.8, GLOW["crown"])
      # signage on the street fronts near the crossing
      d_h = math.hypot(cxl - 4, cyl)
      if d_h > 210:
        continue
      for out, is_front in front.items():
        if not is_front:
          continue
        if out[1] != 0:
          fy = by0 if out[1] < 0 else by1
          span = (bx0, bx1)
        else:
          fx = bx0 if out[0] < 0 else bx1
          span = (by0, by1)
        W = span[1] - span[0]
        if n <= 16 and rng.random() < 0.7:
          for _ in range(rng.randint(1, 2 if W > 8 else 1)):
            t = rng.uniform(span[0] + 1.0, span[1] - 1.0)
            hh = rng.uniform(2.6, 5.0)
            z = base + 5.0 + hh + rng.uniform(0, max(0.1, min(10.0, top - base - 6 - 2 * hh)))
            if z + hh > top - 0.5:
              continue
            v = rng.choice([i for i in range(8) if i != HOTEL_SIGN])
            if out[1] != 0:
              self.blade(t, fy, out, z, hh, sr["v"][v])
            else:
              self.blade(fx, t, out, z, hh, sr["v"][v])
        if d_scr < 120 and 6 <= n <= 18 and W > 11 and rng.random() < 0.3:
          sw = min(W * 0.75, rng.uniform(9, 13))
          zc = base + STY[6][1] + 3.0 + sw / 4 + rng.uniform(0, max(0.1, top - base - 12 - sw / 2))
          if zc + sw / 4 < top - 1:
            self.screen(bx0, by0, bx1, by1, out, zc, sw, rng.choice(sr["s"]))
            continue
        if rng.random() < 0.45 and W > 5:
          hw = min(W * 0.4, 4.5)
          zc = base + STY[6][1] + 0.5 + hw / 4
          c = ((span[0] + span[1]) / 2, fy + out[1] * 0.15, zc) if out[1] != 0 else (fx + out[0] * 0.15, (span[0] + span[1]) / 2, zc)
          self.sign_quad(c, out, hw, hw / 4, rng.choice(sr["h"]))
        if n <= 9 and rng.random() < 0.22 and W > 7:
          hw = min(W * 0.42, rng.uniform(4.0, 6.5))
          zc = top + 0.9 + hw / 4
          if out[1] != 0:
            c = ((span[0] + span[1]) / 2, fy - out[1] * 0.6, zc)
            self.S.box((c[0] - hw, c[1] - 0.15, top), (c[0] + hw, c[1] + 0.15, zc + hw / 4), COL["frame"])
            c = (c[0], c[1] + out[1] * 0.3, zc)
          else:
            c = (fx - out[0] * 0.6, (span[0] + span[1]) / 2, zc)
            self.S.box((c[0] - 0.15, c[1] - hw, top), (c[0] + 0.15, c[1] + hw, zc + hw / 4), COL["frame"])
            c = (c[0] + out[0] * 0.3, c[1], zc)
          self.sign_quad(c, out, hw, hw / 4, rng.choice(sr["h"]))

  def far_ring(self):
    rng = self.rng
    gx = -960.0
    TILE = 160.0
    cells = [(12.5, 40.0), (45.6, 80.0), (92.5, 120.0), (125.6, 160.0)]
    for ti in range(12):
      for tj in range(12):
        for a0, a1 in cells:
          for b0, b1 in cells:
            x0, x1 = gx + ti * TILE + a0 + 2.0, gx + ti * TILE + a1 - 2.0
            y0, y1 = gx + tj * TILE + b0 + 2.0, gx + tj * TILE + b1 - 2.0
            if _overlap((x0, y0, x1, y1), (-R - 6, -R - 6, R + 6, R + 6)):
              continue
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            d = math.hypot(cx - 4, cy)
            if d > 700 or rng.random() < 0.14:
              continue
            w, dd = (x1 - x0) * rng.uniform(0.7, 1.0), (y1 - y0) * rng.uniform(0.7, 1.0)
            r = rng.random()
            h = rng.uniform(14, 45) if r < 0.68 else (rng.uniform(45, 95) if r < 0.92 else rng.uniform(95, 190))
            style = rng.choice([1, 2, 3, 4, 5, 7]) if h < 60 else rng.choice([1, 1, 4])
            top = GROUND + h
            self.building(cx - w / 2, cy - dd / 2, cx + w / 2, cy + dd / 2, GROUND, top, style, rng.choice(TINTS), shop=False,
                          units=False, far=True)
            self.stats["far"] += 1
            self.stats["buildings"] -= 1
            if h > 70:
              self.beacons(cx - w / 2, cy - dd / 2, cx + w / 2, cy + dd / 2, top)


def build_district(out_dir: Path, seed: int = 21) -> dict:
  tex = out_dir / "textures"
  tex.mkdir(parents=True, exist_ok=True)
  facade_textures(tex)
  sr = signs_atlas(tex / "signs.jpg")
  asphalt_texture(tex / "asphalt.jpg")
  paving_texture(tex / "paving.jpg")
  street_texture(tex / "streets.png")

  d = District(seed)
  d.ground()
  d.road_lines()
  d.crosswalks()
  for name, rect in PARKS.items():
    d.park_area(rect, name)
  d.hotel(sr)
  d.features(sr)
  d.blocks_and_buildings(sr)
  d.far_ring()
  d.street_trees_and_lamps()
  d.signals()
  d.traffic()
  d.crowd()

  def strength(m, k):
    m.setdefault("extensions", {})["KHR_materials_emissive_strength"] = {"emissiveStrength": k}
    return m

  unlit = {"KHR_materials_unlit": {}}
  facade = strength({"name": "facades", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicFactor": 0.0,
                                                                 "roughnessFactor": 0.75, "baseColorFactor": [0.42, 0.44, 0.52, 1]},
                     "emissiveTexture": {"index": 1}, "emissiveFactor": [1.0, 1.0, 1.0]}, 1.35)
  solid = {"name": "solid", "pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 1], "metallicFactor": 0.0, "roughnessFactor": 0.85}}
  glow = {"name": "glow", "pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 1], "metallicFactor": 0.0}, "extensions": dict(unlit)}
  signs = {"name": "signs", "pbrMetallicRoughness": {"baseColorTexture": {"index": 2}, "metallicFactor": 0.0},
           "extensions": dict(unlit)}
  asphalt = strength({"name": "asphalt", "pbrMetallicRoughness": {"baseColorTexture": {"index": 3}, "metallicFactor": 0.0,
                                                                  "roughnessFactor": 0.92},
                      "emissiveTexture": {"index": 3}, "emissiveFactor": [0.34, 0.3, 0.26]}, 1.0)
  paving = strength({"name": "paving", "pbrMetallicRoughness": {"baseColorTexture": {"index": 4}, "metallicFactor": 0.0,
                                                                "roughnessFactor": 0.9},
                     "emissiveTexture": {"index": 4}, "emissiveFactor": [0.26, 0.23, 0.2]}, 1.0)
  far = {"name": "far_streets", "pbrMetallicRoughness": {"baseColorTexture": {"index": 5}, "metallicFactor": 0.0},
         "extensions": dict(unlit)}
  samplers = [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497},
              {"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}]
  images = [("textures/facade_base.jpg", 0), ("textures/facade_emit.jpg", 0), ("textures/signs.jpg", 1),
            ("textures/asphalt.jpg", 0), ("textures/paving.jpg", 0), ("textures/streets.png", 0)]
  nbin = write_gltf(out_dir / "district.gltf",
                    [(d.F, facade), (d.S, solid), (d.G, glow), (d.SG, signs), (d.A, asphalt), (d.PV, paving), (d.FS, far)],
                    images, samplers)
  verts = {k: len(getattr(d, k).P) for k in ("F", "S", "G", "SG", "A", "PV", "FS")}
  tris = sum(len(getattr(d, k).I) // 3 for k in verts)
  return dict(d.stats, verts=verts, tris=tris, bin_kb=round(nbin / 1024))


if __name__ == "__main__":
  import sys
  out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("_district_test")
  print(build_district(out))
