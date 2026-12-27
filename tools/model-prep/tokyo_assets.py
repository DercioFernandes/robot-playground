"""Generated visual assets for the tokyo_apartment scene (all original work, CC0).

* ``city/skyline.gltf``: the dusk skyline as ONE glTF prop with a handful of draw calls:
  near towers and a far (scaled-down) silhouette band that share one tileable emissive
  window-grid texture, flat roofs, a Tokyo-Tower-style lattice landmark (orange emissive),
  red aircraft beacons and a horizon-glow ring (alpha gradient). It replaces ~600 MJCF boxes.
* ``art/<id>.gltf``: framed prints (ink-wash mountains, enso, colour fields) with procedural
  textures, used for the wall art.
* ``retint_props``: in-place, idempotent material edits on the Poly Haven props (matte white
  plant pot, oatmeal fabric seat on the armchair).

Coordinates are authored in MuJoCo world axes (z up, metres) and converted to glTF (y up):
(x, y, z) -> (x, z, -y). The renderer stands glTF props back up (rotation.x = pi/2).
"""

from __future__ import annotations

import json
import math
import random
import struct
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

# ---------------------------------------------------------------------------------------------
# tiny glTF writer
# ---------------------------------------------------------------------------------------------


class Mesh:
  def __init__(self) -> None:
    self.P: list = []
    self.N: list = []
    self.U: list = []
    self.I: list = []

  def quad(self, ps, uvs, out) -> None:
    ps = [np.asarray(p, float) for p in ps]
    uvs = list(uvs)
    n = np.cross(ps[1] - ps[0], ps[2] - ps[0])
    if np.dot(n, out) < 0:
      ps, uvs = ps[::-1], uvs[::-1]
    nn = np.asarray(out, float)
    nn = nn / np.linalg.norm(nn)
    b = len(self.P)
    for p, uv in zip(ps, uvs):
      self.P.append(p)
      self.N.append(nn)
      self.U.append(uv)
    self.I += [b, b + 1, b + 2, b, b + 2, b + 3]

  def tri(self, ps, out, uv=(0.0, 0.0)) -> None:
    ps = [np.asarray(p, float) for p in ps]
    if np.dot(np.cross(ps[1] - ps[0], ps[2] - ps[0]), out) < 0:
      ps = ps[::-1]
    nn = np.cross(ps[1] - ps[0], ps[2] - ps[0])
    nn = nn / (np.linalg.norm(nn) or 1.0)
    b = len(self.P)
    for p in ps:
      self.P.append(p)
      self.N.append(nn)
      self.U.append(uv)
    self.I += [b, b + 1, b + 2]

  def box(self, lo, hi, uvfn=None, faces="xXyYzZ") -> None:
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    uvfn = uvfn or (lambda f, p: (0.0, 0.0))
    F = {
      "x": ([(x0, y0, z0), (x0, y1, z0), (x0, y1, z1), (x0, y0, z1)], (-1, 0, 0)),
      "X": ([(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)], (1, 0, 0)),
      "y": ([(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)], (0, -1, 0)),
      "Y": ([(x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1)], (0, 1, 0)),
      "z": ([(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)], (0, 0, -1)),
      "Z": ([(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)], (0, 0, 1)),
    }
    for f in faces:
      ps, out = F[f]
      self.quad(ps, [uvfn(f, p) for p in ps], out)

  def beam(self, p, q, t) -> None:
    p, q = np.asarray(p, float), np.asarray(q, float)
    e1 = q - p
    e1 /= np.linalg.norm(e1)
    a = np.array([0, 0, 1.0]) if abs(e1[2]) < 0.9 else np.array([1.0, 0, 0])
    e2 = np.cross(e1, a)
    e2 /= np.linalg.norm(e2)
    e3 = np.cross(e1, e2)
    c = lambda base, s2, s3: base + e2 * s2 * t + e3 * s3 * t
    z = [(0.0, 0.0)] * 4
    for s, e in ((1, e2), (-1, e2), (1, e3), (-1, e3)):
      if e is e2:
        ps = [c(p, s, -1), c(q, s, -1), c(q, s, 1), c(p, s, 1)]
      else:
        ps = [c(p, -1, s), c(q, -1, s), c(q, 1, s), c(p, 1, s)]
      self.quad(ps, z, s * e)
    self.quad([c(p, -1, -1), c(p, 1, -1), c(p, 1, 1), c(p, -1, 1)], z, -e1)
    self.quad([c(q, -1, -1), c(q, 1, -1), c(q, 1, 1), c(q, -1, 1)], z, e1)


def write_gltf(path: Path, prims: list[tuple[Mesh, dict]], images: list[str]) -> None:
  """prims: (mesh, glTF material dict). Textures: one per image, index = image index."""
  path.parent.mkdir(parents=True, exist_ok=True)
  buf = bytearray()
  views, accs, meshes_prims, mats = [], [], [], []

  def add(arr: np.ndarray, comp: int, typ: str, target: int | None, minmax: bool = False) -> int:
    while len(buf) % 4:
      buf.append(0)
    data = arr.tobytes()
    v = {"buffer": 0, "byteOffset": len(buf), "byteLength": len(data)}
    if target:
      v["target"] = target
    buf.extend(data)
    views.append(v)
    a = {"bufferView": len(views) - 1, "componentType": comp, "count": int(arr.shape[0]), "type": typ}
    if minmax:
      a["min"] = arr.min(axis=0).tolist()
      a["max"] = arr.max(axis=0).tolist()
    accs.append(a)
    return len(accs) - 1

  for mesh, mat in prims:
    if not mesh.I:
      continue
    P = np.array(mesh.P, np.float32)
    N = np.array(mesh.N, np.float32)
    P = np.stack([P[:, 0], P[:, 2], -P[:, 1]], axis=1).astype(np.float32)
    N = np.stack([N[:, 0], N[:, 2], -N[:, 1]], axis=1).astype(np.float32)
    U = np.array(mesh.U, np.float32)
    I = np.array(mesh.I, np.uint32)
    attrs = {"POSITION": add(P, 5126, "VEC3", 34962, True), "NORMAL": add(N, 5126, "VEC3", 34962),
             "TEXCOORD_0": add(U, 5126, "VEC2", 34962)}
    idx = add(I, 5125, "SCALAR", 34963)
    mats.append(mat)
    meshes_prims.append({"attributes": attrs, "indices": idx, "material": len(mats) - 1})

  bin_name = path.stem + ".bin"
  (path.parent / bin_name).write_bytes(bytes(buf))
  g = {
    "asset": {"version": "2.0", "generator": "tokyo_assets.py"},
    "scene": 0,
    "scenes": [{"nodes": [0]}],
    "nodes": [{"mesh": 0, "name": path.stem}],
    "meshes": [{"name": path.stem, "primitives": meshes_prims}],
    "materials": mats,
    "buffers": [{"uri": bin_name, "byteLength": len(buf)}],
    "bufferViews": views,
    "accessors": accs,
  }
  used = sorted({k for m in mats for k in m.get("extensions", {})})
  if used:
    g["extensionsUsed"] = used
  if images:
    g["images"] = [{"uri": u} for u in images]
    g["samplers"] = [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}]
    g["textures"] = [{"sampler": 0, "source": i} for i in range(len(images))]
  path.write_text(json.dumps(g))


# ---------------------------------------------------------------------------------------------
# skyline
# ---------------------------------------------------------------------------------------------

BAY, STOREY = 1.5, 3.1  # window bay width and storey height (m)
NB, NS = 32, 16  # bays x storeys in one texture tile
CELL = 32  # px per bay / storey
TW, TH = NB * BAY, NS * STOREY  # tile size in metres


def window_texture(path: Path, seed: int = 3) -> None:
  rng = random.Random(seed)
  img = np.zeros((NS * CELL, NB * CELL, 3), np.float32)
  warm = [(255, 196, 120), (255, 214, 160), (255, 226, 184), (250, 180, 110)]
  cool = [(196, 214, 240), (220, 232, 250)]
  dim = [(120, 84, 50), (90, 70, 52)]
  unlit = (16, 20, 30)
  # 4 facade styles, 8 bays each: punched windows, ribbon glazing, narrow verticals, office floors
  for blk in range(4):
    style = blk
    for s in range(NS):
      floor_lit = rng.random() < (0.55 if style == 3 else 0.16)  # whole office floor on (night)
      floor_col = rng.choice(cool + warm[2:]) if floor_lit else None
      for bb in range(8):
        bx = blk * 8 + bb
        x0, y0 = bx * CELL, s * CELL
        if floor_col is not None:
          col = floor_col
          k = rng.uniform(0.75, 1.0)
        elif rng.random() < 0.5:
          col = rng.choice(warm * 3 + cool + dim)
          k = rng.uniform(0.7, 1.0)
        else:
          col, k = unlit, rng.uniform(0.7, 1.3)
        c = np.array(col, np.float32) * k
        if style == 0:  # punched windows
          img[y0 + 9:y0 + 27, x0 + 5:x0 + 27] = c
        elif style == 1:  # ribbon glazing (continuous band)
          img[y0 + 8:y0 + 27, x0:x0 + CELL] = c
          img[y0 + 8:y0 + 27, x0:x0 + 2] *= 0.3
        elif style == 2:  # narrow vertical windows (residential tower)
          img[y0 + 4:y0 + 28, x0 + 4:x0 + 13] = c
          img[y0 + 4:y0 + 28, x0 + 19:x0 + 28] = c * rng.uniform(0.6, 1.0)
        else:  # curtain-wall office: full-height glazing with thin mullions
          img[y0 + 3:y0 + 30, x0 + 1:x0 + CELL - 1] = c
  im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
  path.parent.mkdir(parents=True, exist_ok=True)
  im.save(path, optimize=True)


def glow_texture(path: Path, z0: float, z1: float) -> None:
  """1-D vertical RGBA gradient for the horizon-glow ring (row 0 = z0 bottom)."""
  h = 128
  img = np.zeros((h, 4, 4), np.float32)
  keys = [  # (z, rgb, alpha)
    (z0, (70, 44, 34), 0.9),
    (-60.0, (110, 64, 50), 0.8),
    (-20.0, (112, 62, 66), 0.6),
    (5.0, (74, 46, 82), 0.42),
    (35.0, (40, 34, 72), 0.25),
    (80.0, (24, 26, 58), 0.12),
    (z1, (12, 16, 36), 0.0),
  ]
  for r in range(h):
    z = z0 + (z1 - z0) * r / (h - 1)
    for (za, ca, aa), (zb, cb, ab) in zip(keys, keys[1:]):
      if za <= z <= zb:
        t = (z - za) / (zb - za)
        t = t * t * (3 - 2 * t)
        img[r, :, :3] = np.array(ca) * (1 - t) + np.array(cb) * t
        img[r, :, 3] = (aa * (1 - t) + ab * t) * 255
        break
  Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), "RGBA").save(path, optimize=True)


NEON_V = ["カラオケ", "居酒屋", "ラーメン", "焼肉", "ホテル", "寿司", "喫茶", "薬局"]
NEON_H = ["24時間営業", "BAR  バー", "OPEN", "ゲーム", "SALE", "居酒屋", "牛丼", "パチンコ"]
NEON_COLS = [(255, 60, 150), (60, 230, 255), (255, 70, 60), (255, 200, 60), (170, 90, 255), (80, 255, 140),
             (255, 120, 40), (255, 255, 255)]


def _jp_font(size: int):
  from PIL import ImageFont
  for f in ("C:/Windows/Fonts/YuGothB.ttc", "C:/Windows/Fonts/msgothic.ttc",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"):
    try:
      return ImageFont.truetype(f, size)
    except OSError:
      continue
  return None


def neon_atlas(path: Path) -> dict:
  """Neon sign atlas (1024 x 1024): 8 vertical signs (128 x 512) on top, 8 horizontal (512 x 128) below.
  Generic shop words only (no brands). Returns {"v": [uv rects], "h": [uv rects]} as (u0, v0, u1, v1)
  in glTF UV space (v down from the top of the image)."""
  W = H = 1024
  img = Image.new("RGB", (W, H), (6, 6, 10))
  glow = Image.new("RGB", (W, H), (0, 0, 0))
  dimg, dglow = ImageDraw.Draw(img), ImageDraw.Draw(glow)
  fv, fh = _jp_font(92), _jp_font(78)
  rects = {"v": [], "h": []}

  def sign(box, text, col, vertical):
    x0, y0, x1, y1 = box
    back = tuple(int(c * 0.12) for c in col)
    dimg.rectangle((x0 + 4, y0 + 4, x1 - 4, y1 - 4), fill=back)
    for d in (dimg, dglow):  # neon tube border
      d.rectangle((x0 + 10, y0 + 10, x1 - 10, y1 - 10), outline=col, width=5)
    if vertical:
      chars = list(text)
      step = (y1 - y0 - 40) / max(len(chars), 1)
      for i, ch in enumerate(chars):
        cy = y0 + 20 + step * (i + 0.5)
        for d in (dimg, dglow):
          if fv:
            d.text(((x0 + x1) / 2, cy), ch, font=fv, fill=col, anchor="mm")
          else:
            d.rectangle(((x0 + x1) / 2 - 30, cy - 30, (x0 + x1) / 2 + 30, cy + 30), outline=col, width=6)
    else:
      for d in (dimg, dglow):
        if fh:
          d.text(((x0 + x1) / 2, (y0 + y1) / 2), text, font=fh, fill=col, anchor="mm")
        else:
          d.rectangle((x0 + 40, y0 + 40, x1 - 40, y1 - 40), outline=col, width=6)

  for i, t in enumerate(NEON_V):
    box = (i * 128, 0, (i + 1) * 128, 512)
    sign(box, t, NEON_COLS[i % len(NEON_COLS)], True)
    rects["v"].append((box[0] / W, box[1] / H, box[2] / W, box[3] / H))
  for i, t in enumerate(NEON_H):
    cx, cy = (i % 2) * 512, 512 + (i // 2) * 128
    box = (cx, cy, cx + 512, cy + 128)
    sign(box, t, NEON_COLS[(i + 3) % len(NEON_COLS)], False)
    rects["h"].append((box[0] / W, box[1] / H, box[2] / W, box[3] / H))
  # soft bloom baked in: blurred copy of the tubes added on top
  halo = glow.filter(ImageFilter.GaussianBlur(9))
  out = np.clip(np.asarray(img, np.float32) + np.asarray(halo, np.float32) * 0.9, 0, 255).astype(np.uint8)
  path.parent.mkdir(parents=True, exist_ok=True)
  Image.fromarray(out).save(path, optimize=True)
  return rects


def street_texture(path: Path, seed: int = 5) -> None:
  """Tileable night street grid seen from above: sodium/LED street lines, car light streaks, lit lots."""
  rng = random.Random(seed)
  n = 512
  img = np.zeros((n, n, 3), np.float32)
  img[:] = (8, 8, 12)
  for k in range(4):  # blocks between streets: scattered lit lots / signs
    for _ in range(60):
      x, y = rng.randrange(n), rng.randrange(n)
      w, h = rng.randint(2, 9), rng.randint(2, 9)
      col = rng.choice([(90, 70, 40), (60, 70, 90), (120, 40, 80), (40, 90, 110), (110, 90, 50)])
      img[y:y + h, x:x + w] = col
  img[:] = (14, 13, 16)  # sidewalks / block interiors (mostly under buildings)
  for pos, width, col in ((0, 40, (90, 70, 50)), (256, 40, (90, 72, 54)), (128, 18, (70, 66, 62)), (384, 18, (70, 66, 62))):
    for axis in (0, 1):
      sl = slice(pos, pos + width)
      if axis == 0:
        img[:, sl] = col
      else:
        img[sl, :] = col
  for pos in (2, 36, 258, 292):  # sodium street-light lines along the big roads
    img[:, pos:pos + 2] = np.maximum(img[:, pos:pos + 2], (255, 170, 80))
    img[pos:pos + 2, :] = np.maximum(img[pos:pos + 2, :], (255, 170, 80))
  for _ in range(700):  # head/tail lights along the streets
    axis, lane = rng.randrange(2), rng.choice([8, 14, 24, 30, 264, 270, 280, 286, 133, 139, 389, 395])
    t, L = rng.randrange(n), rng.randint(3, 8)
    col = (255, 245, 220) if lane in (8, 14, 264, 270, 133, 389) else (255, 50, 40)
    if axis == 0:
      img[t:t + L, lane:lane + 2] = col
    else:
      img[lane:lane + 2, t:t + L] = col
  im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.6))
  path.parent.mkdir(parents=True, exist_ok=True)
  im.save(path, optimize=True)


def build_skyline(out_dir: Path, seed: int = 11, landmark_dir: float = 1.22) -> dict:
  """Write out_dir/skyline.gltf (+ .bin, textures). Returns a summary."""
  rng = random.Random(seed)
  cx0, cy0 = 0.0, 4.0  # view centre (living room)
  towers = Mesh()
  roofs = Mesh()
  beacons = Mesh()
  neon = Mesh()
  street = Mesh()
  crowns = Mesh()
  placed: list[tuple[float, float, float, float]] = []
  signable: list[tuple[float, float, float, float, float]] = []  # (x, y, w, d, top)
  # Tokyo-Tower-style landmark at real scale: 333 m, ~300 m away, standing on the street (z = -96)
  GROUND = -96.0
  lm_r = 380.0
  lmx, lmy = cx0 + lm_r * math.cos(landmark_dir), cy0 + lm_r * math.sin(landmark_dir)
  lm_half_ang = math.atan2(52.0, lm_r) + 0.05

  def blocks_landmark(x, y, w, d, top):
    """True if a block this tall would hide the tower's base from the living room."""
    ang = math.atan2(y - cy0, x - cx0)
    dist = math.hypot(x - cx0, y - cy0)
    half = math.atan2(max(w, d) * 0.6, dist)
    return dist < lm_r and abs(ang - landmark_dir) < half + lm_half_ang and top > GROUND * dist / lm_r - 3

  def tower(x, y, w, d, top, uvs=1.0, bottom=-96.0):
    uo, vo = rng.random(), rng.randint(0, NS - 1) / NS

    def uvfn(f, p):
      a = p[0] if f in "yY" else p[1]
      return ((a - (x - w / 2 if f in "yY" else y - d / 2)) * uvs / TW + uo + (0.37 if f in "xX" else 0.0),
              (p[2] * uvs) / TH + vo)

    towers.box((x - w / 2, y - d / 2, bottom), (x + w / 2, y + d / 2, top), uvfn, faces="xXyY")
    roofs.box((x - w / 2 - 0.15, y - d / 2 - 0.15, top - 0.01), (x + w / 2 + 0.15, y + d / 2 + 0.15, top + 0.6 * uvs ** -1), faces="xXyYZ")

  n_near = n_far = tries = 0
  while n_near < 40 and tries < 30000:
    tries += 1
    ang = rng.uniform(-0.12 * math.pi, 1.12 * math.pi)
    dist = rng.uniform(22, 56)
    x, y = cx0 + dist * math.cos(ang), cy0 + dist * math.sin(ang)
    if y < 9 and abs(x) < 20:
      continue
    w, d = rng.uniform(7, 18), rng.uniform(7, 15)
    r = rng.random()
    top = rng.uniform(-32, 6) if r < 0.55 else (rng.uniform(6, 18) if r < 0.9 else rng.uniform(18, 34))
    if blocks_landmark(x, y, w, d, top):
      continue
    if any(abs(x - px) < (w + pw) / 2 + 1.5 and abs(y - py) < (d + pd) / 2 + 1.5 for px, py, pw, pd in placed):
      continue
    placed.append((x, y, w, d))
    tower(x, y, w, d, top)
    signable.append((x, y, w, d, top))
    n_near += 1
    if top > 12:
      beacons.box((x - 0.6, y - 0.6, top + 0.6), (x + 0.6, y + 0.6, top + 1.6))
    if top > 4 and rng.random() < 0.6:
      crowns.box((x - w / 2 - 0.05, y - d / 2 - 0.05, top - 0.9), (x + w / 2 + 0.05, y + d / 2 + 0.05, top - 0.5), faces="xXyY")
  # mid city at real scale (60-470 m): one block per street-grid cell, so the roads show between
  G = 720.0  # half size of the street plane
  TILE = 160.0
  gx0, gy0 = cx0 - G, cy0 - G  # street texture origin
  cells = [(12.5, 40.0), (45.6, 80.0), (92.5, 120.0), (125.6, 160.0)]  # block bands inside one tile
  park_c = (lmx + 30.0 * math.cos(landmark_dir), lmy + 30.0 * math.sin(landmark_dir))
  PARK_R = 120.0

  def in_park(x, y, pad=0.0):
    return math.hypot(x - park_c[0], y - park_c[1]) < PARK_R + pad or math.hypot(x - lmx, y - lmy) < 60 + pad

  n_far = 0
  for ti in range(int(2 * G / TILE)):
    for tj in range(int(2 * G / TILE)):
      for (a0_, a1_) in cells:
        for (b0_, b1_) in cells:
          x0, x1 = gx0 + ti * TILE + a0_ + 2.0, gx0 + ti * TILE + a1_ - 2.0
          y0, y1 = gy0 + tj * TILE + b0_ + 2.0, gy0 + tj * TILE + b1_ - 2.0
          x, y = (x0 + x1) / 2, (y0 + y1) / 2
          dist = math.hypot(x - cx0, y - cy0)
          ang = math.atan2(y - cy0, x - cx0)
          if dist < 60 or dist > 640 or not (-0.25 * math.pi < ang < 1.25 * math.pi):
            continue
          if in_park(x, y, 10.0) or rng.random() < 0.12:  # park, plazas and parking lots
            continue
          w = (x1 - x0) * rng.uniform(0.7, 1.0)
          d = (y1 - y0) * rng.uniform(0.7, 1.0)
          r = rng.random()
          top = rng.uniform(-90, -62) if r < 0.6 else (rng.uniform(-62, -25) if r < 0.9 else rng.uniform(-25, 55))
          if blocks_landmark(x, y, w, d, top):
            top = min(top, GROUND * dist / lm_r - 4)
          if top < GROUND + 6:
            continue
          tower(x, y, w, d, top)
          n_far += 1
          if top > 10 and rng.random() < 0.7:
            beacons.box((x - 0.9, y - 0.9, top + 0.6), (x + 0.9, y + 0.9, top + 2.2))

  # low street district below the balcony: dense mid-rises, where most of the neon lives
  n_low = 0
  tries = 0
  while n_low < 70 and tries < 30000:
    tries += 1
    ang = rng.uniform(-0.15 * math.pi, 1.15 * math.pi)
    dist = rng.uniform(12, 56)
    x, y = cx0 + dist * math.cos(ang), cy0 + dist * math.sin(ang)
    if y < 8 and abs(x) < 16:
      continue
    w, d = rng.uniform(5, 11), rng.uniform(5, 10)
    top = rng.uniform(-80, -44)
    if any(abs(x - px) < (w + pw) / 2 + 0.8 and abs(y - py) < (d + pd) / 2 + 0.8 for px, py, pw, pd in placed):
      continue
    placed.append((x, y, w, d))
    tower(x, y, w, d, top)
    signable.append((x, y, w, d, top))
    n_low += 1

  # neon: vertical signs on the faces looking at the apartment, rooftop billboards on low blocks
  rects = neon_atlas(out_dir / "textures" / "neon_atlas.png")

  def facing(x, y, w, d):
    dx, dy = cx0 - x, cy0 - y
    if abs(dx) / w > abs(dy) / d:
      sg = 1.0 if dx > 0 else -1.0
      return (x + sg * (w / 2 + 0.3), y), (sg, 0.0, 0.0), d
    sg = 1.0 if dy > 0 else -1.0
    return (x, y + sg * (d / 2 + 0.3)), (0.0, sg, 0.0), w

  def sign_quad(c, out, hw, hh, uv):
    right = np.cross(-np.asarray(out), (0.0, 0.0, 1.0))
    c = np.asarray(c, float)
    up = np.array((0.0, 0.0, 1.0))
    u0, v0, u1, v1 = uv
    neon.quad([c - right * hw - up * hh, c + right * hw - up * hh, c + right * hw + up * hh, c - right * hw + up * hh],
              [(u0, v1), (u1, v1), (u1, v0), (u0, v0)], out)

  n_signs = 0
  for (x, y, w, d, top) in signable:
    (fx, fy), out, span = facing(x, y, w, d)
    right = np.cross(-np.asarray(out), (0.0, 0.0, 1.0))
    low = top < -40
    for k in range(rng.randint(1, 3) if low else (rng.randint(1, 2) if rng.random() < 0.8 else 0)):
      off = rng.uniform(-0.4, 0.4) * span
      hh = rng.uniform(3.5, 6.0) if low else rng.uniform(5.0, 8.0)
      zc = top - hh - rng.uniform(0.5, 6.0) if low else rng.uniform(max(top - 30.0, -60.0), top - hh - 1.0)
      c = (fx + right[0] * off, fy + right[1] * off, zc)
      sign_quad(c, out, hh / 4.0, hh, rng.choice(rects["v"]))
      n_signs += 1
    if low and rng.random() < 0.6:  # rooftop billboard, standing on the roof edge
      hw = min(span * 0.45, rng.uniform(4.0, 6.5))
      sign_quad((fx - out[0] * 0.3, fy - out[1] * 0.3, top + 0.8 + hw / 4), out, hw, hw / 4, rng.choice(rects["h"]))
      n_signs += 1
    elif low and rng.random() < 0.5:  # horizontal shop sign low on the face
      hw = min(span * 0.4, 4.0)
      sign_quad((fx, fy, top - rng.uniform(8, 20)), out, hw, hw / 4, rng.choice(rects["h"]))
      n_signs += 1

  # street grid far below (night streets, car lights); one texture tile = 160 m
  street.quad([(gx0, gy0, GROUND + 0.1), (gx0 + 2 * G, gy0, GROUND + 0.1), (gx0 + 2 * G, gy0 + 2 * G, GROUND + 0.1),
               (gx0, gy0 + 2 * G, GROUND + 0.1)], [(0, 0), (2 * G / TILE, 0), (2 * G / TILE, 2 * G / TILE), (0, 2 * G / TILE)],
              (0, 0, 1))

  # Shiba-Park-style green around the tower: dark lawn, tree canopies, path lamps
  park = Mesh()
  trees = Mesh()
  lamps = Mesh()
  zpark = GROUND + 0.6
  nseg_p = 32
  for k in range(nseg_p):
    t0, t1 = 2 * math.pi * k / nseg_p, 2 * math.pi * (k + 1) / nseg_p
    park.tri([(park_c[0], park_c[1], zpark), (park_c[0] + PARK_R * math.cos(t0), park_c[1] + PARK_R * math.sin(t0), zpark),
              (park_c[0] + PARK_R * math.cos(t1), park_c[1] + PARK_R * math.sin(t1), zpark)], (0, 0, 1))
  n_trees = 0
  for _ in range(4000):
    if n_trees >= 420:
      break
    rr = PARK_R * math.sqrt(rng.random())
    tt = rng.uniform(0, 2 * math.pi)
    x, y = park_c[0] + rr * math.cos(tt), park_c[1] + rr * math.sin(tt)
    if math.hypot(x - lmx, y - lmy) < 52:  # tower legs + base building
      continue
    if abs(rr - PARK_R * 0.55) < 4 or abs((tt * 180 / math.pi) % 90 - 45) < 1.5:  # ring path + radial paths
      continue
    rc = rng.uniform(4.0, 7.5)
    zc = zpark + rng.uniform(4.0, 7.0) + rc
    for (dx, dy) in ((1, 0), (0, 1), (-1, 0), (0, -1)):  # octahedron canopy
      for dz in (1, -1):
        trees.tri([(x + dx * rc, y + dy * rc, zc), (x - dy * rc, y + dx * rc, zc), (x, y, zc + dz * rc * 0.8)],
                  (dx - dy, dy + dx, dz))
    n_trees += 1
  for k in range(48):  # lamps along the ring path and the radial paths
    tt = 2 * math.pi * k / 48
    for rr in ((PARK_R * 0.55,) if k % 6 else (PARK_R * 0.25, PARK_R * 0.55, PARK_R * 0.85)):
      x, y = park_c[0] + rr * math.cos(tt), park_c[1] + rr * math.sin(tt)
      if math.hypot(x - lmx, y - lmy) < 52:
        continue
      lamps.box((x - 0.9, y - 0.9, zpark + 4.0), (x + 0.9, y + 0.9, zpark + 5.2))

  # the tower's base building (lit windows) under the legs
  bw, bd, bh = 64.0, 48.0, 28.0
  tower(lmx, lmy, bw, bd, GROUND + bh, bottom=GROUND)

  # landmark: Tokyo-Tower-style lattice (orange with white bands), real proportions:
  # 333 m to the antenna tip, legs spread ~80 m, main deck at 150 m, top deck at 250 m
  lattice = Mesh()
  white = Mesh()
  Ht, zb = 300.0, GROUND
  hw = lambda h: 40.0 * (1 - h / Ht) ** 1.9 + 1.2
  levels = [0.0, 0.04, 0.09, 0.14, 0.2, 0.26, 0.32, 0.38, 0.44, 0.5, 0.56, 0.62, 0.68, 0.74, 0.8, 0.84, 0.88]
  corners = [(1, 1), (-1, 1), (-1, -1), (1, -1)]
  pt = lambda lv, c: (lmx + c[0] * hw(lv * Ht), lmy + c[1] * hw(lv * Ht), zb + lv * Ht)
  for a, b2 in zip(levels, levels[1:]):
    target = white if 0.44 <= a < 0.5 or 0.74 <= a < 0.8 else lattice
    for i, c in enumerate(corners):
      target.beam(pt(a, c), pt(b2, c), 1.6)
      cn = corners[(i + 1) % 4]
      target.beam(pt(a, c), pt(b2, cn), 0.6)
      target.beam(pt(a, cn), pt(b2, c), 0.6)
      target.beam(pt(b2, c), pt(b2, cn), 0.8)
  for lv, sc, hh in ((0.5, 1.25, 9.0), (0.833, 1.4, 6.0)):  # main (150 m) and top (250 m) observation decks
    h = lv * Ht
    r = hw(h) * sc + 2.0
    white.box((lmx - r, lmy - r, zb + h - hh / 2), (lmx + r, lmy + r, zb + h + hh / 2))
  lattice.beam((lmx, lmy, zb + 0.88 * Ht), (lmx, lmy, zb + 333.0), 1.4)  # antenna
  beacons.box((lmx - 1.5, lmy - 1.5, zb + 333.0), (lmx + 1.5, lmy + 1.5, zb + 336.0))
  for c in corners:  # aircraft lights at the top deck corners
    r = hw(0.833 * Ht) * 1.4 + 2.0
    beacons.box((lmx + c[0] * r - 1, lmy + c[1] * r - 1, zb + 0.833 * Ht + 3), (lmx + c[0] * r + 1, lmy + c[1] * r + 1, zb + 0.833 * Ht + 5))

  # horizon glow ring
  glow = Mesh()
  R, gz0, gz1 = 780.0, GROUND, 190.0
  a0, a1, nseg = -0.25 * math.pi, 1.25 * math.pi, 40
  for k in range(nseg):
    t0, t1 = a0 + (a1 - a0) * k / nseg, a0 + (a1 - a0) * (k + 1) / nseg
    p0 = (cx0 + R * math.cos(t0), cy0 + R * math.sin(t0))
    p1 = (cx0 + R * math.cos(t1), cy0 + R * math.sin(t1))
    tm = (t0 + t1) / 2
    inward = (-math.cos(tm), -math.sin(tm), 0.0)
    glow.quad([(p0[0], p0[1], gz0), (p1[0], p1[1], gz0), (p1[0], p1[1], gz1), (p0[0], p0[1], gz1)],
              [(0.5, 0.004), (0.5, 0.004), (0.5, 0.996), (0.5, 0.996)], inward)

  tex = out_dir / "textures"
  window_texture(tex / "city_windows.png")
  glow_texture(tex / "horizon_glow.png", gz0, gz1)
  street_texture(tex / "streets.png")

  def strength(m, k):
    m["extensions"] = {"KHR_materials_emissive_strength": {"emissiveStrength": k}}
    return m

  facade = {"name": "city_facade", "pbrMetallicRoughness": {"baseColorFactor": [0.07, 0.08, 0.1, 1], "metallicFactor": 0.0,
                                                            "roughnessFactor": 0.6},
            "emissiveTexture": {"index": 0}, "emissiveFactor": [1.0, 1.0, 1.0]}
  strength(facade, 1.15)
  roof = {"name": "city_roof", "pbrMetallicRoughness": {"baseColorFactor": [0.09, 0.1, 0.12, 1], "metallicFactor": 0.0,
                                                        "roughnessFactor": 0.9}}
  orange = {"name": "landmark_orange", "pbrMetallicRoughness": {"baseColorFactor": [0.1, 0.03, 0.0, 1], "metallicFactor": 0.0},
            "emissiveFactor": [1.0, 0.17, 0.008]}
  strength(orange, 1.5)
  whitem = {"name": "landmark_white", "pbrMetallicRoughness": {"baseColorFactor": [0.1, 0.1, 0.1, 1], "metallicFactor": 0.0},
            "emissiveFactor": [1.0, 0.86, 0.66]}
  strength(whitem, 1.3)
  red = {"name": "beacon_red", "pbrMetallicRoughness": {"baseColorFactor": [0.1, 0.0, 0.0, 1], "metallicFactor": 0.0},
         "emissiveFactor": [1.0, 0.08, 0.04]}
  strength(red, 6.0)
  neonm = strength({"name": "neon_signs", "doubleSided": False,
                    "pbrMetallicRoughness": {"baseColorFactor": [0.02, 0.02, 0.03, 1], "metallicFactor": 0.0, "roughnessFactor": 0.5},
                    "emissiveTexture": {"index": 2}, "emissiveFactor": [1.0, 1.0, 1.0]}, 2.4)
  parkm = {"name": "park_lawn", "pbrMetallicRoughness": {"baseColorFactor": [0.03, 0.05, 0.03, 1], "metallicFactor": 0.0, "roughnessFactor": 1.0},
           "emissiveFactor": [0.006, 0.012, 0.006]}
  treem = {"name": "park_trees", "pbrMetallicRoughness": {"baseColorFactor": [0.03, 0.07, 0.035, 1], "metallicFactor": 0.0, "roughnessFactor": 1.0},
           "emissiveFactor": [0.012, 0.03, 0.016]}
  lampm = strength({"name": "park_lamps", "pbrMetallicRoughness": {"baseColorFactor": [0.1, 0.08, 0.05, 1], "metallicFactor": 0.0},
                    "emissiveFactor": [1.0, 0.78, 0.45]}, 3.0)
  crownm = strength({"name": "crown_led", "pbrMetallicRoughness": {"baseColorFactor": [0.05, 0.05, 0.06, 1], "metallicFactor": 0.0},
                     "emissiveFactor": [0.75, 0.88, 1.0]}, 1.2)
  streetm = strength({"name": "night_streets", "pbrMetallicRoughness": {"baseColorFactor": [0.02, 0.02, 0.03, 1], "metallicFactor": 0.0,
                                                                         "roughnessFactor": 1.0},
                      "emissiveTexture": {"index": 3}, "emissiveFactor": [1.0, 1.0, 1.0]}, 1.6)
  glowm = {"name": "horizon_glow", "alphaMode": "BLEND", "doubleSided": True,
           "pbrMetallicRoughness": {"baseColorTexture": {"index": 1}, "baseColorFactor": [0, 0, 0, 1], "metallicFactor": 0.0,
                                    "roughnessFactor": 1.0},
           "emissiveTexture": {"index": 1}, "emissiveFactor": [1.0, 1.0, 1.0]}
  write_gltf(out_dir / "skyline.gltf",
             [(towers, facade), (roofs, roof), (lattice, orange), (white, whitem), (beacons, red), (glow, glowm),
              (neon, neonm), (street, streetm), (crowns, crownm), (park, parkm), (trees, treem), (lamps, lampm)],
             ["textures/city_windows.png", "textures/horizon_glow.png", "textures/neon_atlas.png", "textures/streets.png"])
  return {"near": n_near, "mid": n_far, "low": n_low, "signs": n_signs, "trees": n_trees, "landmark": (round(lmx, 1), round(lmy, 1))}


# ---------------------------------------------------------------------------------------------
# wall art
# ---------------------------------------------------------------------------------------------

SAND = (233, 226, 211)
INK = (38, 44, 58)


def _paper(w, h, base=SAND, seed=0):
  rng = np.random.default_rng(seed)
  a = np.ones((h, w, 3), np.float32) * np.array(base, np.float32)
  n = rng.normal(0, 1, (h // 4 + 1, w // 4 + 1)).astype(np.float32)
  n = np.array(Image.fromarray(((n * 20) + 128).clip(0, 255).astype(np.uint8)).resize((w, h), Image.BILINEAR), np.float32)
  a += ((n - 128) / 128.0 * 5.0)[..., None]
  return a


def art_mountains(w=512, h=384, seed=1):
  a = _paper(w, h, seed=seed)
  rng = random.Random(seed)
  xs = np.arange(w)
  for k, (lvl, tone) in enumerate(((0.42, 0.22), (0.55, 0.38), (0.68, 0.55), (0.8, 0.75))):
    ridge = h * lvl + sum(rng.uniform(8, 30) * np.sin(xs / rng.uniform(25, 90) + rng.uniform(0, 6)) for _ in range(3))
    yy = np.arange(h)[:, None]
    mask = (yy > ridge[None, :]).astype(np.float32)
    fade = np.clip((yy - ridge[None, :]) / (h * 0.25), 0, 1)
    m = mask * (1 - 0.6 * fade)
    m = np.array(Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(2 + k)), np.float32) / 255
    ink = np.array(INK, np.float32) * (1 - tone) + np.array(SAND, np.float32) * tone
    a = a * (1 - m[..., None] * 0.85) + ink * (m[..., None] * 0.85)
  im = Image.fromarray(a.clip(0, 255).astype(np.uint8))
  d = ImageDraw.Draw(im)
  r = h * 0.07
  d.ellipse((w * 0.7 - r, h * 0.22 - r, w * 0.7 + r, h * 0.22 + r), fill=(196, 74, 52))
  return im


def art_enso(w=384, h=512, seed=2):
  a = _paper(w, h, base=(238, 232, 220), seed=seed)
  im = Image.fromarray(a.clip(0, 255).astype(np.uint8))
  layer = Image.new("L", (w, h), 0)
  d = ImageDraw.Draw(layer)
  cx, cy, r = w / 2, h * 0.45, w * 0.32
  for t in np.linspace(0.15, 2 * math.pi - 0.25, 400):
    width = 10 + 9 * math.sin(t * 0.5) ** 2
    x, y = cx + r * math.cos(t), cy + r * math.sin(t)
    d.ellipse((x - width, y - width, x + width, y + width), fill=230)
  layer = layer.filter(ImageFilter.GaussianBlur(1.6))
  ink = Image.new("RGB", (w, h), INK)
  im = Image.composite(ink, im, layer)
  d2 = ImageDraw.Draw(im)
  d2.rectangle((w * 0.8, h * 0.82, w * 0.85, h * 0.86), fill=(186, 60, 44))  # seal
  return im


def art_fields(w=384, h=512, seed=3, cols=((52, 66, 96), (214, 204, 182), (140, 154, 132))):
  a = _paper(w, h, base=(236, 230, 216), seed=seed)
  im = Image.fromarray(a.clip(0, 255).astype(np.uint8))
  layer = Image.new("RGB", (w, h), (236, 230, 216))
  d = ImageDraw.Draw(layer)
  d.rectangle((w * 0.12, h * 0.1, w * 0.88, h * 0.52), fill=cols[0])
  d.rectangle((w * 0.12, h * 0.56, w * 0.88, h * 0.74), fill=cols[1])
  d.rectangle((w * 0.12, h * 0.78, w * 0.88, h * 0.9), fill=cols[2])
  layer = layer.filter(ImageFilter.GaussianBlur(3))
  return Image.blend(im, layer, 0.85)


def art_bamboo(w=384, h=512, seed=4):
  a = _paper(w, h, base=(236, 231, 219), seed=seed)
  im = Image.fromarray(a.clip(0, 255).astype(np.uint8))
  layer = Image.new("L", (w, h), 0)
  d = ImageDraw.Draw(layer)
  rng = random.Random(seed)
  for x in (w * 0.35, w * 0.55, w * 0.68):
    y = h * 0.95
    sw = rng.uniform(7, 11)
    while y > h * 0.08:
      seg_h = rng.uniform(50, 80)
      d.rectangle((x - sw, y - seg_h + 4, x + sw, y), fill=rng.randint(140, 210))
      y -= seg_h
    for _ in range(4):
      lx, ly = x + rng.uniform(-10, 10), rng.uniform(h * 0.15, h * 0.6)
      ang = rng.uniform(-0.6, 0.6) + (0 if rng.random() < 0.5 else math.pi)
      L = rng.uniform(50, 80)
      d.line((lx, ly, lx + L * math.cos(ang), ly + L * 0.35 * abs(math.sin(ang)) + 20), fill=200, width=7)
  layer = layer.filter(ImageFilter.GaussianBlur(1.2))
  return Image.composite(Image.new("RGB", (w, h), (52, 70, 62)), im, layer)


ART = {"art_mountains": art_mountains, "art_enso": art_enso, "art_fields": art_fields, "art_bamboo": art_bamboo,
       "art_fields_warm": lambda: art_fields(seed=5, cols=((168, 128, 96), (222, 212, 192), (82, 92, 112)))}


def build_art(out_dir: Path, art_id: str, w: float, h: float, frame: str = "oak") -> None:
  """Framed print, back on local x = 0, facing local +x; centred on (0, 0, 0) in y/z."""
  tex = out_dir / "textures"
  tex.mkdir(parents=True, exist_ok=True)
  ART[art_id]().convert("RGB").save(tex / f"{art_id}.jpg", quality=86)
  fw, depth, mat_w = 0.025, 0.03, 0.05
  frame_m, canvas_m = Mesh(), Mesh()
  y0, y1, z0, z1 = -w / 2, w / 2, -h / 2, h / 2
  frame_m.box((0, y0, z0), (depth, y0 + fw, z1))
  frame_m.box((0, y1 - fw, z0), (depth, y1, z1))
  frame_m.box((0, y0, z0), (depth, y1, z0 + fw))
  frame_m.box((0, y0, z1 - fw), (depth, y1, z1))
  frame_m.box((0, y0 + fw, z0 + fw), (0.006, y1 - fw, z1 - fw), faces="x")  # back board
  mat = Mesh()  # white passe-partout
  i0, i1, k0, k1 = y0 + fw, y1 - fw, z0 + fw, z1 - fw
  for lo, hi in (((i0, k0), (i0 + mat_w, k1)), ((i1 - mat_w, k0), (i1, k1)), ((i0, k0), (i1, k0 + mat_w)), ((i0, k1 - mat_w), (i1, k1))):
    mat.quad([(depth - 0.01, lo[0], lo[1]), (depth - 0.01, hi[0], lo[1]), (depth - 0.01, hi[0], hi[1]), (depth - 0.01, lo[0], hi[1])],
             [(0, 0)] * 4, (1, 0, 0))
  a0, a1, b0, b1 = i0 + mat_w, i1 - mat_w, k0 + mat_w, k1 - mat_w
  canvas_m.quad([(depth - 0.012, a0, b0), (depth - 0.012, a1, b0), (depth - 0.012, a1, b1), (depth - 0.012, a0, b1)],
                [(0, 1), (1, 1), (1, 0), (0, 0)], (1, 0, 0))
  fcol = {"oak": [0.78, 0.66, 0.5, 1], "black": [0.06, 0.06, 0.06, 1], "white": [0.92, 0.92, 0.9, 1]}[frame]
  write_gltf(out_dir / f"{art_id}.gltf", [
    (frame_m, {"name": "frame", "pbrMetallicRoughness": {"baseColorFactor": fcol, "metallicFactor": 0.0, "roughnessFactor": 0.6}}),
    (mat, {"name": "passepartout", "pbrMetallicRoughness": {"baseColorFactor": [0.95, 0.94, 0.91, 1], "metallicFactor": 0.0,
                                                             "roughnessFactor": 0.95}}),
    (canvas_m, {"name": "print", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicFactor": 0.0,
                                                           "roughnessFactor": 0.9}}),
  ], [f"textures/{art_id}.jpg"])


# ---------------------------------------------------------------------------------------------
# prop retints (idempotent)
# ---------------------------------------------------------------------------------------------

RETINT = {
  # Poly Haven terracotta pot -> matte white ceramic
  ("potted_plant_02", "potted_plant_02_pot"): {"baseColorFactor": [0.88, 0.87, 0.84, 1], "drop": ["baseColorTexture"],
                                               "roughnessFactor": 0.85},
  # black leather seat -> oatmeal fabric
  ("modern_arm_chair_01", "modern_arm_chair_01_pillow"): {"baseColorFactor": [0.68, 0.63, 0.56, 1],
                                                          "drop": ["baseColorTexture", "metallicRoughnessTexture"],
                                                          "roughnessFactor": 0.95, "metallicFactor": 0.0},
}


def retint_props(props_dir: Path) -> None:
  for (model, mname), spec in RETINT.items():
    p = props_dir / model / f"{model}.gltf"
    if not p.exists():
      continue
    g = json.loads(p.read_text())
    for m in g.get("materials", []):
      if m.get("name") != mname:
        continue
      pbr = m.setdefault("pbrMetallicRoughness", {})
      for k in spec.get("drop", []):
        pbr.pop(k, None)
      for k in ("baseColorFactor", "roughnessFactor", "metallicFactor"):
        if k in spec:
          pbr[k] = spec[k]
    p.write_text(json.dumps(g))
