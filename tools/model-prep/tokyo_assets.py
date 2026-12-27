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
      floor_lit = rng.random() < (0.35 if style == 3 else 0.1)  # whole office floor on
      floor_col = rng.choice(cool + warm[2:]) if floor_lit else None
      for bb in range(8):
        bx = blk * 8 + bb
        x0, y0 = bx * CELL, s * CELL
        if floor_col is not None:
          col = floor_col
          k = rng.uniform(0.75, 1.0)
        elif rng.random() < 0.32:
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
    (z0, (70, 52, 60), 0.75),
    (-20.0, (150, 92, 84), 0.85),
    (-4.0, (255, 150, 96), 0.95),
    (2.0, (255, 170, 120), 0.95),
    (9.0, (214, 122, 128), 0.8),
    (17.0, (130, 96, 140), 0.45),
    (z1, (60, 70, 110), 0.0),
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


def build_skyline(out_dir: Path, seed: int = 11, landmark_dir: float = 1.22) -> dict:
  """Write out_dir/skyline.gltf (+ .bin, textures). Returns a summary."""
  rng = random.Random(seed)
  cx0, cy0 = 0.0, 4.0  # view centre (living room)
  towers = Mesh()
  roofs = Mesh()
  beacons = Mesh()
  placed: list[tuple[float, float, float, float]] = []
  lm_r = 57.0
  lmx, lmy = cx0 + lm_r * math.cos(landmark_dir), cy0 + lm_r * math.sin(landmark_dir)

  def blocks_landmark(x, y, w, d, top):
    ang = math.atan2(y - cy0, x - cx0)
    dist = math.hypot(x - cx0, y - cy0)
    half = math.atan2(max(w, d) * 0.6, dist)
    return abs(ang - landmark_dir) < half + 0.07 and top > -9

  def tower(x, y, w, d, top, uvs=1.0, bottom=-96.0):
    uo, vo = rng.random(), rng.randint(0, NS - 1) / NS

    def uvfn(f, p):
      a = p[0] if f in "yY" else p[1]
      return ((a - (x - w / 2 if f in "yY" else y - d / 2)) * uvs / TW + uo + (0.37 if f in "xX" else 0.0),
              (p[2] * uvs) / TH + vo)

    towers.box((x - w / 2, y - d / 2, bottom), (x + w / 2, y + d / 2, top), uvfn, faces="xXyY")
    roofs.box((x - w / 2, y - d / 2, top - 0.01), (x + w / 2, y + d / 2, top + 0.6 * uvs ** -1), faces="xXyYZ")

  n_near = n_far = tries = 0
  while n_near < 24 and tries < 30000:
    tries += 1
    ang = rng.uniform(-0.12 * math.pi, 1.12 * math.pi)
    dist = rng.uniform(26, 48)
    x, y = cx0 + dist * math.cos(ang), cy0 + dist * math.sin(ang)
    if y < 9 and abs(x) < 20:
      continue
    w, d = rng.uniform(9, 22), rng.uniform(9, 18)
    r = rng.random()
    top = rng.uniform(-32, 6) if r < 0.55 else (rng.uniform(6, 18) if r < 0.9 else rng.uniform(18, 34))
    if blocks_landmark(x, y, w, d, top):
      continue
    if any(abs(x - px) < (w + pw) / 2 + 2 and abs(y - py) < (d + pd) / 2 + 2 for px, py, pw, pd in placed):
      continue
    placed.append((x, y, w, d))
    tower(x, y, w, d, top)
    n_near += 1
    if top > 12:
      beacons.box((x - 0.45, y - 0.45, top + 0.6), (x + 0.45, y + 0.45, top + 1.4))
  # far band: scaled-down blocks (windows at half size) so they read as 2-3x farther away
  placed_far: list[tuple[float, float, float]] = []
  tries = 0
  while n_far < 46 and tries < 5000:
    tries += 1
    ang = rng.uniform(-0.2 * math.pi, 1.2 * math.pi)
    dist = rng.uniform(49, 56)
    x, y = cx0 + dist * math.cos(ang), cy0 + dist * math.sin(ang)
    w = rng.uniform(5, 11)
    top = rng.uniform(-14, 1) if rng.random() < 0.8 else rng.uniform(1, 7)
    if blocks_landmark(x, y, w, w, top):
      continue
    if any(abs(ang - a) < 0.045 and abs(dist - dd) < 4 for a, dd, _ in placed_far):
      continue
    placed_far.append((ang, dist, w))
    tower(x, y, w, w * rng.uniform(0.7, 1.2), top, uvs=2.2, bottom=-60.0)
    n_far += 1

  # landmark: Tokyo-Tower-style lattice (orange), base well below the horizon
  lattice = Mesh()
  white = Mesh()
  Ht, zb = 21.0, -9.0
  hw = lambda h: 2.6 * (1 - h / Ht) ** 1.9 + 0.08
  levels = [0.0, 0.06, 0.13, 0.2, 0.28, 0.36, 0.44, 0.5, 0.58, 0.66, 0.74, 0.8, 0.88]
  corners = [(1, 1), (-1, 1), (-1, -1), (1, -1)]
  pt = lambda lv, c: (lmx + c[0] * hw(lv * Ht), lmy + c[1] * hw(lv * Ht), zb + lv * Ht)
  for a, b2 in zip(levels, levels[1:]):
    target = white if 0.44 <= a < 0.5 or 0.74 <= a < 0.8 else lattice
    for i, c in enumerate(corners):
      target.beam(pt(a, c), pt(b2, c), 0.07)
      cn = corners[(i + 1) % 4]
      target.beam(pt(a, c), pt(b2, cn), 0.03)
      target.beam(pt(a, cn), pt(b2, c), 0.03)
      target.beam(pt(b2, c), pt(b2, cn), 0.04)
  for lv, s in ((0.44, 1.15), (0.74, 1.2)):  # main and top observation decks
    h = lv * Ht
    r = hw(h) * s + 0.25
    white.box((lmx - r, lmy - r, zb + h), (lmx + r, lmy + r, zb + h + 0.7))
  lattice.beam((lmx, lmy, zb + 0.88 * Ht), (lmx, lmy, zb + Ht + 3.0), 0.09)  # antenna
  beacons.box((lmx - 0.18, lmy - 0.18, zb + Ht + 3.0), (lmx + 0.18, lmy + 0.18, zb + Ht + 3.4))

  # horizon glow ring
  glow = Mesh()
  R, gz0, gz1 = 60.0, -50.0, 30.0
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
  facade = {"name": "city_facade", "pbrMetallicRoughness": {"baseColorFactor": [0.07, 0.08, 0.1, 1], "metallicFactor": 0.0,
                                                            "roughnessFactor": 0.6},
            "emissiveTexture": {"index": 0}, "emissiveFactor": [1.0, 1.0, 1.0]}
  roof = {"name": "city_roof", "pbrMetallicRoughness": {"baseColorFactor": [0.09, 0.1, 0.12, 1], "metallicFactor": 0.0,
                                                        "roughnessFactor": 0.9}}
  orange = {"name": "landmark_orange", "pbrMetallicRoughness": {"baseColorFactor": [0.1, 0.03, 0.0, 1], "metallicFactor": 0.0},
            "emissiveFactor": [1.0, 0.36, 0.06]}
  whitem = {"name": "landmark_white", "pbrMetallicRoughness": {"baseColorFactor": [0.1, 0.1, 0.1, 1], "metallicFactor": 0.0},
            "emissiveFactor": [1.0, 0.86, 0.66]}
  red = {"name": "beacon_red", "pbrMetallicRoughness": {"baseColorFactor": [0.1, 0.0, 0.0, 1], "metallicFactor": 0.0},
         "emissiveFactor": [1.0, 0.08, 0.04]}
  glowm = {"name": "horizon_glow", "alphaMode": "BLEND", "doubleSided": True,
           "pbrMetallicRoughness": {"baseColorTexture": {"index": 1}, "baseColorFactor": [0, 0, 0, 1], "metallicFactor": 0.0,
                                    "roughnessFactor": 1.0},
           "emissiveTexture": {"index": 1}, "emissiveFactor": [1.0, 1.0, 1.0]}
  write_gltf(out_dir / "skyline.gltf",
             [(towers, facade), (roofs, roof), (lattice, orange), (white, whitem), (beacons, red), (glow, glowm)],
             ["textures/city_windows.png", "textures/horizon_glow.png"])
  return {"near": n_near, "far": n_far, "landmark": (round(lmx, 1), round(lmy, 1))}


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
