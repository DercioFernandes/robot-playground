"""Small glTF toolkit for the beach_villa scene: merged meshes with optional normals, UVs and vertex
colours, one primitive per material, plus procedural textures (all original work, CC0).

Coordinates are MuJoCo world (z up, metres); the writer converts to glTF y-up: (x, y, z) -> (x, z, -y).
The renderer stands props / shells back up (rotation.x = pi/2).
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont


def srgb_lin(c: float) -> float:
  return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def hexc(h: str, a: int = 255) -> tuple[int, int, int, int]:
  """'#rrggbb' -> linear RGBA8 vertex colour (glTF COLOR_0 is linear)."""
  h = h.lstrip("#")
  r, g, b = (int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))
  return (round(srgb_lin(r) * 255), round(srgb_lin(g) * 255), round(srgb_lin(b) * 255), a)


def lin_factor(h: str, a: float = 1.0) -> list[float]:
  """'#rrggbb' -> linear baseColorFactor."""
  h = h.lstrip("#")
  return [round(srgb_lin(int(h[i:i + 2], 16) / 255), 4) for i in (0, 2, 4)] + [a]


class Mesh:
  """Triangle soup builder. Normals are computed at write time (flat per face unless `smooth`)."""

  def __init__(self, smooth: bool = False) -> None:
    self.P: list = []
    self.U: list = []
    self.C: list = []
    self.N: list = []  # explicit normals (only when every vertex has one)
    self.I: list = []
    self.smooth = smooth

  def v(self, p, uv=(0.0, 0.0), c=(255, 255, 255, 255), n=None) -> int:
    self.P.append(p)
    self.U.append(uv)
    self.C.append(c)
    if n is not None:
      self.N.append(n)
    return len(self.P) - 1

  def tri(self, a, b, c) -> None:
    self.I += [a, b, c]

  def quad(self, ps, c, uvs=None, out=None) -> None:
    """Quad (4 points in order). `out`: wanted facing; the winding is flipped to match."""
    ps = [tuple(map(float, p)) for p in ps]
    uvs = uvs or [(0, 0), (1, 0), (1, 1), (0, 1)]
    if out is not None:
      n = np.cross(np.subtract(ps[1], ps[0]), np.subtract(ps[3], ps[0]))
      if np.dot(n, out) < 0:
        ps, uvs = ps[::-1], uvs[::-1]
    b = len(self.P)
    for p, uv in zip(ps, uvs):
      self.v(p, uv, c)
    self.I += [b, b + 1, b + 2, b, b + 2, b + 3]

  def box(self, lo, hi, c, tile: float | None = None, faces: str = "xXyYzZ") -> None:
    """Axis-aligned box. tile: world-space UV scale (metres per texture repeat) per face plane."""
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    if x1 - x0 <= 1e-5 or y1 - y0 <= 1e-5 or z1 - z0 <= 1e-5:
      return
    F = {
      "x": ([(x0, y0, z0), (x0, y1, z0), (x0, y1, z1), (x0, y0, z1)], (-1, 0, 0), (1, 2)),
      "X": ([(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)], (1, 0, 0), (1, 2)),
      "y": ([(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)], (0, -1, 0), (0, 2)),
      "Y": ([(x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1)], (0, 1, 0), (0, 2)),
      "z": ([(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)], (0, 0, -1), (0, 1)),
      "Z": ([(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)], (0, 0, 1), (0, 1)),
    }
    for f in faces:
      ps, out, (ia, ib) = F[f]
      uvs = [(p[ia] / tile, p[ib] / tile) for p in ps] if tile else None
      self.quad(ps, c, uvs, out)

  def obox(self, ctr, half, yaw, c, tile=None, pitch=0.0, faces="xXyYzZ") -> None:
    """Oriented box: yaw about z, then pitch about the box's local y."""
    m = Mesh()
    m.box([-h for h in half], half, c, tile, faces)
    cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    b = len(self.P)
    for p, uv in zip(m.P, m.U):
      x, y, z = p
      x, z = x * cp + z * sp, -x * sp + z * cp
      x, y = x * cy - y * sy, x * sy + y * cy
      self.v((ctr[0] + x, ctr[1] + y, ctr[2] + z), uv, c)
    self.I += [b + i for i in m.I]

  def beam(self, p, q, t, c, t2=None) -> None:
    """Square-section beam from p to q (half thickness t, second axis t2)."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    e1 = q - p
    L = np.linalg.norm(e1)
    if L < 1e-6:
      return
    e1 /= L
    a = np.array([0, 0, 1.0]) if abs(e1[2]) < 0.9 else np.array([1.0, 0, 0])
    e2 = np.cross(e1, a)
    e2 /= np.linalg.norm(e2)
    e3 = np.cross(e1, e2)
    t2 = t if t2 is None else t2
    def cr(base, s2, s3):
      return tuple(base + e2 * s2 * t + e3 * s3 * t2)
    for s in (1, -1):
      self.quad([cr(p, s, -1), cr(q, s, -1), cr(q, s, 1), cr(p, s, 1)], c, out=s * e2)
      self.quad([cr(p, -1, s), cr(q, -1, s), cr(q, 1, s), cr(p, 1, s)], c, out=s * e3)
    self.quad([cr(p, -1, -1), cr(p, 1, -1), cr(p, 1, 1), cr(p, -1, 1)], c, out=-e1)
    self.quad([cr(q, -1, -1), cr(q, 1, -1), cr(q, 1, 1), cr(q, -1, 1)], c, out=e1)

  def cyl(self, ctr, r, z0, z1, c, n=8, caps=True, r1=None, uv=None) -> None:
    """Vertical (tapered) cylinder. uv: (u0, u1, v0, v1) wrapped around the side."""
    r1 = r if r1 is None else r1
    b = len(self.P)
    for i in range(n + 1):
      a = 2 * math.pi * i / n
      ca, sa = math.cos(a), math.sin(a)
      u = (uv[0] + (uv[1] - uv[0]) * i / n) if uv else i / n
      self.v((ctr[0] + r * ca, ctr[1] + r * sa, z0), (u, uv[2] if uv else 0), c, None)
      self.v((ctr[0] + r1 * ca, ctr[1] + r1 * sa, z1), (u, uv[3] if uv else 1), c, None)
    for i in range(n):
      a0, a1, b0, b1 = b + 2 * i, b + 2 * i + 2, b + 2 * i + 1, b + 2 * i + 3
      self.I += [a0, a1, b1, a0, b1, b0]
    if caps:
      for z, rr, up in ((z1, r1, True), (z0, r, False)):
        cc = self.v((ctr[0], ctr[1], z), (0.5, 0.5), c)
        ring = [self.v((ctr[0] + rr * math.cos(2 * math.pi * i / n), ctr[1] + rr * math.sin(2 * math.pi * i / n), z), (0.5, 0.5), c)
                for i in range(n)]
        for i in range(n):
          a, bb = ring[i], ring[(i + 1) % n]
          self.I += [cc, a, bb] if up else [cc, bb, a]

  def blob(self, ctr, radii, c, rng, sub=1, jitter=0.15, cfn=None, flat_bottom=False) -> None:
    """Lumpy ellipsoid (subdivided icosahedron) with smooth outward normals."""
    vs, fs = icosphere(sub)
    b = len(self.P)
    for v in vs:
      k = 1 + rng.uniform(-jitter, jitter)
      p = (ctr[0] + v[0] * radii[0] * k, ctr[1] + v[1] * radii[1] * k, ctr[2] + v[2] * radii[2] * k)
      if flat_bottom and p[2] < ctr[2] - radii[2] * 0.35:
        p = (p[0], p[1], ctr[2] - radii[2] * 0.35)
      n = np.array([v[0] / radii[0], v[1] / radii[1], v[2] / radii[2]])
      n /= np.linalg.norm(n)
      self.v(p, ((p[0] + p[1]) * 0.35, p[2] * 0.35), cfn(v) if cfn else c, tuple(n))
    self.I += [b + i for f in fs for i in f]


_ICO: dict[int, tuple] = {}


def icosphere(sub: int):
  if sub in _ICO:
    return _ICO[sub]
  t = (1 + 5 ** 0.5) / 2
  vs = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1),
        (-t, 0, -1), (-t, 0, 1)]
  vs = [tuple(np.array(v) / np.linalg.norm(v)) for v in vs]
  fs = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
        (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
  for _ in range(sub):
    cache: dict = {}
    nf = []
    def mid(a, b):
      k = (min(a, b), max(a, b))
      if k not in cache:
        m = np.add(vs[a], vs[b])
        vs.append(tuple(m / np.linalg.norm(m)))
        cache[k] = len(vs) - 1
      return cache[k]
    for a, b, c in fs:
      ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
      nf += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
    fs = nf
  # outward winding
  out = []
  for a, b, c in fs:
    n = np.cross(np.subtract(vs[b], vs[a]), np.subtract(vs[c], vs[a]))
    out.append((a, b, c) if np.dot(n, vs[a]) > 0 else (a, c, b))
  _ICO[sub] = (vs, out)
  return _ICO[sub]


def _normals(P: np.ndarray, I: np.ndarray, smooth: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Returns (P, I, N); flat shading splits vertices per face."""
  tris = I.reshape(-1, 3)
  fn = np.cross(P[tris[:, 1]] - P[tris[:, 0]], P[tris[:, 2]] - P[tris[:, 0]])
  if smooth:
    N = np.zeros_like(P)
    for k in range(3):
      np.add.at(N, tris[:, k], fn)
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
    return P, I, N
  fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-9)
  return P, I, fn


def write_gltf(path: Path, prims: list[tuple[Mesh, dict]], images: list[str]) -> int:
  """prims: (mesh, glTF material dict). images: URIs, texture i = image i. Returns total bytes."""
  path.parent.mkdir(parents=True, exist_ok=True)
  buf = bytearray()
  views, accs, prim_js, mats = [], [], [], []

  def add(arr: np.ndarray, comp: int, typ: str, target: int, minmax=False, normalized=False, stride=None) -> int:
    while len(buf) % 4:
      buf.append(0)
    data = arr.tobytes()
    views.append({"buffer": 0, "byteOffset": len(buf), "byteLength": len(data), "target": target})
    if stride:
      views[-1]["byteStride"] = stride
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
    P = np.array(mesh.P, np.float64)
    I = np.array(mesh.I, np.int64)
    U = np.array(mesh.U, np.float32)
    C = np.array(mesh.C, np.uint8)
    if len(mesh.N) == len(mesh.P):
      N = np.array(mesh.N, np.float64)
    elif mesh.smooth or not getattr(mesh, "flat", False):
      # boxes / quads have their own vertices per face, so per-vertex averaging is flat shading for
      # them and smooth shading for lathes / cylinders: no need to un-index (a third of the size)
      P, I, N = _normals(P, I, True)
    else:
      # flat: un-index
      tris = I.reshape(-1, 3)
      _, _, fnrm = _normals(P, I, False)
      idx = tris.reshape(-1)
      P, U, C = P[idx], U[idx], C[idx]
      N = np.repeat(fnrm, 3, axis=0)
      I = np.arange(len(idx))
    Pg = np.stack([P[:, 0], P[:, 2], -P[:, 1]], 1).astype(np.float32)
    Ng = np.stack([N[:, 0], N[:, 2], -N[:, 1]], 1).astype(np.float32)
    # KHR_mesh_quantization: normals as normalized int8 (padded to 4 bytes per vertex)
    Nq = np.zeros((len(Ng), 4), np.int8)
    Nq[:, :3] = np.clip(np.round(Ng * 127), -127, 127).astype(np.int8)
    attrs = {"POSITION": add(Pg, 5126, "VEC3", 34962, True), "NORMAL": add(Nq, 5120, "VEC3", 34962, normalized=True, stride=4)}
    if mat.get("pbrMetallicRoughness", {}).get("baseColorTexture") or mat.get("emissiveTexture") or mat.get("normalTexture"):
      attrs["TEXCOORD_0"] = add(U, 5126, "VEC2", 34962)
    if not mat.pop("_novc", False):
      attrs["COLOR_0"] = add(C, 5121, "VEC4", 34962, normalized=True)
    if len(Pg) < 65535:
      idx = add(I.astype(np.uint16), 5123, "SCALAR", 34963)
    else:
      idx = add(I.astype(np.uint32), 5125, "SCALAR", 34963)
    mats.append(mat)
    prim_js.append({"attributes": attrs, "indices": idx, "material": len(mats) - 1})

  bin_name = path.stem + ".bin"
  (path.parent / bin_name).write_bytes(bytes(buf))
  g = {
    "asset": {"version": "2.0", "generator": "beach_villa_gltf.py"},
    "scene": 0,
    "scenes": [{"nodes": [0]}],
    "nodes": [{"mesh": 0, "name": path.stem}],
    "meshes": [{"name": path.stem, "primitives": prim_js}],
    "materials": mats,
    "buffers": [{"uri": bin_name, "byteLength": len(buf)}],
    "bufferViews": views,
    "accessors": accs,
  }
  used = sorted({k for m in mats for k in m.get("extensions", {})} | {"KHR_mesh_quantization"})
  g["extensionsUsed"] = used
  g["extensionsRequired"] = ["KHR_mesh_quantization"]
  if images:
    g["images"] = [{"uri": u} for u in images]
    g["samplers"] = [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}]
    g["textures"] = [{"sampler": 0, "source": i} for i in range(len(images))]
  text = json.dumps(g)
  path.write_text(text)
  return len(buf) + len(text)


def material(name: str, color="#ffffff", rough=0.8, metal=0.0, tex: int | None = None, emissive: str | None = None,
             estr: float = 1.0, etex: int | None = None, double=False, alpha: str | None = None, ntex: int | None = None,
             nscale: float = 1.0) -> dict:
  m = {"name": name, "pbrMetallicRoughness": {"baseColorFactor": lin_factor(color), "metallicFactor": metal, "roughnessFactor": rough}}
  if tex is not None:
    m["pbrMetallicRoughness"]["baseColorTexture"] = {"index": tex}
  if ntex is not None:
    m["normalTexture"] = {"index": ntex, "scale": nscale}
  if emissive:
    m["emissiveFactor"] = lin_factor(emissive)[:3]
    if etex is not None:
      m["emissiveTexture"] = {"index": etex}
    if estr != 1.0:
      m["extensions"] = {"KHR_materials_emissive_strength": {"emissiveStrength": estr}}
  if double:
    m["doubleSided"] = True
  if alpha:
    m["alphaMode"] = alpha
    if alpha == "MASK":
      m["alphaCutoff"] = 0.5
  return m


# ---------------------------------------------------------------------------------------------
# noise + textures
# ---------------------------------------------------------------------------------------------

def tile_noise(n: int, cells: int, seed: int) -> np.ndarray:
  """Tileable value noise in [0, 1], n x n pixels, `cells` lattice cells per side."""
  rng = np.random.default_rng(seed)
  g = rng.random((cells, cells))
  x = np.arange(n) * cells / n
  i0 = np.floor(x).astype(int)
  f = x - i0
  f = f * f * (3 - 2 * f)
  i1 = (i0 + 1) % cells
  a = g[i0][:, i0]
  b = g[i0][:, i1]
  c = g[i1][:, i0]
  d = g[i1][:, i1]
  fx = f[None, :]
  fy = f[:, None]
  return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy


def fbm_tile(n: int, seed: int, octaves=((4, 0.5), (8, 0.25), (16, 0.15), (32, 0.1))) -> np.ndarray:
  out = np.zeros((n, n))
  for i, (cells, w) in enumerate(octaves):
    out += tile_noise(n, cells, seed + i * 17) * w
  return out / sum(w for _, w in octaves)


def height_to_normal(h: np.ndarray, strength: float) -> Image.Image:
  dx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * strength
  dy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * strength
  n = np.stack([-dx, dy, np.ones_like(h)], -1)
  n /= np.linalg.norm(n, axis=-1, keepdims=True)
  return Image.fromarray(((n * 0.5 + 0.5) * 255).astype(np.uint8))


def sand_texture(path: Path, n: int = 512, seed: int = 3) -> None:
  """Near-white sand grain (tinted by vertex colour): fine speckle + soft ripples."""
  rng = np.random.default_rng(seed)
  base = fbm_tile(n, seed)
  speck = rng.random((n, n))
  y = np.arange(n)[:, None] / n
  x = np.arange(n)[None, :] / n
  ripple = 0.5 + 0.5 * np.sin(2 * np.pi * (y * 6 + 0.35 * np.sin(2 * np.pi * x * 2) + 0.25 * tile_noise(n, 4, seed + 5)))
  v = 0.86 + 0.1 * (base - 0.5) + 0.012 * ripple + 0.08 * (speck - 0.5)
  v[speck > 0.985] *= 0.7  # dark grains
  v[speck < 0.01] = 1.0  # shell bits
  img = np.clip(np.stack([v * 1.0, v * 0.985, v * 0.955], -1), 0, 1)
  Image.fromarray((img * 255).astype(np.uint8)).save(path, quality=86)


def canopy_texture(path: Path, n: int = 256, seed: int = 9) -> None:
  """Leafy clumps (greyscale-ish, tinted by vertex colour)."""
  rng = np.random.default_rng(seed)
  img = Image.new("L", (n, n), 120)
  d = ImageDraw.Draw(img)
  for _ in range(1600):
    x, y = rng.random(2) * n
    r = rng.uniform(2, 6)
    v = int(rng.uniform(80, 235))
    for ox in (-n, 0, n):
      for oy in (-n, 0, n):
        d.ellipse([x + ox - r, y + oy - r * 0.7, x + ox + r, y + oy + r * 0.7], fill=v)
  img = img.filter(ImageFilter.GaussianBlur(0.6))
  a = np.asarray(img, float) / 255
  rgb = np.stack([a * 0.95, a, a * 0.9], -1)
  Image.fromarray((rgb * 255).astype(np.uint8)).save(path, quality=85)


def kawara_texture(path_albedo: Path, path_normal: Path, n: int = 256) -> None:
  """Japanese glazed roof tiles (one tile = 0.3 m wide x 0.3 m course): rounded channel rows, glaze
  sheen variation. Greyscale-green; tint with baseColorFactor."""
  x = np.arange(n)[None, :] / n
  y = np.arange(n)[:, None] / n
  per_x, per_y = 4, 4  # 4 x 4 tiles per texture (1.2 m)
  u = (x * per_x) % 1.0
  v = (y * per_y) % 1.0
  ridge = np.sin(np.pi * u) ** 0.6  # rounded tile
  lap = np.clip((v - 0.82) / 0.18, 0, 1)  # lap shadow at the course edge
  h = ridge * 0.8 - lap * 0.6 + 0.12 * fbm_tile(n, 21)
  rng = np.random.default_rng(4)
  shade = rng.uniform(0.85, 1.12, (per_y, per_x))
  sx = np.floor(x * per_x).astype(int) % per_x
  sy = np.floor(y * per_y).astype(int) % per_y
  tile_tint = shade[sy, sx]
  base = (0.55 + 0.35 * ridge - 0.35 * lap) * tile_tint
  base += 0.06 * (fbm_tile(n, 33) - 0.5)
  rgb = np.clip(np.stack([base * 0.92, base, base * 0.96], -1), 0, 1)
  Image.fromarray((rgb * 255).astype(np.uint8)).save(path_albedo, quality=88)
  height_to_normal(h, 3.0).save(path_normal)


def jp_font(size: int, bold: bool = True):
  for f in (("C:/Windows/Fonts/YuGothB.ttc" if bold else "C:/Windows/Fonts/YuGothM.ttc"), "C:/Windows/Fonts/msgothic.ttc",
            "C:/Windows/Fonts/meiryob.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"):
    try:
      return ImageFont.truetype(f, size)
    except OSError:
      continue
  return ImageFont.load_default()


def mincho_font(size: int):
  for f in ("C:/Windows/Fonts/yumindb.ttf", "C:/Windows/Fonts/YuMinDB.ttf", "C:/Windows/Fonts/msmincho.ttc", "C:/Windows/Fonts/yumin.ttf"):
    try:
      return ImageFont.truetype(f, size)
    except OSError:
      continue
  return jp_font(size)
