"""Download Poly Haven (CC0) glTF models at 1k and shrink them for the web.

  uv run python fetch_polyhaven.py --raw <cache dir> --out ../../public/sim/scenes/house/props id1 id2 ...

Each model lands in <out>/<id>/ with its .gltf, .bin and textures/*.jpg (downscaled to
--tex px, re-encoded as jpg). The glTF folder structure is kept, so image URIs are unchanged.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import urllib.request
from pathlib import Path

from PIL import Image

API = "https://api.polyhaven.com"
UA = {"User-Agent": "robot-playground-asset-fetch/1.0"}


def get(url: str) -> bytes:
  req = urllib.request.Request(url, headers=UA)
  with urllib.request.urlopen(req, timeout=120) as r:
    return r.read()


def fetch_raw(asset: str, raw: Path, res: str = "1k") -> Path:
  d = raw / asset
  marker = d / ".done"
  if marker.exists():
    return d
  files = json.loads(get(f"{API}/files/{asset}"))
  g = files["gltf"][res]["gltf"]
  d.mkdir(parents=True, exist_ok=True)
  (d / f"{asset}.gltf").write_bytes(get(g["url"]))
  for rel, info in g["include"].items():
    p = d / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(get(info["url"]))
  marker.write_text("ok")
  return d


def shrink(asset: str, src: Path, dst: Path, tex: int) -> int:
  out = dst / asset
  if out.exists():
    shutil.rmtree(out)
  out.mkdir(parents=True)
  gltf = json.loads((src / f"{asset}.gltf").read_text())
  # Drop texture maps the web renderer does not need at this size? Keep all: diff, nor, arm.
  for img in gltf.get("images", []):
    uri = img["uri"]
    s = src / uri
    t = out / Path(uri).with_suffix(".jpg")
    t.parent.mkdir(parents=True, exist_ok=True)
    im = Image.open(s)
    im = im.convert("RGB")
    if max(im.size) > tex:
      im.thumbnail((tex, tex), Image.LANCZOS)
    im.save(t, "JPEG", quality=82, optimize=True)
    img["uri"] = Path(uri).with_suffix(".jpg").as_posix()
    img.pop("mimeType", None)
  # Poly Haven's 1k glTF ships jpg only, so BLEND "glass" materials point at an opaque texture
  # and render as a dark slab over the artwork. Make them plain clear glass instead.
  for m in gltf.get("materials", []):
    if m.get("alphaMode") == "BLEND":
      pbr = m.setdefault("pbrMetallicRoughness", {})
      pbr.pop("baseColorTexture", None)
      pbr.pop("metallicRoughnessTexture", None)
      pbr["baseColorFactor"] = [1.0, 1.0, 1.0, 0.12]
      pbr["metallicFactor"] = 0.0
      pbr["roughnessFactor"] = 0.05
  for buf in gltf.get("buffers", []):
    shutil.copy2(src / buf["uri"], out / buf["uri"])
  tmp = out / f"{asset}.gltf.tmp"
  tmp.write_text(json.dumps(gltf))
  os.replace(tmp, out / f"{asset}.gltf")
  return sum(f.stat().st_size for f in out.rglob("*") if f.is_file())


if __name__ == "__main__":
  ap = argparse.ArgumentParser()
  ap.add_argument("--raw", type=Path, required=True)
  ap.add_argument("--out", type=Path, required=True)
  ap.add_argument("--tex", type=int, default=512)
  ap.add_argument("assets", nargs="+")
  a = ap.parse_args()
  total = 0
  for asset in a.assets:
    src = fetch_raw(asset, a.raw)
    n = shrink(asset, src, a.out, a.tex)
    total += n
    print(f"{asset:32s} {n / 1e6:6.2f} MB")
  print(f"total {total / 1e6:.2f} MB")
