"""Generate the browser scenes (MJCF + scene.json + regions.json).

  uv run python scenes.py [--only house|park] [--models <glTF folder dir>] [--kaykit <dir>]

House furniture is CC0 Poly Haven glTF folders in public/sim/scenes/house/props/<id>/,
fetched with fetch_polyhaven.py (see attribution/house.md). --kaykit is optional/legacy.

Scenes are written to public/sim/scenes/<id>/. Every scene MJCF <include>s
"robot.xml", which the browser (and verify_policy.py) supplies from
public/sim/robots/<id>/robot.xml.

Conventions (see README "Adding a scene"):
* Collision geometry is boxes/planes/heightfields only (fast). Furniture meshes
  are visual-only glTF props listed in scene.json; each gets a box collider here.
* Geoms on the upper floor are named "f2_*" so the renderer can cut that floor
  away while the robot is downstairs (dollhouse view).
* Scene geoms use groups 0-1 so ground raycasts never hit the robot (group 2/3).
"""


from __future__ import annotations

import argparse
from pathlib import Path

import importlib

from house import build_house
from park import build_park

# scenes-v2: one module per scene, tools/model-prep/<id>.py exposing build_<id>().
V2 = ["tokyo_apartment", "hotel_room", "factory", "city_park", "conbini", "beach_villa"]

if __name__ == "__main__":
  ap = argparse.ArgumentParser()
  ap.add_argument("--kaykit", type=Path, help="(legacy, optional) KayKit-Furniture-Bits-1.0/addons/kaykit_furniture_bits/Assets/gltf")
  ap.add_argument("--models", type=Path, help="dir of glTF model folders (default: public/sim/scenes/house/props)")
  ap.add_argument("--only", choices=["house", "park", *V2], default=None)
  args = ap.parse_args()
  if args.only in (None, "house"):
    build_house(args.kaykit, args.models)
  if args.only in (None, "park"):
    build_park()
  for sid in V2:
    if args.only in (None, sid):
      try:
        mod = importlib.import_module(sid)
      except ModuleNotFoundError:
        if args.only == sid:
          raise
        continue
      getattr(mod, f"build_{sid}")()
