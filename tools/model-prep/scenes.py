"""Generate the browser scenes (MJCF + scene.json + regions.json).

  uv run python scenes.py --kaykit <KayKit-Furniture-Bits-1.0 clone>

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

from house import build_house
from park import build_park

if __name__ == "__main__":
  ap = argparse.ArgumentParser()
  ap.add_argument("--kaykit", type=Path, help="KayKit-Furniture-Bits-1.0/addons/kaykit_furniture_bits/Assets/gltf")
  ap.add_argument("--only", choices=["house", "park"], default=None)
  args = ap.parse_args()
  if args.only in (None, "house"):
    if not args.kaykit:
      raise SystemExit("--kaykit is required for the house scene")
    build_house(args.kaykit)
  if args.only in (None, "park"):
    build_park()
