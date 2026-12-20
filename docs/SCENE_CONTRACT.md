# Scene contract (shared by the scene, texture and decor work)

## Visual direction

**Clean semi-realistic architectural visualisation.** That means:
- real PBR textures: wood grain, tile grout, plaster, grass;
- soft daylight with an HDRI sky;
- furniture with real-world proportions. Low-poly is fine if the materials are good.

Avoid the current toy look: flat colours, cartoon trees, oversized props. Every scene must look like the same world.

## Material names (MJCF `<material name>` → texture set)

The renderer (`src/render/materials.ts`) picks the texture set by **name prefix**.

- The MJCF `rgba` **tints** the texture, so texture albedos are near-neutral and bright.
- Textures tile in **world space at real-world scale**. For example, oak planks are about 0.18 m wide, and a 0.6 m tile repeats every 0.6 m on any box face, horizontal or vertical.

| Prefix | Look | Typical use |
|---|---|---|
| `wood_floor` | oak plank floor | living areas |
| `wood_dark` | dark walnut | stair treads, primitive furniture, doors |
| `wood` | (legacy alias of `wood_floor`) | |
| `tile_floor` | large ceramic or stone floor tile | kitchen, bath, entry |
| `tile_wall` | small subway or ceramic tile | kitchen backsplash, bathroom walls |
| `carpet` | short-pile carpet | bedrooms, office |
| `wall_paint` | painted plaster (tint with rgba) | interior walls |
| `wall_brick` | brick | accent and fireplace walls |
| `wall` / `plaster` | (legacy alias of `wall_paint`) | |
| `facade` | exterior render or siding | outside face of exterior walls |
| `cabinet` | painted wood (tint) | kitchen units |
| `marble` / `stone_counter` | polished stone | worktops |
| `fabric` | woven fabric | primitive soft furnishings |
| `concrete` | concrete | steps, slabs |
| `paving` | stone pavers | paths, patios |
| `gravel` | gravel | drives, paths |
| `asphalt` | asphalt | road or drive |
| `deck_wood` | weathered outdoor planks | decks, benches |
| `dirt` / `soil` | bare earth or mulch | flower beds |
| `grass` | lawn | ground, hfield |
| `stone` | rough rock | rocks, rubble, walls |
| `bark` | tree bark | trunks |
| `leaves` | foliage | primitive canopies, hedges |
| `hedge` | clipped hedge | garden borders |
| `roof_tiles` | roof tiles | (only if a roof is used) |
| `water` | water (glossy, slightly transparent) | ponds |
| `metal_*` | brushed metal | rails, posts, appliances. Don't name a scene material exactly `metal`: the Go2 `robot.xml` already defines it and MJCF names must be unique. Use `metal_steel`, `metal_dark` |
| `glass` | glass | windows |
| `glow` | emissive | lamps, screens |
| `collider` | **invisible** (alpha 0, group 1) | prop colliders |

Unknown prefixes fall back to a plain tinted material.

## Decor (`scene.json` → `decor`), built by `src/render/decor.ts`

Decor is visual only and never simulated. Coordinates are MuJoCo world (z up). Items are placed on `groundHeight(x, y)`, which ray-casts the collision geometry.

```json
{ "kind": "grass",   "polygon": [[x,y],...], "density": 40, "seed": 1, "height": 0.12 }
{ "kind": "flowers", "polygon": [[x,y],...], "density": 6,  "colors": ["#e84a5f", "#f9d56e", "#ffffff"] }
{ "kind": "bushes",  "points": [[x,y],...] | "polygon": [...], "density": 0.3, "scale": [0.5, 1.0] }
{ "kind": "rocks",   "points": [[x,y],...] | "polygon": [...], "density": 0.2, "scale": [0.1, 0.4] }
{ "kind": "trees",   "points": [[x,y],...], "scale": [0.8, 1.3], "species": "broadleaf" | "conifer" | "birch" }
{ "kind": "hedge",   "path": [[x,y],...], "height": 1.0, "width": 0.6 }
```

- `trees` draws the whole tree. The scene MJCF must add a **trunk collider** (a cylinder of about 0.15 m radius in group 0) at each point, so the robots can't walk through trees.
- Any polygon item takes `"exclude": [[[x,y],...], ...]` holes (for example the house footprint, paths and beds inside one big grass polygon).
- `grass` takes `"colors": [base, tip, dry]`. `trees` takes `"shadows": false` for distant tree lines.
- Flat visual-only geoms (paths, beds, street) go in MJCF group 2 with contype/conaffinity 0.
- `hedge` and `bushes` are visual only. Add box colliders in the MJCF where they should block.
- On `lowQuality` devices, decor must cut density by 4× or more. Keep the total instanced triangle count reasonable: grass ≤ 300k triangles at full quality.

## Rules for every scene

- **Walkable surfaces:**
  - flat collision boxes or planes, or the heightfield;
  - doorways ≥ 0.9 m wide;
  - corridors ≥ 1.1 m;
  - ≥ 0.8 m clear paths between furniture.
- **Furniture:** visual-only glTF props, each with an invisible box collider (`collider` material, group 1). Props must stand on the floor, face into the room, sit against walls with no gaps or overlaps, and not intersect each other.
- **Upper-floor naming:** upper-floor geoms are prefixed `f2_` and upper-floor props carry `"floor": "f2"`. This lets the dollhouse cutaway hide the upper floor while the robot is downstairs.
- **Roof:** no roof. The camera looks in from above.
- **`regions.json` (`robot-playground/regions@1`):**
  - one region per room;
  - a waypoint in open floor;
  - door connections;
  - a region tagged `stairs` on each floor that has stairs (teleport uses it);
  - stair connections `traversable: false`.
- **Spawn:** `scene.json` spawn points must be clear floor, so both G1 and Go2 stand there and can walk forward 2 m.
- **Licensing:** every third-party asset is CC0 or another license with no attribution trap, and is recorded in `tools/model-prep/attribution/<area>.md` with source URL, author and license.
