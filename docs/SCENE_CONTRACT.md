# Scene contract (shared by the scene, texture and decor work)

> **Screenshot budget (orchestrator, 2026-12-27, applies to every scenes-v2 agent):** the machine renders screenshots in software, one browser at a time, so screenshots are the bottleneck. `tools/scene-shot.mjs` now renders at most 900 x 560 (pass `--full` only for one final hero shot if really needed). Take the fewest views that answer your question, batch views into one scene-shot call, and **polish agents: after fixing, do ONE final screenshot round plus the g1/go2 robot check, then report. No extra re-check rounds.**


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
| `metal_*` | untextured shiny metal (tint) | rails, posts, appliances. Don't name a scene material exactly `metal`: the Go2 `robot.xml` already defines it and MJCF names must be unique. Use `metal_steel`, `metal_dark` |
| `glow` | emissive (legacy, soft) | lamps, screens |
| `collider` | **invisible** (alpha 0, group 1) | prop colliders |

### scenes-v2 texture sets (one tile = the real-world size given)

| Prefix(es) | Set | Look, tile size | Typical use and suggested rgba |
|---|---|---|---|
| `tatami` | tatami | rush mats with green cloth border (heri), 1.8 m tile = two 0.9 x 1.8 m mats; align a floor box's edges to multiples of 0.9 m | washitsu floor; rgba `1 1 1 1` (already coloured) |
| `shoji` | shoji_paper | white washi paper that glows faintly (self-lit, reads as backlit). The lattice is not in the texture: add thin `wood_*` slat boxes (≈ 0.03 m) in front | shoji screens, paper lamps; `1 0.98 0.94 1` |
| `light_oak`, `oak` | light_oak | pale oak laminate planks ≈ 0.2 m wide, 1.7 m tile | Japanese / Scandinavian floors, light furniture; `1 1 1 1` (warm pale), `0.9 0.9 0.88 1` for greyer |
| `painted_metal` | painted_metal | painted steel sheet, subtle wear, slightly metallic, 2.5 m tile | machines, racking, guards, columns, shutters; tint: safety yellow `0.95 0.75 0.15`, machine green `0.35 0.55 0.45`, grey `0.6 0.62 0.65` |
| `brushed_metal`, `stainless` | brushed_metal | brushed stainless (metalness 0.9), 1 m tile | counters, conveyors, fridges, sinks, hotel fixtures; `0.9 0.9 0.9 1` |
| `epoxy` | epoxy_floor | smooth coated concrete, glossy, anti-tiled, 2 m tile | factory floors; grey `0.7 0.72 0.72`, factory green `0.5 0.62 0.55`. Draw safety lines as thin `painted_metal_*` or plain boxes in group 2 |
| `vinyl` | vinyl_floor | speckled commercial vinyl tile, 0.3 m squares with seams (4 x 4 per 1.2 m tile) | conbini, corridors, offices; `0.95 0.95 0.93 1` |
| `stone_paving` | stone_paving | grey granite slabs, 0.4 m squares, 2 m tile | park plazas and paths, sidewalks (note: `paving` / `stone_path` keep the older irregular pavers) |
| `hotel_carpet` | hotel_carpet | loop-pile carpet with a square motif, 0.4 m repeat (1.6 m tile) | hotel rooms and corridors; tint the whole thing: burgundy `0.55 0.32 0.3`, navy `0.32 0.36 0.5`, taupe `0.62 0.56 0.5` |
| `leather` | leather | fine-grain leather, slightly glossy, 0.3 m tile | primitive sofas, headboards, chairs; brown `0.45 0.3 0.2`, black `0.15 0.15 0.16`, cream `0.9 0.86 0.78` |
| `terrazzo` | terrazzo | speckled terrazzo tiles 0.25 m, polished, 2 m tile | lobbies, conbini, station-like floors; `1 1 1 1` (light grey-beige) |
| `polished_stone`, `granite` | polished_stone | cream limestone/marble tiles ≈ 0.5-0.7 m, polished, 1.5 m tile | hotel bathroom, lobby, elevator hall; `1 1 1 1` |
| `asphalt`, `gravel` | (existing sets) | see the table above | roads, loading yards, park paths |

Prefix-order notes: `light_oak` is wood, every other `light_*` is an emissive panel; `oak*` maps to light_oak;
`painted_metal*` and `brushed_metal*` are textured, `metal_*` stays the untextured shiny metal.
`stone_paving*` is outdoor (like `asphalt`, `gravel`, `grass`): one such geom turns the HDRI sky on, override with `"sky"` (below).

### Special material features (by prefix)

| Prefix | What you get | Notes |
|---|---|---|
| `glass_*` (and `glass`) | clear glass: alpha-blended, glossy env-map reflections (stronger at grazing angles), double-sided, **casts no shadow** | rgba alpha = opacity (0.08 to 0.95; alpha 1 is read as 0.3). Windows `0.8 0.9 0.95 0.25`, cooler doors `0.85 0.92 0.95 0.2`. Give glass its own thin box (≥ 0.01 m half-thickness); visual-only glass goes in group 2 with contype/conaffinity 0, a door the robot must not walk through also needs a collider |
| `glass_frosted_*` | frosted glass: matte, opacity ≥ 0.55 | shower screens, office partitions, bathroom doors |
| `mirror_*` | mirror (metalness 1, roughness 0.03) with a **one-time reflection** of the room: a 512 px cube map taken from the mirror's centre after the props load (and again 2.5 s later, once textures have streamed in) | the reflection is static (the robot does not appear in it) and has no parallax; fine for bathroom and wardrobe mirrors. At most 4 mirrors per scene get a capture. Thin box (half-thickness ≈ 0.005 m) on the wall surface, rgba `0.95 0.95 0.95 1`, visual only (group 2) |
| `light_*` (not `light_oak`) | emissive panel in the rgba colour (emissive intensity 2.2: white saturates to a bright glow) | ceiling panels, downlight discs, lit signs (`0.2 0.6 1`), conbini fascia, lit windows of distant buildings (`1 0.8 0.5`), fridge strip lights. rgba brightness = strength (`0.5 0.5 0.5` is a dimmer white). **Does not light anything**: pair a ceiling panel with a scene.json light below it. Casts no shadow |
| `glow*` | older, softer emissive (intensity 1.2) | kept for the park lamps |

Unknown prefixes fall back to a plain tinted material.

## Scene lighting (`scene.json`)

All fields are optional; without them a scene looks exactly as before (sun + hemisphere + environment map).
Coordinates are MuJoCo world (z up, metres). Implemented in `SceneRenderer.setLighting`.

```json
{
  "sun": false,
  "exposure": 1.0,
  "ambient": 1.0,
  "sky": true,
  "lights": [
    { "type": "point", "pos": [x, y, 2.6], "color": "#fff1e0", "intensity": 6, "distance": 7 },
    { "type": "spot",  "pos": [x, y, 2.7], "target": [tx, ty, tz], "angle": 35, "penumbra": 0.6, "color": "#ffe2b0", "intensity": 25, "distance": 8 },
    { "type": "rect",  "pos": [x, y, 2.69], "size": [1.2, 0.3], "color": "#ffffff", "intensity": 10 }
  ]
}
```

- `sun`: `false` removes the directional sun and its shadow pass (use for windowless or night interiors, e.g. the conbini, factory hall, hotel at night). `{ "intensity": 1.5, "color": "#ffd8a8" }` overrides it (soft evening sun through the windows). Omit to keep the default sun.
- `exposure`: tone-mapping exposure, default 0.95. Interiors lit only by lamps usually want 1.0 to 1.3.
- `ambient`: multiplies the hemisphere fill and the environment-map light (default 1; 0.5 for a moodier room, 1.5 for a flat bright store).
- `ambientColor`: optional `[sky, ground]` colours for the hemisphere fill (default warm `["#fff4e6", "#6b5a45"]`). Night scenes use a cool blue pair, e.g. `["#5873c4", "#161c36"]`.
- `fog` (indoor scenes): `{"color": "#16142a", "near": 45, "far": 190}` overrides the default background-coloured 25-90 m fog; `false` turns it off.
- `skyGradient` (indoor scenes): `[[elevationDeg, "#rrggbb"], ...]` draws a world-locked gradient sky instead of the flat background colour (e.g. the Tokyo night sky over the city glow).
- `viewDistance`: camera far plane in metres for big city views (default 400; the Tokyo apartment uses 1500 so the real-scale city and tower draw).
- `sky`: `true` shows the HDRI sky behind the scene even indoors (city view behind the Tokyo apartment's or hotel's windows); `false` forces the dark studio background even if outdoor materials (asphalt, gravel...) are present.
- `lights`: at most **16** are used (8 on low-quality devices); keep it to **≤ 8** for a fast scene: every light costs shader time on every pixel. Prefer one light per room plus emissive `light_*` panels for the look.
  - `point`: bulb / downlight. `intensity` is in candela (three.js physical units, inverse-square falloff). Rule of thumb at 2.6 m ceiling height with `exposure` 1: **4 to 8** for a room light, 2 to 3 for a lamp.
  - `spot`: `target` defaults to straight down; `angle` = cone half-angle in degrees (default 45), `penumbra` 0 to 1 (default 0.5). Intensity in candela, about **15 to 30** for an accent light.
  - `rect`: an area light the size of a ceiling panel (`size` = [width, height] in metres, default 0.6 x 0.6), faces `target` (default straight down). `intensity` in nits, about **8 to 15**. Soft and even: best for store and office ceilings. Lights only standard materials (everything here) and never casts shadows.
  - `distance`: point/spot range in metres (0 = unlimited). Set it to about the room size: no shadows means light passes through walls, so a lamp would otherwise also light the floor of the next room.
  - `castShadow`: point/spot only, honoured for the first **2** lights that ask, only when shadows are on (desktop). Point-light shadows cost 6 extra renders: use one, for the main room light, if any.
  - `color`: `"#rrggbb"` or `[r, g, b]` (0 to 1). Warm white `#fff1e0` (homes, hotel), neutral `#ffffff` / cool `#eef4ff` (store, factory).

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
- **Loading a scene under construction:** `?robot=g1&scene=<id>` (or `go2`) loads any scene registered in `SCENES` (`src/config/catalog.ts`) even if it is not yet in that robot's picker list (`ROBOTS[robot].scenes`); unknown ids fall back to the robot's default scene, so a typo silently shows the house.
- **Licensing:** every third-party asset is CC0 or another license with no attribution trap, and is recorded in `tools/model-prep/attribution/<area>.md` with source URL, author and license.
