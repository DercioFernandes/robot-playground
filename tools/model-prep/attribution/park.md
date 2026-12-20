# Park scene and decor: asset attribution

No third-party assets are used by the park scene or the decor system.

- **Park layout** (`tools/model-prep/park.py` → `public/sim/scenes/park/`): generated procedurally
  (heightfield, MJCF primitives, terrain-draped path/bed meshes). Original work.
- **Decor** (`src/render/decor.ts`, `src/render/decor/*`): grass, flowers, bushes, hedges, rocks and
  trees are generated at load time from seeded procedural geometry. Leaf, needle, bark and stone
  textures are painted on a `<canvas>` at runtime (`src/render/decor/textures.ts`). Original work;
  nothing is downloaded, so `public/sim/decor/` is empty.
- Surface textures for MJCF materials (`grass`, `gravel`, `paving`, …) come from the texture set
  documented in `tools/model-prep/attribution/textures.md`.
