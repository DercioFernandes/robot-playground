# NOTES: decisions, status, next steps

## Goal

Portfolio demo for a Physical AI engineer: Unitree G1 and Go2 walking under RL policies, fully client-side and hosted on GitHub Pages.

Phase 1 is sim, robots, scenes and UI. Navigation, localization and the LLM agent get interfaces only.

- **Audience:** recruiters and robotics engineers. It should feel like a real tool, not a toy.
- **Visual direction:** dark glass panels (slate-950 at 70% with blur), a teal accent (#5eead4) and amber for commanded values. Mono numerals in telemetry. Warm, lit 3D scenes contrast with the cool UI.

## Stack and why

- **Vite + React 19 + TypeScript + Tailwind 4.** It's an interactive SPA, which is the workspace default.
- **`@mujoco/mujoco` 4.2.0**, the official WASM bindings, single-threaded. Full `mjModel`/`mjData` access. It's single-threaded so GitHub Pages needs no COOP/COEP headers.
- **`onnxruntime-web` 1.31.1**, wasm backend, `numThreads=1` for the same header reason. Inference takes about 0.2 ms, so WebGPU isn't worth it for these MLPs.
- **three 0.187** for rendering. Geometry is built from the compiled MjModel.
- **Python tooling (uv) in `tools/model-prep`** generates everything in `public/sim/`. It is the only build-time Python. The site itself builds with Node alone.

### mjswan: evaluated, rejected

mjswan v0.14.0 is Apache-2.0. Its public `createEngine` API exposes no qpos, qvel or body poses, no state writes (needed for teleport and reset-at-pose) and no inference timing. It also needs Python, mjlab and torch tracing at build time, Node ≥ 24.19, and a forked MuJoCo.

The pieces it would have saved take about 150 lines here (`observations.ts`), checked against a Python reference.

## Key decisions

- **mjlab conventions are mirrored exactly:**
  - sim: 5 ms timestep, decimation 4, implicitfast, pyramidal cone, 10 iterations, 20 line-search iterations;
  - actuators: position-style, kp/kd from armature (G1) or the Go2 constants;
  - action: `default + scale·a`;
  - observations: the same term names, plus scale, clip and history.

  That's what lets SuperMimic checkpoints drop in.
- **The policy JSON sidecar comes from ONNX metadata,** because ORT-web can't read `metadata_props`.
- **Placeholder policies:**
  - G1: the mjlab flat velocity policy from the mjswan HF repo (Apache-2.0).
  - Go2: diasAiMaster/unitree-go2-velocity-flat (BSD-3 per its model card).
  - A Go1 fallback wasn't needed.
- **Scenes are procedural (`scenes.py` → `house.py`, `park.py`, `scene_lib.py`).** Simple box, plane and heightfield collisions. Furniture is visual-only glTF with invisible box colliders.
- **House = Sears "Magnolia" (1921, public domain), adapted for robots:** wider doors and halls, a straight stair, merged baths, the porch roof as a walkable `f2_` terrace. Furnished with 25 CC0 Poly Haven models plus primitive-built kitchen and bath fittings. Adaptations are listed in `tools/model-prep/attribution/house.md`.
- **Textures:** 22 CC0 PBR sets (Poly Haven, ambientCG) mapped by material-name prefix (`docs/SCENE_CONTRACT.md`), world-metre UVs, anti-tiling on ground materials, HDRI sky for outdoor scenes. Clear-coat was dropped from textured materials (it stalls SwiftShader).
- **Decor (`src/render/decor/`):** procedural instanced grass, flowers, bushes, rocks, trees and hedges, defined per scene in `scene.json`. About 370k tris in the house lot and 660k in the park, cut 4× on low quality. Trees get MJCF trunk colliders.
- **Gaussian splats were skipped:** they don't match the collision geometry and cost 20–100 MB per scene.
- **House interior floors are visual-only thin slabs.** The ground plane does the colliding, which avoids z-fighting and robot snags.
- **Heightfield fix:** MuJoCo normalizes `elevation` to [0,1] and reads row 0 as +y. The generator pre-normalizes, sets size[2] = true max, and flips the rows. The renderer reads the internal `hfield_data`, where row 0 = −y.
- **Cutaway:** `f2_*` geoms hide while the robot is downstairs.
- **Occluder fade:** `*_wall` / `*_rail` geoms fade when they block the camera.
- **Mobile:**
  - lower initial quality, plus a watchdog that degrades and then warns;
  - one panel at a time under 768 px;
  - the Controls sheet replaces the joystick while it's open.
- **`?touch` URL flag** forces the joystick, for testing on desktop.

## Verified after the maps rebuild (2026-12-20)

- `npx tsc -b` and `npm run build` pass.
- `verify_policy.py --forward 0.6`, 10 s, no falls:
  - house, G1: vx 0.53;
  - house, Go2: vx 0.70 (spawn ray from floor level via `--spawn=x,y,yaw,0`);
  - park, G1: vx 0.54;
  - park, Go2: vx 0.69.
- Chrome on the RTX 4050:
  - house at 75–130 fps; holding W for 3 s walked G1 1.7 m;
  - the "Upper floor" and "Ground floor" buttons both land standing;
  - park at 144 fps;
  - no console errors;
  - no horizontal scroll at 375/768/1440.
- Screenshots: `websites/.shots/merge/`.

## Verified (this session)

- **Headless Python** (MuJoCo 4.2.0), using `verify_policy.py`:
  - G1 flat: 16 s, no fall, vx 0.63 at a command of 0.69.
  - Go2 flat: 0.81 at a command of 0.69.
  - Go2 park: lawn, 10° ramp, hill, mound and rubble all pass. The 3.5 cm steps fail.
- **Browser** (Playwright, Chromium):
  - G1 walks at 0.94 m/s with a command of 1.0.
  - Go2 walks at 1.41 m/s with a command of 1.2.
  - Physics 200 Hz, policy 50 Hz, real-time factor 1.00, inference about 0.12–0.28 ms.
  - The house corridor walk and teleport upstairs work.
  - A drag push of 0.67 m is recovered.
  - The touch joystick drives the Go2.
  - The production build under `/robot-playground/` loads with no console errors, and the lazy switch to the other robot takes about 3.4 s.
- **Screenshots** at 375, 768 and 1440 are in `websites/.shots/`.

## QA pass (web-qa subagent) — fixed

- **Keyboard:** the scene select is now keyboard-operable. Robot shortcuts ignore form controls and any open modal.
- **How it works drawer:** traps focus, makes the app inert behind it, and returns focus to its opener.
- **Agent panel:** Esc closes it, it has `aria-expanded`, and focus moves into it and back to the pill.
- **Robot and scene switching:** uses `aria-disabled`, so focus stays put.
- **Slow-motion warning:** can be dismissed, and no longer blocks controls on mobile.
- **Mobile telemetry:** compact. Portrait screens shift the camera view so the robot stays visible.
- **Layout:** the map centres on the whole house. Telemetry and header no longer overlap at 768. The hide-controls button is 32 px.
- **Pause:** shows a chip and drops held keys.
- **Loading:** props load before the overlay clears, and `isLoaded` is false while loading.
- **Contrast:** small text raised to slate-300, and panels raised to 85% opacity.
- **Reduced motion:** orbit damping is off when reduced motion is requested.
- **Meta:** OG/Twitter tags plus `public/og.png`. After deploying, set `og:image` to an absolute URL.
- **Testing note:** a headed Playwright window that loses focus is throttled to 1 rAF per second. Call `page.bringToFront()` before measuring performance.

## Known issues / limits

- **Stairs can't be climbed.** Both placeholder policies are flat-terrain blind policies.
  - The house stairs are marked `traversable: false`, and "Teleport to floor" (labelled temporary) stands in for them.
  - The park steps (3.5 cm rise) stop the Go2. The rubble is reduced to 1–2.4 cm slabs, which it handles.
  - Fix: a rough-terrain policy with a height-scan observation term.
- **The G1 rough policy isn't used:** it needs a height scan, which needs a ray-cast observation term.
- **The Go2 policy license** is stated on the HF model card only; the repo has no LICENSE file. Swap it for your own checkpoint before any commercial use.
- **First load** is about 10–15 MB gzipped: ORT wasm 3.9 MB, MuJoCo wasm 1.8 MB, JS 310 KB, plus robot meshes (G1 6.7 MB raw) and the scene. Meshes are STL and could become Draco/meshopt glTF for the visuals.
- **Vite warns "module externalized for browser compatibility"** from mujoco.js's Node branch. This is harmless.
- **On a slow device the sim runs in slow motion** (real-time factor < 1) rather than skipping policy steps, which keeps the policy stable. The UI warns when this happens.
- **`scene-shot` renders with SwiftShader**, so with the textured scenes it runs at about 1 fps and the sim crawls. Walking looks broken there but isn't: on the RTX 4050 in Chrome the house runs at 75–120 fps and the park at 144 fps, and W walks normally. `tp:` takes the **base** height (about 0.8 for G1), not the floor height.
- **Map QA (web-qa, 2026-12-20): fixed.**
  - Open doors now collide; the lav door swings into the lav.
  - Kitchen and lav floors no longer z-fight (room finishes sit 3 mm above the base floor).
  - Yard bushes are kept 1 m+ off walls and are smaller.
  - Bush cores are flat green, not black.
  - Picture-frame and clock glass is clear: Poly Haven's jpg-only glTF made it an opaque slab; `fetch_polyhaven.py` now patches BLEND materials.
  - Park slide no longer runs through the swing set; the spring rider is out of the swing arc.
  - Ramp deck now reaches its walls (no grassy trench).
  - A ring bench no longer sits on a playground bench.
- **Map QA: still open (minor).**
  - G1 isn't offered in the park (`catalog.ts` scenes), and `?scene=park&robot=g1` silently switches to the house.
  - Small gaps in the park ring path's regions show "—".
  - G1's rightward drift scrapes the 1.7 m stair-hall walkway.
  - The sun-room pot collider is about 15 cm wider than the pot.
  - At a 0.6 m/s command, the Go2 flat policy stalls about halfway up the 10° ramp. This was the same before the QA fixes.
- **Small visual nits:** the fireplace mantel also shows on the chimney's back face; interior walls in shade read slightly cool; leaves and hedges use a grass texture as a stand-in; conifers look flat up close.
- **Git Bash rewrites `/robot-playground/`** in `BASE_PATH`. Use `MSYS_NO_PATHCONV=1` locally. CI is unaffected.

## Next steps

1. **NavigationService:** A* over `regions.json` connections, then pure pursuit to `setVelocityCommand`. Wire up the `go_to` and `stop` tools.
2. **Stair-capable locomotion:** add a `height_scan` observation term using `mj_ray` on a grid, and train or borrow a rough-terrain G1/Go2 policy. Then set the stair connections to traversable.
3. **AgentBridge:** an LLM tool-use loop over `AGENT_TOOLS` and a chat panel, calling Claude through `src/agent/transport.ts` → `proxy/` (the key stays in the Worker; $10/month workspace cap). Setup in `docs/AGENT_PROXY.md`.
4. **Drop in SuperMimic:** run `policy_config.py`, register any new observation terms, and add a `set_style` switch.
5. **GEAR-SONIC style mode** (G1): encoder + decoder ONNX (about 90 MB, opt-in) driven by precomputed motion clips. See ARCHITECTURE.md.
6. **Visual polish:** warmer indoor fill light, a real foliage texture, and meshopt-compressed robot visuals.
