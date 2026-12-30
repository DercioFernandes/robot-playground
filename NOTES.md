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

## Realism rule (owner, 2026-12-20)

The sim must behave like the real robot: **no ground truth in the control or navigation loop.** Truth is allowed only for scoring and debug overlays.

### What the robot gets now (`src/sim/sensors.ts`, `estimation.ts`, `lidar.ts`)

Every policy input goes through `SensorSuite`. `controller.setSensorMode('truth')` swaps in exact values, for comparison runs only.

| Input | Realistic version | Source of numbers |
|---|---|---|
| `base_ang_vel` | Gyro: white noise 0.003 rad/s, plus residual bias 0.0015 rad/s after a standstill calibration at power-on | BMI088-class datasheet |
| `projected_gravity` | Mahony attitude filter (gyro + accelerometer; Kp 1.0, Ki 0.03, accelerometer ignored outside 0.5–1.5 g). No magnetometer, so heading drifts. | Standard practice |
| `joint_pos` / `joint_vel` | Encoders quantized to 15 bit with 0.0002 rad noise; reported velocity noise 0.03 rad/s | **Assumption**: no public Unitree figure |
| `base_lin_vel` (G1) | Leg odometry + IMU estimate. Foot kinematics come from **forward kinematics of the encoder readings** on a scratch `MjData`. Stance = lowest foot along gravity. Ball feet use the rolling contact point. | legged_control-style estimator |
| Motor command | Arrives 5 ms after the sensor read (FIFO queue, per robot `latencyMs`) | **Assumption**: 500 Hz low-level loop + ~1 ms inference |
| Torque limits | From the MJCF (e.g. Go2 calf 45 N·m) | Already present |
| Camera | G1 D435 at `d435_joint` (torso_link, 47.6° down, 69° HFOV, 16:9); Go2 `front_camera_joint` (90° HFOV is an **assumption**) | unitree_ros URDFs |
| LiDAR | G1 MID-360 at `mid360_joint` (360° × −7…52°, **50k of the real 200k pts/s**, 10 Hz, 0.1–40 m); Go2 L1 at `radar_joint` (flipped; 360° × 90°, 21.6k pts/s, 0.05–30 m). Range noise 2 cm, dropouts, motion distortion. | unitree_ros URDFs + vendor specs |
| Odometry | Dead reckoning from the attitude filter + velocity estimate, starting from an operator-given initial pose | — |

**Still not real** (known, not fixed):
- **Physics:** MuJoCo contact and friction are approximations. The motors have no torque–speed curve; there are no published figures to use.
- **LiDAR:** never sees the robot's own body (real drivers filter that out anyway). No reflectivity-dependent range. The G1 rate is decimated.
- **Camera:** a perfect pinhole: no lens distortion, exposure, motion blur or rolling shutter.
- **UI chips:** the region chip and "Position (true)" are ground truth for display. They are labelled as such, and nothing in the robot loop reads them.
- **Offline check:** `tools/model-prep/verify_policy.py` still uses exact state. It is an offline reference only.
- **Go2 L1 mount:** the URDF calls the frame `radar`. I assume it's the L1 mount.

### Realism-pass measurements (2026-12-20, real GPU)

- **G1 on the flat floor, every input realistic:** 0 falls over the full scripted drive. Forward 1.0 tracks 0.87 m/s, vs 0.93 with exact inputs. Attitude error is 1° mean and 2° max while walking; about 0.3° remains at rest from the accelerometer bias.
- **Latency tolerance:**
  - G1: 0 falls at 10, 20 and 30 ms. At 30 ms tracking gets sloppy: 1.13 m/s overshoot and 0.12 m/s lateral drift.
  - **Go2: at 10 ms it walks off with a zero command** (1.9–2.65 m in 12 s, with real or exact sensors alike). At 5 ms and 0 ms it holds still (2 cm). The web-qa pass caught this; the default is now 5 ms for both robots.
  - The G1 flat-floor numbers above were measured at 10 ms.
- **Go2 velocity estimate, before vs after the rolling-contact fix:** backward was −0.22 vs a true −0.31, and is now −0.31 vs −0.32. Sideways is 0.275 vs 0.277.
- **Odometry over a 40 s mixed drive:**
  - G1: 0.28 m error over 15.8 m (1.8%), heading off by 5.7°.
  - Go2: 0.87 m over 21.9 m (4%), heading off by 4.0°.
- **Cost:**
  - Encoder forward kinematics run at 200 Hz with no measurable cost.
  - The LiDAR costs about 1 ms per frame. The fps in the same view is the same with and without it.
  - `mj_multiRay` takes about 0.7 µs per ray in the house scene.

### Web-qa pass on the realism UI (2026-12-20)

Fixed:
- Go2 walked off with no command (see latency above).
- At 768 px the sensor captions were hidden under the telemetry panel, and on phones under the telemetry card. Both now share one caption stack: left column at 640–1279 px, hidden on phones while telemetry is open.
- The info drawer showed a literal `\u201c`.
- On phones the Drive sheet covered the 16:9 feed. It now closes on entering eye mode.
- The perception toggle did nothing in eye mode. The cloud now renders through the onboard camera as a LiDAR-on-camera overlay.
  - It works on Go2: the L1 and front-camera views overlap.
  - On G1 the overlay is empty, which is correct geometry: the D435 looks 27–69° down, and the MID-360 as mounted in the URDF covers −7° to +52°. If the real G1 head LiDAR is mounted inverted, as some users report, the URDF pose would be wrong; I couldn't verify that.
- Compact telemetry dropped the drift line, and the chart had no estimate series. Both fixed.

Open:
- Go2 straight-line odometry is 7.4% of distance at 0.8 m/s, but 2.9% at 0.5 m/s. Likely foot slip at a fast trot; LiDAR localization (milestone 2) will correct it.
- In eye mode on desktop, the header and telemetry panels cover the edges of the feed.
- In map mode, region labels near the top edge hide behind the header. This predates the pass.
- The `mj_multiRay` buffer error in the old console history came from before the 128-ray chunk fix. The QA agent couldn't reproduce it.

### Bugs found and fixed during the pass

- **Latency queue:** a single pending slot dropped motor targets once the delay reached the 20 ms control period, and the robot collapsed. Now a FIFO.
- **`mj_multiRay` buffers:** the bindings require output buffers of exactly `nray`. The LiDAR now fires fixed 128-ray chunks, and a LiDAR fault disables the sensor instead of stopping the sim loop.
- **Go2 leg odometry:** read the rolling ball-foot centre as foot motion. Found by comparing leg-only, fused and truth estimates with exact sensors.

### Estimator evaluation (2026-12-20, real GPU, flat scene)

Run with `tools/estimator-eval.js`: the same scripted drive twice, once with the policy fed truth and once with the estimate. Values are means over each segment after 1.5 s. RMS is estimate vs truth.

| Segment (cmd) | G1 tracking, policy fed truth | G1 tracking, policy fed estimate | Estimate RMS vx / vy (m/s) |
|---|---|---|---|
| fwd 0.5 | 0.473 | 0.479 | 0.032 / 0.012 |
| fwd 1.0 | 0.920 | 0.950 | 0.073 / 0.020 |
| back 0.5 | −0.383 | −0.393 | 0.018 / 0.009 |
| side 0.3 | 0.081 | 0.108 | 0.003 / 0.024 |
| turn 0.8 rad/s | wz 0.757 | wz 0.757 | 0.014 / 0.007 |
| arc 0.5 + 0.5 | 0.477 | 0.486 | 0.033 / 0.016 |

- Zero falls in both runs. A 5 s hallway walk in the house also had zero falls.
- Weak side-stepping (0.08–0.11 m/s for a 0.3 command) is a property of the policy: it happens with truth too.
- Tuning: stance σ 0.008 gave a −0.125 m/s side-step bias; σ 0.002 brings it to −0.02.
- **Open:** the Go2 estimate reads 0.13 m/s low at 0.8 m/s, because σ was tuned for the biped. Go2's policy doesn't read `base_lin_vel`, so its walking is unaffected; it matters for odometry. Tune per robot before building odometry.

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

## Milestone 2: robot-built maps, localization, minimap (2026-12-20)

Pipeline and file map are in docs/ARCHITECTURE.md ("Perception"). Decisions:
- **Map frame = scene frame**, anchored at the operator's initial pose. Room labels (regions.json) therefore line up without a separate annotation step. A real deployment would draw the rooms on the map after mapping.
- **Operator mapping walk** (`tools/map-drive.js`) steers with truth: A* on an obstacle grid rasterised from scene boxes/cylinders, then pure pursuit. This stands in for a person with a joystick. The map comes only from the robot's SLAM. Upstairs is mapped by carrying the robot (teleport = operator pose).
- **Two hits to mark a cell occupied**, rays integrated to 10 m only, and a small rising floor margin (1.5°, capped at 25 cm). Without these, attitude error at range painted the floor of the yard as obstacles.
- **Go2 house maps cover the indoor rooms and porches.** In the open yard its LiDAR sees too little to match, and the first attempt drifted 8 m.
- **No park map.** The Go2's L1 is mounted nearly upside down (165° pitch, per the URDF) to see terrain. In the open park only about 10 returns per sweep are in the band. 2D scan matching can't work there; a real Go2 would use 3D LiDAR-inertial odometry or GNSS. The park runs on odometry only, and the minimap says so.
- The mapping-walk saver is a dev-only Vite middleware (`/__save-map`, `apply: 'serve'`). It isn't in the production build.

Measured against truth (eval only, real GPU, operator walks at 3× time):

| Run | Distance | Estimate error (mean / max) | Odometry alone (end) |
|---|---|---|---|
| G1 SLAM, house f1 incl. yards | 127 m | 0.07 / 0.49 m | 5.0 m |
| G1 SLAM, house f2 | 62 m | 0.07 / 0.16 m | 1.1 m |
| Go2 SLAM, house f1 indoor | 108 m | 0.05 / 0.40 m | 2.8 m |
| Go2 SLAM, house f2 | 73 m | 0.07 / 0.19 m | 2.2 m |
| G1 localization, f1 indoor | 69 m | 0.06 / 0.14 m | 2.3 m |
| G1 localization, f1 incl. yards | 126 m | 0.11 / 0.44 m | 5.1 m |
| Go2 localization, f1 indoor | 86 m | 0.055 / 0.13 m | 2.5 m |
| Go2 localization, f2 (after floor switch) | 71 m | 0.08 / 0.22 m | 1.4 m |

- The 0.44 m yard error is the map's own bend (the SLAM had no loop closure there). The filter's fit stayed at 0.98.
- A 0.42 m / 10° wrong initial pose converges to 0.02 m in about 4 s of driving.
- Cost: 1.4–1.8 ms per sweep for SLAM, 0.1 ms for localization. The LiDAR is unchanged at about 1 ms per frame.

### Web-qa pass on the minimap (2026-12-20): 9 found, all fixed
- Enlarged map / phone map covered the robot: the 3D view now lifts (camera view offset) so the robot stays above any bottom panel. Enlarge is offered only at >= 1024 px.
- Re-map standing still showed nothing (one scan < two-hit threshold): the first 3 scans are inserted even without motion, and the header says "drive to build it".
- Uncertainty ring hidden under the arrow (min radius now 13 px). The truth ghost is drawn on top with a dashed error line.
- View options reset on the 1024 px layout switch: kept in a module-level store.
- Focus is moved to Hide on open and back to the pill on close. The pill is named "Robot map: <room>" with aria-controls.
- Short status text and a nowrap "Stop" on phones. The N marker is excluded from label placement.

## Milestone 3: classical navigation (2026-12-22)

Room picker and map tap send the robot to a room or spot. The stack uses only the robot's belief: localized pose, saved map, live scans and IMU. Truth appears only in `tools/nav-tour.js` scoring and the labelled debug overlay.

**Decisions:**
- Room graph (BFS over `regions.json`) for reachability and reasons, grid A\* on a costmap for the actual path. The room graph never shapes the path; the "via" label comes from the rooms the planned path crosses.
- Costmap with one live layer per sensor. With a shared layer, the head LiDAR cleared cells the depth camera had marked and the route flip-flopped between 3 m and 16 m paths.
- Replan every 1 s with hysteresis (switch only if blocked, or the new path is under 0.8x - 0.3 m).
- G1 got a head depth camera (D435-like, ray-cast, 15 Hz). The MID-360's vertical field (-7 to 52 deg) can't see tables, chairs or the stairwell drop. Returns more than 0.12 m below the floor are cliff obstacles. The Go2 uses its L1 for the near-field layer.
- Collider geoms were alpha 0, which MuJoCo ray casts skip, so rays went through furniture. They are now alpha 0.002 and the renderer skips the `collider` material.
- Perception skips sweeps while not upright, so a fall doesn't corrupt AMCL or the costmap.
- All four house maps rebuilt after the collider fix. SLAM error vs truth (mean / max): G1 f1 0.075 / 0.225 m, G1 f2 0.064 / 0.124, Go2 f1 0.056 / 0.142, Go2 f2 0.095 / 0.22.
- The Agent mode stays a placeholder ("soon"); agent tools are not wired to this stack (owner decision).

**Tours (real GPU, `nav-tour.js`, 0 falls in all):**

| Robot / floor | Reached | Worst localization error |
|---|---|---|
| G1 f1 | 16/16 (incl. yards, driveway) | 0.21 m |
| G1 f2 | 9/10 (bedroom_2 fails at its door) | 0.13 m |
| Go2 f1 | 10/10 | 0.14 m |
| Go2 f2 | 8/8 (bedroom_2 greyed out "too tight") | 0.21 m |

Planner about 0.6 ms; `regionOptions` about 20 ms (refreshed at 1 Hz while in Classical mode).

**UI checked at 375 / 768 / 1440:** picker with greyed-out reasons, status + Stop in Controls, minimap path / goal / live obstacles, status on the collapsed phone pill, picker follows goals set by map tap. No console errors; build passes.

### Web-qa pass on the nav UI (2026-12-22): 13 found, 11 fixed

- Fixed: double-clicking the minimap Stop started Re-map (Re-map now held back 1.5 s after navigation ends; focus moves to the panel, not onto Re-map); Controls panel/sheet clipped on short screens (now capped below the header and scrolls); status box spammed screen readers (one sr-only live region announces state changes only); mode radios now use roving tabindex and arrow keys (arrows no longer drive the robot from a focused radio); phone sheet: focus moves in on open, back to the Controls button on close, Escape closes, `aria-expanded`; collapsed pill keeps the outcome for 6 s; teleport during navigation gives a reason; both Stop buttons named "Stop navigation"; picker wording ("— upper floor · needs stairs", "Going to the selected spot"); "Mapping · drive around" fits; 11 px minimum for nav hints; Go2/G1 selected-button focus ring now white; agent example says "study", not "office".
- Not done: "(you're here)" marker on the current room in the picker; stale "Stopped." under the picker stays until the next goal.

## Agent mode, basic version (2026-12-23)

- The owner asked for a basic agent now. Claude (Haiku 5.5, owner choice) plans routes itself from the labelled floor plan and drives with `walk_to` / `walk` / `turn` on the robot's pose estimate. It does not use the classical planner; the old `go_to` stub that assumed it is gone.
- Proxy deployed at `https://robot-playground-agent-proxy.dercio-demo.workers.dev`. `/health` returns 200. The first test requests returned **401 from Anthropic**: the stored key was rejected (the masked paste was 212 characters, about twice a normal key). Re-run `npx wrangler secret put ANTHROPIC_API_KEY` with only the key.
- Verified without Claude: a scripted reception → dining route through the doorway approach points arrived on every leg, 0.13–0.16 m from target (truth used to score only). The chat shows proxy errors cleanly.
- Not verified yet: a full Claude-driven run (blocked on the key).
- Known: the dining → pantry door is drawn closed, so the agent has to discover it is blocked and go round through the kitchen.
- Next: see "Agent mode v2" below.

## Agent mode v2: sees and searches (2026-12-27)

- Owner rules: door open / closed state must come from the robot, not the map file; room outlines must come from the robot's map; Claude must use the camera to do things like "go to the nearest chair" (reason which rooms have chairs, search, approach).
- Key fixed: the stored secret was an old key (401). The owner stored a new one; `/health` and a test call work.
- What changed:
  - `src/agent/roomMap.ts`: rooms and doorways segmented from the saved SLAM map (watershed on the distance transform, seeded at operator name pins in `labels.json`). `regions.json` polygons and its `traversable` flags are no longer read by the agent. Go2 f1: 17 rooms, 16 doorways, 77 ms. Driveway and side yard aren't on the Go2 map, so they're listed as `not_on_map`.
  - `look` tool: onboard RGB frame (no overlays), bearing ticks, depth per bearing. `approach` tool: walk toward a bearing, stop in front of the first obstacle.
  - Proxy: images allowed (inline JPEG/PNG only, at most 8, 120 KB each, body cap 384 KB); `drop_block` thinking binding; logs the API's short error reason (never the key).
- Verified with Claude (Go2 house, start in reception hall):
  - "Go to the kitchen": 6 legs, all arrived, 95 s, $0.0035; ended 4 cm from where it thought it was (scored with truth).
  - "Go to the nearest chair": looked in the hall (none), reasoned "living room", walked through, scanned by turning, approached, got boxed in by the fireplace wall, backed out, re-approached, stopped 0.37 m in front and confirmed with a look. 10 frames, $0.015, 114 s.
  - Bug found and fixed on the way: replacing an old camera frame edited the history, which made Haiku's thinking blocks invalid (400 "bound to a different conversation"). Fixed with `drop_block`; the same run then went past 6 frames without errors.
- Known gaps:
  - Haiku's vision misnames things: it called the black sofa an "armchair", and once claimed to be 0.4 m from a chair it had only seen from 2 m (the prompt now requires `stopped_in_front` plus a fresh look). Sonnet 5.5 would likely see better, at roughly 20x the cost per run.
  - The G1 head camera looks down about 48°, so it sees little beyond a couple of metres: searches with the G1 will need more turning and walking.
  - The minimap doesn't show the agent's waypoints yet.

## Known issues / limits

- **Navigation limits (milestone 3):**
  - `bedroom_2` doorway is narrower on the map than the robots need: the Go2 shows it as "too tight", the G1 jams there and fails after about 80 s.
  - Not on the saved maps: `front_terrace` (Go2 f2, SLAM drifted there), `bedroom_2` (G1 f2, operator trapped), side yard (G1 f1). They show as "not mapped".
  - Go2 reaches the butler's pantry via the kitchen: its door from the dining side is drawn closed in the wall line.
  - No global relocalization: if the robot falls down the stairwell, localization does not recover without a reset.
  - ~~The classical stack doesn't handle stairs.~~ It does since 2026-12-30 for stair-capable policies; see "Multi-floor navigation".

- **Navigation limits (milestone 2):**
  - No loop closure, so maps bend about 0.4 m across the house yards.
  - No global relocalization: if the robot is moved without an operator pose, the filter doesn't recover (only small random-particle injection).
  - The 2D map marks rising ground as an obstacle.
  - The LiDAR still ignores the robot's own body (a real driver filters it).
  - The fence is an invisible collider wall, which the LiDAR sees as a solid line.
  - The operator autopilot gives up on a few targets (fireplace nook, driveway, side yard) where the G1 bumps furniture; their corners are mapped less fully.

- **Stairs:** the G1 policy can't climb them. The Go2 now runs the blind MoE-CTS policy, which climbs the beach villa stairs about 3 times in 4 and the house stairs 7/10 (see "Go2 stair policy" below). Stair connections stay `traversable: false` (not every policy climbs); Classical navigation plans through them for stair-capable policies ("Multi-floor navigation"). "Teleport to floor" is still offered for the others.
  - The park steps (3.5 cm rise) stopped the old Go2 flat policy; not re-tested with MoE-CTS.
- **Stairs:** the G1's default policy is now the perceptive FPM policy (wall guard on for manual driving); the Go2's default is MoE-CTS. Both climb with the robot's own sensors, and Classical navigation takes them between floors (see "Multi-floor navigation"). FPM descent was the weak spot; since the flight detection in the estimator ("FPM descent, part 2") it is 72/80 = 90% on the house stair test and 27/30 in Classical trips. The beach villa descent is still 3/10 (policy limit). `?policy=flat` gives the blind policies, which can't climb.
  - The stairs are marked `traversable: false`; the navigator overrides that for policies with a `stairs` skill. "Teleport to floor" (labelled temporary) stands in for the others.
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

1. **Realistic nav stack** (owner approved the plan; no ground truth in the loop):
   - ~~**Milestone 1:** sensors, attitude filter, real camera mount, LiDAR, odometry~~: **done**, 2026-12-20.
   - ~~**Milestone 2:** SLAM mapping walk, saved maps, particle-filter localization, HUD minimap~~: **done**, 2026-12-20. See "Milestone 2" above.
     - Possible later work: loop closure (pose graph), global relocalization, a park solution (3D LIO on the L1 cloud, or simulated GNSS).
   - ~~**Milestone 3:** room-graph planner, live obstacle layer, path follower, room picker, map tap, path drawing, status UI~~: **done**, 2026-12-22. See "Milestone 3" above.
   - **Navigation modes** (owner, 2026-12-20): Manual, Classical, and Agent (marked "soon").
     - The Claude agent is a **separate, agentic way of navigating**, not a caller of the classical planner. Do **not** wire agent tools into the classical stack.
     - Agent mode needs only the robot interface: camera feed, LiDAR sweeps, IMU and odometry estimates, and `setVelocityCommand`. No ground truth.
     - The owner builds the agent. The `go_to` entry in the `AGENT_TOOLS` stub (`src/agent/AgentBridge.ts`) assumes the classical planner; leave it for the owner to replace.
   - Stairs: done for stair-capable policies (2026-12-30, "Multi-floor navigation"); the agent layer does not use them yet.
2. **Stair-capable locomotion:** add a `height_scan` observation term using `mj_ray` on a grid, and train or borrow a rough-terrain G1/Go2 policy. Then set the stair connections to traversable.
3. **AgentBridge:** an LLM tool-use loop over `AGENT_TOOLS` and a chat panel, calling Claude through `src/agent/transport.ts` → `proxy/` (the key stays in the Worker; $10/month workspace cap). Setup in `docs/AGENT_PROXY.md`.
4. **Drop in SuperMimic:** run `policy_config.py`, register any new observation terms, and add a `set_style` switch.
5. **GEAR-SONIC** (G1, opt-in): working on branch `sonic`, planner included. See ARCHITECTURE.md. Check with `node --experimental-strip-types tools/sonic-eval.mjs <models dir>`. Open:
   - Walks about 15% slower than commanded, and side-steps at under half the commanded speed at 0.3 m/s.
   - House rendering drops to about 30-55 fps while it runs. Threads for the planner need cross-origin isolation (service worker) on GitHub Pages.
   - Agent mode with SONIC (2026-12-27), house, 8 scripted moves through a doorway and back: with yaw-rate steering it wove (3 reversals) and all 4 `walk_to` legs ended blocked; now 5 runs, 40/40 moves completed, no falls, at rest within 0.3 m of the target. Claude-driven "Go to the kitchen": arrived in 60 s, no falls, $0.004. Camera search (`approach`) with SONIC is not tested.
   - With the old policy the agent sometimes stalls on small turns and short back-ups (`stuck` 0.11 m from the target). It did so before these changes too.
   - Holding a turn key turns at about 80% of the commanded rate.
   - Not tested: the real Hugging Face download in the page, browsers other than Chrome, phones (switch hidden on touch devices).
   - The saved house maps were built with the old policy.
   - Moves (2026-12-28): five NVIDIA clips play in the page without falls (Macarena, party dance, kick, squat, lunge); driving, reset and switching SONIC off end them. Claude, asked to dance in the living room, walked there, backed away from the furniture and danced ($0.009). SONIC follows pose, not position, so the party dance drifts 0.5-2.2 m and can touch furniture. Left out: `walking_quip_360` (travels 5 m) and `tired_one_leg_jumping` (drifted up to 4 m and fell in 1 of 7 page runs). Check clips with `tools/sonic-eval.mjs <models dir> --clips <dir>`.
6. **Visual polish:** warmer indoor fill light, a real foliage texture, and meshopt-compressed robot visuals.

## Scenes v2 (branch scenes-v2, 2026-12-27)
- Six scenes: house (rebuilt, 2 floors), tokyo_apartment (night view), hotel_room, conbini, factory, city_park. Old park renamed "Terrain course".
- Built by multi-agent workflow (build, Fable art review, polish), then checked by hand in a real GPU browser: both robots walk 2.5-3.8 m in 4 s sim in every scene, no falls, no console errors; factory 72-86 fps, Tokyo 130 fps.
- Platform: texture sets, glass_/light_ materials, scene.json lights/exposure/sun/sky, and now `fog` + `skyGradient` (see docs/SCENE_CONTRACT.md).
- Fixes: decor of the previous scene lingered when the next scene had none (house hedges around the Tokyo tower); house ground floor has a ceiling (downward planes, invisible from above).
- Tokyo night: generated skyline with Tokyo-Tower-style landmark (orange), 82 neon signs (generic Japanese words, no brands), street district, night street grid, crown lights.
- Test-harness gotcha: `controller.setVelocityCommand` from the console is overwritten every frame by the manual-drive loop; hold a key (Playwright keyboard.down) to drive. The headless software-rendered scene-shot tool runs the sim at ~5% real time, so its "robot didn't walk" results are false.
- SLAM maps for the new scenes are not rebuilt yet (tools/map-drive.js): classical nav / agent localization need them.

## Scene audio (2026-12-27)
- src/audio: SoundEngine (off by default, speaker toggle + volume in the top bar), footsteps from foot touchdowns with the floor material under the foot, synthesized hums/fountain/machines/birds/crossing chirps/train, original two-note konbini door chime, servo whine. Listener = robot. Presentation only.
- Recorded ambience beds: public/sim/scenes/<id>/audio/ambience.mp3 (CC0, see attribution/audio.md), made seamless with tools/audio/make_loop.py.

## Planned: scene audio pass (approved by owner 2026-12-27, after scenes + Tokyo night pass)
- One ambience loop per scene (mono Opus, 30-60 s, ~300-500 KB), lazy-loaded for the active scene only.
- Positional sources via three.js PositionalAudio (fridge, TV, fountain, machines).
- CC0 sources only (Freesound CC0, Pixabay). No copyrighted jingles (FamilyMart chime, station melodies): synthesize original chimes instead.
- Optional low CC0 BGM per scene (Tokyo: lo-fi / city-pop style).
- Robot footsteps per floor material + motor whine, synthesized with Web Audio (no assets).
- Muted by default; speaker toggle + volume slider. Log every source + license in attribution.

## Known issue: Vite dev server memory leak (2026-12-27)
The long-running `vite` dev server on 5180 grew to 37 GB private memory over a ~7 h session with many scene rebuilds (multi-MB public/ assets rewritten repeatedly) and hundreds of Playwright page loads. It drove Windows' pagefile to 44 GB and starved other processes. Cause not isolated (suspects: watcher/HMR churn on large public/ rewrites; module cache across reloads). Workaround: restart the dev server after big regeneration runs; don't leave it up for hours.

## SLAM maps (rebuilt 2026-12-28)
Built with `tools/map-all.js` (drives `tools/map-drive.js` on every floor; the robot's own LiDAR SLAM makes the map, the walk route is planned on the scene geometry like an operator would).
- G1: all six scenes (house f1 + f2). Factory robot cells are fenced and skipped; the Tokyo bathroom door is too tight to enter but the room is scanned from the doorway.
- Go2: all six scenes (factory and city_park rebuilt after the SLAM fix below).
- **Go2 SLAM fix (2026-12-28).** Cause: the L1 is mounted tilted, so only the front half of the dome sees walls inside the scan band (~100 points a sweep); along an aisle or across an open lawn the brute-force matcher found many equally good poses and random-walked up to its 0.2 m window every sweep (4 m mean error in the factory, 20 m in the park). Fixes in `src/nav/slam.ts` / `scan2d.ts`: (1) an odometry prior in the match (translation 2.5/m², rotation 8/rad², like Cartographer's weights), so an uninformative scan leaves the pose with odometry; (2) Go2 merges 3 sweeps per scan (`scanAccumulate` in the catalog); (3) a match is accepted on its fit over the points that land on mapped cells (min 30 % overlap), so exploring new ground no longer rejects good matches. Result: Go2 factory mean 0.20 m / max 0.54 m, park 0.21 / 0.51; G1 factory improved to 0.06 / 0.12.
- `tools/map-runner.mjs <base> <scene> <robot> [size]` runs a mapping walk in its own headless GPU browser: a covered desktop browser window gets throttled to ~1 fps by Chrome.

## Interface overhaul (2026-12-28, branch `gui-agent`)

Owner picked a merge of two mockups: captions over the scene while you watch, a mission log when you want the evidence.

- **`src/ui/AgentConsole.tsx`** holds both views; they are never on screen together. Caption, a ticker of the newest 6 steps (3 on phones) and one input bar. Clicking a step opens the log at that step. The log is docked (440 px, the robot is re-centred with `SceneRenderer.setRightInset`) from 1024 px, and covers the view below that.
- **`src/agent/steps.ts`** turns the flat agent log into turns and plain-language steps. Most replies from Claude have no text, so the caption falls back to the current action ("Turning left"). Future steps are never shown, because the agent decides them as it goes.
- `ChatEntry` tool entries are pushed when a call starts and filled in when it ends; stopping leaves a note in the log.
- The last answer leaves the scene when you drive by hand or change robot or scene. It stays in the log.
- **Panels** (Map, Drive, Telemetry) are closed by default and open from the header. They show together only with room to spare (940 px free width at 900 px height, or 1180 px at 760 px); otherwise only the newest is shown.
- **Phone held sideways** (height up to 500 px): no question line or ticker, the joystick sits beside a small caption, and panels sit beside the input bar.
- **Focus:** sending or stopping moves focus from the text field to the form, so driving keys work again. `App` re-renders at 10 Hz, so effects must not depend on inline callbacks (one did, and stole focus while typing).
- **Moves** (`SonicControls.tsx`): one button per entry in `SONIC_MOVES`, locked until SONIC is on, hidden on touch. A button does not check for free space; the agent's `perform` tool does. Starting a move cancels navigation and the agent.
- **Theme:** warm neutrals (the `slate` scale is remapped in `src/index.css`) and one coral accent. In Telemetry, "true" is now blue so it can't be confused with the accent.
- This replaces the teal glass look described under "Goal" above.
- **To do:** `public/og.png` still shows the old interface.

## Beach villa scene (`beach_villa`, 2026-12-28)
- Anime summer beach trip, fireworks night. Two-storey Japanese wooden house (green kawara irimoya roof) on a sandy cove under a forested hill. Festival: lantern strings, 3 yatai stalls, torii and hokora shrine, beach umbrella, boat, sandcastle. Builders: `tools/model-prep/beach_villa.py` + `beach_villa_assets.py` + `beach_villa_gltf.py`, run with `uv run python scenes.py --only beach_villa`. Assets 4.8 MB.
- New decor kinds: `nightsky` (sky gradient, moon, stars), `sea` (animated water shader), `fireworks` (GPU points pool, see `src/render/decor/fireworks.ts` header), `shell` (hides the roof glTF when the camera looks into the house or in the map view).
- glTF writer: indexed meshes with smooth normals and int8 quantized normals (KHR_mesh_quantization), which cut the assets from 8.7 to 4.8 MB.
- Verified in the real-GPU browser: G1 and Go2 walk 2.2-3.9 m in 4 s on the beach, floor 1 and floor 2 (corridor, balcony), with no falls and no console errors. Map view: ~457 draw calls, ~944k triangles.
- Art pass after Fable review (2026-12-28):
  - The sea had never rendered: its triangle winding faced down, so it was back-face culled. Fixed in `sea.ts`.
  - The sea now has a sky-gradient reflection (`skyHorizon`), a sparkling moon glitter path, a bolder foam swash and an opaque far field. The seabed goes down to -40 m with an underwater colour ramp.
  - Fireworks: a mirrored Points draw reflects the bursts in the sea (+1 draw call). The flash light is now 1.6x stronger. A new `indoor` footprint dims the unshadowed flash to 0.2 while the camera is over the house; before this, green bursts tinted the floor-2 walls.
  - Night grade: new scene.json key `ambientColor` sets the hemisphere sky and ground colours. Exposure 1.0, ambient 0.18, moon 0.55 #7fa0f0, cool tint on the trees. Warm lights are stronger and there are 2 new lantern-string lights.
  - Other changes: darker and finer hill canopy, green kawara roof retuned, two dim shoji bays, a window_lit gradient, tōrō-nagashi lanterns, fan-out lantern strings, squid boats with hulls (+1 draw call), the islet sunk with pines, new ikebana, futon folds, a darker sink, and a sharp ゆ noren.
  - Assets 5.81 MB. ~140 fps on the RTX 4050. ~310 draw calls in follow view, ~458 in map view.
- SLAM maps: G1 and Go2 for both floors (all 30 regions reached; mean error 0.08 m on f1, 0.03 m on f2), built with `node tools/map-runner.mjs <base> beach_villa <robot> 60`.
- Sound (2026-12-29): fireworks publish launch/burst events on `fireworkAudio` (`src/render/decor/fireworks.ts`); `SoundEngine` schedules a mortar thud, rising tail and sometimes a whistle at launch, then a boom (plus crackle for chrysanthemum and willow) at burst, each delayed by distance at 343 m/s (~0.6 s for the ~200 m show), panned, with a hill slap-back echo and a low-pass muffle while the robot is inside the house footprint. Synthesized `waves` along the shore and summer-night `insects`. Checked in the browser: 25 launches and 25 bursts in 24 s, booms 0.07-0.19 RMS over a 0.01-0.03 bed.
- Open: The hill canopy still reads as large blobs from up close. Eave upturn and tapered onigawara were not done. A few coplanar internal faces are reported by zfight.py; they are not visible.

## Go2 stair policy: MoE-CTS (branch `go2-moects`, 2026-12-29)

**Default Go2 policy is now `go2_rl_lab_moe_cts_mixed`.** It is a blind MoE-CTS student from wty-yy/go2_rl_gym (MIT), checkpoint `mixed1.3.2resume_82.5k_0.6929`, trained with Isaac Lab and MuJoCo-Warp on stairs from 0.05 to 0.257 m. `?policy=flat` brings back the old unitree_rl_mjlab flat policy. `?policy=moects_gym` loads the earlier Isaac Gym checkpoint `go2_moe_cts_137000_0.6713`. The parameter is read in `catalog.ts` (`applyPolicyOverride`), outside the UI.

- **Inputs are proprioception only:** gyro ×0.25, projected gravity, command, joint pos − default, joint vel ×0.05 and last action, all from `SensorSuite` (noisy IMU, Mahony attitude, encoders). No ground truth, no height scan.
- **Config, from the sources:**
  - Lab: `tasks/mixed/env_cfg.py`, `assets/go2.py`, `deploy/deploy_mujoco/config.yaml`. 10-frame history stacked per term, oldest first. Isaac Lab fills the buffer with the first frame. Command scale (0.5, 1, 1), kp 25, kd 0.5, action scale 0.25, sim 5 ms × decimation 4, trained with 0–20 ms action delay.
  - Gym: the `gym` branch's `go2_config.py` and `exporter.py`. 5 frames stacked per term, zero-initialised. Command scale (2, 2, 0.25), kp 20.
  - Both ONNX graphs were checked: their first Slice ops cut the input per term.
- **Loader additions (shared sim code, additive):**
  - `ObservationTermConfig.scale` accepts a per-element array.
  - `PolicyConfig.history_init: 'zeros'` (the default stays mjlab's repeat-first-frame).
  - Catalog `policyAlternatives` plus `?policy=`.
  - The ONNX `actions` output was already picked by name.
- **Numerical check:** 150 recorded browser steps rebuilt in Python from the raw sensor terms. The obs vector matches exactly and the actions match onnxruntime to 1.9e-6, for both checkpoints.
- **Not modelled:** the lab training used Unitree's Go2HV torque-speed envelope (deploy config X1 13.5, X2 30 rad/s, Y1 20.2, Y2 23.4 N·m). Here the MJCF force limits apply (23.5 / 45 N·m), and the MJCF keeps its full-length thigh collision box (the training URDF's box is half as long).

### Results (real GPU, headless Chrome, RTX 4050, real-time factor 1.0 in every batch)

Timeouts count simulated time, so a busy GPU slows the tests but cannot change their outcome. An operator stand-in holds the joystick at a fixed forward speed and steers back to the flight's centre line with the true pose, like a person watching (as in `tools/map-drive.js`). Truth never reaches the policy. Tries vary in start offset (±5 cm) and heading (±4.6°).

**Flat ground** (`__loco.flat()`; mean |error| of true base velocity vs command over 8 moving segments; 0 falls in each):

| Policy | vx | vy | wz |
|---|---|---|---|
| MoE-CTS lab (default) | 0.033 | 0.034 | 0.041 |
| MoE-CTS gym | 0.038 | 0.031 | 0.049 |
| old flat policy | 0.102 | 0.041 | 0.110 |

All three walk at 200 sim steps/s and 60 render fps, with MoE-CTS inference at 0.5–0.6 ms. MoE-CTS under-tracks forward speed by about 8% (0.92 at 1.0 m/s). The old policy overshot by about 10% and drifted sideways.

**Scene stairs, MoE-CTS lab** (10 tries per cell):

| Flight | 0.3 m/s | 0.4 m/s | 0.5 m/s |
|---|---|---|---|
| house up (15 × 0.20 m, 0.25 m treads, 2 cm × 4 cm nosing, open left side) | 7/10, 3 falls | 6/10, 4 falls | 2/10, 8 falls |
| house down | 10/10 | — | 10/10 |
| beach villa up (14 × 0.207 m, 0.23 m treads) | 7/10, 2 falls | 8/10, 0 falls | **17/23**, 4 falls, 2 stalled† |
| beach villa down | 10/10* | — | 10/10* |

† Three batches: 10/10, then 0/3 (filmed runs), then 7/10. Single tries are chaotic: the sensor-noise stream runs continuously from page load, so the same start pose can succeed in one session and fall in the next. Treat any 10-try cell as ±20%.

\* Beach down: every try descended the whole flight without falling, then stopped against `f1_prop_158`, a 0.5 m prop at the foot of the stairs. Success is scored as base z ≤ 0.45 m and at least 3.45 m along the flight.

**Gym checkpoint, house:** up 0/10 with a 25 s limit (5 falls) and 3/10 with a 60 s limit (5 falls). Down 10/10. Not run on the real beach stairs.

**Dev stair course** (`public/sim/scenes/stairs_test/`, from `tools/model-prep/stairs_test.py`; walled lanes, not in the catalog, loaded with `__loco.loadScene('stairs_test')`):
- Gym checkpoint, 8 steps on 0.27 m treads: 5/5 up and 5/5 down at every riser height (0.10, 0.13, 0.15, 0.17, 0.20 and 0.23 m). The 0.23 m climb is slower (16 s against 8 s).
- Lab checkpoint: 0.20 and 0.23 m risers 5/5 up and down.
- House replica without nosing: 5/5 up in about 14 s.
- House replica with the exact 4 cm tread slab and 2 cm overhang: 1/10 up at 0.5 m/s (9 falls), 5/5 at 0.3 m/s, 0/5 at 0.8 and at 1.0 m/s.
- Beach replica: 10/10 up and 10/10 down.
- So **the house failures come from the tread nosing**, which catches the feet of a blind policy trained without nosing, plus the open left side, where the glass balustrade has no collider.

### Open issues / next steps
- **House stairs:**
  - Either the scene drops the nosing (flush treads) and gives the glass balustrade a collider, or the navigator climbs at 0.3 m/s and accepts about 70%.
  - Real stairs usually have nosing, so this is a genuine limit of a blind policy. A height-scan or depth policy would be the real fix.
  - Scene files belong to the scenes branch; nothing was changed there except the `regions.json` notes.
- **Classical navigation:**
  - Done 2026-12-30: see "Multi-floor navigation" (align at the entry, 0.3 m/s up / 0.4 m/s down with heading hold, floor change from odometry).
  - The follower's speeds and stop behaviour were tuned on the old policy and are not re-checked with MoE-CTS.
- **Agent mode** with MoE-CTS is not tested.
- **Not done:** the latency tolerance check (training covered 0–20 ms; the catalog uses 5 ms) and the park steps re-test.
- **Tools:** `tools/loco-eval.js` (flat, stairs, profile, recordObs, loadScene, sideCamera) and `tools/loco-runner.mjs <base> <robot> <scene> <policy|-> <script.json> [--frames=dir --every=s --shot=f --out=f]`. Editing a served file such as `tools/*.js` or `src/` reloads the page and kills a running test.

- House balustrade collider (2026-12-29): the stair flight's glass balustrade had no collider, so a Go2 drifting to the open side stepped off. Added invisible colliders per glass panel (`f1_stairglass_col`, house.py). House up with MoE-CTS (mixed): 9/10 at 0.3 m/s (was 7/10), 3/10 at 0.5 m/s (was 2/10); real-time factor 1.0, no console errors. The tread nosing still trips it at speed, so a navigation stair behaviour should climb at 0.3 m/s. Regenerating the house renumbers auto-named geoms (e.g. `f1_prop_158`).
## FPM policy: perceptive G1 stairs (branch `g1-fpm`, 2026-12-29, Phase 1: policy only)

ETH's "Watch Your Step" policy (Heyrman, Li, Dadiotis, Hutter, arXiv:2610.29612; [leggedrobotics/foothold-prediction-model](https://github.com/leggedrobotics/foothold-prediction-model), MIT, commit 284555b, `demo/model_30000.pt`). Since branch `wall-guard` (2026-12-30) it is **the G1 default**; `?policy=flat` brings back the mjlab flat policy (see "Wall guard" below for why it switched). Phase 1c (2026-12-30) made the shipped real-sensor setup climb the house stairs: 10/10 up, 8/10 down.

### What was built
- **Export** (`tools/model-prep/fpm_export.py`): actor to `public/sim/policies/g1/fpm_g1.onnx` (201 obs, 29 actions, scale 0.25). The TorchScript foothold model's tensors are read straight from the zip, never executed, and written to `fpm_g1_foot_model.json`. `fpm_g1.json` is the sidecar, with a `foothold` block. Joint order is Isaac Lab BFS order, derived from our MJCF; it matches the authors' map. Gains and armature are the same as mjlab, so no physics changes were needed.
- **Observation** `foothold_scan` (102 = 2 × [x, y, 49 heights]) in `src/sim/foothold.ts`. The FPM MLP (70 → 128 → 128 → 4, LayerNorm and LeakyReLU) is re-implemented in TS. It predicts both footholds from the same proprioceptive state the policy sees. Each foothold goes into the yaw-aligned 1.6 × 1.0 m, 5 cm torso grid (Isaac `RayCaster` conventions: h = torso_z − hit_z − 0.5, round-to-cell, dx-outer patch loop). A 7 × 7 patch around each foothold is read from a `TerrainHeights` source.
- **Terrain sources**:
  - `sensor` (default and shipped): `src/sim/elevation.ts`, a 2.5D map from the head D435 depth stream, in the odometry frame, in a 12.8 m ring buffer of 5 cm cells.
    - Since phase 1c, `ground()` reads a recency-weighted layer (newer returns win, so drift no longer widens step edges) and erodes raised areas by one cell (the min of the 3×3 block), so a nosing never looks further out than it is.
    - The map's height offset is anchored to flat, loaded feet: the cell under the centre of pressure has to match the sole height from kinematics.
    - Scan-to-map height registration (phase 1b) is off. With the cell-key bug fixed it biased the height by about 0.2 m at the top of a flight. The code stays behind `register` and `registerXY`.
    - Proprioceptive footprints (`footprints`) are implemented and off: when the toe hangs over a nosing they extend the tread.
  - `truth` (dev only, `?terrain=truth` or `runtime.setTerrainMode('truth')`): `mj_ray` straight down at the true torso pose. Diagnostic only.
  - Unknown cells fall back to the floor under the stance feet.
- **Estimator**, base G1 options (`catalog.ts`): `stanceSigma 0.01`, `consistencySigma 0.2`, `robustGain`. The original lowest-foot stance ran away with the FPM gait: a 0.8 m/s command gave 1.4 m/s.
- **Phase 1c estimator**, FPM only (`g1Estimator()` in `catalog.ts`, with `?policy=fpm`):
  - `contactFromTorque` (`src/sim/contact.ts`): each foot's wrench comes from the reported motor torques through the leg Jacobian, `J^T w = bias(q, qd, qdd) − tau`. Bias uses `mj_rne` at the encoder state and the attitude estimate; qdd comes from differenced joint velocities. Torque noise is 0.5 N m.
    - Stance is a load threshold with hysteresis (90 / 40 N).
    - Leg odometry tracks the centre of pressure from the ankle torque, so heel-to-toe roll is not read as body motion.
    - Checked against the true contacts (diagnostic only): 89–90% agreement, CoP error 6 mm median.
  - `attitudeKp 0.3` (was 1.0) and `attitudeAccComp`: the body acceleration from the velocity estimate is removed from the accelerometer before it corrects attitude.
  - The mjlab flat policy keeps the base options, because with foot loads its side-step slowed.
  - The Go2 config is unchanged. With the new flags off, the code path is the same as before.
- **Scene fixes** that also blocked truth-terrain climbing:
  - House: the floor-2 soffit (visual only) covered the whole stair flight with no headroom. Rays and depth hit it, and the robot fell at step 8.
  - Beach villa: bedroom-1 tatami finish covered the stair void at z 2.907.
- **Test harness**: `tools/fpm-eval.js` (`__fpm.stairs`, `__fpm.flat`) plus `tools/fpm-runner.mjs` (headless real-GPU Chromium).
  - Trials start with jitter (x ±6 cm, y ±8 cm, yaw ±0.08).
  - The operator steering uses the true pose (test harness only).
  - Speed 0.5 m/s, timeout 25 s sim time.
  - Success means past the top or bottom step, on the target floor and still standing 1 s after stopping.
  - Each trial logs its realtime factor, measured after the settle phase.

### Verification
- Numerics (browser vs torch): TS foothold model max error 1.0e-7. ort-web policy 5.0e-6 (8 vectors).
- `foothold_scan` vs an independent Isaac-formula computation during a climb: 612/615 steps agree to ≤1e-8. The other 3 differ by one cell at a stair edge (rounding).
- Real GPU (RTX 4050, ANGLE D3D11): sim 200 Hz, render 60 fps (headless cap), inference about 0.2 ms. Realtime factor 0.98–1.0 in every batch counted below.

### Stair results, n = 10 per cell, seed 7 (success / falls)
"Truth sensors" means the policy also gets exact velocity, IMU and encoders: an upper bound, not shippable. Phase 1b is the old estimator plus the old map; phase 1c is the new estimator plus the fixed map, and it is the shipped configuration for `?policy=fpm`.

| Scene, direction | Truth terrain + truth sensors | Phase 1a, truth terrain + real sensors (1b → **1c**) | Depth map + real sensors (1b → **1c, shipped**) |
|---|---|---|---|
| House up (0.20 rise, 0.25 tread) | 10/10 | 4/10 → **9/10** | 3/10 → **10/10** (seed 13). Anchor gain 0.1: 10/10 (seed 7) and 10/10 (seed 11) |
| House down | 10/10 | 6/10 → **10/10** (another 1c batch: 8/10) | 0/10 → **9/10, 8/10, 6/10** (seeds 7, 11, 13: **23/30**). Anchor gain 0.1: 8, 8, 4 (20/30) |
| Beach villa up (0.207 / 0.23) | 8/10 | 0/10 → **5/10** | 1/10 → **8/10** (one of the two failures fell while settling at its spawn pose). Anchor gain 0.1: 9/10 |
| Beach villa down | not run | 2/10 → **3/10** | 0/10 → **4/10**. Anchor gain 0.1: 3/10 |

- The shipped anchor gain is 0.3. On seed 11, gains 0.03 and 0.3 both gave 8/10 where 0.1 gave 4/10. At n = 10, a 4–9/10 spread is mostly trial noise.
- **Pooled, house down is about 75% (23/30) with the depth map**, against the target of 8/10 per batch. One of three batches met it. House up is 30/30.

How phase 1c got there, measured on the house stairs:
- **Ablation** (real sensors, truth terrain, house up): true `projected_gravity` alone went 4/10 → 8/10. True velocity alone: 7/10. True joints: 6/10. True angular velocity: 6/10. So the attitude filter was the biggest single loss.
- **Gravity error on stairs** (rms / max): kp 1.0: 2.7° / 8.7°. kp 0.1: 0.8° / 1.9°. kp 0.3 + acceleration compensation: 0.7° / 1.3°.
- **Velocity error on stairs** (rms, xy / z): before 0.17 / 0.19 m/s. Attitude fix only: 0.09 / 0.15. Plus torque contacts and CoP: **0.05 / 0.07**.
- **Anchor gain**: 0.1 at first, then 0.3 (see the note under the table).
- **Map cell-key bug**: `cellKey` overflowed int32 for x ≥ 0, so every cell east of x = 0 read back as unknown. That was half of each foot patch on the house stairs, filled in as flat ground. It was present in all phase 1b results. Fixing it alone took house down from 0/10 to 1–4/10. Erosion took it to 4/10, and stance-foot height anchoring to 8/10.

Flat ground, closed loop, real sensors (measured vx, vy, wz):

| Command | FPM 1c (depth map) | mjlab flat policy (base estimator) | Go2 (unchanged path) |
|---|---|---|---|
| stand | 0.00 | 0.00 | 0.00 |
| fwd 0.5 | 0.42–0.44 | 0.46 | 0.58 |
| fwd 0.8 | 0.79–0.80 | 0.72 | 0.91 |
| turn 0.8 rad/s | 0.96–0.98 | 0.75 | 0.75 |
| arc 0.4 / 0.5 | 0.26 / 0.57 | 0.32 / 0.47 | 0.41 / 0.47 |
| back −0.5 | −0.50 / −0.51 | −0.38 | −0.34 |
| side 0.3 | 0.25–0.28 | 0.01–0.17 (see below) | 0.29 |

- No falls on the flat scene and no console errors.
- The mjlab flat policy's side-step varies from run to run: 0.006, 0.008, 0.12, 0.02 with identical code, and 0.17 in phase 1. It is a weak point of that policy, not a regression. Its estimator config is exactly the phase-1 one.
- **Hallway wall case** (house, `flat` segments): FPM fell when the 0.8 m/s segment drove it into a wall (it stalled at 0.04 m/s, then fell). The flat policy stalls there without falling.

### Open issues
1. ~~**Should FPM become the G1 default?**~~ Done on branch `wall-guard`, once the manual-driving collision guard stopped the wall falls (see "Wall guard"). Descent reliability: was 71% (57/80), cause found in "FPM descent investigation"; **90% (72/80) since part 2** (accelerometer flight detection, see "FPM descent, part 2").
2. **Beach villa down is 3/10, even with truth terrain.** Its 0.23 m treads are below FPM's training range (0.25–0.30 m), so this is a policy limit, not perception.
3. The tests steer with the true pose to stay on the stair centre line (test harness, not the robot). The classical stack now does it from the robot's own estimates ("Multi-floor navigation").
4. Done: the navigator plans through stair connections when the active policy has a `stairs` skill (FPM does); `traversable` stays false in regions.json for the others.
5. Odometry still drifts on the flight: about 0.4 m xy and 0.1–0.3 m z over the house descent. That is harmless for the robot-centric map, which only needs consistency over a second or two, but matters for global localization.

### FPM descent investigation (branch `fpm-descent`, 2026-12-30)

**Result: cause found, no fix shipped.** The shipped code path is unchanged; the descent rate stays about 71%. Two fix attempts on the cause did not move the success rate (one also cost ascents), so work stopped there per the brief.

Setup: `__fpm.stairs` on the house flight, 0.5 m/s, real sensors, n = 20 per batch, seeds 7 / 11 / 13, time scale 2 (realtime factor 0.95–1.0 in every batch), no console errors. Brackets are 95% Wilson intervals.

| House descent condition | Success |
|---|---|
| Shipped (depth map + real sensors), pooled over 4 batches | **57/80 = 71% [61, 80]** (seed 7: 12 and 16, seed 11: 13, seed 13: 16, out of 20 each) |
| Truth terrain (ray cast) | 20/20 [84, 100] |
| Map built and read with the true IMU pose (`oraclePose`; the policy keeps its own velocity estimate) | **19/20 [76, 99]** |
| Balustrade colliders invisible to rays, still solid (`hideGlass`) | 12/20 [39, 78] |
| Command 0.4 m/s / 0.3 m/s | 9/20 [26, 66] / 17/20 [64, 95] |

**Causal chain**: hypothesis (c), the state estimate on descent, is the root, and it reaches the policy through (d), the foothold patches. From the `diag` and `estDiag` logs (truth only for scoring):
1. Going down, the FPM gait has short flight phases: no foot touches anything in **~20% of control steps** (60–160 ms each, while dropping to the next tread).
2. The torque-based foot load (`contact.ts`) lags lift-off by 20–60 ms and reads 40–290 N on a foot in the air. Passing the IMU base acceleration into the torque balance did not remove it (tried, reverted); the lag comes from the leg's own fast acceleration at lift-off.
3. So leg odometry follows a swinging foot in those steps: that leg velocity is 0.6–1.2 m/s off, which is 85% of the estimator's forward bias. With a foot truly in contact the leg estimate is within 0.02 m/s.
4. The velocity estimate reads **0.05–0.27 m/s slow** on the flight (`veMean`). The bias is worst in the trials where the robot walks fast (descent in 5–9 s instead of 11–14 s). Those are the trials that fail, likely a feedback loop: the policy sees itself slower than commanded, speeds up and gets more flight phases. Odometry lags 0.3–0.7 m along the flight by the bottom.
5. The elevation map is built in the odometry frame. A cell seen 0.5–1.5 s before a foot lands on it is read back shifted uphill by the drift in between. On a 0.2 / 0.25 m staircase that looks like the ground being **0.1–0.2 m higher than it is** (failing trials: whole-patch bias of −0.1 to −0.2 m before the fall; successful ones: about −0.01 m). The policy then misjudges the drop and falls.

Map with the true pose (above) removes the patch bias (mean absolute patch error 0.049 → 0.025 m) and nearly every fall, so the remaining gap is odometry drift, not map representation.

**Hypotheses rejected:**
- *(a) Balustrade collider seen by the depth camera*: hiding it from every ray (it still stops the body) gave 12/20, the same as the shipped setup. Patch errors near the glass side were not elevated. With the robot centred, the glass sits 0.35 m from the right foot's patch centre, outside it.
- *(b) Map edges and occlusion looking down the flight*: with the true pose the same map code (recency layer, erosion, hole fill) gives 19/20 and half the patch error. The edge handling is good enough; the pose fed to it is not.
- *(e) Command speed*: 0.3 m/s gave 17/20 and 0.4 gave 9/20, against 0.5 at 12–16/20 in the same session. No monotonic trend at this n. Slower walking does mean fewer flight phases. The navigator's descent speed (`stairs.down` 0.4 in `catalog.ts`) belongs to the `stairs-nav` work and was not changed.

**Fixes tried (none shipped):**
1. **Hard stance gate** (`EstimatorConfig.stanceGate`, `estimation.ts`): a loaded foot counts as a velocity reference only if its leg velocity is within 0.4 m/s of the IMU prediction. With none, the IMU runs alone for up to 0.3 s. Velocity rms on the flight went 0.13 → 0.10 m/s and the forward bias 0.08 → 0.05 m/s (`estDiag`). Descent 47/60 = 78% [66, 87] against 71% [61, 80]: not significant. Ascent got worse, **12/20 against 19/20** (seed 13): stepping up also has phases where the loaded foot disagrees with the IMU. **Off by default** (gate 0 is the old code path); kept as an opt-in for further work (`est: { gate: 0.4 }` in the eval).
2. **Scan-to-map registration with a horizontal search** (existing `register` / `registerXY`), with the gate: 10/20, worse.
- Also tried and rejected in `estDiag`:
  - "Ballistic" hold (keep the horizontal velocity while no foot is a reference): bias −0.15 m/s, and one fall even with truth terrain.
  - Attitude acceleration compensation off: the descent attitude bias of about 1° went away, but descent fell to 19/40 = 48%, because a noisier attitude tilts the depth map.
  - The base acceleration in the torque balance: no change in the phantom loads.

**Next steps** (in order of expected value):
- Contact detection that catches lift-off: a kinematic swing check (foot velocity relative to the body, foot height over the last stance), or gait phase from the policy's own output. Apply it to *flight* only, not to every disagreement (fix 1's ascent loss).
- LiDAR-inertial odometry from the MID-360 (the real G1 does this with FAST-LIO) to bound drift on the flight.
- A descent speed hint of 0.3 m/s for the stair skill (owner of `stairs-nav`), re-measured at n ≥ 40.

**Other checks on the final code** (shipped path unchanged):
- House ascent, seed 13: 19/20.
- Beach villa descent, seed 7, for information: 4/10 (3/10 with the gate).
- Flat ground, G1 FPM: 0.43 / 0.78 / turn 0.97 / arc 0.26, 0.57 / back −0.50 / side 0.24. G1 default (FPM) the same. Go2 MoE-CTS: 0.46 / 0.73 / 0.79 / 0.32, 0.52 / −0.48 / 0.29. Same as the tables above, no falls.
- `npm run build` exits 0.

**Harness** (`tools/fpm-eval.js`, all diagnosis only):
- `stairs({ diag, hideGlass, oraclePose, timeScale, map, est, suite })`.
- `estDiag({ terrain, n, est, suite })`.
- Both are documented in the file header. `diag` wraps the terrain source so the policy still gets the map, and records the ray-cast truth at the same cells.

### FPM descent, part 2: flight detection (branch `fpm-descent-2`, 2026-12-30)

**Result: shipped.** House descent is now **72/80 = 90% [81, 95]** (it was 68/100 = 68% [58, 76]), from one estimator change: no leg odometry while the accelerometer says the trunk is unloading toward free fall. Stair-test ascents (59/60), flat ground and the Go2 are unchanged. Classical trips: 27/30 up and 27/30 down. The 3 up falls came in one batch, which leaves a possible small ascent cost; see the table at the end. The map-side ideas I tried did not add anything measurable, so they stay opt-in.

Setup: same as part 1. `__fpm.stairs`, house flight, 0.5 m/s, real sensors, n = 20 per batch, time scale 2 (realtime factor 0.95–1.0 in every batch), no console errors. Brackets are 95% Wilson intervals.

**What shipped.** `EstimatorConfig.flightAcc` (`src/sim/estimation.ts`), set to 8 m/s² for G1 FPM in `g1Estimator()` (`catalog.ts`).
- Each IMU sample, the estimator takes the specific force along the estimated "up": −(accelerometer · gravity direction). If it is below `flightAcc`, it skips the leg-odometry correction for that sample, so the IMU prediction runs alone. A hold lasts at most `flightHold` (0.25 s); after that the legs count again until the specific force comes back above the threshold.
- Why it works: the accelerometer has no lag. Below ~0.8 g of support the trunk is dropping. That is the flight, plus the lift-off just before it, when the torque-based foot load still reads 40–290 N on a foot that has left the tread. During those samples the stance weight went to a swinging foot.
- Sensors only: accelerometer and the attitude filter's gravity. Truth was read only to tune and score.

**Numbers on the same seeds** (descent, n = 20 each):

| Seed | Before (`flightAcc` 0) | `flightAcc` 4 | **`flightAcc` 8 (shipped)** |
|---|---|---|---|
| 7 | 12, 16 (part 1) | 16 | 16 |
| 11 | 13 (part 1) | 16 | **20** |
| 13 | 16 (part 1) | 17 | 19 |
| 17 | 11 | — | 17 |
| Pooled | 68/100 = 68% [58, 76] | 49/60 = 82% [70, 89] | **72/80 = 90% [81, 95]** |

- Ascent: **59/60** with `flightAcc` 8. Seeds 7, 11, 13 gave 20, 20, 19; seed 13 was 19/20 before. The one failure fell 6.7 s in, partway up. With 4 (and forward erosion on), seed 13 was 19/20.
- Beach villa descent, seed 7, n = 10: 3/10. This is a policy limit (0.23 m treads); it was 4/10 and 3/10 in part 1.
- Velocity estimate on the flight (`flightDiag`, sensor terrain, 8 runs):
  - Forward bias: before, −0.04 to −0.16 m/s; with 4, −0.03 to −0.10; with 8, **−0.02 to −0.05**.
  - Held samples: 15–24% of the time with 4, ~33% with 8. Flight samples missed: 1–4% with 4, 0% with 8.
  - Descents take 11–15 s with 8 (5–9 s runs were the ones that fell). The run-away loop from part 1 is broken: the estimate read slow, so the policy sped up, which made more flight phases.

**How the threshold was chosen** (per physics step, `flightDiag`, truth only to score):
- With truth terrain, specific force along up:
  - true flight: median 0.5–1.1 m/s², 90th percentile ~4;
  - single support: 10th percentile 4.0–6.6;
  - double support: 10th percentile ~7.5.
- Threshold 4 caught 87% of flight samples and 4% of contact samples. Holding a contact sample costs little, because the IMU is good for a fraction of a second.
- Threshold 8 also catches the lift-off phase. The vertical leg errors there came from a lifting foot that still read as loaded, before the trunk was in free fall.

**Flat ground** (`__fpm.flat`, real sensors, measured vx, vy, wz):
- G1 FPM, `flightAcc` 8: 0.42 / 0.78 / turn 0.97 / arc 0.25, 0.56 / back −0.51 / side 0.25. With `flightAcc` 0 in the same session: 0.43 / 0.79 / 0.97 / 0.27, 0.58 / −0.49 / 0.29. G1 default page (FPM) the same as `?policy=fpm`. No falls.
- Go2 MoE-CTS (code path untouched): 0.46 / 0.73 / 0.80 / 0.32, 0.51 / −0.48 / 0.29. Same as before.

**Tried, not shipped** (all opt-in, default off; the default path is unchanged):
1. **Forward erosion** (`ElevationMap.erodeAhead`, m). `ground()` also takes the lowest known height up to this far ahead along the heading. Only a drop ahead changes anything, so ascents and level ground are untouched, and a descending flight's nosings move back toward the robot.
   - 0.1 m with `flightAcc` 4: 18, 17, 16 = 51/60 = 85% [74, 92], against 49/60 without. Not significant.
   - Ascent 19/20.
   - Not combined with 8.
2. **XY-only scan-to-map registration** (`register` + `registerXY`, new `registerZ: false`; the stance-foot anchor keeps the height): 19, 16, 14 = 49/60, no better.
   - It halved the absolute along-flight lag (seed 13: 0.59 → 0.30 m at the bottom).
   - The patch error did not change: ok trials 0.039 vs 0.042 m mean absolute.
3. **Registration against a frozen first-sighting layer** (`regLayer: 'frozen'`: each cell's first 6 returns, then fixed; the running mean follows the drift): 14 + 15 = 29/40, worse. The lag was not reduced either (0.62 m).
4. **Descent speed hint**: the harness at 0.4 m/s gave 17/20 (seed 11; 20/20 at 0.5). At 0.3 it gave 10/20 with **9 timeouts**: the policy marks time on the flight, since the estimate now reads the speed right. The stair skill keeps `down: 0.4`.

**Diagnosis on the way** (all with `flightAcc` 4, seed 13; truth only to diagnose):
- Map built and read with:
  - the true position, estimated rotation (`oraclePose: 'pos'`): **20/20**;
  - the true rotation only (`'rot'`): 17/20;
  - the true xy only (`'xy'`): 17/20;
  - the true z only (`'z'`): 14/20.
- So the gap that is left is still position drift, and it needs both xy and z. The height anchor turns an xy lag into a z offset near the stance foot, which is why fixing one alone does not help.
- True gravity given to the estimator and the policy (`trueGravity`): 17/20. Attitude is not the bottleneck.
- The forward bias that is left (−0.02 to −0.05 m/s) is **real foot slip**: the stance foot's contact point slides forward 0.02–0.09 m/s on the treads. The estimated CoP is within 2 mm of the true contact centroid on average. Leg kinematics cannot see slip.
- The anchor gate (0.15 m) almost never rejects: 0–5 times per descent. So the CoP cell is rarely on the wrong tread.
- Diagnostic caveat: the `imu_lin_vel` velocimeter is computed before `mj_step` integrates, so per-step velocity errors carry an a·dt offset (−0.05 m/s in free fall, + at impacts). Averages over a run are unaffected. Segment drifts in holds are mostly this offset.

**Classical multi-floor trips**, house, kitchen ↔ master bedroom, `timeScale` 2, stair skill unchanged (0.5 up / 0.4 down):

| Batch | Up | Down | Falls | Mean trip |
|---|---|---|---|---|
| seed 7, n = 10 | 10/10 | 8/10 | 2 down, both on the last 3 steps (~1 s after "Reaching the bottom") | 74.7 s up, 77.4 s down |
| seed 11, n = 10 | **7/10** | 9/10 | 3 up, in consecutive trials, near the top; 1 down | 73.6 s, 75.9 s |
| seed 21, n = 10 | 10/10 | 10/10 | 0 | 76.3 s, 76.7 s |
| **Total** | **27/30 = 90% [74, 97]** | **27/30 = 90% [74, 97]** | 3 up, 3 down | |
| Before (`est: { flightAcc: 0 }`), seed 11, n = 10 | 10/10 | 7/10 | 3 down | 69.6 s, 73.5 s |

No console errors. Classical ascents: the seed-11 batch lost 3 in a row near the top, against 20/20 before this change (10/10 in the seed-11 "before" batch above, 10/10 in "Multi-floor navigation"). The harness ascents with `flightAcc` 8 are 59/60 = 98% [91, 100] (seeds 7, 11, 13: 20, 20, 19). On ascents the hold is on ~30% of the time, against 0% before; velocity and gravity errors are about the same (8 runs each), except one run whose gravity error reached 2.3° rms. A small ascent cost in Classical trips can't be ruled out at this n. If it shows up again, try a lower threshold (6), or hold only when the torque-based loads exceed what the accelerometer says the legs carry (≈ mass × specific force).


**Harness additions** (`tools/fpm-eval.js`):
- `flightDiag()`: per physics step, true contacts, specific force, loads, per-foot leg error (x, z), slip at the estimated CoP and at the true contact centroid.
- `stairs()` options:
  - `oraclePose: true | 'rot' | 'pos' | 'xy' | 'z'`;
  - `trueGravity`;
  - `diag` now also reports the along-flight odometry error (`oeEnd`, `oeMax`) and anchor counts.
- `flat({ est })`.

**Next steps** (if descent needs to go higher):
- An exteroceptive along-flight reference that bounds drift *within* the ~1 s map memory, e.g. MID-360 LiDAR-inertial odometry. Both depth-camera registration variants failed.
- A slip-aware stance model. The residual is real slip on the treads.
- Beach villa descent needs a policy trained on 0.23 m treads.

### Files
New: `src/sim/foothold.ts`, `src/sim/elevation.ts`, `tools/fpm-eval.js`, `tools/fpm-runner.mjs`, `tools/model-prep/fpm_export.py`, `public/sim/policies/g1/fpm_g1.{onnx,json}`, `fpm_g1_foot_model.json`, `LICENSES/MIT-ETH-Zurich-FPM.txt`.
New in 1c: `src/sim/contact.ts`.
Shared sim code (additive): `observations.ts` (`foothold` context field, `getObservationTerm`), `types.ts` (`PolicyConfig.foothold`), `RobotController.ts` (loads the foothold runtime, `setTerrain`), `SimRuntime.ts` (elevation map, terrain mode), `estimation.ts` (opt-in `consistencySigma`, `robustGain`, `attitudeKp/Ki/AccComp`, `contactFromTorque`, optional `contact` input to `step`), `sensors.ts` (configurable Mahony gains, acceleration compensation, optional `FootLoadEstimator`, `feetInImu()`), `catalog.ts` (G1 policy choice, `g1Estimator()`).

## Multi-floor navigation (branch `stairs-nav`, 2026-12-30)

"Go to <room on the other floor>" works in Classical mode when the active policy can climb stairs. Only the robot's own sensors and estimates are in the loop: saved LiDAR maps, live 2D scans, IMU / leg odometry and the particle-filter pose. Truth is read only by the test to score.

### What was built
- **Policy capability** in `catalog.ts`: `PolicyEntry.stairs = { up, down, minCmd }` (forward speeds on the flight, smallest command the policy reacts to). Set on Go2 MoE-CTS (default and `?policy=moects_gym`: 0.3 up / 0.4 down) and G1 FPM (`?policy=fpm`: 0.5 / 0.4, minCmd 0.2). Go2 `?policy=flat` and the G1 mjlab default have none and keep the old reason ("Other floor: the walking policy can't climb stairs yet", shown as "needs stairs").
- **Annotated stairs** in `regions.json` (from `house.py` / `beach_villa.py` via `scenes.py`): the stair connection has a `stairs` block with clear width, risers, rise / run, floor-to-floor height, the centre line (`flight.bottom` / `top`) and per floor an `entry` pose (line up here to take the flight) and an `exit` pose (stop here on arrival). `traversable` stays false (not every policy climbs); `RoomGraph(doc, canClimbStairs)` treats annotated stair connections as passable when it can.
- **Both floors' maps share the world x/y frame** (every SLAM map is anchored at an operator pose in the scene frame). Confirmed: after every switch the filter converged with fit 0.8–0.99 within ~0.1 m of truth.
- **`src/nav/stairs.ts`, `StairTraversal`**: a primitive any command owner can tick at the policy rate (`planStairs(doc, from, to, skill)`, `new StairTraversal(plan, { perception, robot, command }, radius)`, `tick(now, dt)` until `done` / `failed`). The agent layer can reuse it later; it is not wired there.
  1. *align*: on the current floor's map (particle-filter pose), turn to the flight heading, side-step onto the centre line, stop at the entry (±0.15 m along, ±0.06 m across, ±0.06 rad), with a floor on command size (FPM ignores < ~0.15 m/s).
  2. *flight*: `RobotPerception.holdLocalization(true)` freezes map <- odometry; the pose dead-reckons on odometry; constant stair speed, heading hold and centring (side-step + yaw on the lateral error). Lateral is nudged by the live scan's abeam returns (walls / balustrade / tread ends, with the annotated width) when it sees them.
  3. *arrive*: the flight is ending by the robot's own evidence: odometry height > 80 % of the floor height, or > 50 % with the dead-reckoned distance past the flight's end. Keep the stair speed until the body is level (attitude estimate) **and** odometry height has settled (< 5 cm in 0.6 s); then, if dead reckoning still puts it on the flight, move it to 0.25 m past the end, slow down, stop at the exit (or at a scan wall guard / a stall within 0.35 m).
  4. *settle*: `RobotPerception.switchFloor(to, pose)` loads that floor's saved map and restarts the particle filter at the dead-reckoned pose (σ 0.25 m, 6°); turn in place left/right until ≥ 5 updates and spread < 0.08 m. A fit < 0.6 restarts it once (tighter, from dead reckoning); after that it keeps turning until the fit reaches 0.6 and fails after 14 s if it never does (it used to accept 0.5 after the restart: one beach descent locked wrongly at 0.51 and wandered until the time limit). Odometry height must show > 60 % of the floor change.
- **Navigator** (`NavigationService.ts`): a goal on another floor becomes legs (drive to the entry, stairs, drive to the goal); the status stays `following` (the UI's state sets are unchanged) with a `stairs` field and a "Climbing the stairs (to …)" summary. Room options check the stair entry is reachable on this floor and the goal is free and reachable from the exit on the other floor's map (loaded in the background).
- **Go2 estimator**: `consistencySigma 0.2, robustGain` (as the G1 base config). With stance from foot height alone, the Go2's odometry read a house climb as 0.4 m of 3 m and 4.2 m of 5.7 m travelled (the lowest foot on stairs is often the one lifting off the lower step). With gating: height 70–95 %, along-track within ~0.2 m. No Go2 policy observes the velocity estimate, so only odometry / SLAM / localization change. Single-floor tour after the change: 5/5, worst localization error 0.08 m (was 0.16 m).
- **Beach villa scene fix**: the genkan umbrella stand stood at (-6.95, 1.1), on the line-up for the flight (a Go2 at the entry overlapped it). Moved beside the doorway (-5.05, 0.32). Beach maps rebuilt for both robots with `map-runner.mjs` (G1 f1 22/22 rooms, mean 0.07 m; f2 8/8, 0.04 m; Go2 f1 21/22, mean 0.18 m, the yard; f2 8/8, 0.08 m).
- **Tests**: `tools/stairs-nav-eval.js` (`__stairsNav.run`) and `tools/nav-runner.mjs` (headless real-GPU Chromium; also `tour` and `options` modes). Each trial: the operator puts the robot down in the low room (jitter ±0.15 m, ±0.3 rad), it is sent to the high room, then back (if the trip up fails it is put down upstairs). Success = navigation says arrived, the true position is in the goal room on the goal floor, no fall, within 150 s sim per trip.

### Results (real GPU, RTX 4050, headless Chromium, no console errors in any batch)
Final code, seed 21, 10 round trips per house batch, 5 per beach batch. Each trip: room on one floor to a room on the other, 150 s sim limit. Time scale 2 for batches (realtime factor = sim / wall at that scale, 0.95–1.0); the first Go2 house batch ran at time scale 1 (10/10 both ways, RTF 0.99–1.0).

| Robot / policy | Scene | Trip | Arrived | Falls | Timeouts | Other failures | Mean sim time |
|---|---|---|---|---|---|---|---|
| Go2 MoE-CTS (default) | house, kitchen ↔ master bedroom | up | 8/10 | 1 | 0 | 1 ("The stairs didn't end where the map says") | 61.5 s |
| | | down | 10/10 | 0 | 0 | 0 | 52.8 s |
| G1 FPM (`?policy=fpm`) | house | up | 10/10 | 0 | 0 | 0 | 73.0 s |
| | | down | 8/10 | 2 | 0 | 0 | 75.2 s |
| Go2 MoE-CTS | beach villa, zashiki ↔ sea-view bedroom | up | 4/5 | 1 | 0 | 0 | 65.2 s |
| | | down | 5/5 | 0 | 0 | 0 | 57.6 s |
| G1 FPM | beach villa | up | 9/10 | 1 | 0 | 0 | 76 s |
| | | down | 1/10 | 7 | 0 | 2 (one filter fit 0.49 at the stair foot: failed as it should; one wrong lock at fit 0.51 that wandered until the time limit, which led to the fit rule change below) | 78 s |

The G1 beach rows are two batches of 5 (seed 21 before the fit rule change, seed 33 after). Beach villa was "report only": the Go2 meets the house bar there too, the G1 FPM cannot get down this flight.

Single-floor regression, final code (house f1, 5-room tour, kitchen / study / living room / laundry / entry hall): Go2 default 5/5, worst localization error 0.08 m; G1 default 5/5, 0.11 m. Before the work: 5/5 (0.16 m) and 5/5 (0.09 m). Room options (`nav-runner.mjs ... options`): Go2 `?policy=flat` and the G1 default list every f2 room as "Other floor: the walking policy can't climb stairs yet"; Go2 default and G1 `?policy=fpm` list them as reachable.

Falls are the robot's own "Fell on the stairs" (estimated tilt > 53°), which ends the trip. The G1 house falls show as failures, not falls, in the eval's truth counter, because it stops sampling when navigation ends and the true tilt passes 63° a moment later; they are counted as falls here. Every post-flight relocalization that ran converged with fit 0.8–1.0. No console errors in any batch.

The Go2 "didn't end where the map says" trial: the robot was held up on the flight for ~39 s (true lateral offset up to 0.32 m, near the glass) while leg odometry kept integrating, so the dead-reckoned distance ran past the flight's end before the height did. The traversal stops and reports it, as intended; it does not recover.

### Rejected / changed on the way
- **Switching maps at 80 % of the height while still on the top steps**: on the beach villa the filter locked 0.5 m to the side (fit 0.55) and the robot was steered into the stair head. The map switch now happens only once it stands level and flat past the flight.
- **Slowing to the exit as soon as the end was detected**: a Go2 stalled on the last step, a G1 fell. The stair speed is kept until it is off the flight.
- **"Level" alone as off-the-flight**: the G1 torso stays level on stairs, so the wall guard fired on the next step and the robot stopped on the stairs (then the filter locked wrongly). Added the odometry-height plateau.
- **Localizing on the departure floor's map during the flight**: not tried in the loop. The 2D scan band follows the stance feet up the flight, so it sees the risers ahead and the other floor's walls, which are not in that map.
- **Odometry height alone for the floor change**: did not work for the Go2 before the estimator fix (0.4 m of 3 m); now combined with the along-track distance.
- **Scan centring** rarely fires (a measurement in ~5 % of sweeps: few in-band returns abeam). It is kept as a correction; the walls and balustrade keep both robots within ~0.15–0.25 m of the centre line anyway.
- **G1 descent at 0.3 m/s** (8 short trips stairs_top ↔ stairs_bottom): 1 fall in 6 descents, 2 failures to line up after a 180° turn next to the drop. No clear gain over 0.4 m/s at this n, so 0.4 stays.

### Open issues
- **G1 FPM descents still fall** about 1 in 5 on the house flight (policy; the true-pose stair test measured 23/30 at 0.5 m/s) and 7 in 10 on the beach villa flight (0.207 m rise / 0.23 m run, ~42°, 0.775 m wide; house 0.2 / 0.25, 0.91 m). The beach falls come 6–7 s into the descent with the robot within 4 cm of the centre line, so they are the policy's, not the steering's. 0.3 m/s down on the beach (4 trips, eval `skill` override) was no better: 1 arrived, 1 fall, 2 "Stuck on the stairs" (the policy hesitates at that command). Next things to try: an FPM checkpoint trained on steeper descents, or a per-flight speed / gait hint. Falls end the trip with "Fell on the stairs"; there is no retry.
- **Go2 climbs**: 2 falls in 15 climbs over both scenes, and one "The stairs didn't end where the map says" (held up near the glass balustrade while the leg odometry kept integrating). Both end the trip; neither recovers.
- **G1 descent dead reckoning** reads the distance ~0.4 m short; the off-the-flight snap corrects it, and the filter lands 0.2–0.8 m from the dead-reckoned pose. It converges, but a map with fewer features at the stair foot would be riskier.
- **Lining up after a 180° turn next to the drop** (robot put down on the stair head facing away) failed twice for the G1 FPM in the short-trip test; from the rooms it never happened.
- ~~The agent layer still says the robot can't climb stairs~~: done, see "Agent stairs" below.
- Floors in other scenes need a `stairs` block before they get multi-floor trips (only the house and beach villa have stairs).

## Wall guard: collision guard for manual driving, FPM as G1 default (branch `wall-guard`, 2026-12-30)

**Why.** FPM keeps stepping when it is pushed into a wall and falls; the mjlab flat policy just stalls. Manual (WASD / gamepad / touch) driving pushes into walls all the time, so FPM could not be the default.

**Repro before the guard** (house, real sensors, `?policy=fpm`):
- The hallway case (`__fpm.flat()` in the house, commands through `autopilot`, which the guard does not touch): **fell 3/3**, always in the 0.8 m/s segment. It walks into the garden glass past the potted plant, stalls at 0.05–0.08 m/s and falls.
- `__fpm.wall` from the spawn, guard off: 1 fall in 3 (at 1.0 m/s). From a clear lane (`pose [-1.5, 1.9, π/2]`), guard off: 0/6 falls, but body tilt reached 12–28° while it shoved the glass.

### Design (`src/sim/guard.ts`, hooked in `SimRuntime.ts` and `RobotController.ts`)
- **Only robot sensors and estimates.** It listens to the same LiDAR and depth-camera returns as the 2D scans (sensor frame) and places them with encoder kinematics, the attitude filter, odometry and the stance-foot floor height (`SensorSuite`), like `scan2d.ts`. No simulator truth. `perception.ts` and the nav files are untouched; the guard chains its own `onPoints` / `onSweep` listeners onto the sensors.
- **Obstacles are tall vertical structure, so stairs stay walkable.** Returns within 2.5 m go into 10 cm columns (odometry frame). A column is an obstacle when:
  - its returns span ≥ `minSpan` vertically (G1 0.35 m, Go2 0.4 m), counting only returns between 0.3 m below the feet and `top` (G1 1.4 m, Go2 0.55 m). A stair column holds at most one riser (~0.2 m), so flights up or down never trigger it, and the test needs no floor estimate (feet on different steps don't fool it). Drops are ignored, so a descending flight is never blocked;
  - or (G1 only) ≥ 2 returns sit at torso height (below 1.15 m) above a 43° envelope from the feet (table tops, counters with a thin front). Stairs (38–42°) stay under it.
- **Short memory (15 s, odometry frame).** The head D435 looks forward and the MID-360 sees nothing below ~1 m near the robot, so without memory a chair the robot walked past is invisible when it backs up. A column enters after 2 sweeps call it an obstacle, and is forgotten when the same sensor sees it again as clear, when it is under the robot's own footprint (odometry drift), beyond 3 m, or after 15 s.
- **Speed limit.** For the commanded direction, the free distance is the nearest obstacle column inside the lane swept by the body rectangle (G1 0.2 m ahead / behind, 0.22 m half-width; Go2 0.38 / 0.36 / 0.18). Allowed speed = (free − margin) / tau (G1 margin 0.15 m, tau 0.6 s; Go2 0.12 m, 0.5 s), so the stopping distance grows with speed and the robot eases to a stand. The side-step margin is 0.06 m (narrow places, the 0.95 m stair flight). Forward and sideways are limited separately first, so a diagonal push into a wall slides along it; the diagonal lane is checked only when neither axis is held back (corners). Turning is never limited; moving away is never limited. SONIC's coast distance is added to the margin.
- **Manual only.** `RobotController.commandSeq` counts `setVelocityCommand` calls; `SimRuntime` records the count after each `autopilot` call. A command set outside `autopilot` (App.tsx's `onFrame`: keyboard, gamepad, touch) is filtered at the next control step; Classical nav and the agent set commands inside `autopilot` and bypass it. `runtime.commandGuard = 'manual' | 'always' | 'off'` (tests use `'always'` to put an operator stand-in through it). `runtime.guard.state` has `limiting`, `scale`, `free`, `at` (the obstacle, robot frame). `getVelocityCommand()` now reports the filtered command.

### Results after (real GPU, RTX 4050, headless Chrome, realtime factor 0.93–1.0)
**Walls, G1 FPM (default path):**
- Hallway case through the joystick path (`__fpm.flat({ manual: true })`, house): **0 falls in 5 runs** (4 with earlier builds, 1 with the final one). It comes to a stand at the glass in the 0.8 segment (0.00 m/s) instead of falling.
- `__fpm.wall`, clear lane, 0.5 / 0.8 / 1.0 m/s, 10 s pushing: **0/6 falls** with the final build (0/9, 0/9 and 0/6 with earlier builds). Stops with the pelvis 0.43–0.52 m from the glass; max tilt 5–9° (12–28° without the guard).
- From the spawn (first build): 0/9 falls; 4 of the 9 stopped about 1.1 m short because the gait drifts left into the potted plant's lane, which is a real obstacle.
- Escape check (`fwd` into the glass, then): pushing on at 1.0 → 0 m/s; side-step right 0.95 m in 3 s; diagonal forward-left slides 0.67 m left; turn in place unaffected; backing away 1.5 m.
- Backing into a dining chair (a scripted 8-segment drive): one fall in 5 page loads before the memory (the robot backed onto the chair, which no sensor could see behind it). After: 0/9 (6 with a first memory rule, 3 with the final one) plus 0/3 in the scene check below; it stops ~0.3 m short of the chair.
- Screenshot check: FPM held at 1.0 m/s toward the garden glass stands upright 0.42 m from it, command throttled to 0.01 m/s.

**Flat ground, G1** (flat scene, commands through the joystick path, guard on; true vx / wz):

| Command | FPM (default) | mjlab flat (`?policy=flat`) |
|---|---|---|
| fwd 0.5 | 0.43 | 0.45 |
| fwd 0.8 | 0.79 | 0.71 |
| turn 0.8 rad/s | 0.97 | 0.73 |
| arc 0.4 / 0.5 | 0.27 / 0.57 | 0.31 / 0.46 |
| back −0.5 | −0.49 | −0.39 |
| side 0.3 | 0.29 | 0.16 |

Same numbers as through `autopilot` (phase 1c table): the guard doesn't touch open ground. No falls.

**House stairs, FPM with the guard on the operator's commands** (`guard: true`, 0.5 m/s, n = 10):
- Up: **40/40**: 10/10 each on seeds 7, 11, 13 with earlier guard builds and 10/10 (seed 13) with the final one. The guard limited 0–6% of the time (sideways corrections near the balustrade).
- Down: 7/10 and 4/10 (seeds 13, 7) with the final build. **Without the guard in the same session: 4/10 and 7/10** (seeds 7, 11). Earlier builds with the guard: 6, 7, 6, 7 /10. So the guard is neutral on the descent.
- **Descent regression, not from the guard:** phase 1c measured 23/30 (depth map) before `g1-fpm` was merged with the Go2 work. That merge added an invisible collider to the glass balustrade (`d96f8fe`), which the depth camera now sees at the open edge of the flight. With ray-cast truth terrain it still descends 10/10 (seed 7), so the loss is in perception near that edge (likely the balustrade in the foot patches; not confirmed).
- Two guard false positives found and fixed on the descent: the floor-2 slab edge over the lower steps looked like a torso-height overhang from the top (now the envelope stops at 1.15 m), and the operator's side corrections were braked by the side walls (smaller side margin).

**Go2 (MoE-CTS default), guard on:**
- Walls, clear lane, 0.5 / 0.8 / 1.2 m/s: 0/6 falls (final build, and 0/6 before), stops 0.48–0.55 m from the glass (body centre; nose ~0.12 m off), tilt ≤ 10° (20–28° without it). From the spawn without the guard: 1 fall in 6.
- Flat scene through the joystick path: identical to the autopilot numbers (0.46 / 0.73 / 0.80 / −0.48 / 0.29).
- House stairs up at 0.3 m/s: 9/10 with the guard vs 8/10 without (seed 7); 9/10 with the final build (seed 11). Down at 0.5 m/s: 10/10 (seeds 7, 11). The first build (minSpan 0.3) stalled it at the first riser in 5/10: climbing onto a step it pitches up ~20° and the attitude lag smears one riser over 0.33 m in a single L1 sweep.

**Other checks with FPM as default** (no `?policy`, real sensors):
- The default path gets the FPM estimator (`kp 0.3`, acceleration compensation, torque foot loads), the elevation map and the guard.
- Scene sanity, a scripted manual drive from each spawn (forward, turns, side-step, back-up), final build: no falls in any of the 8 G1 scenes (house 3/3, tokyo_apartment, hotel_room, conbini, factory, city_park, beach_villa, flat). Before the memory the house run fell once (the chair case above).
- Classical nav tour (kitchen → study → living room → entry hall, autopilot, no guard): FPM 4/4 arrived, 0 falls, in two sessions (it stops up to 0.4 m short twice per tour: FPM coasts less than the stopping distance the navigator assumes); flat policy 4/4, 0 falls.
- **SONIC was broken by the switch, now fixed.** With FPM loaded, turning SONIC on made the G1 fall within a second of standing, even with truth sensors (so not the estimator). Cause: `RobotController` fed SONIC the joint state, and applied its targets and motor gains, in the loaded policy's joint order. The mjlab flat policy uses MuJoCo order, which is what SONIC expects; FPM uses Isaac Lab order, so every joint was scrambled. `RobotController` now maps SONIC's MuJoCo order to the policy's order (`mjOrder()` / `sonicToPolicy()`). After the fix, with FPM as default (real HF download, ~60 s): SONIC stands, walks, stops and turns without falling; driving it at 0.8 m/s into the glass, the guard stops it 0.43 m short; switching SONIC off, FPM walks on (1.6 m, no fall). With `?policy=flat` it behaves as before.
- `npm run build` exits 0; no console errors in any run.

### Open issues
1. Descent reliability on this branch (above); look at the balustrade in the elevation map first.
2. Low obstacles under ~0.35 m span (a footstool, a low box) are not obstacles to the guard, nor are drops; the FPM policy steps onto low things itself, the flat policy may trip.
3. Backing up is guarded only by memory: something that moved behind the robot since it last saw it is invisible (the real robot has the same blind spot).
4. Odometry drift on a flight (~0.4 m) moves remembered side walls inward, so sideways commands near the end of a climb are braked a little.
5. Agent mode with FPM was not re-tested (the agent drives through `autopilot`, so the guard is not involved).

### Files
New: `src/sim/guard.ts`. Changed: `src/sim/SimRuntime.ts` (guard wiring, manual/autopilot detection, `commandGuard`), `src/sim/RobotController.ts` (`requested` vs filtered `command`, `commandSeq`, `commandFilter`; SONIC joint-order mapping), `src/config/catalog.ts` (G1 default `fpm`), `tools/fpm-eval.js` (`wall()`, `flat({ manual })`, `stairs({ guard })`, `guardPct` / `firstLimit` per trial), `tools/fpm-runner.mjs` (`--robot`, `--policy=-`), README.

## Per-flight stair limits and agent stairs (branch `stairs-nav`, 2026-12-30)

### Per-flight limits
- **Design.** `StairSkill.limits = { up: { minRun, maxRise }, down: { minRun, maxRise } }` in `catalog.ts`: the shallowest tread and tallest riser the policy handles, per direction. Each flight's `stairs` block in `regions.json` already had `rise`, `run`, `width`, `risers`; the generators now also write `nosing` (house 0.02 m, beach villa 0.015 m; the beach overhang is the visual kumiko finish only). `flightRefusal(flight, dir, skill)` in `stairs.ts` returns the reason or null (2 mm tolerance for rounding). `planStairs` returns null for a refused flight; `RoomGraph` now takes the skill and makes each stair edge traversable per direction, so the room list and goToRegion give the reason: "Other floor: the walking policy can't go down these stairs: 23 cm treads, it needs at least 25 cm". Same prefix as before, so the UI chip still reads "needs stairs" (src/ui is not mine; a GUI session could add a "too steep" chip by matching `can't go down these stairs` / `can't climb these stairs`).
- **Values:**

| Policy | Up: min tread / max riser | Down | Evidence |
|---|---|---|---|
| G1 FPM (default) | **0.25** / 0.21 m | **0.25** / 0.21 m | Up limited to 0.25 m too (2026-12-30): the beach climb works (9/10) but the robot could not come back down, so the one-way trip is blocked to keep the demo from stranding the G1 upstairs. Trained on 0.25–0.30 m treads. Beach (0.23 m treads, 0.207 m risers) up: 9/10 Classical, 8/10 stair test; down: 1/10 Classical, 4/10 stair test, falls with the robot centred. Risers measured up to 0.207 m. |
| Go2 MoE-CTS lab (default) | 0.23 / 0.23 m | 0.23 / 0.23 m | Trained on 0.05–0.257 m risers; 5/5 on 0.23 m risers (dev course), beach 0.23 m treads 4/5 up, 5/5 down with navigation. |
| Go2 MoE-CTS gym | 0.25 / 0.23 m | 0.25 / 0.23 m | Only measured on 0.25–0.27 m treads, so the beach villa flight is refused both ways. |

- **G1 FPM up the beach villa: allowed.** 0.23 m is 2 cm under the training range, and the climbs measured 9/10 and 8/10 (as good as the house descent we already accept). Refusing it would be refusing a measured capability. The catch is that the robot can't come back down that flight, so the agent's `list_rooms` marks it "One way: it could not come back"; Classical just lists the upstairs rooms as reachable and, once upstairs, lists the ground floor as refused with the reason. If the owner prefers no one-way trips, set G1 FPM `limits.up.minRun` to 0.25.
- **Classical after the change** (final code, real GPU, no console errors): G1 house kitchen ↔ master bedroom, 3 round trips (seed 21): 3/3 up, 2/3 down (1 "Fell on the stairs"), in line with the earlier 10/10 and 8/10. Room options: G1 `?policy=flat` from the master bedroom lists the ground floor as "Other floor: the walking policy can't climb stairs yet" (unchanged); G1 default lists both floors reachable; Go2 default on the beach villa upstairs lists the ground floor reachable.
- **Checked** (`nav-runner.mjs ... options`, Classical): G1 beach from f1: all 30 rooms reachable; from f2 (`{"at":"bedroom_1"}`): all 22 f1 rooms "Other floor: the walking policy can't go down these stairs: 23 cm treads, it needs at least 25 cm", f2 rooms reachable. No console errors.

### Forward dead band (found on the way)
- The agent's `walk_to` with the G1 FPM stalled ("stuck", or `take_stairs` "Couldn't line up with the stairs"): FPM marks time below ~0.25 m/s. Measured, house, 4 s per command (true displacement): 0.15 m/s → 0.04 m, 0.2 → 0.06, 0.25 → 0.23–0.39, 0.3 → 0.65–0.71, 0.4 → 1.08–1.24. The agent crept at `MIN_SPEED` 0.25 and the stair line-up pushed along the flight at `minCmd` 0.2.
- Fix: `PolicyEntry.minVx` (FPM 0.3, default 0.25), `minForward(robotId)`. The agent's walk primitives never command less forward speed; `StairTraversal` align pushes at least `minVx` along the flight when more than 0.14 m off the entry (inside that band, which the Classical drive leg normally delivers, it is unchanged). Classical passes it too.

### Agent stairs
- **Tool `take_stairs {floor}`** (`AgentBridge.ts`): "Walk the stairs to another floor: line up at the flight's start, walk the flight, then relocalize on that floor's map (about a minute). Stand within 0.8 m of the start point from list_rooms first. Outcomes: new_floor (call list_rooms again: coordinates and rooms are now that floor's), refused (the walking policy can't take this flight that way; it did not try), not_at_stairs, not_lined_up, fell, lost_localization, stuck."
- **`AgentRobot.takeStairs`** checks localization, resolves the floor by id or label, finds the flight (`findStairs`), refuses with `flightRefusal`, requires the robot within 0.8 m of the entry, then runs a `StairTraversal` (the same class as Classical, not a fork) as a motion primitive: ticked from `AgentRobot.tick`, commands acceleration-limited like the navigator's `drive`. The traversal's own tilt (0.6), progress and time checks replace the primitive's upright check (a Go2 pitches on a flight). Failures map to `fell` / `lost_localization` / `not_lined_up` / `stuck` / `failed`, with where it happened (before the flight / on the stairs / at the top or bottom). Cancelling releases localization (`abort`).
- **What the agent knows** (only things the robot has): the annotated map (`regions.json` stairs blocks, loaded by the agent for the scene of its labels doc) and the saved SLAM map of each floor with its name pins. `list_rooms` adds `stairs` (to_floor, direction, flight size, start pose and the room it is in, arrives_at, `usable` / `why_not`, one-way `warning`) and `other_floors` (rooms segmented from that floor's saved map: id, label, tags, open_spot). `observe.robot.can_take_stairs` replaces the hard-coded `can_climb_stairs: false`.
- **Guard:** `walk_to`, `walk` and `approach` refuse a straight line that runs onto a flight's footprint on this floor (`stairs_in_the_way`), so the model can't walk up or down a flight with a plain move.
- **Prompt:** "The robot cannot climb stairs" is gone; a paragraph says how to change floors (walk to the start point through doorways, take_stairs, list_rooms again; never use walk/walk_to on stairs; report refusals; heed one-way warnings).

### Results: scripted agent through the tool executor (no model, no API calls)
`tools/agent-stairs-eval.js` via `nav-runner.mjs <base> <robot> <scene> - agent '{...}'`. A scripted agent calls `window.playground.agent.bridge.execute` (the code path a model's tool_use hits) and plans only from tool results: observe → list_rooms → BFS over the listed doorways (walk_to approach points) → walk_to the stairs start → take_stairs → list_rooms → route to the goal room's open spot. Recovery on blocked/stuck: back up 0.3 m, step to the room's open spot, retry. Truth only scores: arrived = in the goal room on the goal floor, no fall. Time scale 2, 240 s sim limit per trip, real GPU (RTX 4050), no console errors.

| Robot / policy | Scene, rooms | Direction | take_stairs | Trips arrived | Falls | Refused | Lost localization | Mean sim time (arrived) |
|---|---|---|---|---|---|---|---|---|
| G1 FPM (default) | house, study ↔ master bedroom, 2 batches × 5 (seeds 21, 33) | up | 10/10 new_floor | 10/10 (batch 1 scored by stair outcome, see below) | 0 | 0 | 0 | 77.6 s (batch 2) |
| | | down | 9/10 new_floor | 9/10 | 1 (on the flight) | 0 | 0 | 55 s |
| Go2 MoE-CTS (default) | house, study ↔ master bedroom, 5 (seed 21) | up | 5/5 | 5/5 | 0 | 0 | 0 | 68.8 s |
| | | down | 5/5 | 5/5 | 0 | 0 | 0 | 63.2 s |
| Go2 MoE-CTS | beach villa, genkan ↔ upstairs corridor, 1 | up | 1/1 | 1/1 | 0 | 0 | 0 | 52.2 s |
| | | down | 1/1 | 1/1 | 0 | 0 | 0 | 31.0 s |
| G1 FPM | beach villa, genkan ↔ upstairs corridor, 1 | up | 1/1 | 1/1 (list_rooms showed the one-way warning) | 0 | 0 | 0 | 43.1 s |
| | | down | **refused** ("The walking policy can't go down these stairs: 23 cm treads, it needs at least 25 cm. The robot did not set foot on the stairs.") | — | 0 | 1 | 0 | — |

- Every post-flight relocalization converged; localization error at the end of a trip 0.01–0.10 m (truth, scoring only).
- **Beach routing (not stairs):** from the zashiki and to the bedrooms the scripted straight-line routes failed on furniture and doorway points (a "no doorway route" to bedroom_1 on the Go2 f2 map, timeouts at doorway jambs); in those runs `take_stairs` itself went 2/2 up for the Go2 and the G1 descent was refused 2/2. On the G1 f1 map the `stairs_bottom` room reaches onto the flight, so one doorway approach point lay on it and `walk_to` answered `stairs_in_the_way` (the guard working); the eval skips such a point, as a model would.

- **Arrival rule:** in the house master bedroom the open spot sits behind the bench at the foot of the bed (the map misses low furniture), so the last walk_to ends `timeout`/`blocked` about 0.7 m short; the eval counts a trip as arrived when observe puts the robot in the goal room (as a model would judge). G1 batch 1 ran before that rule: its 5 trips up all reached the master bedroom (true position in the room) and are counted by the stair outcome.
- **Development runs before the final code** (G1 house, kitchen start, not counted above): 2 falls in 3 descents, 2 "Couldn't line up" (the dead band, fixed), and the kitchen island blocked the scripted straight-line routes (so the batches start in the study).

### Open issues
- **Not tested: how a real model uses the tool** (by design, no API spend). The prompt and descriptions are short; watch the first real runs for walk_to to the start point before take_stairs, and for respecting `usable: false`.
- Agent `walk_to` can end `timeout` instead of `blocked` in front of low furniture (the bench): the blocked test flickers as the depth camera sees it intermittently. Pre-existing; a model gets `timeout` and has to look.
- One-way trips (G1 FPM up the beach villa) are allowed; see above.
- `take_stairs` that fails on the flight leaves the robot standing on the stairs with localization released (same as Classical); there is no recovery primitive.
- The UI chip for a refused flight still reads "needs stairs".

### Files
`src/config/catalog.ts` (limits, `minVx`, `minForward`), `src/nav/stairs.ts` (`flightRefusal`, `stairDirection`, `minVx` in the plan and align), `src/nav/planner.ts` (direction-aware `RoomGraph`), `src/nav/NavigationService.ts`, `src/nav/regions.ts` (`nosing`), `src/agent/AgentRobot.ts`, `AgentBridge.ts`, `AgentBrain.ts`, `tools/model-prep/house.py`, `beach_villa.py` (+ regenerated `regions.json`), `tools/agent-stairs-eval.js`, `tools/nav-runner.mjs` (`agent` mode, `options {"at"}`).
