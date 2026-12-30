# Physical AI Playground

A Unitree **G1** humanoid and **Go2** quadruped walking under trained RL policies, entirely in the browser.

- **Physics:** MuJoCo 4.2, compiled to WebAssembly, at 200 Hz.
- **Policies:** ONNX models run at 50 Hz in ONNX Runtime Web.
- **Rendering:** three.js.
- **Hosting:** a static site (GitHub Pages) with no backend.

You drive the robot with the keyboard, a gamepad or a touch joystick, and you can push it with the mouse. Two scenes are included: a two-floor house and a park with uneven terrain.

It has the simulation, LiDAR SLAM and localization, a classical navigation stack, and a Claude agent that navigates and searches using only the robot's own sensors, camera and map. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Run it

Requires Node 22+.

```bash
npm install
npm run dev          # http://localhost:5173
```

| Command | What it does |
|---|---|
| `npm run dev` | Dev server with hot reload |
| `npm run build` | Type-check, then build into `dist/` |
| `npm run preview` | Serve `dist/` locally |
| `BASE_PATH=/repo-name/ npm run build` | Build for a GitHub Pages project subpath |

In Git Bash on Windows, prefix the subpath build with `MSYS_NO_PATHCONV=1`. Otherwise Git Bash rewrites `/repo-name/` into a Windows path.

URL parameters:
- `?robot=g1|go2&scene=house|park|flat` picks the robot and scene. The URL updates when you switch.
- `?policy=flat|moects_gym` swaps the Go2 off its default MoE-CTS stair policy (old flat policy, or the earlier Isaac Gym MoE-CTS checkpoint). See NOTES.md "Go2 stair policy".
- Locomotion tests: `node tools/loco-runner.mjs http://localhost:5173 go2 flat - script.json`, where `script.json` is e.g. `[{"fn":"flat"}]` or a `stairs` run (see `tools/loco-eval.js`).
- `&touch` forces the on-screen joystick on a desktop browser.
- The G1 runs the perceptive stair policy ("Watch Your Step", FPM) by default. It builds its own elevation map from the head depth camera and climbs the house stairs. `&policy=flat` brings back the mjlab flat-ground policy (it also switches the Go2 to its flat policy). See NOTES.md, "FPM policy" and "Wall guard".
- `&terrain=truth` (dev server only, with the FPM policy): feeds it ray-cast ground-truth terrain instead of the depth map. Diagnostic only; production builds ignore it.

**Driving by hand slows the robot before it walks into something.** A collision guard (`src/sim/guard.ts`) scales the keyboard / gamepad / joystick speed down as the body nears a wall or furniture in the direction of travel, from the robot's own LiDAR and depth camera, and brings it to a stand about 0.15 m short. Turning and moving away are never limited, and stairs are not treated as obstacles. Classical navigation and the agent bypass it (they have their own obstacle handling). `playground.runtime.commandGuard = 'off'` turns it off from the console.

FPM stair tests (dev server running, one headless real-GPU browser at a time; prints JSON incl. per-trial realtime factor `rtf`):

```bash
node tools/fpm-runner.mjs http://localhost:5173 house stairs '{"dir":"up","n":10,"terrain":"sensor"}'
node tools/fpm-runner.mjs http://localhost:5173 beach_villa stairs '{"dir":"down","n":10,"terrain":"truth"}'
node tools/fpm-runner.mjs http://localhost:5173 flat flat '{"terrain":"sensor"}'   # add --policy=flat for the mjlab flat policy
node tools/fpm-runner.mjs http://localhost:5173 house flat '{"manual":true}'        # same segments through the joystick path (guard on)
node tools/fpm-runner.mjs http://localhost:5173 house wall '{"speeds":[0.5,0.8,1.0],"pose":[-1.5,1.9,1.5708,0]}'  # drive at a wall by hand
node tools/fpm-runner.mjs http://localhost:5173 house stairs '{"dir":"up","n":10,"guard":true}' --robot=go2 --policy=-  # any robot; '-' = its default policy
```

`window.playground` exposes `{ runtime, localization, navigation, agent, regions }` for debugging from the console.

### Controls

| Input | Action |
|---|---|
| W / S or ↑ / ↓ | forward / back |
| A / D or ← / → | turn |
| Q / E | side-step |
| R | reset |
| C | cycle camera (follow, orbit, map, robot eye) |
| Space | pause |
| Mouse drag on the robot | push it (spring force) |
| Gamepad | left stick moves, right stick turns, Y resets, X changes camera |

### Verify it works

1. Run `npm run build`. It should exit 0.
2. Run `npm run dev` and open the page. The G1 should stand in the house hallway. Hold W: it walks, and the Telemetry panel shows actual `vx` tracking the commanded value. Policy should read 50 Hz and Real-time about 100%. Keep holding W toward the garden glass: it slows and stops about half a metre short instead of walking into it.
3. Switch to Go2. It loads lazily and keeps the current scene when it supports it. Pick "Park terrain" to walk it on uneven ground.
4. Optionally run the headless Python reference, which uses the same observation pipeline as the browser:
   ```bash
   cd tools/model-prep && uv sync
   uv run python verify_policy.py --robot g1 --policy ../../public/sim/policies/g1/mjlab_velocity_flat --scene flat
   ```
   It exits 0 if the robot did not fall and tracked the forward command. (This checks the mjlab flat policy; the FPM policy is checked in the browser with `tools/fpm-runner.mjs`.)

## Deploy to GitHub Pages

`.github/workflows/deploy.yml` runs on every push to `main` or `master`. It builds with `BASE_PATH=/<repo>/` and publishes `dist/` through `actions/deploy-pages`.

One-time setup: in the repo, go to Settings → Pages → Source and choose **GitHub Actions**.

The site is about 35 MB on disk. A first visit downloads roughly 10–15 MB gzipped: the ORT and MuJoCo wasm files plus one robot and one scene. The second robot and scene load only when selected.

## Agent proxy (Claude API, capped at $10/month)

The agent (`src/agent/`, input bar at the bottom of the screen; captions over the scene, and a mission log with every step and camera frame) talks to Claude through `proxy/`, a Cloudflare Worker that holds the Anthropic API key as a secret and enforces a model allowlist, token cap, rate limit and optional daily budget. The hard cap is a dedicated Claude Console workspace with a $10 monthly spend limit. The browser side is `src/agent/transport.ts`, which reads the public `VITE_AGENT_PROXY_URL`. Setup steps: [docs/AGENT_PROXY.md](docs/AGENT_PROXY.md). Never put the key in the site or the repo.

## Swap in your own policy (e.g. SuperMimic)

The browser reproduces mjlab's observation and action pipeline. A policy trained in mjlab on these robot models drops in without code changes, as long as its observation terms are ones the browser already implements.

### 1. Export ONNX from mjlab

mjlab's exporter (`mjlab.rl.exporter_utils.attach_metadata_to_onnx`) writes the policy contract into the ONNX `metadata_props`: joint names, default pose, action scale, observation names, scales, history and clip. ONNX Runtime Web can't read metadata, so step 2 copies it into a JSON sidecar.

### 2. Generate the sidecar

```bash
cd tools/model-prep && uv sync
uv run python policy_config.py path/to/policy.onnx --robot g1 \
  --out ../../public/sim/policies/g1/my_policy \
  --command-ranges '{"vx":[-1,1.5],"vy":[-0.5,0.5],"wz":[-1,1]}'
```

This writes `my_policy.onnx` (external weights merged into one file) and `my_policy.json`.

### 3. Point the site at it

Edit `src/config/catalog.ts`:

```ts
policy: { onnx: 'sim/policies/g1/my_policy.onnx', config: 'sim/policies/g1/my_policy.json', label: 'SuperMimic' },
```

Or load it at runtime without a rebuild. The policy must use the same `control_dt`, because decimation is fixed at scene load:

```js
await playground.runtime.controller.loadPolicy('sim/policies/g1/my_policy.onnx', 'sim/policies/g1/my_policy.json')
```

### Policy JSON (`robot-playground/policy@1`)

| Field | Meaning |
|---|---|
| `onnx`, `input_name`, `output_name` | Model file and tensor names (input `[1, obs_dim]` float32, output `[1, action_dim]`) |
| `obs_dim`, `action_dim` | Checked at load; a mismatch is an error, not a silent misbehaviour |
| `control_dt` | Policy period (0.02 s = 50 Hz). Physics runs at 0.005 s, so decimation is 4. |
| `joint_names` | **Policy joint order.** Actions and joint observations use this order. It is mapped to MJCF joints by name, so it doesn't need to match the MJCF order. |
| `default_joint_pos` | Per joint; used by `joint_pos_rel` and the action offset |
| `action_scale` | Per joint (or a scalar). PD target = `default_joint_pos + action_scale * action` |
| `stiffness`, `damping` | Optional per-joint kp/kd. When present, they overwrite the actuator gains. When null, the gains baked into `robot.xml` (from mjlab's constants) are used. |
| `observations[]` | Ordered terms `{name, scale, clip, history}`. Each term is computed, scaled, clipped, then stacked oldest → newest when `history > 0`. |
| `command.name`, `command.ranges` | Command term name and the UI's speed limits |

### Sensors: what the robot actually gets

The policy never reads simulator state. `src/sim/sensors.ts` (`SensorSuite`) gives it what hardware would:
- a noisy, biased IMU;
- a Mahony attitude filter;
- quantized encoders;
- a leg-odometry + IMU velocity estimate (`src/sim/estimation.ts`).

Motor targets arrive 5 ms after the sensor read. The robots also carry a simulated LiDAR (`src/sim/lidar.ts`) and the head camera, both at the mount poses from Unitree's URDFs. Odometry dead-reckons from a known start pose.

In the app:
- the radar button shows the point cloud and the estimated pose (pink ring);
- the eye button shows the camera feed;
- the telemetry panel puts **robot est.** next to **true**.

For comparison runs, `playground.runtime.controller.setSensorMode('truth')` feeds exact values. `tools/estimator-eval.js` runs a scripted drive on both. Numbers and assumptions are in NOTES.md ("Realism rule").

### Maps and localization: what the robot believes

The robot localizes itself on a map that it built with its own LiDAR (`src/nav/`):

1. **2D scan** (`scan2d.ts`): every LiDAR return is placed in the odometry frame as it arrives. It uses the encoder-kinematics LiDAR mount, the attitude filter and the floor under the feet. Then it is cut to a height band above the floor.
2. **SLAM** (`slam.ts`, `grid.ts`): odometry prediction plus correlative scan matching against a log-odds occupancy grid. There is no loop closure.
3. **Saved maps**: `public/sim/scenes/<scene>/maps/<robot>-<floor>.png/.json` (map_server style), listed in `public/sim/maps.json`. They were built by an operator-driven mapping walk (below).
4. **Localization** (`amcl.ts`): a 400-particle Monte Carlo filter on the saved map, started at the operator's pose. Being carried to another floor loads that floor's map.

The minimap (bottom-centre on desktop, a pill on phones) shows the robot's map, its live scan, the particles and its pose estimate. **Re-map** builds a fresh map live as you drive. The eye toggle overlays the true pose, labelled as debug.

**Rebuild the maps** (dev server only; the save endpoint doesn't exist in production builds). Open `/?robot=g1&scene=house`, load `/tools/nav-eval.js` and `/tools/map-drive.js` with script tags, then in the console:

```js
await __mapDrive.run({ floor: 'f1', timeScale: 3 });  // operator walks every room; SLAM maps
await __mapDrive.save({ floor: 'f1', z: 0 });         // writes the PNG/JSON + maps.json
```

For the upper floor, put the robot upstairs with **Teleport to floor** first. The operator steers with the simulator's pose and geometry, like a person watching with a joystick. Only the robot's SLAM, which uses its sensors alone, makes the map. `__mapDrive.run({ startMapping: false })` repeats the walk while localizing and reports the error against truth. Pass `include: [...]` (a list of room ids) to walk only some rooms. The current maps skip `bedroom_2` (G1 f2) and `front_terrace` (Go2 f2), and the G1 f1 map has no side yard.

### Classical navigation: send the robot to a room

Open **Controls**, switch the mode to **Classical**, pick a room and press **Go**, or tap a spot on the minimap. The stack (`src/nav/costmap.ts`, `planner.ts`, `NavigationService.ts`) uses only what the robot believes: its localized pose, its saved map and its live scans.

1. **Room graph** (`regions.json` connections) decides which rooms are reachable at all. Other floors (unless the policy climbs stairs, see below) and unmapped rooms show up greyed out under "Can't reach from here" with a short reason. A flood fill over the costmap marks rooms whose doorway is too narrow for the robot as "too tight".
2. **Costmap** (ROS costmap_2d style): the static layer comes from the saved map (unknown cells are lethal), plus one live obstacle layer per sensor (LiDAR, and on the G1 a head D435-style depth camera that sees low furniture and stair drop-offs). Each layer clears only its own marks; a cell blocks after 2 hits and expires after 20 s. Inflation uses each robot's `nav` radius from `catalog.ts`.
3. **Grid A\*** on the costmap, with line-of-sight smoothing. It replans every second (keeping the current path unless the new one is clearly shorter) and at once when the path ahead gets blocked.
4. **Pure-pursuit follower** at the 50 Hz policy rate, through `SimRuntime.autopilot`, outputs `setVelocityCommand`. It slows near obstacles, turns in place in tight spots, side-steps away from close obstacles (scan-based guard), backs up when stuck, and waits while the robot is down.

Driving by hand (any key or stick) cancels the goal. The status shows in the Controls panel and on the minimap header (or the collapsed pill on phones), with a Stop button.

**Rooms on the other floor** are reachable when the active locomotion policy can climb stairs: its catalog entry has a `stairs` skill (`src/config/catalog.ts`; the Go2 default MoE-CTS and `?policy=moects_gym`, the G1 default FPM). With any other policy they stay greyed out ("needs stairs").

**Per-flight limits.** Each `stairs` skill also says which flights the policy handles, per direction (`limits: { up: { minRun, maxRise }, down: {...} }`, shallowest tread and tallest riser), and each flight in `regions.json` carries its geometry (`rise`, `run`, `nosing`, `width`, from the scene generators). A flight outside the range is refused before the robot sets foot on it, with the reason in the room list (e.g. G1 FPM upstairs in the beach villa: "Other floor: the walking policy can't go down these stairs: 23 cm treads, it needs at least 25 cm"). Values and evidence: NOTES.md "Per-flight stair limits".

The trip runs in legs:

1. Drive to the flight's entry pose on this floor (`stairs` block of the stair connection in `regions.json`, an annotated map like a real deployment's).
2. Walk the flight (`src/nav/stairs.ts`, `StairTraversal`): line up on the centre line with the particle-filter pose, then hold localization and dead-reckon on odometry at the policy's stair speed, with heading hold and centring from the live scan.
3. When odometry says the flight is ending, keep the stair speed until the body is level and the odometry height has settled, then stop at the exit pose, switch to the other floor's saved map (both floors' maps share the world frame), restart the particle filter at the dead-reckoned pose and turn in place until it converges with a good fit.
4. Drive on to the room.

No simulator truth is used. `StairTraversal` is a standalone primitive (tick it at the policy rate and forward its command); the Claude agent's `take_stairs` tool runs the same class.

**The agent changes floors too.** `list_rooms` lists the stair flights from the current floor (start point and the room it is in, where it arrives, size, `usable` or `why_not`, a one-way warning) and the rooms on the other floors' saved maps. The agent walks to the start point itself and calls `take_stairs` with the floor; the tool lines up, walks the flight, relocalizes on the new floor and returns `new_floor`, `refused`, `not_at_stairs`, `not_lined_up`, `fell`, `lost_localization` or `stuck`. `walk_to` / `walk` / `approach` refuse lines that run onto a flight. Test it without a model or API calls (a scripted agent calls the tool executor, `window.playground.agent.bridge.execute`, like a model's tool_use would):

```sh
node tools/nav-runner.mjs http://localhost:5177 g1 house - agent '{"low":"study","high":"master_bedroom","n":5}'
node tools/nav-runner.mjs http://localhost:5177 g1 beach_villa - options '{"at":"bedroom_1"}'   # room list as the picker shows it, from upstairs
```

Scripted-agent results (NOTES.md "Per-flight stair limits and agent stairs"): G1 house `take_stairs` 10/10 up, 9/10 down (1 fall); Go2 house 5/5 and 5/5; beach villa Go2 up and down, G1 up, G1 descent refused.

**Multi-floor test** (headless real-GPU browser, truth used only to score; one round trip per trial):

```sh
node tools/nav-runner.mjs http://localhost:5177 go2 house - stairs '{"low":"kitchen","high":"master_bedroom","n":10,"timeScale":2}'
node tools/nav-runner.mjs http://localhost:5177 g1 house fpm stairs '{"low":"kitchen","high":"master_bedroom","n":10}'
node tools/nav-runner.mjs http://localhost:5177 go2 house - tour '["kitchen","study","living_room"]'
```

Latest results (NOTES.md "Multi-floor navigation"): Go2 house 8/10 up, 10/10 down; G1 FPM house 10/10 up, 8/10 down; Go2 beach villa 4/5 up, 5/5 down; G1 FPM beach villa 9/10 up, 1/10 down (the policy falls on that steeper flight). `--out=file.json` saves the full result, `--shots=dir` saves screenshots the eval asks for.

**Tour test** (dev console, truth used only to score):

```js
const { tour } = await import('/tools/nav-tour.js');
await tour(['kitchen', 'den', 'sun_room'], { timeScale: 2 });
```

Each goal reports the result, the planned length, sim seconds, the true distance to the goal, the worst localization error and falls.

### Observation terms implemented

These are in `src/sim/observations.ts`. Aliases are in parentheses.

| Term | Value |
|---|---|
| `base_lin_vel` | Leg-odometry + IMU **estimate**. The sim-only `imu_lin_vel` velocimeter is used only in `'truth'` sensor mode. |
| `base_ang_vel` | Gyro reading with noise and bias |
| `projected_gravity` | Attitude-filter gravity direction (IMU frame) |
| `joint_pos` (`joint_pos_rel`) | Encoder reading − `default_joint_pos`, policy order |
| `joint_vel` (`joint_vel_rel`) | Reported joint velocity (noisy), policy order |
| `actions` (`last_action`) | Previous raw policy output |
| `command` (`velocity_commands`, `generated_commands`, `twist`) | `[vx, vy, yaw_rate]` |

For a policy with a new term, such as a motion-reference phase or target keypoints for SuperMimic, register it before loading:

```ts
import { registerObservationTerm } from './sim/observations';
registerObservationTerm('motion_phase', (ctx) => [Math.sin(phase), Math.cos(phase)]);
```

`ctx` gives you `model`, `data`, the policy config, joint addresses, `lastAction`, `command` and sensor addresses. Mirror the same term in `tools/model-prep/verify_policy.py`, then check the policy there before debugging it in the browser.

### Checklist when a policy falls over

- **Joint order:** `joint_names` must match the order the network was trained with.
- **Gains and armature:** the robot model comes from mjlab's asset zoo (G1) and from `unitree_rl_mjlab` (Go2). If you trained on a different MJCF, rebuild it with `tools/model-prep/robots.py`.
- **Sim settings:** timestep 0.005, `implicitfast`, pyramidal cone, 10 iterations and 20 line-search iterations, matching mjlab. These are set in each scene's `<option>` tag. Decimation is `control_dt / timestep`, computed when the scene loads.
- **Run the Python reference** (`verify_policy.py`). If the policy walks there but not in the browser, the browser code has a bug. If it falls in both, the problem is the policy or its config.

## Add a scene

Each scene lives in `public/sim/scenes/<id>/`:

```
scene.xml      MJCF world; must contain <include file="robot.xml"/>
scene.json     manifest (below)
regions.json   named places for navigation (optional but recommended)
props/         decorative glTF files (optional)
```

The included scenes are generated by `tools/model-prep/scenes.py`, which is a good template. It shows the conventions used:

- Collision uses plain boxes, planes and a heightfield.
- Furniture glTFs are visual only, each with an invisible box collider. Colliders go in geom group 1 with an alpha-0 material.
- Geoms named `*_wall` / `*_rail` fade out when they block the camera.
- Geoms prefixed `f2_` (the cutaway prefix) hide while the robot is downstairs.
- Material names drive the renderer's look: `wood*`, `tile*`, `carpet*`, `concrete*`, `stone*`, `wall*`, `grass*`, `glass*`, `metal*`, `glow*`.

`scene.json`:

```json
{
  "id": "park",
  "mjcf": "scene.xml",
  "assets": [],
  "regions": "regions.json",
  "spawn": { "go2": { "pos": [0, 0, 0], "yaw": 0 }, "g1": { "pos": [0, 0, 0], "yaw": 0 } },
  "camera": { "distance": 3.4, "height": 1.6 },
  "cutaway": { "prefix": "f2_", "floor": "f2", "showAboveZ": 2.5 },
  "props": [{ "url": "props/chair.gltf", "pos": [1, 2, 0], "yaw": 1.57, "scale": 0.75, "floor": "ground" }]
}
```

- `assets`: extra files (meshes, textures) that `scene.xml` references; they are loaded into MuJoCo's virtual file system.
- `spawn.z`: ignored. The robot is placed on the ground found by a downward ray.
- `cutaway`: only for multi-floor scenes.

Then register the scene in `src/config/catalog.ts` (`SCENES`, and in each robot's `scenes` list).

### Regions and waypoints (`regions.json`)

```json
{
  "format": "robot-playground/regions@1",
  "scene": "house", "frame": "world", "units": "meters",
  "floors": [{ "id": "ground", "label": "Ground floor", "z": 0 }, { "id": "f2", "label": "Upper floor", "z": 3.0 }],
  "regions": [{
    "id": "kitchen", "label": "Kitchen", "floor": "ground",
    "polygon": [[x, y], ...],
    "waypoint": { "x": 3.2, "y": -2.0, "z": 0, "yaw": 1.57 },
    "tags": ["room"]
  }],
  "connections": [{ "from": "corridor", "to": "kitchen", "type": "door", "point": [2.0, -0.75], "traversable": true }]
}
```

- `polygon`: a 2D outline in world x/y. `LocalizationService.getCurrentRegion()` uses point-in-polygon, restricted to the current floor.
- `waypoint`: where `go_to(region)` should end up.
- `connections`: a graph a planner can search. `traversable: false` marks edges the current policy can't handle, such as the stairs. Connection `type` values are `door`, `open` and `stairs`.

Region outlines and labels show in the map camera (press C twice).

## Rebuild the robot models

The robot models are already committed in `public/sim/robots/`. Rebuild them only to change robot models or gains.

```bash
cd tools/model-prep && uv sync
git clone https://github.com/mujocolab/mjlab.git              src/mjlab              # used: 447b0ed
git clone https://github.com/unitreerobotics/unitree_rl_mjlab.git src/unitree_rl_mjlab   # used: 9a8e131
uv run python robots.py --src src --out ../../public/sim/robots
```

`robots.py` does the following:
- copies mjlab's actuator gains and armature, and its collision rules;
- adds the IMU sensors and a home keyframe;
- simplifies the meshes (G1: 393k → 138k triangles);
- writes `robot.xml` plus the STL files.

`scenes.py` regenerates the scenes (`house.py`, `park.py`, shared helpers in `scene_lib.py`). The house furniture comes from Poly Haven: `fetch_polyhaven.py` downloads and shrinks the models first.

```bash
uv run python scenes.py --only house   # or --only park; no flag rebuilds both
```

Material names and the decor schema are specified in [docs/SCENE_CONTRACT.md](docs/SCENE_CONTRACT.md). To look at a scene headlessly, run `node tools/scene-shot.mjs <url> <outPrefix> [views]` (views: `map`, `follow`, `cam:X,Y,Z:TX,TY,TZ`, `tp:X,Y,BASE_Z,YAW`, `walk:MS`). It renders with SwiftShader (CPU), so the sim runs in slow motion there: judge walking in a real browser.

`go2_policy_config.py` writes the Go2 policy JSON by hand. That checkpoint has no mjlab metadata, so the values come from its `deploy.yaml`.

## Project layout

```
src/sim/       MuJoCo loading, RobotController, observation builder, ONNX policy, SimRuntime (frame loop)
src/render/    three.js scene built from the compiled MjModel, cameras, materials
src/nav/       2D scans, occupancy grid, SLAM, particle filter, saved maps, regions,
               LocalizationService (robot estimate + debug truth), NavigationService (stub)
src/agent/     Claude agent: body (sensing, look, motion), rooms from the SLAM map, tool loop, proxy transport
src/input/     keyboard, gamepad, joystick
src/ui/        React UI
public/sim/    robots, policies, scenes, robot-built maps (static assets)
tools/         nav-eval.js, map-drive.js, estimator-eval.js (browser eval/operator scripts)
tools/model-prep/  Python (uv) scripts that generate everything in public/sim/
docs/ARCHITECTURE.md   layers and interfaces
ATTRIBUTION.md         third-party assets and licenses
NOTES.md               decisions, known issues, next steps
```
