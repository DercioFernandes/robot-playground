# Architecture

Everything runs in one browser tab. There is no server, so every layer below is TypeScript in `src/`.

```
┌──────────────────────────────────────────────────────────────┐
│ UI (React)            src/ui, src/App.tsx, src/input         │
│  keyboard · gamepad · joystick · telemetry · agent chat      │
└───────────────┬──────────────────────────────┬───────────────┘
                │ chat (phase 2)               │ manual drive
┌───────────────▼──────────────┐               │
│ AgentBridge                  │ src/agent     │
│  LLM tool calls → services   │ (stub)        │
└───────────────┬──────────────┘               │
┌───────────────▼──────────────┐ ┌─────────────▼──────────────┐
│ NavigationService  (stub)    │ │ LocalizationService        │
│  goToRegion · followPath     │ │  getPose · getCurrentRegion│
│  stop · getStatus            │ │  (ground truth for now)    │
└───────────────┬──────────────┘ └─────────────┬──────────────┘
                │ setVelocityCommand            │ getBasePose
┌───────────────▼───────────────────────────────▼──────────────┐
│ RobotController            src/sim/RobotController.ts        │
│  setVelocityCommand · reset · getBasePose · getState         │
│  loadPolicy(onnxUrl, config)                                 │
└───────────────┬──────────────────────────────────────────────┘
                │ obs (ObservationBuilder) → action → PD targets
┌───────────────▼──────────────┐
│ Policy (ONNX Runtime Web)    │ src/sim/policy.ts, observations.ts
│  50 Hz, wasm, single thread  │
└───────────────┬──────────────┘
┌───────────────▼──────────────┐       ┌───────────────────────┐
│ MuJoCo 4.2 (WASM)            │──────▶│ SceneRenderer (three) │
│  200 Hz, SimRuntime loop     │ poses │ src/render            │
└──────────────────────────────┘       └───────────────────────┘
```

**Rule:** each layer talks only to the layer below it, through the interface named in the box. The agent never sets joint targets, and navigation never touches MuJoCo. A planner that drives `setVelocityCommand` works for both robots and any future policy.

## Frame loop (`src/sim/SimRuntime.ts`)

Each `requestAnimationFrame`:

1. Add the elapsed wall time to a physics budget, capped at 50 ms so a background tab doesn't cause a catch-up spiral.
2. While the budget allows, step the physics. Each 5 ms step:
   - **Every `decimation` steps** (control_dt / timestep = 4), call `autopilot(simTime, dt)` if set (Classical navigation), then run `controller.controlStep()`:
     - build the observation from `SensorSuite` readings only;
     - run ONNX;
     - queue `default + scale·action` as motor targets.

     Inference is awaited, but ORT wasm runs synchronously, so it takes about 0.2 ms.
   - Apply the mouse spring force through `xfrc_applied`.
   - `controller.physicsTick()` delivers queued targets whose latency has passed (per robot, default 1 step = 5 ms).
   - `mj_step`.
   - `controller.sensorStep()` takes one IMU sample. It runs the noise models, the attitude filter, encoder forward kinematics, the velocity estimator and odometry.
   - Every 20 ms of sim time the LiDAR fires the rays due (`mj_multiRay`, 128-ray chunks). Each batch goes to `RobotPerception`, which places it in the odometry frame at once (de-skew). At the end of a sweep, the 2D scan updates SLAM or the particle filter, and the costmap. The G1 head depth camera fires the same way at 15 Hz and feeds only the costmap.
3. Copy the LiDAR display buffer to the point cloud. `timeScale` (default 1) lets operator mapping walks run faster than real time.
4. Copy body poses into the three.js scene, update the camera, the cutaway and the occluder fade, then render. The eye view draws the onboard camera letterboxed to its real aspect.
5. Every 0.5 s, publish telemetry: sim Hz, policy Hz, inference ms, real-time factor.

## Sensors (`src/sim/sensors.ts`, `estimation.ts`, `lidar.ts`)

The rule: **no ground truth in the robot's loop.**

The policy, and later navigation, see only:
- noisy, biased IMU samples;
- a Mahony attitude estimate (yaw drifts, because there is no magnetometer);
- quantized encoder readings;
- a leg-odometry + IMU velocity estimate. Foot positions come from forward kinematics of the *encoder readings* on a scratch `MjData`.
- LiDAR sweeps in the sensor frame;
- odometry that starts from an operator-given pose.

Exact state is still read in three places only:
- `setSensorMode('truth')`, for comparison runs;
- the error readouts (`odomError`, the telemetry "true" column);
- rendering.

Mount poses come from unitree_ros URDFs. Noise levels and their sources are in NOTES.md.

## Perception (`src/nav/perception.ts` and friends)

```
LiDAR batch (sensor frame)
  -> ScanProjector: mount in IMU frame (encoder FK) -> attitude -> odometry frame; height band above the foot-derived floor
  -> end of sweep: Scan2D in the robot frame at the sweep-end odometry pose
  -> mode 'mapping':    ScanMatchSlam (odometry prediction + correlative match, log-odds grid)
     mode 'localizing': ParticleFilter on the saved map (odometry motion model, likelihood field, low-variance resampling)
  -> map <- odometry correction; pose() = correction (+) current odometry
```

The floor comes from the operator's pose: odometry is re-initialised to it, and its height picks the floor. `SimRuntime.reset()` and `teleport()` count as operator poses. A self-recovery after a fall does not reset odometry. `EstimatedLocalization` exposes the belief through `LocalizationService`.

A watchdog in the UI lowers render quality twice (pixel ratio, shadows) if the real-time factor stays below 0.85, or rendering stays below 24 fps. If that isn't enough, it shows the "slow motion" warning.

## Interfaces

### RobotController (`src/sim/RobotController.ts`)

```ts
interface RobotController {
  readonly robotId: RobotId;
  setVelocityCommand(vx: number, vy: number, yawRate: number, headingError?: number): void; // base frame, m/s and rad/s; rad still to turn
  getVelocityCommand(): VelocityCommand;
  reset(pose?: { position?: [number, number, number]; yaw?: number }): void;
  getBasePose(): BasePose;   // position, quaternion (w,x,y,z), yaw
  getState(): RobotState;    // pose, base-frame lin/ang velocity, command, joint names/q/qd, fallen, simTime
  loadPolicy(onnxUrl: string, config: PolicyConfig | string): Promise<void>;
  getPolicyConfig(): PolicyConfig | null;
  getCommandRanges(): { vx: [number, number]; vy: [number, number]; wz: [number, number] };
}
```

Commands are clamped to the policy's trained ranges.

### LocalizationService (`src/nav/LocalizationService.ts`)

```ts
interface LocalizationService {
  getPose(): LocalizationEstimate;      // { pose, positionStdDev, source: 'estimator' | 'odometry' | 'ground_truth', timestamp }
  getCurrentRegion(): Region | null;    // point-in-polygon on the current floor
  getCurrentFloor(): Floor | null;
}
```

`EstimatedLocalization` is the one navigation and the agent get: the particle-filter pose on the saved map (or the SLAM pose while mapping), else odometry. `GroundTruthLocalization` reads the MuJoCo pose, for the telemetry panel only.

### NavigationService (`src/nav/NavigationService.ts`)

`ClassicalNavigator` is the Classical mode. It reads only perception output (pose estimate, saved map, live scans, IMU uprightness) and writes only `setVelocityCommand`.

```ts
type NavState = 'idle' | 'following' | 'turning' | 'blocked' | 'recovering'
              | 'waiting' | 'arrived' | 'failed' | 'unavailable';
class ClassicalNavigator {
  regionOptions(): RegionOption[];          // reachable / reason for the picker
  goToRegion(id: string): NavStatus;
  goToPoint(x: number, y: number): NavStatus;
  cancel(msg?: string): void;
  reset(): void;
  tick(simTime: number, dt: number): void;  // installed as SimRuntime.autopilot
  readonly events: string[];                // debug log
}
```

Pieces:

- **`RoomGraph`** (`planner.ts`): BFS over `regions.json` connections on the current floor. Refuses `traversable: false` edges (stairs) and rooms not on the loaded map.
- **`Costmap`** (`costmap.ts`): static layer from the saved map (unknown = lethal), one `LiveLayer` per sensor source (0 = LiDAR, 1 = depth camera or the Go2's L1 near-field projector). A layer marks a cell after 2 consecutive hits, ignores hits within 2 cells of a static wall, clears only its own marks along free rays and expires marks after 20 s. A chamfer distance transform gives lethal (inside the robot radius) and a quadratic cost out to `inflation`.
- **`planPath`** (`planner.ts`): 8-connected A\* with cost weighting and no corner cutting, start and goal snapped to the nearest free cell, greedy line-of-sight pruning, resampled at 0.1 m. About 0.6 ms on the house.
- **Follower** (`NavigationService.ts`): pure pursuit with speed- and clearance-scaled lookahead, cross-track side-step, turn-in-place, acceleration limits, a scan-based collision guard, replanning with hysteresis, a stall watchdog with back-up recovery, a goal deadline and a final turn to the room's heading.

**`SimRuntime.autopilot(simTime, dt)`** is called before each `controlStep`, so the follower runs at the policy rate in sim time, unaffected by frame rate or `timeScale`.

**Perception gating:** when the IMU says the robot is not upright, AMCL, SLAM, the costmap and the depth projector skip that sweep, so a fall doesn't write a tilted scan into the map or the pose.

The Agent mode is separate: it will drive through the robot interface only, not through this planner.

### Agent mode (`src/agent/`)

```
AgentConsole (captions, mission log) -> AgentBrain (tool-use loop) -> ProxyTransport -> proxy/ Worker (key, model) -> Claude
                                   |
                                   v
                     RobotAgentBridge.execute(tool) -> AgentRobot (sensing + motion primitives)
```

The agent is a separate way of navigating. It never calls the classical planner and never reads simulator truth.

- **`AgentRobot`** reads only the robot's belief: `perception.pose()` on its saved map, `lastScan` / `lastDepthScan`, `upright()`, plus the labelled floor plan from `regions.json`. Its motion primitives run at the policy rate through `SimRuntime.autopilot`, alongside the classical navigator (only one is active at a time). `walk_to` turns toward the point and walks to it, stopping if an obstacle stays within reach for 1.5 s (3rd-closest return in a corridor 0.8×radius wide; not checked while turning in place) or after 6 s with no progress. Motions pass `headingError`, so SONIC steers by heading here too, and they stop early by `controller.stoppingDistance`. A completed, blocked or stuck motion reports its pose only once the robot stands still.
- **`AgentBrain`** runs a manual tool-use loop (up to 24 steps per message). It sends assistant content back unchanged, trims history at user-turn boundaries to stay under the proxy limits (40 messages, 64 KB), and shortens older tool results inside one long task. Stop, manual driving, reset, teleport and mode changes cancel it. A cancelled tool call still gets a `tool_result`.
- The proxy decides the model (`claude-haiku-5-5`) and `max_tokens`. The browser only knows the Worker URL (`VITE_AGENT_PROXY_URL`).

| Tool | Input | Does |
|---|---|---|
| `observe` | none | Pose estimate, uncertainty, room, floor, upright, nearest obstacle in 12 sectors |
| `list_rooms` | none | Rooms and doorways segmented from the robot's own SLAM map (`roomMap.ts`): room id, label, tags, open spot, area; doorway point, clear width, `fits_robot`, approach points. No door states |
| `look` | none | One RGB frame from the onboard camera (512 px JPEG, bearing ticks drawn along the bottom) plus the nearest LiDAR / depth return per 10° across the field of view |
| `walk_to` | `{ x, y }` | Straight-line walk to a map point (at most 8 m) |
| `approach` | `{ bearing_deg, distance_m }` | Face a bearing seen in the image and walk up to that far, stopping in front of the first obstacle (`stopped_in_front`) |
| `walk` | `{ distance_m }` | Walk straight ahead (-1 to 4 m) |
| `turn` | `{ degrees }` | Turn in place (-180 to 180) |
| `perform` | `{ move }` | A recorded dance or gesture. Offered only with the G1 and SONIC on; refuses with `no_space` if LiDAR / depth see something closer than the move needs |
| `stop` | none | Stand still |

Rooms come from the map, not the scene: `public/sim/scenes/<scene>/labels.json` holds one operator name pin per room (point + name + tags). `RoomMap` runs a marker-controlled watershed on the free-space distance transform of the saved SLAM map, seeded at the pins, so floods meet at doorways; doorways are where two rooms' cells touch. A door shut during mapping is wall; one shut since is only found by sensors or the camera.

The camera frame is rendered at the start of a frame into a corner of the canvas with every debug overlay hidden (LiDAR cloud, odometry marker, region lines, faded walls, cut-away ceiling), copied out, then painted over by the normal frame (`SceneRenderer.captureEye`).

History and thinking: Claude Haiku 5.5's thinking blocks are bound to the exact conversation before them. The client keeps history append-only until it must trim (old camera frames beyond 6, old turns past the size cap); the proxy sends `thinking.block_binding.prefix_mismatch_behavior: "drop_block"` (beta `thinking-binding-controls-2026-08-01`) so a trim drops the stale thinking blocks instead of failing with a 400.

## Data files

| File | Format id | Read by |
|---|---|---|
| `public/sim/policies/<robot>/<name>.json` | `robot-playground/policy@1` | `RobotController.loadPolicy`, `ObservationBuilder` |
| `public/sim/scenes/<id>/scene.json` | (manifest) | `loadSceneModel`, `SceneRenderer` |
| `public/sim/scenes/<id>/regions.json` | `robot-playground/regions@1` | Localization, Navigation, map labels, teleport |
| `public/sim/robots/<id>/manifest.json` | (mesh list) | `loadSceneModel` (virtual file system) |

Both formats are described in detail in the README.

## Scene loading

`loadSceneModel` fetches these files into a MuJoCo `MjVFS` and compiles them with `MjModel.from_xml_string`:
- `scene.xml`, which includes `robot.xml`;
- `robot.xml`;
- the robot meshes;
- the scene assets.

`SceneRenderer` builds three.js meshes from the **compiled** model, so what you see is the geometry MuJoCo collides with:
- primitives;
- meshes, from `mesh_vert` / `mesh_face`;
- heightfields, from `hfield_data`.

Decorative glTF props come on top of that. Collider-only geoms (group 1, alpha 0) are not drawn.

The second robot and scene are fetched only when selected. The ORT and MuJoCo wasm files are loaded once and cached.

## Why the official MuJoCo bindings, not mjswan

mjswan (v0.14) is a good fit for showing a fixed set of policies, but its public engine API doesn't expose what this project needs:
- **Missing state access:** no access to `qpos`, `qvel` or body poses, needed for localization and teleport.
- **No state writes:** needed for reset at an arbitrary pose.
- **No inference timing:** needed for telemetry.
- **No custom observation terms:** needed for SuperMimic.
- **Heavy build:** needs Python, mjlab and torch at build time, Node ≥ 24.19, and a forked MuJoCo.

The official `@mujoco/mujoco` bindings expose the full `mjModel`/`mjData`, and the mjlab observation pipeline takes about 150 lines to reproduce (`observations.ts`). `tools/model-prep/verify_policy.py` checks it against the same pipeline in Python.

## GEAR-SONIC mode (`src/sim/sonic/`, G1 only, opt-in)

SONIC tracks a reference motion instead of a velocity. A planner turns the velocity command into that motion, so keyboard, navigation and agent still only call `setVelocityCommand`.

```
velocity command -> SonicCommander -> planner.worker (774 MB ONNX, 30 Hz qpos plan)
                                          | resample to 50 Hz, cross-fade over 8 frames
                                          v
sensors ----------> SonicTracker: encoder (50 MB) -> 64-value token -> decoder (41 MB) -> joint targets
```

- **`core.ts`**: the maths, ported from NVIDIA's C++ deployment. No browser imports, so `tools/sonic-eval.mjs` runs the same code headless.
- **`SonicPilot.ts`**: loads the models, runs encoder + decoder on the main thread at 50 Hz, and exchanges plans with the worker. The next plan starts as many ticks ahead of playback as recent plans took.
- **`moves.ts` + `MovePlayer.ts`**: recorded moves (Macarena, party dance, kick, squat, lunge, hops). A clip replaces the planner's motion as the tracker's reference: `enterClip` turns it to the robot's heading and eases in over 0.8 s, and the planner takes over again just before it ends. Clips are NVIDIA's example references, fetched from its GitHub repository on first play. Driving, walking, reset or switching SONIC off ends a move.
- **`models.ts`**: downloads from Hugging Face (pinned commit) and stores in the Cache API. `VITE_SONIC_MODELS` overrides the base URL.
- **`RobotController.setSonic`**: swaps in SONIC's motor gains, torque limits and armature, and restores the policy's own when switched off.
- **Replanning**: starts, stops and abrupt changes within 0.1 s; gradual changes every 0.5 s (about one step); otherwise once a second while moving.
- **Steering**: the classical navigator also passes `headingError` to `setVelocityCommand`, and SONIC walks toward that fixed direction. Closing a yaw-rate loop around the planner's ~1 s reaction time made the robot weave by about 45 degrees. Velocity policies ignore the argument.
- **Command shaping** (`SonicCommander.shape`): 0.3 s filter, 0.25 m/s minimum walk, small side corrections become steering. Stops bypass the filter.

Measured on a Ryzen 5 7640HS, Chrome: encoder + decoder about 4 ms per step, planner about 0.2 s single-threaded (0.09 s with 4 threads, which needs cross-origin isolation), about 3 GB peak memory. WebGPU was slower for both.

## Gaussian splats (options, not implemented)

To make the house photoreal, you could replace the visuals with a Gaussian splat and keep the box colliders for physics:

- **[Spark](https://github.com/sparkjsdev/spark)** (`@sparkjsdev/spark`, MIT) is the preferred option. It is three.js-native, so splats mix with the robot meshes in one scene and sort correctly with depth, and it handles `.ply`, `.spz` and `.splat`.
- Alternatives: `@mkkellogg/gaussian-splats-3d` (MIT, three.js) or a custom WebGPU renderer.
- **Content:** capture your own space with a phone (Polycam, Luma or Scaniverse, then export `.ply` or `.spz`) to avoid licensing problems. Then align it to the MJCF frame and hand-fit box colliders, or generate them from a mesh extracted from the splat.
- **Cost:** 20–100 MB per scene, and heavy GPU sorting on mobile. Offer it as an "HD" toggle with the current primitive scene as the fallback.
