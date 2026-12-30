/**
 * What the site offers: robots, scenes and which policy each robot runs.
 * Add a robot or scene here after building its files with tools/model-prep.
 */
import type { RobotId } from '../sim/types';
import type { EstimatorConfig } from '../sim/estimation';
import type { LidarSpec } from '../sim/lidar';
import type { NavParams } from '../nav/NavigationService';

/**
 * The stair geometry a policy handles in one direction (m). A flight outside it is
 * refused before the robot sets foot on it (navigation and the agent alike): shallower
 * treads or taller risers than this were not trained on or failed when measured.
 */
export interface StairLimits {
  /** Shallowest tread (run) it handles. */
  minRun: number;
  /** Tallest riser it handles. */
  maxRise: number;
}

/**
 * A locomotion policy that climbs and descends stair flights like the scenes' (about
 * 0.2 m risers). Classical navigation and the agent use stairs only with these, walk
 * the flight at these forward speeds (m/s), and only flights inside `limits` for the
 * direction. Measured in NOTES.md ("Per-flight stair limits").
 */
export interface StairSkill {
  up: number;
  down: number;
  /** Smallest command it responds to (m/s, rad/s), for lining up at the flight; default 0.1. */
  minCmd?: number;
  limits: { up: StairLimits; down: StairLimits };
}

export interface PolicyEntry {
  onnx: string;
  config: string;
  label: string;
  /** Stair-capable policy (absent: flat ground only, stairs are not planned through). */
  stairs?: StairSkill;
  /**
   * Smallest forward command (m/s) that makes it walk; below it the policy marks time
   * in place. Slow approaches (the agent's walk_to, lining up at a flight) never
   * command less. Default 0.25.
   */
  minVx?: number;
}

export interface RobotEntry {
  id: RobotId;
  name: string;
  tagline: string;
  /** Policy files under public/sim/policies/. */
  policy: PolicyEntry;
  /** Other policies for this robot, picked with `?policy=<key>` (see applyPolicyOverride). */
  policyAlternatives?: Record<string, PolicyEntry>;
  /** Default max speeds for the UI speed slider (m/s and rad/s at 100%). */
  maxSpeed: { vx: number; vy: number; wz: number };
  scenes: string[];
  defaultScene: string;
  /** Onboard camera for the "Robot eye" view, mounted on a body (frame: x forward, z up). */
  eye: EyeMount;
  /** Base velocity estimator inputs (IMU site + foot sites); replaces the sim-only velocimeter. */
  estimator: EstimatorConfig;
  lidar: LidarSpec;
  /**
   * Near-field depth camera for obstacle avoidance (navigation costmap only,
   * not localization). Simulated as a ray-cast sensor over its field of view.
   */
  depth?: LidarSpec;
  /**
   * Sensor-read to motor-command latency (ms), rounded to 5 ms physics steps.
   * 5 ms = a 500 Hz low-level loop plus ~1 ms inference (assumed). Measured
   * tolerance: G1 walks at up to 30 ms; the Go2 policy starts wandering at 10 ms.
   */
  latencyMs: number;
  /** Classical navigation: footprint, speeds and follower tuning. */
  nav: NavParams;
}

export interface EyeMount {
  /** Shown over the feed. */
  label: string;
  body: string;
  /** Offset from the body origin in the body frame (m). */
  pos: [number, number, number];
  /** Downward tilt (rad), positive = nose down (URDF rpy pitch). */
  pitch: number;
  /** Horizontal field of view (deg). */
  hfov: number;
  /** Image width / height. The feed is letterboxed to this, like a real camera. */
  aspect: number;
}

export interface SceneEntry {
  id: string;
  name: string;
  description: string;
  background: number;
  /** Half-width (m) of the top-down map view, fitted to the narrower screen side. */
  mapExtent: number;
  /** Map view follows the robot instead of showing the whole scene (scenes larger than the map). */
  mapFollow?: boolean;
  /** Outdoor terrain: the 2D scan's ground filter allows slopes. */
  outdoor?: boolean;
}

/**
 * G1 locomotion policies. `?policy=<key>` in the page URL picks one (read here, at
 * load, so no UI is needed); without it the G1 runs G1_DEFAULT_POLICY.
 *  - fpm (default): "Watch Your Step" perceptive policy (ETH, MIT): a foothold
 *    prediction model picks where each foot lands next and the policy reads the
 *    terrain there from an elevation map built from the head depth camera. Climbs
 *    stairs. It keeps stepping when pushed against a wall, so manual driving goes
 *    through the collision guard (src/sim/guard.ts); see NOTES.md "Wall guard".
 *  - flat: mjlab flat-ground velocity policy (blind), `?policy=flat`.
 */
export const G1_POLICIES: Record<string, PolicyEntry> = {
  fpm: {
    onnx: 'sim/policies/g1/fpm_g1.onnx',
    config: 'sim/policies/g1/fpm_g1.json',
    label: 'Watch Your Step FPM (perceptive)',
    // Trained on 0.25-0.30 m treads. Up: 0.23 m beach treads climb anyway (9/10 nav,
    // 8/10 stair test); down they fall (1/10 nav, 4/10 stair test), so down keeps the
    // training range. Risers measured up to 0.207 m.
    stairs: { up: 0.5, down: 0.4, minCmd: 0.2, limits: { up: { minRun: 0.25, maxRise: 0.21 }, down: { minRun: 0.25, maxRise: 0.21 } } },
    // Forward dead band, house, 4 s per command: 0.15 and 0.2 m/s move 4-6 cm, 0.25 moves
    // 0.23-0.39 m, 0.3 moves 0.65-0.71 m.
    minVx: 0.3,
  },
  flat: {
    onnx: 'sim/policies/g1/mjlab_velocity_flat.onnx',
    config: 'sim/policies/g1/mjlab_velocity_flat.json',
    label: 'mjlab velocity (flat)',
  },
};
export const G1_DEFAULT_POLICY = 'fpm';

/**
 * G1 estimator options. The FPM gait (heel strike, toe-off, stairs) needs stance
 * from foot loads estimated from motor torques, centre-of-pressure leg odometry
 * and a calmer attitude filter (NOTES.md "FPM policy", phase 1c). The mjlab flat
 * policy keeps the previous options: with foot loads its side-step slowed from
 * 0.17 to 0.10 m/s at a 0.3 command, so the new options are tied to FPM.
 */
function g1Estimator(): EstimatorConfig {
  const base: EstimatorConfig = { imuSite: 'imu_in_pelvis', feet: ['left_foot', 'right_foot'], stanceSigma: 0.01, consistencySigma: 0.2, robustGain: true };
  if (g1Policy() !== G1_POLICIES.fpm) return base;
  // flightAcc: no leg odometry while the trunk is unloading toward free fall (specific
  // force along up < 8 m/s^2): the stair-descent flight and lift-off phases, where the
  // torque-based foot load lags (NOTES.md "FPM descent, part 2").
  return { ...base, attitudeKp: 0.3, attitudeAccComp: true, contactFromTorque: true, flightAcc: 8 };
}

function g1Policy(): PolicyEntry {
  const key = typeof location === 'undefined' ? null : new URLSearchParams(location.search).get('policy');
  return G1_POLICIES[key ?? ''] ?? G1_POLICIES[G1_DEFAULT_POLICY];
}

export const ROBOTS: Record<string, RobotEntry> = {
  g1: {
    id: 'g1',
    name: 'Unitree G1',
    tagline: 'Humanoid · 29 DoF',
    policy: g1Policy(),
    maxSpeed: { vx: 1.0, vy: 0.5, wz: 1.0 },
    scenes: ['house', 'tokyo_apartment', 'hotel_room', 'conbini', 'factory', 'city_park', 'beach_villa', 'flat'],
    defaultScene: 'house',
    // Head RealSense D435: unitree_ros g1_29dof.urdf, d435_joint on torso_link,
    // xyz (0.0576235, 0.01753, 0.41987), rpy (0, 0.8307767, 0). RGB 69 x 42 deg, 16:9.
    eye: { label: 'Head camera · RealSense D435 RGB', body: 'torso_link', pos: [0.0576235, 0.01753, 0.41987], pitch: 0.8307767, hfov: 69, aspect: 16 / 9 },
    // consistencySigma: the lowest foot is not always the stance foot (heel-strike
    // roll-over at speed, lifting off a lower stair step). FPM adds foot loads from
    // motor torques and a calmer attitude filter: see g1Estimator().
    estimator: g1Estimator(),
    latencyMs: 5,
    // The head MID-360 sees -7 to +52 deg, so from 1.2 m up it misses anything
    // lower than ~1 m nearby (tables, chairs). The head D435 (same mount as the
    // eye camera, pitched 47.6 deg down) covers that, as on the real robot.
    depth: {
      label: 'Head depth · RealSense D435',
      body: 'torso_link',
      pos: [0.0576235, 0.01753, 0.41987],
      pitch: 0.8307767,
      vfov: [-29, 29],
      hfov: [-43.5, 43.5],
      pointsPerSecond: 12000,
      rate: 15,
      range: [0.3, 3],
      rangeNoise: 0.015,
      dropout: 0.03,
      note: 'Intel spec: 87 x 58 deg depth FOV, 0.3-3 m useful range, ~2% error at 2 m. Simulated at 12k pts/s (the real camera gives ~9M).',
    },
    // Unitree spec: 1320 x 450 x 200 mm standing, so a 0.23 m radius (half the width).
    // Speeds are kept below the policy's limits for tight indoor turns.
    nav: { radius: 0.23, inflation: 0.75, obstacleRange: 3, obstacleTtl: 20, maxSpeed: 0.6, maxTurn: 0.8, accel: 0.5, lookahead: 0.7, goalTolerance: 0.2 },
    // Livox MID-360: unitree_ros g1_29dof.urdf mid360_joint on torso_link,
    // xyz (0.0002835, 0.00003, 0.40618), rpy (0, 0.0401426, 0).
    lidar: {
      label: 'Head LiDAR · Livox MID-360',
      body: 'torso_link',
      pos: [0.0002835, 0.00003, 0.40618],
      pitch: 0.0401426,
      vfov: [-7, 52],
      pointsPerSecond: 50000,
      rate: 10,
      range: [0.1, 40],
      rangeNoise: 0.02,
      dropout: 0.01,
      note: 'Livox spec: 360° × 59° (−7° to 52°), 200k pts/s, 10 Hz, 0.1–40 m. Simulated at 50k pts/s to fit the browser budget.',
    },
  },
  go2: {
    id: 'go2',
    name: 'Unitree Go2',
    tagline: 'Quadruped · 12 DoF',
    // Blind stair-capable MoE-CTS (go2_rl_gym, MIT), Isaac Lab + MuJoCo-Warp retrain.
    // Tracks flat-ground commands better than the old flat policy and climbs 0.20 m
    // stairs (not every time); see NOTES.md "Go2 stair policy". Others: ?policy=flat | moects_gym
    policy: {
      onnx: 'sim/policies/go2/go2_rl_lab_moe_cts_mixed.onnx',
      config: 'sim/policies/go2/go2_rl_lab_moe_cts_mixed.json',
      label: 'MoE-CTS blind rough-terrain',
      // House flight: 9/10 up at 0.3 m/s (3/10 at 0.5, the tread nosing), 10/10 down.
      // Trained on 0.05-0.257 m risers; measured 5/5 on 0.23 m risers (dev course) and on
      // 0.23 m treads (beach villa, 4/5 up and 5/5 down with navigation).
      stairs: { up: 0.3, down: 0.4, limits: { up: { minRun: 0.23, maxRise: 0.23 }, down: { minRun: 0.23, maxRise: 0.23 } } },
    },
    policyAlternatives: {
      // The previous default: unitree_rl_mjlab flat velocity policy.
      flat: {
        onnx: 'sim/policies/go2/unitree_rl_mjlab_velocity_flat.onnx',
        config: 'sim/policies/go2/unitree_rl_mjlab_velocity_flat.json',
        label: 'unitree_rl_mjlab velocity (flat)',
      },
      // Same method, the earlier Isaac Gym checkpoint (weaker on 0.20 m stairs).
      moects_gym: {
        onnx: 'sim/policies/go2/go2_rl_gym_moe_cts.onnx',
        config: 'sim/policies/go2/go2_rl_gym_moe_cts.json',
        label: 'MoE-CTS blind rough-terrain (gym)',
        // Measured on 0.25-0.27 m treads only (risers to 0.23 m); never run on shallower treads.
        stairs: { up: 0.3, down: 0.4, limits: { up: { minRun: 0.25, maxRise: 0.23 }, down: { minRun: 0.25, maxRise: 0.23 } } },
      },
    },
    maxSpeed: { vx: 1.2, vy: 0.6, wz: 1.0 },
    scenes: ['house', 'tokyo_apartment', 'hotel_room', 'conbini', 'factory', 'city_park', 'beach_villa', 'park', 'flat'],
    defaultScene: 'park',
    // Front camera: unitree_ros go2_description.urdf, front_camera_joint on base,
    // xyz (0.32715, -0.00003, 0.04297), rpy 0. Lens FOV is not in the URDF: 90 deg
    // horizontal, 16:9 is an assumption.
    eye: { label: 'Front camera', body: 'base_link', pos: [0.32715, -0.00003, 0.04297], pitch: 0, hfov: 90, aspect: 16 / 9 },
    // consistencySigma: on stairs the lowest foot is often the one lifting off the lower
    // step, so stance by height alone read the climb as a third of its height and half its
    // length. Gating feet that disagree with the IMU fixes the odometry there (NOTES.md
    // "Multi-floor navigation"). No Go2 policy observes the velocity estimate.
    estimator: { imuSite: 'imu', feet: ['FL', 'FR', 'RL', 'RR'], footRadius: 0.022, consistencySigma: 0.2, robustGain: true },
    latencyMs: 5,
    // Body 0.70 x 0.31 m; the radius covers the width plus margin (it turns in place to fit doors).
    nav: { radius: 0.25, inflation: 0.7, obstacleRange: 3, obstacleTtl: 20, maxSpeed: 0.8, maxTurn: 1.0, accel: 1.0, lookahead: 0.7, goalTolerance: 0.2 },
    // Unitree 4D LiDAR L1 under the chin: go2_description.urdf radar_joint on base,
    // xyz (0.28945, 0, -0.046825), rpy (0, 2.8782, 0) (mounted flipped).
    lidar: {
      label: 'Head LiDAR · Unitree L1',
      body: 'base_link',
      pos: [0.28945, 0, -0.046825],
      pitch: 2.8782,
      vfov: [0, 90],
      pointsPerSecond: 21600,
      rate: 11,
      range: [0.05, 30],
      rangeNoise: 0.02,
      dropout: 0.02,
      note: 'Unitree spec: 360° × 90°, 21,600 pts/s, 0.05–30 m. Simulated at the full rate.',
      // Tilted dome: only the front half sees walls inside the scan band, ~100 points a sweep.
      scanAccumulate: 3,
    },
  },
};

export const SCENES: Record<string, SceneEntry> = {
  flat: { id: 'flat', name: 'Test floor', description: 'Flat ground plane', background: 0x0d1117, mapExtent: 8 },
  house: { id: 'house', name: 'Two-storey family house', description: 'Open kitchen and dining, living room, study, master suite, two bedrooms, garden', background: 0x0d1117, mapExtent: 8.5 },
  park: { id: 'park', name: 'Terrain course', description: 'Hills, slopes, steps and rubble', background: 0x9fb8cf, mapExtent: 16, mapFollow: true, outdoor: true },
  // scenes-v2 (each builder owns its line: name/description/mapExtent/outdoor may be tuned)
  tokyo_apartment: { id: 'tokyo_apartment', name: 'Tokyo high-rise apartment', description: 'Genkan, LDK, washitsu, bedroom, balcony with a night view of Tokyo', background: 0x0b0e1c, mapExtent: 8 },
  hotel_room: { id: 'hotel_room', name: 'City hotel room', description: 'Upscale king room high above a Tokyo scramble crossing at dusk: entry, marble bathroom, bed, desk and lounge, plus the corridor', background: 0x141a33, mapExtent: 6.0 },
  factory: { id: 'factory', name: 'Factory floor', description: 'Assembly line, robot cells, racking, loading bay', background: 0x0d1117, mapExtent: 18, mapFollow: true },
  city_park: { id: 'city_park', name: 'City park', description: 'Walled corner park: fountain plaza, pond, cafe kiosk, playground, dog area, mound', background: 0x9fb8cf, mapExtent: 27, outdoor: true },
  conbini: { id: 'conbini', name: 'Japanese convenience store', description: 'Shelves, drink coolers, register, hot snacks, magazine rack', background: 0x0d1117, mapExtent: 7 },
  beach_villa: { id: 'beach_villa', name: 'Beach villa (fireworks night)', description: 'Two-storey Japanese seaside house on a sandy cove during a summer festival: tatami rooms, kitchen, ofuro bath, futon bedrooms, balcony, beach, yatai stalls and shrine, fireworks over the bay', background: 0x0a1330, mapExtent: 14, mapFollow: true },
};

/**
 * `?policy=<key>` swaps every robot that lists `<key>` in policyAlternatives to that
 * policy for this page load (e.g. `?robot=go2&policy=moects`). Read here, outside the UI,
 * so tests and demos can pick a policy without a picker.
 */
function applyPolicyOverride(): void {
  if (typeof location === 'undefined') return;
  const key = new URLSearchParams(location.search).get('policy');
  if (!key) return;
  for (const r of Object.values(ROBOTS)) {
    const alt = r.policyAlternatives?.[key];
    if (alt) r.policy = alt;
  }
}
applyPolicyOverride();

/** Smallest forward command that makes the active policy walk (m/s). */
export function minForward(robotId: string | undefined): number {
  return (robotId && ROBOTS[robotId]?.policy.minVx) || 0.25;
}

/** The active policy of this robot climbs stairs (null: it doesn't), for navigation. */
export function stairSkill(robotId: string | undefined): StairSkill | null {
  return (robotId && ROBOTS[robotId]?.policy.stairs) || null;
}
