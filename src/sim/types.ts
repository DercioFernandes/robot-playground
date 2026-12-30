/**
 * Shared data contracts for the simulation layer.
 *
 * Everything here is plain data (JSON-serializable) so the future navigation /
 * agent layers can consume it without touching MuJoCo or ONNX objects.
 */

import type { FootholdConfig } from './foothold';

/** Robot ids that ship with the site. Add new ones in src/config/catalog.ts. */
export type RobotId = 'g1' | 'go2' | (string & {});

/** World-frame pose of the robot base (MuJoCo frame: z up, meters, radians). */
export interface BasePose {
  position: [number, number, number];
  /** Quaternion (w, x, y, z), MuJoCo convention. */
  quaternion: [number, number, number, number];
  /** Heading about +z in radians, derived from the quaternion. */
  yaw: number;
}

export interface VelocityCommand {
  /** Forward velocity in the base frame (m/s). */
  vx: number;
  /** Lateral velocity in the base frame (m/s), +y = left. */
  vy: number;
  /** Yaw rate (rad/s), + = counter-clockwise seen from above. */
  yawRate: number;
}

export interface RobotState {
  robot: RobotId;
  pose: BasePose;
  /** Base linear velocity in the base (heading) frame, m/s. */
  linearVelocityBase: [number, number, number];
  /** Base angular velocity in the base frame, rad/s. */
  angularVelocityBase: [number, number, number];
  command: VelocityCommand;
  jointNames: string[];
  jointPositions: number[];
  jointVelocities: number[];
  /** True when the base dropped or tilted past the fall threshold. */
  fallen: boolean;
  simTime: number;
  /**
   * What the robot itself believes, from its sensors (everything above is
   * simulator ground truth, for display and scoring only).
   */
  estimate?: {
    /** Velocity estimate (IMU frame), m/s. */
    linearVelocity: [number, number, number];
    /** Gyro reading, rad/s. */
    angularVelocity: [number, number, number];
    /** Odometry pose (world frame) and its error against ground truth. */
    odom: { x: number; y: number; yaw: number };
    odomError: { xy: number; yawDeg: number };
    odomDistance: number;
  };
}

/**
 * Policy sidecar, format "robot-playground/policy@1".
 * Produced by tools/model-prep/policy_config.py from mjlab ONNX metadata.
 */
export interface PolicyConfig {
  format: 'robot-playground/policy@1';
  robot: RobotId;
  onnx: string;
  input_name: string;
  output_name: string;
  obs_dim: number;
  action_dim: number;
  /** Policy period in seconds (mjlab: sim dt 0.005 x decimation 4 = 0.02). */
  control_dt: number;
  /** Policy joint order = action order = joint_pos/joint_vel term order. */
  joint_names: string[];
  default_joint_pos: number[];
  action_scale: number[];
  /** Position-actuator gains to apply at load (mjlab metadata), or null to keep the MJCF's. */
  stiffness: number[] | null;
  damping: number[] | null;
  observations: ObservationTermConfig[];
  /**
   * How a term's history buffer starts after a reset: 'repeat' (default, mjlab) fills it
   * with the first frame; 'zeros' starts it empty, as legged_gym / rsl_rl CTS policies do.
   */
  history_init?: 'repeat' | 'zeros';
  command: { name: string; ranges?: { vx: [number, number]; vy: [number, number]; wz: [number, number] } };
  source?: Record<string, unknown>;
  /** Perceptive policies: foothold prediction model + terrain patches (src/sim/foothold.ts). */
  foothold?: FootholdConfig;
}

export interface ObservationTermConfig {
  /** mjlab term name, e.g. base_ang_vel, projected_gravity, joint_pos, actions, command. */
  name: string;
  /** Scalar, or one factor per element (e.g. legged_gym command scale [2, 2, 0.25]). */
  scale: number | number[];
  /** mjlab history_length (0 = no history). Flattened oldest -> newest, per term. */
  history: number;
  clip: [number, number] | null;
}

export interface SimTelemetry {
  simFps: number;
  renderFps: number;
  /** Simulated seconds per wall second, 1 = real time. */
  realtimeFactor: number;
  inferenceMs: number;
  policyHz: number;
}
