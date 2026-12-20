/**
 * What the site offers: robots, scenes and which policy each robot runs.
 * Add a robot or scene here after building its files with tools/model-prep.
 */
import type { RobotId } from '../sim/types';
import type { EstimatorConfig } from '../sim/estimation';

export interface RobotEntry {
  id: RobotId;
  name: string;
  tagline: string;
  /** Policy files under public/sim/policies/. */
  policy: { onnx: string; config: string; label: string };
  /** Default max speeds for the UI speed slider (m/s and rad/s at 100%). */
  maxSpeed: { vx: number; vy: number; wz: number };
  scenes: string[];
  defaultScene: string;
  /** Onboard camera for the "Robot eye" view, mounted on a body (frame: x forward, z up). */
  eye: EyeMount;
  /** Base velocity estimator inputs (IMU site + foot sites); replaces the sim-only velocimeter. */
  estimator: EstimatorConfig;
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
}

export const ROBOTS: Record<string, RobotEntry> = {
  g1: {
    id: 'g1',
    name: 'Unitree G1',
    tagline: 'Humanoid · 29 DoF',
    policy: {
      onnx: 'sim/policies/g1/mjlab_velocity_flat.onnx',
      config: 'sim/policies/g1/mjlab_velocity_flat.json',
      label: 'mjlab velocity (flat)',
    },
    maxSpeed: { vx: 1.0, vy: 0.5, wz: 1.0 },
    scenes: ['house', 'flat'],
    defaultScene: 'house',
    // Head RealSense D435: unitree_ros g1_29dof.urdf, d435_joint on torso_link,
    // xyz (0.0576235, 0.01753, 0.41987), rpy (0, 0.8307767, 0). RGB 69 x 42 deg, 16:9.
    eye: { label: 'Head camera · RealSense D435 RGB', body: 'torso_link', pos: [0.0576235, 0.01753, 0.41987], pitch: 0.8307767, hfov: 69, aspect: 16 / 9 },
    estimator: { imuSite: 'imu_in_pelvis', feet: ['left_foot', 'right_foot'] },
  },
  go2: {
    id: 'go2',
    name: 'Unitree Go2',
    tagline: 'Quadruped · 12 DoF',
    policy: {
      onnx: 'sim/policies/go2/unitree_rl_mjlab_velocity_flat.onnx',
      config: 'sim/policies/go2/unitree_rl_mjlab_velocity_flat.json',
      label: 'unitree_rl_mjlab velocity (flat)',
    },
    maxSpeed: { vx: 1.2, vy: 0.6, wz: 1.0 },
    scenes: ['park', 'house', 'flat'],
    defaultScene: 'park',
    // Front camera: unitree_ros go2_description.urdf, front_camera_joint on base,
    // xyz (0.32715, -0.00003, 0.04297), rpy 0. Lens FOV is not in the URDF: 90 deg
    // horizontal, 16:9 is an assumption.
    eye: { label: 'Front camera', body: 'base_link', pos: [0.32715, -0.00003, 0.04297], pitch: 0, hfov: 90, aspect: 16 / 9 },
    estimator: { imuSite: 'imu', feet: ['FL', 'FR', 'RL', 'RR'] },
  },
};

export const SCENES: Record<string, SceneEntry> = {
  flat: { id: 'flat', name: 'Test floor', description: 'Flat ground plane', background: 0x0d1117, mapExtent: 8 },
  house: { id: 'house', name: 'Two-floor house', description: 'Kitchen, living room, office, bedroom, stairs', background: 0x0d1117, mapExtent: 9 },
  park: { id: 'park', name: 'Park terrain', description: 'Hills, slopes, steps and rubble', background: 0x9fb8cf, mapExtent: 16, mapFollow: true },
};
