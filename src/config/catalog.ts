/**
 * What the site offers: robots, scenes and which policy each robot runs.
 * Add a robot or scene here after building its files with tools/model-prep.
 */
import type { RobotId } from '../sim/types';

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
  },
};

export const SCENES: Record<string, SceneEntry> = {
  flat: { id: 'flat', name: 'Test floor', description: 'Flat ground plane', background: 0x0d1117, mapExtent: 8 },
  house: { id: 'house', name: 'Two-floor house', description: 'Kitchen, living room, office, bedroom, stairs', background: 0x0d1117, mapExtent: 9 },
  park: { id: 'park', name: 'Park terrain', description: 'Hills, slopes, steps and rubble', background: 0x9fb8cf, mapExtent: 16, mapFollow: true },
};
