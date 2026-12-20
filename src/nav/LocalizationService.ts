/**
 * LocalizationService: where is the robot, and which named region is it in?
 *
 * EstimatedLocalization is what navigation and the agent use: the robot's own
 * belief (LiDAR localization on its saved map, or odometry when it has no map).
 * GroundTruthLocalization reads the simulator and is for scoring and debug
 * overlays only.
 */
import type { MujocoRobotController, RobotController } from '../sim/RobotController';
import type { BasePose } from '../sim/types';
import type { RobotPerception } from './perception';
import { floorAt, regionAt, type Floor, type Region, type RegionsDoc } from './regions';

export interface LocalizationEstimate {
  pose: BasePose;
  /** 1-sigma position uncertainty in meters (0 for ground truth). */
  positionStdDev: number;
  source: 'ground_truth' | 'estimator' | 'odometry';
  timestamp: number;
}

export interface LocalizationService {
  getPose(): LocalizationEstimate;
  getCurrentRegion(): Region | null;
  getCurrentFloor(): Floor | null;
}

export class GroundTruthLocalization implements LocalizationService {
  constructor(
    private readonly robot: () => RobotController | null,
    private readonly regions: () => RegionsDoc | null,
  ) {}

  getPose(): LocalizationEstimate {
    const r = this.robot();
    if (!r) throw new Error('No robot loaded');
    return { pose: r.getBasePose(), positionStdDev: 0, source: 'ground_truth', timestamp: r.getState().simTime };
  }

  getCurrentRegion(): Region | null {
    const doc = this.regions();
    const r = this.robot();
    if (!doc || !r) return null;
    const [x, y, z] = r.getBasePose().position;
    return regionAt(doc, x, y, z);
  }

  getCurrentFloor(): Floor | null {
    const doc = this.regions();
    const r = this.robot();
    if (!doc || !r) return null;
    return floorAt(doc, r.getBasePose().position[2]);
  }
}

/** The robot's own belief: LiDAR localization (or SLAM) when available, else odometry. */
export class EstimatedLocalization implements LocalizationService {
  constructor(
    private readonly perception: () => RobotPerception | null,
    private readonly robot: () => MujocoRobotController | null,
    private readonly regions: () => RegionsDoc | null,
  ) {}

  private estimate(): { x: number; y: number; z: number; yaw: number; std: number; source: LocalizationEstimate['source'] } | null {
    const p = this.perception();
    const r = this.robot();
    const odom = r?.sensors?.odom;
    if (!odom) return null;
    const est = p?.pose();
    if (p && est) return { x: est.x, y: est.y, z: odom.z, yaw: est.theta, std: p.uncertainty() ?? 0.05, source: 'estimator' };
    return { x: odom.x, y: odom.y, z: odom.z, yaw: odom.yaw, std: Math.max(0.05, 0.03 * (r?.sensors?.odomDistance ?? 0)), source: 'odometry' };
  }

  getPose(): LocalizationEstimate {
    const r = this.robot();
    const e = this.estimate();
    if (!r || !e) throw new Error('No robot loaded');
    const pose: BasePose = { position: [e.x, e.y, e.z], quaternion: [Math.cos(e.yaw / 2), 0, 0, Math.sin(e.yaw / 2)], yaw: e.yaw };
    return { pose, positionStdDev: e.std, source: e.source, timestamp: r.getState().simTime };
  }

  getCurrentFloor(): Floor | null {
    const doc = this.regions();
    const p = this.perception();
    if (!doc) return null;
    if (p?.floor) return doc.floors.find((f) => f.id === p.floor) ?? null;
    const e = this.estimate();
    return e ? floorAt(doc, e.z) : null;
  }

  getCurrentRegion(): Region | null {
    const doc = this.regions();
    const e = this.estimate();
    const floor = this.getCurrentFloor();
    if (!doc || !e || !floor) return null;
    return regionAt(doc, e.x, e.y, floor.z + 0.5);
  }
}
