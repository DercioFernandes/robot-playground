/**
 * LocalizationService: where is the robot, and which named region is it in?
 *
 * v1 ships a ground-truth implementation that reads the simulator state. A later
 * phase can swap in an estimator (odometry + scan matching, VIO, AprilTags...) that
 * only sees simulated sensors; consumers keep the same interface.
 */
import type { RobotController } from '../sim/RobotController';
import type { BasePose } from '../sim/types';
import { floorAt, regionAt, type Floor, type Region, type RegionsDoc } from './regions';

export interface LocalizationEstimate {
  pose: BasePose;
  /** 1-sigma position uncertainty in meters (0 for ground truth). */
  positionStdDev: number;
  source: 'ground_truth' | 'estimator';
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
