/**
 * RobotPerception: the onboard LiDAR pipeline. LiDAR returns go to 2D scans,
 * then either into SLAM (building a map) or into the particle filter
 * (localizing on a saved map). Inputs are the robot's sensors and its own
 * estimates only; nothing here reads the simulator's true state.
 */
import type { Lidar } from '../sim/lidar';
import type { SensorSuite } from '../sim/sensors';
import { ScanProjector, type LidarMount, type Pose2D, type Scan2D, type ScanBand } from './scan2d';
import { ScanMatchSlam, compose } from './slam';

export type PerceptionMode = 'off' | 'mapping';

export class RobotPerception {
  readonly projector: ScanProjector;
  mode: PerceptionMode = 'off';
  slam: ScanMatchSlam | null = null;
  /** Latest 2D scan (robot frame). */
  lastScan: Scan2D | null = null;
  /** Wall-clock ms spent in the last sweep's processing. */
  lastMs = 0;
  private listeners = new Set<() => void>();

  constructor(
    private readonly sensors: SensorSuite,
    private readonly lidar: Lidar,
    mount: LidarMount,
    band: ScanBand,
  ) {
    this.projector = new ScanProjector(sensors, mount, band);
    lidar.onPoints = (p, n) => this.projector.addPoints(p, n);
    lidar.onSweep = (s) => this.onSweep(s.stamp);
  }

  dispose(): void {
    this.lidar.onPoints = undefined;
    this.lidar.onSweep = undefined;
    this.listeners.clear();
  }

  subscribe(fn: () => void): () => void {
    this.listeners.add(fn);
    return () => this.listeners.delete(fn);
  }

  /** Odometry pose as a Pose2D. */
  odomPose(): Pose2D {
    const o = this.sensors.odom;
    return { x: o.x, y: o.y, theta: o.yaw };
  }

  /** Start a new map, anchored at the operator's initial pose (= odometry start). */
  startMapping(size = 48): void {
    const p = this.odomPose();
    this.slam = new ScanMatchSlam(p, size);
    this.slam.anchor(p, p);
    this.mode = 'mapping';
    this.projector.reset();
  }

  stop(): void {
    this.mode = 'off';
  }

  /**
   * The robot was put down somewhere by the operator, who sets its pose (the
   * odometry has just been re-initialised to it). Keep the map, re-anchor.
   */
  onOperatorPose(): void {
    this.projector.reset();
    if (this.slam) {
      const p = this.odomPose();
      this.slam.anchor(p, p);
    }
  }

  /**
   * Map-frame pose estimate now, or null when not mapping or localizing: the last
   * LiDAR correction (map <- odometry) applied to the current odometry, so it
   * moves smoothly between sweeps.
   */
  pose(): Pose2D | null {
    if (this.mode === 'mapping' && this.slam) return compose(this.slam.mapFromOdom, this.odomPose());
    return null;
  }

  private onSweep(stamp: number): void {
    const t0 = performance.now();
    const scan = this.projector.endSweep(stamp);
    this.lastScan = scan;
    if (this.mode === 'mapping' && this.slam) this.slam.process(scan);
    this.lastMs = performance.now() - t0;
    for (const fn of this.listeners) fn();
  }
}
