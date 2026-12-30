/**
 * RobotPerception: the onboard LiDAR pipeline. LiDAR returns go to 2D scans,
 * then either into SLAM (building a map) or into the particle filter
 * (localizing on a saved map). Inputs are the robot's sensors and its own
 * estimates only; nothing here reads the simulator's true state.
 *
 * Which floor the robot is on comes from the operator: when they put the robot
 * down they give its pose (odometry is re-initialised to it), and its height
 * picks the floor. That mirrors setting the initial pose and map on a real
 * robot.
 */
import type { Lidar } from '../sim/lidar';
import type { SensorSuite } from '../sim/sensors';
import { ParticleFilter } from './amcl';
import type { OccupancyGrid } from './grid';
import { loadMap, type SavedMap } from './mapStore';
import { DEPTH_BAND, ScanProjector, type LidarMount, type Pose2D, type Scan2D, type ScanBand } from './scan2d';
import { ScanMatchSlam, compose } from './slam';

export type PerceptionMode = 'off' | 'mapping' | 'localizing';

export interface PerceptionContext {
  scene: string;
  robot: string;
  floors: { id: string; z: number }[];
}

export class RobotPerception {
  readonly projector: ScanProjector;
  mode: PerceptionMode = 'off';
  slam: ScanMatchSlam | null = null;
  amcl: ParticleFilter | null = null;
  /** Saved map in use while localizing. */
  saved: SavedMap | null = null;
  /** Floor the robot was put on (operator), or null without floor info. */
  floor: string | null = null;
  /** Latest 2D scan (robot frame). */
  lastScan: Scan2D | null = null;
  /** Latest depth-camera obstacle scan (robot frame), for the costmap only. */
  lastDepthScan: Scan2D | null = null;
  private depthLidar: Lidar | null = null;
  private depthProjector: ScanProjector | null = null;
  /** Wall-clock ms spent in the last sweep's processing. */
  lastMs = 0;
  /** Why there is no localization (shown in the UI), or null. */
  note: string | null = null;
  private ctx: PerceptionContext | null = null;
  private token = 0;
  /**
   * Localization held (stair flight): sweeps don't update the particle filter, so
   * map <- odometry stays as it was and the pose dead-reckons on odometry.
   */
  held = false;
  private listeners = new Set<() => void>();

  constructor(
    private readonly sensors: SensorSuite,
    private readonly lidar: Lidar,
    mount: LidarMount,
    band: ScanBand,
    accumulate = 1,
  ) {
    this.projector = new ScanProjector(sensors, mount, band, accumulate);
    lidar.onPoints = (p, n) => this.projector.addPoints(p, n);
    lidar.onSweep = (s) => this.onSweep(s.stamp);
  }

  /**
   * Without a depth camera, the main LiDAR also feeds a near-field obstacle
   * scan (with cliff detection) for navigation. Used for the Go2, whose L1
   * looks down at the ground around it.
   */
  useLidarForObstacles(mount: LidarMount): void {
    const proj = new ScanProjector(this.sensors, mount, DEPTH_BAND);
    this.depthProjector = proj;
    const main = this.lidar.onPoints;
    this.lidar.onPoints = (p, n) => {
      main?.(p, n);
      proj.addPoints(p, n);
    };
    const sweep = this.lidar.onSweep;
    this.lidar.onSweep = (s) => {
      sweep?.(s);
      this.lastDepthScan = this.upright() ? proj.endSweep(s.stamp) : (proj.reset(), null);
    };
  }

  /** The robot's own attitude estimate says it is upright (not fallen or being carried tilted). */
  upright(minCos = 0.85): boolean {
    return -this.sensors.gravity[2] > minCos; // 0.85: within ~32 deg of level
  }

  /** Add a near-field depth camera: its points feed obstacle avoidance, not localization. */
  attachDepth(depth: Lidar, mount: LidarMount): void {
    const proj = new ScanProjector(this.sensors, mount, DEPTH_BAND);
    this.depthLidar = depth;
    this.depthProjector = proj;
    depth.onPoints = (p, n) => proj.addPoints(p, n);
    depth.onSweep = (s) => {
      this.lastDepthScan = this.upright() ? proj.endSweep(s.stamp) : (proj.reset(), null);
    };
  }

  dispose(): void {
    this.token++;
    this.lidar.onPoints = undefined;
    this.lidar.onSweep = undefined;
    if (this.depthLidar) {
      this.depthLidar.onPoints = undefined;
      this.depthLidar.onSweep = undefined;
    }
    this.listeners.clear();
  }

  subscribe(fn: () => void): () => void {
    this.listeners.add(fn);
    return () => this.listeners.delete(fn);
  }

  private emit(): void {
    for (const fn of this.listeners) fn();
  }

  /** Odometry pose as a Pose2D. */
  odomPose(): Pose2D {
    const o = this.sensors.odom;
    return { x: o.x, y: o.y, theta: o.yaw };
  }

  /** Scene / robot / floors, then localize on the saved map if there is one. */
  setContext(ctx: PerceptionContext): void {
    this.ctx = ctx;
    void this.localizeOnSavedMap();
  }

  private floorFromOdometry(): string | null {
    const floors = this.ctx?.floors;
    if (!floors?.length) return null;
    const z = this.sensors.odom.z; // operator-given height of the IMU
    let best = floors[0];
    for (const f of floors) if (z >= f.z - 0.1 && f.z >= best.z) best = f;
    return best.id;
  }

  /** The saved map of a floor of the current scene for this robot (cached), or null. */
  floorMap(floor: string): Promise<SavedMap | null> {
    const ctx = this.ctx;
    return ctx ? loadMap(ctx.scene, ctx.robot, floor) : Promise.resolve(null);
  }

  /** Floors of the current scene (id, walking height). */
  get floors(): { id: string; z: number }[] {
    return this.ctx?.floors ?? [];
  }

  /** Hold / release localization updates (see `held`). */
  holdLocalization(on: boolean): void {
    this.held = on;
  }

  /**
   * The robot has walked to another floor (its own evidence: a completed stair flight
   * and the change in odometry height). Load that floor's saved map and restart the
   * particle filter around the predicted map pose. Resolves false if there is no map.
   */
  async switchFloor(floor: string, pose: Pose2D, sxy = 0.25, st = (6 * Math.PI) / 180): Promise<boolean> {
    const token = ++this.token;
    const ctx = this.ctx;
    if (!ctx) return false;
    const map = await loadMap(ctx.scene, ctx.robot, floor);
    if (token !== this.token) return false;
    if (!map) return false;
    this.floor = floor;
    this.saved = map;
    this.slam = null;
    this.amcl = new ParticleFilter(map.grid);
    this.amcl.init(pose, this.odomPose(), sxy, st);
    this.projector.reset();
    this.mode = 'localizing';
    this.held = false;
    this.note = null;
    this.emit();
    return true;
  }

  /** Load this floor's saved map and start the particle filter at the operator pose. */
  async localizeOnSavedMap(): Promise<void> {
    const token = ++this.token;
    this.held = false;
    this.floor = this.floorFromOdometry();
    const ctx = this.ctx;
    if (!ctx || !this.floor) return;
    const map = await loadMap(ctx.scene, ctx.robot, this.floor);
    if (token !== this.token) return;
    if (!map) {
      this.saved = null;
      this.amcl = null;
      this.mode = 'off';
      this.note = 'No saved map for this robot and floor: odometry only.';
      this.emit();
      return;
    }
    this.saved = map;
    this.slam = null;
    this.amcl = new ParticleFilter(map.grid);
    const p = this.odomPose();
    this.amcl.init(p, p);
    this.projector.reset();
    this.mode = 'localizing';
    this.note = null;
    this.emit();
  }

  /** Start a new map, anchored at the operator's initial pose (= odometry start). */
  startMapping(size = 48): void {
    this.token++;
    const p = this.odomPose();
    this.slam = new ScanMatchSlam(p, size);
    this.slam.anchor(p, p);
    this.amcl = null;
    this.saved = null;
    this.mode = 'mapping';
    this.note = null;
    this.projector.reset();
    this.emit();
  }

  stop(): void {
    this.token++;
    this.mode = 'off';
    this.emit();
  }

  /**
   * The robot was put down somewhere by the operator, who sets its pose (the
   * odometry has just been re-initialised to it).
   */
  onOperatorPose(): void {
    this.held = false;
    this.projector.reset();
    this.depthProjector?.reset();
    const p = this.odomPose();
    if (this.mode === 'mapping' && this.slam) {
      this.slam.anchor(p, p);
      return;
    }
    if (this.floorFromOdometry() !== this.floor || !this.amcl) void this.localizeOnSavedMap();
    else this.amcl.init(p, p);
  }

  /** The grid being shown: the live SLAM map or the saved map. */
  grid(): OccupancyGrid | null {
    return this.mode === 'mapping' ? (this.slam?.grid ?? null) : this.mode === 'localizing' ? (this.saved?.grid ?? null) : null;
  }

  /**
   * Map-frame pose estimate now, or null when not mapping or localizing: the last
   * LiDAR correction (map <- odometry) applied to the current odometry, so it
   * moves smoothly between sweeps.
   */
  pose(): Pose2D | null {
    if (this.mode === 'mapping' && this.slam) return compose(this.slam.mapFromOdom, this.odomPose());
    if (this.mode === 'localizing' && this.amcl) return compose(this.amcl.mapFromOdom, this.odomPose());
    return null;
  }

  /** 1-sigma position uncertainty (m), when localizing. */
  uncertainty(): number | null {
    return this.mode === 'localizing' && this.amcl ? this.amcl.spread.xy : null;
  }

  private onSweep(stamp: number): void {
    const t0 = performance.now();
    const scan = this.projector.endSweep(stamp);
    if (!scan) return;
    this.lastScan = scan;
    // A fallen robot's scans are tilted garbage: keep dead-reckoning, don't update the map or the particles.
    if (!this.upright()) {
      this.lastMs = performance.now() - t0;
      this.emit();
      return;
    }
    if (this.mode === 'mapping' && this.slam) this.slam.process(scan);
    else if (this.mode === 'localizing' && this.amcl && !this.held) this.amcl.process(scan);
    this.lastMs = performance.now() - t0;
    this.emit();
  }
}
