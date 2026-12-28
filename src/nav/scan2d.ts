/**
 * LiDAR returns to a 2D scan for mapping and localization.
 *
 * Every batch of returns is placed in the odometry frame the moment it arrives,
 * using the robot's own estimates only:
 *  - the LiDAR mount in the IMU frame from encoder forward kinematics (the G1's
 *    torso, which carries the LiDAR, moves relative to the pelvis IMU);
 *  - roll/pitch from the attitude filter and heading/position from odometry,
 *    so a sweep taken while turning is de-skewed the way LIO pipelines do it;
 *  - the floor height from the stance feet (leg kinematics along gravity).
 *
 * Returns whose height above the floor is inside a band become the 2D scan
 * (floor and ceiling hits are dropped). On rolling terrain the band's lower edge
 * rises with distance (`slopeDeg`) so gentle slopes are not mapped as walls.
 * At the end of a sweep the points are expressed in the robot frame at the
 * sweep-end odometry pose and thinned to one point per `voxel` cell.
 */
import type { SensorSuite } from '../sim/sensors';
import type { V3 } from '../sim/estimation';

export interface Pose2D {
  x: number;
  y: number;
  theta: number;
}

export interface Scan2D {
  /** Points in the robot frame at `odom` (x forward, y left), interleaved. */
  xy: Float32Array;
  count: number;
  /** Odometry pose of the robot (IMU) at the end of the sweep. */
  odom: Pose2D;
  stamp: number;
}

export interface ScanBand {
  /** Keep returns from this height above the floor (m)... */
  min: number;
  /** ...up to this height (m). */
  max: number;
  /** Lower edge rises by tan(slopeDeg) per metre of distance: absorbs tilt-estimate error indoors, slopes outdoors. */
  slopeDeg: number;
  /** ...by at most this much (m): beyond it, rising ground counts as an obstacle (and as a landmark). */
  slopeCap: number;
  /** Ignore returns closer than this in the plane (m). */
  minRange: number;
  /** Thinning cell size (m). */
  voxel: number;
  /**
   * Cliff detection (navigation only): returns this far (m) below the floor
   * are kept as obstacles, so open stairwells and drops block the costmap.
   * Leave unset for scans used by SLAM / localization.
   */
  cliff?: number;
}

export const INDOOR_BAND: ScanBand = { min: 0.12, max: 1.8, slopeDeg: 1.5, slopeCap: 0.25, minRange: 0.25, voxel: 0.04 };
/** Depth camera, near field: lower cut just above floor noise, for chair rungs and low tables. */
export const DEPTH_BAND: ScanBand = { min: 0.08, max: 1.8, slopeDeg: 1.5, slopeCap: 0.25, minRange: 0.2, voxel: 0.04, cliff: 0.12 };
export const OUTDOOR_BAND: ScanBand = { min: 0.15, max: 1.8, slopeDeg: 8, slopeCap: 0.4, minRange: 0.25, voxel: 0.05 };

export interface LidarMount {
  body: number;
  pos: V3;
  pitch: number;
}

export class ScanProjector {
  private buf = new Float32Array(2 * 8192);
  private n = 0;
  private sweeps = 0;
  private readonly tanSlope: number;

  /**
   * `accumulate`: sweeps merged into one scan. A sparse sensor (the Go2's L1
   * keeps only ~100 in-band points per sweep, all in front) gives the matcher
   * too little to pin the pose along a corridor; merging a few sweeps, each
   * point already placed by odometry when it was measured, fills it in.
   */
  constructor(
    private readonly sensors: SensorSuite,
    private readonly mount: LidarMount,
    readonly band: ScanBand = INDOOR_BAND,
    readonly accumulate = 1,
  ) {
    this.tanSlope = Math.tan((band.slopeDeg * Math.PI) / 180);
  }

  reset(): void {
    this.n = 0;
    this.sweeps = 0;
  }

  /** A batch of returns in the sensor frame, just measured. */
  addPoints(pts: Float32Array, count: number): void {
    const s = this.sensors;
    const { R: M, t } = s.mountInImu(this.mount.body, this.mount.pos, this.mount.pitch);
    const A = s.imuToOdomRotation();
    const floor = s.floorBelowImu();
    const ox = s.odom.x, oy = s.odom.y;
    const b = this.band;
    for (let i = 0; i < count; i++) {
      const px = pts[i * 3], py = pts[i * 3 + 1], pz = pts[i * 3 + 2];
      // sensor -> IMU
      const ix = M[0] * px + M[1] * py + M[2] * pz + t[0];
      const iy = M[3] * px + M[4] * py + M[5] * pz + t[1];
      const iz = M[6] * px + M[7] * py + M[8] * pz + t[2];
      // IMU -> odometry frame (relative to the IMU position)
      const wx = A[0] * ix + A[1] * iy + A[2] * iz;
      const wy = A[3] * ix + A[4] * iy + A[5] * iz;
      const wz = A[6] * ix + A[7] * iy + A[8] * iz;
      const d = Math.hypot(wx, wy);
      if (d < b.minRange) continue;
      const h = wz - floor;
      const cliff = b.cliff !== undefined && h < -b.cliff;
      if (!cliff && (h < b.min + Math.min(this.tanSlope * d, b.slopeCap) || h > b.max)) continue;
      if (this.n * 2 + 2 > this.buf.length) this.grow();
      this.buf[this.n * 2] = ox + wx;
      this.buf[this.n * 2 + 1] = oy + wy;
      this.n++;
    }
  }

  private grow(): void {
    const nb = new Float32Array(this.buf.length * 2);
    nb.set(this.buf);
    this.buf = nb;
  }

  /**
   * Close the sweep: points in the robot frame at the current odometry pose.
   * Returns null while sweeps are still being accumulated.
   */
  endSweep(stamp: number): Scan2D | null {
    if (++this.sweeps < this.accumulate) return null;
    this.sweeps = 0;
    const o = this.sensors.odom;
    const c = Math.cos(o.yaw), s = Math.sin(o.yaw);
    const seen = new Set<number>();
    const out = new Float32Array(this.n * 2);
    let m = 0;
    const v = this.band.voxel;
    for (let i = 0; i < this.n; i++) {
      const dx = this.buf[i * 2] - o.x, dy = this.buf[i * 2 + 1] - o.y;
      const x = c * dx + s * dy, y = -s * dx + c * dy;
      const key = (Math.round(x / v) + 4096) * 8192 + (Math.round(y / v) + 4096);
      if (seen.has(key)) continue;
      seen.add(key);
      out[m * 2] = x;
      out[m * 2 + 1] = y;
      m++;
    }
    this.n = 0;
    return { xy: out.subarray(0, m * 2), count: m, odom: { x: o.x, y: o.y, theta: o.yaw }, stamp };
  }
}
