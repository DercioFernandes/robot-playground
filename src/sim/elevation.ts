/**
 * Robot-centric 2.5D elevation map from the robot's own depth camera.
 *
 * The G1's head D435 (simulated in src/sim/lidar.ts) returns points in its own
 * frame. Each batch is placed in the odometry frame with the mount pose from
 * encoder kinematics and the odometry pose (attitude filter + leg/IMU velocity
 * estimate), exactly as the 2D scan projector does. Nothing here reads the
 * simulator's true state.
 *
 * Cells (5 cm) live in a scrolling ring buffer, so the map remembers what it saw:
 * the ground under and behind the feet is hidden from the head camera and only
 * known from earlier frames, as on the real robot (elevation_mapping-style).
 *
 * Fusion per cell, aimed at stair treads seen at a grazing angle:
 *  - a return well above the cell (> 4 cm) replaces it: in a 2.5D map the top
 *    surface wins (riser hits fall just below the tread edge);
 *  - returns well below it only replace it after several in a row (a stale
 *    cell after odometry drift, or a noise spike);
 *  - otherwise a running mean, capped so the cell keeps adapting to drift.
 *
 * ground(x, y) is relative to the height scanner (torso) in the odometry frame,
 * for FootholdRuntime.
 */
import type { Lidar } from './lidar';
import type { ScannerFrame, TerrainHeights } from './foothold';
import type { SensorSuite } from './sensors';

export interface DepthMount {
  body: number;
  pos: [number, number, number];
  pitch: number;
}

const N = 256; // cells per side: 12.8 m at 5 cm
const RES = 0.05;
const STEP_UP = 0.04;
const LOW_VOTES = 4;
const MAX_N = 20;

export class ElevationMap implements TerrainHeights {
  readonly kind = 'sensor';
  private readonly z = new Float32Array(N * N);
  private readonly n = new Uint8Array(N * N);
  private readonly low = new Uint8Array(N * N);
  private readonly key = new Int32Array(N * N).fill(-1);
  // scanner pose in the odometry frame (set by begin())
  private px = 0;
  private py = 0;
  private pz = 0;
  private c = 1;
  private s = 0;
  /** Points fused since the last reset (diagnostics). */
  fused = 0;
  private readonly prevOnPoints: Lidar['onPoints'];

  constructor(
    private readonly sensors: SensorSuite,
    private readonly frame: ScannerFrame,
    private readonly depth: Lidar,
    private readonly mount: DepthMount,
  ) {
    // Share the depth stream with the obstacle layer (perception.attachDepth).
    this.prevOnPoints = depth.onPoints;
    depth.onPoints = (p, k) => {
      this.prevOnPoints?.(p, k);
      this.addPoints(p, k);
    };
  }

  dispose(): void {
    this.depth.onPoints = this.prevOnPoints;
  }

  reset(): void {
    this.key.fill(-1);
    this.n.fill(0);
    this.low.fill(0);
    this.fused = 0;
  }

  private static cellKey(ix: number, iy: number): number {
    // global cell id; the ring index is (ix mod N, iy mod N)
    return ((ix + 32768) & 0xffff) * 65536 + ((iy + 32768) & 0xffff);
  }

  private static ring(ix: number, iy: number): number {
    return (((iy % N) + N) % N) * N + (((ix % N) + N) % N);
  }

  /** A batch of depth returns in the sensor frame, just measured. */
  addPoints(pts: Float32Array, count: number): void {
    const s = this.sensors;
    if (-s.gravity[2] < 0.85) return; // tipped over or being carried: don't trust the pose
    const { R: M, t } = s.mountInImu(this.mount.body, this.mount.pos, this.mount.pitch);
    const A = s.imuToOdomRotation();
    const ox = s.odom.x, oy = s.odom.y, oz = s.odom.z;
    for (let i = 0; i < count; i++) {
      const px = pts[i * 3], py = pts[i * 3 + 1], pz = pts[i * 3 + 2];
      const ix = M[0] * px + M[1] * py + M[2] * pz + t[0];
      const iy = M[3] * px + M[4] * py + M[5] * pz + t[1];
      const iz = M[6] * px + M[7] * py + M[8] * pz + t[2];
      const wz = A[6] * ix + A[7] * iy + A[8] * iz;
      if (wz > 0.6) continue; // well above the pelvis: walls and furniture tops, not footholds
      const X = ox + A[0] * ix + A[1] * iy + A[2] * iz;
      const Y = oy + A[3] * ix + A[4] * iy + A[5] * iz;
      this.fuse(Math.floor(X / RES), Math.floor(Y / RES), oz + wz);
    }
  }

  private fuse(ix: number, iy: number, z: number): void {
    const r = ElevationMap.ring(ix, iy);
    const k = ElevationMap.cellKey(ix, iy);
    this.fused++;
    if (this.key[r] !== k || this.n[r] === 0) {
      this.key[r] = k;
      this.z[r] = z;
      this.n[r] = 1;
      this.low[r] = 0;
      return;
    }
    const cz = this.z[r];
    if (z > cz + STEP_UP) {
      this.z[r] = z;
      this.n[r] = 1;
      this.low[r] = 0;
    } else if (z < cz - STEP_UP) {
      if (++this.low[r] >= LOW_VOTES) {
        this.z[r] = z;
        this.n[r] = 1;
        this.low[r] = 0;
      }
    } else {
      const n = Math.min(this.n[r] + 1, MAX_N);
      this.n[r] = n;
      this.z[r] = cz + (z - cz) / n;
      if (this.low[r] > 0) this.low[r]--;
    }
  }

  /** Height of a cell in the odometry frame, or NaN if never seen. */
  cellZ(ix: number, iy: number): number {
    const r = ElevationMap.ring(ix, iy);
    return this.key[r] === ElevationMap.cellKey(ix, iy) && this.n[r] > 0 ? this.z[r] : NaN;
  }

  begin(): void {
    const s = this.sensors, f = this.frame;
    const A = s.imuToOdomRotation();
    const t = f.t, R = f.R;
    this.px = s.odom.x + A[0] * t[0] + A[1] * t[1] + A[2] * t[2];
    this.py = s.odom.y + A[3] * t[0] + A[4] * t[1] + A[5] * t[2];
    this.pz = s.odom.z + A[6] * t[0] + A[7] * t[1] + A[8] * t[2];
    // scanner x axis in the odometry frame -> yaw
    const cx = A[0] * R[0] + A[1] * R[3] + A[2] * R[6];
    const cy = A[3] * R[0] + A[4] * R[3] + A[5] * R[6];
    const yaw = Math.atan2(cy, cx);
    this.c = Math.cos(yaw);
    this.s = Math.sin(yaw);
  }

  /** Scanner pose in the odometry frame from the last begin() (x, y, z, yaw). */
  scannerPose(): { x: number; y: number; z: number; yaw: number } {
    return { x: this.px, y: this.py, z: this.pz, yaw: Math.atan2(this.s, this.c) };
  }

  ground(x: number, y: number): number {
    const wx = this.px + this.c * x - this.s * y, wy = this.py + this.s * x + this.c * y;
    const ix = Math.floor(wx / RES), iy = Math.floor(wy / RES);
    let z = this.cellZ(ix, iy);
    if (Number.isNaN(z)) {
      // small holes (sparse returns): mean of the known 8-neighbours
      let sum = 0, cnt = 0;
      for (let dy = -1; dy <= 1; dy++)
        for (let dx = -1; dx <= 1; dx++) {
          const v = this.cellZ(ix + dx, iy + dy);
          if (!Number.isNaN(v)) {
            sum += v;
            cnt++;
          }
        }
      if (cnt < 3) return NaN;
      z = sum / cnt;
    }
    return z - this.pz;
  }
}
