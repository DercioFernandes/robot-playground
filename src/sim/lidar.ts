/**
 * Simulated LiDAR, cast against the MuJoCo scene with mj_multiRay.
 *
 * Each ray is fired at its own time as the sim advances, so a sweep taken while
 * the robot moves is motion-distorted, like a real spinning or rosette LiDAR.
 * Returns carry Gaussian range noise, random dropouts, a blind zone near the
 * sensor and a maximum range. The scan pattern is non-repetitive (an R2
 * low-discrepancy sequence over the field of view), so coverage fills in over
 * time like Livox / Unitree 4D LiDARs.
 *
 * Only scene geometry is hit (geom groups 0-1); real drivers also filter the
 * robot's own body out of the cloud.
 *
 * Points are reported in the sensor frame (what the robot gets). World-frame
 * copies exist only for drawing the cloud.
 */
import type { MjData, MjModel, Mujoco } from './mujoco';

export interface LidarSpec {
  label: string;
  /** Body the sensor is fixed to, and its mount (URDF origin). */
  body: string;
  pos: [number, number, number];
  /** Mount pitch (rad, URDF rpy). */
  pitch: number;
  /** Vertical field of view in the sensor frame (deg): [min, max] elevation. */
  vfov: [number, number];
  /** Horizontal field of view (deg, [min, max] azimuth, CCW from forward). Omit for 360 degrees. */
  hfov?: [number, number];
  /** Points per second simulated (may be decimated from the real sensor, see note). */
  pointsPerSecond: number;
  /** Sweep (frame) rate (Hz). */
  rate: number;
  range: [number, number];
  /** Range noise, std (m). */
  rangeNoise: number;
  /** Probability a ray returns nothing. */
  dropout: number;
  /** Shown in the UI: where the numbers come from. */
  note: string;
  /** Sweeps merged into one 2D scan for SLAM / localization (default 1). */
  scanAccumulate?: number;
}

export interface LidarScan {
  /** Sensor-frame points, xyz interleaved. */
  points: Float32Array;
  count: number;
  /** Sim time at the end of the sweep (s). */
  stamp: number;
}

/** Rays per mj_multiRay call (the bindings need output buffers of exactly this size). */
const CHUNK = 128;
const R2A = 0.7548776662466927;
const R2B = 0.5698402909980532;

function makeGaussian(seed: number): () => number {
  let s = seed >>> 0 || 1;
  const uni = () => {
    s ^= s << 13;
    s ^= s >>> 17;
    s ^= s << 5;
    return ((s >>> 0) + 0.5) / 4294967296;
  };
  return () => Math.sqrt(-2 * Math.log(uni())) * Math.cos(2 * Math.PI * uni());
}

export class Lidar {
  private readonly body: number;
  private n = 0;
  private owed = 0;
  private readonly randn = makeGaussian(777);
  private readonly uni = (() => {
    let s = 4242;
    return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
  })();
  /** Current sweep being filled (sensor frame). */
  private sweep: Float32Array;
  private sweepCount = 0;
  private sweepTime = 0;
  /** Last complete sweep. */
  latest: LidarScan | null = null;
  /** World-frame points for display: ring buffer of the last `decay` seconds. */
  readonly display: Float32Array;
  displayHead = 0;
  displayCount = 0;
  private readonly maxBatch: number;
  /** Called with each batch of returns (sensor frame, xyz interleaved), as they arrive. */
  onPoints?: (pts: Float32Array, count: number) => void;
  /** Called when a sweep completes. */
  onSweep?: (scan: LidarScan) => void;
  private readonly batch = new Float32Array(CHUNK * 3);
  private gid: { delete(): void; GetView(): Int32Array } | null = null;
  private dist: { delete(): void; GetView(): Float64Array } | null = null;
  private nrm: { delete(): void; GetView(): Float64Array } | null = null;

  constructor(
    private readonly mj: Mujoco,
    private readonly model: MjModel,
    private readonly data: MjData,
    readonly spec: LidarSpec,
    decay = 1.0,
  ) {
    this.body = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY.value, spec.body);
    if (this.body < 0) throw new Error(`LiDAR body "${spec.body}" not in model`);
    this.sweep = new Float32Array(Math.ceil((spec.pointsPerSecond / spec.rate) * 1.5) * 3);
    this.display = new Float32Array(Math.ceil(spec.pointsPerSecond * decay) * 3);
    this.maxBatch = Math.ceil((spec.pointsPerSecond * 0.06) / CHUNK);
    this.gid = new mj.IntBuffer(CHUNK) as never;
    this.dist = new mj.DoubleBuffer(CHUNK) as never;
    this.nrm = new mj.DoubleBuffer(CHUNK * 3) as never;
  }

  dispose(): void {
    this.gid?.delete();
    this.dist?.delete();
    this.nrm?.delete();
    this.gid = this.dist = this.nrm = null;
  }

  reset(): void {
    this.sweepCount = 0;
    this.sweepTime = 0;
    this.displayCount = 0;
    this.latest = null;
  }

  /** Advance by `dt` seconds of sim time: fire the rays due in that time. */
  update(dt: number, simTime: number): void {
    if (dt <= 0 || !this.dist) return;
    this.owed += this.spec.pointsPerSecond * dt;
    let chunks = 0;
    while (this.owed >= CHUNK && chunks < this.maxBatch) {
      this.fire();
      this.owed -= CHUNK;
      chunks++;
    }
    if (this.owed > CHUNK * this.maxBatch) this.owed = 0; // fell behind (tab hidden): drop
    this.sweepTime += dt;
    if (this.sweepTime >= 1 / this.spec.rate) {
      this.latest = { points: this.sweep.slice(0, this.sweepCount * 3), count: this.sweepCount, stamp: simTime };
      this.sweepCount = 0;
      this.sweepTime = 0;
      this.onSweep?.(this.latest);
    }
  }

  private fire(): void {
    const k = CHUNK;

    const s = this.spec;
    const xp = this.data.xpos as Float64Array;
    const xm = this.data.xmat as Float64Array;
    const b3 = this.body * 3, b9 = this.body * 9;
    const R = xm.subarray(b9, b9 + 9);
    const [px, py, pz] = s.pos;
    const origin: [number, number, number] = [
      xp[b3] + R[0] * px + R[1] * py + R[2] * pz,
      xp[b3 + 1] + R[3] * px + R[4] * py + R[5] * pz,
      xp[b3 + 2] + R[6] * px + R[7] * py + R[8] * pz,
    ];
    const cp = Math.cos(s.pitch), sp = Math.sin(s.pitch);
    const e0 = (s.vfov[0] * Math.PI) / 180, e1 = (s.vfov[1] * Math.PI) / 180;
    const a0 = s.hfov ? (s.hfov[0] * Math.PI) / 180 : 0, a1 = s.hfov ? (s.hfov[1] * Math.PI) / 180 : 2 * Math.PI;
    const local = new Float64Array(k * 3);
    const vec = new Array<number>(k * 3);
    for (let i = 0; i < k; i++, this.n++) {
      const az = a0 + (a1 - a0) * ((this.n * R2A) % 1);
      const el = e0 + (e1 - e0) * ((this.n * R2B) % 1);
      const lx = Math.cos(el) * Math.cos(az), ly = Math.cos(el) * Math.sin(az), lz = Math.sin(el);
      local[i * 3] = lx;
      local[i * 3 + 1] = ly;
      local[i * 3 + 2] = lz;
      // sensor -> body (pitch about y), then body -> world
      const bx = cp * lx + sp * lz, by = ly, bz = -sp * lx + cp * lz;
      vec[i * 3] = R[0] * bx + R[1] * by + R[2] * bz;
      vec[i * 3 + 1] = R[3] * bx + R[4] * by + R[5] * bz;
      vec[i * 3 + 2] = R[6] * bx + R[7] * by + R[8] * bz;
    }
    this.mj.mj_multiRay(this.model, this.data, origin, vec, [1, 1, 0, 0, 0, 0], true, -1, this.gid, this.dist, this.nrm, k, s.range[1]);
    const d = this.dist!.GetView();
    const cap = this.sweep.length / 3;
    let nb = 0;
    for (let i = 0; i < k; i++) {
      let r = d[i];
      if (r < 0 || r > s.range[1] || r < s.range[0] || this.uni() < s.dropout) continue;
      r += s.rangeNoise * this.randn();
      this.batch[nb * 3] = local[i * 3] * r;
      this.batch[nb * 3 + 1] = local[i * 3 + 1] * r;
      this.batch[nb * 3 + 2] = local[i * 3 + 2] * r;
      nb++;
      if (this.sweepCount < cap) {
        const o = this.sweepCount++ * 3;
        this.sweep[o] = local[i * 3] * r;
        this.sweep[o + 1] = local[i * 3 + 1] * r;
        this.sweep[o + 2] = local[i * 3 + 2] * r;
      }
      const w = this.displayHead * 3;
      this.display[w] = origin[0] + vec[i * 3] * r;
      this.display[w + 1] = origin[1] + vec[i * 3 + 1] * r;
      this.display[w + 2] = origin[2] + vec[i * 3 + 2] * r;
      this.displayHead = (this.displayHead + 1) % (this.display.length / 3);
      this.displayCount = Math.min(this.displayCount + 1, this.display.length / 3);
    }
    if (nb) this.onPoints?.(this.batch, nb);
  }
}
