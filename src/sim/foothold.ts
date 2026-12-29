/**
 * Foothold-gated terrain perception for the "Watch Your Step" G1 policy
 * (Heyrman, Li, Dadiotis, Hutter, ETH Zurich 2026; github.com/leggedrobotics/
 * foothold-prediction-model, MIT).
 *
 * Each control step:
 *   1. The foothold prediction model (FPM, a 70 -> 128 -> 128 -> 4 MLP) reads the
 *      robot's state (unscaled base_lin_vel, base_ang_vel, projected_gravity,
 *      command, joint_pos_rel, joint_vel) and predicts the next foothold of each
 *      foot, (x, y) in the pelvis frame.
 *   2. Each foothold is moved into the height-scanner frame (torso_link) and
 *      snapped to a 0.05 m grid of 1.6 x 1.0 m, yaw-aligned, around the torso.
 *   3. The 7 x 7 cells around it are read from the terrain: h = torso_z - ground_z - 0.5.
 *   4. Observation `foothold_scan` (102) = [left x, y, 49 h, right x, y, 49 h].
 *
 * This mirrors fpm/mdp/observations.py `foothold_scan` (Isaac Lab RayCaster on
 * torso_link, ray_alignment "yaw"): footholds go through the torso's full
 * orientation, grid cells through its yaw only.
 *
 * Terrain heights come from a TerrainHeights source:
 *   - ElevationMap (src/sim/elevation.ts): built from the robot's own head depth
 *     camera and odometry. The default; the only one shipped in the control loop.
 *   - TruthTerrain: mj_ray straight down at the true torso pose. Dev / diagnosis
 *     only (as in the authors' web demo), never the default.
 *   - Until a source is attached, the floor under the feet is assumed flat.
 */
import type { MjData, MjModel, Mujoco } from './mujoco';
import { getObservationTerm, registerObservationTerm, type ObservationContext } from './observations';
import type { SensorSuite } from './sensors';

export interface FootholdConfig {
  /** FPM weights (format robot-playground/fpm@1), relative to the policy JSON. */
  model: string;
  /** Height-scanner body (the training RayCaster's prim). */
  frame_body: string;
  /** IMU site the base_lin_vel / attitude readings refer to (axis-aligned with the root body). */
  imu_site: string;
  /** Grid cell size (m), grid size [x, y] (m), patch side (cells), height offset (m). */
  resolution: number;
  size: [number, number];
  patch: number;
  offset: number;
}

/** Ground heights around the robot, relative to the scanner (torso) origin. */
export interface TerrainHeights {
  readonly kind: 'sensor' | 'truth' | 'flat';
  /** Prepare one control step (each source finds the scanner pose in its own frame). */
  begin(): void;
  /** Ground z minus scanner z (m, usually about -1) at scanner-frame (x, y), yaw-aligned. NaN if unknown. */
  ground(x: number, y: number): number;
  reset(): void;
  dispose?(): void;
}

// --- FPM forward pass ---------------------------------------------------------------

interface FpmJson {
  format: 'robot-playground/fpm@1';
  in: number;
  out: number;
  hidden: number;
  negative_slope: number;
  eps: number;
  tensors: Record<string, { shape: number[]; f32: string }>;
}

function decodeF32(b64: string): Float32Array {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new Float32Array(bytes.buffer);
}

export class FootholdModel {
  private readonly t: Record<string, Float32Array>;
  private readonly h0: Float64Array;
  private readonly h1: Float64Array;
  private readonly x: Float64Array;

  constructor(private readonly j: FpmJson) {
    if (j.format !== 'robot-playground/fpm@1') throw new Error(`Unknown FPM format ${j.format}`);
    this.t = Object.fromEntries(Object.entries(j.tensors).map(([k, v]) => [k, decodeF32(v.f32)]));
    this.h0 = new Float64Array(j.hidden);
    this.h1 = new Float64Array(j.hidden);
    this.x = new Float64Array(j.in);
  }

  static async load(url: string): Promise<FootholdModel> {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`Failed to fetch ${url}: ${res.status}`);
    return new FootholdModel(await res.json());
  }

  get inputSize(): number {
    return this.j.in;
  }

  private linear(w: Float32Array, b: Float32Array, x: ArrayLike<number>, out: Float64Array, nIn: number): void {
    for (let o = 0; o < out.length; o++) {
      let s = b[o];
      const r = o * nIn;
      for (let i = 0; i < nIn; i++) s += w[r + i] * x[i];
      out[o] = s;
    }
  }

  private normAct(v: Float64Array, g: Float32Array, b: Float32Array): void {
    const n = v.length;
    let mean = 0;
    for (let i = 0; i < n; i++) mean += v[i];
    mean /= n;
    let vr = 0;
    for (let i = 0; i < n; i++) vr += (v[i] - mean) ** 2;
    const inv = 1 / Math.sqrt(vr / n + this.j.eps);
    const a = this.j.negative_slope;
    for (let i = 0; i < n; i++) {
      const y = (v[i] - mean) * inv * g[i] + b[i];
      v[i] = y >= 0 ? y : a * y;
    }
  }

  /** x (70) -> footholds [left x, left y, right x, right y] in the pelvis frame. */
  run(input: ArrayLike<number>, out: Float64Array): Float64Array {
    const { t, x, h0, h1, j } = this;
    for (let i = 0; i < j.in; i++) x[i] = (input[i] - t.in_mean[i]) / t.in_std[i];
    this.linear(t['l0.w'], t['l0.b'], x, h0, j.in);
    this.normAct(h0, t['ln0.w'], t['ln0.b']);
    this.linear(t['l1.w'], t['l1.b'], h0, h1, j.hidden);
    this.normAct(h1, t['ln1.w'], t['ln1.b']);
    this.linear(t['l2.w'], t['l2.b'], h1, out, j.hidden);
    return out;
  }
}

// --- Terrain sources ----------------------------------------------------------------

/** Exact terrain by ray casting at the true torso pose. Dev / diagnosis only. */
export class TruthTerrain implements TerrainHeights {
  readonly kind = 'truth';
  private px = 0;
  private py = 0;
  private pz = 0;
  private c = 1;
  private s = 0;
  constructor(
    private readonly mj: Mujoco,
    private readonly model: MjModel,
    private readonly data: MjData,
    private readonly body: number,
  ) {}

  begin(): void {
    const xp = this.data.xpos as Float64Array, xm = this.data.xmat as Float64Array;
    const b = this.body;
    this.px = xp[b * 3];
    this.py = xp[b * 3 + 1];
    this.pz = xp[b * 3 + 2];
    const yaw = Math.atan2(xm[b * 9 + 3], xm[b * 9]);
    this.c = Math.cos(yaw);
    this.s = Math.sin(yaw);
  }

  ground(x: number, y: number): number {
    const wx = this.px + this.c * x - this.s * y, wy = this.py + this.s * x + this.c * y;
    // Start just above the torso: the scene has ceilings and upper floors.
    const z0 = this.pz + 0.3;
    const d = this.mj.mj_ray(this.model, this.data, [wx, wy, z0], [0, 0, -1], [1, 1, 0, 0, 0, 0], true, -1, null, null);
    return d >= 0 ? z0 - d - this.pz : NaN;
  }

  reset(): void {}
}

/** No terrain knowledge yet: flat floor at the stance feet (leg kinematics). */
export class FlatTerrain implements TerrainHeights {
  readonly kind = 'flat';
  private g = -1;
  constructor(private readonly frame: ScannerFrame) {}
  begin(): void {
    this.g = this.frame.floorBelowScanner();
  }
  ground(): number {
    return this.g;
  }
  reset(): void {}
}

/**
 * Where the scanner (torso) is relative to the pelvis IMU, from the robot's own
 * encoders (forward kinematics in SensorSuite), plus the floor height below it.
 */
export class ScannerFrame {
  /** Scanner rotation in the IMU frame (row-major, scanner axes -> IMU axes) and origin. */
  R: number[] = [1, 0, 0, 0, 1, 0, 0, 0, 1];
  t: [number, number, number] = [0, 0, 0];
  /** Pelvis origin in the IMU frame (the IMU site is axis-aligned with the pelvis). */
  private readonly pelvisInImu: [number, number, number];

  constructor(
    model: MjModel,
    private readonly data: MjData,
    readonly body: number,
    private readonly rootBody: number,
    imuSite: number,
    private readonly sensors: SensorSuite | null,
  ) {
    const sp = model.site_pos as Float64Array;
    this.pelvisInImu = [-sp[imuSite * 3], -sp[imuSite * 3 + 1], -sp[imuSite * 3 + 2]];
  }

  update(): void {
    if (this.sensors) {
      const m = this.sensors.mountInImu(this.body, [0, 0, 0], 0);
      this.R = m.R;
      this.t = m.t;
      return;
    }
    // Offline tools without sensors: exact kinematics.
    const xp = this.data.xpos as Float64Array, xm = this.data.xmat as Float64Array;
    const P = xm.subarray(this.rootBody * 9, this.rootBody * 9 + 9), B = xm.subarray(this.body * 9, this.body * 9 + 9);
    const d = [0, 1, 2].map((i) => xp[this.body * 3 + i] - xp[this.rootBody * 3 + i]);
    const R = new Array<number>(9);
    for (let r = 0; r < 3; r++) for (let k = 0; k < 3; k++) R[r * 3 + k] = P[r] * B[k] + P[3 + r] * B[3 + k] + P[6 + r] * B[6 + k];
    this.R = R;
    // In the pelvis frame; shift to the IMU origin.
    this.t = [0, 1, 2].map((i) => P[i] * d[0] + P[3 + i] * d[1] + P[6 + i] * d[2] + this.pelvisInImu[i]) as [number, number, number];
  }

  /** Pelvis-frame point (x, y, 0) in the scanner frame (full torso orientation, as Isaac Lab does). */
  toScanner(x: number, y: number): [number, number] {
    const R = this.R, t = this.t;
    const dx = x + this.pelvisInImu[0] - t[0], dy = y + this.pelvisInImu[1] - t[1], dz = this.pelvisInImu[2] - t[2];
    return [R[0] * dx + R[3] * dy + R[6] * dz, R[1] * dx + R[4] * dy + R[7] * dz];
  }

  /** Floor height relative to the scanner origin along gravity (m, negative), from the stance feet. */
  floorBelowScanner(): number {
    const s = this.sensors;
    if (!s) return -1.25;
    const g = s.gravity;
    // scanner height above the IMU along "up" (= -gravity)
    const up = -(g[0] * this.t[0] + g[1] * this.t[1] + g[2] * this.t[2]);
    return s.floorBelowImu() - up;
  }
}

// --- Runtime + observation term -----------------------------------------------------

export class FootholdRuntime {
  terrain: TerrainHeights;
  readonly flat: FlatTerrain;
  /** Last prediction (pelvis frame) and its scanner-frame cell centres, for overlays. */
  readonly pred = new Float64Array(4);
  readonly anchors = new Float64Array(4);
  /** Last patch heights (2 x 49), as fed to the policy before clipping. */
  readonly patch: Float64Array;
  private readonly state: Float64Array;
  readonly out: Float64Array;

  constructor(
    readonly cfg: FootholdConfig,
    readonly model: FootholdModel,
    readonly frame: ScannerFrame,
  ) {
    this.flat = new FlatTerrain(frame);
    this.terrain = this.flat;
    const n = cfg.patch * cfg.patch;
    this.patch = new Float64Array(2 * n);
    this.state = new Float64Array(model.inputSize);
    this.out = new Float64Array(2 * (2 + n));
  }

  /** Attach a terrain source (null: back to the flat-floor assumption). */
  setTerrain(t: TerrainHeights | null): void {
    if (this.terrain !== this.flat && this.terrain !== t) this.terrain.dispose?.();
    this.terrain = t ?? this.flat;
  }

  compute(ctx: ObservationContext): Float64Array {
    // 1. System state, unscaled, from the same readings the policy terms use.
    let k = 0;
    for (const name of ['base_lin_vel', 'base_ang_vel', 'projected_gravity', 'command', 'joint_pos', 'joint_vel']) {
      const v = getObservationTerm(name)!(ctx);
      for (let i = 0; i < v.length; i++) this.state[k++] = v[i];
    }
    if (k !== this.state.length) throw new Error(`FPM state size ${k} != ${this.state.length}`);
    this.model.run(this.state, this.pred);
    // 2-3. Footholds into the scanner grid; read the patches.
    const { resolution: res, size, patch, offset } = this.cfg;
    const x0 = -size[0] / 2, y0 = -size[1] / 2;
    const nx = Math.round(size[0] / res) + 1, ny = Math.round(size[1] / res) + 1;
    const half = Math.floor(patch / 2);
    this.frame.update();
    const terrain = this.terrain;
    terrain.begin();
    this.flat.begin();
    let o = 0;
    for (let f = 0; f < 2; f++) {
      const [sx, sy] = this.frame.toScanner(this.pred[2 * f], this.pred[2 * f + 1]);
      const ax = Math.round((sx - x0) / res), ay = Math.round((sy - y0) / res);
      this.anchors[2 * f] = x0 + Math.min(Math.max(ax, 0), nx - 1) * res;
      this.anchors[2 * f + 1] = y0 + Math.min(Math.max(ay, 0), ny - 1) * res;
      this.out[o++] = this.pred[2 * f];
      this.out[o++] = this.pred[2 * f + 1];
      for (let dx = -half; dx <= half; dx++) {
        for (let dy = -half; dy <= half; dy++) {
          const cx = Math.min(Math.max(ax + dx, 0), nx - 1), cy = Math.min(Math.max(ay + dy, 0), ny - 1);
          let g = terrain.ground(x0 + cx * res, y0 + cy * res);
          if (!Number.isFinite(g)) g = this.flat.ground(); // unknown cell: floor at the feet
          const h = -g - offset;
          this.patch[f * patch * patch + (dx + half) * patch + (dy + half)] = h;
          this.out[o++] = h;
        }
      }
    }
    return this.out;
  }
}

export async function loadFootholdRuntime(
  cfg: FootholdConfig,
  baseUrl: string,
  mj: Mujoco,
  model: MjModel,
  data: MjData,
  rootBody: number,
  sensors: SensorSuite | null,
): Promise<FootholdRuntime> {
  const fpm = await FootholdModel.load(new URL(cfg.model, baseUrl).href);
  const body = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY.value, cfg.frame_body);
  if (body < 0) throw new Error(`Foothold scanner body "${cfg.frame_body}" not in model`);
  const site = mj.mj_name2id(model, mj.mjtObj.mjOBJ_SITE.value, cfg.imu_site);
  if (site < 0) throw new Error(`IMU site "${cfg.imu_site}" not in model`);
  return new FootholdRuntime(cfg, fpm, new ScannerFrame(model, data, body, rootBody, site, sensors));
}

registerObservationTerm('foothold_scan', (ctx) => {
  if (!ctx.foothold) throw new Error('foothold_scan needs a foothold runtime (policy JSON "foothold" block)');
  return ctx.foothold.compute(ctx);
});
