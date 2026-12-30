/**
 * mjlab-compatible observation builder.
 *
 * Each policy's JSON lists observation terms by their mjlab names, in order. A term
 * reads the sim state and returns a vector; scale, clip and history are applied as
 * mjlab's ObservationManager does (scale, then clip, then a per-term history buffer
 * flattened oldest -> newest). The reference implementation in Python is
 * tools/model-prep/verify_policy.py; keep the two in step.
 *
 * To support a new term (e.g. a SuperMimic motion-reference term), register it:
 *   registerObservationTerm('my_term', (ctx) => Float64Array.from([...]))
 */
import type { MjData, MjModel } from './mujoco';
import type { ObservationTermConfig, PolicyConfig } from './types';
import type { SensorSuite } from './sensors';
import type { FootholdRuntime } from './foothold';

export interface ObservationContext {
  model: MjModel;
  data: MjData;
  cfg: PolicyConfig;
  /** qpos / dof addresses of policy joints, in policy order. */
  qposAdr: Int32Array;
  dofAdr: Int32Array;
  defaultJointPos: Float64Array;
  lastAction: Float32Array;
  /** [vx, vy, yawRate] in the base frame. */
  command: Float64Array;
  /** qpos address of the robot's free joint. */
  freeQposAdr: number;
  freeDofAdr: number;
  sensorAdr: Record<string, number>;
  /**
   * The robot's sensors (noisy IMU, attitude filter, encoders, velocity estimate).
   * When set, every term reads from here, as on hardware. Unset falls back to
   * exact simulator state (offline tools only).
   */
  sensors?: SensorSuite;
  /** Foothold prediction + terrain patches (policies with a "foothold" block, src/sim/foothold.ts). */
  foothold?: FootholdRuntime;
}

export type ObservationTerm = (ctx: ObservationContext) => ArrayLike<number>;

const registry = new Map<string, ObservationTerm>();

export function registerObservationTerm(name: string, fn: ObservationTerm, aliases: string[] = []): void {
  registry.set(name, fn);
  for (const a of aliases) registry.set(a, fn);
}

export function hasObservationTerm(name: string): boolean {
  return registry.has(name);
}

/** A registered term by name (composite terms, e.g. foothold_scan, reuse the base ones). */
export function getObservationTerm(name: string): ObservationTerm | undefined {
  return registry.get(name);
}

/** Rotate a world vector into the frame of quaternion q (w,x,y,z): R(q)^T v. */
export function rotateInverse(q: ArrayLike<number>, v: [number, number, number]): [number, number, number] {
  const [w, x, y, z] = [q[0], q[1], q[2], q[3]];
  const r00 = 1 - 2 * (y * y + z * z), r01 = 2 * (x * y - w * z), r02 = 2 * (x * z + w * y);
  const r10 = 2 * (x * y + w * z), r11 = 1 - 2 * (x * x + z * z), r12 = 2 * (y * z - w * x);
  const r20 = 2 * (x * z - w * y), r21 = 2 * (y * z + w * x), r22 = 1 - 2 * (x * x + y * y);
  return [
    r00 * v[0] + r10 * v[1] + r20 * v[2],
    r01 * v[0] + r11 * v[1] + r21 * v[2],
    r02 * v[0] + r12 * v[1] + r22 * v[2],
  ];
}

function sensor3(ctx: ObservationContext, name: string): number[] {
  const adr = ctx.sensorAdr[name];
  if (adr === undefined) throw new Error(`Robot model has no sensor "${name}" (needed by observation term)`);
  const s = ctx.data.sensordata as Float64Array;
  return [s[adr], s[adr + 1], s[adr + 2]];
}

function baseQuat(ctx: ObservationContext): Float64Array {
  const q = ctx.data.qpos as Float64Array;
  return q.subarray(ctx.freeQposAdr + 3, ctx.freeQposAdr + 7);
}

// --- Built-in terms (mjlab velocity task + unitree_rl_mjlab names) ---------------

registerObservationTerm('base_lin_vel', (ctx) => (ctx.sensors ? ctx.sensors.linVel() : sensor3(ctx, 'imu_lin_vel')));
registerObservationTerm('base_ang_vel', (ctx) => (ctx.sensors ? ctx.sensors.gyro : sensor3(ctx, 'imu_ang_vel')));
registerObservationTerm('projected_gravity', (ctx) =>
  ctx.sensors ? ctx.sensors.gravity : rotateInverse(baseQuat(ctx), [0, 0, -1]),
);
registerObservationTerm(
  'joint_pos',
  (ctx) => {
    const q = ctx.sensors ? ctx.sensors.encQ : (ctx.data.qpos as Float64Array);
    return Array.from(ctx.qposAdr, (a, i) => q[a] - ctx.defaultJointPos[i]);
  },
  ['joint_pos_rel'],
);
registerObservationTerm(
  'joint_vel',
  (ctx) => {
    const v = ctx.sensors ? ctx.sensors.encV : (ctx.data.qvel as Float64Array);
    return Array.from(ctx.dofAdr, (a) => v[a]);
  },
  ['joint_vel_rel'],
);
registerObservationTerm('actions', (ctx) => ctx.lastAction, ['last_action']);
registerObservationTerm('command', (ctx) => ctx.command, ['velocity_commands', 'generated_commands', 'twist']);

// --- Builder ----------------------------------------------------------------------

export class ObservationBuilder {
  private readonly terms: { cfg: ObservationTermConfig; fn: ObservationTerm; buf: number[][] }[];
  readonly out: Float32Array;

  constructor(private readonly cfg: PolicyConfig) {
    this.terms = cfg.observations.map((t) => {
      const fn = registry.get(t.name);
      if (!fn) {
        throw new Error(
          `Unsupported observation term "${t.name}". Register it with registerObservationTerm() in src/sim/observations.ts.`,
        );
      }
      return { cfg: t, fn, buf: [] };
    });
    this.out = new Float32Array(cfg.obs_dim);
  }

  reset(): void {
    for (const t of this.terms) t.buf = [];
  }

  build(ctx: ObservationContext): Float32Array {
    let k = 0;
    for (const t of this.terms) {
      const raw = t.fn(ctx);
      const v = new Array<number>(raw.length);
      const sc = t.cfg.scale;
      for (let i = 0; i < raw.length; i++) {
        let x = raw[i] * (typeof sc === 'number' ? sc : sc[i]);
        if (t.cfg.clip) x = Math.min(Math.max(x, t.cfg.clip[0]), t.cfg.clip[1]);
        v[i] = x;
      }
      const h = t.cfg.history;
      const frames = h > 0 ? this.pushHistory(t, v, h) : [v];
      for (const f of frames) for (const x of f) this.out[k++] = x;
    }
    if (k !== this.cfg.obs_dim) {
      throw new Error(`Observation size ${k} does not match policy obs_dim ${this.cfg.obs_dim}`);
    }
    return this.out;
  }

  private pushHistory(t: { buf: number[][] }, v: number[], h: number): number[][] {
    if (t.buf.length === 0) {
      const pad = this.cfg.history_init === 'zeros' ? v.map(() => 0) : v;
      for (let i = 0; i < h - 1; i++) t.buf.push(pad);
      t.buf.push(v);
    }
    else {
      t.buf.shift();
      t.buf.push(v);
    }
    return t.buf;
  }
}
