/**
 * GEAR-SONIC whole-body tracking for the G1: the maths, with no browser, MuJoCo
 * or ONNX imports, so tools/sonic-eval.mjs can run exactly this code in Node.
 *
 * Ported from NVlabs/GR00T-WholeBodyControl (Apache-2.0), gear_sonic_deploy:
 * policy_parameters.hpp, g1_deploy_onnx_ref.cpp and localmotion_kplanner.hpp.
 *
 * Two joint orders are in play: "mj" (MuJoCo / motor order, as in robot.xml) and
 * "lab" (IsaacLab order, which the encoder and decoder were trained on).
 */
export const NJ = 29;
export const CONTROL_HZ = 50;
const PLANNER_HZ = 30;
export const QPOS = 7 + NJ;

/** LAB_TO_MJ[lab joint] = mj joint. */
export const LAB_TO_MJ = [0, 6, 12, 1, 7, 13, 2, 8, 14, 3, 9, 15, 22, 4, 10, 16, 23, 5, 11, 17, 24, 18, 25, 19, 26, 20, 27, 21, 28];

export const DEFAULT_ANGLES = [
  -0.312, 0, 0, 0.669, -0.363, 0, -0.312, 0, 0, 0.669, -0.363, 0, 0, 0, 0,
  0.2, 0.2, 0, 0.6, 0, 0, 0, 0.2, -0.2, 0, 0.6, 0, 0, 0,
];

const W = 10 * 2 * 3.1415926535;
interface Motor { armature: number; effort: number }
const M5020: Motor = { armature: 0.003609725, effort: 25 };
const M7520_14: Motor = { armature: 0.01017752, effort: 88 };
const M7520_22: Motor = { armature: 0.025101925, effort: 139 };
const M4010: Motor = { armature: 0.00425, effort: 5 };
const LEG = [M7520_22, M7520_22, M7520_14, M7520_22, M5020, M5020];
const ARM = [M5020, M5020, M5020, M5020, M5020, M4010, M4010];
const MOTORS = [...LEG, ...LEG, M7520_14, M5020, M5020, ...ARM, ...ARM];
/** Ankles and waist roll/pitch are driven by two parallel 5020 motors. */
const PAIRED = new Set([4, 5, 10, 11, 13, 14]);
const mult = (i: number) => (PAIRED.has(i) ? 2 : 1);

export const STIFFNESS = MOTORS.map((m, i) => mult(i) * m.armature * W * W);
export const DAMPING = MOTORS.map((m, i) => mult(i) * 4 * m.armature * W);
export const ARMATURE = MOTORS.map((m, i) => mult(i) * m.armature);
export const EFFORT = MOTORS.map((m, i) => mult(i) * m.effort);
export const ACTION_SCALE = MOTORS.map((m) => (0.25 * m.effort) / (m.armature * W * W));

type Quat = [number, number, number, number];

export function quatMul(a: ArrayLike<number>, b: ArrayLike<number>): Quat {
  return [
    a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
    a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
    a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
    a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
  ];
}
const conj = (q: ArrayLike<number>): Quat => [q[0], -q[1], -q[2], -q[3]];
/** World-z twist, as in training: normalize (w, 0, 0, z). */
function headingQuat(q: ArrayLike<number>): Quat {
  const n = Math.max(Math.hypot(q[0], q[3]), 1e-9);
  return [q[0] / n, 0, 0, q[3] / n];
}
export function headingOf(q: ArrayLike<number>): number {
  return 2 * Math.atan2(q[3], q[0]);
}
export const wrap = (a: number) => Math.atan2(Math.sin(a), Math.cos(a));

function slerp(a: ArrayLike<number>, b: ArrayLike<number>, t: number): Quat {
  let d = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
  const s = d < 0 ? -1 : 1;
  d = Math.min(1, Math.abs(d));
  let wa = 1 - t, wb = t;
  if (d < 0.9995) {
    const th = Math.acos(d);
    wa = Math.sin((1 - t) * th) / Math.sin(th);
    wb = Math.sin(t * th) / Math.sin(th);
  }
  const q: Quat = [0, 0, 0, 0];
  for (let i = 0; i < 4; i++) q[i] = wa * a[i] + wb * s * b[i];
  const n = Math.hypot(...q);
  return [q[0] / n, q[1] / n, q[2] / n, q[3] / n];
}

/** A reference motion at 50 Hz: root pose plus joint positions / velocities in lab order. */
export interface Motion {
  n: number;
  pos: Float64Array;
  quat: Float64Array;
  q: Float64Array;
  dq: Float64Array;
}

function alloc(n: number): Motion {
  return { n, pos: new Float64Array(n * 3), quat: new Float64Array(n * 4), q: new Float64Array(n * NJ), dq: new Float64Array(n * NJ) };
}
const quatAt = (m: Motion, f: number) => m.quat.subarray(f * 4, f * 4 + 4);
const lastFrame = (m: Motion, f: number) => Math.min(Math.max(f, 0), m.n - 1);

/** Planner output (30 Hz MuJoCo qpos rows) to a 50 Hz lab-order motion. */
export function resample(qpos: ArrayLike<number>, frames: number): Motion {
  const m = alloc(Math.floor((frames / PLANNER_HZ) * CONTROL_HZ));
  for (let f = 0; f < m.n; f++) {
    const t = (f * PLANNER_HZ) / CONTROL_HZ;
    const f0 = Math.floor(t), f1 = Math.min(f0 + 1, frames - 1), w = t - f0;
    const a = f0 * QPOS, b = f1 * QPOS;
    for (let i = 0; i < 3; i++) m.pos[f * 3 + i] = (1 - w) * qpos[a + i] + w * qpos[b + i];
    const qa = [0, 1, 2, 3].map((i) => qpos[a + 3 + i]);
    const qb = [0, 1, 2, 3].map((i) => qpos[b + 3 + i]);
    m.quat.set(slerp(qa, qb, w), f * 4);
    for (let j = 0; j < NJ; j++) m.q[f * NJ + j] = (1 - w) * qpos[a + 7 + LAB_TO_MJ[j]] + w * qpos[b + 7 + LAB_TO_MJ[j]];
  }
  return differentiate(m);
}

/** Fill in joint velocities by finite differences. */
function differentiate(m: Motion): Motion {
  for (let f = 0; f < m.n; f++) {
    const g = Math.min(f, m.n - 2);
    for (let j = 0; j < NJ; j++) m.dq[f * NJ + j] = (m.q[(g + 1) * NJ + j] - m.q[g * NJ + j]) * CONTROL_HZ;
  }
  return m;
}

/**
 * A recorded clip in GEAR-SONIC's reference format: 50 Hz CSVs with a header row,
 * joints in lab order, body 0 (the first columns) = pelvis, quaternions w-first.
 */
export function clipFromCsv(jointPos: string, bodyPos: string, bodyQuat: string): Motion {
  const rows = (t: string) => t.trim().split('\n').slice(1).map((l) => l.split(',').map(Number));
  const q = rows(jointPos), p = rows(bodyPos), r = rows(bodyQuat);
  if (q.length < 2 || q.length !== p.length || q.length !== r.length || q[0].length !== NJ) throw new Error('Unexpected motion clip format');
  const m = alloc(q.length);
  for (let f = 0; f < m.n; f++) {
    m.q.set(q[f], f * NJ);
    m.pos.set(p[f].slice(0, 3), f * 3);
    m.quat.set(r[f].slice(0, 4), f * 4);
  }
  if (![m.q, m.pos, m.quat].every((a) => a.every(Number.isFinite))) throw new Error('Unexpected motion clip format');
  return differentiate(m);
}

/** Time taken to ease from the current reference into a clip's first pose. */
export const CLIP_EASE_FRAMES = 40;
/**
 * `clip` moved to where `cur` stands at `frame` (same spot, same heading), with an
 * ease-in from the current reference. Clips start in arbitrary poses, too far apart for `blend`.
 */
export function enterClip(cur: Motion, frame: number, clip: Motion): Motion {
  const E = CLIP_EASE_FRAMES, m = alloc(E + clip.n), at = lastFrame(cur, frame + E);
  const turn = quatMul(headingQuat(quatAt(cur, at)), conj(headingQuat(quatAt(clip, 0))));
  const yaw = headingOf(turn), c = Math.cos(yaw), s = Math.sin(yaw);
  for (let f = 0; f < m.n; f++) {
    const b = Math.max(0, f - E), a = lastFrame(cur, frame + f);
    const u = Math.min(f / E, 1), w = u * u * (3 - 2 * u);
    const dx = clip.pos[b * 3] - clip.pos[0], dy = clip.pos[b * 3 + 1] - clip.pos[1];
    const to = [cur.pos[at * 3] + c * dx - s * dy, cur.pos[at * 3 + 1] + s * dx + c * dy, clip.pos[b * 3 + 2]];
    for (let i = 0; i < 3; i++) m.pos[f * 3 + i] = (1 - w) * cur.pos[a * 3 + i] + w * to[i];
    m.quat.set(slerp(quatAt(cur, a), quatMul(turn, quatAt(clip, b)), w), f * 4);
    for (let j = 0; j < NJ; j++) m.q[f * NJ + j] = (1 - w) * cur.q[a * NJ + j] + w * clip.q[b * NJ + j];
  }
  return differentiate(m);
}

/** Four 30 Hz planner context rows sampled from a motion, starting at 50 Hz frame `start`. */
export function contextFrom(m: Motion, start: number): Float32Array {
  const out = new Float32Array(4 * QPOS);
  for (let n = 0; n < 4; n++) {
    const t = start + (n * CONTROL_HZ) / PLANNER_HZ;
    const f0 = lastFrame(m, Math.floor(t)), f1 = lastFrame(m, f0 + 1), w = Math.min(t - Math.floor(t), 1), o = n * QPOS;
    for (let i = 0; i < 3; i++) out[o + i] = (1 - w) * m.pos[f0 * 3 + i] + w * m.pos[f1 * 3 + i];
    out.set(slerp(quatAt(m, f0), quatAt(m, f1), w), o + 3);
    for (let j = 0; j < NJ; j++) out[o + 7 + LAB_TO_MJ[j]] = (1 - w) * m.q[f0 * NJ + j] + w * m.q[f1 * NJ + j];
  }
  return out;
}

const BLEND_FRAMES = 8;
/** Cross-fade from `old` (playing at frame `cur`) into `next`, whose frame 0 is old frame `gen`. Null if it came too late. */
export function blend(old: Motion, cur: number, next: Motion, gen: number): Motion | null {
  const n = gen - cur + next.n;
  if (n <= 0) return null;
  const m = alloc(n), start = Math.max(0, gen - cur);
  for (let f = 0; f < n; f++) {
    const a = lastFrame(old, f + cur), b = lastFrame(next, f + cur - gen);
    const w = Math.min(Math.max((f - start) / BLEND_FRAMES, 0), 1);
    for (let i = 0; i < 3; i++) m.pos[f * 3 + i] = (1 - w) * old.pos[a * 3 + i] + w * next.pos[b * 3 + i];
    m.quat.set(slerp(quatAt(old, a), quatAt(next, b), w), f * 4);
    for (let j = 0; j < NJ; j++) {
      m.q[f * NJ + j] = (1 - w) * old.q[a * NJ + j] + w * next.q[b * NJ + j];
      m.dq[f * NJ + j] = (1 - w) * old.dq[a * NJ + j] + w * next.dq[b * NJ + j];
    }
  }
  return m;
}

/** What the robot senses at one control tick. Joints in mj order. */
export interface SonicState {
  quat: ArrayLike<number>;
  gyro: ArrayLike<number>;
  gravity: ArrayLike<number>;
  q: ArrayLike<number>;
  dq: ArrayLike<number>;
}
export type Net = (input: Float32Array) => Promise<Float32Array>;

export const ENCODER_DIM = 1762;
export const DECODER_DIM = 994;
const HISTORY = 10;
const LOOKAHEAD = 10;
const STEP = 5;
/** Offsets in the encoder input. Mode 0 ("g1") reads only these; the teleop and SMPL slots stay zero. */
const ENC_Q = 4;
const ENC_DQ = ENC_Q + LOOKAHEAD * NJ;
const ENC_ORI = ENC_DQ + LOOKAHEAD * NJ + LOOKAHEAD + 1 + 6;

/** Encoder + decoder tracking a reference motion. Outputs mj-order joint targets. */
export class SonicTracker {
  motion: Motion | null = null;
  frame = 0;
  /** Rotates the reference's heading onto the robot's heading at the start. */
  private align: Quat = [1, 0, 0, 0];
  private aligned = false;
  private hist: { w: number[]; q: number[]; dq: number[]; a: number[]; g: number[] }[] = [];
  private action = new Float32Array(NJ);
  private encoder: Net;
  private decoder: Net;

  constructor(encoder: Net, decoder: Net) {
    this.encoder = encoder;
    this.decoder = decoder;
  }

  reset(): void {
    this.motion = null;
    this.frame = 0;
    this.aligned = false;
    this.hist = [];
    this.action = new Float32Array(NJ);
  }

  /** Reference heading at the current frame (planner frame, rad). */
  refHeading(ahead = 0): number {
    return this.motion ? headingOf(quatAt(this.motion, lastFrame(this.motion, this.frame + ahead))) : 0;
  }

  /** The robot's own heading in the planner frame (rad). */
  robotHeading(quat: ArrayLike<number>): number {
    return this.aligned ? wrap(headingOf(quat) - headingOf(this.align)) : this.refHeading();
  }

  /** Install a plan whose frame 0 is frame `gen` of the current motion. */
  accept(next: Motion, gen: number): void {
    if (!this.motion) this.motion = next;
    else {
      const m = blend(this.motion, this.frame, next, gen);
      if (!m) return;
      this.motion = m;
    }
    this.frame = 0;
  }

  /** Ease into a recorded clip from wherever the reference is now. */
  play(clip: Motion): void {
    if (!this.motion) return;
    this.motion = enterClip(this.motion, this.frame, clip);
    this.frame = 0;
  }

  async step(s: SonicState): Promise<Float64Array> {
    const m = this.motion;
    if (!m) return Float64Array.from(DEFAULT_ANGLES);
    if (!this.aligned) {
      this.align = quatMul(headingQuat(s.quat), conj(headingQuat(quatAt(m, this.frame))));
      this.aligned = true;
    }
    const enc = new Float32Array(ENCODER_DIM);
    for (let k = 0; k < LOOKAHEAD; k++) {
      const f = lastFrame(m, this.frame + k * STEP);
      enc.set(m.q.subarray(f * NJ, (f + 1) * NJ), ENC_Q + k * NJ);
      enc.set(m.dq.subarray(f * NJ, (f + 1) * NJ), ENC_DQ + k * NJ);
      const [w, x, y, z] = quatMul(conj(s.quat), quatMul(this.align, quatAt(m, f)));
      // first two rotation-matrix columns, row by row
      enc.set([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z),
        2 * (x * z - w * y), 2 * (y * z + w * x),
      ], ENC_ORI + k * 6);
    }
    const token = await this.encoder(enc);

    const now = {
      w: Array.from({ length: 3 }, (_, i) => s.gyro[i]),
      q: LAB_TO_MJ.map((j) => s.q[j] - DEFAULT_ANGLES[j]),
      dq: LAB_TO_MJ.map((j) => s.dq[j]),
      a: Array.from(this.action),
      g: Array.from({ length: 3 }, (_, i) => s.gravity[i]),
    };
    this.hist.push(now);
    while (this.hist.length < HISTORY) this.hist.unshift(now);
    if (this.hist.length > HISTORY) this.hist.shift();
    const dec = new Float32Array(DECODER_DIM);
    dec.set(token.subarray(0, 64));
    let o = 64;
    for (const key of ['w', 'q', 'dq', 'a', 'g'] as const) for (const h of this.hist) {
      dec.set(h[key], o);
      o += h[key].length;
    }
    this.action = Float32Array.from(await this.decoder(dec));
    const target = new Float64Array(NJ);
    for (let i = 0; i < NJ; i++) {
      const j = LAB_TO_MJ[i];
      target[j] = DEFAULT_ANGLES[j] + this.action[i] * ACTION_SCALE[j];
    }
    this.frame = Math.min(this.frame + 1, m.n - 1);
    return target;
  }
}

/** Planner styles (mode indices of planner_sonic.onnx). */
export const MODE = { idle: 0, slowWalk: 1, walk: 2, run: 3 } as const;

export interface PlanRequest {
  context: Float32Array;
  mode: number;
  speed: number;
  move: [number, number, number];
  face: [number, number, number];
}
export interface PlanResult { qpos: Float32Array; frames: number }

const STANDING_HEIGHT = 0.78874;

/** Commands at or below these count as "stand still". */
const STILL_V = 0.05;
const STILL_W = 0.02;
/** Slowest walk to ask for (m/s): below this the planner's gait turns into a shuffle. */
const MIN_WALK = 0.25;
/** Time constant (s) of the command filter. The planner needs intent, not 50 Hz corrections. */
const SMOOTH = 0.3;
/** Side-steps this small (m/s) while walking forward are path corrections: steer instead. */
const SIDE_CORRECTION = 0.25;
/** Control ticks between plans: after an abrupt change, after a gradual one, and at the latest. */
const URGENT_TICKS = 5;
const STEP_TICKS = 25;
const REFRESH_TICKS = CONTROL_HZ;

/**
 * Turns (vx, vy, yaw rate) into planner requests and decides when to replan.
 *
 * The planner returns whole motions, so replanning on every small command change
 * cuts steps short. Gradual changes wait for about one step; starts, stops and
 * abrupt changes go out at once.
 */
export class SonicCommander {
  /** Style override for moving (e.g. 17 = happy); null picks a gait by speed. */
  style: number | null = null;
  /**
   * The requested heading leads the reference by yaw rate x this (s). Tuned with
   * tools/sonic-eval.mjs: 0.8 tracks the rate and stops cleanly; longer overshoots.
   */
  leadTime = 0.8;
  private cmd = [0, 0, 0];
  private turningCmd = false;
  private goalSet = false;
  private heading = 0;
  private last = { mode: -1, vx: 0, vy: 0, heading: 0 };
  private since = 0;

  reset(): void {
    this.cmd = [0, 0, 0];
    this.heading = 0;
    this.turningCmd = false;
    this.goalSet = false;
    this.last = { mode: -1, vx: 0, vy: 0, heading: 0 };
    this.since = 0;
  }

  /** Take over after a clip: hold the heading it reached and plan at the next tick. */
  resume(tracker: SonicTracker, lead: number): void {
    this.reset();
    this.heading = tracker.refHeading(lead);
    this.since = URGENT_TICKS;
  }

  firstRequest(): PlanRequest {
    const context = new Float32Array(4 * QPOS);
    for (let n = 0; n < 4; n++) context.set([0, 0, STANDING_HEIGHT, 1, 0, 0, 0, ...DEFAULT_ANGLES], n * QPOS);
    return { context, mode: MODE.idle, speed: -1, move: [0, 0, 0], face: [1, 0, 0] };
  }

  /** Filtered command: small side corrections become steering, slow walks get a floor, stops pass straight through. */
  private shape(raw: ArrayLike<number>, steered: boolean): [number, number, number] {
    let vx = raw[0], vy = raw[1], wz = raw[2];
    if (steered) {
      // The heading goal already points back at the path.
      if (vx > STILL_V) vy = 0;
      wz = 0;
    } else if (vx > STILL_V && Math.abs(vy) < SIDE_CORRECTION && Math.abs(vy) < 1.5 * vx) {
      wz += 1.5 * vy;
      vy = 0;
    }
    const speed = Math.hypot(vx, vy);
    if (speed <= STILL_V) vx = vy = 0;
    else if (speed < MIN_WALK) {
      vx *= MIN_WALK / speed;
      vy *= MIN_WALK / speed;
    }
    if (Math.abs(wz) < STILL_W) wz = 0;
    const k = 1 / (SMOOTH * CONTROL_HZ);
    const target = [vx, vy, wz], c = this.cmd;
    const start = Math.hypot(c[0], c[1]) === 0;
    // walking stops and starts at once; so does releasing a turn
    if ((vx === 0 && vy === 0) || start) [c[0], c[1]] = [vx, vy];
    else for (const i of [0, 1]) c[i] += k * (target[i] - c[i]);
    c[2] = wz === 0 ? 0 : c[2] + k * (wz - c[2]);
    return [c[0], c[1], c[2]];
  }

  /**
   * Call every control tick; returns a request when a replan is due and none is in flight.
   * `goal` is an optional absolute heading (planner frame) that replaces the yaw rate.
   */
  tick(command: ArrayLike<number>, tracker: SonicTracker, busy: boolean, lead: number, goal: number | null = null): { req: PlanRequest; gen: number } | null {
    const m = tracker.motion;
    if (!m) return null;
    const [vx, vy, wz] = this.shape(command, goal !== null);
    const ref = tracker.refHeading();
    if (goal !== null) this.heading = this.goalSet ? this.heading + wrap(goal - this.heading) / (SMOOTH * CONTROL_HZ) : goal;
    else if (wz) this.heading = ref + wz * this.leadTime;
    // On release, hold the heading reached by the time a new plan can take over.
    else if (this.turningCmd || this.goalSet) this.heading = tracker.refHeading(lead);
    this.turningCmd = wz !== 0;
    this.goalSet = goal !== null;
    this.since++;
    if (busy) return null;
    const speed = Math.hypot(vx, vy);
    const moving = speed > STILL_V;
    const turning = Math.abs(wrap(this.heading - ref)) > 0.1;
    const mode = !moving && !turning ? MODE.idle : this.style !== null && moving ? this.style : speed > 0.8 ? MODE.walk : MODE.slowWalk;
    const L = this.last;
    const wasMoving = Math.hypot(L.vx, L.vy) > 0;
    const dv = Math.hypot(vx - L.vx, vy - L.vy), dh = Math.abs(wrap(this.heading - L.heading));
    const urgent = mode !== L.mode || moving !== wasMoving || dv > 0.25 || dh > 0.5;
    const gradual = dv > 0.05 || dh > 0.08;
    const every = mode === MODE.run ? URGENT_TICKS : REFRESH_TICKS;
    // replan early if the plan is running out, whatever the mode
    const low = m.n - tracker.frame < lead + 25 && mode !== MODE.idle;
    if (!((urgent && this.since >= URGENT_TICKS) || (gradual && this.since >= STEP_TICKS) || low || (mode !== MODE.idle && this.since >= every))) return null;
    this.last = { mode, vx: moving ? vx : 0, vy: moving ? vy : 0, heading: this.heading };
    this.since = 0;
    const c = Math.cos(this.heading), s = Math.sin(this.heading);
    const gen = tracker.frame + lead;
    return {
      gen,
      req: {
        context: contextFrom(m, gen),
        mode,
        speed: moving ? speed : -1,
        move: moving ? [(c * vx - s * vy) / speed, (s * vx + c * vy) / speed, 0] : [0, 0, 0],
        face: [c, s, 0],
      },
    };
  }
}
