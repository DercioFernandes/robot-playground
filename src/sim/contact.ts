/**
 * Foot load and centre of pressure from joint torques, as a real G1 can do it.
 *
 * The G1 has no foot force sensors, but every motor reports its estimated torque
 * (tau_est, from current). For one leg, ignoring the leg's own acceleration,
 *
 *     J_foot^T w = bias(q, qd) - tau,
 *
 * where w is the wrench the ground applies at the foot (force + torque about the
 * foot site, level frame), J_foot the 6x6 Jacobian of the foot site over that
 * leg's six joints, and bias the gravity/Coriolis torques of the robot computed
 * from the encoder angles and the attitude estimate. The vertical force says
 * whether the foot carries weight; the torque gives the centre of pressure on the
 * sole, i.e. where the foot is rolling (heel strike, flat, toe-off).
 *
 * Inputs are sensor readings only: reported motor torques (with noise),
 * encoders, gyro and the attitude filter. Nothing reads contact state.
 */
import type { MjData, MjModel, Mujoco } from '@mujoco/mujoco';

export interface FootLoad {
  /** Vertical ground force on the foot (N, up positive), low-passed. */
  fz: number;
  /** Load flag with hysteresis. */
  loaded: boolean;
  /** Centre of pressure in the foot-site frame (m), clamped to the sole. */
  cop: [number, number, number];
}

export interface ContactConfig {
  /** Load hysteresis thresholds (N). */
  on?: number;
  off?: number;
  /** Sole extent around the foot site, foot frame (m): [xMin, xMax, yHalf]. */
  sole?: [number, number, number];
  /** Reported-torque noise, std (N m). */
  torqueNoise?: number;
}

export class FootLoadEstimator {
  readonly feet: FootLoad[];
  private readonly scratch: MjData;
  private readonly jacp: { GetView(): Float64Array; delete(): void };
  private readonly jacr: { GetView(): Float64Array; delete(): void };
  private readonly bias: { GetView(): Float64Array; delete(): void };
  private readonly legDofs: number[][];
  /** actuator -> dof */
  private readonly actDof: Int32Array;
  private readonly on: number;
  private readonly off: number;
  private readonly sole: [number, number, number];
  private readonly torqueNoise: number;
  private readonly tau: Float64Array;
  /** Joint accelerations from differenced reported velocities (low-passed), and the last velocities. */
  private readonly qacc: Float64Array;
  private readonly vPrev: Float64Array;
  private primed = false;
  /** Include the legs' own inertia (M qdd) in the torque balance. */
  inertia = true;

  constructor(
    private readonly mj: Mujoco,
    private readonly model: MjModel,
    private readonly data: MjData,
    private readonly footSites: number[],
    private readonly freeQ: number,
    private readonly freeV: number,
    private readonly randn: () => number,
    cfg: ContactConfig = {},
  ) {
    this.on = cfg.on ?? 90;
    this.off = cfg.off ?? 40;
    this.sole = cfg.sole ?? [-0.084, 0.083, 0.03];
    this.torqueNoise = cfg.torqueNoise ?? 0.5;
    this.scratch = new mj.MjData(model);
    const nv = model.nv;
    this.jacp = new mj.DoubleBuffer(3 * nv) as never;
    this.jacr = new mj.DoubleBuffer(3 * nv) as never;
    this.bias = new mj.DoubleBuffer(nv) as never;
    this.tau = new Float64Array(nv);
    this.qacc = new Float64Array(nv);
    this.vPrev = new Float64Array(nv);
    // Leg dofs: hinge joints on the path from the foot's body up to the free joint.
    const siteBody = model.site_bodyid as Int32Array;
    const parent = model.body_parentid as Int32Array;
    const bJnt = model.body_jntadr as Int32Array, bJntNum = model.body_jntnum as Int32Array;
    const jType = model.jnt_type as Int32Array, jDof = model.jnt_dofadr as Int32Array;
    this.legDofs = footSites.map((s) => {
      const dofs: number[] = [];
      for (let b = siteBody[s]; b > 0; b = parent[b])
        for (let j = bJnt[b]; j < bJnt[b] + bJntNum[b]; j++) if (jType[j] === 3) dofs.push(jDof[j]);
      if (dofs.length !== 6) throw new Error(`contact: leg of site ${s} has ${dofs.length} hinge dofs, expected 6`);
      return dofs;
    });
    const trn = model.actuator_trnid as Int32Array;
    this.actDof = new Int32Array(model.nu);
    for (let a = 0; a < model.nu; a++) this.actDof[a] = jDof[trn[2 * a]];
    this.feet = footSites.map(() => ({ fz: 0, loaded: true, cop: [0, 0, 0] }));
  }

  dispose(): void {
    this.jacp.delete();
    this.jacr.delete();
    this.bias.delete();
    this.scratch.delete();
  }

  reset(): void {
    this.primed = false;
    this.qacc.fill(0);
    for (const f of this.feet) {
      f.fz = 0;
      f.loaded = true;
      f.cop = [0, 0, 0];
    }
  }

  /**
   * @param attitude IMU (= pelvis) to level-world quaternion (w,x,y,z), attitude filter
   * @param gyro     body angular velocity (rad/s, pelvis frame)
   * @param encQ     encoder angles, indexed like qpos
   * @param encV     reported joint velocities, indexed like qvel
   * @param accWorld estimated base linear acceleration, level-world frame (m/s^2), or null
   */
  update(dt: number, attitude: ArrayLike<number>, gyro: ArrayLike<number>, encQ: Float64Array, encV: Float64Array, accWorld: ArrayLike<number> | null = null): void {
    const m = this.model, sd = this.scratch, mj = this.mj;
    const q = sd.qpos as Float64Array, v = sd.qvel as Float64Array;
    q.set(encQ);
    q.set([0, 0, 0, attitude[0], attitude[1], attitude[2], attitude[3]], this.freeQ);
    v.set(encV);
    v.set([0, 0, 0, gyro[0], gyro[1], gyro[2]], this.freeV);
    mj.mj_kinematics(m, sd);
    mj.mj_comPos(m, sd);
    mj.mj_comVel(m, sd);
    if (this.inertia) {
      const qa = sd.qacc as Float64Array;
      for (let i = 0; i < m.nv; i++) {
        if (this.primed) this.qacc[i] += 0.3 * ((encV[i] - this.vPrev[i]) / dt - this.qacc[i]);
        this.vPrev[i] = encV[i];
      }
      this.primed = true;
      qa.set(this.qacc);
      qa.set([accWorld?.[0] ?? 0, accWorld?.[1] ?? 0, accWorld?.[2] ?? 0, 0, 0, 0], this.freeV);
    }
    mj.mj_rne(m, sd, this.inertia ? 1 : 0, this.bias);
    const bias = this.bias.GetView();
    // Reported motor torques (tau_est), noisy.
    const af = this.data.actuator_force as Float64Array;
    this.tau.fill(0);
    for (let a = 0; a < m.nu; a++) this.tau[this.actDof[a]] = af[a] + this.torqueNoise * this.randn();
    const nv = m.nv;
    const xm = sd.site_xmat as Float64Array;
    this.footSites.forEach((s, k) => {
      mj.mj_jacSite(m, sd, this.jacp, this.jacr, s);
      const Jp = this.jacp.GetView(), Jr = this.jacr.GetView();
      const D = this.legDofs[k];
      // A = J^T (6x6): row i = dof D[i]; columns: force xyz, torque xyz.
      const A = new Float64Array(36), b = new Float64Array(6);
      for (let i = 0; i < 6; i++) {
        const d = D[i];
        for (let r = 0; r < 3; r++) {
          A[i * 6 + r] = Jp[r * nv + d];
          A[i * 6 + 3 + r] = Jr[r * nv + d];
        }
        b[i] = bias[d] - this.tau[d];
      }
      const w = solve6(A, b);
      const f = this.feet[k];
      if (!w) return;
      const fz = w[2];
      f.fz += 0.5 * (fz - f.fz);
      if (f.loaded && f.fz < this.off) f.loaded = false;
      else if (!f.loaded && f.fz > this.on) f.loaded = true;
      // Centre of pressure on a level sole: torque about the site = r x F.
      if (f.fz > 20) {
        const rx = -w[4] / f.fz, ry = w[3] / f.fz;
        const R = xm.subarray(s * 9, s * 9 + 9);
        // world (level) -> foot frame, ignoring the small height component
        const lx = R[0] * rx + R[3] * ry, ly = R[1] * rx + R[4] * ry;
        const [x0, x1, yh] = this.sole;
        f.cop = [Math.min(x1, Math.max(x0, lx)), Math.min(yh, Math.max(-yh, ly)), 0];
      }
    });
  }
}

/** Solve a 6x6 system (row-major) by Gaussian elimination with partial pivoting. */
function solve6(A: Float64Array, b: Float64Array): Float64Array | null {
  const n = 6;
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(A[r * n + c]) > Math.abs(A[p * n + c])) p = r;
    if (Math.abs(A[p * n + c]) < 1e-9) return null;
    if (p !== c) {
      for (let k = 0; k < n; k++) [A[c * n + k], A[p * n + k]] = [A[p * n + k], A[c * n + k]];
      [b[c], b[p]] = [b[p], b[c]];
    }
    for (let r = c + 1; r < n; r++) {
      const f = A[r * n + c] / A[c * n + c];
      for (let k = c; k < n; k++) A[r * n + k] -= f * A[c * n + k];
      b[r] -= f * b[c];
    }
  }
  const x = new Float64Array(n);
  for (let r = n - 1; r >= 0; r--) {
    let s = b[r];
    for (let k = r + 1; k < n; k++) s -= A[r * n + k] * x[k];
    x[r] = s / A[r * n + r];
  }
  return x;
}
