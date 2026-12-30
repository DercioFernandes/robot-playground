/**
 * Base velocity estimator: what a real robot uses instead of a velocity sensor.
 *
 * A real G1 or Go2 has no sensor that measures its body's linear velocity (the
 * MJCF <velocimeter> is simulator-only). This is the usual leg-odometry + IMU
 * approach (as in legged_control and Unitree's state estimator):
 *
 *  1. Leg kinematics. A stance foot does not move in the world, so
 *       v_imu = -(omega x r + dr/dt),  r = foot position in the IMU frame,
 *     with r from forward kinematics of the encoder readings (SensorSuite).
 *  2. Stance without foot force sensors: the lowest feet along gravity carry
 *     the weight; a soft weight blends feet at nearly the same height.
 *  3. IMU fusion: the accelerometer (plus estimated gravity) predicts the
 *     velocity each IMU sample; the leg estimate corrects it.
 *
 * Every input is a sensor reading: noisy gyro/accelerometer, the attitude
 * filter's gravity direction and encoder kinematics. No simulator state.
 */

export interface EstimatorConfig {
  /** IMU site name (the policy's base_lin_vel frame). */
  imuSite: string;
  /** Foot contact-point site names. */
  feet: string[];
  /** Soft-stance width (m): feet within ~this height of the lowest foot share the weight. */
  stanceSigma?: number;
  /** Correction time constant (s): smaller trusts the legs more, larger trusts the IMU more. */
  tau?: number;
  /**
   * Ball-foot radius (m), 0 for flat feet. A ball foot rolls: its centre moves even
   * when the contact point is stuck, so the estimator tracks the contact point.
   */
  footRadius?: number;
  /**
   * Velocity-consistency gating (m/s, 0 = off). A foot whose leg-odometry velocity
   * disagrees with the IMU prediction by much more than this is not a stance foot
   * (it is landing heel-first and rolling, slipping, or lifting off a lower stair
   * step), so it loses its weight. Needed by gaits and terrain where the lowest
   * foot is not always the one carrying the robot.
   */
  consistencySigma?: number;
  /**
   * With gating: when even the best-agreeing foot disagrees with the IMU prediction,
   * shrink that sample's correction (Cauchy weight 1 / (1 + e^2 / 2 sigma^2)) rather
   * than snapping to it. Never zero, so a drifted estimate still recovers.
   */
  robustGain?: boolean;
  /** Attitude filter (SensorSuite, Mahony) proportional gain on the accelerometer error; default 1.0. */
  attitudeKp?: number;
  /** Attitude filter gyro-bias integral gain; default 0.03. */
  attitudeKi?: number;
  /** Remove the estimated body acceleration from the accelerometer before it corrects attitude. */
  attitudeAccComp?: boolean;
  /**
   * Stance from foot loads estimated from reported motor torques (src/sim/contact.ts)
   * instead of foot height, and leg odometry about each foot's centre of pressure
   * (so heel-to-toe roll is not read as body motion).
   */
  contactFromTorque?: boolean | ContactConfig;
  /**
   * With foot loads: hard stance gate (m/s, 0 = off). A loaded foot is a velocity
   * reference only if its leg-odometry velocity is within this of the IMU prediction.
   * When no foot passes, the IMU prediction runs alone (a flight phase), for at most
   * `stanceGateHold` s; after that every loaded foot counts again, so a drifted
   * estimate recovers. Needed on stair descents: the torque-based load lags lift-off
   * by 20-60 ms, and in the short flight phases (~20% of a descent) leg odometry then
   * followed a swinging foot, 0.6-1.2 m/s off, and the estimate lagged ~0.1 m/s.
   */
  stanceGate?: number;
  stanceGateHold?: number;
  /**
   * Flight detection from the accelerometer (m/s^2, 0 = off). When the specific force
   * along the estimated "up" drops below this, no foot can be carrying the body (the
   * trunk is close to free fall), so the leg-odometry correction is skipped for that
   * IMU sample and the IMU prediction runs alone, for at most `flightHold` s at a
   * time. Stair descents with the FPM gait have short flight phases (~10-20% of the
   * time, 60-160 ms each); the torque-based foot load lags lift-off by 20-60 ms, so
   * without this the leg odometry follows a swinging foot (0.6-1.2 m/s off). The
   * accelerometer has no such lag: on house descents, below 4 m/s^2 caught 87% of
   * the true flight samples and 4% of the contact samples (truth only to measure).
   */
  flightAcc?: number;
  flightHold?: number;
}

/** Per-foot contact from joint torques: stance weight (any scale) and contact point in the foot frame. */
export interface ContactInput {
  w: number[];
  c: V3[];
}

/** One foot from encoder kinematics: centre position and foot-frame rotation, both in the IMU frame. */
export interface FootKinematics {
  p: V3;
  /** Row-major 3x3, columns = foot (site) axes in the IMU frame. */
  R: ArrayLike<number>;
}

export type V3 = [number, number, number];
import type { ContactConfig } from './contact';

export const cross = (a: V3, b: V3): V3 => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];

export class BaseVelocityEstimator {
  private readonly sigma: number;
  private readonly tau: number;
  private readonly radius: number;
  private readonly consistency: number;
  private readonly robust: boolean;
  private prev: { p: V3; R: number[] }[] | null = null;
  /** Estimated linear velocity of the IMU, in the IMU frame (m/s). */
  readonly v = new Float64Array(3);
  /** Last leg-only estimate, for diagnostics. */
  readonly vLeg = new Float64Array(3);
  /** Per-foot leg-odometry velocity from the last step (IMU frame), for diagnostics. */
  vFootLast: V3[] = [];
  /** Stance weight per foot from the last step (sums to 1). */
  stance: number[] = [];
  /** Hard stance gate (m/s, 0 = off) and its longest hold (s), see EstimatorConfig. */
  gate: number;
  private readonly maxHold: number;
  private held = 0;
  /** IMU samples run on the IMU prediction alone since the last reset (diagnostics). */
  heldSteps = 0;
  /** Accelerometer flight threshold (m/s^2, 0 = off) and its longest hold (s), see EstimatorConfig. */
  flightAcc: number;
  flightHold: number;
  private flightT = 0;
  /** The last sample was treated as a flight phase (no leg correction). */
  flight = false;

  constructor(cfg: EstimatorConfig) {
    this.sigma = cfg.stanceSigma ?? 0.002;
    this.tau = cfg.tau ?? 0.06;
    this.radius = cfg.footRadius ?? 0;
    this.consistency = cfg.consistencySigma ?? 0;
    this.robust = !!cfg.robustGain && this.consistency > 0;
    this.gate = cfg.stanceGate ?? 0;
    this.maxHold = cfg.stanceGateHold ?? 0.3;
    this.flightAcc = cfg.flightAcc ?? 0;
    this.flightHold = cfg.flightHold ?? 0.25;
  }

  /** Robot was reset: it starts standing still. */
  reset(): void {
    this.heldSteps = 0;
    this.held = 0;
    this.flightT = 0;
    this.flight = false;
    this.v.fill(0);
    this.vLeg.fill(0);
    this.prev = null;
  }

  /**
   * One IMU sample.
   * @param omega   gyro reading (rad/s, IMU frame)
   * @param acc     accelerometer reading (specific force, m/s^2, IMU frame)
   * @param gravity unit gravity direction in the IMU frame (attitude filter)
   * @param feet    foot centres + orientations relative to the IMU (encoder kinematics)
   */
  step(dt: number, omega: V3, acc: V3, gravity: V3, feet: FootKinematics[], contact: ContactInput | null = null): void {
    const g = 9.81;
    const wxv = cross(omega, [this.v[0], this.v[1], this.v[2]]);
    for (let i = 0; i < 3; i++) this.v[i] += (acc[i] + g * gravity[i] - wxv[i]) * dt;

    // Flight phase: the trunk is near free fall, so no foot carries it. IMU only.
    this.flight = false;
    if (this.flightAcc > 0 && this.prev) {
      const fUp = -(acc[0] * gravity[0] + acc[1] * gravity[1] + acc[2] * gravity[2]);
      if (fUp < this.flightAcc && this.flightT < this.flightHold) {
        this.flightT += dt;
        this.heldSteps++;
        this.flight = true;
        this.prev = feet.map((f) => ({ p: [f.p[0], f.p[1], f.p[2]] as V3, R: Array.from(f.R) }));
        return;
      }
      if (fUp >= this.flightAcc) this.flightT = 0;
    }

    if (this.prev) {
      const depth = feet.map(({ p }) => p[0] * gravity[0] + p[1] * gravity[1] + p[2] * gravity[2]);
      const dMax = Math.max(...depth);
      const vFoot: V3[] = [];
      const rad = this.radius;
      feet.forEach((f, k) => {
        const pr = this.prev![k];
        // Contact point: centre + radius along gravity. Track that material point
        // (fixed in the foot frame) across the step, so rolling is not read as motion.
        const R = f.R;
        let off: V3 = [rad * gravity[0], rad * gravity[1], rad * gravity[2]];
        let loc: V3 = [
          R[0] * off[0] + R[3] * off[1] + R[6] * off[2],
          R[1] * off[0] + R[4] * off[1] + R[7] * off[2],
          R[2] * off[0] + R[5] * off[1] + R[8] * off[2],
        ];
        if (contact) {
          // centre of pressure (foot frame) -> IMU frame offset from the foot site
          loc = contact.c[k];
          off = [
            R[0] * loc[0] + R[1] * loc[1] + R[2] * loc[2],
            R[3] * loc[0] + R[4] * loc[1] + R[5] * loc[2],
            R[6] * loc[0] + R[7] * loc[1] + R[8] * loc[2],
          ];
        }
        const P = pr.R;
        const now: V3 = [f.p[0] + off[0], f.p[1] + off[1], f.p[2] + off[2]];
        const was: V3 = [
          pr.p[0] + P[0] * loc[0] + P[1] * loc[1] + P[2] * loc[2],
          pr.p[1] + P[3] * loc[0] + P[4] * loc[1] + P[5] * loc[2],
          pr.p[2] + P[6] * loc[0] + P[7] * loc[1] + P[8] * loc[2],
        ];
        const wr = cross(omega, now);
        vFoot[k] = [0, 1, 2].map((i) => -(wr[i] + (now[i] - was[i]) / dt)) as V3;
      });
      this.vFootLast = vFoot;
      // Stance: lowest feet along gravity; with gating, also feet that agree with the IMU.
      const c2 = 2 * this.consistency * this.consistency;
      let cw = contact?.w;
      if (contact && this.gate > 0) {
        const g2 = this.gate * this.gate;
        const ok = vFoot.map((e, k) => contact.w[k] > 0 && (e[0] - this.v[0]) ** 2 + (e[1] - this.v[1]) ** 2 + (e[2] - this.v[2]) ** 2 < g2);
        if (ok.some(Boolean)) {
          this.held = 0;
          cw = contact.w.map((x, k) => (ok[k] ? x : 0));
        } else if (this.held < this.maxHold) {
          // flight phase (or a foot slipping): no velocity reference this sample
          this.held += dt;
          this.heldSteps++;
          this.stance = feet.map(() => 0);
          this.prev = feet.map((f) => ({ p: [f.p[0], f.p[1], f.p[2]] as V3, R: Array.from(f.R) }));
          return;
        }
      }
      const loadSum = cw ? cw.reduce((a, b) => a + Math.max(0, b), 0) : 0;
      const logW = depth.map((d, k) => {
        let lw = loadSum > 0 ? Math.log(Math.max(0, cw![k]) / loadSum + 1e-6) : (d - dMax) / this.sigma;
        if (c2 > 0) {
          const e = vFoot[k];
          lw -= ((e[0] - this.v[0]) ** 2 + (e[1] - this.v[1]) ** 2 + (e[2] - this.v[2]) ** 2) / c2;
        }
        return lw;
      });
      const lMax = Math.max(...logW);
      const w = logW.map((l) => Math.exp(l - lMax));
      const wSum = w.reduce((a, b) => a + b, 0);
      this.stance = w.map((x) => x / wSum);
      const leg: V3 = [0, 0, 0];
      vFoot.forEach((e, k) => {
        for (let i = 0; i < 3; i++) leg[i] += this.stance[k] * e[i];
      });
      let k = Math.min(1, dt / this.tau);
      if (this.robust) {
        const e2 = (leg[0] - this.v[0]) ** 2 + (leg[1] - this.v[1]) ** 2 + (leg[2] - this.v[2]) ** 2;
        k /= 1 + e2 / c2;
      }
      for (let i = 0; i < 3; i++) {
        this.vLeg[i] = leg[i];
        this.v[i] += k * (leg[i] - this.v[i]);
      }
    }
    this.prev = feet.map((f) => ({ p: [f.p[0], f.p[1], f.p[2]] as V3, R: Array.from(f.R) }));
  }
}
