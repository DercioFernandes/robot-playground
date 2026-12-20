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
}

export type V3 = [number, number, number];

export const cross = (a: V3, b: V3): V3 => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];

export class BaseVelocityEstimator {
  private readonly sigma: number;
  private readonly tau: number;
  private prevR: V3[] | null = null;
  /** Estimated linear velocity of the IMU, in the IMU frame (m/s). */
  readonly v = new Float64Array(3);
  /** Last leg-only estimate, for diagnostics. */
  readonly vLeg = new Float64Array(3);
  /** Stance weight per foot from the last step (sums to 1). */
  stance: number[] = [];

  constructor(cfg: EstimatorConfig) {
    this.sigma = cfg.stanceSigma ?? 0.002;
    this.tau = cfg.tau ?? 0.06;
  }

  /** Robot was reset: it starts standing still. */
  reset(): void {
    this.v.fill(0);
    this.vLeg.fill(0);
    this.prevR = null;
  }

  /**
   * One IMU sample.
   * @param omega   gyro reading (rad/s, IMU frame)
   * @param acc     accelerometer reading (specific force, m/s^2, IMU frame)
   * @param gravity unit gravity direction in the IMU frame (attitude filter)
   * @param feet    foot positions relative to the IMU, IMU frame (encoder kinematics)
   */
  step(dt: number, omega: V3, acc: V3, gravity: V3, feet: V3[]): void {
    const g = 9.81;
    const wxv = cross(omega, [this.v[0], this.v[1], this.v[2]]);
    for (let i = 0; i < 3; i++) this.v[i] += (acc[i] + g * gravity[i] - wxv[i]) * dt;

    if (this.prevR) {
      const depth = feet.map((r) => r[0] * gravity[0] + r[1] * gravity[1] + r[2] * gravity[2]);
      const dMax = Math.max(...depth);
      const w = depth.map((d) => Math.exp((d - dMax) / this.sigma));
      const wSum = w.reduce((a, b) => a + b, 0);
      this.stance = w.map((x) => x / wSum);
      const leg: V3 = [0, 0, 0];
      feet.forEach((r, k) => {
        const p = this.prevR![k];
        const wr = cross(omega, r);
        for (let i = 0; i < 3; i++) leg[i] -= this.stance[k] * (wr[i] + (r[i] - p[i]) / dt);
      });
      const k = Math.min(1, dt / this.tau);
      for (let i = 0; i < 3; i++) {
        this.vLeg[i] = leg[i];
        this.v[i] += k * (leg[i] - this.v[i]);
      }
    }
    this.prevR = feet.map((r) => [r[0], r[1], r[2]] as V3);
  }
}
