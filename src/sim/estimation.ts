/**
 * Base velocity estimator: what a real robot uses instead of a velocity sensor.
 *
 * A real G1 or Go2 has no sensor that measures its body's linear velocity. The
 * MJCF's <velocimeter> is a simulator-only reading, so policies that observe
 * base_lin_vel need an estimate on hardware. This is the usual leg-odometry +
 * IMU approach (as in legged_control and Unitree's own state estimator):
 *
 *  1. Leg kinematics. A foot in stance does not move in the world, so the base
 *     velocity follows from how that foot moves relative to the IMU:
 *       v_imu = -(omega x r + dr/dt),  r = foot position in the IMU frame.
 *     r comes from forward kinematics of the joint encoders only (the relative
 *     site positions MuJoCo computes do not depend on the true base pose).
 *  2. Stance detection without foot force sensors: the lowest feet along gravity
 *     carry the weight. A soft weight blends feet near the same height.
 *  3. IMU fusion. The accelerometer (plus gravity) predicts the velocity at the
 *     physics rate; the leg estimate corrects it (complementary filter).
 *
 * Inputs are the gyro and accelerometer readings with white noise and a constant
 * bias added (sensorNoise), the encoder-only kinematics, and the gravity direction
 * in the IMU frame. Ground truth is read only by `error()`, for evaluation.
 */
import type { MjData, MjModel, Mujoco } from './mujoco';

export interface EstimatorConfig {
  /** IMU site name (the policy's base_lin_vel frame). */
  imuSite: string;
  /** Foot contact-point site names. */
  feet: string[];
  /** Soft-stance width (m): feet within ~this height of the lowest foot share the weight. */
  stanceSigma?: number;
  /** Correction time constant (s): smaller trusts the legs more, larger trusts the IMU more. */
  tau?: number;
  /** Gyro / accelerometer white noise (std per sample) and bias range. Zero disables. */
  noise?: { gyro: number; accel: number; gyroBias: number; accelBias: number };
  seed?: number;
}

/** Roughly a consumer MEMS IMU like the ones in Unitree robots (per 5 ms sample). */
export const DEFAULT_IMU_NOISE = { gyro: 0.01, accel: 0.08, gyroBias: 0.005, accelBias: 0.05 };

type V3 = [number, number, number];

const cross = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];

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

export class BaseVelocityEstimator {
  private readonly imu: number;
  private readonly feet: number[];
  private readonly gyroAdr: number;
  private readonly accAdr: number;
  private readonly sigma: number;
  private readonly tau: number;
  private readonly noise: NonNullable<EstimatorConfig['noise']>;
  private readonly randn: () => number;
  private gyroBias: V3 = [0, 0, 0];
  private accelBias: V3 = [0, 0, 0];
  private prevR: V3[] | null = null;
  /** Estimated linear velocity of the IMU, in the IMU frame (m/s). */
  readonly v = new Float64Array(3);
  /** Last leg-only estimate, for diagnostics. */
  readonly vLeg = new Float64Array(3);
  /** Noisy gyro reading of the last step (what a real IMU reports). */
  readonly gyro = new Float64Array(3);

  constructor(
    mj: Mujoco,
    model: MjModel,
    private readonly data: MjData,
    cfg: EstimatorConfig,
  ) {
    const site = (n: string) => {
      const id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_SITE.value, n);
      if (id < 0) throw new Error(`Estimator: site "${n}" not in model`);
      return id;
    };
    const sensor = (n: string) => {
      const id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_SENSOR.value, n);
      if (id < 0) throw new Error(`Estimator: sensor "${n}" not in model`);
      return (model.sensor_adr as Int32Array)[id];
    };
    this.imu = site(cfg.imuSite);
    this.feet = cfg.feet.map(site);
    this.gyroAdr = sensor('imu_ang_vel');
    this.accAdr = sensor('imu_lin_acc');
    this.sigma = cfg.stanceSigma ?? 0.002;
    this.tau = cfg.tau ?? 0.06;
    this.noise = cfg.noise ?? DEFAULT_IMU_NOISE;
    this.randn = makeGaussian(cfg.seed ?? 12345);
    this.reset();
  }

  /** Robot was reset or teleported: velocity known to be ~zero, new sensor biases. */
  reset(): void {
    this.v.fill(0);
    this.vLeg.fill(0);
    this.prevR = null;
    const b = () => this.randn() * 0.5;
    this.gyroBias = [b() * this.noise.gyroBias, b() * this.noise.gyroBias, b() * this.noise.gyroBias];
    this.accelBias = [b() * this.noise.accelBias, b() * this.noise.accelBias, b() * this.noise.accelBias];
  }

  /** IMU-frame rotation (row-major, columns = IMU axes in world). */
  private imuMat(): Float64Array {
    return (this.data.site_xmat as Float64Array).subarray(this.imu * 9, this.imu * 9 + 9);
  }

  /** World vector into the IMU frame. */
  private toImu(w: V3): V3 {
    const R = this.imuMat();
    return [
      R[0] * w[0] + R[3] * w[1] + R[6] * w[2],
      R[1] * w[0] + R[4] * w[1] + R[7] * w[2],
      R[2] * w[0] + R[5] * w[1] + R[8] * w[2],
    ];
  }

  /**
   * One physics step. `gravityImu` is the unit gravity direction in the IMU frame
   * (from the attitude estimate; the policy already observes it as projected_gravity).
   */
  step(dt: number, gravityImu: V3): void {
    const s = this.data.sensordata as Float64Array;
    const n = this.noise;
    const omega: V3 = [0, 0, 0];
    const acc: V3 = [0, 0, 0];
    for (let i = 0; i < 3; i++) {
      omega[i] = s[this.gyroAdr + i] + this.gyroBias[i] + n.gyro * this.randn();
      acc[i] = s[this.accAdr + i] + this.accelBias[i] + n.accel * this.randn();
      this.gyro[i] = omega[i];
    }

    // Foot positions relative to the IMU, in the IMU frame (encoder kinematics only).
    const xp = this.data.site_xpos as Float64Array;
    const ip = this.imu * 3;
    const r: V3[] = this.feet.map((f) =>
      this.toImu([xp[f * 3] - xp[ip], xp[f * 3 + 1] - xp[ip + 1], xp[f * 3 + 2] - xp[ip + 2]]),
    );

    // Predict with the accelerometer: specific force + gravity, minus the frame's rotation.
    const g = 9.81;
    const wxv = cross(omega, [this.v[0], this.v[1], this.v[2]]);
    for (let i = 0; i < 3; i++) this.v[i] += (acc[i] + g * gravityImu[i] - wxv[i]) * dt;

    if (this.prevR) {
      // Soft stance weights: the lowest feet along gravity carry the robot.
      const depth = r.map((ri) => ri[0] * gravityImu[0] + ri[1] * gravityImu[1] + ri[2] * gravityImu[2]);
      const dMax = Math.max(...depth);
      const w = depth.map((d) => Math.exp((d - dMax) / this.sigma));
      const wSum = w.reduce((a, b) => a + b, 0);
      const leg: V3 = [0, 0, 0];
      r.forEach((ri, k) => {
        const p = this.prevR![k];
        const rdot: V3 = [(ri[0] - p[0]) / dt, (ri[1] - p[1]) / dt, (ri[2] - p[2]) / dt];
        const wr = cross(omega, ri);
        for (let i = 0; i < 3; i++) leg[i] -= (w[k] / wSum) * (wr[i] + rdot[i]);
      });
      const k = Math.min(1, dt / this.tau);
      for (let i = 0; i < 3; i++) {
        this.vLeg[i] = leg[i];
        this.v[i] += k * (leg[i] - this.v[i]);
      }
    }
    this.prevR = r;
  }

  /** Evaluation only: estimate minus the simulator's true IMU velocity (IMU frame). */
  error(trueVelocimeter: ArrayLike<number>): V3 {
    return [this.v[0] - trueVelocimeter[0], this.v[1] - trueVelocimeter[1], this.v[2] - trueVelocimeter[2]];
  }
}
