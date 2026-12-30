/**
 * SensorSuite: the robot's only view of itself, as on hardware.
 *
 * The policy, the velocity estimator and (later) odometry and navigation read
 * this, never the simulator state:
 *
 *  - IMU: gyro + accelerometer at the physics rate (200 Hz), with white noise
 *    and a turn-on bias that changes on every reset. Values are in the range of
 *    a BMI088-class MEMS IMU datasheet.
 *  - Attitude: a Mahony complementary filter (gyro integration corrected by the
 *    accelerometer's gravity direction, with gyro-bias estimation). There is no
 *    magnetometer, so roll and pitch converge and yaw drifts, like the real robot.
 *  - Joint encoders: positions quantized to the encoder resolution with a little
 *    noise; velocities as the motor driver reports them (noisy).
 *  - Leg kinematics: foot positions relative to the IMU are computed by running
 *    MuJoCo forward kinematics on a scratch MjData from the encoder readings only.
 *  - Base velocity: BaseVelocityEstimator from all of the above.
 *  - Odometry: dead reckoning of the IMU position and heading from the attitude
 *    filter and the velocity estimate, starting from a known initial pose (like
 *    setting "2D pose estimate" in RViz). It drifts, as leg odometry does; a
 *    LiDAR localizer has to correct it.
 *
 * `mode = 'truth'` swaps every reading for the exact simulator value, for
 * comparison runs only.
 */
import type { MjData, MjModel, Mujoco } from './mujoco';
import { FootLoadEstimator } from './contact';
import { BaseVelocityEstimator, cross, type ContactInput, type EstimatorConfig, type FootKinematics, type V3 } from './estimation';

export interface SensorNoise {
  /** Gyro white noise, std per sample (rad/s). */
  gyro: number;
  /** Gyro bias left after the power-on standstill calibration, std (rad/s). */
  gyroBias: number;
  /** Accelerometer white noise, std per sample (m/s^2). */
  accel: number;
  /** Accelerometer residual bias after calibration, std (m/s^2). */
  accelBias: number;
  /** Encoder resolution (bits per revolution). */
  encoderBits: number;
  /** Encoder position noise, std (rad). */
  encoderNoise: number;
  /** Reported joint velocity noise, std (rad/s). */
  jointVelNoise: number;
}

/**
 * BMI088-class IMU at 200 Hz: gyro noise density ~0.014 deg/s/sqrt(Hz), accel
 * ~175 ug/sqrt(Hz). Gyro bias is what remains after the robot calibrates while
 * standing still at power-on (~0.09 deg/s, i.e. ~5 deg/min of heading drift). Encoder resolution and velocity noise are assumptions for
 * Unitree's joint motors (no public datasheet value).
 */
export const DEFAULT_SENSOR_NOISE: SensorNoise = {
  gyro: 0.003,
  gyroBias: 0.0015,
  accel: 0.02,
  accelBias: 0.05,
  encoderBits: 15,
  encoderNoise: 0.0002,
  jointVelNoise: 0.03,
};

export type SensorMode = 'real' | 'truth';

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

/** Rotate v by quaternion q (w,x,y,z). */
function qrot(q: number[], v: V3): V3 {
  const [w, x, y, z] = q;
  const t = cross([x, y, z], v).map((c) => 2 * c) as V3;
  const u = cross([x, y, z], t);
  return [v[0] + w * t[0] + u[0], v[1] + w * t[1] + u[1], v[2] + w * t[2] + u[2]];
}

export class SensorSuite {
  mode: SensorMode = 'real';
  readonly noise: SensorNoise;
  readonly estimator: BaseVelocityEstimator;
  /** Readings (IMU frame where applicable). */
  readonly gyro = new Float64Array(3);
  readonly accel = new Float64Array(3);
  /** Unit gravity direction in the IMU frame (attitude filter output). */
  readonly gravity = new Float64Array([0, 0, -1]);
  /** Encoder readings indexed like qpos / qvel (only robot joints are filled). */
  readonly encQ: Float64Array;
  readonly encV: Float64Array;
  /** Attitude estimate, IMU to world, (w,x,y,z). Yaw is relative to the start heading. */
  readonly attitude = [1, 0, 0, 0];
  /** Odometry: estimated IMU position (world frame, m) and heading (rad). */
  readonly odom = { x: 0, y: 0, z: 0, yaw: 0 };
  private yaw0 = 0;
  /** Distance travelled by the odometry (m), for drift-per-distance figures. */
  odomDistance = 0;

  private readonly randn: () => number;
  private gyroBias: V3 = [0, 0, 0];
  private accelBias: V3 = [0, 0, 0];
  private biasEst: V3 = [0, 0, 0];
  private readonly scratch: MjData;
  private readonly joints: { qadr: number; vadr: number }[];
  private readonly imuSite: number;
  private readonly footSites: number[];
  private readonly gyroAdr: number;
  private readonly accAdr: number;
  private readonly velAdr: number;
  private readonly freeQ: number;
  private readonly quantum: number;
  /** Foot kinematics (IMU frame) from the last step, and the foot contact radius. */
  private lastFeet: FootKinematics[] = [];
  private readonly footRadius: number;
  /** Mahony gains (EstimatorConfig attitudeKp / attitudeKi; public for tuning scripts). */
  kp = 1.0;
  ki = 0.03;
  /** Subtract the estimated body acceleration from the accelerometer before using it as "up". */
  accComp = false;
  /** Foot loads from motor torques (EstimatorConfig.contactFromTorque), else null. */
  readonly loads: FootLoadEstimator | null = null;
  /** Use the foot loads for stance (tuning scripts can turn it off). */
  useLoads = true;
  /** Stance weight = load^loadPower (sharper than linear: a lightly loaded, landing or
   * lifting foot moves and should count little). */
  loadPower = 1;
  private readonly accLin = new Float64Array(3);
  private readonly vPrev = new Float64Array(3);

  constructor(
    private readonly mj: Mujoco,
    private readonly model: MjModel,
    private readonly data: MjData,
    estimator: EstimatorConfig,
    rootBody: number,
    freeQposAdr: number,
    noise: Partial<SensorNoise> = {},
    seed = 12345,
  ) {
    this.noise = { ...DEFAULT_SENSOR_NOISE, ...noise };
    this.randn = makeGaussian(seed);
    this.quantum = (2 * Math.PI) / 2 ** this.noise.encoderBits;
    this.freeQ = freeQposAdr;
    this.estimator = new BaseVelocityEstimator(estimator);
    this.footRadius = estimator.footRadius ?? 0;
    this.kp = estimator.attitudeKp ?? 1.0;
    this.ki = estimator.attitudeKi ?? 0.03;
    this.accComp = !!estimator.attitudeAccComp;
    const id = (type: number, n: string, what: string) => {
      const i = mj.mj_name2id(model, type, n);
      if (i < 0) throw new Error(`Sensors: ${what} "${n}" not in model`);
      return i;
    };
    this.imuSite = id(mj.mjtObj.mjOBJ_SITE.value, estimator.imuSite, 'site');
    this.footSites = estimator.feet.map((f) => id(mj.mjtObj.mjOBJ_SITE.value, f, 'site'));
    const adr = model.sensor_adr as Int32Array;
    this.gyroAdr = adr[id(mj.mjtObj.mjOBJ_SENSOR.value, 'imu_ang_vel', 'sensor')];
    this.accAdr = adr[id(mj.mjtObj.mjOBJ_SENSOR.value, 'imu_lin_acc', 'sensor')];
    const vel = mj.mj_name2id(model, mj.mjtObj.mjOBJ_SENSOR.value, 'imu_lin_vel');
    this.velAdr = vel >= 0 ? adr[vel] : -1;
    // Every hinge/slide joint of the robot has an encoder.
    const jType = model.jnt_type as Int32Array;
    const jBody = model.jnt_bodyid as Int32Array;
    const rootOf = model.body_rootid as Int32Array;
    const qadr = model.jnt_qposadr as Int32Array;
    const vadr = model.jnt_dofadr as Int32Array;
    this.joints = [];
    for (let j = 0; j < model.njnt; j++) {
      if ((jType[j] === 2 || jType[j] === 3) && rootOf[jBody[j]] === rootBody) this.joints.push({ qadr: qadr[j], vadr: vadr[j] });
    }
    if (estimator.contactFromTorque) {
      let freeV = -1;
      for (let j = 0; j < model.njnt; j++) if ((model.jnt_qposadr as Int32Array)[j] === freeQposAdr) freeV = vadr[j];
      const cc = typeof estimator.contactFromTorque === 'object' ? estimator.contactFromTorque : {};
      this.loads = new FootLoadEstimator(mj, model, data, this.footSites, freeQposAdr, freeV, this.randn, cc);
    }
    this.encQ = new Float64Array(model.nq);
    this.encV = new Float64Array(model.nv);
    this.scratch = new mj.MjData(model);
    this.reset();
  }

  dispose(): void {
    this.loads?.dispose();
    this.scratch.delete();
  }

  /**
   * New power-on: new biases, level attitude, estimator at rest. The odometry
   * starts at the given initial pose (operator-provided, like RViz's pose estimate);
   * without one it starts at the IMU's current pose.
   */
  reset(initial?: { x: number; y: number; z: number; yaw: number }): void {
    const ip = this.imuSite * 3;
    const xp = this.data.site_xpos as Float64Array;
    const R = (this.data.site_xmat as Float64Array).subarray(this.imuSite * 9, this.imuSite * 9 + 9);
    const init = initial ?? { x: xp[ip], y: xp[ip + 1], z: xp[ip + 2], yaw: Math.atan2(R[3], R[0]) };
    Object.assign(this.odom, init);
    this.yaw0 = init.yaw;
    this.odomDistance = 0;
    const n = this.noise;
    const r = () => this.randn();
    this.gyroBias = [r() * n.gyroBias, r() * n.gyroBias, r() * n.gyroBias];
    this.accelBias = [r() * n.accelBias, r() * n.accelBias, r() * n.accelBias];
    this.biasEst = [0, 0, 0];
    this.accLin.fill(0);
    this.vPrev.fill(0);
    // The robot powers on standing upright; the filter refines roll/pitch from there.
    this.attitude.splice(0, 4, 1, 0, 0, 0);
    this.estimator.reset();
    this.loads?.reset();
    this.readEncoders();
    this.gravity.set([0, 0, -1]);
  }

  private readEncoders(): void {
    const q = this.data.qpos as Float64Array;
    const v = this.data.qvel as Float64Array;
    const real = this.mode === 'real';
    for (const { qadr, vadr } of this.joints) {
      this.encQ[qadr] = real ? Math.round((q[qadr] + this.noise.encoderNoise * this.randn()) / this.quantum) * this.quantum : q[qadr];
      this.encV[vadr] = real ? v[vadr] + this.noise.jointVelNoise * this.randn() : v[vadr];
    }
  }

  /** Foot centres + orientations relative to the IMU, IMU frame, by forward kinematics of the encoder readings. */
  private legKinematics(): FootKinematics[] {
    const sd = this.scratch;
    const q = sd.qpos as Float64Array;
    q.set([0, 0, 0, 1, 0, 0, 0], this.freeQ);
    for (const { qadr } of this.joints) q[qadr] = this.encQ[qadr];
    this.mj.mj_kinematics(this.model, sd);
    const xp = sd.site_xpos as Float64Array;
    const R = (sd.site_xmat as Float64Array).subarray(this.imuSite * 9, this.imuSite * 9 + 9);
    const ip = this.imuSite * 3;
    const xm = sd.site_xmat as Float64Array;
    const toImu = (d: number[]): V3 => [
      R[0] * d[0] + R[3] * d[1] + R[6] * d[2],
      R[1] * d[0] + R[4] * d[1] + R[7] * d[2],
      R[2] * d[0] + R[5] * d[1] + R[8] * d[2],
    ];
    return this.footSites.map((f) => {
      const p = toImu([xp[f * 3] - xp[ip], xp[f * 3 + 1] - xp[ip + 1], xp[f * 3 + 2] - xp[ip + 2]]);
      // Foot rotation in the IMU frame: R_imu^T R_foot (columns = foot axes).
      const F = xm.subarray(f * 9, f * 9 + 9);
      const c0 = toImu([F[0], F[3], F[6]]), c1 = toImu([F[1], F[4], F[7]]), c2 = toImu([F[2], F[5], F[8]]);
      return { p, R: [c0[0], c1[0], c2[0], c0[1], c1[1], c2[1], c0[2], c1[2], c2[2]] };
    });
  }

  /** Exact gravity direction in the IMU frame (truth mode only). */
  private trueGravity(): V3 {
    const R = (this.data.site_xmat as Float64Array).subarray(this.imuSite * 9, this.imuSite * 9 + 9);
    return [-R[6], -R[7], -R[8]];
  }

  /** Mahony attitude update from gyro + accelerometer. */
  private updateAttitude(dt: number): void {
    let a: ArrayLike<number> = this.accel;
    if (this.accComp) {
      // Body acceleration in the IMU frame from the velocity estimate: dv/dt + omega x v
      // (low-passed; the derivative of the estimate is noisy). Specific force minus it is -g.
      const v = this.estimator.v, om = this.gyro;
      const wxv = cross([om[0], om[1], om[2]], [v[0], v[1], v[2]]);
      for (let i = 0; i < 3; i++) {
        const al = (v[i] - this.vPrev[i]) / dt + wxv[i];
        this.accLin[i] += 0.1 * (al - this.accLin[i]);
        this.vPrev[i] = v[i];
      }
      a = [this.accel[0] - this.accLin[0], this.accel[1] - this.accLin[1], this.accel[2] - this.accLin[2]];
    }
    const an = Math.hypot(a[0], a[1], a[2]);
    // "Up" predicted by the current attitude, in the IMU frame: R^T [0,0,1].
    const [w, x, y, z] = this.attitude;
    const up: V3 = [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)];
    let e: V3 = [0, 0, 0];
    // Trust the accelerometer only when it reads close to 1 g (not mid-impact).
    if (an > 0.5 * 9.81 && an < 1.5 * 9.81) e = cross([a[0] / an, a[1] / an, a[2] / an], up);
    for (let i = 0; i < 3; i++) this.biasEst[i] += -this.ki * e[i] * dt;
    const om: V3 = [0, 0, 0];
    for (let i = 0; i < 3; i++) om[i] = this.gyro[i] - this.biasEst[i] + this.kp * e[i];
    // q <- q + 0.5 q (0, om) dt
    const dq = [
      -x * om[0] - y * om[1] - z * om[2],
      w * om[0] + y * om[2] - z * om[1],
      w * om[1] - x * om[2] + z * om[0],
      w * om[2] + x * om[1] - y * om[0],
    ];
    const qn = this.attitude.map((c, i) => c + 0.5 * dq[i] * dt);
    const n = Math.hypot(...qn);
    for (let i = 0; i < 4; i++) this.attitude[i] = qn[i] / n;
    const [w2, x2, y2, z2] = this.attitude;
    this.gravity[0] = -2 * (x2 * z2 - w2 * y2);
    this.gravity[1] = -2 * (y2 * z2 + w2 * x2);
    this.gravity[2] = -(1 - 2 * (x2 * x2 + y2 * y2));
  }

  /** One IMU sample, after each physics step. */
  step(dt: number): void {
    const s = this.data.sensordata as Float64Array;
    const real = this.mode === 'real';
    const n = this.noise;
    for (let i = 0; i < 3; i++) {
      this.gyro[i] = s[this.gyroAdr + i] + (real ? this.gyroBias[i] + n.gyro * this.randn() : 0);
      this.accel[i] = s[this.accAdr + i] + (real ? this.accelBias[i] + n.accel * this.randn() : 0);
    }
    this.readEncoders();
    if (real) this.updateAttitude(dt);
    else this.gravity.set(this.trueGravity());
    const g: V3 = [this.gravity[0], this.gravity[1], this.gravity[2]];
    this.lastFeet = this.legKinematics();
    let contact: ContactInput | null = null;
    if (this.loads && this.useLoads && real) {
      this.loads.update(dt, this.attitude, this.gyro, this.encQ, this.encV, null);
      const pw = this.loadPower;
      contact = { w: this.loads.feet.map((f) => (f.loaded ? Math.max(f.fz, 1) ** pw : 0)), c: this.loads.feet.map((f) => f.cop) };
    }
    this.estimator.step(dt, [this.gyro[0], this.gyro[1], this.gyro[2]], [this.accel[0], this.accel[1], this.accel[2]], g, this.lastFeet, contact);
    this.integrateOdometry(dt);
  }

  private integrateOdometry(dt: number): void {
    const v = this.estimator.v;
    const w = qrot(this.attitude, [v[0], v[1], v[2]]); // start-heading frame
    const c = Math.cos(this.yaw0), s = Math.sin(this.yaw0);
    const dx = (c * w[0] - s * w[1]) * dt, dy = (s * w[0] + c * w[1]) * dt;
    this.odom.x += dx;
    this.odom.y += dy;
    this.odom.z += w[2] * dt;
    this.odomDistance += Math.hypot(dx, dy);
    const [qw, qx, qy, qz] = this.attitude;
    this.odom.yaw = this.yaw0 + Math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz));
  }

  /** Evaluation only: odometry error against the true IMU pose (m, rad). */
  odomError(): { xy: number; yaw: number } {
    const ip = this.imuSite * 3;
    const xp = this.data.site_xpos as Float64Array;
    const R = (this.data.site_xmat as Float64Array).subarray(this.imuSite * 9, this.imuSite * 9 + 9);
    let dyaw = this.odom.yaw - Math.atan2(R[3], R[0]);
    dyaw = Math.atan2(Math.sin(dyaw), Math.cos(dyaw));
    return { xy: Math.hypot(this.odom.x - xp[ip], this.odom.y - xp[ip + 1]), yaw: dyaw };
  }

  /** Evaluation / debug overlays only: the true IMU pose (x, y, z, yaw). Never feed this to the robot. */
  trueImuPose(): { x: number; y: number; z: number; yaw: number } {
    const ip = this.imuSite * 3;
    const xp = this.data.site_xpos as Float64Array;
    const R = (this.data.site_xmat as Float64Array).subarray(this.imuSite * 9, this.imuSite * 9 + 9);
    return { x: xp[ip], y: xp[ip + 1], z: xp[ip + 2], yaw: Math.atan2(R[3], R[0]) };
  }

  /** Base linear velocity, IMU frame: the estimate, or the sim-only velocimeter in truth mode. */
  linVel(): ArrayLike<number> {
    if (this.mode === 'truth' && this.velAdr >= 0) {
      const s = this.data.sensordata as Float64Array;
      return s.subarray(this.velAdr, this.velAdr + 3);
    }
    return this.estimator.v;
  }

  /**
   * Pose of a sensor mounted on `body` (URDF origin `pos`, pitch `pitch`), in the
   * IMU frame, from forward kinematics of the encoder readings (the last step's).
   * On the G1 the LiDAR sits on the torso, which the waist joints move relative to
   * the pelvis IMU, so this changes as the robot walks. Returns R (row-major,
   * sensor axes to IMU axes) and t.
   */
  mountInImu(body: number, pos: V3, pitch: number): { R: number[]; t: V3 } {
    const sd = this.scratch;
    const xp = sd.site_xpos as Float64Array, xm = sd.site_xmat as Float64Array;
    const bp = sd.xpos as Float64Array, bm = sd.xmat as Float64Array;
    const I = xm.subarray(this.imuSite * 9, this.imuSite * 9 + 9);
    const B = bm.subarray(body * 9, body * 9 + 9);
    const i3 = this.imuSite * 3, b3 = body * 3;
    // Mount in world (scratch) coordinates.
    const mw: V3 = [
      bp[b3] + B[0] * pos[0] + B[1] * pos[1] + B[2] * pos[2],
      bp[b3 + 1] + B[3] * pos[0] + B[4] * pos[1] + B[5] * pos[2],
      bp[b3 + 2] + B[6] * pos[0] + B[7] * pos[1] + B[8] * pos[2],
    ];
    const d: V3 = [mw[0] - xp[i3], mw[1] - xp[i3 + 1], mw[2] - xp[i3 + 2]];
    const t: V3 = [
      I[0] * d[0] + I[3] * d[1] + I[6] * d[2],
      I[1] * d[0] + I[4] * d[1] + I[7] * d[2],
      I[2] * d[0] + I[5] * d[1] + I[8] * d[2],
    ];
    // R_sensor_in_body = Ry(pitch); R = I^T B Ry.
    const c = Math.cos(pitch), s = Math.sin(pitch);
    const Ry = [c, 0, s, 0, 1, 0, -s, 0, c];
    const BR = new Array<number>(9);
    for (let r = 0; r < 3; r++) for (let k = 0; k < 3; k++) BR[r * 3 + k] = B[r * 3] * Ry[k] + B[r * 3 + 1] * Ry[3 + k] + B[r * 3 + 2] * Ry[6 + k];
    const R = new Array<number>(9);
    for (let r = 0; r < 3; r++) for (let k = 0; k < 3; k++) R[r * 3 + k] = I[r] * BR[k] + I[3 + r] * BR[3 + k] + I[6 + r] * BR[6 + k];
    return { R, t };
  }

  /** Rotation from the IMU frame to the odometry frame (level, heading from odometry), row-major. */
  imuToOdomRotation(): number[] {
    const [w, x, y, z] = this.attitude;
    const A = [
      1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
      2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
      2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ];
    const c = Math.cos(this.yaw0), s = Math.sin(this.yaw0);
    return [
      c * A[0] - s * A[3], c * A[1] - s * A[4], c * A[2] - s * A[5],
      s * A[0] + c * A[3], s * A[1] + c * A[4], s * A[2] + c * A[5],
      A[6], A[7], A[8],
    ];
  }

  /**
   * Height of the floor under the robot relative to the IMU, along gravity (m,
   * negative): the stance-weighted foot contact points from leg kinematics.
   */
  floorBelowImu(): number {
    const st = this.estimator.stance;
    const g = this.gravity;
    let z = 0, wsum = 0, lowest = Infinity;
    this.lastFeet.forEach((f, k) => {
      // height along "up" (= -gravity), minus the foot's contact radius
      const h = -(g[0] * f.p[0] + g[1] * f.p[1] + g[2] * f.p[2]) - this.footRadius;
      lowest = Math.min(lowest, h);
      const w = st[k] ?? 0;
      z += w * h;
      wsum += w;
    });
    return wsum > 0.5 ? z / wsum : lowest === Infinity ? 0 : lowest;
  }

  /** Foot sites relative to the IMU from encoder kinematics (last IMU step). */
  feetInImu(): readonly FootKinematics[] {
    return this.lastFeet;
  }

  /** Attitude estimate applied to a vector in the IMU frame (for odometry). */
  imuToLevelWorld(v: V3): V3 {
    return qrot(this.attitude, v);
  }
}
