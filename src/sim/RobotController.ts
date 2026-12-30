/**
 * RobotController: the only surface the future navigation / agent layers talk to.
 *
 *   UI / AgentBridge -> NavigationService -> RobotController -> ONNX policy -> MuJoCo
 *
 * A controller wraps one robot in the live sim. It owns the velocity command, the
 * policy (observation builder + ONNX session + action mapping) and the robot's
 * state readout. It knows nothing about rendering or input devices.
 */
import { ObservationBuilder, rotateInverse, type ObservationContext } from './observations';
import type { MjData, MjModel, Mujoco } from './mujoco';
import { OnnxPolicy } from './policy';
import { loadFootholdRuntime, type FootholdRuntime, type TerrainHeights } from './foothold';
import type { EstimatorConfig } from './estimation';
import { SensorSuite, type SensorMode } from './sensors';
import { ARMATURE, DAMPING, EFFORT, STIFFNESS, type SonicState } from './sonic/core';
import type { SonicPilot } from './sonic/SonicPilot';
import type { BasePose, PolicyConfig, RobotId, RobotState, VelocityCommand } from './types';

export interface RobotController {
  readonly robotId: RobotId;
  /** Set the base-frame velocity command; values are clamped to the policy's ranges. */
  /**
   * `headingError` (rad, + = left) optionally says how far the robot still has to turn.
   * Planned controllers (SONIC) steer by it, because a yaw-rate loop closed around their
   * ~1 s reaction time weaves; velocity policies ignore it.
   */
  setVelocityCommand(vx: number, vy: number, yawRate: number, headingError?: number): void;
  getVelocityCommand(): VelocityCommand;
  /** How far the robot typically keeps going after a stop command (m). */
  readonly stoppingDistance: number;
  /** Reset to the spawn pose (or a given pose) with joints at the policy default. */
  /** keepOdometry: the robot got back up by itself, so its odometry carries on (no operator pose). */
  reset(pose?: { position?: [number, number, number]; yaw?: number; keepOdometry?: boolean }): void;
  getBasePose(): BasePose;
  getState(): RobotState;
  /** Load an ONNX policy plus its sidecar config (object, or URL of the JSON). */
  loadPolicy(onnxUrl: string, config: PolicyConfig | string): Promise<void>;
  /** Currently loaded policy config, or null. */
  getPolicyConfig(): PolicyConfig | null;
  /** Command limits from the policy (fallback: conservative defaults). */
  getCommandRanges(): { vx: [number, number]; vy: [number, number]; wz: [number, number] };
}

const DEFAULT_RANGES = { vx: [-0.8, 1.0], vy: [-0.4, 0.4], wz: [-0.8, 0.8] } as {
  vx: [number, number];
  vy: [number, number];
  wz: [number, number];
};

const clamp = (x: number, lo: number, hi: number) => Math.min(Math.max(x, lo), hi);

export function yawFromQuat(q: ArrayLike<number>): number {
  const [w, x, y, z] = [q[0], q[1], q[2], q[3]];
  return Math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z));
}

/** Per-joint motor model, in policy (= MuJoCo) joint order. */
interface MotorParams {
  stiffness: number[];
  damping: number[];
  effort: number[];
  armature: number[];
}

export class MujocoRobotController implements RobotController {
  private policy: OnnxPolicy | null = null;
  private obs: ObservationBuilder | null = null;
  private ctx: ObservationContext | null = null;
  private actIds: Int32Array = new Int32Array();
  private readonly command = new Float64Array(3);
  /** The command as last set; `command` is what the policy gets after `commandFilter`. */
  private readonly requested = new Float64Array(3);
  /** Counts setVelocityCommand calls (the runtime tells manual from autopilot commands with it). */
  commandSeq = 0;
  /**
   * Runs at the start of every control step on a copy of the requested command and
   * may limit it in place (the manual-driving collision guard, src/sim/guard.ts).
   */
  commandFilter: ((cmd: Float64Array) => void) | null = null;
  private headingError: number | null = null;
  private spawn: { position: [number, number, number]; yaw: number };
  private readonly freeQposAdr: number;
  private readonly freeDofAdr: number;
  private readonly rootBody: number;
  private readonly sensorAdr: Record<string, number> = {};
  private readonly homeKey: number;
  private fallen = false;
  lastInferenceMs = 0;
  /** Foothold prediction + terrain patches, for perceptive policies (null otherwise). */
  foothold: FootholdRuntime | null = null;
  /** When set, GEAR-SONIC drives the joints instead of the loaded policy. */
  private sonic: SonicPilot | null = null;
  private policyMotors: MotorParams | null = null;
  /** The robot's sensors: everything the policy observes comes from here. */
  sensors: SensorSuite | null = null;
  /**
   * Physics steps (5 ms each) between reading the sensors and the motors getting
   * the new targets: DDS transport + inference + motor command on hardware.
   * Set per robot from the catalog (`latencyMs`); 0 disables.
   */
  actionDelaySteps = 1;
  /** In-flight motor targets, oldest first (latency can exceed one control period). */
  private pending: { targets: Float64Array; due: number }[] = [];

  constructor(
    readonly robotId: RobotId,
    private readonly mj: Mujoco,
    private readonly model: MjModel,
    private readonly data: MjData,
    spawn?: { pos: [number, number, number]; yaw?: number },
  ) {
    const jntType = model.jnt_type as Int32Array;
    const free = Array.from(jntType).indexOf(0); // mjJNT_FREE
    if (free < 0) throw new Error('Robot has no free joint');
    this.freeQposAdr = (model.jnt_qposadr as Int32Array)[free];
    this.freeDofAdr = (model.jnt_dofadr as Int32Array)[free];
    this.rootBody = (model.jnt_bodyid as Int32Array)[free];
    for (const name of ['imu_lin_vel', 'imu_ang_vel']) {
      const id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_SENSOR.value, name);
      if (id >= 0) this.sensorAdr[name] = (model.sensor_adr as Int32Array)[id];
    }
    this.homeKey = mj.mj_name2id(model, mj.mjtObj.mjOBJ_KEY.value, 'home');
    const keyQ = model.key_qpos as Float64Array;
    const base = this.homeKey >= 0 ? this.homeKey * model.nq : -1;
    const homeZ = base >= 0 ? keyQ[base + this.freeQposAdr + 2] : 0.5;
    this.spawn = {
      position: spawn ? [spawn.pos[0], spawn.pos[1], spawn.pos[2] || homeZ] : [0, 0, homeZ],
      yaw: spawn?.yaw ?? 0,
    };
  }

  /** Build the sensor suite (IMU, attitude filter, encoders, velocity estimator). Call before loadPolicy. */
  enableSensors(cfg: EstimatorConfig): void {
    this.sensors?.dispose();
    this.sensors = new SensorSuite(this.mj, this.model, this.data, cfg, this.rootBody, this.freeQposAdr);
    if (this.ctx) this.ctx.sensors = this.sensors;
  }

  /** 'real' (default): noisy sensors + estimators. 'truth': exact sim state, for comparison only. */
  setSensorMode(mode: SensorMode): void {
    if (this.sensors) this.sensors.mode = mode;
  }

  getSensorMode(): SensorMode {
    return this.sensors?.mode ?? 'truth';
  }

  /** Called by the runtime after every physics step (IMU rate). */
  sensorStep(dt: number): void {
    this.sensors?.step(dt);
  }

  get rootBodyId(): number {
    return this.rootBody;
  }

  setSpawn(position: [number, number, number], yaw = 0): void {
    this.spawn = { position, yaw };
  }

  async loadPolicy(onnxUrl: string, config: PolicyConfig | string): Promise<void> {
    const cfg: PolicyConfig = typeof config === 'string' ? await (await fetch(config)).json() : config;
    if (cfg.format !== 'robot-playground/policy@1') throw new Error(`Unknown policy format ${cfg.format}`);
    const policy = await OnnxPolicy.load(onnxUrl, cfg);
    const { mj, model } = this;
    const nameId = (type: number, n: string) => {
      const id = mj.mj_name2id(model, type, n);
      if (id < 0) throw new Error(`Policy joint "${n}" not in model`);
      return id;
    };
    const jIds = cfg.joint_names.map((n) => nameId(mj.mjtObj.mjOBJ_JOINT.value, n));
    const qposAdr = Int32Array.from(jIds, (j) => (model.jnt_qposadr as Int32Array)[j]);
    const dofAdr = Int32Array.from(jIds, (j) => (model.jnt_dofadr as Int32Array)[j]);
    // Actuators are named after their joints (tools/model-prep/robots.py).
    this.actIds = Int32Array.from(cfg.joint_names, (n) => nameId(mj.mjtObj.mjOBJ_ACTUATOR.value, n));
    if (cfg.stiffness && cfg.damping) {
      const gain = model.actuator_gainprm as Float64Array;
      const bias = model.actuator_biasprm as Float64Array;
      const NG = gain.length / model.nu;
      const NB = bias.length / model.nu;
      this.actIds.forEach((a, i) => {
        gain[a * NG] = cfg.stiffness![i];
        bias[a * NB + 1] = -cfg.stiffness![i];
        bias[a * NB + 2] = -cfg.damping![i];
      });
    }
    // Perceptive policy: FPM weights sit next to the policy JSON.
    const foothold = cfg.foothold
      ? await loadFootholdRuntime(cfg.foothold, new URL(onnxUrl, location.href).href, mj, model, this.data, this.rootBody, this.sensors)
      : null;
    this.foothold?.setTerrain(null);
    this.foothold = foothold;
    this.policy?.dispose();
    this.policy = policy;
    this.obs = new ObservationBuilder(cfg);
    this.ctx = {
      model,
      data: this.data,
      cfg,
      qposAdr,
      dofAdr,
      defaultJointPos: Float64Array.from(cfg.default_joint_pos),
      lastAction: new Float32Array(cfg.action_dim),
      command: this.command,
      freeQposAdr: this.freeQposAdr,
      freeDofAdr: this.freeDofAdr,
      sensorAdr: this.sensorAdr,
    };
    this.ctx.sensors = this.sensors ?? undefined;
    this.ctx.foothold = foothold ?? undefined;
    this.reset();
  }

  /** Terrain heights for a perceptive policy (no-op for blind ones); null = assume flat floor. */
  setTerrain(t: TerrainHeights | null): void {
    this.foothold?.setTerrain(t);
  }

  /** Switch between GEAR-SONIC and the loaded policy, with the motor model each was trained on. */
  setSonic(pilot: SonicPilot | null): void {
    if (!this.ctx) throw new Error('Load a policy first');
    if (pilot) {
      this.policyMotors ??= this.readMotors();
      const p = this.sonicToPolicy();
      this.writeMotors({ stiffness: p(STIFFNESS), damping: p(DAMPING), effort: p(EFFORT), armature: p(ARMATURE) });
      pilot.reset();
    } else if (this.policyMotors) {
      this.writeMotors(this.policyMotors);
      this.ctx.lastAction.fill(0);
      this.obs?.reset();
    }
    this.sonic = pilot;
  }

  /**
   * SONIC works in MuJoCo joint order (robot.xml); the loaded policy may not (FPM uses
   * Isaac Lab order). mjOrder[k] = index, in the policy's joint list, of the k-th joint in
   * MuJoCo order (sorted by qpos address).
   */
  private mjOrder(): number[] {
    const adr = this.ctx!.qposAdr;
    return Array.from(adr.keys()).sort((a, b) => adr[a] - adr[b]);
  }

  /** Reorder a MuJoCo-order array (SONIC) into the policy's joint order. */
  private sonicToPolicy(): (mj: ArrayLike<number>) => number[] {
    const order = this.mjOrder();
    return (mj) => {
      const out = new Array<number>(order.length);
      order.forEach((pi, k) => (out[pi] = mj[k]));
      return out;
    };
  }

  private readMotors(): MotorParams {
    const { model } = this;
    const bias = model.actuator_biasprm as Float64Array, force = model.actuator_forcerange as Float64Array;
    const arm = model.dof_armature as Float64Array;
    const NB = bias.length / model.nu;
    const ids = Array.from(this.actIds);
    return {
      stiffness: ids.map((a) => -bias[a * NB + 1]),
      damping: ids.map((a) => -bias[a * NB + 2]),
      effort: ids.map((a) => force[a * 2 + 1]),
      armature: Array.from(this.ctx!.dofAdr, (d) => arm[d]),
    };
  }

  private writeMotors(m: MotorParams): void {
    const { model } = this;
    const gain = model.actuator_gainprm as Float64Array, bias = model.actuator_biasprm as Float64Array;
    const force = model.actuator_forcerange as Float64Array, arm = model.dof_armature as Float64Array;
    const NG = gain.length / model.nu, NB = bias.length / model.nu;
    this.actIds.forEach((a, i) => {
      gain[a * NG] = m.stiffness[i];
      bias[a * NB + 1] = -m.stiffness[i];
      bias[a * NB + 2] = -m.damping[i];
      force[a * 2] = -m.effort[i];
      force[a * 2 + 1] = m.effort[i];
      arm[this.ctx!.dofAdr[i]] = m.armature[i];
    });
  }

  private sonicState(): SonicState {
    const order = this.mjOrder();
    const qposAdr = order.map((i) => this.ctx!.qposAdr[i]);
    const dofAdr = order.map((i) => this.ctx!.dofAdr[i]);
    const s = this.sensors;
    const real = s?.mode === 'real';
    const q = real ? s.encQ : (this.data.qpos as Float64Array);
    const v = real ? s.encV : (this.data.qvel as Float64Array);
    const quat = real ? s.attitude : Array.from((this.data.qpos as Float64Array).subarray(this.freeQposAdr + 3, this.freeQposAdr + 7));
    return {
      quat,
      gravity: real ? s.gravity : rotateInverse(quat, [0, 0, -1]),
      gyro: real ? s.gyro : Array.from((this.data.qvel as Float64Array).subarray(this.freeDofAdr + 3, this.freeDofAdr + 6)),
      q: qposAdr.map((a) => q[a]),
      dq: dofAdr.map((a) => v[a]),
    };
  }

  getPolicyConfig(): PolicyConfig | null {
    return this.policy?.cfg ?? null;
  }

  getCommandRanges() {
    return this.policy?.cfg.command.ranges ?? DEFAULT_RANGES;
  }

  setVelocityCommand(vx: number, vy: number, yawRate: number, headingError?: number): void {
    this.headingError = headingError ?? null;
    const r = this.getCommandRanges();
    this.requested[0] = clamp(vx, r.vx[0], r.vx[1]);
    this.requested[1] = clamp(vy, r.vy[0], r.vy[1]);
    this.requested[2] = clamp(yawRate, r.wz[0], r.wz[1]);
    // With a filter, `command` (what getVelocityCommand reports) is updated at the next control step.
    if (!this.commandFilter) this.command.set(this.requested);
    this.commandSeq++;
  }

  get stoppingDistance(): number {
    // SONIC finishes its step before standing: 0.1-0.25 m in the house.
    return this.sonic ? 0.15 : 0;
  }

  getVelocityCommand(): VelocityCommand {
    return { vx: this.command[0], vy: this.command[1], yawRate: this.command[2] };
  }

  reset(pose?: { position?: [number, number, number]; yaw?: number; keepOdometry?: boolean }): void {
    const { mj, model, data } = this;
    const odom = pose?.keepOdometry && this.sensors ? { ...this.sensors.odom } : undefined;
    if (this.homeKey >= 0) mj.mj_resetDataKeyframe(model, data, this.homeKey);
    else mj.mj_resetData(model, data);
    const p = pose?.position ?? this.spawn.position;
    const yaw = pose?.yaw ?? this.spawn.yaw;
    const q = data.qpos as Float64Array;
    const a = this.freeQposAdr;
    q[a] = p[0];
    q[a + 1] = p[1];
    q[a + 2] = p[2];
    q[a + 3] = Math.cos(yaw / 2);
    q[a + 4] = 0;
    q[a + 5] = 0;
    q[a + 6] = Math.sin(yaw / 2);
    if (this.ctx) {
      const ctrl = data.ctrl as Float64Array;
      this.ctx.qposAdr.forEach((adr, i) => {
        q[adr] = this.ctx!.defaultJointPos[i];
        ctrl[this.actIds[i]] = this.ctx!.defaultJointPos[i];
      });
      this.ctx.lastAction.fill(0);
    }
    (data.qvel as Float64Array).fill(0);
    (data.xfrc_applied as Float64Array).fill(0);
    this.pending = [];
    this.obs?.reset();
    this.sonic?.reset();
    this.fallen = false;
    mj.mj_forward(model, data);
    this.sensors?.reset(odom);
  }

  /** Called by the runtime once per control period (before the physics substeps). */
  async controlStep(): Promise<void> {
    if (!this.policy || !this.obs || !this.ctx) return;
    if (this.commandFilter) {
      this.command.set(this.requested);
      this.commandFilter(this.command);
    }
    if (this.sonic) {
      const t = performance.now();
      const mjTargets = await this.sonic.step(this.sonicState(), this.command, this.headingError);
      this.lastInferenceMs = performance.now() - t;
      const targets = Float64Array.from(this.sonicToPolicy()(mjTargets));
      this.pending.push({ targets, due: this.actionDelaySteps });
      this.applyDueTargets();
      this.updateFallen();
      return;
    }
    const obs = this.obs.build(this.ctx);
    const t0 = performance.now();
    const action = await this.policy.run(obs);
    this.lastInferenceMs = performance.now() - t0;
    const cfg = this.policy.cfg;
    const targets = new Float64Array(cfg.action_dim);
    for (let i = 0; i < cfg.action_dim; i++) {
      this.ctx.lastAction[i] = action[i];
      targets[i] = cfg.default_joint_pos[i] + cfg.action_scale[i] * action[i];
    }
    this.pending.push({ targets, due: this.actionDelaySteps });
    this.applyDueTargets();
    this.updateFallen();
  }

  /** Called by the runtime before every physics step: deliver targets whose latency has passed. */
  physicsTick(): void {
    // Apply first, then count down: with delay N, N physics steps still run on the old targets.
    this.applyDueTargets();
    for (const p of this.pending) p.due--;
  }

  private applyDueTargets(): void {
    const ctrl = this.data.ctrl as Float64Array;
    while (this.pending.length && this.pending[0].due <= 0) {
      this.pending.shift()!.targets.forEach((t, i) => (ctrl[this.actIds[i]] = t));
    }
  }

  private updateFallen(): void {
    const q = this.data.qpos as Float64Array;
    const quat = q.subarray(this.freeQposAdr + 3, this.freeQposAdr + 7);
    const up = rotateInverse(quat, [0, 0, 1])[2];
    // Ground height varies on stairs and terrain, so tilt is the fall signal.
    this.fallen = up < 0.45;
  }

  isFallen(): boolean {
    return this.fallen;
  }

  /** Base height of the home pose above the ground (m). */
  get standHeight(): number {
    const keyQ = this.model.key_qpos as Float64Array;
    return this.homeKey >= 0 ? keyQ[this.homeKey * this.model.nq + this.freeQposAdr + 2] : 0.5;
  }

  /**
   * World z of the first static surface below (x, y, fromZ), ignoring the robot
   * (scene geoms live in groups 0-1; robot visuals are group 2, collisions group 3).
   */
  groundHeightAt(x: number, y: number, fromZ: number): number | null {
    const d = this.mj.mj_ray(this.model, this.data, [x, y, fromZ], [0, 0, -1], [1, 1, 0, 0, 0, 0], true, -1, null, null);
    return d >= 0 ? fromZ - d : null;
  }

  /** Spawn height (base z) for standing at (x, y) on the surface just below `near`. */
  getSpawnHeightNear(near: [number, number, number]): number {
    const g = this.groundHeightAt(near[0], near[1], near[2] + 0.4);
    return (g ?? 0) + this.standHeight + 0.02;
  }

  getBasePose(): BasePose {
    const q = this.data.qpos as Float64Array;
    const a = this.freeQposAdr;
    const quat: [number, number, number, number] = [q[a + 3], q[a + 4], q[a + 5], q[a + 6]];
    return { position: [q[a], q[a + 1], q[a + 2]], quaternion: quat, yaw: yawFromQuat(quat) };
  }

  getState(): RobotState {
    const pose = this.getBasePose();
    const v = this.data.qvel as Float64Array;
    const d = this.freeDofAdr;
    // Free joint: qvel[0:3] is world-frame linear velocity, qvel[3:6] body-frame angular velocity.
    const lin = rotateInverse(pose.quaternion, [v[d], v[d + 1], v[d + 2]]);
    const cfg = this.policy?.cfg;
    const q = this.data.qpos as Float64Array;
    return {
      robot: this.robotId,
      pose,
      linearVelocityBase: lin,
      angularVelocityBase: [v[d + 3], v[d + 4], v[d + 5]],
      command: this.getVelocityCommand(),
      jointNames: cfg?.joint_names ?? [],
      jointPositions: this.ctx ? Array.from(this.ctx.qposAdr, (a) => q[a]) : [],
      jointVelocities: this.ctx ? Array.from(this.ctx.dofAdr, (a) => v[a]) : [],
      fallen: this.fallen,
      simTime: this.data.time,
      estimate: this.sensors ? this.estimateState(this.sensors) : undefined,
    };
  }

  private estimateState(s: SensorSuite): NonNullable<RobotState['estimate']> {
    const ev = s.linVel(), g = s.gyro, e = s.odomError();
    return {
      linearVelocity: [ev[0], ev[1], ev[2]],
      angularVelocity: [g[0], g[1], g[2]],
      odom: { x: s.odom.x, y: s.odom.y, yaw: s.odom.yaw },
      odomError: { xy: e.xy, yawDeg: (e.yaw * 180) / Math.PI },
      odomDistance: s.odomDistance,
    };
  }

  dispose(): void {
    this.policy?.dispose();
    this.sensors?.dispose();
    this.policy = null;
  }
}
