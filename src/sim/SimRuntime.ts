/**
 * SimRuntime: owns one MuJoCo model + data, the robot controller and the render
 * loop. It steps physics against wall-clock time with the policy at control_dt
 * (50 Hz for mjlab policies: 4 substeps of 5 ms), applies mouse perturbations,
 * and reports telemetry.
 */
import * as THREE from 'three';
import { SceneRenderer, mjToThree, threeToMj, type CameraMode, type RenderQuality } from '../render/SceneRenderer';
import type { ScenePalette } from '../render/materials';
import type { EyeMount } from '../config/catalog';
import type { EstimatorConfig } from './estimation';
import { Lidar, type LidarSpec } from './lidar';
import { RobotPerception } from '../nav/perception';
import { INDOOR_BAND, OUTDOOR_BAND } from '../nav/scan2d';
import { getMujoco, loadSceneModel, type MjData, type MjModel, type Mujoco, type SceneManifest } from './mujoco';
import { MujocoRobotController } from './RobotController';
import { ElevationMap } from './elevation';
import { CollisionGuard, GUARD_SPECS } from './guard';
import { TruthTerrain } from './foothold';
import type { SonicPilot } from './sonic/SonicPilot';
import type { RobotId, SimTelemetry } from './types';

export interface LoadOptions {
  sceneId: string;
  robotId: RobotId;
  policy: { onnx: string; config: string };
  palette: ScenePalette;
  background: number;
  /** Onboard camera mount for the "eye" camera mode. */
  eye?: EyeMount;
  estimator?: EstimatorConfig;
  lidar?: LidarSpec;
  /** Near-field depth camera (obstacle avoidance). */
  depth?: LidarSpec;
  latencyMs?: number;
  /** Outdoor scene (2D scan ground filter allows slopes). */
  outdoor?: boolean;
  onProgress?: (msg: string) => void;
}

interface Perturb {
  body: number;
  local: [number, number, number];
  target: [number, number, number];
}

const MAX_SIM_PER_FRAME = 0.05; // seconds; beyond this we fall behind real time

export class SimRuntime {
  readonly renderer: SceneRenderer;
  private mj: Mujoco | null = null;
  private model: MjModel | null = null;
  private data: MjData | null = null;
  controller: MujocoRobotController | null = null;
  scene: SceneManifest | null = null;
  private running = false;
  private paused = false;
  private raf = 0;
  private lastWall = 0;
  private budget = 0;
  private substep = 0;
  private decimation = 4;
  private perturb: Perturb | null = null;
  private fallenSince = -1;
  private loadToken = 0;
  private eye: { body: number; mount: EyeMount } | null = null;
  /** Onboard LiDAR (null if the robot has none). */
  lidar: Lidar | null = null;
  /** Onboard depth camera (null if none). */
  depth: Lidar | null = null;
  /** Elevation map from the depth camera, for perceptive policies (null otherwise). */
  elevation: ElevationMap | null = null;
  /**
   * Where a perceptive policy's terrain heights come from: 'sensor' (the elevation
   * map, the default) or 'truth' (ray casts against the scene; dev diagnosis only,
   * `?terrain=truth` on the dev server or setTerrainMode('truth') from a test script).
   */
  terrainMode: 'sensor' | 'truth' =
    import.meta.env.DEV && new URLSearchParams(location.search).get('terrain') === 'truth' ? 'truth' : 'sensor';
  /** LiDAR mapping / localization pipeline (null without LiDAR + sensors). */
  perception: RobotPerception | null = null;
  private perceptionListeners = new Set<() => void>();
  private simTime = 0;
  /** Sim seconds per wall second (mapping drives run faster than real time). */
  timeScale = 1;
  private lidarDt = 0;
  /** Seconds the robot may lie fallen before auto-reset. 0 disables. */
  autoResetAfter = 2.5;
  private stats = { frames: 0, steps: 0, controls: 0, simTime: 0, inference: 0, t0: performance.now() };
  telemetry: SimTelemetry = { simFps: 0, renderFps: 0, realtimeFactor: 1, inferenceMs: 0, policyHz: 0 };
  private listeners = new Set<() => void>();
  onFrame?: (dt: number) => void;
  /**
   * Runs before each policy step, in sim time (50 Hz): the classical navigator
   * sets the velocity command here, so it keeps pace with time scaling.
   */
  autopilot?: (simTime: number, dt: number) => void;
  /**
   * Collision guard on manual driving (src/sim/guard.ts). 'manual' (default): it
   * filters commands set outside `autopilot` (keyboard / joystick through onFrame);
   * the navigator and the agent have their own obstacle handling. 'always' also
   * filters autopilot commands (test harnesses that drive through autopilot but
   * stand in for a person); 'off' disables it.
   */
  commandGuard: 'manual' | 'always' | 'off' = 'manual';
  guard: CollisionGuard | null = null;
  /** controller.commandSeq after the last command the autopilot set. */
  private autoSeq = -1;

  /** Initial quality was reduced (touch / small screen): decor builds a lighter version. */
  private lowQuality: boolean;

  constructor(container: HTMLElement, quality: RenderQuality) {
    this.renderer = new SceneRenderer(container, quality);
    this.lowQuality = !quality.shadows;
    this.installPointer();
  }

  subscribe(fn: () => void): () => void {
    this.listeners.add(fn);
    return () => this.listeners.delete(fn);
  }

  private emit() {
    for (const l of this.listeners) l();
  }

  /** True once a robot + scene pair is fully loaded and running; false while a load is in flight. */
  get isLoaded(): boolean {
    return this.ready && !!this.model;
  }
  private ready = false;

  async load(opts: LoadOptions): Promise<void> {
    const token = ++this.loadToken;
    this.ready = false;
    this.stop();
    const mj = (this.mj ??= await getMujoco());
    const loaded = await loadSceneModel(mj, opts.sceneId, opts.robotId, opts.onProgress);
    if (token !== this.loadToken) {
      loaded.data.delete();
      loaded.model.delete();
      return;
    }
    this.disposeModel();
    this.model = loaded.model;
    this.data = loaded.data;
    this.scene = loaded.scene;
    const spawn = loaded.scene.spawn?.[opts.robotId];
    const ctl = new MujocoRobotController(opts.robotId, mj, this.model, this.data, spawn);
    if (opts.estimator) ctl.enableSensors(opts.estimator);
    if (opts.latencyMs !== undefined) ctl.actionDelaySteps = Math.round(opts.latencyMs / 1000 / this.model.opt.timestep);
    opts.onProgress?.('Loading policy');
    await ctl.loadPolicy(opts.policy.onnx, opts.policy.config);
    if (token !== this.loadToken) {
      ctl.dispose();
      return;
    }
    if (this.sonic && opts.robotId === 'g1') ctl.setSonic(this.sonic);
    this.controller = ctl;
    this.lidar = opts.lidar ? new Lidar(mj, this.model, this.data, opts.lidar) : null;
    if (this.lidar && ctl.sensors && opts.lidar) {
      const body = mj.mj_name2id(this.model, mj.mjtObj.mjOBJ_BODY.value, opts.lidar.body);
      this.perception = new RobotPerception(ctl.sensors, this.lidar, { body, pos: opts.lidar.pos, pitch: opts.lidar.pitch }, opts.outdoor ? OUTDOOR_BAND : INDOOR_BAND, opts.lidar.scanAccumulate ?? 1);
      if (opts.depth) {
        this.depth = new Lidar(mj, this.model, this.data, opts.depth, 0.2);
        const dBody = mj.mj_name2id(this.model, mj.mjtObj.mjOBJ_BODY.value, opts.depth.body);
        this.perception.attachDepth(this.depth, { body: dBody, pos: opts.depth.pos, pitch: opts.depth.pitch });
      } else this.perception.useLidarForObstacles({ body, pos: opts.lidar.pos, pitch: opts.lidar.pitch });
    }
    if (ctl.foothold && ctl.sensors && this.depth && opts.depth) {
      const dBody = mj.mj_name2id(this.model, mj.mjtObj.mjOBJ_BODY.value, opts.depth.body);
      this.elevation = new ElevationMap(ctl.sensors, ctl.foothold.frame, this.depth, { body: dBody, pos: opts.depth.pos, pitch: opts.depth.pitch });
    }
    const gspec = GUARD_SPECS[opts.robotId];
    if (gspec && ctl.sensors && this.lidar && opts.lidar) {
      const guard = new CollisionGuard(ctl.sensors, gspec);
      guard.attach(this.lidar, { body: mj.mj_name2id(this.model, mj.mjtObj.mjOBJ_BODY.value, opts.lidar.body), pos: opts.lidar.pos, pitch: opts.lidar.pitch });
      if (this.depth && opts.depth) guard.attach(this.depth, { body: mj.mj_name2id(this.model, mj.mjtObj.mjOBJ_BODY.value, opts.depth.body), pos: opts.depth.pos, pitch: opts.depth.pitch });
      this.guard = guard;
      ctl.commandFilter = (cmd) => {
        const manual = ctl.commandSeq !== this.autoSeq;
        if (this.commandGuard === 'always' || (this.commandGuard === 'manual' && manual)) guard.filter(cmd, this.simTime, ctl.stoppingDistance);
        else guard.state = { ...guard.state, limiting: false, scale: 1 };
      };
    }
    this.applyTerrainMode();
    for (const fn of this.perceptionListeners) fn();
    this.simTime = 0;
    this.decimation = Math.max(1, Math.round(ctl.getPolicyConfig()!.control_dt / this.model.opt.timestep));
    opts.onProgress?.('Building scene');
    this.renderer.build(mj, this.model, ctl.rootBodyId, opts.palette, opts.background);
    this.renderer.setLighting(loaded.scene, this.lowQuality);
    const eyeBody = opts.eye ? mj.mj_name2id(this.model, mj.mjtObj.mjOBJ_BODY.value, opts.eye.body) : -1;
    this.eye = opts.eye && eyeBody >= 0 ? { body: eyeBody, mount: opts.eye } : null;
    if (opts.eye && eyeBody < 0) console.warn(`eye camera body "${opts.eye.body}" not found`);
    this.renderer.sync(this.data, true);
    this.renderer.setCutawayRule(loaded.scene.cutaway ?? null);
    if (loaded.scene.props?.length) {
      opts.onProgress?.('Placing furniture');
      // props are decoration: a failed glTF must not block the sim
      await this.renderer.loadProps(opts.sceneId, loaded.scene.props).catch((e) => console.warn('props', e));
      if (token !== this.loadToken) return;
    }
    if (loaded.scene.decor?.length) {
      opts.onProgress?.('Planting the garden');
      await this.renderer
        .loadDecor(opts.sceneId, loaded.scene.decor, (x, y) => ctl.groundHeightAt(x, y, 30), this.lowQuality)
        .catch((e) => console.warn('decor', e));
      if (token !== this.loadToken) return;
    }
    this.renderer.captureReflections();
    const pose = ctl.getBasePose();
    this.frameRobot(pose.yaw);
    this.renderer.setCameraMode(this.renderer.getCameraMode(), this.focusPoint());
    this.ready = true;
    this.start();
    this.emit();
  }

  /** GEAR-SONIC pilot in use (G1 only); survives scene changes. */
  private sonic: SonicPilot | null = null;
  /** The pilot in control of the current robot, or null. */
  get activeSonic(): SonicPilot | null {
    return this.controller?.robotId === 'g1' ? this.sonic : null;
  }
  setSonic(pilot: SonicPilot | null): void {
    this.sonic?.stopClip();
    this.sonic = pilot;
    if (this.controller?.robotId === 'g1') this.controller.setSonic(pilot);
  }

  focusPoint(): THREE.Vector3 {
    if (!this.controller) return new THREE.Vector3();
    const p = this.controller.getBasePose().position;
    return mjToThree(p[0], p[1], p[2]);
  }

  setCameraMode(mode: CameraMode): void {
    this.renderer.setCameraMode(mode, this.focusPoint());
    if ((mode === 'follow' || mode === 'orbit') && this.controller) this.frameRobot(this.controller.getBasePose().yaw);
    if (mode === 'eye') this.updateEye();
    this.emit();
  }

  setPaused(p: boolean): void {
    this.paused = p;
    this.emit();
  }

  get isPaused(): boolean {
    return this.paused;
  }

  /** Choose the terrain source of a perceptive policy (see terrainMode). */
  setTerrainMode(mode: 'sensor' | 'truth'): void {
    this.terrainMode = mode;
    this.applyTerrainMode();
  }

  private applyTerrainMode(): void {
    const ctl = this.controller;
    if (!ctl?.foothold || !this.mj || !this.model || !this.data) return;
    if (this.terrainMode === 'truth') ctl.setTerrain(new TruthTerrain(this.mj, this.model, this.data, ctl.foothold.frame.body));
    else ctl.setTerrain(this.elevation);
  }

  reset(): void {
    this.controller?.reset();
    this.elevation?.reset();
    this.guard?.reset();
    this.perception?.onOperatorPose();
    this.perturb = null;
    this.fallenSince = -1;
    this.emit();
  }

  /** Teleport the robot (used by the temporary "teleport to floor" UI). */
  teleport(x: number, y: number, z: number, yaw: number): void {
    this.controller?.reset({ position: [x, y, z], yaw });
    this.elevation?.reset();
    this.guard?.reset();
    this.perception?.onOperatorPose();
    this.perturb = null;
    if (this.controller) this.frameRobot(yaw);
  }

  /** Put the camera behind the robot using the scene's framing. */
  frameRobot(yaw: number): void {
    const cam = this.scene?.camera;
    this.renderer.frameRobot(this.focusPoint(), yaw, cam?.distance ?? 3.2, cam?.height ?? 1.3);
  }

  private start(): void {
    this.running = true;
    this.lastWall = performance.now();
    this.budget = 0;
    this.substep = 0;
    const loop = async (now: number) => {
      if (!this.running) return;
      await this.frame(now);
      if (this.running) this.raf = requestAnimationFrame(loop);
    };
    this.raf = requestAnimationFrame(loop);
  }

  private stop(): void {
    this.running = false;
    cancelAnimationFrame(this.raf);
  }

  private async frame(now: number): Promise<void> {
    const { mj, model, data, controller } = this;
    if (!mj || !model || !data || !controller) return;
    const wallDt = Math.min((now - this.lastWall) / 1000, 0.25);
    this.lastWall = now;
    this.onFrame?.(wallDt);
    const dt = model.opt.timestep;
    let frameSim = 0;
    if (!this.paused) {
      this.budget += wallDt * this.timeScale;
      const maxSim = MAX_SIM_PER_FRAME * this.timeScale;
      if (this.budget > maxSim) this.budget = maxSim; // drop time we can't simulate
      while (this.budget >= dt) {
        if (this.substep % this.decimation === 0) {
          const seq = controller.commandSeq;
          this.autopilot?.(this.simTime, dt * this.decimation);
          if (controller.commandSeq !== seq) this.autoSeq = controller.commandSeq;
          await controller.controlStep();
          this.stats.controls++;
          this.stats.inference += controller.lastInferenceMs;
        }
        this.applyPerturbation();
        controller.physicsTick();
        mj.mj_step(model, data);
        controller.sensorStep(dt);
        this.substep++;
        this.stats.steps++;
        this.stats.simTime += dt;
        this.simTime += dt;
        frameSim += dt;
        this.budget -= dt;
        this.lidarDt += dt;
        if (this.lidarDt >= 0.02 - 1e-9) this.stepLidar();
      }
      this.autoReset(wallDt);
    }
    const odo = controller.sensors?.odom;
    if (odo) this.renderer.setOdomMarker(odo.x, odo.y, odo.z, odo.yaw);
    if (this.lidar && frameSim > 0) this.renderer.setLidarCloud(this.lidar.display, this.lidar.displayCount);
    this.renderer.sync(data);
    const eyeView = this.renderer.getCameraMode() === 'eye';
    if (eyeView || this.renderer.capturePending) this.updateEye();
    const cut = this.scene?.cutaway;
    // The onboard camera sees the real ceiling, so no cut-away in the eye view.
    if (cut) this.renderer.setCutawayHidden(!eyeView && controller.getBasePose().position[2] < cut.showAboveZ);
    const drag = this.perturb ? this.dragVisual() : null;
    this.renderer.render(this.focusPoint(), drag);
    this.stats.frames++;
    this.updateTelemetry(now);
  }

  /** Fire the LiDAR rays due since the last call (every 20 ms of sim time). */
  private stepLidar(): void {
    const dt = this.lidarDt;
    this.lidarDt = 0;
    if (!this.lidar) return;
    try {
      this.lidar.update(dt, this.simTime);
      this.depth?.update(dt, this.simTime);
    } catch (e) {
      // A sensor fault must not stop the robot: drop the LiDAR, keep simulating.
      console.error('LiDAR disabled:', e);
      this.guard?.dispose();
      this.guard = null;
      if (this.controller) this.controller.commandFilter = null;
      this.perception?.dispose();
      this.perception = null;
      this.lidar.dispose();
      this.lidar = null;
      this.depth?.dispose();
      this.depth = null;
    }
  }

  /** Place the onboard camera from the mount body's current pose. */
  private updateEye(): void {
    if (!this.eye || !this.data) return;
    const { body, mount } = this.eye;
    const pos = this.bodyToWorld(body, mount.pos);
    const c = Math.cos(mount.pitch), s = Math.sin(mount.pitch);
    const fwd = this.bodyDirToWorld(body, [c, 0, -s]);
    const up = this.bodyDirToWorld(body, [s, 0, c]);
    this.renderer.setEyePose(mjToThree(...pos), mjToThree(...fwd), mjToThree(...up), mount.hfov, mount.aspect);
  }

  private bodyDirToWorld(body: number, d: [number, number, number]): [number, number, number] {
    const xmat = this.data!.xmat as Float64Array;
    const r = body * 9;
    return [
      xmat[r] * d[0] + xmat[r + 1] * d[1] + xmat[r + 2] * d[2],
      xmat[r + 3] * d[0] + xmat[r + 4] * d[1] + xmat[r + 5] * d[2],
      xmat[r + 6] * d[0] + xmat[r + 7] * d[1] + xmat[r + 8] * d[2],
    ];
  }

  /** One JPEG frame from the onboard camera (null when the robot has none). */
  /** Read-only physics handles for presentation layers (audio). Null while loading. */
  physics(): { mj: Mujoco; model: MjModel; data: MjData } | null {
    return this.ready && this.mj && this.model && this.data ? { mj: this.mj, model: this.model, data: this.data } : null;
  }

  captureEye(width = 512): Promise<Blob | null> {
    if (!this.eye) return Promise.resolve(null);
    return this.renderer.captureEye(width);
  }

  get hasEye(): boolean {
    return !!this.eye;
  }

  private autoReset(wallDt: number) {
    const c = this.controller!;
    if (!c.isFallen() || this.autoResetAfter <= 0 || this.perturb) {
      this.fallenSince = -1;
      return;
    }
    this.fallenSince = this.fallenSince < 0 ? 0 : this.fallenSince + wallDt;
    if (this.fallenSince > this.autoResetAfter) {
      const p = c.getBasePose();
      // Stand up where it fell, on the same floor.
      c.reset({ position: [p.position[0], p.position[1], c.getSpawnHeightNear(p.position)], yaw: p.yaw, keepOdometry: true });
      this.fallenSince = -1;
    }
  }

  private updateTelemetry(now: number) {
    const s = this.stats;
    const el = (now - s.t0) / 1000;
    if (el < 0.5) return;
    this.telemetry = {
      simFps: s.steps / el,
      renderFps: s.frames / el,
      realtimeFactor: this.paused ? 1 : s.simTime / el,
      inferenceMs: s.controls ? s.inference / s.controls : 0,
      policyHz: s.controls / el,
    };
    this.stats = { frames: 0, steps: 0, controls: 0, simTime: 0, inference: 0, t0: now };
    this.emit();
  }

  // --- Perturbation (mouse drag) ---------------------------------------------

  private installPointer() {
    const el = this.renderer.domElement;
    let dragging = false;
    let anchorThree = new THREE.Vector3();
    el.addEventListener('pointerdown', (e) => {
      if (e.button !== 0 || !this.data || !this.model) return;
      const hit = this.renderer.pickRobot(e.clientX, e.clientY);
      if (!hit) return;
      e.preventDefault();
      e.stopImmediatePropagation();
      dragging = true;
      anchorThree = hit.point;
      this.renderer.controls.enabled = false;
      try {
        el.setPointerCapture(e.pointerId);
      } catch {
        /* pointer already gone (e.g. synthetic events); dragging still works via window move events */
      }
      const world = threeToMj(hit.point);
      this.perturb = { body: hit.body, local: this.worldToBody(hit.body, world), target: world };
      this.emit();
    }, { capture: true });
    el.addEventListener('pointermove', (e) => {
      if (!dragging || !this.perturb) return;
      const anchorNow = mjToThree(...this.bodyToWorld(this.perturb.body, this.perturb.local));
      const p = this.renderer.pointerOnPlane(e.clientX, e.clientY, anchorNow.lerp(anchorThree, 0));
      if (p) this.perturb.target = threeToMj(p);
    });
    const end = (e: PointerEvent) => {
      if (!dragging) return;
      dragging = false;
      this.perturb = null;
      if (this.data) (this.data.xfrc_applied as Float64Array).fill(0);
      this.renderer.controls.enabled = this.renderer.usesOrbitControls;
      if (el.hasPointerCapture?.(e.pointerId)) el.releasePointerCapture(e.pointerId);
      this.emit();
    };
    el.addEventListener('pointerup', end);
    el.addEventListener('pointercancel', end);
  }

  get isDragging(): boolean {
    return !!this.perturb;
  }

  private bodyToWorld(body: number, local: [number, number, number]): [number, number, number] {
    const xpos = this.data!.xpos as Float64Array;
    const xmat = this.data!.xmat as Float64Array;
    const r = body * 9, p = body * 3;
    return [
      xpos[p] + xmat[r] * local[0] + xmat[r + 1] * local[1] + xmat[r + 2] * local[2],
      xpos[p + 1] + xmat[r + 3] * local[0] + xmat[r + 4] * local[1] + xmat[r + 5] * local[2],
      xpos[p + 2] + xmat[r + 6] * local[0] + xmat[r + 7] * local[1] + xmat[r + 8] * local[2],
    ];
  }

  private worldToBody(body: number, w: [number, number, number]): [number, number, number] {
    const xpos = this.data!.xpos as Float64Array;
    const xmat = this.data!.xmat as Float64Array;
    const r = body * 9, p = body * 3;
    const d = [w[0] - xpos[p], w[1] - xpos[p + 1], w[2] - xpos[p + 2]];
    return [
      xmat[r] * d[0] + xmat[r + 3] * d[1] + xmat[r + 6] * d[2],
      xmat[r + 1] * d[0] + xmat[r + 4] * d[1] + xmat[r + 7] * d[2],
      xmat[r + 2] * d[0] + xmat[r + 5] * d[1] + xmat[r + 8] * d[2],
    ];
  }

  private prevAnchor: [number, number, number] | null = null;

  /** Spring-damper pull on the grabbed point, scaled by the robot's mass. */
  private applyPerturbation() {
    const data = this.data!, model = this.model!;
    const xfrc = data.xfrc_applied as Float64Array;
    if (!this.perturb) {
      this.prevAnchor = null;
      return;
    }
    const { body, local, target } = this.perturb;
    const a = this.bodyToWorld(body, local);
    const dt = model.opt.timestep;
    const v = this.prevAnchor ? [(a[0] - this.prevAnchor[0]) / dt, (a[1] - this.prevAnchor[1]) / dt, (a[2] - this.prevAnchor[2]) / dt] : [0, 0, 0];
    this.prevAnchor = a;
    const root = (model.body_rootid as Int32Array)[body];
    const mass = (model.body_subtreemass as Float64Array)[root];
    const k = 60 * mass, c = 2 * Math.sqrt(60) * mass * 0.5;
    const f = [0, 1, 2].map((i) => {
      const raw = k * (target[i] - a[i]) - c * v[i];
      const lim = 25 * mass;
      return Math.max(-lim, Math.min(lim, raw));
    });
    const com = (data.xipos as Float64Array).subarray(body * 3, body * 3 + 3);
    const r = [a[0] - com[0], a[1] - com[1], a[2] - com[2]];
    xfrc.fill(0);
    const o = body * 6;
    xfrc[o] = f[0]; xfrc[o + 1] = f[1]; xfrc[o + 2] = f[2];
    xfrc[o + 3] = r[1] * f[2] - r[2] * f[1];
    xfrc[o + 4] = r[2] * f[0] - r[0] * f[2];
    xfrc[o + 5] = r[0] * f[1] - r[1] * f[0];
  }

  private dragVisual() {
    const p = this.perturb!;
    return { anchorWorld: mjToThree(...this.bodyToWorld(p.body, p.local)), target: mjToThree(...p.target) };
  }

  private disposeModel() {
    this.guard?.dispose();
    this.guard = null;
    this.elevation?.dispose();
    this.elevation = null;
    this.perception?.dispose();
    this.perception = null;
    this.lidar?.dispose();
    this.lidar = null;
    this.depth?.dispose();
    this.depth = null;
    this.controller?.dispose();
    this.controller = null;
    this.data?.delete();
    this.model?.delete();
    this.data = null;
    this.model = null;
  }

  /** Raw handles for the localization ground-truth stub; read-only by convention. */
  get handles(): { mj: Mujoco; model: MjModel; data: MjData } | null {
    return this.mj && this.model && this.data ? { mj: this.mj, model: this.model, data: this.data } : null;
  }

  dispose(): void {
    this.loadToken++; // abandon any in-flight load
    this.stop();
    this.disposeModel();
    this.renderer.dispose();
    this.listeners.clear();
  }
}
