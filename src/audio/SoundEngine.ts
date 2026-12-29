/**
 * Scene audio: a recorded ambience bed, synthesized positional loops (hums, water, machines),
 * footsteps per floor surface, servo whine, a shop door chime and fireworks. The listener is the robot
 * (what its microphones would hear). Off by default; browsers only start audio after a click.
 * Presentation only: nothing here feeds back into the sim or the controllers.
 */
import type { SimRuntime } from '../sim/SimRuntime';
import { baseUrl } from '../sim/mujoco';
import { FootstepDetector } from './footsteps';
import { SCENE_AUDIO, type SceneAudio } from './sceneAudio';
import { fireworkAudio } from '../render/decor/fireworks';
import { boomSound, crackleSound, launchSound } from './fireworksSound';
import { birds, crossing, distantTrain, doorChime, footstep, hum, insects, machine, motorWhine, water, waves, type Loop } from './synth';

const SPEED_OF_SOUND = 343;

export class SoundEngine {
  private ctx: AudioContext | null = null;
  private master: GainNode | null = null;
  private sceneBus: GainNode | null = null;
  private loops: Loop[] = [];
  private ambience: AudioBufferSourceNode | null = null;
  private whine: Loop | null = null;
  private feet: FootstepDetector | null = null;
  private sceneId = '';
  private cfg: SceneAudio = {};
  private physicsKey: unknown = null;
  private lastRegion: string | null = null;
  private token = 0;
  /** fireworks: per-scene bus with an indoor muffle filter and a hill echo */
  private fw: { bus: GainNode; muffle: BiquadFilterNode } | null = null;
  enabled = false;
  volume = 0.7;
  /** debug counters (footsteps per surface, chimes) */
  readonly stats = { steps: {} as Record<string, number>, chimes: 0, feet: 0, launches: 0, bursts: 0 };

  /** Must run from a user gesture (click) the first time. */
  async setEnabled(on: boolean): Promise<void> {
    this.enabled = on;
    if (on) {
      if (!this.ctx) {
        this.ctx = new AudioContext({ latencyHint: 'playback' });
        this.master = this.ctx.createGain();
        // soft limiter so stacked footsteps + chime never clip
        const lim = this.ctx.createDynamicsCompressor();
        lim.threshold.value = -10;
        lim.knee.value = 6;
        lim.ratio.value = 8;
        lim.attack.value = 0.003;
        lim.release.value = 0.2;
        this.master.connect(lim).connect(this.ctx.destination);
      }
      await this.ctx.resume();
      this.master!.gain.setTargetAtTime(this.volume, this.ctx.currentTime, 0.1);
      if (this.sceneId && !this.sceneBus) this.startScene();
    } else if (this.ctx) {
      this.master!.gain.setTargetAtTime(0, this.ctx.currentTime, 0.05);
      const ctx = this.ctx;
      window.setTimeout(() => {
        if (!this.enabled && ctx.state === 'running') void ctx.suspend();
      }, 300);
    }
  }

  setVolume(v: number): void {
    this.volume = v;
    if (this.ctx && this.master && this.enabled) this.master.gain.setTargetAtTime(v, this.ctx.currentTime, 0.05);
  }

  /** Call when a scene starts loading; sounds start once audio is on. */
  setScene(sceneId: string): void {
    if (sceneId === this.sceneId) return;
    this.stopScene();
    this.sceneId = sceneId;
    this.cfg = SCENE_AUDIO[sceneId] ?? {};
    this.feet = null;
    this.physicsKey = null;
    this.lastRegion = null;
    if (this.enabled && this.ctx) this.startScene();
  }

  private stopScene(): void {
    this.token++;
    for (const l of this.loops) l.stop();
    this.loops = [];
    this.whine?.stop();
    this.whine = null;
    try {
      this.ambience?.stop();
    } catch {
      /* never started */
    }
    this.ambience = null;
    this.fw = null;
    fireworkAudio.events.length = 0;
    if (this.sceneBus && this.ctx) {
      const bus = this.sceneBus;
      bus.gain.setTargetAtTime(0, this.ctx.currentTime, 0.1);
      window.setTimeout(() => bus.disconnect(), 600);
    }
    this.sceneBus = null;
  }

  private startScene(): void {
    const ctx = this.ctx!;
    const token = ++this.token;
    const bus = ctx.createGain();
    bus.gain.setValueAtTime(0, ctx.currentTime);
    bus.gain.linearRampToValueAtTime(1, ctx.currentTime + 1.5);
    bus.connect(this.master!);
    this.sceneBus = bus;
    const cfg = this.cfg;
    for (const s of cfg.sources ?? []) {
      const lv = s.level ?? 1;
      const loop = s.kind === 'hum' ? hum(ctx, s.base ?? 50, lv) : s.kind === 'water' ? water(ctx, lv) : s.kind === 'waves' ? waves(ctx, lv) : machine(ctx, lv);
      loop.out.connect(this.panner(s.pos, s.ref)).connect(bus);
      this.loops.push(loop);
    }
    for (const g of cfg.global ?? []) {
      const lv = g.level ?? 1;
      const loop = g.kind === 'birds' ? birds(ctx, lv) : g.kind === 'crossing' ? crossing(ctx, lv) : g.kind === 'insects' ? insects(ctx, lv) : distantTrain(ctx, lv);
      loop.out.connect(bus);
      this.loops.push(loop);
    }
    this.whine = motorWhine(ctx);
    this.whine.out.connect(bus);
    if (cfg.fireworks) {
      // shells -> muffle (lowpass, closes indoors) -> bus, plus a low-passed slap-back off the hill
      const fwBus = ctx.createGain();
      fwBus.gain.value = cfg.fireworks.level ?? 1;
      const muffle = ctx.createBiquadFilter();
      muffle.type = 'lowpass';
      muffle.frequency.value = 9000;
      fwBus.connect(muffle).connect(bus);
      const echo = cfg.fireworks.echo ?? 0;
      if (echo > 0) {
        const d = ctx.createDelay(1);
        d.delayTime.value = 0.42;
        const fb = ctx.createGain();
        fb.gain.value = 0.3;
        const lp = ctx.createBiquadFilter();
        lp.type = 'lowpass';
        lp.frequency.value = 900;
        const wet = ctx.createGain();
        wet.gain.value = echo;
        fwBus.connect(d).connect(lp).connect(wet).connect(muffle);
        lp.connect(fb).connect(d);
      }
      this.fw = { bus: fwBus, muffle };
      fireworkAudio.events.length = 0;
    }
    if (cfg.ambience) {
      const url = baseUrl(`sim/scenes/${this.sceneId}/${cfg.ambience.file}`);
      const gain = cfg.ambience.gain;
      fetch(url)
        .then((r) => (r.ok ? r.arrayBuffer() : Promise.reject(new Error(`${r.status}`))))
        .then((buf) => ctx.decodeAudioData(buf))
        .then((audio) => {
          if (token !== this.token) return;
          const src = ctx.createBufferSource();
          src.buffer = audio;
          src.loop = true;
          const g = ctx.createGain();
          g.gain.value = gain;
          src.connect(g).connect(bus);
          src.start(0, Math.random() * audio.duration);
          this.ambience = src;
        })
        .catch((e) => console.warn('ambience', url, e.message));
    }
  }

  private panner(pos: [number, number, number], ref = 1.2): PannerNode {
    const p = this.ctx!.createPanner();
    p.panningModel = 'equalpower';
    p.distanceModel = 'inverse';
    p.refDistance = ref;
    p.rolloffFactor = ref > 20 ? 1 : 1.3;
    p.maxDistance = ref > 20 ? 5000 : 60;
    // Web Audio is y-up like three.js: MuJoCo (x, y, z) -> (x, z, -y)
    p.positionX.value = pos[0];
    p.positionY.value = pos[2];
    p.positionZ.value = -pos[1];
    return p;
  }

  /** Per rendered frame. regionAt: robot's current region id (for the door chime). */
  tick(rt: SimRuntime, dt: number, regionId: string | null): void {
    if (!this.enabled || !this.ctx || !this.sceneBus) return;
    const ctl = rt.controller;
    const phys = rt.physics();
    if (!ctl || !phys) return;
    if (this.physicsKey !== phys.data) {
      this.physicsKey = phys.data;
      this.feet = new FootstepDetector(phys.mj, phys.model, phys.data);
      this.stats.feet = this.feet.footCount;
    }
    const ctx = this.ctx;
    const pose = ctl.getBasePose();
    const [x, y, z] = pose.position;
    const L = ctx.listener;
    const t = ctx.currentTime;
    if (L.positionX) {
      L.positionX.setTargetAtTime(x, t, 0.05);
      L.positionY.setTargetAtTime(z, t, 0.05);
      L.positionZ.setTargetAtTime(-y, t, 0.05);
      // facing the robot's heading: MuJoCo (cos, sin, 0) -> three (cos, 0, -sin)
      L.forwardX.setTargetAtTime(Math.cos(pose.yaw), t, 0.05);
      L.forwardY.setTargetAtTime(0, t, 0.05);
      L.forwardZ.setTargetAtTime(-Math.sin(pose.yaw), t, 0.05);
      L.upX.value = 0;
      L.upY.value = 1;
      L.upZ.value = 0;
    }
    if (this.fw) this.fireworks(x, y, z);
    const heavy = ctl.robotId === 'g1';
    for (const step of this.feet?.update(dt) ?? []) {
      const p = this.panner(step.pos);
      p.connect(this.sceneBus);
      footstep(ctx, p, step.surface, step.strength, heavy);
      this.stats.steps[step.surface] = (this.stats.steps[step.surface] ?? 0) + 1;
      window.setTimeout(() => p.disconnect(), 1500);
    }
    // servo whine from mean joint speed
    const st = ctl.getState();
    const jv = st.jointVelocities;
    let s = 0;
    for (const v of jv) s += Math.abs(v);
    this.whine?.set?.(jv.length ? Math.min(1, s / jv.length / 4) : 0);
    // door chime on entering the shop
    const ch = this.cfg.chime;
    // gaps between regions (door thresholds) keep the last real region
    if (ch && regionId && regionId !== this.lastRegion) {
      if (ch.to.includes(regionId) && this.lastRegion && ch.from.includes(this.lastRegion)) {
        const p = this.panner(ch.pos);
        p.connect(this.sceneBus);
        doorChime(ctx, p);
        this.stats.chimes++;
        window.setTimeout(() => p.disconnect(), 2500);
      }
      this.lastRegion = regionId;
    }
  }

  /** Schedule queued shell sounds: event time + distance / speed of sound; muffle indoors. */
  private fireworks(x: number, y: number, z: number): void {
    const ctx = this.ctx!;
    const fw = this.fw!;
    const cfg = this.cfg.fireworks!;
    const ind = fireworkAudio.indoor;
    const inside = ind !== null && x > ind[0][0] && x < ind[1][0] && y > ind[0][1] && y < ind[1][1];
    fw.muffle.frequency.setTargetAtTime(inside ? 700 : 9000, ctx.currentTime, 0.3);
    if (!fireworkAudio.active) return;
    const ev = fireworkAudio.events;
    const now = fireworkAudio.now;
    for (const e of ev) {
      const dist = Math.hypot(e.pos[0] - x, e.pos[1] - y, e.pos[2] - z);
      const lag = e.t - now + dist / SPEED_OF_SOUND;
      if (lag < -0.5) continue; // stale (audio was off or the tab was hidden)
      const at = ctx.currentTime + Math.max(0, lag);
      const p = this.panner(e.pos, cfg.ref);
      p.connect(fw.bus);
      let life: number;
      if (e.kind === 'launch') {
        launchSound(ctx, p, at, e.climb, Math.random() < 0.3);
        this.stats.launches++;
        life = e.climb + 1;
      } else {
        const size = Math.min(1.2, e.radius / 26);
        boomSound(ctx, p, at, size);
        if (e.type === 1 || e.type === 2) crackleSound(ctx, p, at + 0.5, e.type === 2 ? 3.2 : 1.8, e.type === 2 ? 40 : 70);
        this.stats.bursts++;
        life = 6;
      }
      window.setTimeout(() => p.disconnect(), (Math.max(0, lag) + life) * 1000);
    }
    ev.length = 0;
  }

  dispose(): void {
    this.stopScene();
    void this.ctx?.close();
    this.ctx = null;
  }
}
