/**
 * GEAR-SONIC as a drop-in for the G1 walking policy: same velocity command in,
 * joint targets out. Encoder + decoder run here at 50 Hz; the planner runs in a
 * Web Worker and its plans are spliced in when they arrive.
 */
import * as ort from 'onnxruntime-web/wasm';
import '../policy'; // sets the shared ONNX Runtime paths and thread count
import { CONTROL_HZ, SonicCommander, SonicTracker, resample, type Motion, type Net, type PlanRequest, type SonicState } from './core';
import { SONIC_TOTAL_BYTES, fetchModel } from './models';
import type { PlannerMessage } from './planner.worker';

async function net(bytes: Uint8Array): Promise<{ run: Net; release: () => void }> {
  const s = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
  const run: Net = async (x) => {
    const out = await s.run({ [s.inputNames[0]]: new ort.Tensor('float32', x, [1, x.length]) });
    return out[s.outputNames[0]].data as Float32Array;
  };
  return { run, release: () => void s.release() };
}

export class SonicPilot {
  /** Last planner inference time (ms), for telemetry. */
  planMs = 0;
  plans = 0;
  onError?: (message: string) => void;
  private commander = new SonicCommander();
  private tracker!: SonicTracker;
  private worker = new Worker(new URL('./planner.worker.ts', import.meta.url), { type: 'module' });
  private release: (() => void)[] = [];
  /** The standing plan from the default pose: every reset starts from it without waiting. */
  private idle!: Motion;
  private inFlight: { id: number; gen: number; tick: number } | null = null;
  private nextId = 1;
  private tick = 0;
  /** Slowest recent plan, in control ticks: how far ahead of playback the next plan must start. */
  private lead = 15;

  /** Set while a recorded clip plays instead of the planner. */
  private clip: { done: (finished: boolean) => void } | null = null;

  private constructor() {}

  static async load(onProgress: (message: string) => void): Promise<SonicPilot> {
    const p = new SonicPilot();
    let got = 0;
    const count = (n: number) => {
      got += n;
      onProgress(`Downloading ${Math.round(got / 1e6)} / ${Math.round(SONIC_TOTAL_BYTES / 1e6)} MB`);
    };
    try {
      const first = p.startPlanner(count, () => onProgress('Starting the motion planner'));
      const nets = (async () => {
        const enc = await net(await fetchModel('encoder', count));
        p.release.push(enc.release);
        const dec = await net(await fetchModel('decoder', count));
        p.release.push(dec.release);
        p.tracker = new SonicTracker(enc.run, dec.run);
      })();
      [p.idle] = await Promise.all([first, nets]);
      p.worker.onmessage = (e: MessageEvent<PlannerMessage>) => p.onMessage(e.data);
      p.reset();
      return p;
    } catch (e) {
      p.dispose();
      throw e;
    }
  }

  private startPlanner(count: (n: number) => void, onStarting: () => void): Promise<Motion> {
    return new Promise((resolve, reject) => {
      this.worker.onerror = (e) => reject(new Error(e.message || 'The planner worker failed to start'));
      this.worker.onmessage = (e: MessageEvent<PlannerMessage>) => {
        const m = e.data;
        if (m.type === 'bytes') count(m.n);
        else if (m.type === 'starting') onStarting();
        else if (m.type === 'ready') this.send(0, this.commander.firstRequest());
        else if (m.type === 'plan') resolve(resample(m.qpos, m.frames));
        else reject(new Error(m.message));
      };
      this.worker.postMessage({ type: 'load' });
    });
  }

  private send(id: number, req: PlanRequest): void {
    this.worker.postMessage({ type: 'plan', id, req }, [req.context.buffer]);
  }

  private onMessage(m: PlannerMessage): void {
    if (m.type === 'error') {
      this.inFlight = null;
      this.onError?.(m.message);
      return;
    }
    // A plan requested before a reset has a stale id.
    if (m.type !== 'plan' || m.id !== this.inFlight?.id) return;
    const { gen, tick } = this.inFlight;
    this.inFlight = null;
    this.planMs = m.ms;
    this.plans++;
    const took = this.tick - tick;
    this.lead = Math.min(40, Math.max(took + 2, Math.round(this.lead * 0.9), 5));
    this.tracker.accept(resample(m.qpos, m.frames), gen);
  }

  get style(): number | null {
    return this.commander.style;
  }
  set style(s: number | null) {
    this.commander.style = s;
  }

  /** Play a recorded clip once, then stand. Resolves true at its end, false if it was cut short. */
  play(clip: Motion): Promise<boolean> {
    this.stopClip();
    this.inFlight = null; // a plan still on its way belongs to the old motion
    this.tracker.play(clip);
    return new Promise((done) => (this.clip = { done }));
  }

  /** Hand control back to the planner, now or at the end of the clip. */
  private endClip(finished: boolean): void {
    const c = this.clip;
    if (!c) return;
    this.clip = null;
    this.commander.resume(this.tracker, this.lead);
    c.done(finished);
  }
  stopClip(): void {
    this.endClip(false);
  }

  /** How far through the clip (0-1), or null when none plays. */
  get clipProgress(): number | null {
    const m = this.clip && this.tracker.motion;
    return m ? this.tracker.frame / (m.n - 1) : null;
  }

  reset(): void {
    this.clip?.done(false);
    this.clip = null;
    this.inFlight = null;
    this.tracker.reset();
    this.commander.reset();
    this.tracker.accept(this.idle, 0);
  }

  /** One 50 Hz control step: joint targets in MuJoCo joint order. */
  async step(state: SonicState, command: ArrayLike<number>, headingError: number | null = null): Promise<Float64Array> {
    this.tick++;
    if (this.clip) {
      const m = this.tracker.motion;
      // Leave room for the standing plan to arrive before the clip runs out.
      if (m && m.n - this.tracker.frame > this.lead + 5) return this.tracker.step(state);
      this.endClip(true);
    }
    const due = this.commander.tick(command, this.tracker, !!this.inFlight, this.lead, headingError === null ? null : this.tracker.robotHeading(state.quat) + headingError);
    if (due) {
      this.inFlight = { id: this.nextId++, gen: due.gen, tick: this.tick };
      this.send(this.inFlight.id, due.req);
    }
    return this.tracker.step(state);
  }

  /** Debug: seconds of reference motion left. */
  get horizon(): number {
    return this.tracker.motion ? (this.tracker.motion.n - this.tracker.frame) / CONTROL_HZ : 0;
  }

  dispose(): void {
    this.worker.terminate();
    for (const r of this.release) r();
    this.release = [];
  }
}
