/**
 * Procedural sounds (Web Audio): footsteps per surface, motor whine, hums, fountain, machines,
 * birds, door chime, crossing chirps, sea waves, summer-night insects. Original synthesis, no samples, so nothing to download.
 */
import type { Surface } from './surfaces';

const noiseCache = new WeakMap<BaseAudioContext, { white: AudioBuffer; brown: AudioBuffer }>();

export function noise(ctx: BaseAudioContext): { white: AudioBuffer; brown: AudioBuffer } {
  let n = noiseCache.get(ctx);
  if (!n) {
    const len = ctx.sampleRate * 2;
    const white = ctx.createBuffer(1, len, ctx.sampleRate);
    const brown = ctx.createBuffer(1, len, ctx.sampleRate);
    const w = white.getChannelData(0), b = brown.getChannelData(0);
    let last = 0;
    for (let i = 0; i < len; i++) {
      const r = Math.random() * 2 - 1;
      w[i] = r;
      last = (last + 0.02 * r) / 1.02;
      b[i] = last * 3.5;
    }
    n = { white, brown };
    noiseCache.set(ctx, n);
  }
  return n;
}

export function burst(ctx: BaseAudioContext, dest: AudioNode, t: number, o: {
  type: BiquadFilterType; freq: number; q?: number; gain: number; attack?: number; decay: number; brown?: boolean;
}): void {
  const src = ctx.createBufferSource();
  src.buffer = o.brown ? noise(ctx).brown : noise(ctx).white;
  const f = ctx.createBiquadFilter();
  f.type = o.type;
  f.frequency.value = o.freq;
  f.Q.value = o.q ?? 0.8;
  const g = ctx.createGain();
  const a = o.attack ?? 0.002;
  g.gain.setValueAtTime(0, t);
  g.gain.linearRampToValueAtTime(o.gain, t + a);
  g.gain.exponentialRampToValueAtTime(0.0001, t + a + o.decay);
  src.connect(f).connect(g).connect(dest);
  src.start(t, Math.random() * 1.5);
  src.stop(t + a + o.decay + 0.05);
}

export function thump(ctx: BaseAudioContext, dest: AudioNode, t: number, freq: number, gain: number, decay: number): void {
  const o = ctx.createOscillator();
  o.type = 'sine';
  o.frequency.setValueAtTime(freq * 1.6, t);
  o.frequency.exponentialRampToValueAtTime(freq, t + 0.03);
  const g = ctx.createGain();
  g.gain.setValueAtTime(gain, t);
  g.gain.exponentialRampToValueAtTime(0.0001, t + decay);
  o.connect(g).connect(dest);
  o.start(t);
  o.stop(t + decay + 0.02);
}

/** One footfall. heavy: G1 (35 kg humanoid) vs Go2 (15 kg quadruped). */
export function footstep(ctx: BaseAudioContext, dest: AudioNode, surface: Surface, strength: number, heavy: boolean): void {
  const t = ctx.currentTime + 0.005;
  const k = (0.35 + 0.65 * strength) * (heavy ? 1 : 0.6);
  const v = 0.85 + Math.random() * 0.3; // per-step variation
  switch (surface) {
    case 'wood':
      thump(ctx, dest, t, (heavy ? 95 : 140) * v, 0.5 * k, 0.09);
      burst(ctx, dest, t, { type: 'bandpass', freq: 650 * v, q: 1.2, gain: 0.35 * k, decay: 0.07 });
      burst(ctx, dest, t, { type: 'highpass', freq: 3000, gain: 0.08 * k, decay: 0.02 });
      break;
    case 'soft':
      thump(ctx, dest, t, (heavy ? 80 : 120) * v, 0.3 * k, 0.07);
      burst(ctx, dest, t, { type: 'lowpass', freq: 380 * v, gain: 0.3 * k, attack: 0.008, decay: 0.08 });
      break;
    case 'tile':
      thump(ctx, dest, t, (heavy ? 110 : 160) * v, 0.3 * k, 0.05);
      burst(ctx, dest, t, { type: 'highpass', freq: 2400 * v, gain: 0.3 * k, decay: 0.035 });
      burst(ctx, dest, t, { type: 'bandpass', freq: 1400, q: 3, gain: 0.12 * k, decay: 0.06 });
      break;
    case 'metal':
      thump(ctx, dest, t, (heavy ? 120 : 170) * v, 0.35 * k, 0.08);
      burst(ctx, dest, t, { type: 'bandpass', freq: 1150 * v, q: 14, gain: 0.5 * k, decay: 0.28 });
      burst(ctx, dest, t, { type: 'bandpass', freq: 2650 * v, q: 18, gain: 0.25 * k, decay: 0.2 });
      break;
    case 'grass':
      burst(ctx, dest, t, { type: 'highpass', freq: 2200 * v, gain: 0.18 * k, attack: 0.01, decay: 0.12 });
      thump(ctx, dest, t, 70 * v, 0.2 * k, 0.06);
      break;
    case 'gravel':
      for (let i = 0; i < 6; i++) {
        burst(ctx, dest, t + i * 0.012 + Math.random() * 0.01, { type: 'bandpass', freq: 1800 + Math.random() * 2500, q: 2, gain: 0.16 * k, decay: 0.03 });
      }
      thump(ctx, dest, t, 80 * v, 0.25 * k, 0.06);
      break;
    default: // concrete, asphalt, vinyl
      thump(ctx, dest, t, (heavy ? 100 : 150) * v, 0.4 * k, 0.06);
      burst(ctx, dest, t, { type: 'bandpass', freq: 1000 * v, q: 1.0, gain: 0.25 * k, decay: 0.045 });
  }
}

/** Continuous loops: return the output node and a stop function. */
export interface Loop {
  out: AudioNode;
  stop: () => void;
  /** optional live control (e.g. motor speed 0..1) */
  set?: (x: number) => void;
}

function noiseSrc(ctx: BaseAudioContext, brown = false): AudioBufferSourceNode {
  const s = ctx.createBufferSource();
  s.buffer = brown ? noise(ctx).brown : noise(ctx).white;
  s.loop = true;
  s.start(0, Math.random() * 1.5);
  return s;
}

/** Servo whine: quiet, pitch and level follow joint speed. */
export function motorWhine(ctx: BaseAudioContext): Loop {
  const out = ctx.createGain();
  out.gain.value = 0;
  const o1 = ctx.createOscillator(), o2 = ctx.createOscillator();
  o1.type = 'sawtooth';
  o2.type = 'square';
  const bp = ctx.createBiquadFilter();
  bp.type = 'bandpass';
  bp.Q.value = 6;
  const mix2 = ctx.createGain();
  mix2.gain.value = 0.3;
  o1.connect(bp);
  o2.connect(mix2).connect(bp);
  bp.connect(out);
  o1.start();
  o2.start();
  return {
    out,
    set: (x) => {
      const t = ctx.currentTime;
      const s = Math.min(1, Math.max(0, x));
      o1.frequency.setTargetAtTime(180 + 520 * s, t, 0.08);
      o2.frequency.setTargetAtTime(361 + 1040 * s, t, 0.08);
      bp.frequency.setTargetAtTime(900 + 1600 * s, t, 0.08);
      out.gain.setTargetAtTime(0.05 * s, t, 0.1);
    },
    stop: () => {
      o1.stop();
      o2.stop();
    },
  };
}

/** Appliance hum (fridge / cooler / HVAC): mains harmonics + soft noise. */
export function hum(ctx: BaseAudioContext, base = 50, level = 1): Loop {
  const out = ctx.createGain();
  out.gain.value = 0.05 * level;
  const oscs = [1, 2, 3, 6].map((h, i) => {
    const o = ctx.createOscillator();
    o.frequency.value = base * h;
    const g = ctx.createGain();
    g.gain.value = [0.5, 0.35, 0.15, 0.05][i];
    o.connect(g).connect(out);
    o.start();
    return o;
  });
  const n = noiseSrc(ctx, true);
  const lp = ctx.createBiquadFilter();
  lp.type = 'lowpass';
  lp.frequency.value = 400;
  const ng = ctx.createGain();
  ng.gain.value = 0.25;
  n.connect(lp).connect(ng).connect(out);
  return { out, stop: () => { oscs.forEach((o) => o.stop()); n.stop(); } };
}

/** Moving water: band-limited noise with a slow wobble. */
export function water(ctx: BaseAudioContext, level = 1): Loop {
  const out = ctx.createGain();
  out.gain.value = 0.22 * level;
  const n = noiseSrc(ctx);
  const bp = ctx.createBiquadFilter();
  bp.type = 'bandpass';
  bp.frequency.value = 1300;
  bp.Q.value = 0.6;
  const lfo = ctx.createOscillator();
  lfo.frequency.value = 0.35;
  const lg = ctx.createGain();
  lg.gain.value = 350;
  lfo.connect(lg).connect(bp.frequency);
  const n2 = noiseSrc(ctx, true);
  const g2 = ctx.createGain();
  g2.gain.value = 0.4;
  n.connect(bp).connect(out);
  n2.connect(g2).connect(out);
  lfo.start();
  return { out, stop: () => { n.stop(); n2.stop(); lfo.stop(); } };
}

/** Machine: motor drone, a conveyor clatter rhythm and the odd pneumatic hiss. */
export function machine(ctx: BaseAudioContext, level = 1, period = 1.6): Loop {
  const out = ctx.createGain();
  out.gain.value = 0.12 * level;
  const o = ctx.createOscillator();
  o.type = 'sawtooth';
  o.frequency.value = 58 + Math.random() * 10;
  const lp = ctx.createBiquadFilter();
  lp.type = 'lowpass';
  lp.frequency.value = 300;
  const og = ctx.createGain();
  og.gain.value = 0.5;
  o.connect(lp).connect(og).connect(out);
  o.start();
  let alive = true;
  const tick = () => {
    if (!alive) return;
    const t = ctx.currentTime;
    for (let i = 0; i < 4; i++) burst(ctx, out, t + i * (period / 4), { type: 'bandpass', freq: 1600, q: 4, gain: 0.35, decay: 0.05 });
    if (Math.random() < 0.3) burst(ctx, out, t + Math.random() * period, { type: 'highpass', freq: 3500, gain: 0.35, attack: 0.02, decay: 0.6 });
    timer = window.setTimeout(tick, period * 1000);
  };
  let timer = window.setTimeout(tick, Math.random() * 800);
  return { out, stop: () => { alive = false; clearTimeout(timer); o.stop(); } };
}

/** Birdsong: sparse synthetic chirps (fallback when no recorded bed is loaded). */
export function birds(ctx: BaseAudioContext, level = 1): Loop {
  const out = ctx.createGain();
  out.gain.value = 0.08 * level;
  let alive = true;
  let timer = 0;
  const chirp = () => {
    if (!alive) return;
    const t = ctx.currentTime;
    const base = 2400 + Math.random() * 2200;
    const n = 2 + Math.floor(Math.random() * 5);
    for (let i = 0; i < n; i++) {
      const o = ctx.createOscillator();
      const g = ctx.createGain();
      const t0 = t + i * (0.07 + Math.random() * 0.05);
      o.frequency.setValueAtTime(base, t0);
      o.frequency.exponentialRampToValueAtTime(base * (1.2 + Math.random() * 0.5), t0 + 0.05);
      g.gain.setValueAtTime(0, t0);
      g.gain.linearRampToValueAtTime(0.6, t0 + 0.01);
      g.gain.exponentialRampToValueAtTime(0.001, t0 + 0.07);
      o.connect(g).connect(out);
      o.start(t0);
      o.stop(t0 + 0.09);
    }
    timer = window.setTimeout(chirp, 700 + Math.random() * 3500);
  };
  timer = window.setTimeout(chirp, 500);
  return { out, stop: () => { alive = false; clearTimeout(timer); } };
}

/** Pedestrian-crossing chirps (generic two-tone "pi-yo" pattern), far below the balcony. */
export function crossing(ctx: BaseAudioContext, level = 1): Loop {
  const out = ctx.createGain();
  out.gain.value = 0.03 * level;
  let alive = true;
  let timer = 0;
  const cycle = () => {
    if (!alive) return;
    const t = ctx.currentTime;
    for (let i = 0; i < 10; i++) {
      const t0 = t + i * 0.55;
      for (const [f0, f1, dt] of [[2900, 2100, 0], [2600, 1900, 0.16]] as const) {
        const o = ctx.createOscillator();
        const g = ctx.createGain();
        o.frequency.setValueAtTime(f0, t0 + dt);
        o.frequency.exponentialRampToValueAtTime(f1, t0 + dt + 0.1);
        g.gain.setValueAtTime(0, t0 + dt);
        g.gain.linearRampToValueAtTime(0.5, t0 + dt + 0.01);
        g.gain.exponentialRampToValueAtTime(0.001, t0 + dt + 0.12);
        o.connect(g).connect(out);
        o.start(t0 + dt);
        o.stop(t0 + dt + 0.14);
      }
    }
    timer = window.setTimeout(cycle, 25000 + Math.random() * 15000);
  };
  timer = window.setTimeout(cycle, 4000);
  return { out, stop: () => { alive = false; clearTimeout(timer); } };
}

/** Distant train passing now and then: a low swell with rail clatter. */
export function distantTrain(ctx: BaseAudioContext, level = 1): Loop {
  const out = ctx.createGain();
  out.gain.value = 0.0;
  const n = noiseSrc(ctx, true);
  const lp = ctx.createBiquadFilter();
  lp.type = 'lowpass';
  lp.frequency.value = 260;
  n.connect(lp).connect(out);
  let alive = true;
  let timer = 0;
  const pass = () => {
    if (!alive) return;
    const t = ctx.currentTime;
    out.gain.cancelScheduledValues(t);
    out.gain.setValueAtTime(0, t);
    out.gain.linearRampToValueAtTime(0.25 * level, t + 6);
    out.gain.linearRampToValueAtTime(0, t + 14);
    for (let i = 0; i < 24; i++) burst(ctx, out, t + 3 + i * 0.35, { type: 'bandpass', freq: 700, q: 3, gain: 0.25, decay: 0.05 });
    timer = window.setTimeout(pass, 45000 + Math.random() * 40000);
  };
  timer = window.setTimeout(pass, 9000);
  return { out, stop: () => { alive = false; clearTimeout(timer); n.stop(); } };
}

/** Shop door chime: an original two-note "pin-pon" (not any chain's melody). */
export function doorChime(ctx: BaseAudioContext, dest: AudioNode): void {
  const t = ctx.currentTime + 0.02;
  for (const [f, dt] of [[1318.5, 0], [1046.5, 0.38]] as const) {
    for (const [h, a] of [[1, 0.5], [2.76, 0.12], [5.4, 0.05]] as const) {
      const o = ctx.createOscillator();
      const g = ctx.createGain();
      o.frequency.value = f * h;
      g.gain.setValueAtTime(0, t + dt);
      g.gain.linearRampToValueAtTime(a * 0.4, t + dt + 0.005);
      g.gain.exponentialRampToValueAtTime(0.0001, t + dt + 1.4);
      o.connect(g).connect(dest);
      o.start(t + dt);
      o.stop(t + dt + 1.5);
    }
  }
}

/** Waves on a beach: each swell rises as a low roar and washes out with a hiss. */
export function waves(ctx: BaseAudioContext, level = 1): Loop {
  const out = ctx.createGain();
  out.gain.value = 0.0;
  const low = noiseSrc(ctx, true);
  const lp = ctx.createBiquadFilter();
  lp.type = 'lowpass';
  lp.frequency.value = 520;
  const hiss = noiseSrc(ctx);
  const bp = ctx.createBiquadFilter();
  bp.type = 'bandpass';
  bp.frequency.value = 1700;
  bp.Q.value = 0.5;
  const hg = ctx.createGain();
  hg.gain.value = 0.0;
  low.connect(lp).connect(out);
  hiss.connect(bp).connect(hg).connect(out);
  let alive = true;
  let timer = 0;
  const swell = () => {
    if (!alive) return;
    const t = ctx.currentTime;
    const peak = (0.16 + Math.random() * 0.1) * level;
    const rise = 1.2 + Math.random() * 1.0;
    const wash = 2.5 + Math.random() * 2.5;
    out.gain.cancelScheduledValues(t);
    out.gain.setValueAtTime(out.gain.value, t);
    out.gain.linearRampToValueAtTime(peak, t + rise);
    out.gain.linearRampToValueAtTime(0.04 * level, t + rise + wash);
    hg.gain.cancelScheduledValues(t);
    hg.gain.setValueAtTime(hg.gain.value, t);
    hg.gain.linearRampToValueAtTime(0.15, t + rise * 0.8);
    hg.gain.linearRampToValueAtTime(0.9, t + rise + 0.4);
    hg.gain.linearRampToValueAtTime(0.05, t + rise + wash);
    timer = window.setTimeout(swell, (rise + wash + Math.random() * 1.5) * 1000);
  };
  timer = window.setTimeout(swell, Math.random() * 2500);
  return { out, stop: () => { alive = false; clearTimeout(timer); low.stop(); hiss.stop(); } };
}

/** Summer-night insects: bell-cricket style trills from the grass and the hill. */
export function insects(ctx: BaseAudioContext, level = 1): Loop {
  const out = ctx.createGain();
  out.gain.value = 0.035 * level;
  let alive = true;
  let timer = 0;
  const trill = (t0: number, f: number, dur: number, pan: number) => {
    const o = ctx.createOscillator();
    o.frequency.value = f;
    const am = ctx.createOscillator();
    am.frequency.value = 28 + Math.random() * 18;
    const amg = ctx.createGain();
    amg.gain.value = 0.5;
    const g = ctx.createGain();
    g.gain.value = 0.5;
    am.connect(amg).connect(g.gain);
    const env = ctx.createGain();
    env.gain.setValueAtTime(0, t0);
    env.gain.linearRampToValueAtTime(0.4 + Math.random() * 0.6, t0 + 0.04);
    env.gain.setValueAtTime(env.gain.value, t0 + dur - 0.08);
    env.gain.linearRampToValueAtTime(0, t0 + dur);
    const p = ctx.createStereoPanner();
    p.pan.value = pan;
    o.connect(g).connect(env).connect(p).connect(out);
    o.start(t0);
    am.start(t0);
    o.stop(t0 + dur + 0.02);
    am.stop(t0 + dur + 0.02);
  };
  const voices = [3900, 4400, 4750].map((f) => ({ f: f + Math.random() * 120, pan: Math.random() * 1.6 - 0.8 }));
  const tick = () => {
    if (!alive) return;
    const t = ctx.currentTime;
    for (const v of voices) {
      if (Math.random() < 0.55) {
        const n = 1 + Math.floor(Math.random() * 3);
        for (let i = 0; i < n; i++) trill(t + Math.random() * 0.3 + i * 0.55, v.f, 0.25 + Math.random() * 0.3, v.pan);
      }
    }
    timer = window.setTimeout(tick, 1400 + Math.random() * 1600);
  };
  timer = window.setTimeout(tick, 800);
  return { out, stop: () => { alive = false; clearTimeout(timer); } };
}
