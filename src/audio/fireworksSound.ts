/**
 * Fireworks sounds (Web Audio synthesis, no samples): the mortar "pon" and rising tail at launch,
 * an optional whistle, the boom at burst and the crackle of chrysanthemum and willow stars.
 * Callers schedule each sound at its event time plus the speed-of-sound delay.
 */
import { burst, noise, thump } from './synth';

/** Mortar thud and a faint rising tail hiss; some shells whistle on the way up. */
export function launchSound(ctx: BaseAudioContext, dest: AudioNode, t: number, climb: number, whistle: boolean): void {
  thump(ctx, dest, t, 85, 0.55, 0.28);
  burst(ctx, dest, t, { type: 'lowpass', freq: 320, gain: 0.5, decay: 0.3, brown: true });
  // tail: band-passed noise sweeping up while the shell climbs
  const src = ctx.createBufferSource();
  src.buffer = noise(ctx).white;
  src.loop = true;
  const bp = ctx.createBiquadFilter();
  bp.type = 'bandpass';
  bp.Q.value = 2.5;
  bp.frequency.setValueAtTime(700, t);
  bp.frequency.exponentialRampToValueAtTime(1900, t + climb);
  const g = ctx.createGain();
  g.gain.setValueAtTime(0, t);
  g.gain.linearRampToValueAtTime(0.05, t + 0.15);
  g.gain.linearRampToValueAtTime(0, t + climb);
  src.connect(bp).connect(g).connect(dest);
  src.start(t, Math.random() * 1.5);
  src.stop(t + climb + 0.05);
  if (whistle) {
    const o = ctx.createOscillator();
    o.type = 'sine';
    o.frequency.setValueAtTime(650 + Math.random() * 150, t + 0.1);
    o.frequency.exponentialRampToValueAtTime(2100 + Math.random() * 500, t + climb * 0.92);
    const vib = ctx.createOscillator();
    vib.frequency.value = 9;
    const vg = ctx.createGain();
    vg.gain.value = 25;
    vib.connect(vg).connect(o.frequency);
    const wg = ctx.createGain();
    wg.gain.setValueAtTime(0, t + 0.1);
    wg.gain.linearRampToValueAtTime(0.07, t + 0.4);
    wg.gain.setValueAtTime(0.07, t + climb * 0.85);
    wg.gain.linearRampToValueAtTime(0, t + climb * 0.95);
    o.connect(wg).connect(dest);
    o.start(t + 0.1);
    vib.start(t + 0.1);
    o.stop(t + climb);
    vib.stop(t + climb);
  }
}

/** The burst: a deep boom with a body of rumbling noise and a short crack. `size` ~ 0.5..1.1. */
export function boomSound(ctx: BaseAudioContext, dest: AudioNode, t: number, size: number): void {
  const o = ctx.createOscillator();
  o.type = 'sine';
  o.frequency.setValueAtTime(70, t);
  o.frequency.exponentialRampToValueAtTime(34, t + 0.6);
  const g = ctx.createGain();
  g.gain.setValueAtTime(0, t);
  g.gain.linearRampToValueAtTime(0.9 * size, t + 0.008);
  g.gain.exponentialRampToValueAtTime(0.0001, t + 1.4 + size);
  o.connect(g).connect(dest);
  o.start(t);
  o.stop(t + 1.5 + size);
  burst(ctx, dest, t, { type: 'lowpass', freq: 480, gain: 0.85 * size, attack: 0.006, decay: 1.6 + size, brown: true });
  burst(ctx, dest, t, { type: 'bandpass', freq: 1800, q: 0.6, gain: 0.3 * size, decay: 0.16 });
}

/** Crackle: many tiny snaps spread over the falling stars. */
export function crackleSound(ctx: BaseAudioContext, dest: AudioNode, t: number, dur: number, count: number): void {
  for (let i = 0; i < count; i++) {
    const t0 = t + Math.random() ** 0.7 * dur;
    burst(ctx, dest, t0, {
      type: 'highpass',
      freq: 2500 + Math.random() * 2500,
      gain: 0.08 + Math.random() * 0.22,
      decay: 0.01 + Math.random() * 0.02,
    });
  }
}
