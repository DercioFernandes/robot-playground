/** Plays recorded moves on the G1 while SONIC is on. Used by the UI and the agent. */
import type { SonicPilot } from './SonicPilot';
import { SONIC_MOVES, loadMove } from './moves';

export interface MoveResult {
  ok: boolean;
  /** done / cancelled / unavailable / no_space / fallen / error */
  outcome: string;
  detail?: string;
}
interface Current {
  id: string;
  label: string;
  phase: 'loading' | 'playing';
  readonly progress: number;
}

/** Time to come to a stand after a clip (s, sim time). */
const SETTLE = 1.2;

export class MovePlayer {
  current: Current | null = null;
  private pilot: SonicPilot | null = null;
  private finish: ((r: MoveResult) => void) | null = null;
  private now = 0;
  private settledAt = Infinity;
  private listeners = new Set<() => void>();

  constructor(
    /** The pilot driving the robot now, or null (SONIC off, or another robot). */
    private readonly active: () => SonicPilot | null,
    /** Not fallen. Kicks and lunges lean far, so allow about 60 degrees. */
    private readonly upright: () => boolean,
  ) {}

  get available(): boolean {
    return this.active() !== null;
  }

  onChange(fn: () => void): () => void {
    this.listeners.add(fn);
    return () => this.listeners.delete(fn);
  }
  /** Call when `available` may have changed. */
  notify(): void {
    for (const fn of this.listeners) fn();
  }

  play(id: string): Promise<MoveResult> {
    const move = SONIC_MOVES.find((m) => m.id === id);
    if (!move) return Promise.resolve({ ok: false, outcome: 'error', detail: `Unknown move "${id}".` });
    if (!this.available) return Promise.resolve({ ok: false, outcome: 'unavailable', detail: 'Moves need the G1 with SONIC switched on.' });
    if (!this.upright()) return Promise.resolve({ ok: false, outcome: 'fallen', detail: 'The robot is not standing.' });
    this.stop();
    return new Promise((resolve) => {
      const current: Current = {
        id,
        label: move.label,
        phase: 'loading',
        get progress() {
          return this.phase === 'loading' ? 0 : (player.pilot?.clipProgress ?? 1);
        },
      };
      const player = this;
      this.current = current;
      this.finish = resolve;
      this.settledAt = Infinity;
      this.notify();
      loadMove(move).then(
        (clip) => {
          if (this.current !== current) return; // stopped while loading
          const pilot = this.active();
          if (!pilot) return this.end({ ok: false, outcome: 'cancelled', detail: 'SONIC was switched off.' });
          this.pilot = pilot;
          current.phase = 'playing';
          this.notify();
          void pilot.play(clip).then((finished) => {
            if (this.current !== current) return;
            if (finished) this.settledAt = this.now + SETTLE;
            else this.end({ ok: false, outcome: 'cancelled' });
          });
        },
        (e: Error) => this.current === current && this.end({ ok: false, outcome: 'error', detail: e.message }),
      );
    });
  }

  stop(): void {
    if (this.current) this.end({ ok: false, outcome: 'cancelled' });
  }

  private end(r: MoveResult): void {
    const { pilot, finish } = this;
    this.current = null;
    this.pilot = null;
    this.finish = null;
    pilot?.stopClip();
    finish?.(r);
    this.notify();
  }

  /** Called every policy step (sim time). */
  tick(now: number): void {
    this.now = now;
    if (!this.current) return;
    if (!this.upright()) this.end({ ok: false, outcome: 'fallen', detail: 'The robot fell over.' });
    else if (this.pilot && this.active() !== this.pilot) this.end({ ok: false, outcome: 'cancelled', detail: 'SONIC was switched off.' });
    else if (now >= this.settledAt) this.end({ ok: true, outcome: 'done' });
  }
}
