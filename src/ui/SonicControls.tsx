import { Square } from 'lucide-react';
import { useEffect, useReducer, useState } from 'react';
import type { MovePlayer } from '../sim/sonic/MovePlayer';
import { SONIC_MOVES } from '../sim/sonic/moves';
import { cx } from './primitives';

export type SonicStatus = { state: 'off' } | { state: 'loading'; message: string } | { state: 'on' } | { state: 'error'; message: string };

/** Planner styles worth offering: label -> mode index of planner_sonic.onnx. */
export const SONIC_STYLES: { label: string; mode: number | null }[] = [
  { label: 'Normal', mode: null },
  { label: 'Happy', mode: 17 },
  { label: 'Stealth', mode: 18 },
  { label: 'Injured', mode: 19 },
  { label: 'Careful', mode: 20 },
  { label: 'Carrying', mode: 21 },
  { label: 'Crouch', mode: 22 },
  { label: 'Zombie', mode: 24 },
];

const btn = 'rounded-lg border border-white/10 bg-white/5 px-2.5 py-1.5 text-xs text-slate-200 hover:bg-white/10';

/** Opt-in switch for the SONIC whole-body controller (G1 only). */
export function SonicControls(p: { status: SonicStatus; onEnable: () => void; onDisable: () => void; onStyle: (mode: number | null) => void; moves: MovePlayer | null; /** A move is about to start: end whatever else is driving. */ onMove: () => void }) {
  const [style, setStyle] = useState<number | null>(null);
  const s = p.status;
  return (
    <div className="space-y-2 border-t border-white/5 pt-3">
      <div className="flex items-center justify-between gap-2 text-xs text-slate-300">
        <span>
          SONIC controller <span className="ml-1 rounded bg-amber-300/10 px-1.5 py-0.5 text-xs text-amber-200">experimental</span>
        </span>
        <button
          type="button"
          role="switch"
          aria-checked={s.state === 'on'}
          disabled={s.state === 'loading'}
          onClick={s.state === 'on' ? p.onDisable : p.onEnable}
          className={cx(btn, 'disabled:opacity-60', s.state === 'on' && 'border-accent-300/40 text-accent-200')}
        >
          {s.state === 'on' ? 'On' : s.state === 'loading' ? 'Loading' : s.state === 'error' ? 'Retry' : 'Turn on'}
        </button>
      </div>
      {s.state === 'off' && (
        <p className="text-xs leading-snug text-slate-300">NVIDIA's whole-body motion model. Downloads 865 MB once and needs about 3 GB of free memory.</p>
      )}
      <p role="status" className={cx('text-xs leading-snug', s.state === 'error' ? 'text-rose-200' : 'text-slate-300', s.state !== 'loading' && s.state !== 'error' && 'sr-only')}>
        {s.state === 'loading' || s.state === 'error' ? s.message : s.state === 'on' ? 'SONIC is on' : ''}
      </p>
      {s.state === 'on' && (
        <label className="flex items-center justify-between gap-2 text-xs text-slate-300">
          Walking style
          <select
            value={style ?? ''}
            onChange={(e) => {
              const v = e.target.value === '' ? null : Number(e.target.value);
              setStyle(v);
              p.onStyle(v);
              e.target.blur(); // give the keyboard back to driving
            }}
            className="rounded-lg border border-white/10 bg-slate-900 px-2 py-1.5 text-xs text-slate-200"
          >
            {SONIC_STYLES.map((o) => (
              <option key={o.label} value={o.mode ?? ''}>{o.label}</option>
            ))}
          </select>
        </label>
      )}
      {p.moves && <Moves player={p.moves} onMove={p.onMove} />}
    </div>
  );
}

/** One button per recorded move. The one playing fills up as it goes and stops it when pressed. */
function Moves({ player, onMove }: { player: MovePlayer; onMove: () => void }) {
  const [, rerender] = useReducer((n: number) => n + 1, 0);
  const [problem, setProblem] = useState('');
  useEffect(() => player.onChange(rerender), [player]);
  const { current, available } = player;
  const busy = current !== null;
  useEffect(() => {
    if (!busy) return;
    const t = setInterval(rerender, 100);
    return () => clearInterval(t);
  }, [busy]);

  const play = async (id: string) => {
    setProblem('');
    onMove();
    const r = await player.play(id);
    // cancelled is the user's own doing: stopped, drove off, or picked another move
    if (!r.ok && r.outcome !== 'cancelled') setProblem(r.detail ?? 'The move did not work.');
  };

  return (
    <div role="group" aria-label="Moves" className="space-y-2">
      <p className="text-xs text-slate-300">{available ? 'Moves' : 'Moves: turn SONIC on to play them'}</p>
      <div className="grid grid-cols-2 gap-1.5">
        {SONIC_MOVES.map((m) => {
          const on = current?.id === m.id;
          return (
            <button
              key={m.id}
              type="button"
              disabled={!available}
              title={`${m.about[0].toUpperCase()}${m.about.slice(1)}. ${Math.round(m.seconds)} s, needs about ${m.space} m of space around the robot`}
              aria-label={on ? `Stop ${m.label}` : m.label}
              onClick={() => (on ? player.stop() : void play(m.id))}
              className={cx(btn, 'relative flex min-h-9 items-center justify-between gap-2 overflow-hidden text-left disabled:cursor-not-allowed disabled:opacity-50 disabled:hover:bg-white/5', on && 'border-accent-300/60 text-white')}
            >
              {on && <span aria-hidden="true" className="absolute inset-y-0 left-0 bg-accent-400/30" style={{ width: `${current.progress * 100}%` }} />}
              <span className="relative">{on && current.phase === 'loading' ? 'Loading' : m.label}</span>
              {on && <Square size={11} fill="currentColor" aria-hidden="true" className="relative shrink-0" />}
            </button>
          );
        })}
      </div>
      <p role="status" className="text-xs leading-snug text-rose-200 empty:hidden">{problem}</p>
    </div>
  );
}
