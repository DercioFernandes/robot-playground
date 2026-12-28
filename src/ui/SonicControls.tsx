import { useState } from 'react';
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
export function SonicControls(p: { status: SonicStatus; onEnable: () => void; onDisable: () => void; onStyle: (mode: number | null) => void }) {
  const [style, setStyle] = useState<number | null>(null);
  const s = p.status;
  return (
    <div className="space-y-2 border-t border-white/5 pt-3">
      <div className="flex items-center justify-between gap-2 text-xs text-slate-300">
        <span>
          SONIC controller <span className="ml-1 rounded bg-amber-300/10 px-1.5 py-0.5 text-[10px] text-amber-200">experimental</span>
        </span>
        <button
          type="button"
          role="switch"
          aria-checked={s.state === 'on'}
          disabled={s.state === 'loading'}
          onClick={s.state === 'on' ? p.onDisable : p.onEnable}
          className={cx(btn, 'disabled:opacity-60', s.state === 'on' && 'border-teal-300/40 text-teal-200')}
        >
          {s.state === 'on' ? 'On' : s.state === 'loading' ? 'Loading' : s.state === 'error' ? 'Retry' : 'Turn on'}
        </button>
      </div>
      {s.state === 'off' && (
        <p className="text-[11px] leading-snug text-slate-300">NVIDIA's whole-body motion model. Downloads 865 MB once and needs about 3 GB of free memory.</p>
      )}
      <p role="status" className={cx('text-[11px] leading-snug', s.state === 'error' ? 'text-rose-200' : 'text-slate-300', s.state !== 'loading' && s.state !== 'error' && 'sr-only')}>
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
    </div>
  );
}
