import { Bot, Hand, Navigation, Sparkles, Square } from 'lucide-react';
import { useEffect, useId, useRef, useState } from 'react';
import { navSummary, type NavStatus, type RegionOption } from '../nav/NavigationService';
import { cx } from './primitives';

export type NavMode = 'manual' | 'classical' | 'agent';

interface Props {
  mode: NavMode;
  onMode: (m: NavMode) => void;
  status: NavStatus;
  /** Rooms with reachability; refreshed by the parent. */
  options: RegionOption[];
  floorLabels: Record<string, string>;
  /** Why classical navigation can't run (no map, mapping...), or null. */
  unavailable: string | null;
  onGo: (regionId: string) => void;
  onCancel: () => void;
}

const MODES: { id: NavMode; label: string; icon: typeof Hand }[] = [
  { id: 'manual', label: 'Manual', icon: Hand },
  { id: 'classical', label: 'Classical', icon: Navigation },
  { id: 'agent', label: 'Agent', icon: Sparkles },
];

const ACTIVE = new Set(['following', 'turning', 'blocked', 'recovering', 'waiting']);

/** Mode switch, and in Classical mode the room picker and navigation status. */
export function NavControls(p: Props) {
  const selectId = useId();
  const [choice, setChoice] = useState('');
  const reachable = p.options.filter((o) => o.reachable);
  const blocked = p.options.filter((o) => !o.reachable);
  // keep the selection valid as reachability changes
  useEffect(() => {
    if (choice && !reachable.some((o) => o.id === choice)) setChoice('');
  }, [choice, reachable]);
  // follow goals set elsewhere (map tap, API): show the room, or clear for a point goal
  const goalRegion = p.status.goal ? (p.status.goal.regionId ?? '') : null;
  useEffect(() => {
    if (goalRegion !== null) setChoice(goalRegion);
  }, [goalRegion]);
  const active = ACTIVE.has(p.status.state);
  const tone =
    p.status.state === 'failed' || p.status.state === 'unavailable'
      ? 'text-amber-200'
      : p.status.state === 'arrived'
        ? 'text-emerald-200'
        : 'text-slate-200';
  // Screen readers hear state changes only, not the distance ticking down.
  const announce =
    p.mode !== 'classical' || (p.status.state === 'idle' && !p.status.message)
      ? ''
      : p.status.state === 'following'
        ? `Going to ${p.status.goal?.label ?? ''}`
        : navSummary(p.status);
  const radios = useRef<(HTMLButtonElement | null)[]>([]);
  const enabled = MODES.filter((m) => m.id !== 'agent');
  const onRadioKey = (e: React.KeyboardEvent) => {
    const step = e.key === 'ArrowRight' || e.key === 'ArrowDown' ? 1 : e.key === 'ArrowLeft' || e.key === 'ArrowUp' ? -1 : 0;
    if (!step) return;
    e.preventDefault();
    const i = enabled.findIndex((m) => m.id === p.mode);
    const next = enabled[(i + step + enabled.length) % enabled.length];
    p.onMode(next.id);
    radios.current[MODES.findIndex((m) => m.id === next.id)]?.focus();
  };

  return (
    <div className="space-y-2.5">
      <div role="radiogroup" aria-label="Navigation mode" className="grid grid-cols-3 gap-1 rounded-xl bg-black/30 p-1">
        {MODES.map((m, i) => {
          const soon = m.id === 'agent';
          const on = p.mode === m.id;
          const Icon = m.icon;
          return (
            <button
              key={m.id}
              ref={(el) => {
                radios.current[i] = el;
              }}
              type="button"
              role="radio"
              aria-checked={on}
              tabIndex={on ? 0 : -1}
              onKeyDown={onRadioKey}
              aria-disabled={soon || undefined}
              title={soon ? 'Agent navigation: coming soon (a separate, agentic way to drive)' : `${m.label} navigation`}
              onClick={() => !soon && p.onMode(m.id)}
              className={cx(
                'flex h-8 items-center justify-center gap-1 rounded-lg text-[11px] font-medium',
                on ? 'bg-teal-300/20 text-teal-100 ring-1 ring-teal-300/40' : 'text-slate-300 hover:bg-white/5',
                soon && 'cursor-not-allowed text-slate-400 hover:bg-transparent',
              )}
            >
              <Icon size={13} aria-hidden="true" />
              {m.label}
              {soon && <span className="sr-only"> (coming soon)</span>}
            </button>
          );
        })}
      </div>

      {p.mode === 'classical' && (
        <div className="space-y-2">
          {p.unavailable ? (
            <p className="flex gap-1.5 text-[11px] leading-snug text-amber-200">
              <Bot size={14} className="mt-px shrink-0" aria-hidden="true" />
              {p.unavailable}
            </p>
          ) : (
            <>
              <div className="flex gap-1.5">
                <label htmlFor={selectId} className="sr-only">
                  Go to room
                </label>
                <select
                  id={selectId}
                  value={choice}
                  onChange={(e) => setChoice(e.target.value)}
                  className="h-9 min-w-0 flex-1 rounded-lg border border-white/10 bg-slate-900 px-2 text-xs text-slate-100"
                >
                  <option value="">Go to room…</option>
                  <optgroup label="Reachable">
                    {reachable.map((o) => (
                      <option key={o.id} value={o.id}>
                        {o.label}
                      </option>
                    ))}
                  </optgroup>
                  {blocked.length > 0 && (
                    <optgroup label="Can't reach from here">
                      {blocked.map((o) => (
                        <option key={o.id} value={o.id} disabled>
                          {o.label} — {(p.floorLabels[o.floor] ?? o.floor).toLowerCase()} · {shortReason(o.reason)}
                        </option>
                      ))}
                    </optgroup>
                  )}
                </select>
                <button
                  type="button"
                  disabled={!choice}
                  onClick={() => choice && p.onGo(choice)}
                  className="h-9 rounded-lg bg-teal-300 px-3 text-xs font-semibold text-slate-950 hover:bg-teal-200 disabled:cursor-not-allowed disabled:bg-white/10 disabled:text-slate-400"
                >
                  Go
                </button>
              </div>
              <p className="text-[11px] leading-snug text-slate-300">Or tap a spot on the robot map. Driving by hand cancels the goal.</p>
            </>
          )}
          {(p.status.goal || p.status.message) && p.status.state !== 'idle' ? (
            <div className="flex items-center gap-2 rounded-lg bg-white/5 px-2 py-1.5">
              <p className={cx('min-w-0 flex-1 text-[11px] leading-snug', tone)}>
                {navSummary(p.status)}
                {active && p.status.route.length > 2 && (
                  <span className="block truncate text-[11px] text-slate-300">via {p.status.route.slice(1, -1).join(' › ')}</span>
                )}
              </p>
              {active && (
                <button
                  type="button"
                  onClick={p.onCancel}
                  aria-label="Stop navigation"
                  className="flex h-7 shrink-0 items-center gap-1 rounded-md bg-white/10 px-2 text-[11px] text-slate-100 hover:bg-white/15"
                >
                  <Square size={11} aria-hidden="true" /> Stop
                </button>
              )}
            </div>
          ) : (
            p.status.state === 'idle' && p.status.message && <p className="text-[11px] text-slate-300">{p.status.message}</p>
          )}
        </div>
      )}
      <p className="sr-only" role="status" aria-live="polite">
        {announce}
      </p>
      {p.mode === 'agent' && <p className="text-[11px] text-slate-300">Agent navigation is coming soon.</p>}
    </div>
  );
}

function shortReason(r?: string): string {
  if (!r) return 'unreachable';
  if (r.startsWith('Other floor')) return 'needs stairs';
  if (r.startsWith('Not on')) return 'not mapped';
  if (r.startsWith('No passable')) return 'no route';
  if (r.startsWith('Too tight')) return 'too tight';
  return 'unavailable';
}
