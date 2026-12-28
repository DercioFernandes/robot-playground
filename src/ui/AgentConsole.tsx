import { ArrowUp, ChevronDown, ListTree, RotateCcw, Square, X } from 'lucide-react';
import { useEffect, useReducer, useRef, useState, type ReactNode } from 'react';
import type { AgentBrain } from '../agent/AgentBrain';
import type { AgentRobot } from '../agent/AgentRobot';
import { captionOf, toolsOf, turnsOf, viewStep, type ToolEntry, type Turn } from '../agent/steps';
import { cx } from './primitives';

const EXAMPLES = ['Go to the nearest chair', 'Go to the kitchen', 'What can you see?'];
/** The ticker keeps the newest steps; the log has them all. */
const TICKER = 6;

interface Props {
  brain: AgentBrain;
  body: AgentRobot;
  /** Agent mode is selected (sending a message selects it). */
  active: boolean;
  onActivate: () => void;
  logOpen: boolean;
  onLog: (open: boolean) => void;
  /** Width of the docked log, or 0 when it covers the view instead (small screens). */
  dock: number;
  small: boolean;
  /** Width taken by a panel on the left that reaches down beside the caption. */
  leftInset: number;
  disabled: boolean;
  /** Requests before this log index are no longer shown over the scene (still in the log). */
  hiddenBefore: number;
  /** Classical navigation status, shown when the agent has nothing to say. */
  nav: { text: string; active: boolean; onStop: () => void } | null;
  /** One line shown over the scene when nothing is going on. */
  hint: string;
  /** Sits above the caption on touch screens. */
  joystick: ReactNode;
  /** Top edge of the stage, so the 3D view can keep the robot above it. */
  onOcclude: (top: number | null) => void;
}

/**
 * The conversation with the robot, in two views that are never on screen together:
 * a caption over the scene while you watch, and a mission log when you want the evidence.
 */
export function AgentConsole(p: Props) {
  const { brain, body, logOpen, onLog, onOcclude } = p;
  const [, rerender] = useReducer((n: number) => n + 1, 0);
  const [draft, setDraft] = useState('');
  const [picked, setPicked] = useState<ToolEntry | null>(null);
  const stageRef = useRef<HTMLDivElement>(null);
  const logBtn = useRef<HTMLButtonElement>(null);
  const wasOpen = useRef(false);

  useEffect(() => {
    const a = brain.onChange(rerender);
    const b = body.onChange(rerender);
    return () => {
      a();
      b();
    };
  }, [brain, body]);

  useEffect(() => {
    if (wasOpen.current && !logOpen) logBtn.current?.focus();
    wasOpen.current = logOpen;
  }, [logOpen]);

  useEffect(() => {
    const el = stageRef.current;
    if (logOpen || !el) return onOcclude(null);
    const report = () => onOcclude(el.getBoundingClientRect().top);
    const ro = new ResizeObserver(report);
    ro.observe(el);
    addEventListener('resize', report);
    return () => {
      ro.disconnect();
      removeEventListener('resize', report);
      onOcclude(null);
    };
  }, [logOpen, onOcclude]);

  const turns = turnsOf(brain.log);
  const latest = turns[turns.length - 1];
  const turn = latest && (brain.running || latest.id >= p.hiddenBefore) ? latest : undefined;

  const send = (t: string) => {
    if (!t.trim() || brain.running || p.disabled) return;
    if (!p.active) p.onActivate();
    setDraft('');
    setPicked(null);
    void brain.send(t);
  };
  const openLog = (step: ToolEntry | null) => {
    setPicked(step);
    onLog(true);
  };

  const composer = (inLog: boolean) => (
    <Composer
      brain={brain}
      draft={draft}
      onDraft={setDraft}
      onSend={send}
      disabled={p.disabled}
      className={inLog ? 'bg-slate-800' : 'bg-slate-900/95'}
      extra={
        !inLog &&
        turns.length > 0 && (
          <button ref={logBtn} type="button" onClick={() => openLog(null)} aria-label="Mission log" className="flex h-11 shrink-0 items-center gap-2 rounded-full px-3 text-[15px] font-medium text-white hover:bg-white/10">
            <ListTree size={18} aria-hidden="true" /> {!p.small && 'Mission log'}
          </button>
        )
      }
    />
  );

  if (logOpen)
    return (
      <MissionLog
        turns={turns}
        brain={brain}
        picked={picked}
        onPick={setPicked}
        onClose={() => onLog(false)}
        docked={p.dock > 0}
      >
        {composer(true)}
      </MissionLog>
    );

  const caption = turn ? captionOf(turn, brain.running) : (p.nav?.text ?? '');
  const steps = toolsOf(turn).slice(-(p.small ? 3 : TICKER));
  const quiet = !caption;
  return (
    <>
      <div
        aria-hidden="true"
        className={cx('pointer-events-none absolute inset-x-0 bottom-0 bg-linear-to-t from-[#100d09]/95 to-transparent', quiet ? 'h-56 via-[#100d09]/55' : 'h-[27rem] via-[#100d09]/80')}
      />
      <div style={{ left: p.leftInset }} className="pointer-events-none absolute inset-x-0 bottom-0 z-10 flex flex-col items-center px-3 pb-[max(0.75rem,env(safe-area-inset-bottom))] sm:px-6 sm:pb-6">
        {!brain.running && p.joystick && <div className="mb-3 self-start">{p.joystick}</div>}
        <div ref={stageRef} className="flex w-full max-w-[56rem] flex-col items-stretch gap-3 sm:gap-4">
          {turn && <p className="line-clamp-2 text-center text-[15px] text-slate-200 sm:text-[17px]">You: {turn.question}</p>}
          <p
            aria-live="polite"
            className={cx(
              'line-clamp-5 text-balance text-center font-medium text-white empty:hidden',
              caption.length > 220 ? 'text-base leading-snug sm:text-xl' : caption.length > 110 ? 'text-lg leading-snug sm:text-[1.6rem]' : 'text-[1.35rem] leading-tight sm:text-[2.1rem]',
            )}
          >
            {caption}
          </p>
          {steps.length > 0 && (
            <ol aria-label="Steps so far" className="flex justify-center gap-1.5">
              {steps.map((s, k) => {
                const now = k === steps.length - 1;
                const v = viewStep(s);
                const failed = s.status === 'failed';
                return (
                  <li key={toolsOf(turn).length - steps.length + k} className="min-w-0 max-w-36 flex-1">
                    <button
                      type="button"
                      onClick={() => openLog(s)}
                      title={`${v.title}${v.result ? ` · ${v.result}` : ''}. Open in the mission log`}
                      className={cx(
                        'pointer-events-auto block min-h-11 w-full border-t-[3px] pt-2 text-left text-[13px] leading-tight sm:text-sm',
                        failed ? 'border-amber-300 text-amber-100' : now ? 'border-accent-400 text-white' : 'border-white/60 text-slate-200 hover:border-white hover:text-white',
                        now && 'font-semibold',
                      )}
                    >
                      <span className="line-clamp-2">{v.title.split(':')[0]}{failed && `, ${v.result}`}</span>
                    </button>
                  </li>
                );
              })}
            </ol>
          )}
          {quiet && (
            <div className="flex flex-wrap items-center justify-center gap-x-4 gap-y-2">
              <p className="text-center text-sm text-slate-200">{p.hint}</p>
              {brain.available && !p.small && (
                <div className="flex gap-1.5">
                  {EXAMPLES.map((e) => (
                    <button key={e} type="button" disabled={p.disabled} onClick={() => send(e)} className="pointer-events-auto min-h-9 rounded-full bg-slate-900/90 px-3.5 text-sm text-white hover:bg-slate-800">
                      {e}
                    </button>
                  ))}
                </div>
              )}
            </div>
          )}
          {!turn && p.nav?.active && (
            <button type="button" onClick={p.nav.onStop} className="pointer-events-auto flex min-h-11 items-center gap-2 self-center rounded-full bg-white px-5 text-[15px] font-medium text-slate-950 hover:bg-slate-200">
              <Square size={13} fill="currentColor" aria-hidden="true" /> Stop navigation
            </button>
          )}
          <div className="pointer-events-auto">{composer(false)}</div>
        </div>
      </div>
    </>
  );
}

function Composer(p: { brain: AgentBrain; draft: string; onDraft: (t: string) => void; onSend: (t: string) => void; disabled: boolean; className: string; extra: ReactNode }) {
  const { brain } = p;
  return (
    <form
      className={cx('flex h-[3.75rem] items-center gap-1 rounded-full pl-5 pr-2 focus-within:ring-2 focus-within:ring-accent-400', p.className)}
      onSubmit={(e) => {
        e.preventDefault();
        p.onSend(p.draft);
      }}
    >
      <label className="sr-only" htmlFor="agent-input">
        Tell the robot what to do
      </label>
      <input
        id="agent-input"
        value={p.draft}
        maxLength={500}
        autoComplete="off"
        onChange={(e) => p.onDraft(e.target.value)}
        disabled={!brain.available}
        placeholder={!brain.available ? 'The agent is not set up in this build' : brain.running ? 'Working on it' : brain.log.length ? 'What next?' : 'Tell the robot what to do'}
        className="h-11 min-w-0 flex-1 bg-transparent text-base text-white outline-none placeholder:text-slate-200 disabled:cursor-not-allowed sm:text-[17px]"
      />
      {p.extra}
      {brain.running ? (
        <button type="button" onClick={() => brain.cancel('Stopped.')} aria-label="Stop the robot" className="grid h-11 w-11 shrink-0 place-items-center rounded-full bg-white text-slate-950 hover:bg-slate-200">
          <Square size={14} fill="currentColor" />
        </button>
      ) : (
        <button
          type="submit"
          disabled={!p.draft.trim() || p.disabled || !brain.available}
          aria-label="Send"
          className="grid h-11 w-11 shrink-0 place-items-center rounded-full bg-accent-400 text-slate-950 hover:bg-accent-300 disabled:bg-white/10 disabled:text-slate-400"
        >
          <ArrowUp size={20} />
        </button>
      )}
    </form>
  );
}

function MissionLog(p: { turns: Turn[]; brain: AgentBrain; picked: ToolEntry | null; onPick: (e: ToolEntry | null) => void; onClose: () => void; docked: boolean; children: ReactNode }) {
  const { turns, brain, onClose } = p;
  const closeRef = useRef<HTMLButtonElement>(null);
  const scroller = useRef<HTMLDivElement>(null);
  // Stay at the newest entry unless the reader has scrolled up or is looking at a picked step.
  const follow = useRef(!p.picked);
  const [unfolded, setUnfolded] = useState<Set<number>>(() => new Set());
  const last = turns[turns.length - 1];

  useEffect(() => {
    closeRef.current?.focus();
    const onKey = (e: KeyboardEvent) => e.key === 'Escape' && !document.querySelector('[aria-modal="true"]') && onClose();
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [onClose]);

  const size = brain.log.length;
  const tail = brain.log[size - 1];
  const tailState = tail?.kind === 'tool' ? tail.status : '';
  useEffect(() => {
    const el = scroller.current;
    if (el && follow.current) el.scrollTop = el.scrollHeight;
  }, [size, tailState]);
  useEffect(() => {
    if (p.picked) scroller.current?.querySelector('[data-picked]')?.scrollIntoView({ block: 'nearest' });
  }, [p.picked]);

  return (
    <aside
      aria-label="Mission log"
      className={cx('pointer-events-auto fixed inset-y-0 right-0 z-30 flex w-full flex-col bg-slate-950 motion-safe:animate-[slidein_0.25s_ease-out] sm:w-[27.5rem]', !p.docked && 'shadow-2xl')}
    >
      <div className="flex items-center justify-between py-3 pl-7 pr-3">
        <h2 className="text-base font-medium text-slate-300">Mission log</h2>
        <div className="flex">
          {turns.length > 0 && !brain.running && (
            <button type="button" aria-label="New conversation" title="New conversation" onClick={() => { brain.reset(); onClose(); }} className="grid h-11 w-11 place-items-center rounded-full text-slate-200 hover:bg-white/10 hover:text-white">
              <RotateCcw size={18} />
            </button>
          )}
          <button ref={closeRef} type="button" aria-label="Close the log" onClick={onClose} className="grid h-11 w-11 place-items-center rounded-full text-slate-200 hover:bg-white/10 hover:text-white">
            <X size={20} />
          </button>
        </div>
      </div>
      <div
        ref={scroller}
        onScroll={(e) => {
          const el = e.currentTarget;
          follow.current = el.scrollHeight - el.scrollTop - el.clientHeight < 40;
        }}
        className="min-h-0 flex-1 space-y-7 overflow-y-auto px-7 pb-4 [scrollbar-color:#4a4037_transparent] [scrollbar-width:thin]"
      >
        {turns.map((t) => (
          <TurnLog
            key={t.id}
            turn={t}
            running={brain.running && t === last}
            open={t === last || unfolded.has(t.id)}
            onToggle={
              t === last
                ? undefined
                : () => setUnfolded((s) => {
                    const n = new Set(s);
                    if (!n.delete(t.id)) n.add(t.id);
                    return n;
                  })
            }
            picked={p.picked}
            onPick={p.onPick}
          />
        ))}
      </div>
      <div className="px-4 pb-[max(1rem,env(safe-area-inset-bottom))] pt-3 sm:px-5">
        {p.children}
        {brain.costUsd > 0 && <p className="mt-2 pr-2 text-right text-xs text-slate-400">About ${brain.costUsd.toFixed(4)} this session</p>}
      </div>
    </aside>
  );
}

function TurnLog({ turn, running, open, onToggle, picked, onPick }: { turn: Turn; running: boolean; open: boolean; onToggle?: () => void; picked: ToolEntry | null; onPick: (e: ToolEntry | null) => void }) {
  const steps = toolsOf(turn);
  const mine = picked && steps.includes(picked) ? picked : null;
  // the picked frame is shown large, else the newest one
  const big = mine?.image ? mine : steps.findLast((s) => s.image);
  const end = turn.entries[turn.entries.length - 1];
  const shown = open ? turn.entries : end && end.kind !== 'tool' ? [end] : [];
  return (
    <section aria-label={turn.question}>
      <h3 className="text-pretty text-[1.4rem] font-semibold leading-tight text-white [overflow-wrap:anywhere]">{turn.question}</h3>
      {onToggle && steps.length > 0 && (
        <button type="button" aria-expanded={open} onClick={onToggle} className="mt-1 flex min-h-11 items-center gap-1.5 text-sm text-slate-300 hover:text-white">
          <ChevronDown size={16} aria-hidden="true" className={cx('transition-transform', !open && '-rotate-90')} /> {steps.length} {steps.length === 1 ? 'step' : 'steps'}
        </button>
      )}
      <ul className="mt-1.5">
        {shown.map((e, k) => {
          if (e.kind !== 'tool')
            return (
              <li key={k} className={cx('text-pretty py-2 text-[17px] leading-relaxed [overflow-wrap:anywhere]', e.kind === 'assistant' ? 'text-white' : e.kind === 'error' ? 'text-amber-200' : 'text-slate-300')}>
                {e.text}
              </li>
            );
          const v = viewStep(e);
          const failed = e.status === 'failed';
          return (
            <li key={k} className="relative pl-5" data-picked={e === mine || undefined}>
              <span aria-hidden="true" className={cx('absolute left-0 top-[1.1rem] h-2 w-2 rounded-full', failed ? 'bg-amber-300' : e.status === 'running' ? 'bg-accent-400 motion-safe:animate-pulse' : 'bg-slate-400')} />
              <button
                type="button"
                aria-expanded={e === mine}
                onClick={() => onPick(e === mine ? null : e)}
                className={cx('flex min-h-11 w-full items-center justify-between gap-3 py-1.5 text-left text-[15px] leading-snug text-white hover:text-accent-200', e === mine ? 'font-semibold' : 'font-medium')}
              >
                <span>{v.title}</span>
                <span className={cx('shrink-0 font-normal tabular-nums', failed ? 'text-amber-200' : 'text-slate-300')}>{v.result}</span>
              </button>
              {e === mine && e.status !== 'running' && <p className="-mt-1 mb-2 font-mono text-xs leading-relaxed text-slate-300 [overflow-wrap:anywhere]">{e.text}</p>}
              {e.image &&
                (e === big ? (
                  <img src={e.image} alt="What the robot's camera saw" className="mb-2 block w-full rounded-md" />
                ) : (
                  <button type="button" onClick={() => onPick(e)} aria-label="Enlarge this camera frame" className="mb-2 block">
                    <img src={e.image} alt="What the robot's camera saw" className="h-16 w-32 rounded-md object-cover object-top" />
                  </button>
                ))}
            </li>
          );
        })}
        {running && end?.kind !== 'tool' && <li className="py-2 text-[15px] text-slate-300">Thinking</li>}
      </ul>
    </section>
  );
}
