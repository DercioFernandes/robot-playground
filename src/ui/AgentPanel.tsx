import { RotateCcw, Send, Sparkles, Square, X } from 'lucide-react';
import { useEffect, useReducer, useRef, useState } from 'react';
import type { AgentBrain } from '../agent/AgentBrain';
import type { AgentRobot } from '../agent/AgentRobot';
import { Panel, cx } from './primitives';

const EXAMPLES = ['Go to the nearest chair', 'Go to the kitchen', 'What can you see?'];

interface Props {
  brain: AgentBrain;
  body: AgentRobot;
  /** Agent mode is selected (sending a message selects it). */
  active: boolean;
  onActivate: () => void;
}

/** Chat with the navigation agent (Claude via the proxy; the key never reaches the browser). */
export function AgentPanel({ brain, body, active, onActivate }: Props) {
  const [open, setOpen] = useState(false);
  const [text, setText] = useState('');
  const [, rerender] = useReducer((n: number) => n + 1, 0);
  const pillRef = useRef<HTMLButtonElement>(null);
  const inputRef = useRef<HTMLInputElement>(null);
  const logRef = useRef<HTMLDivElement>(null);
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
    if (open) {
      inputRef.current?.focus();
      const onKey = (e: KeyboardEvent) => e.key === 'Escape' && setOpen(false);
      window.addEventListener('keydown', onKey);
      wasOpen.current = true;
      return () => window.removeEventListener('keydown', onKey);
    }
    if (wasOpen.current) pillRef.current?.focus();
  }, [open]);

  // keep the newest message in view
  useEffect(() => {
    const el = logRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [brain.log.length, open]);

  const send = (t: string) => {
    if (!t.trim() || brain.running) return;
    if (!active) onActivate();
    setText('');
    void brain.send(t);
  };

  if (!open) {
    return (
      <button
        ref={pillRef}
        type="button"
        aria-expanded={false}
        aria-controls="agent-panel"
        onClick={() => setOpen(true)}
        className={cx(
          'pointer-events-auto flex max-w-[calc(100vw-1.5rem)] items-center gap-2 rounded-full border bg-slate-950/85 px-4 py-2.5 text-sm shadow-lg backdrop-blur-md hover:bg-slate-900/80',
          brain.running ? 'border-teal-300/40 text-teal-100' : 'border-white/10 text-slate-200',
        )}
      >
        <Sparkles size={16} className="shrink-0 text-teal-300" aria-hidden="true" />
        <span className="truncate">{brain.running ? (body.activity ?? 'Agent thinking…') : 'Agent'}</span>
      </button>
    );
  }

  return (
    <Panel className="pointer-events-auto flex max-h-[min(34rem,calc(100dvh-8rem))] w-[min(22rem,calc(100vw-1.5rem))] flex-col p-3.5" id="agent-panel" role="region" aria-label="Agent chat">
      <div className="mb-2 flex items-center justify-between gap-2">
        <div className="flex min-w-0 items-center gap-2 text-sm font-semibold text-white">
          <Sparkles size={16} className="shrink-0 text-teal-300" aria-hidden="true" /> Agent
          <span className="truncate text-[11px] font-normal text-slate-300">Claude · robot's own sensors</span>
        </div>
        <div className="flex shrink-0 gap-1">
          {brain.log.length > 0 && !brain.running && (
            <button type="button" aria-label="New conversation" title="New conversation" onClick={() => brain.reset()} className="rounded-lg p-1 text-slate-300 hover:bg-white/10 hover:text-white">
              <RotateCcw size={15} />
            </button>
          )}
          <button type="button" aria-label="Close agent panel" onClick={() => setOpen(false)} className="rounded-lg p-1 text-slate-300 hover:bg-white/10 hover:text-white">
            <X size={16} />
          </button>
        </div>
      </div>

      {!brain.available ? (
        <p className="text-xs leading-relaxed text-amber-200">The agent service isn't configured for this build (no proxy URL). Classical navigation still works.</p>
      ) : (
        <>
          <div ref={logRef} role="log" aria-live="polite" aria-label="Conversation" className="min-h-0 flex-1 space-y-1.5 overflow-y-auto pr-1 [scrollbar-width:thin]">
            {brain.log.length === 0 && (
              <p className="text-xs leading-relaxed text-slate-300">
                Tell the robot where to go or what to find. Claude works only from the robot's own sensors: its position on its own map, LiDAR, depth and the onboard camera. It plans the route and searches rooms itself.
              </p>
            )}
            {brain.log.map((e, k) =>
              e.kind === 'user' ? (
                <p key={k} className="ml-6 rounded-xl rounded-br-sm bg-teal-300/15 px-2.5 py-1.5 text-xs text-teal-50">
                  {e.text}
                </p>
              ) : e.kind === 'assistant' ? (
                <p key={k} className="mr-6 rounded-xl rounded-bl-sm bg-white/5 px-2.5 py-1.5 text-xs leading-relaxed text-slate-100">
                  {e.text}
                </p>
              ) : e.kind === 'tool' && e.image ? (
                <figure key={k} className="px-1">
                  <img src={e.image} alt="What the robot's camera saw" className="w-full max-w-[240px] rounded-md border border-white/10" />
                  <figcaption className="mt-0.5 font-mono text-[11px] text-slate-400">{e.text}</figcaption>
                </figure>
              ) : e.kind === 'tool' ? (
                <p key={k} className={cx('truncate px-1 font-mono text-[11px]', e.ok ? 'text-slate-400' : 'text-amber-200/90')} title={e.text}>
                  {e.text}
                </p>
              ) : (
                <p key={k} className="px-1 text-[11px] text-amber-200">
                  {e.text}
                </p>
              ),
            )}
            {brain.running && <p className="px-1 text-[11px] text-teal-200">{body.activity ?? 'Thinking…'}</p>}
          </div>

          {brain.log.length === 0 && (
            <div className="mt-2 flex flex-wrap gap-1.5">
              {EXAMPLES.map((e) => (
                <button key={e} type="button" onClick={() => send(e)} className="rounded-full border border-white/10 px-2.5 py-1 text-[11px] text-slate-200 hover:bg-white/10">
                  {e}
                </button>
              ))}
            </div>
          )}

          <form
            className="mt-2.5 flex gap-2"
            onSubmit={(e) => {
              e.preventDefault();
              send(text);
            }}
          >
            <label className="sr-only" htmlFor="agent-input">
              Message the agent
            </label>
            <input
              ref={inputRef}
              id="agent-input"
              value={text}
              maxLength={500}
              onChange={(e) => setText(e.target.value)}
              disabled={brain.running}
              placeholder={brain.running ? 'Working…' : 'Where should the robot go?'}
              className="min-w-0 flex-1 rounded-xl border border-white/10 bg-black/30 px-3 py-2 text-sm text-slate-100 placeholder:text-slate-400 disabled:cursor-not-allowed"
            />
            {brain.running ? (
              <button type="button" onClick={() => brain.cancel('Stopped.')} aria-label="Stop the agent" className="grid h-9 w-9 shrink-0 place-items-center rounded-xl bg-white/10 text-slate-100 hover:bg-white/15">
                <Square size={14} />
              </button>
            ) : (
              <button type="submit" disabled={!text.trim()} aria-label="Send" className="grid h-9 w-9 shrink-0 place-items-center rounded-xl bg-teal-300 text-slate-950 hover:bg-teal-200 disabled:bg-white/10 disabled:text-slate-400">
                <Send size={15} />
              </button>
            )}
          </form>
          {brain.costUsd > 0 && <p className="mt-1.5 text-right text-[10px] text-slate-400">≈ ${brain.costUsd.toFixed(4)} this session</p>}
        </>
      )}
    </Panel>
  );
}
