import { Send, Sparkles, X } from 'lucide-react';
import { useState } from 'react';
import { AGENT_TOOLS } from '../agent/AgentBridge';
import { Panel } from './primitives';

const EXAMPLES = ['Go to the kitchen', 'Walk to the office upstairs', 'Stop and look at the stairs'];

/** Placeholder for the future LLM agent. Wired to nothing: the input stays disabled. */
export function AgentPanel() {
  const [open, setOpen] = useState(false);
  if (!open) {
    return (
      <button
        type="button"
        onClick={() => setOpen(true)}
        className="pointer-events-auto flex items-center gap-2 rounded-full border border-white/10 bg-slate-950/70 px-4 py-2.5 text-sm text-slate-200 shadow-lg backdrop-blur-md hover:bg-slate-900/80"
      >
        <Sparkles size={16} className="text-teal-300" />
        Agent
        <span className="rounded-full bg-white/10 px-2 py-0.5 text-[10px] uppercase tracking-wider text-slate-300">Soon</span>
      </button>
    );
  }
  return (
    <Panel className="pointer-events-auto flex w-[min(22rem,calc(100vw-1.5rem))] flex-col p-3.5" role="dialog" aria-label="Agent chat (coming soon)">
      <div className="mb-2 flex items-center justify-between">
        <div className="flex items-center gap-2 text-sm font-semibold text-white">
          <Sparkles size={16} className="text-teal-300" /> Agent
          <span className="rounded-full bg-amber-300/15 px-2 py-0.5 text-[10px] font-medium uppercase tracking-wider text-amber-200">Coming soon</span>
        </div>
        <button type="button" aria-label="Close agent panel" onClick={() => setOpen(false)} className="rounded-lg p-1 text-slate-400 hover:bg-white/10 hover:text-white">
          <X size={16} />
        </button>
      </div>
      <p className="text-xs leading-relaxed text-slate-400">
        Soon you'll give the robot instructions in plain language. A language model will turn them into tool calls (
        {AGENT_TOOLS.slice(0, 4).map((t, i) => (
          <span key={t.name}>
            <code className="text-slate-300">{t.name}</code>
            {i < 3 ? ', ' : ''}
          </span>
        ))}
        …) that drive navigation and the walking policy.
      </p>
      <div className="mt-3 flex flex-wrap gap-1.5">
        {EXAMPLES.map((e) => (
          <span key={e} className="rounded-full border border-white/10 px-2.5 py-1 text-[11px] text-slate-400">
            “{e}”
          </span>
        ))}
      </div>
      <form className="mt-3 flex gap-2" onSubmit={(e) => e.preventDefault()}>
        <label className="sr-only" htmlFor="agent-input">
          Message the agent
        </label>
        <input
          id="agent-input"
          disabled
          placeholder="Agent is not connected yet"
          className="min-w-0 flex-1 rounded-xl border border-white/10 bg-black/30 px-3 py-2 text-sm text-slate-300 placeholder:text-slate-500 disabled:cursor-not-allowed"
        />
        <button type="submit" disabled aria-label="Send" className="grid h-9 w-9 place-items-center rounded-xl bg-white/10 text-slate-500 disabled:cursor-not-allowed">
          <Send size={15} />
        </button>
      </form>
    </Panel>
  );
}
