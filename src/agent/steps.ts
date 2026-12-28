/**
 * Plain-language view of an agent run, for the captions and the mission log.
 * The log itself (AgentBrain) stays a flat list; everything here is derived from it.
 */
import { SONIC_MOVES } from '../sim/sonic/moves';
import type { ToolCall } from './AgentBridge';
import type { ChatEntry } from './AgentBrain';

export type ToolEntry = Extract<ChatEntry, { kind: 'tool' }>;

/** One user request and everything the agent did about it. `id` is its index in the log. */
export interface Turn {
  id: number;
  question: string;
  entries: ChatEntry[];
}

export function turnsOf(log: readonly ChatEntry[]): Turn[] {
  const turns: Turn[] = [];
  log.forEach((e, id) => {
    if (e.kind === 'user') turns.push({ id, question: e.text, entries: [] });
    else turns[turns.length - 1]?.entries.push(e);
  });
  return turns;
}

export const toolsOf = (t: Turn | undefined): ToolEntry[] => (t?.entries.filter((e) => e.kind === 'tool') as ToolEntry[] | undefined) ?? [];

/** What the call is called while it runs, and once it is over. */
function phrases({ name, input }: ToolCall): [doing: string, done: string, act: string] {
  switch (name) {
    case 'observe':
      return ['Checking its position', 'Checked its position', 'check its position'];
    case 'list_rooms':
      return ['Reading its map', 'Read its map', 'read its map'];
    case 'look':
      return ['Looking', 'Looked', 'look'];
    case 'walk_to':
      return ['Walking', 'Walked', 'walk'];
    case 'approach':
      return ['Walking closer', 'Walked closer', 'walk closer'];
    case 'walk':
      return Number(input.distance_m) < 0 ? ['Backing up', 'Backed up', 'back up'] : ['Walking forward', 'Walked forward', 'walk forward'];
    case 'turn':
      return Number(input.degrees) < 0 ? ['Turning right', 'Turned right', 'turn right'] : ['Turning left', 'Turned left', 'turn left'];
    case 'perform': {
      const move = SONIC_MOVES.find((m) => m.id === input.move)?.label ?? String(input.move);
      return [`Performing ${move}`, `Performed ${move}`, `perform ${move}`];
    }
    case 'stop':
      return ['Stopping', 'Stood still', 'stop'];
    default:
      return [name, name, name];
  }
}

const OUTCOMES: Record<string, string> = {
  blocked: 'blocked',
  stuck: 'got stuck',
  timeout: 'ran out of time',
  fallen: 'fell over',
  cancelled: 'stopped',
  not_localized: 'position unknown',
  too_far: 'too far',
  unavailable: 'needs SONIC',
  no_space: 'not enough room',
};

/** Outcomes where the robot never started, so "Walked" would be untrue. */
const REFUSED = new Set(['not_localized', 'too_far', 'unavailable', 'no_space', 'error']);

export interface StepView {
  title: string;
  /** Short measurement or outcome, e.g. "1.28 m" or "blocked". */
  result: string;
}

export function viewStep(e: ToolEntry): StepView {
  const [doing, done, act] = phrases(e.call);
  if (e.status === 'running') return { title: doing, result: 'now' };
  const c = (e.content ?? {}) as Record<string, unknown>;
  const outcome = typeof c.outcome === 'string' ? c.outcome : '';
  if (e.status === 'failed') return { title: !outcome || REFUSED.has(outcome) ? `Couldn't ${act}` : done, result: OUTCOMES[outcome] ?? 'failed' };
  if (e.call.name === 'observe') {
    const room = (c.room as { label?: string } | null | undefined)?.label;
    const u = c.position_uncertainty_m;
    return { title: room ? `Located itself: ${room}` : done, result: c.localized ? (typeof u === 'number' ? `±${u.toFixed(2)} m` : '') : 'position unknown' };
  }
  if (e.call.name === 'list_rooms') return { title: done, result: Array.isArray(c.rooms) ? `${c.rooms.length} rooms` : 'no rooms' };
  if (e.call.name === 'turn') return { title: done, result: `${Math.abs(Math.round(Number(e.call.input.degrees)))}°` };
  if (typeof c.travelled_m === 'number') return { title: done, result: `${c.travelled_m.toFixed(2)} m` };
  return { title: done, result: '' };
}

/**
 * The one line to show over the scene. While the agent works this is what it said
 * with its latest action; most actions come without words, so then it is the action itself.
 */
export function captionOf(turn: Turn, running: boolean): string {
  const last = turn.entries[turn.entries.length - 1];
  if (!running) return last ? (last.kind === 'tool' ? viewStep(last).title : last.text) : '';
  if (!last || last.kind === 'user') return 'Thinking';
  if (last.kind === 'error' || last.kind === 'note') return last.text;
  const said = turn.entries.findLast((e) => e.kind === 'assistant' && e.step === last.step);
  if (said) return (said as { text: string }).text;
  return last.kind === 'tool' ? viewStep(last).title : last.text;
}
