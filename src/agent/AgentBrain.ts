/**
 * AgentBrain: a small manual tool-use loop over the proxy.
 *
 *   user text -> Claude (via proxy) -> tool_use blocks -> AgentBridge -> tool_result -> ... -> final text
 *
 * The model, max_tokens and the API key are decided by the proxy; this side only
 * sends `system`, `tools` and `messages`. Assistant content goes back unchanged
 * (thinking blocks included), and history is trimmed at user-turn boundaries to
 * stay under the proxy's size limits.
 */
import type { AgentBridge, ToolCall } from './AgentBridge';
import { AgentTransportError, type AgentMessage, type AgentTransport } from './transport';

export type ChatEntry =
  | { kind: 'user'; text: string }
  | { kind: 'assistant'; text: string }
  | { kind: 'tool'; text: string; ok: boolean }
  | { kind: 'error'; text: string };

const MAX_STEPS = 24;
const MAX_BODY_CHARS = 48_000;
const MAX_MESSAGES = 36;

const SYSTEM = `You are the navigation agent of a legged robot in a physics simulation of a two-floor house. You drive it with tools; the user talks to you in a chat panel.

What you know comes only from the robot: its pose estimate on its own map, its LiDAR and depth camera, and a labelled floor plan (rooms, doorways). Coordinates are map-frame metres; headings are degrees counter-clockwise from +x.

How to get somewhere:
1. observe, then list_rooms (once per task is enough unless the floor changes).
2. Plan a route through doorways yourself: from where you are, walk_to the doorway approach point on your side, then the approach point on the far side, room by room, then the target room's centre. Keep each walk_to short and straight (it does not steer around walls).
3. If a move comes back blocked or stuck, observe, then recover: back up a little, turn, take a slightly different point, or try another doorway. Give up after a few honest attempts and say why.
Stairs and doorways marked not passable cannot be used: tell the user if the goal needs them. If the robot falls, say so and stop.

Reply in one or two short sentences. Say what you are doing, not how the tools work.`;

/** Tool result summary for the chat log. */
function describe(call: ToolCall, content: unknown, error?: string): string {
  if (error) return `${call.name}: ${error}`;
  const c = content as Record<string, unknown> | null;
  const i = call.input;
  switch (call.name) {
    case 'walk_to':
      return `walk_to (${Number(i.x).toFixed(1)}, ${Number(i.y).toFixed(1)}) → ${c?.outcome}${c?.detail ? `: ${c.detail}` : ''}`;
    case 'walk':
      return `walk ${Number(i.distance_m).toFixed(1)} m → ${c?.outcome}`;
    case 'turn':
      return `turn ${Math.round(Number(i.degrees))}° → ${c?.outcome}`;
    case 'observe': {
      const room = (c?.room as { label?: string } | null)?.label;
      return `observe → ${c?.localized ? `in ${room ?? 'an unlabelled area'}` : 'not localized'}`;
    }
    case 'list_rooms':
      return `list_rooms → ${(c?.rooms as unknown[] | undefined)?.length ?? 0} rooms`;
    default:
      return call.name;
  }
}

export class AgentBrain {
  private messages: AgentMessage[] = [];
  readonly log: ChatEntry[] = [];
  costUsd = 0;
  running = false;
  private abort: AbortController | null = null;
  private listeners = new Set<() => void>();

  constructor(
    private readonly transport: AgentTransport,
    private readonly bridge: AgentBridge,
    /** Stops the robot's current motion (cancel). */
    private readonly halt: (why: string) => void,
  ) {}

  get available(): boolean {
    return this.transport.available;
  }

  onChange(fn: () => void): () => void {
    this.listeners.add(fn);
    return () => this.listeners.delete(fn);
  }
  private emit() {
    for (const fn of this.listeners) fn();
  }
  private push(e: ChatEntry) {
    this.log.push(e);
    this.emit();
  }

  /** Stop the loop and the robot. The pending tool call still gets its result. */
  cancel(why = 'Stopped.'): void {
    if (!this.running) return;
    this.abort?.abort();
    this.halt(why);
  }

  reset(): void {
    this.cancel();
    this.messages = [];
    this.log.length = 0;
    this.emit();
  }

  async send(text: string): Promise<void> {
    const t = text.trim();
    if (!t || this.running) return;
    this.push({ kind: 'user', text: t });
    // After a cancel the history can end with a user tool_result turn: add the text to it.
    const last = this.messages[this.messages.length - 1];
    if (last?.role === 'user' && Array.isArray(last.content)) last.content.push({ type: 'text', text: t });
    else if (last?.role === 'user' && typeof last.content === 'string') last.content += `\n\n${t}`;
    else this.messages.push({ role: 'user', content: t });

    this.running = true;
    this.abort = new AbortController();
    const signal = this.abort.signal;
    this.emit();
    try {
      for (let step = 0; step < MAX_STEPS; step++) {
        if (signal.aborted) break;
        const res = await this.transport.send({ system: SYSTEM, tools: this.bridge.tools, messages: this.trimmed() }, signal);
        this.costUsd += res.cost_usd ?? 0;
        this.messages.push({ role: 'assistant', content: res.content });
        for (const b of res.content) if (b.type === 'text' && typeof b.text === 'string' && b.text.trim()) this.push({ kind: 'assistant', text: b.text.trim() });

        if (res.stop_reason === 'refusal') {
          this.push({ kind: 'error', text: 'The model declined this request.' });
          this.messages.pop(); // a refused turn can't be continued
          break;
        }
        if (res.stop_reason !== 'tool_use') {
          if (res.stop_reason === 'max_tokens') this.push({ kind: 'error', text: 'The reply was cut off.' });
          break;
        }
        const results: Record<string, unknown>[] = [];
        for (const b of res.content) {
          if (b.type !== 'tool_use') continue;
          const call: ToolCall = { name: String(b.name), input: (b.input as Record<string, unknown>) ?? {} };
          let content: unknown, error: string | undefined, ok = false;
          if (signal.aborted) error = 'Cancelled by the user.';
          else {
            try {
              const r = await this.bridge.execute(call);
              ({ content, error, ok } = r);
            } catch (e) {
              error = (e as Error).message;
            }
          }
          this.push({ kind: 'tool', text: describe(call, content, error), ok: ok && !error });
          results.push({
            type: 'tool_result',
            tool_use_id: b.id,
            content: JSON.stringify(error ? { error } : content),
            ...(error ? { is_error: true } : {}),
          });
        }
        this.messages.push({ role: 'user', content: results });
      }
    } catch (e) {
      if (signal.aborted) {
        // cancelled mid-request: the history ends with a user turn, which the next send extends
      } else if (e instanceof AgentTransportError) this.push({ kind: 'error', text: e.message });
      else this.push({ kind: 'error', text: 'Could not reach the agent service.' });
    } finally {
      this.running = false;
      this.abort = null;
      this.emit();
    }
  }

  /** Recent history that fits the proxy limits, starting at a plain user message. */
  private trimmed(): AgentMessage[] {
    let start = 0;
    const size = (from: number) => JSON.stringify(this.messages.slice(from)).length;
    while ((this.messages.length - start > MAX_MESSAGES || size(start) > MAX_BODY_CHARS) && start < this.messages.length - 1) {
      // advance to the next user message that starts a turn (plain text, not tool results)
      let next = start + 1;
      while (next < this.messages.length - 1 && !(this.messages[next].role === 'user' && typeof this.messages[next].content === 'string')) next++;
      if (next >= this.messages.length - 1) break;
      start = next;
    }
    let out = this.messages.slice(start);
    // One long task can outgrow the limit on its own: shorten older tool results (keep the last 6 messages whole).
    if (JSON.stringify(out).length > MAX_BODY_CHARS) {
      out = out.map((m, k) =>
        k >= out.length - 6 || m.role !== 'user' || !Array.isArray(m.content)
          ? m
          : { ...m, content: m.content.map((b) => (b.type === 'tool_result' ? { ...b, content: '{"note":"older result omitted"}' } : b)) },
      );
    }
    return out;
  }
}
