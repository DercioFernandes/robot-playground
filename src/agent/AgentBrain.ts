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
  /** `step` counts model replies within a request: words and tool calls of one reply share it. */
  | { kind: 'assistant'; text: string; step: number }
  /** Pushed when the call starts, then filled in. `text` is the technical one-line summary. */
  | { kind: 'tool'; step: number; call: ToolCall; status: 'running' | 'ok' | 'failed'; text: string; content?: unknown; image?: string }
  | { kind: 'error'; text: string }
  /** Something that happened to the run, e.g. the user stopped it. */
  | { kind: 'note'; text: string };

const MAX_STEPS = 24;
const MAX_BODY_CHARS = 48_000;
const MAX_MESSAGES = 36;

const SYSTEM = `You are the agent of a legged robot in a physics simulation of a house. You drive it with tools; the user talks to you in a chat panel.

Everything you know comes from the robot itself: its pose estimate on its own map, LiDAR and depth distances, its RGB camera (look), and the rooms and doorways on its map. Coordinates are map-frame metres; headings are degrees counter-clockwise from +x. Nothing tells you in advance whether a door is open: find out by looking or by trying.

Going to a room: observe, list_rooms, then plan a route through doorways yourself (approach point on this side, then on the far side, room by room) using short straight walk_to moves. Skip doorways that do not fit the robot.

Finding a thing ("the nearest chair", "something to sit on"): think about which rooms usually have it and which of those are close, go there, stand at the room's open spot and look; turn about 60-90 degrees and look again to scan the room. When you see it, approach it: bearing from the image ticks, distance from depth_by_bearing at that bearing (depth can hit a door frame or wall in front of the object: if the object looks farther than that, go to the doorway first). You have reached it only when approach returns stopped_in_front and a fresh look shows it right in front of you; otherwise keep going. Never say you are at something on the strength of one picture taken from afar. Say what you saw. If it is not there, try the next likely room.

When a move comes back blocked or stuck: look and observe, then recover (back up, turn, pick another point or another doorway). A doorway you cannot pass may be a closed door: check with look. Give up after a few honest attempts and say why. If it falls, say so and stop.

Other floors: list_rooms shows the stairs from this floor (start point, the room it is in, whether this robot's walking policy may take them) and the rooms on the other floors. To reach a room upstairs or downstairs: walk to the stairs' start point through doorways as usual, then take_stairs to that floor. After new_floor, call list_rooms again and carry on from there. Never try to walk up or down stairs with walk or walk_to. If take_stairs is refused or the stairs are not usable, tell the user why; heed a one-way warning before going.

Reply in one or two short sentences. Say what you are doing or what you see, not how the tools work.`;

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
    case 'perform':
      return `perform ${i.move} → ${c?.outcome}${c?.detail ? `: ${c.detail}` : ''}`;
    case 'observe': {
      const room = (c?.room as { label?: string } | null)?.label;
      return `observe → ${c?.localized ? `in ${room ?? 'an unlabelled area'}` : 'not localized'}`;
    }
    case 'list_rooms': {
      const st = (c?.stairs as unknown[] | undefined)?.length;
      return `list_rooms → ${(c?.rooms as unknown[] | undefined)?.length ?? 0} rooms, ${(c?.doorways as unknown[] | undefined)?.length ?? 0} doorways${st ? `, ${st} stair flight${st > 1 ? 's' : ''}` : ''}`;
    }
    case 'take_stairs':
      return `take_stairs to ${String(i.floor)} → ${c?.outcome}${c?.detail ? `: ${c.detail}` : ''}`;
    case 'look':
      return 'look → camera frame';
    case 'approach':
      return `approach ${Math.round(Number(i.bearing_deg))}°, ${Number(i.distance_m).toFixed(1)} m → ${c?.outcome}${c?.detail ? `: ${c.detail}` : ''}`;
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
  private stoppedWhy = '';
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
    if (!this.running || this.abort?.signal.aborted) return;
    this.stoppedWhy = why;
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
        for (const b of res.content) if (b.type === 'text' && typeof b.text === 'string' && b.text.trim()) this.push({ kind: 'assistant', text: b.text.trim(), step });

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
          const entry: ChatEntry = { kind: 'tool', step, call, status: 'running', text: call.name };
          this.push(entry);
          let content: unknown, error: string | undefined, ok = false, image: string | undefined;
          if (signal.aborted) error = 'Cancelled by the user.';
          else {
            try {
              const r = await this.bridge.execute(call);
              ({ content, error, ok, image } = r);
            } catch (e) {
              error = (e as Error).message;
            }
          }
          Object.assign(entry, {
            status: ok && !error ? 'ok' : 'failed',
            text: describe(call, content, error),
            content,
            ...(image ? { image: `data:image/jpeg;base64,${image}` } : {}),
          });
          this.emit();
          const text = JSON.stringify(error ? { error } : content);
          results.push({
            type: 'tool_result',
            tool_use_id: b.id,
            content: image && !error ? [{ type: 'image', source: { type: 'base64', media_type: 'image/jpeg', data: image } }, { type: 'text', text }] : text,
            ...(error ? { is_error: true } : {}),
          });
        }
        this.messages.push({ role: 'user', content: results });
        if (step === MAX_STEPS - 1 && !signal.aborted) this.push({ kind: 'note', text: `Stopped after ${MAX_STEPS} steps without finishing. Ask again to continue.` });
      }
    } catch (e) {
      if (signal.aborted) {
        // cancelled mid-request: the history ends with a user turn, which the next send extends
      } else if (e instanceof AgentTransportError) this.push({ kind: 'error', text: e.message });
      else this.push({ kind: 'error', text: 'Could not reach the agent service.' });
    } finally {
      if (signal.aborted && this.log.length) this.log.push({ kind: 'note', text: this.stoppedWhy });
      this.running = false;
      this.abort = null;
      this.emit();
    }
  }

  /** Recent history that fits the proxy limits, starting at a plain user message. */
  //
  // History is append-only whenever it fits. Claude Haiku 5.5's thinking blocks
  // are bound to the exact conversation before them, so an edit (dropping old
  // turns, shortening old results, removing old camera frames) invalidates the
  // thinking blocks after it; the proxy sets prefix_mismatch_behavior: "drop_block"
  // so the API drops those blocks instead of rejecting the request.
  private trimmed(): AgentMessage[] {
    return dropOldImages(this.trimText());
  }

  private trimText(): AgentMessage[] {
    let start = 0;
    const size = (from: number) => textSize(this.messages.slice(from));
    while ((this.messages.length - start > MAX_MESSAGES || size(start) > MAX_BODY_CHARS) && start < this.messages.length - 1) {
      // advance to the next user message that starts a turn (plain text, not tool results)
      let next = start + 1;
      while (next < this.messages.length - 1 && !(this.messages[next].role === 'user' && typeof this.messages[next].content === 'string')) next++;
      if (next >= this.messages.length - 1) break;
      start = next;
    }
    let out = this.messages.slice(start);
    // One long task can outgrow the limit on its own: shorten older tool results (keep the last 6 messages whole).
    if (textSize(out) > MAX_BODY_CHARS) {
      out = out.map((m, k) => {
        if (k >= out.length - 6 || m.role !== 'user' || !Array.isArray(m.content)) return m;
        return { ...m, content: m.content.map((b) => (b.type === 'tool_result' ? { ...b, content: '{"note":"older result omitted"}' } : b)) };
      });
    }
    return out;
  }
}

const KEEP_IMAGES = 6;

/** Size of the history without image data (images are limited by count instead). */
function textSize(msgs: AgentMessage[]): number {
  return JSON.stringify(msgs, (k, v) => (k === 'data' && typeof v === 'string' ? '' : v)).length;
}

/** Keep only the newest camera frames; older ones become a short note (proxy allows 8). */
function dropOldImages(msgs: AgentMessage[]): AgentMessage[] {
  let seen = 0;
  const out = [...msgs];
  for (let m = out.length - 1; m >= 0; m--) {
    const msg = out[m];
    if (msg.role !== 'user' || !Array.isArray(msg.content)) continue;
    let changed = false;
    const content = msg.content.map((b) => {
      if (b.type !== 'tool_result' || !Array.isArray(b.content)) return b;
      const inner = (b.content as Record<string, unknown>[]).map((c) => {
        if (c.type !== 'image') return c;
        if (++seen <= KEEP_IMAGES) return c;
        changed = true;
        return { type: 'text', text: '[older camera frame omitted]' };
      });
      return { ...b, content: inner };
    });
    if (changed) out[m] = { ...msg, content };
  }
  return out;
}
