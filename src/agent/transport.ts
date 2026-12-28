/**
 * Client-side transport to the agent proxy (see proxy/).
 *
 * The browser only knows the proxy URL, which is public. It never holds an
 * API key: the proxy adds it server-side and decides model and max_tokens.
 * The agent brain (tool-use loop, prompts, chat UI) is built on top of this later.
 */
import type { ToolDefinition } from './AgentBridge';

export type AgentRole = 'user' | 'assistant';

/** Content blocks follow the Claude Messages API shape; kept loose on purpose. */
export interface AgentMessage {
  role: AgentRole;
  content: string | Record<string, unknown>[];
}

export interface AgentRequest {
  messages: AgentMessage[];
  system?: string;
  tools?: ToolDefinition[];
}

export interface AgentResponse {
  id: string;
  model: string;
  stop_reason: string | null;
  content: Record<string, unknown>[];
  usage: { input_tokens: number; output_tokens: number };
  /** Proxy's estimate of what this call cost, in USD. */
  cost_usd: number;
}

export interface AgentTransport {
  readonly available: boolean;
  send(req: AgentRequest, signal?: AbortSignal): Promise<AgentResponse>;
}

export class AgentTransportError extends Error {
  readonly status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

/** Proxy base URL from the build env, e.g. https://robot-playground-agent-proxy.<you>.workers.dev */
export const AGENT_PROXY_URL: string = (import.meta.env.VITE_AGENT_PROXY_URL ?? '').replace(/\/+$/, '');

const RATE_LIMIT_WAIT_MS = 15_000;
const RATE_LIMIT_RETRIES = 5;

function pause(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    const stop = () => {
      clearTimeout(t);
      reject(new DOMException('Aborted', 'AbortError'));
    };
    const t = setTimeout(() => {
      signal?.removeEventListener('abort', stop);
      resolve();
    }, ms);
    if (signal?.aborted) stop();
    else signal?.addEventListener('abort', stop, { once: true });
  });
}

export class ProxyTransport implements AgentTransport {
  private readonly baseUrl: string;
  constructor(baseUrl: string = AGENT_PROXY_URL) {
    this.baseUrl = baseUrl;
  }

  get available(): boolean {
    return this.baseUrl.length > 0;
  }

  async send(req: AgentRequest, signal?: AbortSignal): Promise<AgentResponse> {
    // The proxy allows a few requests a minute per visitor; a long task can hit that. Wait it out.
    for (let attempt = 0; ; attempt++) {
      try {
        return await this.request(req, signal);
      } catch (e) {
        const busy = e instanceof AgentTransportError && e.status === 429 && /too many requests/i.test(e.message);
        if (!busy || attempt >= RATE_LIMIT_RETRIES) throw e;
        await pause(RATE_LIMIT_WAIT_MS, signal);
      }
    }
  }

  private async request(req: AgentRequest, signal?: AbortSignal): Promise<AgentResponse> {
    if (!this.available) throw new AgentTransportError(0, 'Agent proxy URL is not configured.');
    const res = await fetch(`${this.baseUrl}/v1/agent/messages`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(req),
      signal,
    });
    const data = (await res.json().catch(() => ({}))) as Partial<AgentResponse> & { error?: string };
    if (!res.ok) throw new AgentTransportError(res.status, data.error ?? `Proxy returned ${res.status}.`);
    return data as AgentResponse;
  }
}
