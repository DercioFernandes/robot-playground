/**
 * robot-playground agent proxy (Cloudflare Worker).
 *
 * The browser never sees the Anthropic API key. It lives here as a Worker
 * secret (`wrangler secret put ANTHROPIC_API_KEY`) and is only read from `env`.
 *
 *   browser -> POST /v1/agent/messages -> this Worker (guards) -> Claude API
 *
 * Spend is capped in two layers:
 *   1. Hard cap (authoritative): the key belongs to a dedicated Claude Console
 *      workspace whose monthly spend limit is $10. Anthropic refuses requests
 *      past it, whatever happens here.
 *   2. Soft guards (this file): origin allowlist, per-IP rate limit, model
 *      allowlist, max_tokens cap, body-size cap, a daily budget per visitor
 *      (VisitorSpend), and an optional site-wide daily budget counter in KV.
 *
 * The client can only send `messages`, `system` and `tools`. Model, max_tokens
 * and every other request field are decided here.
 */
import { DurableObject } from 'cloudflare:workers';
import Anthropic from '@anthropic-ai/sdk';

export interface Env {
  /** Secret. Never log it, never return it. */
  ANTHROPIC_API_KEY?: string;
  /** Comma-separated origins allowed to call the proxy. */
  ALLOWED_ORIGINS: string;
  /** Model used for every request. Must be in MODEL_PRICES below. */
  MODEL: string;
  /** Hard ceiling on output tokens per request. */
  MAX_TOKENS: string;
  /** Soft daily budget in USD, enforced only when the BUDGET KV binding exists. */
  DAILY_BUDGET_USD: string;
  /** Daily budget per visitor (IP address) in USD. */
  VISITOR_DAILY_USD: string;
  VISITOR_SPEND: DurableObjectNamespace<VisitorSpend>;
  /** Per-IP limiter (Workers Rate Limiting binding). */
  RATE_LIMITER?: RateLimit;
  /** Optional KV namespace for the daily spend counter. */
  BUDGET?: KVNamespace;
}

/** USD per million tokens. Only these models may be configured. */
const MODEL_PRICES: Record<string, { input: number; output: number }> = {
  'claude-opus-5-5': { input: 4, output: 20 },
  'claude-sonnet-5-5': { input: 2, output: 10 },
  'claude-haiku-5-5': { input: 0.1, output: 0.5 },
};

// Room for a few robot-camera JPEGs (the agent's look tool) plus text history.
const MAX_BODY_BYTES = 384 * 1024;
const MAX_IMAGES = 8;
const MAX_IMAGE_B64_CHARS = 120_000;
const MAX_MESSAGES = 40;
const MAX_TOOLS = 16;
const MAX_SYSTEM_CHARS = 8_000;

function allowedOrigins(env: Env): string[] {
  return env.ALLOWED_ORIGINS.split(',').map((s) => s.trim()).filter(Boolean);
}

function corsHeaders(origin: string): HeadersInit {
  return {
    'Access-Control-Allow-Origin': origin,
    'Access-Control-Allow-Methods': 'POST, OPTIONS',
    'Access-Control-Allow-Headers': 'Content-Type',
    'Access-Control-Max-Age': '86400',
    Vary: 'Origin',
  };
}

function json(body: unknown, status: number, origin?: string): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json', ...(origin ? corsHeaders(origin) : {}) },
  });
}

/** What one visitor has spent today. One object per visitor and day; it deletes itself after two days. */
export class VisitorSpend extends DurableObject<Env> {
  async spent(): Promise<number> {
    return (await this.ctx.storage.get<number>('usd')) ?? 0;
  }
  async add(usd: number): Promise<void> {
    await this.ctx.storage.put('usd', (await this.spent()) + usd);
    if ((await this.ctx.storage.getAlarm()) === null) await this.ctx.storage.setAlarm(Date.now() + 48 * 3600 * 1000);
  }
  override async alarm(): Promise<void> {
    await this.ctx.storage.deleteAll();
  }
}

/** An IPv6 visitor usually owns a whole /64, so count by that; IPv4 as is. */
function visitorAddress(ip: string): string {
  if (!ip.includes(':')) return ip;
  const [head, tail] = ip.toLowerCase().split('::');
  const a = head ? head.split(':') : [], b = tail ? tail.split(':') : [];
  const full = tail === undefined ? a : [...a, ...Array(Math.max(0, 8 - a.length - b.length)).fill('0'), ...b];
  return full.slice(0, 4).map((g) => g.replace(/^0+(?=.)/, '')).join(':');
}

/** This visitor's counter for today (UTC). Keyed by a hash, so no IP address is stored. */
async function visitorSpend(env: Env, ip: string): Promise<DurableObjectStub<VisitorSpend>> {
  const day = new Date().toISOString().slice(0, 10);
  const hash = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(`${day}|${visitorAddress(ip)}`));
  const name = Array.from(new Uint8Array(hash), (b) => b.toString(16).padStart(2, '0')).join('');
  return env.VISITOR_SPEND.get(env.VISITOR_SPEND.idFromName(name));
}

function todayKey(): string {
  return `spend:${new Date().toISOString().slice(0, 10)}`;
}

async function spentToday(env: Env): Promise<number> {
  if (!env.BUDGET) return 0;
  return Number((await env.BUDGET.get(todayKey())) ?? '0');
}

/** KV is eventually consistent, so this is a soft limit. The Console cap is the hard one. */
async function addSpend(env: Env, usd: number): Promise<void> {
  if (!env.BUDGET || usd <= 0) return;
  const next = (await spentToday(env)) + usd;
  await env.BUDGET.put(todayKey(), next.toFixed(6), { expirationTtl: 60 * 60 * 48 });
}

function costUsd(model: string, usage: Anthropic.Beta.BetaUsage): number {
  const p = MODEL_PRICES[model];
  if (!p) return 0;
  // Cache reads/writes are priced differently; counting them at the input rate
  // over-estimates slightly, which errs on the safe side for a budget.
  const inputTokens =
    usage.input_tokens + (usage.cache_creation_input_tokens ?? 0) + (usage.cache_read_input_tokens ?? 0);
  return (inputTokens * p.input + usage.output_tokens * p.output) / 1_000_000;
}

interface ClientRequest {
  messages: Anthropic.Beta.BetaMessageParam[];
  system?: string;
  tools?: Anthropic.Beta.BetaTool[];
}

/** Validate the shape and size of what the browser sent. Returns an error string or null. */
function validate(body: unknown): string | null {
  if (!body || typeof body !== 'object') return 'Body must be a JSON object.';
  const b = body as Record<string, unknown>;
  const allowed = new Set(['messages', 'system', 'tools']);
  for (const k of Object.keys(b)) if (!allowed.has(k)) return `Field "${k}" is not accepted.`;
  if (!Array.isArray(b.messages) || b.messages.length === 0) return '"messages" must be a non-empty array.';
  if (b.messages.length > MAX_MESSAGES) return `At most ${MAX_MESSAGES} messages.`;
  if (b.system !== undefined && (typeof b.system !== 'string' || b.system.length > MAX_SYSTEM_CHARS))
    return `"system" must be a string of at most ${MAX_SYSTEM_CHARS} characters.`;
  if (b.tools !== undefined) {
    if (!Array.isArray(b.tools) || b.tools.length > MAX_TOOLS) return `"tools" must be an array of at most ${MAX_TOOLS}.`;
    // Only plain custom tools: no server tools (web search, code execution...) that bill extra.
    for (const t of b.tools as Record<string, unknown>[]) {
      if (!t || typeof t.name !== 'string' || typeof t.input_schema !== 'object' || 'type' in t)
        return 'Each tool needs name and input_schema, and server tools are not allowed.';
    }
  }
  return checkImages(b.messages);
}

/** Images only as small inline JPEG/PNG (no URLs, no files), and only a few per request. */
function checkImages(messages: unknown[]): string | null {
  let count = 0;
  const visit = (blocks: unknown): string | null => {
    if (!Array.isArray(blocks)) return null;
    for (const blk of blocks as Record<string, unknown>[]) {
      if (!blk || typeof blk !== 'object') continue;
      if (blk.type === 'image' || blk.type === 'document') {
        const src = blk.source as Record<string, unknown> | undefined;
        if (blk.type !== 'image' || src?.type !== 'base64' || (src.media_type !== 'image/jpeg' && src.media_type !== 'image/png'))
          return 'Only inline JPEG or PNG images are accepted.';
        if (typeof src.data !== 'string' || src.data.length > MAX_IMAGE_B64_CHARS) return 'Image too large.';
        if (++count > MAX_IMAGES) return `At most ${MAX_IMAGES} images per request.`;
      }
      if (blk.type === 'tool_result') {
        const e = visit(blk.content);
        if (e) return e;
      }
    }
    return null;
  };
  for (const m of messages as Record<string, unknown>[]) {
    const e = visit(m?.content);
    if (e) return e;
  }
  return null;
}

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    const url = new URL(request.url);
    const origin = request.headers.get('Origin') ?? '';
    const originOk = allowedOrigins(env).includes(origin);

    if (url.pathname === '/health') {
      return json({ ok: true, configured: Boolean(env.ANTHROPIC_API_KEY), model: env.MODEL }, 200, originOk ? origin : undefined);
    }
    if (url.pathname !== '/v1/agent/messages') return json({ error: 'Not found.' }, 404);
    if (!originOk) return json({ error: 'Origin not allowed.' }, 403);
    if (request.method === 'OPTIONS') return new Response(null, { status: 204, headers: corsHeaders(origin) });
    if (request.method !== 'POST') return json({ error: 'Use POST.' }, 405, origin);

    if (!env.ANTHROPIC_API_KEY) return json({ error: 'Proxy has no API key configured.' }, 503, origin);
    const price = MODEL_PRICES[env.MODEL];
    if (!price) return json({ error: 'Proxy model is not on the allowlist.' }, 500, origin);

    const ip = request.headers.get('CF-Connecting-IP') ?? 'unknown';
    if (env.RATE_LIMITER) {
      const { success } = await env.RATE_LIMITER.limit({ key: `ip:${ip}` });
      if (!success) return json({ error: 'Too many requests. Wait a minute and try again.' }, 429, origin);
    }

    const visitor = await visitorSpend(env, ip);
    const visitorBudget = Number(env.VISITOR_DAILY_USD) || 1;
    try {
      if ((await visitor.spent()) >= visitorBudget)
        return json({ error: "You have used today's agent budget. It resets at midnight UTC." }, 429, origin);
    } catch {
      // Without the counter there is no cap, so refuse.
      console.error('visitor budget unavailable');
      return json({ error: 'The agent is unavailable right now. Try again later.' }, 503, origin);
    }

    const budget = Number(env.DAILY_BUDGET_USD);
    if (env.BUDGET && budget > 0 && (await spentToday(env)) >= budget)
      return json({ error: 'The demo has used its daily budget. Try again tomorrow.' }, 429, origin);

    const raw = await request.text();
    if (raw.length > MAX_BODY_BYTES) return json({ error: 'Request too large.' }, 413, origin);
    let body: unknown;
    try {
      body = JSON.parse(raw);
    } catch {
      return json({ error: 'Body is not valid JSON.' }, 400, origin);
    }
    const invalid = validate(body);
    if (invalid) return json({ error: invalid }, 400, origin);
    const req = body as ClientRequest;

    const maxTokens = Math.min(Math.max(Number(env.MAX_TOKENS) || 1024, 1), 4096);
    const client = new Anthropic({ apiKey: env.ANTHROPIC_API_KEY, maxRetries: 1 });

    try {
      const msg = await client.beta.messages.create({
        model: env.MODEL,
        max_tokens: maxTokens,
        messages: req.messages,
        ...(req.system ? { system: req.system } : {}),
        ...(req.tools?.length ? { tools: req.tools } : {}),
        // The client trims long histories (old camera frames, old turns). Thinking blocks are
        // bound to the conversation before them, so after a trim the API drops the stale
        // blocks instead of rejecting the request.
        thinking: { type: 'adaptive', block_binding: { prefix_mismatch_behavior: 'drop_block' } },
        betas: [
          'thinking-binding-controls-2026-08-01',
          // Server-side fallback when a safety classifier declines (Opus/Sonnet 5.5 only).
          ...(env.MODEL === 'claude-haiku-5-5' ? [] : ['server-side-fallback-2026-07-01']),
        ],
        ...(env.MODEL === 'claude-haiku-5-5' ? {} : { fallbacks: 'default' as const }),
      });
      const usd = costUsd(env.MODEL, msg.usage);
      await Promise.all([visitor.add(usd), addSpend(env, usd)]);
      return json(
        { id: msg.id, model: msg.model, stop_reason: msg.stop_reason, content: msg.content, usage: msg.usage, cost_usd: usd },
        200,
        origin,
      );
    } catch (err) {
      if (err instanceof Anthropic.APIError) {
        // Status plus the API's short reason (it never contains the key), for debugging bad requests.
        console.error(`anthropic error ${err.status}: ${String(err.message).replace(/sk-ant-[\w-]+/g, '[key]').slice(0, 300)}`);
        const status = err.status === 429 ? 429 : 502;
        const reason =
          err.status === 400 && /spend|credit/i.test(err.message)
            ? 'The demo has reached its monthly budget.'
            : 'The model service returned an error.';
        return json({ error: reason }, status, origin);
      }
      console.error('proxy error');
      return json({ error: 'Proxy error.' }, 500, origin);
    }
  },
} satisfies ExportedHandler<Env>;
