# Agent proxy: Claude API with a hard $10 cap

The site is static (GitHub Pages), so it cannot hold an API key: anything in the
bundle or in a `VITE_*` variable is public. The key lives in a small Cloudflare
Worker (`proxy/`) as a secret. The browser calls the Worker, the Worker calls Claude.

```
browser (ProxyTransport) -> POST /v1/agent/messages -> Worker (guards + secret key) -> Claude API
```

## Spend control

| Layer | What it does | Strength |
|---|---|---|
| Console workspace spend limit ($10/month) | Anthropic rejects requests past $10 for that workspace | **Hard** (authoritative) |
| Key scoped to that workspace | The demo key can't spend from any other workspace | Hard |
| Model allowlist + `MAX_TOKENS` (1024) | Client can't choose model or output length | Hard (server-side) |
| Body validation | Only `messages`, `system` and custom `tools`; no server tools; size caps | Hard (server-side) |
| Origin allowlist | Only your Pages origin can call it from a browser | Soft (scripts can fake Origin) |
| Per-IP rate limit (10/min) | Slows down abuse | Soft |
| Daily budget per visitor ($1.00, `VISITOR_DAILY_USD`) | One visitor (IP address; /64 for IPv6) can't spend more per day. Resets at midnight UTC. Stored under a hash, not the address | Firm; calls already running can go slightly over |
| Daily budget in KV (optional, $0.50/day) | Spreads the $10 over the month | Soft (KV is eventually consistent) |

The Max plan's $100/month API credit is shared by the whole linked Console
organization. The demo workspace's $10 limit caps only this demo, so the other
$90 stays available for your own work.

## One-time setup (you do this; never paste the key into chat or a file in the repo)

1. **Claim the credit:** claude.ai → Settings → Billing → API credits → link a Console organization.
   (You need 7 days on Max first. Credits expire each billing cycle.)
2. **Create a workspace:** platform.claude.com → Settings → Workspaces → create `robot-playground-demo`.
3. **Cap it:** platform.claude.com/spending/spend-limits → Workspace limits → choose the workspace →
   Monthly spend limit → **$10**.
4. **Create a key in that workspace only:** Settings → API keys → Create key → workspace `robot-playground-demo`.
5. **Store it in the Worker:**
   ```bash
   cd proxy
   npm ci
   npx wrangler login                          # Cloudflare account (free tier is enough)
   npx wrangler secret put ANTHROPIC_API_KEY   # paste the key at the prompt
   ```
6. Optional daily cap: `npx wrangler kv namespace create BUDGET`, then uncomment
   `kv_namespaces` in `proxy/wrangler.jsonc` with the printed id.
7. Set `ALLOWED_ORIGINS` in `proxy/wrangler.jsonc` to your Pages origin (for example
   `https://<user>.github.io`), then `npm run deploy`.
8. Build the site with `VITE_AGENT_PROXY_URL=https://<worker>.workers.dev` (a public URL, not a secret).
   For GitHub Actions, add it as a repository **variable** and pass it to the build step.

## Local development

```bash
cd proxy
cp .dev.vars.example .dev.vars   # then put your key in .dev.vars (gitignored)
npm run dev                      # http://127.0.0.1:8787
```
In the site root, `VITE_AGENT_PROXY_URL=http://127.0.0.1:8787 npm run dev`.

## Cost per call (rough)

An agent turn with tools and a short history is about 3k input and 300 output tokens.

| Model | Per call | Calls per $10 |
|---|---|---|
| `claude-opus-5-5` (default) | ~$0.018 | ~550 |
| `claude-haiku-5-5` | ~$0.0005 | ~20,000 |

Change `MODEL` in `proxy/wrangler.jsonc` to switch. Only models listed in `MODEL_PRICES` are accepted.

## Never

- Never put the key in `src/`, `public/`, any `VITE_*` variable, the GitHub workflow, or a committed file.
- Never use Claude Max sign-in (OAuth) credentials in the app. Use a Console API key.
- `.dev.vars` and `.env*` are gitignored. Check `git status` before each commit.
