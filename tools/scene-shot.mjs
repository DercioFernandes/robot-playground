// Scene screenshots with camera control, in a private headless browser (safe to run in parallel).
//
//   node tools/scene-shot.mjs <url> <outPrefix> [view ...]
//
// url        e.g. http://localhost:5173/?robot=g1&scene=house
// outPrefix  e.g. ../../.shots/house/ (folder) or ../../.shots/house-  (file prefix)
// views (MuJoCo world coords, meters, z up):
//   map                       top-down map of the current floor
//   follow                    default follow camera
//   cam:X,Y,Z:TX,TY,TZ        perspective camera at (X,Y,Z) looking at (TX,TY,TZ)
//   tp:X,Y,Z,YAW              teleport the robot first (e.g. upstairs: tp:0,1.5,3.8,0)
//   wait:MS                   wait (e.g. let the robot walk / settle)
//   walk:MS                   hold W for MS milliseconds
// Flags: --w=1400 --h=900 --ui (keep the UI visible; hidden by default) --timeout=MS (load wait, default 400000)
//
// Prints console errors / failed requests and exits 1 if there were any.
import { mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { constants as osConst, setPriority } from 'node:os';
// Run (and launch the browser) at low CPU priority so the owner's apps stay responsive.
try { setPriority(osConst.priority.PRIORITY_LOW); } catch {}
import { dirname } from 'node:path';
import { chromium } from '../../../tools/node_modules/playwright/index.mjs';

const args = process.argv.slice(2);
const flags = Object.fromEntries(args.filter((a) => a.startsWith('--')).map((a) => a.slice(2).split('=')));
const [url, prefix = './shot-', ...views] = args.filter((a) => !a.startsWith('--'));
if (!url) {
  console.error('usage: node tools/scene-shot.mjs <url> <outPrefix> [view ...]');
  process.exit(2);
}
mkdirSync(prefix.endsWith('/') ? prefix : dirname(prefix), { recursive: true });

// One screenshot browser at a time on this machine (they use ~4 GB each and the laptop is
// shared with other sessions). A lock dir in websites/.shots; a stale lock (dead pid, or past
// holdUntil for a manual hold) is taken over. Hold manually: write owner.json with
// {"pid":0,"holdUntil":<epoch ms>} into the lock dir.
const LOCK = new URL('../../../.shots/.scene-shot.lock/', import.meta.url);
const alive = (pid) => { try { process.kill(pid, 0); return true; } catch { return false; } };
for (let waited = 0; ; waited += 3000) {
  try {
    mkdirSync(LOCK, { recursive: false });
    writeFileSync(new URL('owner.json', LOCK), JSON.stringify({ pid: process.pid, started: Date.now() }));
    break;
  } catch (e) {
    if (e.code !== 'EEXIST') { mkdirSync(new URL('..', LOCK), { recursive: true }); continue; }
    let o = null;
    try { o = JSON.parse(readFileSync(new URL('owner.json', LOCK), 'utf8')); } catch {}
    const stale = o && (o.holdUntil ? Date.now() > o.holdUntil : !alive(o.pid));
    if (stale || (!o && waited > 10000)) { rmSync(LOCK, { recursive: true, force: true }); continue; }
    if (waited % 60000 === 0) console.error(`scene-shot: waiting for another screenshot run (${Math.round(waited / 1000)} s)`);
    await new Promise((r) => setTimeout(r, 3000));
  }
}
const releaseLock = () => {
  try { if (JSON.parse(readFileSync(new URL('owner.json', LOCK), 'utf8')).pid === process.pid) rmSync(LOCK, { recursive: true, force: true }); } catch {}
};
process.on('exit', releaseLock);
for (const sig of ['SIGINT', 'SIGTERM']) process.on(sig, () => { releaseLock(); process.exit(130); });

const browser = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
// Software rendering cost scales with pixels: capped at 900 x 560 unless --full (owner decision, 2026-12-27).
const reqW = +(flags.w ?? 900), reqH = +(flags.h ?? 560);
const cap = 'full' in flags ? 1 : Math.min(1, 900 / reqW, 560 / reqH);
if (cap < 1) console.log(`scene-shot: rendering at ${Math.round(reqW * cap)}x${Math.round(reqH * cap)} (capped; see the screenshot budget in docs/SCENE_CONTRACT.md: fewest views, one final round for polish agents)`);
const page = await browser.newPage({ viewport: { width: Math.round(reqW * cap), height: Math.round(reqH * cap) } });
const problems = [];
page.on('console', (m) => m.type() === 'error' && problems.push(`console: ${m.text()}`));
page.on('pageerror', (e) => problems.push(`pageerror: ${e.message}`));
page.on('requestfailed', (r) => problems.push(`requestfailed: ${r.url()}`));
page.on('response', (r) => r.status() >= 400 && problems.push(`http ${r.status()}: ${r.url()}`));

const t0 = Date.now();
await page.goto(url);
await page.waitForFunction(() => window.playground?.runtime?.isLoaded, null, { timeout: +(flags.timeout ?? 400000) });
console.log(`loaded in ${Date.now() - t0} ms`);
await page.waitForTimeout(1000);
if (!('ui' in flags)) {
  await page.addStyleTag({ content: 'header, [role=region], [role=status], .pointer-events-none > * { visibility: hidden !important; }' });
}

let n = 0;
for (const v of views.length ? views : ['follow']) {
  const [kind, a = '', b = ''] = v.split(':');
  const nums = (s) => s.split(',').map(Number);
  if (kind === 'wait') {
    await page.waitForTimeout(+a);
    continue;
  }
  if (kind === 'walk') {
    await page.keyboard.down('KeyW');
    await page.waitForTimeout(+a);
    await page.keyboard.up('KeyW');
    continue;
  }
  if (kind === 'tp') {
    const [x, y, z, yaw = 0] = nums(a);
    await page.evaluate(([x, y, z, yaw]) => window.playground.runtime.teleport(x, y, z, yaw), [x, y, z, yaw]);
    await page.waitForTimeout(1200);
    continue;
  }
  await page.evaluate(
    ([kind, cam, tgt]) => {
      const rt = window.playground.runtime;
      if (kind === 'map') rt.setCameraMode('map');
      else if (kind === 'follow') rt.setCameraMode('follow');
      else if (kind === 'cam') {
        rt.setCameraMode('orbit');
        const r = rt.renderer;
        // MuJoCo (x, y, z) -> three (x, z, -y)
        r.perspective.position.set(cam[0], cam[2], -cam[1]);
        r.controls.target.set(tgt[0], tgt[2], -tgt[1]);
        r.controls.update();
      }
    },
    [kind, a ? nums(a) : [], b ? nums(b) : []],
  );
  await page.waitForTimeout(900);
  const file = `${prefix}${String(++n).padStart(2, '0')}-${kind}.png`;
  await page.screenshot({ path: file });
  console.log(`saved ${file}`);
}

const state = await page.evaluate(() => {
  const s = window.playground.runtime.controller.getState();
  return { pos: s.pose.position.map((v) => +v.toFixed(2)), fallen: s.fallen };
});
console.log('robot', JSON.stringify(state));
await browser.close();
if (problems.length) {
  console.log(`PROBLEMS (${problems.length}):\n  ` + [...new Set(problems)].slice(0, 20).join('\n  '));
  process.exit(1);
}
