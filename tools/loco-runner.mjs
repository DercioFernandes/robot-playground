// Run tools/loco-eval.js in a private real-GPU browser (not throttled when covered).
//
//   node tools/loco-runner.mjs <baseUrl> <robot> <scene> <policy|-> <script.json> [--headed] [--shot=out.jpg]
//
// script.json is a list of steps: { "fn": "flat" | "stairs" | "profile" | "recordObs", "args": {...} }
// (profile takes args as an array). Prints one JSON line per step. Use "-" for the robot's
// default policy. With --shot, saves a small JPEG of the final frame.
import { chromium } from '../../../tools/node_modules/playwright/index.mjs';
import { readFileSync, writeFileSync } from 'node:fs';

const args = process.argv.slice(2).filter((a) => !a.startsWith('--'));
const headed = process.argv.includes('--headed');
const shot = process.argv.find((a) => a.startsWith('--shot='))?.slice(7);
const out = process.argv.find((a) => a.startsWith('--out='))?.slice(6);
// --frames=<dir>: a small JPEG every --every seconds (default 2) while each step runs.
const frames = process.argv.find((a) => a.startsWith('--frames='))?.slice(9);
const every = Number(process.argv.find((a) => a.startsWith('--every='))?.slice(8) ?? 2);
const [base, robot, scene, policy, scriptPath] = args;
if (!base || !robot || !scene || !policy || !scriptPath) {
  console.error('usage: node tools/loco-runner.mjs <baseUrl> <robot> <scene> <policy|-> <script.json>');
  process.exit(2);
}
const script = JSON.parse(readFileSync(scriptPath, 'utf8'));

const browser = await chromium.launch({
  headless: !headed,
  args: [
    '--disable-backgrounding-occluded-windows',
    '--disable-renderer-backgrounding',
    '--disable-background-timer-throttling',
    '--ignore-gpu-blocklist',
    '--enable-gpu',
    '--use-angle=d3d11',
    '--window-position=0,0',
  ],
});
const results = [];
try {
  const page = await browser.newPage({ viewport: { width: 960, height: 600 } });
  const errors = [];
  page.on('pageerror', (e) => errors.push(`pageerror ${e.message}`));
  page.on('console', (m) => {
    if (m.type() === 'error' || m.type() === 'warning') errors.push(`${m.type()} ${m.text()}`);
  });
  const q = `?robot=${robot}&scene=${scene}${policy !== '-' ? `&policy=${policy}` : ''}`;
  await page.goto(`${base}/${q}`);
  await page.waitForFunction(() => window.playground?.runtime?.controller?.getPolicyConfig(), null, { timeout: 300000 });
  await page.waitForTimeout(2000);
  const info = await page.evaluate(() => {
    const gl = document.createElement('canvas').getContext('webgl2');
    const d = gl?.getExtension('WEBGL_debug_renderer_info');
    const ctl = window.playground.runtime.controller;
    return { gpu: d ? gl.getParameter(d.UNMASKED_RENDERER_WEBGL) : 'unknown', policy: ctl.getPolicyConfig().onnx, sensors: ctl.getSensorMode() };
  });
  console.log(JSON.stringify(info));
  await page.addScriptTag({ url: '/tools/loco-eval.js' });
  for (const step of script) {
    const t0 = Date.now();
    const pending = page.evaluate(
      ({ fn, a }) => (Array.isArray(a) ? window.__loco[fn](...a) : window.__loco[fn](a)),
      { fn: step.fn, a: step.args ?? {} },
    );
    let done = false;
    pending.finally(() => (done = true)).catch(() => {});
    if (frames) {
      for (let i = 0; !done; i++) {
        await page.screenshot({ path: `${frames}/${results.length}-${String(i).padStart(3, '0')}.jpg`, type: 'jpeg', quality: 50 });
        for (let w = 0; w < every * 10 && !done; w++) await page.waitForTimeout(100);
      }
    }
    const res = await pending;
    const tel = await page.evaluate(() => window.playground.runtime.telemetry);
    const line = { step: step.label ?? step.fn, wall: Math.round((Date.now() - t0) / 1000), telemetry: tel, res };
    results.push(line);
    if (step.fn !== 'recordObs') console.log(JSON.stringify(line));
    else console.log(JSON.stringify({ step: line.step, n: res.length }));
  }
  if (shot) await page.screenshot({ path: shot, type: 'jpeg', quality: 60 });
  console.log(JSON.stringify({ consoleErrors: errors.slice(0, 20), count: errors.length }));
} finally {
  await browser.close();
}
if (out) writeFileSync(out, JSON.stringify(results));
