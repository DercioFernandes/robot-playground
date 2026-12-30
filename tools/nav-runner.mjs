// Run a Classical-navigation evaluation in a private real-GPU headless browser (same launch
// flags as loco-runner.mjs / fpm-runner.mjs) and print the result as JSON.
//
//   node tools/nav-runner.mjs <baseUrl> <robot> <scene> <policy|-> tour '["kitchen","study"]' [--timeScale=2]
//   node tools/nav-runner.mjs <baseUrl> <robot> <scene> <policy|-> stairs '{"pairs":[["study","master_bedroom"]],"n":5}'
//
//   node tools/nav-runner.mjs <baseUrl> <robot> <scene> <policy|-> options '{"at":"bedroom_1"}'
//   node tools/nav-runner.mjs <baseUrl> <robot> <scene> <policy|-> agent '{"low":"kitchen","high":"master_bedroom","n":5}'
//
// agent:  tools/agent-stairs-eval.js, the same trips through the Claude agent's tool executor,
//         driven by a scripted agent (no model, no API calls).
// tour:   tools/nav-tour.js, single-floor rooms in turn from the spawn pose.
// stairs: tools/stairs-nav-eval.js, multi-floor trips over the stairs (see that file).
// Use "-" for the robot's default policy. One browser at a time: it needs the GPU and ~2 GB of RAM.
// --shots=<dir>: the eval may ask for screenshots (window.__navShot(name)); they are saved there.
import { chromium } from '../../../tools/node_modules/playwright/index.mjs';
import { writeFileSync } from 'node:fs';

const flags = Object.fromEntries(process.argv.filter((a) => a.startsWith('--')).map((a) => a.slice(2).split('=')));
const [base, robot, scene, policy, what = 'tour', json = '[]'] = process.argv.slice(2).filter((a) => !a.startsWith('--'));
if (!base || !robot || !scene || !policy) {
  console.error('usage: node tools/nav-runner.mjs <baseUrl> <robot> <scene> <policy|-> <tour|stairs> <json>');
  process.exit(2);
}
const browser = await chromium.launch({
  headless: true,
  args: [
    '--disable-backgrounding-occluded-windows',
    '--disable-renderer-backgrounding',
    '--disable-background-timer-throttling',
    '--ignore-gpu-blocklist',
    '--enable-gpu',
    '--use-angle=d3d11',
  ],
});
const problems = [];
let res = null;
try {
  const page = await browser.newPage({ viewport: { width: 960, height: 600 } });
  page.on('pageerror', (e) => problems.push(`pageerror ${e.message}`));
  page.on('console', (m) => {
    if (m.type() === 'error') problems.push(`console.error ${m.text().slice(0, 300)}`);
    if (flags.verbose && m.type() === 'log') console.log('[page]', m.text().slice(0, 400));
  });
  if (flags.shots) {
    await page.exposeFunction('__navShotSave', async (name) => {
      await page.screenshot({ path: `${flags.shots}/${name}.jpg`, type: 'jpeg', quality: 70 });
      return true;
    });
  }
  const q = `?robot=${robot}&scene=${scene}${policy !== '-' ? `&policy=${policy}` : ''}`;
  await page.goto(`${base}/${q}`);
  await page.waitForFunction(() => window.playground?.runtime?.isLoaded, null, { timeout: 300000 });
  // the saved map for the spawn floor loads after the scene
  await page.waitForFunction(() => window.playground.runtime.perception?.mode === 'localizing', null, { timeout: 60000 }).catch(() => {});
  await page.waitForTimeout(2000);
  const info = await page.evaluate(() => {
    const gl = document.createElement('canvas').getContext('webgl2');
    const d = gl?.getExtension('WEBGL_debug_renderer_info');
    const ctl = window.playground.runtime.controller;
    return { gpu: d ? gl.getParameter(d.UNMASKED_RENDERER_WEBGL) : 'unknown', policy: ctl.getPolicyConfig().onnx };
  });
  console.log(JSON.stringify(info));
  const timeScale = Number(flags.timeScale ?? 2);
  if (what === 'options') {
    // what the room picker would offer: reachability and reasons for every room
    // optional {"at": "<room id>"}: the operator puts the robot down there first
    const at = JSON.parse(json)?.at;
    if (at) {
      await page.addScriptTag({ url: '/tools/stairs-nav-eval.js' });
      await page.evaluate((id) => window.__stairsNav.place(window.playground.regions(), id, () => 0.5, 0), at);
    }
    await page.waitForTimeout(3000); // other floors' maps load in the background on first ask
    res = await page.evaluate(async () => {
      const nav = window.playground.navigation;
      nav.regionOptions();
      await new Promise((r) => setTimeout(r, 1500));
      return { floor: window.playground.runtime.perception?.floor, options: nav.regionOptions() };
    });
  } else if (what === 'tour') {
    res = await page.evaluate(
      async ([goals, ts]) => {
        const { tour } = await import('/tools/nav-tour.js');
        return tour(goals, { timeScale: ts });
      },
      [JSON.parse(json), timeScale],
    );
  } else if (what === 'agent') {
    // the agent's tool executor driven by a scripted agent (no model, no API calls)
    await page.addScriptTag({ url: '/tools/agent-stairs-eval.js' });
    res = await page.evaluate(([a, ts]) => window.__agentStairs.run({ timeScale: ts, ...a }), [JSON.parse(json), timeScale]);
  } else {
    await page.addScriptTag({ url: '/tools/stairs-nav-eval.js' });
    res = await page.evaluate(([a, ts]) => window.__stairsNav.run({ timeScale: ts, ...a }), [JSON.parse(json), timeScale]);
  }
  console.log(JSON.stringify(res));
} finally {
  console.log(JSON.stringify({ problems: problems.slice(0, 20), count: problems.length }));
  if (flags.out && res) writeFileSync(flags.out, JSON.stringify(res, null, 1));
  await browser.close();
}
