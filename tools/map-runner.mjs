// Build SLAM maps for one scene + robot in a private browser that isn't throttled
// when other windows cover it (the MCP / desktop browser drops to ~1 fps then).
//
//   node tools/map-runner.mjs <baseUrl> <scene> <robot> [size=52] [--headed]
//   node tools/map-runner.mjs http://localhost:5174 city_park go2 80
//
// Runs window.__mapAll (tools/map-all.js) and prints its status as JSON; the dev
// server's /__save-map endpoint writes the maps.
import { chromium } from '../../../tools/node_modules/playwright/index.mjs';

const args = process.argv.slice(2).filter((a) => !a.startsWith('--'));
const headed = process.argv.includes('--headed');
const [base, scene, robot, size = '52'] = args;
if (!base || !scene || !robot) {
  console.error('usage: node tools/map-runner.mjs <baseUrl> <scene> <robot> [size]');
  process.exit(2);
}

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
const page = await browser.newPage({ viewport: { width: 960, height: 600 } });
page.on('pageerror', (e) => console.error('pageerror', e.message));
await page.goto(`${base}/?robot=${robot}&scene=${scene}`);
await page.waitForFunction(() => window.playground?.runtime?.controller, null, { timeout: 300000 });
await page.waitForTimeout(2500);
const gpu = await page.evaluate(() => {
  const gl = document.createElement('canvas').getContext('webgl2');
  const d = gl?.getExtension('WEBGL_debug_renderer_info');
  return d ? gl.getParameter(d.UNMASKED_RENDERER_WEBGL) : 'unknown';
});
console.log('gpu:', gpu);
for (const f of ['nav-eval', 'map-drive', 'map-all']) await page.addScriptTag({ url: `/tools/${f}.js` });
await page.evaluate((size) => { window.__mapAll.run({ size }); }, Number(size));
await page.waitForTimeout(3000);
const t0 = Date.now();
let last = '';
while (true) {
  const s = await page.evaluate(() => ({ all: window.__mapAll.status, d: window.__mapDrive.status }));
  const line = `${Math.round((Date.now() - t0) / 1000)}s ${s.d.done}/${s.d.total} ${s.d.target} err=${JSON.stringify(s.d.slamErr)}`;
  if (line !== last) console.log(line);
  last = line;
  if (s.all.state !== 'running') {
    console.log(JSON.stringify(s.all));
    break;
  }
  await page.waitForTimeout(10000);
}
await browser.close();
