// Run tools/fpm-eval.js in a private real-GPU headless browser (same launch flags as
// map-runner.mjs) and print the result as JSON.
//
//   node tools/fpm-runner.mjs <baseUrl> <scene> <stairs|flat|wall> [json] [--policy=fpm|flat|-] [--robot=g1|go2] [--sensor=real|truth]
//   node tools/fpm-runner.mjs http://localhost:5176 house stairs '{"dir":"up","n":10}'
//
// One browser at a time: it needs the GPU and ~2 GB of RAM.
import { chromium } from '../../../tools/node_modules/playwright/index.mjs';

const flags = Object.fromEntries(process.argv.filter((a) => a.startsWith('--')).map((a) => a.slice(2).split('=')));
const [base, scene, what = 'stairs', json = '{}'] = process.argv.slice(2).filter((a) => !a.startsWith('--'));
if (!base || !scene) {
  console.error('usage: node tools/fpm-runner.mjs <baseUrl> <scene> <stairs|flat> [json]');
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
try {
  const page = await browser.newPage({ viewport: { width: 960, height: 600 } });
  page.on('pageerror', (e) => problems.push(`pageerror ${e.message}`));
  page.on('console', (m) => {
    if (m.type() === 'error') problems.push(`console.error ${m.text().slice(0, 300)}`);
  });
  await page.goto(`${base}/?robot=${flags.robot ?? "g1"}&scene=${scene}${flags.policy === "-" ? "" : `&policy=${flags.policy ?? "fpm"}`}`);
  await page.waitForFunction(() => window.playground?.runtime?.isLoaded, null, { timeout: 300000 });
  await page.waitForTimeout(2000);
  await page.addScriptTag({ url: '/tools/fpm-eval.js' });
  if (flags.sensor) await page.evaluate((m) => window.playground.runtime.controller.setSensorMode(m), flags.sensor);
  const res = await page.evaluate(([w, a]) => window.__fpm[w](a), [what, JSON.parse(json)]);
  console.log(JSON.stringify(res));
} finally {
  if (problems.length) console.log(JSON.stringify({ problems }));
  await browser.close();
}
