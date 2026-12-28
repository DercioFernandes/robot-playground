/**
 * Closed-loop check of GEAR-SONIC on the site's G1 model, headless, with the same
 * MuJoCo and ONNX Runtime WASM packages the page uses. Exact sim state (no sensor
 * noise); planner results are delivered `--latency` control ticks late.
 *
 *   node --experimental-strip-types tools/sonic-eval.mjs <models dir> [--latency 12] [--only name]
 *
 * With --clips <dir> it plays recorded moves instead: <dir>/<clip name>/{joint_pos,body_pos,body_quat}.csv.
 */
import fs from 'node:fs';
import path from 'node:path';
import loadMujoco from '@mujoco/mujoco';
import * as ort from 'onnxruntime-web/wasm';
import * as S from '../src/sim/sonic/core.ts';

// Node's fetch has no file:// support, which ONNX Runtime Web needs for its own .wasm.
const netFetch = globalThis.fetch;
globalThis.fetch = async (u, o) => (String(u).startsWith('file:') ? new Response(fs.readFileSync(new URL(u)), { headers: { 'content-type': 'application/wasm' } }) : netFetch(u, o));

const dir = process.argv[2];
const arg = (k, d) => { const i = process.argv.indexOf(k); return i < 0 ? d : process.argv[i + 1]; };
const latency = +arg('--latency', 12), only = arg('--only', '');
ort.env.wasm.numThreads = +arg('--threads', 1);
const ortFile = (f) => new URL(`../node_modules/onnxruntime-web/dist/${f}`, import.meta.url).href;
ort.env.wasm.wasmPaths = { mjs: ortFile('ort-wasm-simd-threaded.mjs'), wasm: ortFile('ort-wasm-simd-threaded.wasm') };
const root = path.resolve(import.meta.dirname, '../public/sim');
const session = (f) => ort.InferenceSession.create(new Uint8Array(fs.readFileSync(path.join(dir, f))), { executionProviders: ['wasm'] });
const net = (s) => async (x) => (await s.run({ [s.inputNames[0]]: new ort.Tensor('float32', x, [1, x.length]) }))[s.outputNames[0]].data;

const mj = await loadMujoco();
const vfs = new mj.MjVFS();
const add = (n, f) => vfs.addBuffer(n, new Uint8Array(fs.readFileSync(path.join(root, f))));
add('robot.xml', 'robots/g1/robot.xml');
for (const m of JSON.parse(fs.readFileSync(path.join(root, 'robots/g1/manifest.json'))).meshes) add(`g1/${m}`, `robots/g1/g1/${m}`);
const model = mj.MjModel.from_xml_string(fs.readFileSync(path.join(root, 'scenes/flat/scene.xml'), 'utf8'), vfs);
const data = new mj.MjData(model);
const NG = model.actuator_gainprm.length / model.nu, NB = model.actuator_biasprm.length / model.nu;
for (let i = 0; i < S.NJ; i++) {
  model.actuator_gainprm[i * NG] = S.STIFFNESS[i];
  model.actuator_biasprm[i * NB + 1] = -S.STIFFNESS[i];
  model.actuator_biasprm[i * NB + 2] = -S.DAMPING[i];
  model.actuator_forcerange[i * 2] = -S.EFFORT[i];
  model.actuator_forcerange[i * 2 + 1] = S.EFFORT[i];
  model.dof_armature[6 + i] = S.ARMATURE[i];
}
const [enc, dec, plan] = await Promise.all(['model_encoder.onnx', 'model_decoder.onnx', 'planner_sonic.onnx'].map(session));
const i64 = (d, s) => new ort.Tensor('int64', BigInt64Array.from(d, BigInt), s), f32 = (d, s) => new ort.Tensor('float32', Float32Array.from(d), s);
const planTimes = [];
async function runPlan(r) {
  const t = performance.now();
  const o = await plan.run({
    context_mujoco_qpos: f32(r.context, [1, 4, 36]), target_vel: f32([r.speed], [1]), mode: i64([r.mode], [1]), movement_direction: f32(r.move, [1, 3]),
    facing_direction: f32(r.face, [1, 3]), height: f32([-1], [1]), random_seed: i64([1234], [1]), has_specific_target: i64([0], [1, 1]),
    specific_target_positions: f32(Array(12).fill(0), [1, 4, 3]), specific_target_headings: f32(Array(4).fill(0), [1, 4]), allowed_pred_num_tokens: i64(Array(11).fill(1), [1, 11]) });
  planTimes.push(performance.now() - t);
  return { qpos: Float32Array.from(o.mujoco_qpos.data), frames: Number(o.num_pred_frames.data[0]) };
}

const tracker = new S.SonicTracker(net(enc), net(dec)), commander = new S.SonicCommander();
commander.leadTime = +arg('--lead-time', commander.leadTime);
const clips = arg('--clips', '');
const CASES = clips ? fs.readdirSync(clips, { withFileTypes: true }).filter((d) => d.isDirectory()).map((d) => {
  const clip = S.clipFromCsv(...['joint_pos', 'body_pos', 'body_quat'].map((f) => fs.readFileSync(path.join(clips, d.name, `${f}.csv`), 'utf8')));
  return { name: d.name, clip, cmd: () => [0, 0, 0], T: Math.ceil(clip.n / 50) + 6 };
}) : [
  { name: 'stand', cmd: () => [0, 0, 0], T: 6 },
  { name: 'forward 0.5', cmd: () => [0.5, 0, 0], T: 9 },
  { name: 'forward 1.0', cmd: () => [1, 0, 0], T: 9 },
  { name: 'back 0.3', cmd: () => [-0.3, 0, 0], T: 9 },
  { name: 'left 0.3', cmd: () => [0, 0.3, 0], T: 9 },
  { name: 'turn 0.6', cmd: () => [0, 0, 0.6], T: 9 },
  { name: 'arc 0.5/0.5', cmd: () => [0.5, 0, 0.5], T: 9 },
  { name: 'walk then stop', cmd: (t) => [t < 5 ? 0.6 : 0, 0, 0], T: 9 },
  { name: 'shove 60N 0.2s', cmd: () => [0.5, 0, 0], T: 9, push: true },
  { name: 'turn then stop', cmd: (t) => [0, 0, t < 3 ? 0.6 : 0], T: 8, stopAt: 3 },
  { name: 'servo to 90deg', cmd: (t, yaw) => [0, 0, Math.abs(1.571 - yaw) < 0.12 ? 0 : Math.max(-0.8, Math.min(0.8, 1.5 * (1.571 - yaw)))], T: 9, goal: 1.571 },
  { name: 'happy style', cmd: () => [0.5, 0, 0], T: 9, style: 17 },
  { name: 'crouch style', cmd: () => [0.5, 0, 0], T: 9, style: 22 },
];
let bad = 0;
for (const c of CASES.filter((x) => only.split(',').some((o) => x.name.includes(o)))) {
  mj.mj_resetDataKeyframe(model, data, 0);
  data.qpos[2] = 0.79;
  mj.mj_forward(model, data);
  tracker.reset(); commander.reset(); commander.style = c.style ?? null;
  const first = await runPlan(commander.firstRequest());
  tracker.accept(S.resample(first.qpos, first.frames), 0);
  let pending = null, fell = null, minZ = 9, yaw = 0, prev = 0, track = 0, plans = 0, mark = null, ctl = 0, atStop = 0, peak = 0, settled = 0, playing = false, clipEnd = null, far = 0;
  const N = c.T * 50;
  for (let k = 0; k < N; k++) {
    const q = data.qpos, quat = q.slice(3, 7), h = S.headingOf(quat);
    yaw += S.wrap(h - prev); prev = h;
    if (c.stopAt && k === c.stopAt * 50) atStop = yaw;
    if (c.goal) { peak = Math.max(peak, yaw); if (Math.abs(yaw - c.goal) > 0.15) settled = k / 50; }
    if (k === N - 200) mark = { x: q[0], y: q[1], yaw, k };
    if (pending && k >= pending.at) { tracker.accept(S.resample(pending.res.qpos, pending.res.frames), pending.gen); pending = null; }
    if (c.clip && k === 50) { tracker.play(c.clip); playing = true; pending = null; }
    if (playing && tracker.motion.n - tracker.frame <= latency + 7) { playing = false; commander.resume(tracker, latency + 2); clipEnd = [q[0], q[1], yaw]; }
    far = Math.max(far, Math.hypot(q[0], q[1]));
    const due = playing ? null : commander.tick(c.cmd(k / 50, yaw), tracker, !!pending, latency + 2);
    if (due) { pending = { at: k + latency, gen: due.gen, res: await runPlan(due.req) }; plans++; }
    const [w, x, y, z] = quat;
    const t0 = performance.now();
    const target = await tracker.step({ quat, gyro: data.qvel.slice(3, 6), gravity: [-2 * (x * z - w * y), -2 * (y * z + w * x), -(1 - 2 * (x * x + y * y))], q: q.slice(7, 36), dq: data.qvel.slice(6, 35) });
    ctl += performance.now() - t0;
    data.xfrc_applied.fill(0);
    if (c.push && k >= 250 && k < 260) data.xfrc_applied[6 + 1] = 60;
    data.ctrl.set(target);
    for (let s = 0; s < 4; s++) mj.mj_step(model, data);
    const m = tracker.motion; let e = 0;
    for (let j = 0; j < S.NJ; j++) e += Math.abs(m.q[tracker.frame * S.NJ + j] - data.qpos[7 + S.LAB_TO_MJ[j]]);
    track += e / S.NJ;
    minZ = Math.min(minZ, data.qpos[2]);
    if (data.qpos[2] < 0.35) { fell = (k / 50).toFixed(1); break; }
  }
  const dt = (N - mark?.k) / 50, dyaw = mark ? yaw - mark.yaw : 0, mid = mark ? mark.yaw + dyaw / 2 : 0;
  const dx = data.qpos[0] - mark?.x, dy = data.qpos[1] - mark?.y;
  if (fell) bad++;
  const extra = clipEnd ? `wander=${far.toFixed(2)}m, after the clip: moved ${Math.hypot(data.qpos[0] - clipEnd[0], data.qpos[1] - clipEnd[1]).toFixed(2)}m turned ${((yaw - clipEnd[2]) * 57.3).toFixed(0)}deg` : c.stopAt ? `coast after stop=${((yaw - atStop) * 57.3).toFixed(0)}deg` : c.goal ? `final=${(yaw * 57.3).toFixed(0)}deg peak=${(peak * 57.3).toFixed(0)} settled=${settled}s` : '';
  console.log(c.name.padEnd(16), fell ? `FELL at ${fell}s` : 'upright', `minZ=${minZ.toFixed(2)} plans=${plans} jointErr=${((track / N) * 57.3).toFixed(1)}deg ctl=${(ctl / N).toFixed(1)}ms`,
    mark && !fell ? `last4s: vx=${((dx * Math.cos(mid) + dy * Math.sin(mid)) / dt).toFixed(2)} vy=${((-dx * Math.sin(mid) + dy * Math.cos(mid)) / dt).toFixed(2)} wz=${(dyaw / dt).toFixed(2)}` : '', extra);
}
console.log('planner ms mean', (planTimes.reduce((a, b) => a + b, 0) / planTimes.length).toFixed(0), 'n', planTimes.length);
process.exit(bad ? 1 : 0);
