// Locomotion evaluation: flat-ground velocity tracking and stair runs. Load on the dev server:
//   const s = document.createElement('script'); s.src = '/tools/loco-eval.js'; document.head.append(s);
//   await window.__loco.flat()                       // scripted velocity segments, tracking error
//   await window.__loco.stairs({ ...STAIRS.house.up, tries: 10 })
//
// Everything runs in sim time through SimRuntime.autopilot (the hook the navigator uses),
// so results do not depend on the frame rate. The policy sees only the robot's sensors.
// Simulator truth is read here for two things only: scoring, and the "operator" who keeps
// the joystick pointed up the flight (a person steering a blind robot by eye, as
// tools/map-drive.js does). Truth never enters the observation.
(() => {
  const rt = () => window.playground.runtime;
  const wrap = (a) => Math.atan2(Math.sin(a), Math.cos(a));
  const clamp = (x, lo, hi) => Math.min(Math.max(x, lo), hi);

  /** Run `tick(simTime, dt)` at the policy rate until it returns true (or `maxSim` s pass). */
  function runSim(tick, maxSim) {
    const r = rt();
    const prevAuto = r.autopilot, prevFrame = r.onFrame, prevReset = r.autoResetAfter;
    r.autoResetAfter = 0; // a fall ends the try; don't let the runtime stand it back up
    let t0 = null;
    return new Promise((resolve) => {
      r.onFrame = () => {}; // ignore keyboard / joystick during the run
      r.autopilot = (t, dt) => {
        if (t0 === null) t0 = t;
        const done = tick(t - t0, dt) || t - t0 > maxSim;
        if (done) {
          r.autopilot = prevAuto;
          r.onFrame = prevFrame;
          r.autoResetAfter = prevReset;
          r.controller.setVelocityCommand(0, 0, 0);
          resolve(t - t0);
        }
      };
    });
  }

  /** Scripted velocity segments on the current spot; truth base-frame velocity scores tracking. */
  async function flat({
    segments = [
      { name: 'stand', t: 3, cmd: [0, 0, 0] },
      { name: 'fwd 0.5', t: 4, cmd: [0.5, 0, 0] },
      { name: 'fwd 1.0', t: 4, cmd: [1.0, 0, 0] },
      { name: 'back 0.5', t: 4, cmd: [-0.5, 0, 0] },
      { name: 'left 0.4', t: 4, cmd: [0, 0.4, 0] },
      { name: 'right 0.4', t: 4, cmd: [0, -0.4, 0] },
      { name: 'turn +1', t: 4, cmd: [0, 0, 1.0] },
      { name: 'turn -1', t: 4, cmd: [0, 0, -1.0] },
      { name: 'fwd 0.6 + turn 0.5', t: 4, cmd: [0.6, 0, 0.5] },
      { name: 'stand', t: 4, cmd: [0, 0, 0] },
    ],
    settle = 1.5,
    reset = true,
  } = {}) {
    const r = rt(), ctl = r.controller;
    if (reset) r.reset();
    const out = segments.map((s) => ({ name: s.name, cmd: s.cmd, n: 0, ex: 0, ey: 0, ew: 0, vx: 0, vy: 0, wz: 0 }));
    let falls = 0, wasFallen = false;
    const ends = [];
    let acc = 0;
    for (const s of segments) ends.push((acc += s.t));
    const wall0 = performance.now();
    await runSim((t) => {
      const i = ends.findIndex((e) => t < e);
      if (i < 0) return true;
      const s = segments[i];
      ctl.setVelocityCommand(s.cmd[0], s.cmd[1], s.cmd[2]);
      const st = ctl.getState();
      if (st.fallen && !wasFallen) falls++;
      wasFallen = st.fallen;
      if (t - (ends[i] - s.t) > settle) {
        const o = out[i], v = st.linearVelocityBase, w = st.angularVelocityBase[2];
        const c = ctl.getVelocityCommand();
        o.n++;
        o.vx += v[0]; o.vy += v[1]; o.wz += w;
        o.ex += Math.abs(v[0] - c.vx); o.ey += Math.abs(v[1] - c.vy); o.ew += Math.abs(w - c.yawRate);
      }
      return false;
    }, acc + 1);
    const wall = (performance.now() - wall0) / 1000;
    const f = (x) => Math.round(x * 1000) / 1000;
    const rows = out.map((o) => ({
      name: o.name,
      cmd: o.cmd,
      mean: [f(o.vx / o.n), f(o.vy / o.n), f(o.wz / o.n)],
      absErr: [f(o.ex / o.n), f(o.ey / o.n), f(o.ew / o.n)],
    }));
    return { falls, simSeconds: acc, wallSeconds: f(wall), realtime: f(acc / wall), rows, policy: ctl.getPolicyConfig()?.onnx, sensors: ctl.getSensorMode() };
  }

  // Simple deterministic RNG so a set of tries is repeatable.
  function rng(seed) {
    let s = seed >>> 0;
    return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
  }

  /**
   * Stair runs. The robot starts on `start` facing `yaw`, stands for `settle` s, then the
   * operator holds `vx` and keeps it on the flight's centre line (axis through `line`,
   * direction `yaw`). Success: base reaches `goal.z` (above for up, below for down) and
   * passes `goal.along` metres along the axis from `line` without falling.
   */
  async function stairs({ start, yaw, floorZ, goal, vx = 0.5, timeout = 25, settle = 1.0, tries = 1, seed = 1, jitter = { xy: 0.05, yaw: 0.08 }, verbose = false, cam = null, sensors = null }) {
    const r = rt(), ctl = r.controller;
    const rand = rng(seed);
    const ax = [Math.cos(yaw), Math.sin(yaw)];
    const results = [];
    // Diagnosis only: sensors 'truth' feeds exact state, to separate estimator effects from the policy.
    const prevMode = ctl.getSensorMode();
    if (sensors) ctl.setSensorMode(sensors);
    for (let k = 0; k < tries; k++) {
      const lat = k === 0 ? 0 : (rand() * 2 - 1) * jitter.xy;
      const dyaw = k === 0 ? 0 : (rand() * 2 - 1) * jitter.yaw;
      const sx = start[0] - ax[1] * lat, sy = start[1] + ax[0] * lat;
      r.teleport(sx, sy, ctl.getSpawnHeightNear([sx, sy, floorZ + 0.5]), yaw + dyaw);
      if (cam) sideCamera(cam);
      let fell = false, ok = false, maxZ = -1e9, minZ = 1e9, maxAlong = -1e9, tEnd = 0, maxLat = 0;
      const tUsed = await runSim((t) => {
        const p = ctl.getBasePose();
        const dx = p.position[0] - start[0], dy = p.position[1] - start[1];
        const along = dx * ax[0] + dy * ax[1];
        const e = -dx * ax[1] + dy * ax[0]; // + = left of the centre line
        maxZ = Math.max(maxZ, p.position[2]);
        minZ = Math.min(minZ, p.position[2]);
        maxAlong = Math.max(maxAlong, along);
        maxLat = Math.max(maxLat, Math.abs(e));
        if (ctl.isFallen()) { fell = true; tEnd = t; return true; }
        const zOk = goal.dir > 0 ? p.position[2] >= goal.z : p.position[2] <= goal.z;
        if (zOk && along >= goal.along) { ok = true; tEnd = t; return true; }
        if (t < settle) { ctl.setVelocityCommand(0, 0, 0); return false; }
        // Operator: aim back at the centre line, hold the heading along the flight.
        const want = yaw + clamp(-1.5 * e, -0.35, 0.35);
        ctl.setVelocityCommand(vx, 0, clamp(2.0 * wrap(want - p.yaw), -0.8, 0.8));
        return false;
      }, timeout);
      const p = ctl.getBasePose();
      const res = {
        k, ok, fell, t: Math.round((tEnd || tUsed) * 100) / 100,
        maxZ: +maxZ.toFixed(3), minZ: +minZ.toFixed(3), maxAlong: +maxAlong.toFixed(2), maxLat: +maxLat.toFixed(2),
        end: p.position.map((x) => +x.toFixed(2)),
      };
      if (verbose) console.log('stairs try', JSON.stringify(res));
      results.push(res);
    }
    ctl.setSensorMode(prevMode);
    return {
      sensors: sensors ?? prevMode,
      success: results.filter((x) => x.ok).length,
      falls: results.filter((x) => x.fell).length,
      tries,
      results,
    };
  }

  /** Debug view: put the follow camera `cam.left` m to the robot's left, `cam.up` m up (follow mode keeps the offset). */
  function sideCamera(cam) {
    const r = rt(), R = r.renderer;
    if (R.getCameraMode() !== 'follow') r.setCameraMode('follow');
    const p = r.controller.getBasePose();
    const lx = -Math.sin(p.yaw), ly = Math.cos(p.yaw);
    const fx = Math.cos(p.yaw) * (cam.ahead ?? 0), fy = Math.sin(p.yaw) * (cam.ahead ?? 0);
    R.perspective.position.set(p.position[0] + lx * cam.left + fx, p.position[2] + cam.up, -(p.position[1] + ly * cam.left + fy));
  }

  /**
   * Load a scene that is not in the catalog (e.g. the dev-only stairs_test course) with the
   * current robot and policy. Same sensor suite and latency as the catalog Go2 entry.
   */
  async function loadScene(sceneId, {
    estimator = { imuSite: 'imu', feet: ['FL', 'FR', 'RL', 'RR'], footRadius: 0.022 },
    latencyMs = 5,
  } = {}) {
    const r = rt(), ctl = r.controller;
    const robotId = ctl.robotId, onnx = ctl.getPolicyConfig().onnx;
    const dir = `${location.pathname.replace(/[^/]*$/, '')}sim/policies/${robotId}/`;
    await r.load({
      sceneId, robotId,
      policy: { onnx: dir + onnx, config: dir + onnx.replace(/\.onnx$/, '.json') },
      palette: { accent: 0x5eead4 }, background: 0x0d1117, estimator, latencyMs,
    });
    return { scene: sceneId, policy: r.controller.getPolicyConfig().onnx, sensors: r.controller.getSensorMode() };
  }

  /** Ground profile along a line (for checking stair geometry). */
  function profile(x0, y0, yaw, len = 6, step = 0.05, fromZ = 5) {
    const ctl = rt().controller;
    const pts = [];
    for (let s = 0; s <= len; s += step) {
      const x = x0 + Math.cos(yaw) * s, y = y0 + Math.sin(yaw) * s;
      pts.push([+s.toFixed(2), +(ctl.groundHeightAt(x, y, fromZ) ?? NaN).toFixed(3)]);
    }
    return pts;
  }

  // Recorded observations for offline comparison with Python onnxruntime.
  async function recordObs({ steps = 150, cmd = [0.5, 0, 0.2] } = {}) {
    const r = rt(), ctl = r.controller;
    const rec = [];
    const p = ctl.policy;
    const run = p.run.bind(p);
    p.run = async (obs) => {
      // Raw sensor terms, read before the action updates lastAction (as the builder saw them).
      const c = ctl.ctx, s = c.sensors;
      const raw = {
        gyro: Array.from(s.gyro), gravity: Array.from(s.gravity), cmd: Array.from(c.command),
        q: Array.from(c.qposAdr, (a) => s.encQ[a]), dq: Array.from(c.dofAdr, (a) => s.encV[a]),
        last: Array.from(c.lastAction),
      };
      const a = await run(obs);
      rec.push({ obs: Array.from(obs), act: Array.from(a), raw });
      return a;
    };
    r.reset();
    await runSim((t) => {
      ctl.setVelocityCommand(cmd[0], cmd[1], cmd[2]);
      return rec.length >= steps;
    }, steps * 0.02 + 5);
    p.run = run;
    return rec;
  }

  window.__loco = { flat, stairs, profile, recordObs, runSim, sideCamera, loadScene };
})();
