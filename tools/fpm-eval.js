// Stair and flat-walk evaluation for the G1 FPM (perceptive) policy. Load on the dev
// server with ?robot=g1&policy=fpm (tools/fpm-runner.mjs does this):
//   await window.__fpm.stairs({ dir: 'up', n: 10, terrain: 'sensor' })
//   await window.__fpm.flat()
//   await window.__fpm.flat({ manual: true })     // commands through onFrame, like the joystick (guard active)
//   await window.__fpm.wall({ speeds: [0.5, 0.8, 1.0] })  // drive at the spawn's hallway wall by hand
//
// The "operator" steering up the flight uses the simulator's true pose (it stands in
// for a person with a joystick lining the robot up with the stairs). That drives the
// velocity command only; the robot itself sees only its sensors, unless terrain is
// 'truth' (dev comparison: heights by ray casting instead of the depth-camera map).
(() => {
  const rt = () => window.playground.runtime;
  const wrap = (a) => Math.atan2(Math.sin(a), Math.cos(a));

  // Stair foot / head poses per scene: centre line x, start y, heading, goal (y, floor z).
  const STAIRS = {
    // house.py: x -0.5..0.45, risers from y -4.15 every 0.25 m, 15 x 0.2 m, landing z 3.0 from y -0.65
    house: {
      cx: -0.025,
      up: { y: -4.75, yaw: Math.PI / 2, floor: 0, goalY: -0.3, goalZ: 3.0 },
      down: { y: -0.15, yaw: -Math.PI / 2, floor: 3.0, goalY: -4.6, goalZ: 0 },
    },
    // beach_villa.py: x -7.125..-6.35, risers from y 1.51 every 0.23 m, 14 x 0.207 m, landing z 2.9 from y 4.5
    beach_villa: {
      cx: -6.74,
      up: { y: 1.0, yaw: Math.PI / 2, floor: 0, goalY: 4.85, goalZ: 2.9 },
      down: { y: 5.0, yaw: -Math.PI / 2, floor: 2.9, goalY: 1.1, goalZ: 0 },
    },
  };

  function rng(seed) {
    let s = seed >>> 0 || 1;
    return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
  }

  const simWait = (s) =>
    new Promise((res) => {
      const c = rt().controller;
      const t0 = c.getState().simTime;
      const f = () => (c.getState().simTime - t0 >= s || c.isFallen() ? res() : setTimeout(f, 30));
      f();
    });

  /** Robot foot geoms and stair geoms, for misstep counting. */
  function geomSets() {
    const r = rt(), { mj, model: m } = r.handles;
    const feet = new Set(), stairs = new Set();
    const ankles = ['left_ankle_roll_link', 'right_ankle_roll_link'].map((n) => mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY.value, n));
    for (let g = 0; g < m.ngeom; g++) {
      if (ankles.includes(m.geom_bodyid[g])) feet.add(g);
      const name = mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM.value, g) ?? '';
      if (m.geom_bodyid[g] === 0 && /stair/i.test(name)) stairs.add(g);
    }
    return { feet, stairs };
  }

  /** Riser / edge strikes: foot-stair contacts whose normal is mostly horizontal. */
  function edgeContacts(sets) {
    const d = rt().handles.data;
    const list = d.contact;
    let n = 0;
    try {
      for (let i = 0; i < d.ncon; i++) {
        const c = list.get(i);
        const a = c.geom1, b = c.geom2;
        if ((sets.feet.has(a) && sets.stairs.has(b)) || (sets.feet.has(b) && sets.stairs.has(a))) {
          if (Math.abs(c.frame[2]) < 0.5) n++; // contact normal = first row of frame
        }
      }
    } finally {
      list.delete?.();
    }
    return n;
  }

  /** One trial: place, settle, walk the flight with operator steering. */
  async function trial(scene, dir, opts, rand) {
    const r = rt(), ctl = r.controller;
    const S = STAIRS[scene][dir], cx = STAIRS[scene].cx;
    let wall0 = performance.now();
    let simRun = 0; // control-step seconds this trial (simTime restarts on teleport)
    const x = cx + (rand() - 0.5) * 2 * (opts.jitterX ?? 0.06);
    const y = S.y + (rand() - 0.5) * 2 * (opts.jitterY ?? 0.08);
    const yaw = S.yaw + (rand() - 0.5) * 2 * (opts.jitterYaw ?? 0.08);
    const z = ctl.getSpawnHeightNear([x, y, S.floor + 0.5]);
    r.teleport(x, y, z, yaw);
    const sets = geomSets();
    let cmd = [0, 0, 0];
    let strikes = 0, wasStrike = false, maxTilt = 0, limited = 0, walking = 0, firstLimit = null;
    const speed = opts.speed ?? 0.5;
    r.autopilot = (_t, dt) => {
      simRun += dt;
      const p = ctl.getBasePose();
      if (cmd[0] !== 0) {
        // operator: hold the heading, stay on the centre line
        const eYaw = wrap(S.yaw - p.yaw);
        const sgn = Math.sin(S.yaw) > 0 ? 1 : -1; // flights run along +-y
        const lat = -sgn * (cx - p.position[0]); // + = centre line is to the robot's left
        const wz = Math.max(-0.6, Math.min(0.6, 1.5 * eYaw + 1.2 * lat));
        const vy = Math.max(-0.2, Math.min(0.2, 1.0 * lat));
        ctl.setVelocityCommand(speed, vy, wz);
      } else ctl.setVelocityCommand(0, 0, 0);
      if (cmd[0] !== 0) {
        walking++;
        if (r.guard?.state.limiting && r.guard.state.scale < 0.9) {
          limited++;
          firstLimit ??= { pos: p.position.map((v) => +v.toFixed(2)), at: r.guard.state.at?.map((v) => +v.toFixed(2)), free: +r.guard.state.free.toFixed(2) };
        }
      }
      const e = edgeContacts(sets);
      if (e > 0 && !wasStrike) strikes++;
      wasStrike = e > 0;
      const q = p.quaternion;
      const tilt = Math.acos(Math.min(1, 1 - 2 * (q[1] * q[1] + q[2] * q[2])));
      maxTilt = Math.max(maxTilt, tilt);
    };
    await simWait(opts.settle ?? 1.5);
    const fellSettling = ctl.isFallen();
    // realtime factor from here on (the first settle also pays for page warm-up)
    wall0 = performance.now();
    simRun = 0;
    cmd = [speed, 0, 0];
    const t0 = ctl.getState().simTime;
    const sgn = Math.sin(S.yaw) > 0 ? 1 : -1;
    let ok = false;
    while (!ctl.isFallen() && ctl.getState().simTime - t0 < (opts.timeout ?? 25)) {
      const p = ctl.getBasePose().position;
      const floorZ = ctl.groundHeightAt(p[0], p[1], p[2]) ?? -9;
      if (sgn * (p[1] - S.goalY) > 0 && Math.abs(floorZ - S.goalZ) < 0.05) {
        ok = true;
        break;
      }
      await simWait(0.1);
    }
    cmd = [0, 0, 0];
    const t = ctl.getState().simTime - t0;
    await simWait(1.0); // must stay up after stopping
    const fallen = ctl.isFallen() || fellSettling;
    const p = ctl.getBasePose().position;
    // realtime factor over the trial: below ~0.9 the machine was contended (re-run before counting)
    const rtf = simRun / ((performance.now() - wall0) / 1000);
    return { ok: ok && !fallen, fallen, t: +t.toFixed(1), rtf: +rtf.toFixed(2), strikes, maxTiltDeg: +((maxTilt * 180) / Math.PI).toFixed(1), guardPct: Math.round((100 * limited) / Math.max(1, walking)), firstLimit, end: p.map((v) => +v.toFixed(2)) };
  }

  async function stairs({ dir = 'up', n = 10, terrain = 'sensor', seed = 1, ...opts } = {}) {
    const r = rt();
    const scene = r.scene.id;
    if (!STAIRS[scene]) throw new Error(`no stair poses for scene ${scene}`);
    const prevAuto = r.autopilot, prevFrame = r.onFrame, prevReset = r.autoResetAfter;
    r.onFrame = () => {};
    r.autoResetAfter = 0;
    r.setTerrainMode(terrain);
    // guard: the manual-driving collision guard also filters this operator's commands
    const prevGuard = r.commandGuard;
    if (opts.guard) r.commandGuard = 'always';
    const rand = rng(seed);
    const trials = [];
    const fps = [];
    for (let i = 0; i < n; i++) {
      trials.push(await trial(scene, dir, opts, rand));
      fps.push(r.telemetry.renderFps);
    }
    r.autopilot = prevAuto;
    r.onFrame = prevFrame;
    r.autoResetAfter = prevReset;
    r.commandGuard = prevGuard;
    return {
      scene, dir, terrain, guard: !!opts.guard, sensors: r.controller.getSensorMode(),
      success: trials.filter((t) => t.ok).length, falls: trials.filter((t) => t.fallen).length, n,
      strikes: trials.reduce((a, t) => a + t.strikes, 0),
      meanFps: +(fps.reduce((a, b) => a + b, 0) / fps.length).toFixed(0),
      minRtf: Math.min(...trials.map((t) => t.rtf)),
      contended: trials.filter((t) => t.rtf < 0.9).length,
      trials,
    };
  }

  /** Flat-floor checks: forward, turning, standing, backward (true velocities, base frame). */
  async function flat({ terrain = 'sensor', manual = false } = {}) {
    const r = rt(), ctl = r.controller;
    r.autoResetAfter = 0;
    r.setTerrainMode(terrain);
    r.reset();
    const wall0 = performance.now(), sim0 = ctl.getState().simTime;
    let cmd = [0, 0, 0];
    // manual: set the command once per rendered frame, as App.tsx does for the keyboard / joystick
    r.onFrame = manual ? () => ctl.setVelocityCommand(...cmd) : () => {};
    r.autopilot = manual ? () => {} : () => ctl.setVelocityCommand(...cmd);
    const segs = [['stand', [0, 0, 0], 4], ['fwd 0.5', [0.5, 0, 0], 4], ['fwd 0.8', [0.8, 0, 0], 4], ['turn 0.8', [0, 0, 0.8], 4], ['arc 0.4/0.5', [0.4, 0, 0.5], 4], ['back -0.5', [-0.5, 0, 0], 4], ['side 0.3', [0, 0.3, 0], 4], ['stop', [0, 0, 0], 4]];
    const out = [];
    for (const [name, c, T] of segs) {
      cmd = c;
      await simWait(T / 2);
      const p0 = ctl.getBasePose(), t0 = ctl.getState().simTime;
      await simWait(T / 2);
      const p1 = ctl.getBasePose(), t1 = ctl.getState().simTime;
      const cy = Math.cos(p0.yaw), sy = Math.sin(p0.yaw);
      const dx = p1.position[0] - p0.position[0], dy = p1.position[1] - p0.position[1];
      out.push({
        name,
        vx: +((cy * dx + sy * dy) / (t1 - t0)).toFixed(3),
        vy: +((-sy * dx + cy * dy) / (t1 - t0)).toFixed(3),
        wz: +(wrap(p1.yaw - p0.yaw) / (t1 - t0)).toFixed(3),
        fallen: ctl.isFallen(),
      });
      if (ctl.isFallen()) break;
    }
    cmd = [0, 0, 0];
    return { policy: ctl.getPolicyConfig().onnx, sensors: ctl.getSensorMode(), terrain, manual, segs: out, fps: Math.round(r.telemetry.renderFps), rtf: +((ctl.getState().simTime - sim0) / ((performance.now() - wall0) / 1000)).toFixed(2) };
  }

  /**
   * Test harness only: true distance (m) from the pelvis to the first thing straight
   * ahead at chest height (mj_ray, started 0.35 m ahead to clear the robot's own arms).
   */
  function wallAhead() {
    const r = rt(), { mj, model: m, data: d } = r.handles;
    const p = r.controller.getBasePose();
    const c = Math.cos(p.yaw), s = Math.sin(p.yaw);
    let best = Infinity;
    for (const dz of [0.0, 0.3]) {
      const o = [p.position[0] + 0.35 * c, p.position[1] + 0.35 * s, p.position[2] + dz];
      const dist = mj.mj_ray(m, d, o, [c, s, 0], [1, 1, 0, 0, 0, 0], true, -1, null, null);
      if (dist >= 0) best = Math.min(best, 0.35 + dist);
    }
    return best;
  }

  /**
   * Manual drive into a wall: from the spawn pose (or `pose`), hold `cmd` for `T` s
   * through onFrame (the joystick path), then stand 2 s. Records falls, the guard's
   * state and the true distance left to the wall (scoring only).
   */
  async function wall({ speeds = [0.5, 0.8, 1.0], dirs = [[1, 0]], T = 8, n = 1, pose = null, guard = 'manual' } = {}) {
    const r = rt(), ctl = r.controller;
    const prevFrame = r.onFrame, prevAuto = r.autopilot, prevReset = r.autoResetAfter, prevGuard = r.commandGuard;
    r.autoResetAfter = 0;
    r.commandGuard = guard;
    const out = [];
    for (const v of speeds) for (const [ux, uy] of dirs) for (let k = 0; k < n; k++) {
      if (pose) r.teleport(pose[0], pose[1], ctl.getSpawnHeightNear([pose[0], pose[1], (pose[3] ?? 0) + 0.5]), pose[2]);
      else r.reset();
      let cmd = [0, 0, 0];
      let limited = 0, steps = 0, maxTilt = 0;
      r.onFrame = () => ctl.setVelocityCommand(...cmd);
      r.autopilot = () => {
        steps++;
        if (r.guard?.state.limiting) limited++;
        const q = ctl.getBasePose().quaternion;
        maxTilt = Math.max(maxTilt, Math.acos(Math.min(1, 1 - 2 * (q[1] * q[1] + q[2] * q[2]))));
      };
      await simWait(1.5);
      const d0 = wallAhead();
      cmd = [v * ux, v * uy, 0];
      await simWait(T);
      const free = r.guard?.state.free ?? null;
      cmd = [0, 0, 0];
      await simWait(2);
      out.push({
        v, dir: [ux, uy], fallen: ctl.isFallen(), wallStart: +d0.toFixed(2), wallEnd: +wallAhead().toFixed(2),
        guardFree: free === null ? null : +free.toFixed(2), limitedPct: Math.round((100 * limited) / Math.max(1, steps)),
        maxTiltDeg: +((maxTilt * 180) / Math.PI).toFixed(1),
      });
    }
    r.onFrame = prevFrame;
    r.autopilot = prevAuto;
    r.autoResetAfter = prevReset;
    r.commandGuard = prevGuard;
    return { policy: ctl.getPolicyConfig().onnx, guard, falls: out.filter((o) => o.fallen).length, n: out.length, trials: out };
  }

  window.__fpm = { stairs, flat, wall, wallAhead, STAIRS };
})();
