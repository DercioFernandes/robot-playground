// Stair and flat-walk evaluation for the G1 FPM (perceptive) policy. Load on the dev
// server with ?robot=g1&policy=fpm (tools/fpm-runner.mjs does this):
//   await window.__fpm.stairs({ dir: 'up', n: 10, terrain: 'sensor' })
//   await window.__fpm.flat()
//   await window.__fpm.flat({ manual: true })     // commands through onFrame, like the joystick (guard active)
//   await window.__fpm.wall({ speeds: [0.5, 0.8, 1.0] })  // drive at the spawn's hallway wall by hand
//
// Diagnosis options for stairs() (truth is read to score / ablate, never fed to the robot
// except in the named ablations): timeScale (2 is real time on the RTX 4050), diag (log the
// foot patches against ray-cast truth at the same cells, velocity / gravity / odometry
// errors, the last 3 s and the worst patch of failed trials), hideGlass (balustrade
// colliders invisible to rays, still solid), oraclePose (map built and read with the true
// IMU pose), map / est / suite (ElevationMap, BaseVelocityEstimator, SensorSuite fields for
// the batch, e.g. { est: { gate: 0.4 } }). estDiag(): per-step estimator log on a flight
// with true contacts and foot slip. See NOTES.md "FPM descent investigation".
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


  // --- Diagnostics (test harness only: reads the simulator's truth to score) ---------

  /** Ray-cast truth heights relative to the true torso, like TruthTerrain (dev only). */
  function truthHeights(body) {
    const { mj, model: m, data: d } = rt().handles;
    let px = 0, py = 0, pz = 0, c = 1, s = 0;
    return {
      begin() {
        const xp = d.xpos, xm = d.xmat;
        px = xp[body * 3]; py = xp[body * 3 + 1]; pz = xp[body * 3 + 2];
        const yaw = Math.atan2(xm[body * 9 + 3], xm[body * 9]);
        c = Math.cos(yaw); s = Math.sin(yaw);
      },
      ground(x, y) {
        const wx = px + c * x - s * y, wy = py + s * x + c * y, z0 = pz + 0.3;
        const dd = mj.mj_ray(m, d, [wx, wy, z0], [0, 0, -1], [1, 1, 0, 0, 0, 0], true, -1, null, null);
        return dd >= 0 ? z0 - dd - pz : NaN;
      },
      world(x, y) { return [px + c * x - s * y, py + s * x + c * y]; },
    };
  }

  /**
   * Wrap the robot's terrain source: the policy still gets the map's heights, and the
   * truth heights at the same scanner-frame cells are recorded alongside (diagnosis only).
   */
  function installDiag(cfg) {
    const ctl = rt().controller, fh = ctl.foothold;
    const base = fh.terrain;
    const truth = truthHeights(fh.frame.body);
    const n = cfg.patch * cfg.patch;
    const rec = new Float64Array(2 * n);
    const cells = new Float64Array(4 * n);
    let k = 0;
    const w = {
      kind: base.kind,
      begin() { base.begin(); truth.begin(); k = 0; },
      ground(x, y) {
        const v = base.ground(x, y);
        if (k < 2 * n) {
          const [wx, wy] = truth.world(x, y);
          cells[2 * k] = wx; cells[2 * k + 1] = wy;
          rec[k++] = -truth.ground(x, y) - cfg.offset;
        }
        return v;
      },
      reset() { base.reset(); },
    };
    ctl.setTerrain(w);
    return { rec, cells, n, base };
  }

  /** Per-control-step diagnostics: patch error per foot, estimate errors. */
  function diagStep(D) {
    const r = rt(), ctl = r.controller, s = ctl.sensors, { mj, model: m, data: d } = r.handles;
    const fh = ctl.foothold, n = D.n;
    const out = { t: +ctl.getState().simTime.toFixed(2) };
    const p = ctl.getBasePose();
    out.pos = p.position.map((v) => +v.toFixed(3));
    for (let f = 0; f < 2; f++) {
      let sa = 0, ss = 0, mx = 0, c3 = 0, c3n = 0;
      for (let i = 0; i < n; i++) {
        const e = fh.patch[f * n + i] - D.rec[f * n + i]; // + = map says lower ground than truth
        if (!Number.isFinite(e)) continue;
        sa += Math.abs(e); ss += e;
        if (Math.abs(e) > Math.abs(mx)) mx = e;
        const dx = Math.floor(i / 7) - 3, dy = (i % 7) - 3;
        if (Math.abs(dx) <= 1 && Math.abs(dy) <= 1) { c3 += e; c3n++; }
      }
      out[f ? 'R' : 'L'] = { mae: +(sa / n).toFixed(3), mean: +(ss / n).toFixed(3), max: +mx.toFixed(3), c3: +(c3 / c3n).toFixed(3), fx: +fh.pred[2 * f].toFixed(2), fy: +fh.pred[2 * f + 1].toFixed(2) };
    }
    // velocity estimate vs truth (IMU frame), gravity error (deg)
    D.velAdr ??= m.sensor_adr[mj.mj_name2id(m, mj.mjtObj.mjOBJ_SENSOR.value, 'imu_lin_vel')];
    D.imuSite ??= mj.mj_name2id(m, mj.mjtObj.mjOBJ_SITE.value, 'imu_in_pelvis') >= 0 ? mj.mj_name2id(m, mj.mjtObj.mjOBJ_SITE.value, 'imu_in_pelvis') : mj.mj_name2id(m, mj.mjtObj.mjOBJ_SITE.value, 'imu');
    const ev = s.linVel(), tv = d.sensordata.subarray(D.velAdr, D.velAdr + 3);
    out.ve = [0, 1, 2].map((i) => +(ev[i] - tv[i]).toFixed(3));
    // odometry (+ map correction) minus the true IMU position, world axes
    const tp = s.trueImuPose(), el = r.elevation;
    out.oe = [+(s.odom.x + (el?.corr[0] ?? 0) - tp.x).toFixed(3), +(s.odom.y + (el?.corr[1] ?? 0) - tp.y).toFixed(3), +(s.odom.z + (el?.corr[2] ?? 0) - tp.z).toFixed(3)];
    if (D.imuSite >= 0) {
      const R = d.site_xmat.subarray(D.imuSite * 9, D.imuSite * 9 + 9);
      const tg = [-R[6], -R[7], -R[8]], g = s.gravity;
      out.ge = +((Math.acos(Math.min(1, tg[0] * g[0] + tg[1] * g[1] + tg[2] * g[2])) * 180) / Math.PI).toFixed(2);
    }
    return out;
  }

  /** mode true: rotation and position from the simulator; 'rot' / 'pos': only that part. */
  function oraclePose(mode = true) {
    const r = rt(), s = r.controller.sensors, { mj, model: m, data: d } = r.handles;
    const site = mj.mj_name2id(m, mj.mjtObj.mjOBJ_SITE.value, 'imu_in_pelvis');
    const rot = s.imuToOdomRotation, odom = s.odom;
    if (mode !== 'pos') s.imuToOdomRotation = () => Array.from(d.site_xmat.subarray(site * 9, site * 9 + 9));
    if (mode === 'rot') return () => { s.imuToOdomRotation = rot; };
    // 'xy' / 'z': only those position components from the simulator (rotation estimated)
    if (mode === 'xy' || mode === 'z') s.imuToOdomRotation = rot;
    const P = (i) => d.site_xpos[site * 3 + i];
    const tx = mode !== 'z', tz = mode !== 'xy';
    s.odom = { get x() { return tx ? P(0) : odom.x; }, set x(v) { odom.x = v; }, get y() { return tx ? P(1) : odom.y; }, set y(v) { odom.y = v; },
      get z() { return tz ? P(2) : odom.z; }, set z(v) { odom.z = v; },
      get yaw() { return mode === true || mode === 'pos' ? Math.atan2(d.site_xmat[site * 9 + 3], d.site_xmat[site * 9]) : odom.yaw; }, set yaw(v) { odom.yaw = v; } };
    return () => { s.imuToOdomRotation = rot; s.odom = odom; };
  }

  /** Copy of the two 7x7 patches (map, truth) for the failure dump. */
  function patchDump(D) {
    const fh = rt().controller.foothold, n = D.n;
    const rows = (a, off) => Array.from({ length: 7 }, (_, i) => Array.from({ length: 7 }, (_, j) => +a[off + i * 7 + j].toFixed(2)));
    return { L: { map: rows(fh.patch, 0), truth: rows(D.rec, 0) }, R: { map: rows(fh.patch, n), truth: rows(D.rec, n) }, cellL0: [+D.cells[0].toFixed(2), +D.cells[1].toFixed(2)], cellR0: [+D.cells[2 * n].toFixed(2), +D.cells[2 * n + 1].toFixed(2)] };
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
    const D = opts.D;
    const hist = [];
    let worst = null, worstE = 0, sumAbs = 0, cnt = 0, sumVe = 0, sumGe = 0, sumMean = 0;
    const veSum = [0, 0, 0];
    let oeAlong = 0, oeMaxAbs = 0;
    const an0 = r.elevation ? [r.elevation.anchored, r.elevation.anchorRejHi, r.elevation.anchorRejLo] : [0, 0, 0];
    r.autopilot = (_t, dt) => {
      simRun += dt;
      if (D && cmd[0] !== 0) {
        const o = diagStep(D);
        hist.push(o);
        if (hist.length > 150) hist.shift();
        const e = Math.max(o.L.mae, o.R.mae);
        sumAbs += (o.L.mae + o.R.mae) / 2; cnt++;
        sumVe += o.ve[0] ** 2 + o.ve[1] ** 2; sumGe += (o.ge ?? 0) ** 2;
        sumMean += (o.L.mean + o.R.mean) / 2;
        for (let i = 0; i < 3; i++) veSum[i] += o.ve[i];
        // odometry (+ map correction) error along the flight, signed (+ = lags behind the robot)
        oeAlong = -Math.sin(S.yaw) * o.oe[1] - Math.cos(S.yaw) * o.oe[0];
        oeMaxAbs = Math.max(oeMaxAbs, Math.abs(oeAlong));
        if (!ctl.isFallen() && e > worstE) { worstE = e; worst = { at: o, patches: patchDump(D) }; }
      }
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
    let diag;
    if (D) {
      diag = { patchMae: +(sumAbs / Math.max(1, cnt)).toFixed(3), veRms: +Math.sqrt(sumVe / Math.max(1, cnt)).toFixed(3), geRms: +Math.sqrt(sumGe / Math.max(1, cnt)).toFixed(2), veMean: veSum.map((v) => +(v / Math.max(1, cnt)).toFixed(3)), patchMean: +(sumMean / Math.max(1, cnt)).toFixed(3), worstMae: +worstE.toFixed(3), oeEnd: +oeAlong.toFixed(3), oeMax: +oeMaxAbs.toFixed(3),
        anchor: r.elevation ? [r.elevation.anchored - an0[0], r.elevation.anchorRejHi - an0[1], r.elevation.anchorRejLo - an0[2]] : null };
      if (!(ok && !fallen) || opts.dumpAll) {
        // last 2.5 s every 0.1 s, plus the worst patch moment
        diag.tail = hist.filter((_, i) => (hist.length - 1 - i) % 5 === 0);
        diag.worst = worst;
      }
    }
    return { ok: ok && !fallen, fallen, t: +t.toFixed(1), rtf: +(rtf / (r.timeScale || 1)).toFixed(2), diag, strikes, maxTiltDeg: +((maxTilt * 180) / Math.PI).toFixed(1), guardPct: Math.round((100 * limited) / Math.max(1, walking)), firstLimit, end: p.map((v) => +v.toFixed(2)) };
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
    const prevTs = r.timeScale;
    if (opts.timeScale) r.timeScale = opts.timeScale;
    // hideGlass (diagnosis): the balustrade colliders still stop the body but no ray sees them
    const glass = [];
    if (opts.hideGlass) {
      const { mj, model: m } = r.handles;
      for (let g = 0; g < m.ngeom; g++) if (/stairglass_col/.test(mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM.value, g) ?? '')) { glass.push([g, m.geom_group[g]]); m.geom_group[g] = 3; }
    }
    // map (diagnosis / tuning): ElevationMap fields for this batch, e.g. { register: true }
    const prevMap = {};
    if (opts.map && r.elevation) for (const [k, v] of Object.entries(opts.map)) { prevMap[k] = r.elevation[k]; r.elevation[k] = v; }
    // est (A/B): BaseVelocityEstimator fields for this batch, e.g. { gate: 0 }
    const est = r.controller.sensors?.estimator, prevEst = {};
    if (opts.est && est) for (const [k, v] of Object.entries(opts.est)) { prevEst[k] = est[k]; est[k] = v; }
    // suite (A/B): SensorSuite fields for this batch, e.g. { accComp: false, kp: 0.3 }
    const suite = r.controller.sensors, prevSuite = {};
    if (opts.suite && suite) for (const [k, v] of Object.entries(opts.suite)) { prevSuite[k] = suite[k]; suite[k] = v; }
    if (opts.diag) opts.D = installDiag(r.controller.getPolicyConfig().foothold);
    // oraclePose (diagnosis): the elevation map is built and read with the true IMU pose
    // (odometry and attitude replaced for the map only; the policy keeps its estimates)
    const undoOracle = opts.oraclePose ? oraclePose(opts.oraclePose) : null;
    // trueGravity (diagnosis): the true gravity direction replaces the attitude filter's
    // (policy observation, estimator, stance height); the map keeps the estimated rotation
    if (opts.trueGravity && suite) {
      const orig = suite.updateAttitude;
      suite.updateAttitude = function (dt) { orig.call(this, dt); this.gravity.set(this.trueGravity()); };
    }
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
    r.timeScale = prevTs;
    undoOracle?.();
    if (opts.trueGravity && suite) delete suite.updateAttitude;
    if (r.elevation) Object.assign(r.elevation, prevMap);
    if (est) Object.assign(est, prevEst);
    if (suite) Object.assign(suite, prevSuite);
    for (const [g, grp] of glass) r.handles.model.geom_group[g] = grp;
    if (opts.D) { r.setTerrainMode(terrain); delete opts.D; }
    const ds = trials.filter((t) => t.diag);
    const avg = (f, set) => (set.length ? +(set.reduce((a, t) => a + f(t), 0) / set.length).toFixed(3) : null);
    return {
      scene, dir, terrain, guard: !!opts.guard, speed: opts.speed ?? 0.5, map: opts.map, est: opts.est, suite: opts.suite, gate: est?.gate, accComp: suite?.accComp, kp: suite?.kp, oraclePose: opts.oraclePose ?? false, trueGravity: !!opts.trueGravity, hideGlass: !!opts.hideGlass, seed, timeScale: opts.timeScale ?? 1,
      diagSummary: ds.length ? {
        okPatchMae: avg((t) => t.diag.patchMae, ds.filter((t) => t.ok)), failPatchMae: avg((t) => t.diag.patchMae, ds.filter((t) => !t.ok)),
        okWorst: avg((t) => t.diag.worstMae, ds.filter((t) => t.ok)), failWorst: avg((t) => t.diag.worstMae, ds.filter((t) => !t.ok)),
        okVe: avg((t) => t.diag.veRms, ds.filter((t) => t.ok)), failVe: avg((t) => t.diag.veRms, ds.filter((t) => !t.ok)),
      } : undefined, sensors: r.controller.getSensorMode(),
      success: trials.filter((t) => t.ok).length, falls: trials.filter((t) => t.fallen).length, n,
      strikes: trials.reduce((a, t) => a + t.strikes, 0),
      meanFps: +(fps.reduce((a, b) => a + b, 0) / fps.length).toFixed(0),
      minRtf: Math.min(...trials.map((t) => t.rtf)),
      contended: trials.filter((t) => t.rtf < 0.9).length,
      trials,
    };
  }

  /** Flat-floor checks: forward, turning, standing, backward (true velocities, base frame). */
  async function flat({ terrain = 'sensor', manual = false, est = null } = {}) {
    const r = rt(), ctl = r.controller;
    // est (A/B): BaseVelocityEstimator fields, e.g. { flightAcc: 0 }
    if (est && ctl.sensors) Object.assign(ctl.sensors.estimator, est);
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


  /**
   * Estimator diagnosis on a descent (truth only to score): per control step the
   * velocity estimate and leg-odometry errors, stance weights, torque-estimated loads
   * and CoP, and the true slip of each foot's contact patch (heading frame).
   */
  async function estDiag({ dir = 'down', terrain = 'truth', seed = 3, n = 1, timeScale = 2, speed = 0.5, est = {}, suite = {} } = {}) {
    const r = rt(), ctl = r.controller, s = ctl.sensors, { mj, model: m, data: d } = r.handles;
    Object.assign(s.estimator, est);
    Object.assign(s, suite);
    const gAdr = mj.mj_name2id(m, mj.mjtObj.mjOBJ_SITE.value, 'imu_in_pelvis');
    const scene = r.scene.id, S = STAIRS[scene][dir], cx = STAIRS[scene].cx;
    const prevAuto = r.autopilot, prevFrame = r.onFrame, prevReset = r.autoResetAfter, prevTs = r.timeScale;
    r.onFrame = () => {}; r.autoResetAfter = 0; r.timeScale = timeScale; r.setTerrainMode(terrain);
    const ankles = ['left_ankle_roll_link', 'right_ankle_roll_link'].map((nm) => mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY.value, nm));
    const velAdr = m.sensor_adr[mj.mj_name2id(m, mj.mjtObj.mjOBJ_SENSOR.value, 'imu_lin_vel')];
    const rand = rng(seed);
    const runs = [];
    for (let k = 0; k < n; k++) {
      const x = cx + (rand() - 0.5) * 0.12, y = S.y + (rand() - 0.5) * 0.16, yaw = S.yaw + (rand() - 0.5) * 0.16;
      r.teleport(x, y, ctl.getSpawnHeightNear([x, y, S.floor + 0.5]), yaw);
      let go = false;
      const rows = [];
      let prevLoc = [null, null];
      r.autopilot = () => {
        const p = ctl.getBasePose();
        if (go) {
          const eYaw = wrap(S.yaw - p.yaw), sgn = Math.sin(S.yaw) > 0 ? 1 : -1, lat = -sgn * (cx - p.position[0]);
          ctl.setVelocityCommand(speed, Math.max(-0.2, Math.min(0.2, lat)), Math.max(-0.6, Math.min(0.6, 1.5 * eYaw + 1.2 * lat)));
        } else ctl.setVelocityCommand(0, 0, 0);
        // true contact centroid per foot (world) -> foot-local; slip from last step's material point
        const sum = [[0, 0, 0, 0], [0, 0, 0, 0]];
        const list = d.contact;
        try {
          for (let i = 0; i < d.ncon; i++) {
            const c = list.get(i);
            for (let f = 0; f < 2; f++) {
              if (m.geom_bodyid[c.geom1] === ankles[f] || m.geom_bodyid[c.geom2] === ankles[f]) {
                sum[f][0] += c.pos[0]; sum[f][1] += c.pos[1]; sum[f][2] += c.pos[2]; sum[f][3]++;
              }
            }
          }
        } finally { list.delete?.(); }
        const ch = Math.cos(p.yaw), sh = Math.sin(p.yaw);
        const row = { t: +ctl.getState().simTime.toFixed(3), y: +p.position[1].toFixed(3), go };
        const tv = d.sensordata.subarray(velAdr, velAdr + 3), ev = s.estimator.v, vl = s.estimator.vLeg;
        row.ve = +(ev[0] - tv[0]).toFixed(3); row.vle = +(vl[0] - tv[0]).toFixed(3); row.vtx = +tv[0].toFixed(3);
        row.vez = +(ev[2] - tv[2]).toFixed(3);
        { const R = d.site_xmat.subarray(gAdr * 9, gAdr * 9 + 9); row.gex = +(s.gravity[0] + R[6]).toFixed(4); }
        row.w = s.estimator.stance.map((v) => +v.toFixed(2));
        row.fz = s.loads.feet.map((f) => Math.round(f.fz));
        row.cop = s.loads.feet.map((f) => +f.cop[0].toFixed(3));
        row.slip = [0, 1].map((f) => {
          const b = ankles[f], xp = d.xpos.subarray(b * 3, b * 3 + 3), R = d.xmat.subarray(b * 9, b * 9 + 9);
          let out = null;
          if (prevLoc[f]) {
            const L = prevLoc[f].loc;
            const wx = xp[0] + R[0] * L[0] + R[1] * L[1] + R[2] * L[2], wy = xp[1] + R[3] * L[0] + R[4] * L[1] + R[5] * L[2];
            const dt = row.t - prevLoc[f].t;
            const vx = (wx - prevLoc[f].w[0]) / dt, vy = (wy - prevLoc[f].w[1]) / dt;
            out = +(ch * vx + sh * vy).toFixed(3); // forward slip (heading frame)
          }
          if (sum[f][3] > 0) {
            const c = [sum[f][0] / sum[f][3] - xp[0], sum[f][1] / sum[f][3] - xp[1], sum[f][2] / sum[f][3] - xp[2]];
            const loc = [R[0] * c[0] + R[3] * c[1] + R[6] * c[2], R[1] * c[0] + R[4] * c[1] + R[7] * c[2], R[2] * c[0] + R[5] * c[1] + R[8] * c[2]];
            prevLoc[f] = { loc, w: [sum[f][0] / sum[f][3], sum[f][1] / sum[f][3]], t: row.t };
          } else prevLoc[f] = null;
          return out;
        });
        row.nc = [sum[0][3], sum[1][3]];
        rows.push(row);
      };
      await simWait(1.5);
      go = true;
      const t0 = ctl.getState().simTime;
      while (!ctl.isFallen() && ctl.getState().simTime - t0 < 14) {
        const pz = ctl.getBasePose().position;
        if (Math.sin(S.yaw) * (pz[1] - S.goalY) > 0.3) break;
        await simWait(0.1);
      }
      go = false;
      runs.push({ fallen: ctl.isFallen(), rows: rows.filter((q) => q.go) });
    }
    r.autopilot = prevAuto; r.onFrame = prevFrame; r.autoResetAfter = prevReset; r.timeScale = prevTs; r.setTerrainMode('sensor');
    return runs;
  }

  /**
   * Contact diagnosis per physics step (truth only to score): true foot contact,
   * accelerometer specific force along the estimated "up", torque loads, per-foot
   * leg-odometry forward error and the estimate's forward error. Rows are arrays:
   * [t, c0, c1, fUp, fz0, fz1, ld0, ld1, le0, le1, ve, w0, w1, hold,
   *  slipAtEstCop0, slipAtTrueCentroid0, copEst0, copTrue0, (same for foot 1), veZ, leZ0, leZ1, veY, gravity error (deg)]
   */
  async function flightDiag({ dir = 'down', terrain = 'truth', seed = 3, n = 1, timeScale = 2, speed = 0.5, est = {}, suite = {}, trueGravity = false } = {}) {
    const r = rt(), ctl = r.controller, s = ctl.sensors, { mj, model: m, data: d } = r.handles;
    // trueGravity (diagnosis): the estimator gets the true gravity direction after each attitude update
    const origAtt = s.updateAttitude;
    if (trueGravity) s.updateAttitude = function (dt) { origAtt.call(this, dt); this.gravity.set(this.trueGravity()); };
    const prevEst = {}, prevSuite = {};
    for (const [k, v] of Object.entries(est)) { prevEst[k] = s.estimator[k]; s.estimator[k] = v; }
    for (const [k, v] of Object.entries(suite)) { prevSuite[k] = s[k]; s[k] = v; }
    const scene = r.scene.id, S = STAIRS[scene][dir], cx = STAIRS[scene].cx;
    const prevAuto = r.autopilot, prevFrame = r.onFrame, prevReset = r.autoResetAfter, prevTs = r.timeScale;
    r.onFrame = () => {}; r.autoResetAfter = 0; r.timeScale = timeScale; r.setTerrainMode(terrain);
    const ankles = ['left_ankle_roll_link', 'right_ankle_roll_link'].map((nm) => mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY.value, nm));
    const velAdr = m.sensor_adr[mj.mj_name2id(m, mj.mjtObj.mjOBJ_SENSOR.value, 'imu_lin_vel')];
    const rand = rng(seed);
    const runs = [];
    const origStep = s.step;
    let rows = null;
    const prevFoot = [null, null];
    const imuSite = mj.mj_name2id(m, mj.mjtObj.mjOBJ_SITE.value, 'imu_in_pelvis');
    const gravErrDeg = () => {
      const R = d.site_xmat.subarray(imuSite * 9, imuSite * 9 + 9), g = s.gravity;
      return (Math.acos(Math.min(1, -R[6] * g[0] - R[7] * g[1] - R[8] * g[2])) * 180) / Math.PI;
    };
    s.step = function (dt) {
      origStep.call(this, dt);
      if (!rows) return;
      const c = [0, 0];
      const cen = [[0, 0, 0, 0], [0, 0, 0, 0]];
      const list = d.contact;
      try {
        for (let i = 0; i < d.ncon; i++) {
          const cc = list.get(i);
          for (let f = 0; f < 2; f++) if (m.geom_bodyid[cc.geom1] === ankles[f] || m.geom_bodyid[cc.geom2] === ankles[f]) {
            c[f] = 1;
            for (let j = 0; j < 3; j++) cen[f][j] += cc.pos[j];
            cen[f][3]++;
          }
        }
      } finally { list.delete?.(); }
      // per foot: forward world velocity of the material point at the estimated CoP and at the
      // true contact centroid (foot-site frame), and both x positions on the sole
      const yaw = ctl.getBasePose().yaw, hx = Math.cos(yaw), hy = Math.sin(yaw);
      const ext = [];
      for (let f = 0; f < 2; f++) {
        const site = s.footSites[f], P = d.site_xpos.subarray(site * 3, site * 3 + 3), R = d.site_xmat.subarray(site * 9, site * 9 + 9);
        const world = (l, PP = P, RR = R) => [PP[0] + RR[0] * l[0] + RR[1] * l[1] + RR[2] * l[2], PP[1] + RR[3] * l[0] + RR[4] * l[1] + RR[5] * l[2]];
        const locE = s.loads.feet[f].cop;
        let locT = null;
        if (cen[f][3]) {
          const w = [cen[f][0] / cen[f][3] - P[0], cen[f][1] / cen[f][3] - P[1], cen[f][2] / cen[f][3] - P[2]];
          locT = [R[0] * w[0] + R[3] * w[1] + R[6] * w[2], R[1] * w[0] + R[4] * w[1] + R[7] * w[2], R[2] * w[0] + R[5] * w[1] + R[8] * w[2]];
        }
        const pv = prevFoot[f];
        const vel = (l) => { if (!pv || !l) return NaN; const a = world(l), b = world(l, pv.P, pv.R); return ((a[0] - b[0]) * hx + (a[1] - b[1]) * hy) / dt; };
        ext.push(+vel(locE).toFixed(3), +vel(locT).toFixed(3), +locE[0].toFixed(3), locT ? +locT[0].toFixed(3) : NaN);
        prevFoot[f] = { P: Float64Array.from(P), R: Float64Array.from(R) };
      }
      const g = s.gravity, a = s.accel;
      const fUp = -(a[0] * g[0] + a[1] * g[1] + a[2] * g[2]);
      const tv = d.sensordata.subarray(velAdr, velAdr + 3);
      const e = s.estimator, vf = e.vFootLast;
      const L = s.loads.feet;
      rows.push([+ctl.getState().simTime.toFixed(3), c[0], c[1], +fUp.toFixed(2), Math.round(L[0].fz), Math.round(L[1].fz), L[0].loaded ? 1 : 0, L[1].loaded ? 1 : 0,
        vf[0] ? +(vf[0][0] - tv[0]).toFixed(3) : 0, vf[1] ? +(vf[1][0] - tv[0]).toFixed(3) : 0, +(e.v[0] - tv[0]).toFixed(3),
        +(e.stance[0] ?? 0).toFixed(2), +(e.stance[1] ?? 0).toFixed(2), e.heldSteps, ...ext,
        +(e.v[2] - tv[2]).toFixed(3), vf[0] ? +(vf[0][2] - tv[2]).toFixed(3) : 0, vf[1] ? +(vf[1][2] - tv[2]).toFixed(3) : 0,
        +(e.v[1] - tv[1]).toFixed(3), +gravErrDeg().toFixed(2)]);
    };
    try {
      for (let k = 0; k < n; k++) {
        const x = cx + (rand() - 0.5) * 0.12, y = S.y + (rand() - 0.5) * 0.16, yaw = S.yaw + (rand() - 0.5) * 0.16;
        r.teleport(x, y, ctl.getSpawnHeightNear([x, y, S.floor + 0.5]), yaw);
        let go = false;
        r.autopilot = () => {
          const p = ctl.getBasePose();
          if (go) {
            const eYaw = wrap(S.yaw - p.yaw), sgn = Math.sin(S.yaw) > 0 ? 1 : -1, lat = -sgn * (cx - p.position[0]);
            ctl.setVelocityCommand(speed, Math.max(-0.2, Math.min(0.2, lat)), Math.max(-0.6, Math.min(0.6, 1.5 * eYaw + 1.2 * lat)));
          } else ctl.setVelocityCommand(0, 0, 0);
        };
        await simWait(1.5);
        go = true;
        rows = [];
        const t0 = ctl.getState().simTime;
        while (!ctl.isFallen() && ctl.getState().simTime - t0 < 16) {
          const pz = ctl.getBasePose().position;
          if (Math.sin(S.yaw) * (pz[1] - S.goalY) > 0.3) break;
          await simWait(0.1);
        }
        go = false;
        runs.push({ fallen: ctl.isFallen(), T: +(ctl.getState().simTime - t0).toFixed(1), rows });
        rows = null;
      }
    } finally {
      s.step = origStep;
      if (trueGravity) delete s.updateAttitude;
      Object.assign(s.estimator, prevEst); Object.assign(s, prevSuite);
      r.autopilot = prevAuto; r.onFrame = prevFrame; r.autoResetAfter = prevReset; r.timeScale = prevTs; r.setTerrainMode('sensor');
    }
    return runs;
  }

  window.__fpm = { stairs, flat, wall, wallAhead, estDiag, flightDiag, STAIRS };
})();
