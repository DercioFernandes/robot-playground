// End-to-end multi-floor Classical-navigation evaluation. Load on the dev server
// (tools/nav-runner.mjs does this), then:
//
//   await window.__stairsNav.run({ low: 'kitchen', high: 'master_bedroom', n: 10, timeScale: 1 })
//
// Each trial: the operator puts the robot down in `low` (an operator pose, as when
// starting a robot), it is sent to `high` on the other floor with the real service
// (window.playground.navigation.goToRegion), then back to `low`. If the trip up fails,
// the operator puts it down in `high` for the trip down. Set `first: 'high'` to start
// upstairs.
//
// The navigator and the stair traversal use only the robot's map, scans, IMU /
// odometry and particle-filter pose. The true state is read here only to score:
// success = navigation says "arrived" AND the true position is inside the goal room
// on the goal floor AND the robot never fell, within `limit` sim seconds per trip.
(() => {
  const pg = () => window.playground;
  const rt = () => pg().runtime;
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

  function rng(seed) {
    let s = seed >>> 0 || 1;
    return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
  }

  function inPoly(x, y, poly) {
    let inside = false;
    for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
      const [xi, yi] = poly[i], [xj, yj] = poly[j];
      if (yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside;
    }
    return inside;
  }

  function floorAt(doc, z) {
    let best = doc.floors[0];
    for (const f of doc.floors) if (z >= f.z - 0.1 && f.z >= best.z) best = f;
    return best;
  }

  /** Operator puts the robot down at a room's waypoint (jittered) and waits for localization on that floor. */
  async function place(doc, regionId, rand, jitter) {
    const r = rt(), ctl = r.controller;
    const reg = doc.regions.find((q) => q.id === regionId);
    const fl = doc.floors.find((f) => f.id === reg.floor);
    const x = reg.waypoint.x + (rand() - 0.5) * 2 * jitter;
    const y = reg.waypoint.y + (rand() - 0.5) * 2 * jitter;
    const yaw = reg.waypoint.yaw + (rand() - 0.5) * 2 * 0.3;
    pg().navigation.reset();
    r.teleport(x, y, ctl.getSpawnHeightNear([x, y, fl.z + 0.5]), yaw);
    const t0 = performance.now();
    while (performance.now() - t0 < 20000) {
      await sleep(200);
      const p = r.perception;
      if (p?.mode === 'localizing' && p.floor === reg.floor && p.saved) break;
    }
    await sleep(1500 / Math.max(1, r.timeScale));
  }

  /** One trip to `goalId`; scores it against the true state. */
  async function trip(doc, goalId, opts, shotState) {
    const r = rt(), ctl = r.controller, nav = pg().navigation;
    const goal = doc.regions.find((q) => q.id === goalId);
    let sim = 0;
    const prevAuto = r.autopilot;
    r.autopilot = (t, dt) => {
      sim += dt;
      prevAuto?.(t, dt);
    };
    const wall0 = performance.now();
    const s0 = nav.goToRegion(goalId);
    const out = {
      goal: goalId, floor: goal.floor, start: s0.state, falls: 0, ok: false, result: '', message: '', simSec: 0,
      stairs: null, maxLocErr: 0, rtf: [], events: [],
    };
    let wasFallen = false, stairSeen = null, flight = { n: 0, sumAbs: 0, maxAbs: 0, estErrMax: 0, dzEnd: 0 };
    let lastRtf = performance.now();
    try {
      while (nav.active) {
        await sleep(100);
        const f = ctl.isFallen();
        if (f && !wasFallen) out.falls++;
        wasFallen = f;
        const st = nav.stair;
        if (st && st !== stairSeen) {
          stairSeen = st;
          st.traceEnabled = true;
          out.stairs = { dir: st.plan.dir, phases: [] };
        }
        const t = ctl.sensors.trueImuPose();
        if (st && st.phase === 'align' && opts.trace) {
          const last = st.trace[st.trace.length - 1];
          if (last) (out.alignTrace ??= []).push([+last.t.toFixed(1), +last.a.toFixed(3), +last.l.toFixed(3), +(r.perception?.pose()?.theta ?? 0).toFixed(3), last.cmd.map((v) => +v.toFixed(2))]);
        }
        if (st && (st.phase === 'flight' || st.phase === 'arrive')) {
          // true lateral offset from the flight's centre line vs. the robot's belief
          const e = st.plan.entry;
          const nx = -Math.sin(e.yaw), ny = Math.cos(e.yaw);
          const lTrue = (t.x - e.x) * nx + (t.y - e.y) * ny;
          const last = st.trace[st.trace.length - 1];
          flight.n++;
          flight.sumAbs += Math.abs(lTrue);
          flight.maxAbs = Math.max(flight.maxAbs, Math.abs(lTrue));
          if (last) flight.estErrMax = Math.max(flight.estErrMax, Math.abs(last.l - lTrue));
          if (opts.trace && last) {
            const ux = Math.cos(e.yaw), uy = Math.sin(e.yaw);
            const aTrue = (t.x - e.x) * ux + (t.y - e.y) * uy;
            const o = ctl.sensors.odom;
            out.trace ??= [];
            out.trace.push([+last.t.toFixed(1), last.phase[0], +last.a.toFixed(2), +aTrue.toFixed(2), +last.l.toFixed(3), +lTrue.toFixed(3), last.lScan === null ? null : +last.lScan.toFixed(3), +last.dz.toFixed(2), +o.z.toFixed(2), +t.z.toFixed(2)]);
          }
          if (opts.shots && !shotState.done && st.phase === 'flight' && last && last.dz > 1.3 && window.__navShotSave) {
            shotState.done = true;
            await window.__navShotSave(`midflight-${opts.tag ?? 'run'}`);
          }
        } else if (!st) {
          const est = r.perception?.pose();
          if (est) out.maxLocErr = Math.max(out.maxLocErr, Math.hypot(est.x - t.x, est.y - t.y));
        }
        if (stairSeen && out.stairs && out.stairs.phases[out.stairs.phases.length - 1] !== stairSeen.phase) out.stairs.phases.push(stairSeen.phase);
        if (performance.now() - lastRtf > 2000) {
          lastRtf = performance.now();
          out.rtf.push(+(r.telemetry.realtimeFactor / Math.max(1, r.timeScale)).toFixed(2));
        }
        if (sim > opts.limit) {
          nav.cancel('eval timeout');
          out.result = 'timeout';
          break;
        }
      }
    } finally {
      r.autopilot = prevAuto;
    }
    const s = nav.getStatus();
    const t = ctl.sensors.trueImuPose();
    const trueFloor = floorAt(doc, t.z - 0.2).id;
    out.result ||= s.state;
    out.message = s.message ?? '';
    out.simSec = +sim.toFixed(1);
    out.wallSec = +((performance.now() - wall0) / 1000).toFixed(1);
    out.inRoom = trueFloor === goal.floor && inPoly(t.x, t.y, goal.polygon);
    out.trueFloor = trueFloor;
    out.ok = s.state === 'arrived' && out.inRoom && out.falls === 0;
    out.maxLocErr = +out.maxLocErr.toFixed(2);
    if (out.stairs) {
      out.stairs.events = stairSeen.events.slice(-12);
      out.stairs.lateralTrue = { mean: +(flight.sumAbs / Math.max(1, flight.n)).toFixed(3), max: +flight.maxAbs.toFixed(3) };
      out.stairs.lateralEstErrMax = +flight.estErrMax.toFixed(3);
    }
    out.events = nav.events.slice(-14);
    out.rtfMean = out.rtf.length ? +(out.rtf.reduce((a, b) => a + b, 0) / out.rtf.length).toFixed(2) : null;
    delete out.rtf;
    return out;
  }

  async function run({ low, high, n = 5, seed = 7, limit = 150, jitter = 0.15, first = 'low', timeScale = 1, shots = false, tag, trace = false, est, skill } = {}) {
    const r = rt();
    const q = new URLSearchParams(location.search);
    // dev experiments only: override velocity-estimator fields (private at compile time)
    if (est) Object.assign(r.controller.sensors.estimator, est);
    // dev experiments only: override the policy's stair skill (speeds) for this page
    if (skill) {
      const cat = await import('/src/config/catalog.ts');
      Object.assign(cat.ROBOTS[q.get('robot')].policy.stairs, skill);
    }
    const doc = pg().regions();
    if (!doc) throw new Error('no regions');
    r.timeScale = timeScale;
    const rand = rng(seed);
    const trials = [];
    const shotState = { done: false };
    try {
      for (let i = 0; i < n; i++) {
        const [a, b] = first === 'low' ? [low, high] : [high, low];
        await place(doc, a, rand, jitter);
        const go = await trip(doc, b, { limit, shots, tag, trace }, shotState);
        if (!go.ok) await place(doc, b, rand, jitter);
        else await sleep(1000 / timeScale);
        const back = await trip(doc, a, { limit, shots, tag, trace }, shotState);
        trials.push({ i, go, back });
        console.log(`[stairs-nav] ${i}: ${b} ${go.ok ? 'OK' : go.result + ' ' + go.message} | ${a} ${back.ok ? 'OK' : back.result + ' ' + back.message}`);
      }
    } finally {
      r.timeScale = 1;
    }
    const dirOf = (t) => t.stairs?.dir ?? (t.floor === doc.floors[doc.floors.length - 1].id ? 'up' : 'down');
    const all = trials.flatMap((t) => [t.go, t.back]);
    const summary = {};
    for (const d of ['up', 'down']) {
      const ts = all.filter((t) => dirOf(t) === d);
      summary[d] = {
        n: ts.length,
        ok: ts.filter((t) => t.ok).length,
        falls: ts.filter((t) => t.falls > 0).length,
        timeouts: ts.filter((t) => t.result === 'timeout').length,
        failed: ts.filter((t) => !t.ok && t.falls === 0 && t.result !== 'timeout').length,
        meanSimSec: +(ts.filter((t) => t.ok).reduce((a, t) => a + t.simSec, 0) / Math.max(1, ts.filter((t) => t.ok).length)).toFixed(1),
      };
    }
    return { robot: q.get('robot'), scene: q.get('scene'), policy: q.get('policy') ?? 'default', low, high, seed, summary, trials };
  }

  window.__stairsNav = { run, place, trip };
})();
