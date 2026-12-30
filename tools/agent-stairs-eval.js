// Multi-floor trips driven through the Claude agent's tool executor, with no model and
// no API calls: a scripted "agent" makes the same tool calls a model's tool_use would
// (window.playground.agent.bridge.execute), and plans only from what those tools return.
// Load on the dev server (tools/nav-runner.mjs ... agent '<json>' does this), then:
//
//   await window.__agentStairs.run({ low: 'kitchen', high: 'master_bedroom', n: 5, timeScale: 2 })
//
// Each trial: the operator puts the robot down in `low` (as when starting a robot), the
// scripted agent goes to `high` on the other floor, then back to `low` (if the trip up
// fails, the operator puts it down in `high` for the trip down). One trip:
//   observe -> list_rooms -> route through doorways (BFS over list_rooms doorways, walk_to
//   approach points) to the room the stairs start in -> walk_to the stairs start ->
//   take_stairs -> observe -> list_rooms on the new floor -> route to the goal room's
//   open spot.
// The true state is read here only to score: ok = every tool step succeeded, the true
// position is inside the goal room on the goal floor, and the robot never fell.
(() => {
  const pg = () => window.playground;
  const rt = () => pg().runtime;
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const r2 = (v) => Math.round(v * 100) / 100;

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

  /** Operator puts the robot down at a room's waypoint (jittered) and waits for localization. */
  async function place(doc, regionId, rand, jitter) {
    const r = rt(), ctl = r.controller;
    const reg = doc.regions.find((q) => q.id === regionId);
    const fl = doc.floors.find((f) => f.id === reg.floor);
    const x = reg.waypoint.x + (rand() - 0.5) * 2 * jitter;
    const y = reg.waypoint.y + (rand() - 0.5) * 2 * jitter;
    const yaw = reg.waypoint.yaw + (rand() - 0.5) * 2 * 0.3;
    pg().navigation.reset();
    pg().agent.body.stop('cancelled', 'operator');
    r.teleport(x, y, ctl.getSpawnHeightNear([x, y, fl.z + 0.5]), yaw);
    const t0 = performance.now();
    while (performance.now() - t0 < 20000) {
      await sleep(200);
      const p = r.perception;
      if (p?.mode === 'localizing' && p.floor === reg.floor && p.saved) break;
    }
    await sleep(1500 / Math.max(1, r.timeScale));
  }

  /** The scripted agent's side of one trip. Everything it knows comes from tool results. */
  async function agentTrip(goalId, log, opts) {
    const bridge = pg().agent.bridge;
    const call = async (name, input = {}) => {
      if (opts.timedOut) throw new Error('eval timeout');
      const res = await bridge.execute({ name, input });
      const c = res.content ?? {};
      const brief = res.error
        ? `error ${res.error}`
        : name === 'list_rooms'
          ? `${c.floor}: ${c.rooms?.length} rooms, ${c.doorways?.length} doorways, stairs ${JSON.stringify(c.stairs?.map((s) => ({ to: s.to_floor, start: s.start, usable: s.usable, why_not: s.why_not, warning: s.warning })) ?? [])}`
          : name === 'observe'
            ? `${c.floor} / ${c.room?.id ?? '-'} at ${JSON.stringify(c.pose)} stairs:${c.robot?.can_take_stairs}`
            : `${c.outcome}${c.detail ? ` (${c.detail})` : ''}${c.pose ? ` @${c.pose.x},${c.pose.y}` : ''}`;
      log.push(`${name}${Object.keys(input).length ? ' ' + JSON.stringify(input) : ''} -> ${brief}`);
      return res;
    };
    let roomsNow = null; // the last list_rooms of this floor
    const walkTo = async (pt) => {
      // walk_to accepts at most 8 m: split long legs
      for (let k = 0; k < 3; k++) {
        const o = (await call('observe')).content;
        const d = Math.hypot(pt[0] - o.pose.x, pt[1] - o.pose.y);
        const tgt = d > 7.5 ? [o.pose.x + ((pt[0] - o.pose.x) * 7) / d, o.pose.y + ((pt[1] - o.pose.y) * 7) / d] : pt;
        let r = await call('walk_to', { x: r2(tgt[0]), y: r2(tgt[1]) });
        if (!r.ok && (r.content?.outcome === 'blocked' || r.content?.outcome === 'stuck')) {
          // the simple recovery a model would try: back up a little, step to the open
          // middle of the room it is in (furniture is often on the straight line), go again
          await call('walk', { distance_m: -0.3 });
          const here = (await call('observe')).content;
          const room = roomsNow?.rooms.find((q) => q.id === here.room?.id);
          if (room && Math.hypot(room.open_spot[0] - here.pose.x, room.open_spot[1] - here.pose.y) > 0.4) await call('walk_to', { x: room.open_spot[0], y: room.open_spot[1] });
          r = await call('walk_to', { x: r2(tgt[0]), y: r2(tgt[1]) });
        }
        if (!r.ok) return r;
        if (tgt === pt) return r;
      }
      return { ok: false, content: { outcome: 'too_far' } };
    };
    /** Route through doorways from the current room to `roomId`, ending at `target`. */
    const go = async (rooms, roomId, target) => {
      roomsNow = rooms;
      const obs = (await call('observe')).content;
      if (!obs.localized) return { ok: false, why: 'not localized' };
      let here = obs.room?.id;
      if (!here) {
        // unlabelled area: the nearest room's open spot
        let bd = Infinity;
        for (const r of rooms.rooms) {
          const d = Math.hypot(r.open_spot[0] - obs.pose.x, r.open_spot[1] - obs.pose.y);
          if (d < bd) (bd = d), (here = r.id);
        }
      }
      // BFS over doorways that fit the robot
      const prev = new Map([[here, null]]);
      const q = [here];
      while (q.length) {
        const cur = q.shift();
        if (cur === roomId) break;
        for (const d of rooms.doorways) {
          if (!d.fits_robot || !d.between.includes(cur)) continue;
          const nxt = d.between[0] === cur ? d.between[1] : d.between[0];
          if (prev.has(nxt)) continue;
          prev.set(nxt, { from: cur, d });
          q.push(nxt);
        }
      }
      if (!prev.has(roomId)) return { ok: false, why: `no doorway route ${here} -> ${roomId}` };
      const hops = [];
      for (let r = roomId; prev.get(r); r = prev.get(r).from) hops.unshift(prev.get(r));
      for (const h of hops) {
        const to = h.d.between[0] === h.from ? h.d.between[1] : h.d.between[0];
        for (const pt of [h.d.approach[h.from], h.d.approach[to]]) {
          const r = await walkTo(pt);
          // a doorway point that lies on a stair flight (rooms segmented from the map can reach
          // onto it): skip it and go on to the next point, as a model would after the refusal
          if (!r.ok && r.content?.outcome === 'stairs_in_the_way') continue;
          if (!r.ok) return { ok: false, why: `walk_to ${pt} ${r.content?.outcome}` };
        }
      }
      const r = await walkTo(target);
      if (!r.ok) {
        // the open spot can sit behind low furniture the map misses (a bench at the foot of
        // a bed): standing in the goal room is arriving, as a model would judge from observe
        const o = (await call('observe')).content;
        if (o.room?.id === roomId && roomId === goalId) return { ok: true, note: `in the room; open spot not reached (${r.content?.outcome})` };
        return { ok: false, why: `walk_to target ${r.content?.outcome}` };
      }
      return { ok: true };
    };

    const out = { stairs: null, outcome: '' };
    const rooms = (await call('list_rooms')).content;
    const goalFloor = rooms.other_floors?.find((f) => f.rooms.some((r) => r.id === goalId));
    if (!goalFloor) {
      // on this floor already
      const g = rooms.rooms.find((r) => r.id === goalId);
      const res = await go(rooms, goalId, g.open_spot);
      out.outcome = res.ok ? 'arrived' : res.why;
      if (res.note) out.note = res.note;
      return out;
    }
    const st = rooms.stairs?.find((s) => s.to_floor === goalFloor.floor);
    if (!st) return { ...out, outcome: 'no stairs listed' };
    if (!st.usable) {
      // a model would report this; the eval still tries take_stairs once to check the refusal
      const t = await call('take_stairs', { floor: goalFloor.floor });
      return { ...out, stairs: t.content?.outcome, outcome: `stairs not usable: ${st.why_not}` };
    }
    const toStairs = await go(rooms, st.start.room, [st.start.x, st.start.y]);
    if (!toStairs.ok) return { ...out, outcome: `to the stairs: ${toStairs.why}` };
    opts.onStairs?.();
    const t = await call('take_stairs', { floor: goalFloor.floor });
    out.stairs = t.content?.outcome;
    if (!t.ok) return { ...out, outcome: `take_stairs ${t.content?.outcome}` };
    const rooms2 = (await call('list_rooms')).content;
    const g = rooms2.rooms?.find((r) => r.id === goalId);
    if (!g) return { ...out, outcome: 'goal not on the new floor list' };
    const res = await go(rooms2, goalId, g.open_spot);
    out.outcome = res.ok ? 'arrived' : res.why;
    if (res.note) out.note = res.note;
    return out;
  }

  /** One scored trip. */
  async function trip(doc, goalId, opts, shotState) {
    const r = rt(), ctl = r.controller;
    const goal = doc.regions.find((q) => q.id === goalId);
    let sim = 0, falls = 0, wasFallen = false, maxTilt = 0;
    const prevAuto = r.autopilot;
    r.autopilot = (t, dt) => {
      sim += dt;
      prevAuto?.(t, dt);
    };
    const log = [];
    let done = false;
    const watch = (async () => {
      while (!done) {
        await sleep(100);
        const f = ctl.isFallen();
        if (f && !wasFallen) falls++;
        wasFallen = f;
        const trav = pg().agent.body.active?.motion?.trav;
        if (trav && opts.shots && !shotState.done && trav.phase === 'flight' && window.__navShotSave) {
          const last = trav.trace[trav.trace.length - 1];
          trav.traceEnabled = true;
          if (last && last.dz > 1.2) {
            shotState.done = true;
            await window.__navShotSave(`agent-stairs-${opts.tag ?? 'run'}`);
          }
        }
        if (sim > opts.limit && !opts.timedOut) {
          opts.timedOut = true;
          pg().agent.body.stop('timeout', 'eval timeout');
          log.push('eval timeout');
        }
      }
    })();
    const wall0 = performance.now();
    let res;
    opts = { ...opts, timedOut: false };
    try {
      res = await agentTrip(goalId, log, opts);
    } catch (e) {
      res = { outcome: opts.timedOut ? 'timeout' : `error ${e.message}`, stairs: null };
    } finally {
      done = true;
      await watch;
      r.autopilot = prevAuto;
    }
    const t = ctl.sensors.trueImuPose();
    const trueFloor = floorAt(doc, t.z - 0.2).id;
    const est = r.perception?.pose();
    const inRoom = trueFloor === goal.floor && inPoly(t.x, t.y, goal.polygon);
    return {
      goal: goalId,
      floor: goal.floor,
      ok: res.outcome === 'arrived' && inRoom && falls === 0,
      outcome: res.outcome,
      stairs: res.stairs,
      ...(res.note ? { note: res.note } : {}),
      inRoom,
      trueFloor,
      falls,
      locErr: est ? r2(Math.hypot(est.x - t.x, est.y - t.y)) : null,
      simSec: +sim.toFixed(1),
      wallSec: +((performance.now() - wall0) / 1000).toFixed(1),
      calls: log.length,
      log: opts.fullLog ? log : log.slice(-8),
    };
  }

  async function run({ low, high, n = 5, seed = 7, limit = 240, jitter = 0.15, first = 'low', timeScale = 2, shots = false, tag, fullLog = false } = {}) {
    const r = rt();
    const q = new URLSearchParams(location.search);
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
        const go = await trip(doc, b, { limit, shots, tag, fullLog }, shotState);
        if (!go.ok) await place(doc, b, rand, jitter);
        else await sleep(1000 / timeScale);
        const back = await trip(doc, a, { limit, shots, tag, fullLog }, shotState);
        trials.push({ i, go, back });
        console.log(`[agent-stairs] ${i}: ${b} ${go.ok ? 'OK' : go.outcome} | ${a} ${back.ok ? 'OK' : back.outcome}`);
      }
    } finally {
      r.timeScale = 1;
    }
    const top = doc.floors.reduce((m, f) => (f.z > m.z ? f : m)).id;
    const all = trials.flatMap((t) => [t.go, t.back]);
    const summary = {};
    for (const d of ['up', 'down']) {
      const ts = all.filter((t) => (t.floor === top) === (d === 'up'));
      summary[d] = {
        n: ts.length,
        ok: ts.filter((t) => t.ok).length,
        fell: ts.filter((t) => t.falls > 0 || t.stairs === 'fell').length,
        refused: ts.filter((t) => t.stairs === 'refused').length,
        lost: ts.filter((t) => t.stairs === 'lost_localization').length,
        otherFail: ts.filter((t) => !t.ok && !(t.falls > 0) && !['fell', 'refused', 'lost_localization'].includes(t.stairs)).length,
        meanSimSec: +(ts.filter((t) => t.ok).reduce((s, t) => s + t.simSec, 0) / Math.max(1, ts.filter((t) => t.ok).length)).toFixed(1),
      };
    }
    return { robot: q.get('robot'), scene: q.get('scene'), policy: q.get('policy') ?? 'default', low, high, seed, summary, trials };
  }

  window.__agentStairs = { run, place, trip };
})();
