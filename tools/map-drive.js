// Mapping drive: the "operator" walks the robot through every room while the robot's
// own SLAM builds the map, then saves it. Load on the dev server after nav-eval.js:
//   await window.__mapDrive.run({ floor: 'f1' })        // starts in the background
//   window.__mapDrive.status                              // poll progress
//   await window.__mapDrive.save()                        // writes public/sim/scenes/<scene>/maps/
//
// The operator steers with the simulator's true pose and geometry, standing in for a
// person with a joystick who can see the room. That information drives the joystick
// only. The map comes from SLAM, which uses the robot's sensors only.
(() => {
  const rt = () => window.playground.runtime;
  const wrap = (a) => Math.atan2(Math.sin(a), Math.cos(a));

  /** Obstacle grid from scene boxes/cylinders overlapping the walking band of a floor. */
  function truthGrid(floorZ, { res = 0.05, size = 52, cx = 0, cy = 0 } = {}) {
    const r = rt();
    const m = r.model, d = r.data;
    const n = Math.ceil(size / res);
    const ox = cx - (n * res) / 2, oy = cy - (n * res) / 2;
    const occ = new Uint8Array(n * n);
    const lo = floorZ + 0.08, hi = floorZ + 1.6;
    for (let i = 0; i < m.ngeom; i++) {
      if (m.geom_group[i] > 1) continue;
      const t = m.geom_type[i];
      if (t !== 6 && t !== 5) continue;
      const p = d.geom_xpos.subarray(i * 3, i * 3 + 3);
      const R = d.geom_xmat.subarray(i * 9, i * 9 + 9);
      const s = m.geom_size.subarray(i * 3, i * 3 + 3);
      let hz, rx, ry;
      if (t === 6) {
        hz = Math.abs(R[6]) * s[0] + Math.abs(R[7]) * s[1] + Math.abs(R[8]) * s[2];
        rx = Math.abs(R[0]) * s[0] + Math.abs(R[1]) * s[1] + Math.abs(R[2]) * s[2];
        ry = Math.abs(R[3]) * s[0] + Math.abs(R[4]) * s[1] + Math.abs(R[5]) * s[2];
      } else {
        hz = s[1]; rx = ry = s[0];
      }
      if (p[2] + hz < lo || p[2] - hz > hi) continue;
      const x0 = Math.max(0, Math.floor((p[0] - rx - ox) / res)), x1 = Math.min(n - 1, Math.floor((p[0] + rx - ox) / res));
      const y0 = Math.max(0, Math.floor((p[1] - ry - oy) / res)), y1 = Math.min(n - 1, Math.floor((p[1] + ry - oy) / res));
      for (let y = y0; y <= y1; y++)
        for (let x = x0; x <= x1; x++) {
          const wx = ox + (x + 0.5) * res - p[0], wy = oy + (y + 0.5) * res - p[1];
          if (t === 6) {
            // box local axes = columns of R
            const lx = R[0] * wx + R[3] * wy, ly = R[1] * wx + R[4] * wy;
            if (Math.abs(lx) <= s[0] + res / 2 && Math.abs(ly) <= s[1] + res / 2) occ[y * n + x] = 1;
          } else if (wx * wx + wy * wy <= (s[0] + res / 2) ** 2) occ[y * n + x] = 1;
        }
    }
    return { occ, n, res, ox, oy };
  }

  /** Distance (m) of every cell to the nearest obstacle (BFS, 8-neighbour approx). */
  function clearance(g) {
    const { occ, n, res } = g;
    const dist = new Float32Array(n * n).fill(1e9);
    const q = new Int32Array(n * n);
    let h = 0, t = 0;
    for (let i = 0; i < n * n; i++) if (occ[i]) { dist[i] = 0; q[t++] = i; }
    while (h < t) {
      const i = q[h++];
      const x = i % n, y = (i / n) | 0;
      for (const [dx, dy, c] of [[1, 0, 1], [-1, 0, 1], [0, 1, 1], [0, -1, 1], [1, 1, 1.414], [1, -1, 1.414], [-1, 1, 1.414], [-1, -1, 1.414]]) {
        const X = x + dx, Y = y + dy;
        if (X < 0 || Y < 0 || X >= n || Y >= n) continue;
        const j = Y * n + X;
        const nd = dist[i] + c * res;
        if (nd < dist[j] - 1e-6) { dist[j] = nd; q[t++] = j; if (t >= q.length) t = q.length - 1; }
      }
    }
    return dist;
  }

  /** A* on cells with clearance >= radius; cost grows near walls (prefers the middle of doors). */
  function astar(g, dist, radius, from, to) {
    const { n, res, ox, oy } = g;
    const cell = ([x, y]) => [Math.floor((x - ox) / res), Math.floor((y - oy) / res)];
    const free = (i) => dist[i] >= radius;
    const snap = ([cx, cy]) => {
      for (let rr = 0; rr < 30; rr++)
        for (let dy = -rr; dy <= rr; dy++)
          for (let dx = -rr; dx <= rr; dx++) {
            const x = cx + dx, y = cy + dy;
            if (x >= 0 && y >= 0 && x < n && y < n && free(y * n + x)) return y * n + x;
          }
      return -1;
    };
    const s = snap(cell(from)), e = snap(cell(to));
    if (s < 0 || e < 0) return null;
    const gs = new Float32Array(n * n).fill(Infinity);
    const came = new Int32Array(n * n).fill(-1);
    const closed = new Uint8Array(n * n);
    const ex = e % n, ey = (e / n) | 0;
    const heap = [[0, s]];
    gs[s] = 0;
    const push = (f, i) => { heap.push([f, i]); let k = heap.length - 1; while (k) { const p = (k - 1) >> 1; if (heap[p][0] <= heap[k][0]) break; [heap[p], heap[k]] = [heap[k], heap[p]]; k = p; } };
    const pop = () => { const top = heap[0]; const last = heap.pop(); if (heap.length) { heap[0] = last; let k = 0; for (;;) { const l = 2 * k + 1, r = l + 1; let m = k; if (l < heap.length && heap[l][0] < heap[m][0]) m = l; if (r < heap.length && heap[r][0] < heap[m][0]) m = r; if (m === k) break; [heap[m], heap[k]] = [heap[k], heap[m]]; k = m; } } return top; };
    let iters = 0;
    while (heap.length && iters++ < 2e6) {
      const [, i] = pop();
      if (closed[i]) continue;
      closed[i] = 1;
      if (i === e) break;
      const x = i % n, y = (i / n) | 0;
      for (const [dx, dy, c] of [[1, 0, 1], [-1, 0, 1], [0, 1, 1], [0, -1, 1], [1, 1, 1.414], [1, -1, 1.414], [-1, 1, 1.414], [-1, -1, 1.414]]) {
        const X = x + dx, Y = y + dy;
        if (X < 0 || Y < 0 || X >= n || Y >= n) continue;
        const j = Y * n + X;
        if (closed[j] || !free(j)) continue;
        const wall = Math.max(0, 0.9 - dist[j]) * 6; // keep away from walls
        const ng = gs[i] + c * (1 + wall);
        if (ng < gs[j]) { gs[j] = ng; came[j] = i; push(ng + Math.hypot(X - ex, Y - ey), j); }
      }
    }
    if (came[e] < 0 && e !== s) return null;
    const path = [];
    for (let i = e; i >= 0; i = came[i]) path.push([ox + ((i % n) + 0.5) * res, oy + (((i / n) | 0) + 0.5) * res]);
    path.reverse();
    // thin to every ~0.25 m
    return path.filter((_, k) => k % 5 === 0 || k === path.length - 1);
  }

  const status = { state: 'idle', target: '', done: 0, total: 0, skipped: [], simTime: 0, log: [] };

  /**
   * Visit every region of `floor` (nearest first). The robot must already be on that
   * floor (use the floor teleport for the upper floor = carrying it upstairs).
   */
  async function run({ floor = 'f1', speed = 0.5, timeScale = 3, radius, include, startMapping = true, size = 52 } = {}) {
    const r = rt();
    const ctl = r.controller;
    const doc = await (await fetch(`/sim/scenes/${r.scene.id ?? new URLSearchParams(location.search).get('scene')}/regions.json`)).json();
    const fl = doc.floors.find((f) => f.id === floor);
    const robotId = new URLSearchParams(location.search).get('robot') ?? 'g1';
    radius ??= robotId === 'go2' ? 0.32 : 0.3;
    const g = truthGrid(fl.z, { size });
    const dist = clearance(g);
    let regions = doc.regions.filter((q) => q.floor === floor && (!include || include.includes(q.id)));
    if (startMapping) r.perception.startMapping(size);
    Object.assign(status, { state: 'running', done: 0, total: regions.length, skipped: [], log: [] });
    r.timeScale = timeScale;
    const prev = r.onFrame;
    const t0 = performance.now();
    const tr = window.__nav?.trail;
    if (tr) { tr.truth = []; tr.est = []; tr.odom = []; }
    const errs = [];
    const sampler = setInterval(() => {
      const t = ctl.sensors.trueImuPose(), e = r.perception.pose(), o = ctl.sensors.odom;
      if (!e) return;
      errs.push(Math.hypot(e.x - t.x, e.y - t.y));
      if (tr) { tr.truth.push([t.x, t.y]); tr.est.push([e.x, e.y]); tr.odom.push([o.x, o.y]); }
      status.slamErr = { now: +errs[errs.length - 1].toFixed(3), max: +Math.max(...errs).toFixed(3), mean: +(errs.reduce((a, b) => a + b, 0) / errs.length).toFixed(3) };
      status.odomErr = +ctl.sensors.odomError().xy.toFixed(3);
      status.distance = +ctl.sensors.odomDistance.toFixed(1);
    }, 250);
    const pose = () => { const p = ctl.getBasePose(); return [p.position[0], p.position[1], p.yaw]; };
    try {
      while (regions.length && status.state === 'running') {
        const [x, y] = pose();
        regions.sort((a, b) => (a._deferred ? 1 : 0) - (b._deferred ? 1 : 0) || Math.hypot(a.waypoint.x - x, a.waypoint.y - y) - Math.hypot(b.waypoint.x - x, b.waypoint.y - y));
        const reg = regions.shift();
        status.target = reg.id;
        // tighter margins only to get out of a narrow room (laundry, powder room) the walk squeezed into
        let path = null;
        for (const rr of [radius, radius - 0.06, radius - 0.12, radius - 0.17]) {
          path = astar(g, dist, rr, [x, y], [reg.waypoint.x, reg.waypoint.y]);
          if (path) break;
        }
        if (!path) {
          // try again later from somewhere else (once)
          if (!reg._deferred) { reg._deferred = true; regions.push(reg); continue; }
          status.skipped.push(reg.id + ' (no path)');
          continue;
        }
        let ok = await follow(path, speed);
        for (let attempt = 0; !ok && attempt < 2; attempt++) {
          // recovery: back off, re-plan from where we are with a tighter margin
          await timed(2.5, -0.3, 0, 0);
          const [x2, y2] = pose();
          const p2 = astar(g, dist, radius - 0.04 * (attempt + 1), [x2, y2], [reg.waypoint.x, reg.waypoint.y]);
          if (p2) ok = await follow(p2, speed * 0.7);
        }
        status.done++;
        status.log.push(`${reg.id}: ${ok ? 'reached' : 'gave up'}`);
        if (!ok) status.skipped.push(reg.id + ' (stuck)');
        // look around: one slow turn in place so the room is fully seen
        await spin(2 * Math.PI, 0.6);
      }
      status.state = 'done';
    } catch (e) {
      status.state = 'error: ' + e.message;
    } finally {
      clearInterval(sampler);
      ctl.setVelocityCommand(0, 0, 0);
      r.onFrame = prev;
      r.timeScale = 1;
      status.wallSec = Math.round((performance.now() - t0) / 1000);
    }
    return status;

    function follow(path, vmax) {
      return new Promise((resolve) => {
        let k = 0, tNoProgress = 0, best = Infinity;
        r.onFrame = (dt) => {
          const simDt = dt * r.timeScale;
          const [x, y, yaw] = pose();
          const end = path[path.length - 1];
          const dEnd = Math.hypot(end[0] - x, end[1] - y);
          if (dEnd < 0.3) { ctl.setVelocityCommand(0, 0, 0); return resolve(true); }
          while (k < path.length - 1 && Math.hypot(path[k][0] - x, path[k][1] - y) < 0.55) k++;
          const [tx, ty] = path[k];
          const e = wrap(Math.atan2(ty - y, tx - x) - yaw);
          const wz = Math.max(-0.8, Math.min(0.8, 1.8 * e));
          const vx = Math.abs(e) > 0.7 ? 0 : vmax * Math.cos(e) ** 2 * Math.min(1, dEnd / 0.6 + 0.3);
          ctl.setVelocityCommand(vx, 0, wz);
          if (dEnd < best - 0.05) { best = dEnd; tNoProgress = 0; } else tNoProgress += simDt;
          if (tNoProgress > 12) { ctl.setVelocityCommand(0, 0, 0); resolve(false); }
        };
      });
    }
    function timed(t, vx, vy, wz) {
      return new Promise((resolve) => {
        let el = 0;
        r.onFrame = (dt) => {
          el += dt * r.timeScale;
          ctl.setVelocityCommand(vx, vy, wz);
          if (el > t) { ctl.setVelocityCommand(0, 0, 0); resolve(); }
        };
      });
    }
    function spin(angle, w) {
      return new Promise((resolve) => {
        let t = 0;
        r.onFrame = (dt) => {
          t += dt * r.timeScale;
          ctl.setVelocityCommand(0, 0, w);
          if (t > angle / w) { ctl.setVelocityCommand(0, 0, 0); resolve(); }
        };
      });
    }
  }

  function stop() { status.state = 'stopped'; }

  /** Save the robot's SLAM map via the dev server (dev only). */
  async function save({ floor = 'f1', z = 0 } = {}) {
    const r = rt();
    const slam = r.perception.slam;
    const img = slam.grid.toImage(10);
    const cv = document.createElement('canvas');
    cv.width = img.width; cv.height = img.height;
    cv.getContext('2d').putImageData(new ImageData(img.pixels, img.width, img.height), 0, 0);
    const png = cv.toDataURL('image/png').split(',')[1];
    const q = new URLSearchParams(location.search);
    const scene = q.get('scene'), robot = q.get('robot');
    const name = `${robot}-${floor}`;
    const meta = {
      format: 'robot-playground/map@1', resolution: slam.grid.res, origin: img.origin, width: img.width, height: img.height,
      scene, robot, floor, z, image: `${name}.png`,
      source: `Built by the ${robot}'s LiDAR SLAM (scan matching, no ground truth) during an operator-driven mapping walk. ${slam.stats.scans} sweeps, ${slam.stats.matched} matched.`,
    };
    const res = await fetch('/__save-map', { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ scene, name, png, meta }) });
    return { ok: res.ok, text: await res.text(), size: [img.width, img.height] };
  }

  window.__mapDrive = { run, stop, save, status, truthGrid, clearance, astar };
})();
