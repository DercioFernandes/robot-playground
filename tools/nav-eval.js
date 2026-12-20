// Browser-side evaluation of LiDAR mapping and localization. Load on the dev server:
//   const s = document.createElement('script'); s.src = '/tools/nav-eval.js'; document.head.append(s);
// then e.g. await window.__nav.slamDrive({ segments: [...] }) and window.__nav.showMap().
// Truth is read here only to score the robot's estimates and to draw them; it is never
// passed to the robot.
(() => {
  const rt = () => window.playground.runtime;
  const wrap = (a) => Math.atan2(Math.sin(a), Math.cos(a));

  /** Drive scripted velocity segments; sample estimate error vs truth every frame. */
  async function drive(segments, sample) {
    const r = rt();
    const ctl = r.controller;
    const prev = r.onFrame;
    let falls = 0, wasFallen = false;
    await new Promise((resolve) => {
      let seg = 0, tSeg = 0;
      r.onFrame = (dt) => {
        tSeg += dt;
        if (tSeg > segments[seg].t) { seg++; tSeg = 0; }
        if (seg >= segments.length) { ctl.setVelocityCommand(0, 0, 0); r.onFrame = prev; resolve(); return; }
        const c = segments[seg].cmd;
        ctl.setVelocityCommand(c[0], c[1], c[2]);
        const f = ctl.getState().fallen;
        if (f && !wasFallen) falls++;
        wasFallen = f;
        sample?.(seg);
      };
    });
    return falls;
  }

  const trail = { truth: [], est: [], odom: [] };

  /** Start SLAM at the current (operator) pose and drive `segments`. */
  async function slamDrive({ segments, reset = true, size = 48 } = {}) {
    const r = rt();
    const p = r.perception;
    if (!p) throw new Error('no perception pipeline (robot without LiDAR?)');
    if (reset) { r.reset(); trail.truth = []; trail.est = []; trail.odom = []; }
    p.startMapping(size);
    const errs = [];
    let n = 0;
    const falls = await drive(segments, () => {
      if (n++ % 6) return;
      const t = r.controller.sensors.trueImuPose();
      const e = p.pose();
      const o = r.controller.sensors.odom;
      trail.truth.push([t.x, t.y]);
      trail.odom.push([o.x, o.y]);
      if (e) {
        trail.est.push([e.x, e.y]);
        errs.push({ xy: Math.hypot(e.x - t.x, e.y - t.y), yaw: Math.abs(wrap(e.theta - t.yaw)), oxy: Math.hypot(o.x - t.x, o.y - t.y) });
      }
    });
    const s = p.slam.stats;
    const last = errs[errs.length - 1] ?? {};
    const max = (k) => Math.max(...errs.map((e) => e[k]));
    const mean = (k) => errs.reduce((a, e) => a + e[k], 0) / errs.length;
    const r3 = (x) => Math.round(x * 1000) / 1000;
    return {
      falls,
      scans: s.scans, matched: s.matched, rejected: s.rejected, lastScore: r3(s.lastScore),
      slamErr: { final: r3(last.xy), mean: r3(mean('xy')), max: r3(max('xy')), yawDegFinal: r3((last.yaw * 180) / Math.PI), yawDegMax: r3((max('yaw') * 180) / Math.PI) },
      odomErr: { final: r3(last.oxy), max: r3(max('oxy')) },
      distance: r3(r.controller.sensors.odomDistance),
      sweepMs: r3(p.lastMs),
      occupied: p.slam.grid.occupiedCount(),
    };
  }

  /** Draw the robot's map (+ trails: green truth, pink estimate, orange odometry) on an overlay canvas. */
  function showMap({ scale = 4, grid: g } = {}) {
    const p = rt().perception;
    const grid = g ?? p?.slam?.grid ?? p?.map;
    if (!grid) throw new Error('no map');
    const img = grid.toImage(20);
    let cv = document.getElementById('__navmap');
    if (!cv) {
      cv = document.createElement('canvas');
      cv.id = '__navmap';
      cv.style.cssText = 'position:fixed;inset:0;z-index:99999;background:#222;margin:auto;max-width:100vw;max-height:100vh;image-rendering:pixelated';
      document.body.append(cv);
    }
    cv.width = img.width * scale;
    cv.height = img.height * scale;
    const ctx = cv.getContext('2d');
    const tmp = document.createElement('canvas');
    tmp.width = img.width; tmp.height = img.height;
    tmp.getContext('2d').putImageData(new ImageData(img.pixels, img.width, img.height), 0, 0);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(tmp, 0, 0, cv.width, cv.height);
    const toPx = ([x, y]) => [((x - img.origin[0]) / grid.res) * scale, (img.height - (y - img.origin[1]) / grid.res) * scale];
    const line = (pts, col) => {
      if (!pts.length) return;
      ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.beginPath();
      pts.forEach((q, i) => { const [a, b] = toPx(q); i ? ctx.lineTo(a, b) : ctx.moveTo(a, b); });
      ctx.stroke();
    };
    line(trail.odom, '#f59e0b');
    line(trail.truth, '#22c55e');
    line(trail.est, '#ec4899');
    const sc = p?.lastScan, pose = p?.pose();
    if (sc && pose) {
      ctx.fillStyle = '#0ea5e9';
      const c = Math.cos(pose.theta), s = Math.sin(pose.theta);
      for (let i = 0; i < sc.count; i++) {
        const x = sc.xy[i * 2], y = sc.xy[i * 2 + 1];
        const [a, b] = toPx([pose.x + c * x - s * y, pose.y + s * x + c * y]);
        ctx.fillRect(a - 1, b - 1, 2, 2);
      }
    }
    return { w: cv.width, h: cv.height };
  }

  function hideMap() { document.getElementById('__navmap')?.remove(); }

  window.__nav = { drive, slamDrive, showMap, hideMap, trail };
})();
