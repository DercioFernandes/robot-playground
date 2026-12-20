// Browser-side evaluation of the base velocity estimator (paste into the page or run
// via Playwright's page.evaluate). Drives a scripted command sequence twice: once with
// the policy fed the sim-only velocimeter ("truth") and once with the estimator
// ("estimate"), then reports velocity tracking, estimator error and falls per segment.
// Usage: await window.__evalEstimator({ sources: ['truth', 'estimate'] })
window.__evalEstimator = async function ({ sources = ['truth', 'estimate'], segments } = {}) {
  const rt = window.playground.runtime;
  const SEG = segments ?? [
    { name: 'stand', cmd: [0, 0, 0], t: 3 },
    { name: 'fwd 0.5', cmd: [0.5, 0, 0], t: 6 },
    { name: 'fwd 1.0', cmd: [1.0, 0, 0], t: 6 },
    { name: 'back 0.5', cmd: [-0.5, 0, 0], t: 5 },
    { name: 'side 0.3', cmd: [0, 0.3, 0], t: 5 },
    { name: 'turn 0.8', cmd: [0, 0, 0.8], t: 5 },
    { name: 'arc', cmd: [0.5, 0, 0.5], t: 6 },
    { name: 'stop', cmd: [0, 0, 0], t: 3 },
  ];
  const out = {};
  const prevOnFrame = rt.onFrame;
  for (const src of sources) {
    const ctl = rt.controller;
    ctl.setLinVelSource(src);
    ctl.reset();
    const rows = [];
    let falls = 0, wasFallen = false;
    await new Promise((resolve) => {
      let seg = 0, tSeg = 0;
      rt.onFrame = (dt) => {
        tSeg += dt;
        if (tSeg > SEG[seg].t) { seg++; tSeg = 0; }
        if (seg >= SEG.length) { rt.onFrame = () => ctl.setVelocityCommand(0, 0, 0); resolve(); return; }
        const c = SEG[seg].cmd;
        ctl.setVelocityCommand(c[0], c[1], c[2]);
        const st = ctl.getState();
        const adr = ctl.sensorAdr['imu_lin_vel'];
        const s = ctl.data.sensordata;
        const truth = adr === undefined ? null : [s[adr], s[adr + 1], s[adr + 2]];
        const est = ctl.estimator ? Array.from(ctl.estimator.v) : null;
        if (st.fallen && !wasFallen) falls++;
        wasFallen = st.fallen;
        if (tSeg > 1.5) rows.push({ seg, v: st.linearVelocityBase, wz: st.angularVelocityBase[2], truth, est });
      };
    });
    const segs = SEG.map((S, i) => {
      const r = rows.filter((x) => x.seg === i);
      const mean = (f) => r.reduce((a, x) => a + f(x), 0) / Math.max(1, r.length);
      const rms = (f) => Math.sqrt(mean((x) => f(x) ** 2));
      const e = (k) => (x) => (x.est && x.truth ? x.est[k] - x.truth[k] : 0);
      return {
        seg: S.name,
        cmd: S.cmd,
        vx: +mean((x) => x.v[0]).toFixed(3),
        vy: +mean((x) => x.v[1]).toFixed(3),
        wz: +mean((x) => x.wz).toFixed(3),
        estRms: [rms(e(0)), rms(e(1)), rms(e(2))].map((v) => +v.toFixed(3)),
        estBias: [mean(e(0)), mean(e(1))].map((v) => +v.toFixed(3)),
      };
    });
    out[src] = { falls, segs };
  }
  rt.onFrame = prevOnFrame;
  return out;
};
