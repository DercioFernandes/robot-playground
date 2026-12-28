// Dev helper: build and save the SLAM map of every floor of the loaded scene for
// the loaded robot. Needs /tools/nav-eval.js and /tools/map-drive.js loaded first.
//
//   window.__mapAll.run({ size: 64 })   // starts in the background
//   window.__mapAll.status              // poll
(() => {
  const status = { state: 'idle', floors: [] };

  async function run({ size = 52, timeScale = 3 } = {}) {
    const rt = window.playground.runtime;
    const ctl = rt.controller;
    const q = new URLSearchParams(location.search);
    const scene = q.get('scene');
    const doc = await (await fetch(`/sim/scenes/${scene}/regions.json`)).json();
    Object.assign(status, { state: 'running', scene, robot: q.get('robot'), floors: [] });
    try {
      for (const [i, fl] of doc.floors.entries()) {
        if (i > 0) {
          // put the robot down on the upper floor (the operator carries it up for mapping)
          const on = doc.regions.filter((r) => r.floor === fl.id);
          const t = on.find((r) => r.tags.includes('stairs')) ?? on[0];
          rt.teleport(t.waypoint.x, t.waypoint.y, ctl.getSpawnHeightNear([t.waypoint.x, t.waypoint.y, fl.z + 0.5]), t.waypoint.yaw);
          await new Promise((r) => setTimeout(r, 3000));
        }
        status.current = fl.id;
        const s = await window.__mapDrive.run({ floor: fl.id, timeScale, size });
        const saved = await window.__mapDrive.save({ floor: fl.id, z: fl.z });
        status.floors.push({
          floor: fl.id, state: s.state, reached: s.done - s.skipped.length, total: s.total, skipped: [...s.skipped],
          slamErr: s.slamErr, distance: s.distance, wallSec: s.wallSec, saved: saved.text, size: saved.size,
        });
      }
      status.state = 'done';
    } catch (e) {
      status.state = 'error: ' + e.message;
    }
    return status;
  }

  window.__mapAll = { run, status };
})();
