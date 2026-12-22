/**
 * Classical-navigation evaluation (dev server, browser console or Playwright):
 *
 *   const { tour } = await import('/tools/nav-tour.js');
 *   await tour(['kitchen', 'den', 'living_room'], { timeScale: 2 });
 *
 * Sends the robot to each room in turn through the real UI service
 * (window.playground.navigation) and reports the outcome. The navigator uses
 * only the robot's map, scans and estimate; the true pose is read here only to
 * score the result (distance from the goal, localization error, falls).
 */
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

export async function tour(goals, { timeScale = 2, timeoutSim = 120 } = {}) {
  const pg = window.playground;
  const nav = pg.navigation, rt = pg.runtime;
  rt.timeScale = timeScale;
  const results = [];
  try {
    for (const id of goals) {
      const s0 = nav.goToRegion(id);
      const sim0 = rt.controller.getState().simTime;
      const planned = s0.remaining ?? 0;
      let falls = 0, wasDown = false, maxLocErr = 0, states = new Set();
      while (nav.active) {
        await sleep(250);
        const s = nav.getStatus();
        states.add(s.state);
        const down = s.state === 'waiting';
        if (down && !wasDown) falls++;
        wasDown = down;
        const est = rt.perception?.pose(), t = rt.controller.sensors.trueImuPose();
        if (est) maxLocErr = Math.max(maxLocErr, Math.hypot(est.x - t.x, est.y - t.y));
        if (rt.controller.getState().simTime - sim0 > timeoutSim) {
          nav.cancel('eval timeout');
          break;
        }
      }
      const s = nav.getStatus();
      const t = rt.controller.sensors.trueImuPose();
      const g = s.goal;
      results.push({
        goal: id,
        result: s.state,
        message: s.message,
        planned: +planned.toFixed(1),
        simSec: +(rt.controller.getState().simTime - sim0).toFixed(1),
        truthToGoal: g ? +Math.hypot(t.x - g.x, t.y - g.y).toFixed(2) : null,
        maxLocErr: +maxLocErr.toFixed(2),
        falls,
        states: [...states].join(','),
      });
    }
  } finally {
    rt.timeScale = 1;
  }
  return results;
}
