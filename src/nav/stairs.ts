/**
 * StairTraversal: walk a stair flight to the other floor with the robot's own
 * sensors and estimates only (saved maps, live 2D scan, IMU / odometry, the
 * particle-filter pose). No simulator truth.
 *
 * It is a primitive: whoever owns the velocity command ticks it at the policy
 * rate and forwards its command. The classical navigator does; the Claude agent
 * layer can too (planStairs + new StairTraversal + tick until done / failed).
 *
 * Phases:
 *  - align: on the current floor's map (particle-filter pose), turn to the
 *    flight's heading, side-step onto its centre line and stop at the entry pose.
 *  - flight: localization is held. map <- odometry stays as it was at the entry
 *    and the pose dead-reckons on odometry (heading from the gyro-integrated
 *    attitude, which drifts a few degrees a minute). The lateral position is
 *    corrected from the live 2D scan: the returns abeam on either side are the
 *    side walls, balustrade and tread ends, and the map annotation gives the
 *    flight's clear width. Constant forward speed (the policy's stair speed),
 *    heading hold, centring by side-step and yaw.
 *  - arrive: once the odometry height has changed by most of the floor-to-floor
 *    height (the robot's own evidence that it is at the far end of the flight),
 *    localization switches to that floor's saved map, restarted around the
 *    predicted pose. Walk on to the exit pose; a scan wall guard stops it short
 *    of anything ahead once the body is level.
 *  - settle: stand, check the height change again, confirm the filter has
 *    converged (turning in place a little if it needs motion to update).
 */
import type { MujocoRobotController } from '../sim/RobotController';
import type { StairSkill } from '../config/catalog';
import type { RobotPerception } from './perception';
import type { Connection, RegionsDoc, StairFlight, StairPose } from './regions';
import type { Pose2D } from './scan2d';
import { compose } from './slam';

const wrap = (a: number) => Math.atan2(Math.sin(a), Math.cos(a));
const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));

export interface StairPlan {
  connection: Connection;
  flight: StairFlight;
  /** Floor ids. */
  from: string;
  to: string;
  dir: 'up' | 'down';
  /** Line-up pose on `from` and stop pose on `to` (world / map frame). */
  entry: StairPose;
  exit: StairPose;
  /** Forward speed on the flight (m/s). */
  speed: number;
  /** Smallest command the policy responds to (m/s, rad/s), for small corrections. */
  minCmd: number;
}

/** The stair flight linking two floors, if the scene annotates one. */
export function findStairs(doc: RegionsDoc, from: string, to: string): Connection | null {
  return doc.connections.find((c) => c.type === 'stairs' && c.stairs?.floors[from] && c.stairs.floors[to]) ?? null;
}

/** Plan a traversal of `conn` (or of the flight between the floors) for a stair-capable policy. */
export function planStairs(doc: RegionsDoc, from: string, to: string, skill: StairSkill, conn = findStairs(doc, from, to)): StairPlan | null {
  const flight = conn?.stairs;
  const a = flight?.floors[from], b = flight?.floors[to];
  const za = doc.floors.find((f) => f.id === from)?.z, zb = doc.floors.find((f) => f.id === to)?.z;
  if (!conn || !flight || !a || !b || za === undefined || zb === undefined || za === zb) return null;
  const dir = zb > za ? 'up' : 'down';
  return { connection: conn, flight, from, to, dir, entry: a.entry, exit: b.exit, speed: dir === 'up' ? skill.up : skill.down, minCmd: skill.minCmd ?? 0.1 };
}

export type StairPhase = 'align' | 'flight' | 'arrive' | 'settle' | 'done' | 'failed';

export interface StairBody {
  perception(): RobotPerception | null;
  robot(): MujocoRobotController | null;
  /** The velocity command (robot frame). The caller may rate-limit it. */
  command(vx: number, vy: number, wz: number): void;
}

/** Per-tick record for test tools (robot-side quantities only). */
export interface StairTrace {
  t: number;
  phase: StairPhase;
  /** Along-track (from the entry) and lateral (left of the centre line) position, as the robot believes. */
  a: number;
  l: number;
  /** Lateral measured from the scan this tick (null if none). */
  lScan: number | null;
  dz: number;
  cmd: [number, number, number];
}

const ALIGN_TIMEOUT = 25; // s
const SWITCH_AT = 0.8; // of the floor-to-floor height
const LEVEL_COS = 0.985; // ~10 deg: body level enough for the wall guard

export class StairTraversal {
  phase: StairPhase = 'align';
  /** Plain-language status / failure reason. */
  message = 'Lining up with the stairs';
  /** Recent events (sim time + text), for debugging. */
  readonly events: string[] = [];
  /** Last ticks (test tools). */
  readonly trace: StairTrace[] = [];
  traceEnabled = false;

  private readonly u: [number, number];
  private readonly n: [number, number];
  /** Along-track distance from the entry to the exit pose. */
  readonly length: number;
  /** Along-track distance from the entry to the far end of the flight (top edge going up, first riser going down). */
  readonly flightEnd: number;
  private phaseStart = -1;
  private alignedSince = -1;
  private mapFromOdom: Pose2D | null = null;
  private z0 = 0;
  private latCorr = 0;
  private lastScanStamp = -1;
  private bestA = -Infinity;
  private progressAt = 0;
  private switching: Promise<boolean> | null = null;
  private switched = false;
  private levelSince = -1;
  private settleUpdates0 = 0;
  private now = 0;
  private lScan: number | null = null;

  constructor(
    readonly plan: StairPlan,
    private readonly body: StairBody,
    /** Robot footprint radius (m), for the wall guard. */
    private readonly radius = 0.25,
  ) {
    const h = plan.entry.yaw;
    this.u = [Math.cos(h), Math.sin(h)];
    this.n = [-Math.sin(h), Math.cos(h)];
    this.length = (plan.exit.x - plan.entry.x) * this.u[0] + (plan.exit.y - plan.entry.y) * this.u[1];
    const end = plan.dir === 'up' ? plan.flight.flight.top : plan.flight.flight.bottom;
    this.flightEnd = (end[0] - plan.entry.x) * this.u[0] + (end[1] - plan.entry.y) * this.u[1];
  }

  get active(): boolean {
    return this.phase !== 'done' && this.phase !== 'failed';
  }

  private log(text: string): void {
    this.events.push(`${this.now.toFixed(1)} ${text}`);
    if (this.events.length > 60) this.events.shift();
  }

  private setPhase(p: StairPhase, message: string): void {
    this.phase = p;
    this.message = message;
    this.phaseStart = this.now;
    this.log(`${p}: ${message}`);
  }

  /** Give up: stop and release localization. */
  fail(message: string): StairPhase {
    this.body.command(0, 0, 0);
    this.body.perception()?.holdLocalization(false);
    this.setPhase('failed', message);
    return this.phase;
  }

  /** Abort without a message (navigation cancelled). */
  abort(): void {
    if (!this.active) return;
    this.body.perception()?.holdLocalization(false);
    this.phase = 'failed';
    this.message = 'Cancelled.';
  }

  /** Along-track / lateral coordinates of a map pose relative to the entry. */
  private coords(p: Pose2D): { a: number; l: number; e: number } {
    const dx = p.x - this.plan.entry.x, dy = p.y - this.plan.entry.y;
    return { a: dx * this.u[0] + dy * this.u[1], l: dx * this.n[0] + dy * this.n[1], e: wrap(this.plan.entry.yaw - p.theta) };
  }

  /** Height climbed (up) or descended (down) since the entry, from odometry. */
  private dz(ctl: MujocoRobotController): number {
    const z = ctl.sensors?.odom.z ?? 0;
    return (this.plan.dir === 'up' ? 1 : -1) * (z - this.z0);
  }

  /**
   * Lateral offset (left of the centre line) from the latest scan, or null. Returns
   * within 0.45 m fore/aft of the robot, rotated into the flight's axes; the outermost
   * returns on each side are the walls / balustrade / tread ends.
   */
  private scanLateral(e: number): number | null {
    const scan = this.body.perception()?.lastScan;
    if (!scan || scan.stamp === this.lastScanStamp) return null;
    this.lastScanStamp = scan.stamp;
    const half = this.plan.flight.width / 2;
    const c = Math.cos(-e), s = Math.sin(-e); // robot heading relative to the axis is -e
    const left: number[] = [], right: number[] = [];
    for (let i = 0; i < scan.count; i++) {
      const px = scan.xy[i * 2], py = scan.xy[i * 2 + 1];
      const x = c * px - s * py, y = s * px + c * py;
      if (Math.abs(x) > 0.45 || Math.abs(y) < 0.1 || Math.abs(y) > half + 0.3) continue;
      (y > 0 ? left : right).push(Math.abs(y));
    }
    const edge = (v: number[]) => {
      if (v.length < 4) return null;
      v.sort((p, q) => p - q);
      return v[Math.min(v.length - 1, Math.floor(v.length * 0.9))];
    };
    const yl = edge(left), yr = edge(right);
    let l: number | null = null;
    if (yl !== null && yr !== null && Math.abs(yl + yr - 2 * half) < 0.2) l = (yr - yl) / 2;
    else if (yl !== null && yr === null) l = half - yl;
    else if (yr !== null && yl === null) l = yr - half;
    if (l !== null && Math.abs(l) > half) l = null;
    return l;
  }

  /** One control step at the policy rate (sim time). Returns the phase after it. */
  tick(now: number, _dt: number): StairPhase {
    this.now = now;
    if (!this.active) return this.phase;
    if (this.phaseStart < 0) this.phaseStart = now;
    const p = this.body.perception();
    const ctl = this.body.robot();
    if (!p || !ctl?.sensors) return this.fail('Lost the robot or its sensors.');
    // The robot's own attitude estimate says it is down.
    if (-ctl.sensors.gravity[2] < 0.6) return this.fail(this.phase === 'align' ? 'Fell over at the stairs.' : 'Fell on the stairs.');
    let cmd: [number, number, number] = [0, 0, 0];
    let a = 0, l = 0;
    switch (this.phase) {
      case 'align': {
        const pose = p.pose();
        if (!pose || p.mode !== 'localizing') return this.fail('No localization to line up with the stairs.');
        const c = this.coords(pose);
        a = c.a;
        l = c.l;
        // Proportional, with a floor on the magnitude outside the tolerance: walking
        // policies ignore very small commands (the G1 FPM stands still below ~0.15 m/s).
        const lo = this.plan.minCmd;
        const push = (err: number, tol: number, k: number, hi: number) =>
          Math.abs(err) <= tol ? 0 : -Math.sign(err) * clamp(k * Math.abs(err), lo, Math.max(lo, hi));
        if (Math.abs(c.e) > 0.25) cmd = [0, 0, clamp(1.5 * c.e, -0.6, 0.6)];
        else cmd = [push(c.a, 0.1, 1.0, 0.2), push(c.l, 0.035, 1.2, 0.18), -push(c.e, 0.03, 1.5, 0.4)];
        const ok = Math.abs(c.a) < 0.15 && Math.abs(c.l) < 0.06 && Math.abs(c.e) < 0.06 && (p.amcl?.spread.xy ?? 1) < 0.15;
        if (!ok) this.alignedSince = -1;
        else if (this.alignedSince < 0) this.alignedSince = now;
        if (ok && now - this.alignedSince > 0.6) {
          // Start the flight: hold localization, dead-reckon from here.
          this.mapFromOdom = { ...p.amcl!.mapFromOdom };
          this.z0 = ctl.sensors.odom.z;
          this.latCorr = 0;
          this.bestA = c.a;
          this.progressAt = now;
          p.holdLocalization(true);
          this.setPhase('flight', this.plan.dir === 'up' ? 'Climbing the stairs' : 'Going down the stairs');
          this.log(`entry a ${c.a.toFixed(2)} l ${c.l.toFixed(2)} e ${c.e.toFixed(3)}`);
          cmd = [0, 0, 0];
        } else if (now - this.phaseStart > ALIGN_TIMEOUT) return this.fail("Couldn't line up with the stairs.");
        break;
      }
      case 'flight':
      case 'arrive': {
        const H = this.plan.flight.height;
        const dz = this.dz(ctl);
        const o = p.odomPose();
        let pose: Pose2D;
        if (this.switched) {
          const est = p.pose();
          if (!est) return this.fail('Lost localization after the stairs.');
          pose = est;
        } else {
          const dr = compose(this.mapFromOdom!, o);
          pose = { x: dr.x + this.latCorr * this.n[0], y: dr.y + this.latCorr * this.n[1], theta: dr.theta };
        }
        const c = this.coords(pose);
        a = c.a;
        l = c.l;
        // Lateral fix from the scan while dead-reckoning: nudge the correction toward it.
        this.lScan = this.switched ? null : this.scanLateral(c.e);
        if (this.lScan !== null) {
          const lDr = c.l - this.latCorr;
          this.latCorr += 0.25 * (this.lScan - lDr - this.latCorr);
        }
        // Progress watchdog (dead-reckoned or localized along-track distance).
        if (c.a > this.bestA + 0.1) {
          this.bestA = c.a;
          this.progressAt = now;
        } else if (now - this.progressAt > 10) return this.fail('Stuck on the stairs.');
        if (now - this.phaseStart > (this.length / this.plan.speed) * 3 + 15) return this.fail('Taking far too long on the stairs.');
        if (this.phase === 'flight' && c.a > this.length + 1.0 && dz < 0.5 * H) return this.fail("The stairs didn't end where the map says.");
        // At the far end of the flight, by the robot's own evidence: most of the height
        // done by odometry, or half of it and the dead-reckoned distance says the flight
        // ends here (leg odometry reads the height short on stairs). Localize on the
        // other floor's map.
        if (this.phase === 'flight' && (dz > SWITCH_AT * H || (dz > 0.5 * H && c.a > this.flightEnd - 0.3))) {
          this.setPhase('arrive', this.plan.dir === 'up' ? 'Reaching the top of the stairs' : 'Reaching the bottom of the stairs');
          const pred = { ...pose };
          this.log(`switch at dz ${dz.toFixed(2)}, predicted ${pred.x.toFixed(2)},${pred.y.toFixed(2)} corr ${this.latCorr.toFixed(2)}`);
          this.switching = p.switchFloor(this.plan.to, pred, 0.2, (5 * Math.PI) / 180);
          this.switching.then((ok) => {
            if (ok) this.switched = true;
            else if (this.active) this.fail(`No saved map for floor ${this.plan.to}.`);
          });
        }
        const rem = this.length - c.a;
        // steering: heading hold + centre line (side-step and yaw)
        const lat = -c.l;
        const wz = clamp(1.5 * c.e + 1.2 * lat, -0.6, 0.6);
        const vy = clamp(1.0 * lat, -0.2, 0.2);
        let vx = this.plan.speed;
        if (this.phase === 'arrive') {
          vx = Math.min(vx, Math.max(this.plan.minCmd + 0.05, 0.8 * rem));
          const level = -ctl.sensors.gravity[2] > LEVEL_COS;
          this.levelSince = level ? (this.levelSince < 0 ? now : this.levelSince) : -1;
          const guard = this.levelSince >= 0 && now - this.levelSince > 0.4 && this.wallAhead();
          // stalled just short of the exit (a doorway jamb, the policy's dead band): close enough
          const stalled = rem < 0.35 && now - this.progressAt > 3;
          if (rem <= 0.05 || guard || stalled || c.a > this.length + 0.8) {
            this.log(`stop: rem ${rem.toFixed(2)}${guard ? ' (wall guard)' : stalled ? ' (stalled)' : ''} dz ${dz.toFixed(2)}`);
            this.settleUpdates0 = p.amcl?.updates ?? 0;
            this.setPhase('settle', 'Checking where it is on this floor');
            cmd = [0, 0, 0];
            break;
          }
        }
        cmd = [vx, vy, wz];
        break;
      }
      case 'settle': {
        const pose = p.pose();
        if (pose) {
          const c = this.coords(pose);
          a = c.a;
          l = c.l;
        }
        const t = now - this.phaseStart;
        if (t < 1.0 || !this.switched) {
          if (t > 6 && !this.switched) return this.fail(`Couldn't load the map of floor ${this.plan.to}.`);
          break;
        }
        const dz = this.dz(ctl);
        if (dz < 0.6 * this.plan.flight.height) return this.fail('Odometry says it did not change floors.');
        const amcl = p.amcl;
        const spread = amcl?.spread.xy ?? 1;
        const converged = !!amcl && spread < 0.1 && amcl.updates - this.settleUpdates0 >= 2;
        if (converged) {
          this.log(`localized on ${this.plan.to}: spread ${spread.toFixed(3)} fit ${amcl!.fit.toFixed(2)}`);
          this.setPhase('done', `On ${this.plan.to}`);
          break;
        }
        if (t > 14) return this.fail('Lost localization after the stairs.');
        // The filter updates only after motion: turn in place a little, left then right.
        const k = Math.floor((t - 1.0) / 1.5) % 4;
        cmd = [0, 0, k === 0 || k === 3 ? 0.4 : -0.4];
        break;
      }
    }
    this.body.command(cmd[0], cmd[1], cmd[2]);
    if (this.traceEnabled) {
      this.trace.push({ t: now, phase: this.phase, a, l, lScan: this.lScan, dz: this.phaseStart >= 0 && this.mapFromOdom ? this.dz(ctl) : 0, cmd });
      if (this.trace.length > 4000) this.trace.shift();
    }
    return this.phase;
  }

  /** Scan returns in a box just ahead of the body (wall guard). */
  private wallAhead(): boolean {
    const scan = this.body.perception()?.lastScan;
    if (!scan) return false;
    const reach = this.radius + 0.3, half = this.radius * 0.8;
    let n = 0;
    for (let i = 0; i < scan.count; i++) {
      const x = scan.xy[i * 2], y = scan.xy[i * 2 + 1];
      if (x > 0.05 && x < reach && Math.abs(y) < half && ++n >= 3) return true;
    }
    return false;
  }
}
