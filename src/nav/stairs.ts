/**
 * StairTraversal: walk a stair flight to the other floor with the robot's own
 * sensors and estimates only (saved maps, live 2D scan, IMU / odometry, the
 * particle-filter pose). No simulator truth.
 *
 * It is a primitive: whoever owns the velocity command ticks it at the policy
 * rate and forwards its command. The classical navigator does; the Claude agent
 * layer does too (AgentRobot.takeStairs: planStairs + new StairTraversal + tick until
 * done / failed). Callers check flightRefusal() first: a flight outside the policy's
 * limits is never planned.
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
 *  - arrive: the robot's own evidence says the flight is ending (odometry height
 *    changed by most of the floor-to-floor height, or by half of it with the
 *    dead-reckoned distance past the flight's end). Keep the stair speed until
 *    the body has been level for a moment (off the flight), then slow down and
 *    stop at the exit pose; a scan wall guard stops it short of anything ahead.
 *  - settle: localization switches to the new floor's saved map, the particle
 *    filter restarted around the dead-reckoned pose. Turn in place a little
 *    (the filter updates only after motion) until it has converged with a fit
 *    >= 0.6; a poor fit restarts it once from dead reckoning, and a poor fit that
 *    persists fails rather than drive on a doubtful lock. Odometry height must agree.
 *
 * Measured (NOTES.md "Multi-floor navigation"): odometry along-track is good to
 * ~0.3 m over a flight, height reads 70-95 % of the climb, lateral stays within
 * ~0.15 m of the centre line.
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
  /** Smallest forward command that makes it walk (m/s), for lining up from further back. */
  minVx: number;
}

/** The stair flight linking two floors, if the scene annotates one. */
export function findStairs(doc: RegionsDoc, from: string, to: string): Connection | null {
  return doc.connections.find((c) => c.type === 'stairs' && c.stairs?.floors[from] && c.stairs.floors[to]) ?? null;
}

/** Direction of travel from floor `from` to floor `to`, or null if either is unknown or they are level. */
export function stairDirection(doc: RegionsDoc, from: string, to: string): 'up' | 'down' | null {
  const za = doc.floors.find((f) => f.id === from)?.z, zb = doc.floors.find((f) => f.id === to)?.z;
  if (za === undefined || zb === undefined || za === zb) return null;
  return zb > za ? 'up' : 'down';
}

const LIMIT_EPS = 0.002; // m: annotations are rounded

/**
 * Why the active policy must not take this flight in this direction (plain language,
 * lower case, no full stop), or null if the flight is inside the policy's limits.
 * Compares the annotated flight geometry with the policy's measured range.
 */
export function flightRefusal(flight: StairFlight, dir: 'up' | 'down', skill: StairSkill | null): string | null {
  if (!skill) return "the walking policy can't climb stairs yet";
  const lim = skill.limits[dir];
  const verb = dir === 'up' ? 'climb' : 'go down';
  const cm = (v: number) => `${Math.round(v * 100)} cm`;
  if (flight.run < lim.minRun - LIMIT_EPS)
    return `the walking policy can't ${verb} these stairs: ${cm(flight.run)} treads, it needs at least ${cm(lim.minRun)}`;
  if (flight.rise > lim.maxRise + LIMIT_EPS)
    return `the walking policy can't ${verb} these stairs: ${cm(flight.rise)} risers, it handles at most ${cm(lim.maxRise)}`;
  return null;
}

/** Plan a traversal of `conn` (or of the flight between the floors) for a stair-capable policy. */
export function planStairs(doc: RegionsDoc, from: string, to: string, skill: StairSkill, conn = findStairs(doc, from, to), minVx = skill.minCmd ?? 0.1): StairPlan | null {
  const flight = conn?.stairs;
  const a = flight?.floors[from], b = flight?.floors[to];
  const za = doc.floors.find((f) => f.id === from)?.z, zb = doc.floors.find((f) => f.id === to)?.z;
  if (!conn || !flight || !a || !b || za === undefined || zb === undefined || za === zb) return null;
  if (flightRefusal(flight, zb > za ? 'up' : 'down', skill)) return null;
  const dir = zb > za ? 'up' : 'down';
  return { connection: conn, flight, from, to, dir, entry: a.entry, exit: b.exit, speed: dir === 'up' ? skill.up : skill.down, minCmd: skill.minCmd ?? 0.1, minVx: Math.max(minVx, skill.minCmd ?? 0.1) };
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
const SWITCH_AT = 0.8; // of the floor-to-floor height: the flight is ending
const LEVEL_COS = 0.985; // ~10 deg: body level enough for the wall guard
/** Where the IMU is at the latest when the robot first stands level and flat past the flight (m past its end). */
const OFF_MARGIN = 0.25;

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
  private predicted: Pose2D | null = null;
  private settleStart = -1;
  private flatSince = -1;
  private offSeen = false;
  /** Along-track correction of the dead-reckoned pose (m), set once off the flight. */
  private alongCorr = 0;
  /** Odometry height over the last 1.5 s: [t, z]. */
  private zHist: [number, number][] = [];
  private retried = false;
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
        const push = (err: number, tol: number, k: number, hi: number, lo = this.plan.minCmd) =>
          Math.abs(err) <= tol ? 0 : -Math.sign(err) * clamp(k * Math.abs(err), lo, Math.max(lo, hi));
        // Along the flight, outside the accepted band, push at least the command that makes
        // the policy walk (the G1 FPM marks time below ~0.25 m/s): the agent's walk_to can
        // stop ~0.2 m short of the entry.
        const loA = Math.abs(c.a) > 0.14 ? this.plan.minVx : this.plan.minCmd;
        if (Math.abs(c.e) > 0.25) cmd = [0, 0, clamp(1.5 * c.e, -0.6, 0.6)];
        else cmd = [push(c.a, 0.1, 1.0, 0.2, loA), push(c.l, 0.035, 1.2, 0.18), -push(c.e, 0.03, 1.5, 0.4)];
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
        this.zHist.push([now, ctl.sensors.odom.z]);
        while (this.zHist.length && this.zHist[0][0] < now - 1.5) this.zHist.shift();
        // dead-reckoned map pose: map <- odometry frozen at the entry, plus the scan's lateral fix
        const dr = compose(this.mapFromOdom!, p.odomPose());
        const pose = {
          x: dr.x + this.latCorr * this.n[0] + this.alongCorr * this.u[0],
          y: dr.y + this.latCorr * this.n[1] + this.alongCorr * this.u[1],
          theta: dr.theta,
        };
        const c = this.coords(pose);
        a = c.a;
        l = c.l;
        // Lateral fix from the scan: nudge the correction toward it.
        this.lScan = this.scanLateral(c.e);
        if (this.lScan !== null) {
          const lDr = c.l - this.latCorr;
          this.latCorr += 0.25 * (this.lScan - lDr - this.latCorr);
        }
        // Progress watchdog (dead-reckoned along-track distance).
        if (c.a > this.bestA + 0.1) {
          this.bestA = c.a;
          this.progressAt = now;
        } else if (now - this.progressAt > 10) return this.fail('Stuck on the stairs.');
        if (now - this.phaseStart > (this.length / this.plan.speed) * 3 + 15) return this.fail('Taking far too long on the stairs.');
        if (this.phase === 'flight' && c.a > this.length + 1.0 && dz < 0.5 * H) return this.fail("The stairs didn't end where the map says.");
        // At the far end of the flight, by the robot's own evidence: most of the height
        // done by odometry, or half of it and the dead-reckoned distance past the end of
        // the flight (leg odometry reads the height short on stairs).
        if (this.phase === 'flight' && (dz > SWITCH_AT * H || (dz > 0.5 * H && c.a > this.flightEnd))) {
          this.setPhase('arrive', this.plan.dir === 'up' ? 'Reaching the top of the stairs' : 'Reaching the bottom of the stairs');
          this.log(`end of flight at dz ${dz.toFixed(2)} a ${c.a.toFixed(2)} corr ${this.latCorr.toFixed(2)}`);
        }
        const rem = this.length - c.a;
        // steering: heading hold + centre line (side-step and yaw)
        const lat = -c.l;
        const wz = clamp(1.5 * c.e + 1.2 * lat, -0.6, 0.6);
        const vy = clamp(1.0 * lat, -0.2, 0.2);
        let vx = this.plan.speed;
        if (this.phase === 'arrive') {
          // Off the flight once the body has been level for a moment (a quadruped pitches
          // on stairs) and the odometry height has stopped changing (a humanoid's torso
          // stays level on stairs). Dead reckoning can put the exit a few tenths early;
          // until then keep the stair speed: slowing or stopping on the last steps trips
          // the policies there, and the scan sees the next step as a wall.
          const level = -ctl.sensors.gravity[2] > LEVEL_COS;
          this.levelSince = level ? (this.levelSince < 0 ? now : this.levelSince) : -1;
          const flat = this.heightSettled(now);
          this.flatSince = flat ? (this.flatSince < 0 ? now : this.flatSince) : -1;
          const off = this.levelSince >= 0 && now - this.levelSince > 0.4 && this.flatSince >= 0 && now - this.flatSince > 0.3;
          if (off && !this.offSeen) {
            // Standing on the floor past the flight: if dead reckoning still puts the robot
            // on the flight (leg odometry reads a descent short), move it past the end.
            this.offSeen = true;
            const fix = Math.max(0, this.flightEnd + OFF_MARGIN - c.a);
            this.alongCorr += fix;
            this.log(`off the flight at a ${c.a.toFixed(2)} (end ${this.flightEnd.toFixed(2)})${fix > 0 ? `, along-track +${fix.toFixed(2)}` : ''}`);
            cmd = [vx, vy, wz]; // keep walking; the corrected pose applies from the next tick
            break;
          }
          if (off) vx = Math.min(vx, Math.max(this.plan.minCmd + 0.05, 0.8 * rem));
          const guard = off && this.wallAhead();
          // stalled just short of the exit (a doorway jamb, the policy's dead band): close enough
          const stalled = off && rem < 0.35 && now - this.progressAt > 3;
          if ((off && rem <= 0.05) || guard || stalled || c.a > this.length + 0.8) {
            // Off the flight and standing on the other floor: localize on its saved map,
            // starting from the dead-reckoned pose.
            this.log(`stop: rem ${rem.toFixed(2)}${guard ? ' (wall guard)' : stalled ? ' (stalled)' : ''} dz ${dz.toFixed(2)}; map ${this.plan.to} at ${pose.x.toFixed(2)},${pose.y.toFixed(2)}`);
            this.predicted = pose;
            this.switching = p.switchFloor(this.plan.to, pose, 0.25, (6 * Math.PI) / 180);
            this.switching.then((ok) => {
              if (ok) this.switched = true;
              else if (this.active) this.fail(`No saved map for floor ${this.plan.to}.`);
            });
            this.setPhase('settle', 'Checking where it is on this floor');
            cmd = [0, 0, 0];
            break;
          }
        }
        cmd = [vx, vy, wz];
        break;
      }
      case 'settle': {
        const t = now - this.phaseStart;
        if (!this.switched) {
          if (t > 6) return this.fail(`Couldn't load the map of floor ${this.plan.to}.`);
          break;
        }
        const pose = p.pose();
        if (pose) {
          const c = this.coords(pose);
          a = c.a;
          l = c.l;
        }
        if (this.settleStart < 0) {
          this.settleStart = now;
          this.settleUpdates0 = p.amcl?.updates ?? 0;
        }
        const ts = now - this.settleStart;
        if (ts < 0.5) break;
        const dz = this.dz(ctl);
        if (dz < 0.6 * this.plan.flight.height) return this.fail('Odometry says it did not change floors.');
        const amcl = p.amcl;
        const spread = amcl?.spread.xy ?? 1;
        const converged = !!amcl && spread < 0.08 && amcl.updates - this.settleUpdates0 >= 5;
        const moved = pose && this.predicted ? Math.hypot(pose.x - this.predicted.x, pose.y - this.predicted.y) : 0;
        const poorFit = converged && amcl!.fit < 0.6;
        if (poorFit && !this.retried) {
          // A poor fit: likely a wrong lock. Restart once, tighter, from the dead-reckoned pose.
          this.retried = true;
          this.log(`poor fit ${amcl!.fit.toFixed(2)} ${moved.toFixed(2)} m off: restarting the filter`);
          amcl!.init(this.predicted!, p.odomPose(), 0.15, (4 * Math.PI) / 180);
          this.settleStart = now;
          this.settleUpdates0 = amcl!.updates;
          break;
        }
        if (converged && !poorFit) {
          this.log(`localized on ${this.plan.to}: spread ${spread.toFixed(3)} fit ${amcl!.fit.toFixed(2)}, ${moved.toFixed(2)} m from dead reckoning`);
          this.setPhase('done', `On ${this.plan.to}`);
          break;
        }
        // Still a poor fit after the restart: keep turning for more updates rather than drive on
        // a doubtful lock (a wrong lock at the beach stair foot wandered until it timed out).
        if (ts > 14) return this.fail(poorFit ? 'Lost localization after the stairs (its scans do not fit the map).' : 'Lost localization after the stairs.');
        // The filter updates only after motion: turn in place a little, left then right.
        const k = Math.floor((ts - 0.5) / 1.5) % 4;
        cmd = [0, 0, (k === 0 || k === 3 ? 1 : -1) * Math.max(0.4, this.plan.minCmd)];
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

  /** Odometry height changed less than 5 cm over the last 0.6 s (walking on a floor, not a flight). */
  private heightSettled(now: number): boolean {
    const h = this.zHist;
    if (!h.length || h[0][0] > now - 0.6) return false;
    let old = h[0];
    for (const e of h) {
      if (e[0] > now - 0.6) break;
      old = e;
    }
    return Math.abs(h[h.length - 1][1] - old[1]) < 0.05;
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
