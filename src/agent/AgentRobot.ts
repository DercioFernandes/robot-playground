/**
 * The agent's body: what a language-model agent can sense and do on the robot.
 *
 * Realism rule: everything here comes from the robot's own belief (localized
 * pose on its saved map, LiDAR / depth scans, IMU uprightness) plus the labelled
 * floor plan (regions.json), which plays the part of a semantic map a real robot
 * would be given. No simulator truth, and no classical planner: the agent plans
 * routes itself and moves with small closed-loop motion primitives.
 *
 * Primitives run at the policy rate in sim time (SimRuntime.autopilot), so they
 * behave the same at any frame rate or time scale.
 */
import { ROBOTS } from '../config/catalog';
import type { RobotId } from '../sim/types';
import type { RobotPerception } from '../nav/perception';
import { pointInPolygon, type RegionsDoc } from '../nav/regions';
import type { Pose2D, Scan2D } from '../nav/scan2d';
import type { RobotController } from '../sim/RobotController';

export interface MotionResult {
  ok: boolean;
  /** arrived / turned / blocked / stuck / timeout / cancelled / not_localized / fallen */
  outcome: string;
  detail?: string;
  pose?: { x: number; y: number; heading_deg: number };
  travelled_m?: number;
}

type Motion =
  | { kind: 'goto'; x: number; y: number; tol: number }
  | { kind: 'walk'; x: number; y: number; reverse: boolean; tol: number }
  | { kind: 'turn'; theta: number };

interface Active {
  motion: Motion;
  start: number;
  timeout: number;
  startPose: Pose2D;
  best: number;
  bestAt: number;
  /** Sim time the path ahead became blocked, or -1. */
  blockedSince: number;
  resolve: (r: MotionResult) => void;
}

const wrap = (a: number) => Math.atan2(Math.sin(a), Math.cos(a));
const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));
const r2 = (v: number) => Math.round(v * 100) / 100;
const deg = (rad: number) => Math.round((rad * 180) / Math.PI);

export const MAX_WALK_TO_M = 8;

export class AgentRobot {
  private active: Active | null = null;
  private cmd = { vx: 0, vy: 0, wz: 0 };
  private now = 0;
  /** Status line for the UI ("walking to (1.2, -3.0)"), or null when idle. */
  activity: string | null = null;
  private listeners = new Set<() => void>();

  constructor(
    private readonly perception: () => RobotPerception | null | undefined,
    private readonly robot: () => RobotController | null | undefined,
    private readonly regions: () => RegionsDoc | null,
  ) {}

  get busy(): boolean {
    return this.active !== null;
  }

  onChange(fn: () => void): () => void {
    this.listeners.add(fn);
    return () => this.listeners.delete(fn);
  }
  private emit() {
    for (const fn of this.listeners) fn();
  }

  private robotId(): RobotId {
    return (this.robot()?.robotId ?? 'g1') as RobotId;
  }
  private radius(): number {
    return ROBOTS[this.robotId()].nav.radius;
  }
  private maxSpeed(): number {
    return ROBOTS[this.robotId()].nav.maxSpeed * 0.8;
  }

  private pose(): Pose2D | null {
    return this.perception()?.pose() ?? null;
  }

  private posePayload(p: Pose2D | null) {
    return p ? { x: r2(p.x), y: r2(p.y), heading_deg: deg(p.theta) } : undefined;
  }

  // --- sensing ---------------------------------------------------------------

  /** Scan points in the robot's current frame (x forward, y left), LiDAR + depth camera. */
  private points(): [number, number][] {
    const per = this.perception();
    if (!per) return [];
    const now = per.odomPose();
    const out: [number, number][] = [];
    const add = (s: Scan2D | null) => {
      if (!s) return;
      // scan frame -> odometry -> current robot frame
      const c0 = Math.cos(s.odom.theta), s0 = Math.sin(s.odom.theta);
      const c1 = Math.cos(now.theta), s1 = Math.sin(now.theta);
      for (let i = 0; i < s.count; i++) {
        const px = s.xy[2 * i], py = s.xy[2 * i + 1];
        const ox = s.odom.x + c0 * px - s0 * py - now.x;
        const oy = s.odom.y + s0 * px + c0 * py - now.y;
        out.push([c1 * ox + s1 * oy, -s1 * ox + c1 * oy]);
      }
    };
    add(per.lastScan);
    add(per.lastDepthScan);
    return out;
  }

  /** Closest obstacle in 12 sectors of 30 deg around the robot (0 = straight ahead, + = left). */
  private sectors(pts: [number, number][]) {
    const names = ['front', 'front-left', 'left-front', 'left', 'left-back', 'back-left', 'back', 'back-right', 'right-back', 'right', 'right-front', 'front-right'];
    const min = new Array(12).fill(Infinity);
    for (const [x, y] of pts) {
      const a = Math.atan2(y, x);
      const k = ((Math.round(a / (Math.PI / 6)) % 12) + 12) % 12;
      const d = Math.hypot(x, y);
      if (d < min[k]) min[k] = d;
    }
    return min.map((m, k) => ({ dir_deg: k <= 6 ? k * 30 : (k - 12) * 30, name: names[k], nearest_m: Number.isFinite(m) ? r2(m) : null }));
  }

  /**
   * Free distance straight ahead (or behind) in a corridor about the robot's width.
   * Uses the 3rd-closest return, so a single stray point (noise, a leg) doesn't stop it.
   */
  private freeAhead(pts: [number, number][], reverse: boolean, halfWidth: number): number {
    const near: number[] = [];
    for (const [x0, y] of pts) {
      const x = reverse ? -x0 : x0;
      if (x > 0.05 && Math.abs(y) < halfWidth) near.push(x);
    }
    if (near.length < 3) return Infinity;
    near.sort((a, b) => a - b);
    return near[2];
  }

  /** What the agent gets from `observe`. */
  observe() {
    const per = this.perception();
    const p = this.pose();
    const doc = this.regions();
    const floor = per?.floor ?? null;
    let room: { id: string; label: string } | null = null;
    if (p && doc) {
      const r = doc.regions.find((q) => q.floor === floor && pointInPolygon(p.x, p.y, q.polygon));
      if (r) room = { id: r.id, label: r.label };
    }
    const pts = this.points();
    return {
      localized: p !== null && per?.mode === 'localizing',
      perception_mode: per?.mode ?? 'off',
      pose: this.posePayload(p) ?? null,
      position_uncertainty_m: per?.uncertainty() != null ? r2(per.uncertainty()!) : null,
      floor: floor ? (doc?.floors.find((f) => f.id === floor)?.label ?? floor) : null,
      room,
      upright: per?.upright() ?? true,
      busy: this.activity,
      robot: { kind: this.robotId() === 'g1' ? 'humanoid (Unitree G1)' : 'quadruped (Unitree Go2)', radius_m: this.radius(), walk_speed_mps: r2(this.maxSpeed()) },
      obstacles: this.sectors(pts),
    };
  }

  /** The labelled floor plan for the robot's floor, with door approach points. */
  listRooms() {
    const doc = this.regions();
    const floor = this.perception()?.floor ?? null;
    if (!doc) return { error: 'No floor plan for this scene.' };
    const rooms = doc.regions
      .filter((r) => r.floor === floor)
      .map((r) => ({ id: r.id, label: r.label, centre: [r2(r.waypoint.x), r2(r.waypoint.y)], tags: r.tags }));
    const byId = new Map(doc.regions.map((r) => [r.id, r]));
    const doors = doc.connections
      .filter((c) => byId.get(c.from)?.floor === floor || byId.get(c.to)?.floor === floor)
      .map((c) => {
        const a = byId.get(c.from), b = byId.get(c.to);
        const passable = c.traversable && a?.floor === b?.floor;
        const out: Record<string, unknown> = { between: [c.from, c.to], type: c.type, point: [r2(c.point[0]), r2(c.point[1])], passable };
        if (!passable) out.note = c.type === 'stairs' ? 'stairs: this walking policy cannot climb them' : 'not passable';
        else if (a && b) {
          // Points 0.6 m either side of the doorway, so straight walks line up with it.
          const ap = approach(c.point, a.polygon, b.polygon);
          if (ap) out.approach = { [c.from]: ap.from, [c.to]: ap.to };
        }
        return out;
      });
    return {
      floor: doc.floors.find((f) => f.id === floor)?.label ?? floor,
      frame: 'map frame, metres; heading in degrees counter-clockwise from +x',
      rooms,
      doors,
    };
  }

  // --- acting ----------------------------------------------------------------

  walkTo(x: number, y: number): Promise<MotionResult> {
    const p = this.pose();
    if (!p) return Promise.resolve({ ok: false, outcome: 'not_localized', detail: 'The robot has no pose estimate on its map.' });
    const d = Math.hypot(x - p.x, y - p.y);
    if (d > MAX_WALK_TO_M)
      return Promise.resolve({ ok: false, outcome: 'too_far', detail: `Target is ${d.toFixed(1)} m away; walk_to accepts at most ${MAX_WALK_TO_M} m. Break the route into steps (doors, room centres).`, pose: this.posePayload(p) });
    this.activity = `Walking to (${x.toFixed(1)}, ${y.toFixed(1)})`;
    return this.begin({ kind: 'goto', x, y, tol: 0.2 }, 15 + d * 6, p);
  }

  walk(distance: number): Promise<MotionResult> {
    const p = this.pose();
    if (!p) return Promise.resolve({ ok: false, outcome: 'not_localized', detail: 'The robot has no pose estimate on its map.' });
    const dist = clamp(distance, -1, 4);
    this.activity = dist >= 0 ? `Walking forward ${dist.toFixed(1)} m` : `Backing up ${(-dist).toFixed(1)} m`;
    return this.begin(
      { kind: 'walk', x: p.x + Math.cos(p.theta) * dist, y: p.y + Math.sin(p.theta) * dist, reverse: dist < 0, tol: 0.1 },
      10 + Math.abs(dist) * 6,
      p,
    );
  }

  turn(degrees: number): Promise<MotionResult> {
    const p = this.pose();
    if (!p) return Promise.resolve({ ok: false, outcome: 'not_localized', detail: 'The robot has no pose estimate on its map.' });
    const a = clamp(degrees, -180, 180);
    this.activity = `Turning ${a > 0 ? 'left' : 'right'} ${Math.abs(Math.round(a))}°`;
    return this.begin({ kind: 'turn', theta: wrap(p.theta + (a * Math.PI) / 180) }, 12, p);
  }

  /** Stop any motion; the pending primitive resolves with `outcome`. */
  stop(outcome = 'cancelled', detail?: string): void {
    const a = this.active;
    this.halt();
    if (a) this.finish({ ok: false, outcome, detail }, a);
  }

  private begin(motion: Motion, timeout: number, p: Pose2D): Promise<MotionResult> {
    this.stop('cancelled', 'Replaced by a new command.');
    return new Promise((resolve) => {
      this.active = { motion, start: this.now, timeout, startPose: p, best: Infinity, bestAt: this.now, blockedSince: -1, resolve };
      this.emit();
    });
  }

  private halt(): void {
    this.cmd = { vx: 0, vy: 0, wz: 0 };
    this.robot()?.setVelocityCommand(0, 0, 0);
  }

  private finish(r: MotionResult, a: Active): void {
    const p = this.pose();
    if (this.active === a) this.active = null;
    this.activity = null;
    a.resolve({
      ...r,
      pose: r.pose ?? this.posePayload(p),
      travelled_m: p ? r2(Math.hypot(p.x - a.startPose.x, p.y - a.startPose.y)) : undefined,
    });
    this.emit();
  }

  /** Called every policy step (50 Hz, sim time). */
  tick(now: number, dt: number): void {
    this.now = now;
    const a = this.active;
    if (!a) return;
    const per = this.perception();
    const p = this.pose();
    if (!p || !per) {
      this.halt();
      return this.finish({ ok: false, outcome: 'not_localized', detail: 'Lost the pose estimate.' }, a);
    }
    if (!per.upright()) {
      this.halt();
      return this.finish({ ok: false, outcome: 'fallen', detail: 'The robot fell over.' }, a);
    }
    if (now - a.start > a.timeout) {
      this.halt();
      return this.finish({ ok: false, outcome: 'timeout', detail: 'Took too long.' }, a);
    }
    const m = a.motion;
    const radius = this.radius();
    let vx = 0, vy = 0, wz = 0;

    if (m.kind === 'turn') {
      const err = wrap(m.theta - p.theta);
      if (Math.abs(err) < 0.06) {
        this.halt();
        return this.finish({ ok: true, outcome: 'turned' }, a);
      }
      wz = clamp(1.6 * err, -0.8, 0.8);
      if (Math.abs(wz) < 0.25) wz = Math.sign(err) * 0.25;
    } else {
      const dx = m.x - p.x, dy = m.y - p.y;
      const dist = Math.hypot(dx, dy);
      if (dist < m.tol) {
        this.halt();
        return this.finish({ ok: true, outcome: 'arrived' }, a);
      }
      // stall watchdog: must get 0.15 m closer every 6 s
      if (dist < a.best - 0.15) {
        a.best = dist;
        a.bestAt = now;
      } else if (now - a.bestAt > 6) {
        this.halt();
        return this.finish({ ok: false, outcome: 'stuck', detail: `No progress for 6 s, ${dist.toFixed(2)} m from the target.` }, a);
      }
      const reverse = m.kind === 'walk' && m.reverse;
      const want = Math.atan2(dy, dx) + (reverse ? Math.PI : 0);
      const err = wrap(want - p.theta);
      const pts = this.points();
      const free = this.freeAhead(pts, reverse, radius * 0.8);
      const stopAt = radius + 0.12;
      if (free < stopAt && dist > free - 0.05) {
        // stand still; report only if it stays blocked (passing returns, body pitch on start-up)
        if (a.blockedSince < 0) a.blockedSince = now;
        a.bestAt = now; // waiting isn't stalling
        if (now - a.blockedSince > 1.5) {
          this.halt();
          return this.finish({ ok: false, outcome: 'blocked', detail: `Obstacle ${free.toFixed(2)} m ${reverse ? 'behind' : 'ahead'}, ${dist.toFixed(2)} m short of the target.` }, a);
        }
        this.cmd = { vx: 0, vy: 0, wz: 0 };
        this.robot()?.setVelocityCommand(0, 0, 0);
        return;
      }
      a.blockedSince = -1;
      if (Math.abs(err) > 0.6) {
        wz = clamp(1.6 * err, -0.8, 0.8);
      } else {
        const v = Math.min(this.maxSpeed(), 0.9 * dist + 0.08, Math.max(0.1, (free - stopAt) * 0.9));
        vx = (reverse ? -1 : 1) * v * (1 - Math.abs(err) / 0.9);
        if (reverse) vx = Math.max(vx, -0.25);
        wz = clamp(1.8 * err, -0.8, 0.8);
        // gentle side push away from walls closer than the robot's radius + 8 cm
        for (const [x, y] of pts) {
          if (Math.abs(x) < radius && Math.abs(y) < radius + 0.08 && Math.abs(y) > 0.02) vy -= Math.sign(y) * 0.06;
        }
        vy = clamp(vy, -0.15, 0.15);
      }
    }
    // acceleration limit
    const k = clamp(dt * 2.5, 0, 1);
    this.cmd.vx += clamp(vx - this.cmd.vx, -k, k);
    this.cmd.vy += clamp(vy - this.cmd.vy, -k, k);
    this.cmd.wz += clamp(wz - this.cmd.wz, -2 * k, 2 * k);
    this.robot()?.setVelocityCommand(this.cmd.vx, this.cmd.vy, this.cmd.wz);
  }
}

/** Points 0.6 m into each room on either side of a doorway on the shared wall. */
function approach(point: [number, number], from: [number, number][], to: [number, number][]) {
  let best: { d: number; nx: number; ny: number } | null = null;
  for (const poly of [from, to]) {
    for (let i = 0; i < poly.length; i++) {
      const [ax, ay] = poly[i], [bx, by] = poly[(i + 1) % poly.length];
      const ex = bx - ax, ey = by - ay, len = Math.hypot(ex, ey);
      if (len < 1e-6) continue;
      const t = clamp(((point[0] - ax) * ex + (point[1] - ay) * ey) / (len * len), 0, 1);
      const d = Math.hypot(ax + t * ex - point[0], ay + t * ey - point[1]);
      if (!best || d < best.d) best = { d, nx: -ey / len, ny: ex / len };
    }
  }
  if (!best || best.d > 0.3) return null;
  const off = 0.6;
  let tx = point[0] + best.nx * off, ty = point[1] + best.ny * off;
  let fx = point[0] - best.nx * off, fy = point[1] - best.ny * off;
  if (!pointInPolygon(tx, ty, to) && pointInPolygon(fx, fy, to)) [tx, ty, fx, fy] = [fx, fy, tx, ty];
  return { from: [r2(fx), r2(fy)], to: [r2(tx), r2(ty)] };
}
