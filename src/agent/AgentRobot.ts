/**
 * The agent's body: what a language-model agent can sense and do on the robot.
 *
 * Realism rule: everything here comes from the robot itself: its localized pose
 * on its own SLAM map, LiDAR / depth scans, IMU uprightness, the onboard RGB
 * camera, and rooms segmented from that SLAM map around operator name pins
 * (roomMap.ts). No simulator truth, no scene geometry, no door states, and no
 * classical planner: the agent plans routes itself, finds things by looking,
 * and moves with small closed-loop motion primitives.
 *
 * Primitives run at the policy rate in sim time (SimRuntime.autopilot), so they
 * behave the same at any frame rate or time scale.
 */
import { ROBOTS } from '../config/catalog';
import type { RobotId } from '../sim/types';
import type { RobotPerception } from '../nav/perception';
import { RoomMap, type LabelsDoc } from './roomMap';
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
  | { kind: 'goto'; x: number; y: number; tol: number; approach?: boolean }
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
  /** Set once the motion has ended: its result waits here until the robot stands still. */
  ending: { result: MotionResult; since: number; pose: Pose2D; at: number } | null;
  resolve: (r: MotionResult) => void;
}

const wrap = (a: number) => Math.atan2(Math.sin(a), Math.cos(a));
const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));
const r2 = (v: number) => Math.round(v * 100) / 100;
const deg = (rad: number) => Math.round((rad * 180) / Math.PI);

export const MAX_WALK_TO_M = 8;
const MIN_SPEED = 0.25;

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
    private readonly labels: () => LabelsDoc | null,
    /** One JPEG from the onboard camera, or null when the robot has none. */
    private readonly capture: (width: number) => Promise<Blob | null>,
  ) {}

  private roomCache: { key: unknown; labels: LabelsDoc; floor: string; map: RoomMap } | null = null;

  /** Rooms segmented from the map the robot is localized on (cached per map). */
  private rooms(): RoomMap | null {
    const per = this.perception();
    const doc = this.labels();
    const grid = per?.saved?.grid;
    const floor = per?.floor;
    if (!grid || !doc || !floor || !doc.floors[floor]) return null;
    const c = this.roomCache;
    if (c && c.key === grid && c.labels === doc && c.floor === floor) return c.map;
    const map = new RoomMap(grid, doc.floors[floor]);
    this.roomCache = { key: grid, labels: doc, floor, map };
    return map;
  }

  private floorLabel(floor: string | null): string | null {
    if (!floor) return null;
    return this.labels()?.floor_labels?.[floor] ?? floor;
  }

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

  /** Nearest LiDAR / depth return in any direction: is there room to dance? */
  clearance(): { nearest_m: number; dir: string } {
    const s = this.sectors(this.points()).reduce((a, b) => ((b.nearest_m ?? Infinity) < (a.nearest_m ?? Infinity) ? b : a));
    return { nearest_m: s.nearest_m ?? Infinity, dir: s.name };
  }

  /** The nearest spots on the robot's own map with this much free space around them, as text. */
  openSpots(clearance: number): string {
    const p = this.pose(), rm = this.rooms();
    if (!p || !rm) return '';
    const fits = rm.rooms.filter((r) => r.open_spot_clearance_m >= clearance);
    if (!fits.length) return ' No room on this floor has that much space on the map: pick a smaller move or say so.';
    const far = (r: (typeof fits)[number]) => Math.hypot(r.open_spot[0] - p.x, r.open_spot[1] - p.y);
    const near = fits.sort((a, b) => far(a) - far(b)).slice(0, 3);
    return ` Open spots on the map (it misses low furniture, so check on arrival): ${near.map((r) => `${r.label} (${r.open_spot.join(', ')}), ${r.open_spot_clearance_m} m free`).join('; ')}.`;
  }

  /** What the agent gets from `observe`. */
  observe() {
    const per = this.perception();
    const p = this.pose();
    const floor = per?.floor ?? null;
    let room: { id: string; label: string } | null = null;
    const rm = p ? this.rooms() : null;
    if (p && rm) {
      const r = rm.roomAt(p.x, p.y);
      if (r) room = { id: r.id, label: r.label };
    }
    const pts = this.points();
    return {
      localized: p !== null && per?.mode === 'localizing',
      perception_mode: per?.mode ?? 'off',
      pose: this.posePayload(p) ?? null,
      position_uncertainty_m: per?.uncertainty() != null ? r2(per.uncertainty()!) : null,
      floor: this.floorLabel(floor),
      room,
      upright: per?.upright() ?? true,
      busy: this.activity,
      robot: {
        kind: this.robotId() === 'g1' ? 'humanoid (Unitree G1)' : 'quadruped (Unitree Go2)',
        radius_m: this.radius(),
        walk_speed_mps: r2(this.maxSpeed()),
        can_climb_stairs: false,
        camera: this.robotId() === 'g1' ? 'head RGB camera, tilted down toward the floor ahead' : 'front RGB camera, level',
      },
      obstacles: this.sectors(pts),
    };
  }

  /** Rooms and doorways from the robot's own map (segmented around operator name pins). */
  listRooms() {
    const per = this.perception();
    const rm = this.rooms();
    if (!rm) return { error: per?.saved ? 'No room names for this map.' : 'The robot is not localized on a saved map.' };
    const fit = 2 * this.radius() + 0.1;
    return {
      floor: this.floorLabel(per?.floor ?? null),
      frame: 'map frame, metres; heading in degrees counter-clockwise from +x',
      source: "Rooms segmented from the robot's own SLAM map around operator name pins. The map shows openings as they were when it was built; it does not know whether a door is open now.",
      rooms: rm.rooms.map((r) => ({ id: r.id, label: r.label, tags: r.tags, open_spot: r.open_spot, area_m2: r.area_m2 })),
      doorways: rm.doorways.map((d) => ({ ...d, fits_robot: d.width_m >= fit })),
      ...(rm.unplaced.length ? { not_on_map: rm.unplaced } : {}),
    };
  }

  /**
   * One frame from the onboard RGB camera, annotated with bearing ticks along
   * the bottom (degrees, + = left), plus the nearest LiDAR / depth return per
   * 10-degree bearing bin across the camera's field of view.
   */
  async look(): Promise<{ image: string; media_type: 'image/jpeg'; info: Record<string, unknown> } | { error: string }> {
    const id = this.robotId();
    const hfov = ROBOTS[id].eye?.hfov;
    if (!hfov) return { error: 'This robot has no camera.' };
    if (this.busy) return { error: 'The robot is moving; look when it stands still.' };
    const blob = await this.capture(512);
    if (!blob) return { error: 'The camera returned no frame.' };
    const bmp = await createImageBitmap(blob);
    const cv = document.createElement('canvas');
    cv.width = bmp.width; cv.height = bmp.height;
    const g = cv.getContext('2d')!;
    g.drawImage(bmp, 0, 0);
    const f = cv.width / 2 / Math.tan((hfov * Math.PI) / 360);
    g.font = '11px sans-serif';
    g.textAlign = 'center';
    for (let b = -Math.floor(hfov / 2 / 15) * 15; b <= hfov / 2; b += 15) {
      const x = cv.width / 2 - f * Math.tan((b * Math.PI) / 180);
      if (x < 16 || x > cv.width - 16) continue;
      g.fillStyle = 'rgba(0,0,0,0.55)';
      g.fillRect(x - 15, cv.height - 15, 30, 15);
      g.fillStyle = '#fff';
      g.fillRect(x - 0.5, cv.height - 22, 1, 7);
      g.fillText(`${b > 0 ? '+' : ''}${b}°`, x, cv.height - 4);
    }
    const data = cv.toDataURL('image/jpeg', 0.72).split(',')[1];
    const half = hfov / 2;
    const bins: { bearing_deg: number; nearest_m: number | null }[] = [];
    const pts = this.points();
    for (let b = -Math.floor(half / 10) * 10; b <= half; b += 10) {
      let m = Infinity;
      for (const [x, y] of pts) {
        const a = (Math.atan2(y, x) * 180) / Math.PI;
        if (Math.abs(a - b) <= 5) m = Math.min(m, Math.hypot(x, y));
      }
      bins.push({ bearing_deg: b, nearest_m: Number.isFinite(m) ? r2(m) : null });
    }
    const p = this.pose();
    return {
      image: data,
      media_type: 'image/jpeg',
      info: {
        pose: this.posePayload(p) ?? null,
        camera: { horizontal_fov_deg: hfov, tilt: id === 'g1' ? 'tilted down about 48 degrees' : 'level' },
        bearing: 'image centre = the robot heading; ticks along the bottom give the bearing in degrees, + = left',
        depth_by_bearing: bins.reverse(),
      },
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

  /**
   * Walk toward something seen in the camera: face `bearing` (degrees, + = left)
   * and walk up to `distance` metres that way, stopping in front of the first
   * obstacle on the line (that obstacle is usually the thing itself).
   */
  approach(bearing: number, distance: number): Promise<MotionResult> {
    const p = this.pose();
    if (!p) return Promise.resolve({ ok: false, outcome: 'not_localized', detail: 'The robot has no pose estimate on its map.' });
    const d = clamp(distance, 0.2, 5);
    const th = p.theta + (clamp(bearing, -90, 90) * Math.PI) / 180;
    this.activity = `Approaching something ${Math.abs(Math.round(bearing))}° ${bearing >= 0 ? 'left' : 'right'}`;
    return this.begin({ kind: 'goto', x: p.x + Math.cos(th) * d, y: p.y + Math.sin(th) * d, tol: 0.2, approach: true }, 15 + d * 6, p);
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
      this.active = { motion, start: this.now, timeout, startPose: p, best: Infinity, bestAt: this.now, blockedSince: -1, ending: null, resolve };
      this.emit();
    });
  }

  private halt(): void {
    this.cmd = { vx: 0, vy: 0, wz: 0 };
    this.robot()?.setVelocityCommand(0, 0, 0);
  }

  /** Stop, then report once the robot is still, so the reported pose is where it really rests. */
  private settle(result: MotionResult, a: Active, pose: Pose2D): void {
    this.halt();
    a.ending = { result, since: this.now, pose, at: this.now };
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
    if (a.ending) {
      const e = a.ending;
      if (now - e.at >= 0.4) {
        const still = Math.hypot(p.x - e.pose.x, p.y - e.pose.y) < 0.03 && Math.abs(wrap(p.theta - e.pose.theta)) < 0.05;
        if (still || now - e.since > 2) {
          if (e.result.outcome === 'stopped_in_front') {
            const d = this.freeAhead(this.points(), false, this.radius() * 0.8);
            e.result.detail = Number.isFinite(d) ? `Standing ${d.toFixed(2)} m from the obstacle ahead.` : 'Stopped for an obstacle that is no longer straight ahead.';
          }
          return this.finish(e.result, a);
        }
        e.pose = p;
        e.at = now;
      }
      return;
    }
    if (now - a.start > a.timeout) {
      this.halt();
      return this.finish({ ok: false, outcome: 'timeout', detail: 'Took too long.' }, a);
    }
    const m = a.motion;
    const radius = this.radius();
    const coast = this.robot()?.stoppingDistance ?? 0;
    let vx = 0, vy = 0, wz = 0;
    /** Angle still to turn: planned controllers (SONIC) steer by it, velocity policies by wz. */
    let headingError: number;

    if (m.kind === 'turn') {
      const err = wrap(m.theta - p.theta);
      headingError = err;
      if (Math.abs(err) < a.best - 0.02) {
        a.best = Math.abs(err);
        a.bestAt = now;
      }
      // Good enough, or as close as this controller gets (it can come to rest a few degrees off).
      if (Math.abs(err) < 0.06 || (Math.abs(err) < 0.17 && now - a.bestAt > 1)) {
        return this.settle({ ok: true, outcome: 'turned' }, a, p);
      }
      wz = clamp(1.6 * err, -0.8, 0.8);
      if (Math.abs(wz) < 0.25) wz = Math.sign(err) * 0.25;
    } else {
      const dx = m.x - p.x, dy = m.y - p.y;
      const dist = Math.hypot(dx, dy);
      // stop early by the coasting distance, but never skip most of a short move
      const planned = Math.hypot(m.x - a.startPose.x, m.y - a.startPose.y);
      if (dist < Math.max(m.tol, Math.min(coast, planned / 2))) {
        if (m.kind === 'goto' && m.approach) {
          const ahead = this.freeAhead(this.points(), false, radius * 0.8);
          return this.settle({ ok: true, outcome: 'walked_full_distance', detail: `Nothing reached yet: the nearest thing straight ahead is ${Number.isFinite(ahead) ? `${ahead.toFixed(2)} m` : 'out of range'} away. Look again before saying you are there.` }, a, p);
        }
        return this.settle({ ok: true, outcome: 'arrived' }, a, p);
      }
      // stall watchdog: must get 0.15 m closer every 6 s
      if (dist < a.best - 0.15) {
        a.best = dist;
        a.bestAt = now;
      } else if (now - a.bestAt > 6) {
        return this.settle({ ok: false, outcome: 'stuck', detail: `No progress for 6 s, ${dist.toFixed(2)} m from the target.` }, a, p);
      }
      const reverse = m.kind === 'walk' && m.reverse;
      const want = Math.atan2(dy, dx) + (reverse ? Math.PI : 0);
      const err = wrap(want - p.theta);
      headingError = err;
      const pts = this.points();
      const free = this.freeAhead(pts, reverse, radius * 0.8);
      const stopAt = radius + 0.12 + coast;
      const facing = Math.abs(err) <= 0.6; // otherwise it turns in place first, which needs no room ahead
      if (facing && free < stopAt && dist > free - 0.05) {
        // stand still; report only if it stays blocked (passing returns, body pitch on start-up)
        if (a.blockedSince < 0) a.blockedSince = now;
        a.bestAt = now; // waiting isn't stalling
        if (m.kind === 'goto' && m.approach && now - a.blockedSince > 0.5) {
          return this.settle({ ok: true, outcome: 'stopped_in_front', detail: '' }, a, p);
        }
        if (now - a.blockedSince > 1.5) {
          return this.settle({ ok: false, outcome: 'blocked', detail: `Obstacle ${free.toFixed(2)} m ${reverse ? 'behind' : 'ahead'}, ${dist.toFixed(2)} m short of the target.` }, a, p);
        }
        this.cmd = { vx: 0, vy: 0, wz: 0 };
        this.robot()?.setVelocityCommand(0, 0, 0);
        return;
      }
      a.blockedSince = -1;
      if (!facing) {
        wz = clamp(1.6 * err, -0.8, 0.8);
      } else {
        // the walking policy stands still below about 0.2 m/s, so never creep slower than MIN_SPEED
        const v = Math.max(MIN_SPEED, Math.min(this.maxSpeed(), 0.9 * dist + 0.08, (free - stopAt) * 0.9));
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
    this.robot()?.setVelocityCommand(this.cmd.vx, this.cmd.vy, this.cmd.wz, headingError);
  }
}
