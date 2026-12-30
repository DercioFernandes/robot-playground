/**
 * Collision guard for manual (keyboard / joystick) driving.
 *
 * A person driving by hand will walk the robot into walls. The blind flat policy
 * just stalls there; the perceptive G1 FPM policy keeps stepping and falls. Real
 * robots ship a "safe teleop" layer for this; this is ours. It scales the
 * forward / sideways command down as the body approaches something in the
 * direction of travel, so the robot comes to a stand short of it. Turning is
 * never limited, and a command away from the obstacle is never limited, so the
 * user cannot be locked in.
 *
 * Inputs are the robot's own sensors and estimates only (realism rule): the
 * LiDAR and depth-camera returns in their sensor frames, placed with encoder
 * kinematics, the attitude filter and odometry, exactly as the 2D scans are
 * (src/nav/scan2d.ts). No simulator truth.
 *
 * Stairs must stay walkable, and a flight of steps ahead is "something in the
 * way" to a 2D scan. So the guard does not use the 2D scans; it looks at the
 * returns in 3D and calls a 10 cm column an obstacle only when it is a tall
 * vertical structure:
 *  - span: the returns in one column cover more than `minSpan` vertically
 *    (a wall, a cabinet front, a table leg). A stair column holds one riser at
 *    most (treads are wider than the column), so its span is the rise, about
 *    0.2 m. This test needs no floor estimate, so it is not fooled by the feet
 *    standing on different steps.
 *  - envelope (G1 only): a return at torso height (below 1.15 m) that is above a
 *    43 deg slope from the feet (`env`). Catches table tops and counters whose
 *    front face is too thin for the span test. A stair (38-42 deg) stays under it
 *    with margin.
 * Drops are not this guard's job: returns more than 0.3 m below the feet are
 * ignored, so a descending flight is never blocked.
 */
import type { Lidar } from './lidar';
import type { SensorSuite } from './sensors';
import type { V3 } from './estimation';

export interface GuardSpec {
  /** Body extent from the IMU (m): ahead, behind, half-width. Includes swinging feet and arms. */
  front: number;
  back: number;
  halfWidth: number;
  /** Clearance to keep at a stand (m), ahead / behind and sideways. Side-stepping is slow and the
   * operator uses it to line up in narrow places (a stair flight is 0.95 m wide), so its margin is smaller. */
  margin: number;
  sideMargin: number;
  /** Allowed speed = (free distance - margin) / tau (s): a velocity-dependent stopping distance. */
  tau: number;
  /** A column whose returns span this much vertically (m) is an obstacle. */
  minSpan: number;
  /** Ignore returns higher than this above the feet (m): the robot walks under them. */
  top: number;
  /**
   * Envelope test: returns above env.min + tan(env.deg) * distance and below env.max (m,
   * above the feet). env.max stays well under the head: walking down a flight the floor
   * ahead is lower than the feet, so the ceiling over the lower steps looks low from the top.
   */
  env?: { min: number; deg: number; max: number };
}

export const GUARD_SPECS: Record<string, GuardSpec> = {
  // Unitree G1: 0.45 m shoulders, feet swing ~0.2 m ahead of the pelvis IMU, 1.32 m tall
  // (so `top` 1.4: it walks under a stair opening's slab edge with ~0.1 m to spare).
  g1: { front: 0.2, back: 0.2, halfWidth: 0.22, margin: 0.15, sideMargin: 0.06, tau: 0.6, minSpan: 0.35, top: 1.4, env: { min: 0.5, deg: 43, max: 1.15 } },
  // Unitree Go2: body 0.70 x 0.31 m, 0.4 m tall standing; walks under anything higher than ~0.5 m.
  // minSpan 0.4: climbing onto a step it pitches up ~20 deg fast, and the attitude lag smears a
  // 0.2 m riser over ~0.33 m in one L1 sweep. A wall still spans floor to `top` (0.55 m).
  go2: { front: 0.38, back: 0.36, halfWidth: 0.18, margin: 0.12, sideMargin: 0.06, tau: 0.5, minSpan: 0.4, top: 0.55 },
};

export interface GuardMount {
  body: number;
  pos: V3;
  pitch: number;
}

const CELL = 0.1;
const RANGE = 2.5; // only returns this close (m, horizontal) matter
const DROP = 0.3; // ignore returns this far below the feet (m)
const STALE = 0.5; // drop a sensor's obstacles this long after its last sweep (s, sim time)
const MEMORY = 15; // remember obstacle columns this long (s, sim time)

interface Col {
  zmin: number;
  zmax: number;
  n: number;
  env: number;
  sx: number;
  sy: number;
}

/** One sensor's returns, binned into odometry-frame columns over a sweep. */
class Binner {
  private cols = new Map<number, Col>();
  /** Remembered obstacle columns by cell key: odometry-frame position, last seen (sim s). */
  private memory = new Map<number, { x: number; y: number; t: number; hits: number }>();
  /** Obstacle columns (mean of their returns, odometry frame), interleaved: the memory after the last sweep. */
  obstacles = new Float32Array(0);
  stamp = -1;

  constructor(
    private readonly sensors: SensorSuite,
    private readonly mount: GuardMount,
    private readonly spec: GuardSpec,
  ) {}

  add(pts: Float32Array, count: number): void {
    const s = this.sensors;
    const { R: M, t } = s.mountInImu(this.mount.body, this.mount.pos, this.mount.pitch);
    const A = s.imuToOdomRotation();
    const floor = s.floorBelowImu();
    const ox = s.odom.x, oy = s.odom.y, oz = s.odom.z;
    const sp = this.spec;
    const tanEnv = sp.env ? Math.tan((sp.env.deg * Math.PI) / 180) : 0;
    for (let i = 0; i < count; i++) {
      const px = pts[i * 3], py = pts[i * 3 + 1], pz = pts[i * 3 + 2];
      const ix = M[0] * px + M[1] * py + M[2] * pz + t[0];
      const iy = M[3] * px + M[4] * py + M[5] * pz + t[1];
      const iz = M[6] * px + M[7] * py + M[8] * pz + t[2];
      const wx = A[0] * ix + A[1] * iy + A[2] * iz;
      const wy = A[3] * ix + A[4] * iy + A[5] * iz;
      const wz = A[6] * ix + A[7] * iy + A[8] * iz;
      const d = Math.hypot(wx, wy);
      if (d > RANGE || d < 0.1) continue;
      const h = wz - floor;
      if (h < -DROP || h > sp.top) continue;
      const gx = ox + wx, gy = oy + wy, z = oz + wz;
      const key = (Math.round(gx / CELL) + 32768) * 65536 + (Math.round(gy / CELL) + 32768);
      let c = this.cols.get(key);
      if (!c) this.cols.set(key, (c = { zmin: z, zmax: z, n: 0, env: 0, sx: 0, sy: 0 }));
      c.n++;
      c.sx += gx;
      c.sy += gy;
      if (z < c.zmin) c.zmin = z;
      if (z > c.zmax) c.zmax = z;
      if (sp.env && h > sp.env.min + tanEnv * d && h < sp.env.max) c.env++;
    }
  }

  /**
   * Close a sweep. Obstacle columns go into a short memory (MEMORY s, odometry frame,
   * like a local costmap), because the sensors do not see all round: the head D435
   * looks forward, and the MID-360 sees nothing lower than ~1 m near the robot, so a
   * chair the robot walked past is invisible once it is behind. A column counts once two
   * sweeps have called it an obstacle (one-sweep artifacts, e.g. a riser smeared by a fast
   * pitch, would otherwise stick). It is forgotten when this sensor sees it again and it
   * is not an obstacle, when it is under the robot's own body (odometry drift), when it
   * is out of range, or when it gets old.
   */
  endSweep(stamp: number, valid: boolean): void {
    const mem = this.memory;
    if (!valid) mem.clear();
    else {
      for (const [key, c] of this.cols) {
        if (c.n < 3) continue;
        if (c.zmax - c.zmin >= this.spec.minSpan || c.env >= 2) {
          const m = mem.get(key);
          mem.set(key, { x: c.sx / c.n, y: c.sy / c.n, t: stamp, hits: (m?.hits ?? 0) + 1 });
        } else mem.delete(key);
      }
      const o = this.sensors.odom, sp = this.spec;
      const co = Math.cos(o.yaw), so = Math.sin(o.yaw);
      for (const [key, m] of mem) {
        const dx = m.x - o.x, dy = m.y - o.y;
        const px = co * dx + so * dy, py = -so * dx + co * dy;
        const inBody = px < sp.front && px > -sp.back && Math.abs(py) < sp.halfWidth;
        if (inBody || stamp - m.t > MEMORY || Math.hypot(dx, dy) > RANGE + 0.5) mem.delete(key);
      }
    }
    this.cols.clear();
    const out: number[] = [];
    for (const m of mem.values()) if (m.hits >= 2) out.push(m.x, m.y);
    this.obstacles = Float32Array.from(out);
    this.stamp = stamp;
  }

  reset(): void {
    this.cols.clear();
    this.memory.clear();
    this.obstacles = new Float32Array(0);
    this.stamp = -1;
  }
}

export interface GuardState {
  /** The last command was scaled down. */
  limiting: boolean;
  /** Scale applied to the planar command (1 = untouched). */
  scale: number;
  /** Free distance ahead of the body in the direction of travel (m), or null when nothing is in the lane. */
  free: number | null;
  /** Obstacle columns currently known (all sensors). */
  obstacles: number;
  /** The obstacle column that set `free` (robot frame, m), or null. */
  at: [number, number] | null;
}

export class CollisionGuard {
  readonly spec: GuardSpec;
  private readonly binners: Binner[] = [];
  private readonly unhook: (() => void)[] = [];
  state: GuardState = { limiting: false, scale: 1, free: null, obstacles: 0, at: null };

  constructor(
    private readonly sensors: SensorSuite,
    spec: GuardSpec,
  ) {
    this.spec = spec;
  }

  /** Listen to a sensor's returns (chained after whatever is already listening). */
  attach(sensor: Lidar, mount: GuardMount): void {
    const b = new Binner(this.sensors, mount, this.spec);
    this.binners.push(b);
    const prevPoints = sensor.onPoints, prevSweep = sensor.onSweep;
    sensor.onPoints = (p, n) => {
      prevPoints?.(p, n);
      b.add(p, n);
    };
    sensor.onSweep = (s) => {
      prevSweep?.(s);
      b.endSweep(s.stamp, this.upright());
    };
    this.unhook.push(() => {
      sensor.onPoints = prevPoints;
      sensor.onSweep = prevSweep;
    });
  }

  /** The attitude estimate says the robot is upright: a tilted robot's returns are garbage. */
  private upright(): boolean {
    return -this.sensors.gravity[2] > 0.85;
  }

  private fresh(b: Binner, now: number): boolean {
    return b.stamp >= 0 && now - b.stamp <= STALE && now >= b.stamp - 0.05;
  }

  /** The operator put the robot somewhere else: forget what was around it. */
  reset(): void {
    for (const b of this.binners) b.reset();
    this.state = { limiting: false, scale: 1, free: null, obstacles: 0, at: null };
  }

  dispose(): void {
    for (const u of this.unhook) u();
    this.unhook.length = 0;
    this.binners.length = 0;
  }

  /**
   * Limit a command [vx, vy, wz] (body frame) in place. `now` is sim time (s);
   * `extraStop` (m) is how far the active controller coasts after a stop command.
   * Forward and sideways are limited on their own first, so a diagonal push into a
   * wall slides along it; if neither is held back, the combined direction is checked
   * too (a corner or post that only the diagonal path meets).
   */
  filter(cmd: Float64Array, now: number, extraStop = 0): void {
    const vx = cmd[0], vy = cmd[1];
    let total = 0;
    for (const b of this.binners) if (this.fresh(b, now)) total += b.obstacles.length / 2;
    if (Math.hypot(vx, vy) < 0.02 || total === 0) {
      this.state = { limiting: false, scale: 1, free: null, obstacles: total, at: null };
      return;
    }
    const fx = vx !== 0 && vy !== 0 ? this.limit(vx, 0, now, extraStop) : null;
    const fy = vx !== 0 && vy !== 0 ? this.limit(0, vy, now, extraStop) : null;
    const ax = fx ? vx * fx.scale : vx, ay = fy ? vy * fy.scale : vy;
    // Once an axis is held back it is sliding along that obstacle: the rate of closing
    // in on it is already bounded, so the diagonal lane would only brake it twice.
    const sliding = (fx && fx.scale < 1) || (fy && fy.scale < 1);
    const f = sliding ? { scale: 1, free: null, at: null } : this.limit(ax, ay, now, extraStop);
    cmd[0] = ax * f.scale;
    cmd[1] = ay * f.scale;
    const speed = Math.hypot(vx, vy);
    const scale = Math.hypot(cmd[0], cmd[1]) / speed;
    let best: { free: number | null; at: [number, number] | null } = { free: null, at: null };
    for (const r of [f, fx, fy]) if (r && r.free !== null && (best.free === null || r.free < best.free)) best = r;
    this.state = { limiting: scale < 0.999, scale, free: best.free, obstacles: total, at: best.at };
  }

  /** Allowed fraction of the planar command (vx, vy), and the free distance in its lane. */
  private limit(vx: number, vy: number, now: number, extraStop: number): { scale: number; free: number | null; at: [number, number] | null } {
    const speed = Math.hypot(vx, vy);
    if (speed < 0.02) return { scale: 1, free: null, at: null };
    const sp = this.spec;
    const ux = vx / speed, uy = vy / speed;
    // Body rectangle seen along / across the direction of travel.
    const lon = ux >= 0 ? sp.front : sp.back;
    const reach = Math.abs(ux) * lon + Math.abs(uy) * sp.halfWidth;
    const half = Math.abs(uy) * Math.max(sp.front, sp.back) + Math.abs(ux) * sp.halfWidth + 0.04;
    const o = this.sensors.odom;
    const c = Math.cos(o.yaw), s = Math.sin(o.yaw);
    let free = Infinity;
    let at: [number, number] | null = null;
    for (const b of this.binners) {
      if (!this.fresh(b, now)) continue;
      const xy = b.obstacles;
      for (let i = 0; i < xy.length; i += 2) {
        const dx = xy[i] - o.x, dy = xy[i + 1] - o.y;
        const px = c * dx + s * dy, py = -s * dx + c * dy; // robot frame, now
        const along = px * ux + py * uy;
        if (along <= 0) continue;
        const across = Math.abs(-px * uy + py * ux);
        if (across > half) continue;
        const f = along - reach;
        if (f < free) {
          free = f;
          at = [px, py];
        }
      }
    }
    if (free === Infinity) return { scale: 1, free: null, at: null };
    const margin = Math.abs(ux) * sp.margin + Math.abs(uy) * sp.sideMargin;
    const allowed = Math.max(0, free - margin - extraStop) / sp.tau;
    return { scale: Math.min(1, allowed / speed), free, at };
  }
}
