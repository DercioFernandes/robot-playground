/**
 * Navigation costmap, in the spirit of ROS costmap_2d:
 *
 *  - static layer: the robot's saved occupancy map (walls and furniture it saw
 *    while mapping). Unknown cells are not driveable: the robot only plans
 *    through space it has seen to be free.
 *  - obstacle layer: live LiDAR returns marked on top, and cleared again by
 *    later rays that pass through them (things that moved, or that the map
 *    missed). Marks also expire after `obstacleTtl` seconds without a hit.
 *  - inflation: distance to the nearest obstacle. Closer than the robot's
 *    radius is lethal; out to `inflation` the cost falls off, so paths keep
 *    to the middle of corridors and doorways.
 *
 * Everything is in the map frame and uses only the robot's map, scans and
 * pose estimate.
 */
import type { OccupancyGrid } from './grid';
import { L_OCC } from './grid';
import type { Pose2D, Scan2D } from './scan2d';

export interface CostmapParams {
  /** Robot radius (m): centre closer than this to an obstacle collides. */
  radius: number;
  /** Cost reaches zero this far (m) from an obstacle. */
  inflation: number;
  /** Live returns are marked out to this range (m). */
  obstacleRange: number;
  /** Seconds a live mark lasts without being seen again. */
  obstacleTtl: number;
}

export const LETHAL = 255;
const FREE_LOGODDS = -0.6;

export class Costmap {
  readonly width: number;
  readonly height: number;
  readonly res: number;
  readonly ox: number;
  readonly oy: number;
  /** 1 = known free in the static map. */
  private readonly known: Uint8Array;
  /** 1 = obstacle in the static map. */
  private readonly staticObs: Uint8Array;
  /**
   * Live obstacle layers, one per sensor. A sensor only clears its own marks:
   * the head LiDAR's rays pass over a low table the depth camera sees, and
   * must not erase it (the 2D version of a voxel layer).
   */
  private readonly layers: LiveLayer[] = [];
  /** Distance (m) to the nearest obstacle, static or live. */
  readonly dist: Float32Array;
  /** 0..254 traversal cost, LETHAL for blocked or unknown. */
  readonly cost: Uint8Array;
  private dirty = true;
  /** Bumped each time costs are recomputed (for redraws). */
  version = 0;

  constructor(
    readonly grid: OccupancyGrid,
    readonly params: CostmapParams,
  ) {
    this.width = grid.width;
    this.height = grid.height;
    this.res = grid.res;
    this.ox = grid.ox;
    this.oy = grid.oy;
    const n = this.width * this.height;
    this.known = new Uint8Array(n);
    this.staticObs = new Uint8Array(n);
    this.dist = new Float32Array(n);
    this.cost = new Uint8Array(n);
    for (let k = 0; k < n; k++) {
      const v = grid.cells[k];
      if (v > L_OCC) this.staticObs[k] = 1;
      else if (v < FREE_LOGODDS) this.known[k] = 1;
    }
    this.update();
  }

  cellX(x: number): number {
    return Math.floor((x - this.ox) / this.res);
  }
  cellY(y: number): number {
    return Math.floor((y - this.oy) / this.res);
  }
  index(x: number, y: number): number {
    const cx = this.cellX(x), cy = this.cellY(y);
    return cx < 0 || cy < 0 || cx >= this.width || cy >= this.height ? -1 : cy * this.width + cx;
  }
  centre(k: number): [number, number] {
    const cx = k % this.width, cy = (k - cx) / this.width;
    return [this.ox + (cx + 0.5) * this.res, this.oy + (cy + 0.5) * this.res];
  }
  isKnown(k: number): boolean {
    return this.known[k] === 1;
  }
  /** A live obstacle (seen at least twice by some sensor) is at cell k. */
  isLive(k: number): boolean {
    for (const l of this.layers) if (l.blocks(k)) return true;
    return false;
  }
  /** Live cells seen, all sensors (some may not block yet). */
  get liveObstacles(): number {
    let n = 0;
    for (const l of this.layers) n += l.count;
    return n;
  }

  private layer(source: number): LiveLayer {
    while (this.layers.length <= source) this.layers.push(new LiveLayer(this.width * this.height));
    return this.layers[source];
  }

  /**
   * Add a scan from sensor `source`, taken at `pose` (map frame, robot's
   * estimate). Returns within `obstacleRange` that don't land on a known static
   * obstacle are marked; each ray clears this sensor's marks it passes through.
   */
  addScan(scan: Scan2D, pose: Pose2D, now: number, source = 0): void {
    const { obstacleRange, obstacleTtl } = this.params;
    const L = this.layer(source);
    const W = this.width;
    const c = Math.cos(pose.theta), s = Math.sin(pose.theta);
    const x0 = this.cellX(pose.x), y0 = this.cellY(pose.y);
    if (x0 < 0 || y0 < 0 || x0 >= W || y0 >= this.height) return;
    let changed = false;
    const marks: number[] = [];
    for (let i = 0; i < scan.count; i++) {
      let px = scan.xy[i * 2], py = scan.xy[i * 2 + 1];
      const r = Math.hypot(px, py);
      const far = r > obstacleRange;
      if (far) {
        px *= obstacleRange / r;
        py *= obstacleRange / r;
      }
      const x1 = this.cellX(pose.x + c * px - s * py), y1 = this.cellY(pose.y + s * px + c * py);
      if (x1 < 0 || y1 < 0 || x1 >= W || y1 >= this.height) continue;
      // clear along the ray, stopping one cell short of the return
      let x = x0, y = y0;
      const dx = Math.abs(x1 - x0), dy = -Math.abs(y1 - y0);
      const sx = x0 < x1 ? 1 : -1, sy = y0 < y1 ? 1 : -1;
      let err = dx + dy;
      while (x !== x1 || y !== y1) {
        const e2 = 2 * err;
        if (e2 >= dy) {
          err += dy;
          x += sx;
        }
        if (e2 <= dx) {
          err += dx;
          y += sy;
        }
        if (x === x1 && y === y1) break;
        if (L.clear(y * W + x)) changed = true;
      }
      if (!far) marks.push(y1 * W + x1);
    }
    for (const k of new Set(marks)) {
      if (this.nearStatic(k)) continue; // already in the map
      if (L.mark(k, now)) changed = true;
    }
    if (L.expire(now, obstacleTtl)) changed = true;
    if (changed) this.dirty = true;
  }

  /** A static obstacle within two cells (map and scan disagree by up to ~10 cm). */
  private nearStatic(k: number): boolean {
    const W = this.width;
    const cx = k % W, cy = (k - cx) / W;
    for (let dy = -2; dy <= 2; dy++)
      for (let dx = -2; dx <= 2; dx++) {
        const x = cx + dx, y = cy + dy;
        if (x >= 0 && y >= 0 && x < W && y < this.height && this.staticObs[y * W + x]) return true;
      }
    return false;
  }

  /** Forget all live marks. */
  clearLive(): void {
    for (const l of this.layers) l.reset();
    this.dirty = true;
  }

  /** Recompute distances and costs if anything changed. */
  update(): void {
    if (!this.dirty) return;
    this.dirty = false;
    const W = this.width, H = this.height;
    const d = this.dist;
    const INF = 1e9;
    for (let k = 0; k < d.length; k++) d[k] = this.staticObs[k] ? 0 : INF;
    for (const l of this.layers) for (const k of l.cells) if (l.blocks(k)) d[k] = 0;
    // chamfer 3-4 distance transform (units of res/3)
    for (let y = 0; y < H; y++)
      for (let x = 0; x < W; x++) {
        const i = y * W + x;
        let v = d[i];
        if (v === 0) continue;
        if (x > 0) v = Math.min(v, d[i - 1] + 3);
        if (y > 0) {
          v = Math.min(v, d[i - W] + 3);
          if (x > 0) v = Math.min(v, d[i - W - 1] + 4);
          if (x < W - 1) v = Math.min(v, d[i - W + 1] + 4);
        }
        d[i] = v;
      }
    for (let y = H - 1; y >= 0; y--)
      for (let x = W - 1; x >= 0; x--) {
        const i = y * W + x;
        let v = d[i];
        if (v === 0) continue;
        if (x < W - 1) v = Math.min(v, d[i + 1] + 3);
        if (y < H - 1) {
          v = Math.min(v, d[i + W] + 3);
          if (x < W - 1) v = Math.min(v, d[i + W + 1] + 4);
          if (x > 0) v = Math.min(v, d[i + W - 1] + 4);
        }
        d[i] = v;
      }
    const { radius, inflation } = this.params;
    const span = Math.max(1e-3, inflation - radius);
    for (let k = 0; k < d.length; k++) {
      const m = (d[k] * this.res) / 3;
      d[k] = m;
      if (!this.known[k] || m < radius) this.cost[k] = LETHAL;
      else if (m >= inflation) this.cost[k] = 0;
      else this.cost[k] = Math.round(253 * Math.pow(1 - (m - radius) / span, 2));
    }
    this.version++;
  }
}

/** One sensor's live marks: when each cell was last hit, and how many times in a row. */
class LiveLayer {
  private readonly seen: Float32Array;
  private readonly hits: Uint8Array;
  /** Marked cells (for fast iteration). */
  readonly cells = new Set<number>();

  constructor(n: number) {
    this.seen = new Float32Array(n).fill(-1);
    this.hits = new Uint8Array(n);
  }

  get count(): number {
    return this.cells.size;
  }

  blocks(k: number): boolean {
    return this.hits[k] >= 2;
  }

  /** Returns true if the cell now blocks for the first time. */
  mark(k: number, now: number): boolean {
    this.seen[k] = now;
    this.cells.add(k);
    if (this.hits[k] < 255) this.hits[k]++;
    return this.hits[k] === 2;
  }

  /** Returns true if a blocking cell was cleared. */
  clear(k: number): boolean {
    if (this.seen[k] < 0) return false;
    const was = this.hits[k] >= 2;
    this.seen[k] = -1;
    this.hits[k] = 0;
    this.cells.delete(k);
    return was;
  }

  expire(now: number, ttl: number): boolean {
    let changed = false;
    for (const k of this.cells) if (now - this.seen[k] > ttl && this.clear(k)) changed = true;
    return changed;
  }

  reset(): void {
    for (const k of this.cells) {
      this.seen[k] = -1;
      this.hits[k] = 0;
    }
    this.cells.clear();
  }
}
