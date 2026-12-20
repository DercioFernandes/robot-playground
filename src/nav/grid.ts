/**
 * 2D occupancy grid (log-odds), as built by LiDAR SLAM and used by localization.
 *
 * Cells are `res` metres. Each scan ray clears the cells it passes through and
 * marks its end cell (Bresenham). A likelihood field (how close every cell is to
 * an occupied cell) is derived for scan matching and the particle filter.
 *
 * Maps are saved like ROS map_server maps: an image (white free, black occupied,
 * grey unknown) plus a small JSON with resolution and origin, so they can be read
 * back or opened elsewhere.
 */
import type { Pose2D, Scan2D } from './scan2d';

const L_HIT = 0.9;
const L_MISS = -0.4;
const L_MIN = -4;
const L_MAX = 4;
/** Log-odds above this is occupied (two hits), below -L_FREE is free. */
export const L_OCC = 1.2;
const L_FREE = 0.6;

export interface MapMeta {
  format: 'robot-playground/map@1';
  /** m per cell */
  resolution: number;
  /** World position of the lower-left corner of cell (0, 0). */
  origin: [number, number];
  width: number;
  height: number;
  scene: string;
  robot: string;
  floor: string;
  /** Floor height (m) the map was built on. */
  z: number;
  image: string;
  /** How the map was made. */
  source: string;
}

export class OccupancyGrid {
  readonly cells: Float32Array;
  private field: Float32Array | null = null;
  private fieldDirty = true;
  /** Bounding box of touched cells. */
  minX = Infinity;
  minY = Infinity;
  maxX = -Infinity;
  maxY = -Infinity;
  /** Distance (m) the likelihood field reaches. */
  readonly fieldReach = 0.6;

  constructor(
    readonly width: number,
    readonly height: number,
    readonly res: number,
    readonly ox: number,
    readonly oy: number,
  ) {
    this.cells = new Float32Array(width * height);
  }

  /** A square grid of `size` metres centred on (cx, cy). */
  static around(cx: number, cy: number, size: number, res = 0.05): OccupancyGrid {
    const n = Math.ceil(size / res);
    return new OccupancyGrid(n, n, res, cx - (n * res) / 2, cy - (n * res) / 2);
  }

  cellX(x: number): number {
    return Math.floor((x - this.ox) / this.res);
  }
  cellY(y: number): number {
    return Math.floor((y - this.oy) / this.res);
  }
  inside(cx: number, cy: number): boolean {
    return cx >= 0 && cy >= 0 && cx < this.width && cy < this.height;
  }

  private touch(cx: number, cy: number): void {
    if (cx < this.minX) this.minX = cx;
    if (cy < this.minY) this.minY = cy;
    if (cx > this.maxX) this.maxX = cx;
    if (cy > this.maxY) this.maxY = cy;
  }

  /**
   * Add a scan taken at `pose` (map frame). Returns beyond `maxRange` only clear
   * space up to that range: far returns carry the most height/attitude error.
   */
  integrate(scan: Scan2D, pose: Pose2D, maxRange = 10): void {
    const c = Math.cos(pose.theta), s = Math.sin(pose.theta);
    const x0 = this.cellX(pose.x), y0 = this.cellY(pose.y);
    if (!this.inside(x0, y0)) return;
    const W = this.width;
    const g = this.cells;
    // Each cell is updated once per scan: misses first, then hits win.
    const hits: number[] = [];
    const missed = new Set<number>();
    for (let i = 0; i < scan.count; i++) {
      let px = scan.xy[i * 2], py = scan.xy[i * 2 + 1];
      const r = Math.hypot(px, py);
      const far = r > maxRange;
      if (far) {
        px *= maxRange / r;
        py *= maxRange / r;
      }
      const wx = pose.x + c * px - s * py, wy = pose.y + s * px + c * py;
      const x1 = this.cellX(wx), y1 = this.cellY(wy);
      if (!this.inside(x1, y1)) continue;
      // Bresenham from the robot to the cell before the hit.
      let x = x0, y = y0;
      const dx = Math.abs(x1 - x0), dy = -Math.abs(y1 - y0);
      const sx = x0 < x1 ? 1 : -1, sy = y0 < y1 ? 1 : -1;
      let err = dx + dy;
      while (x !== x1 || y !== y1) {
        missed.add(y * W + x);
        const e2 = 2 * err;
        if (e2 >= dy) {
          err += dy;
          x += sx;
        }
        if (e2 <= dx) {
          err += dx;
          y += sy;
        }
      }
      if (far) {
        missed.add(y1 * W + x1);
        continue;
      }
      hits.push(y1 * W + x1);
      this.touch(x1, y1);
    }
    const hitSet = new Set(hits);
    for (const k of missed) if (!hitSet.has(k)) g[k] = Math.max(L_MIN, g[k] + L_MISS);
    for (const k of hitSet) g[k] = Math.min(L_MAX, g[k] + L_HIT);
    this.touch(x0, y0);
    this.fieldDirty = true;
  }

  isOccupied(k: number): boolean {
    return this.cells[k] > L_OCC;
  }

  /**
   * Likelihood field: exp(-d^2 / 2 sigma^2) of the distance d to the nearest
   * occupied cell, 0 beyond `fieldReach`. Recomputed on demand over the mapped box.
   */
  likelihood(sigma = 0.08): Float32Array {
    if (this.field && !this.fieldDirty) return this.field;
    const W = this.width, H = this.height;
    const f = (this.field ??= new Float32Array(W * H));
    f.fill(0);
    if (this.maxX < this.minX) return f;
    const reach = Math.ceil(this.fieldReach / this.res);
    const x0 = Math.max(0, this.minX - reach), x1 = Math.min(W - 1, this.maxX + reach);
    const y0 = Math.max(0, this.minY - reach), y1 = Math.min(H - 1, this.maxY + reach);
    const bw = x1 - x0 + 1, bh = y1 - y0 + 1;
    // Chamfer (3-4) distance transform in cell units * 3.
    const INF = 1e9;
    const d = new Float32Array(bw * bh);
    for (let y = 0; y < bh; y++)
      for (let x = 0; x < bw; x++) d[y * bw + x] = this.cells[(y + y0) * W + x + x0] > L_OCC ? 0 : INF;
    for (let y = 0; y < bh; y++)
      for (let x = 0; x < bw; x++) {
        const i = y * bw + x;
        let v = d[i];
        if (x > 0) v = Math.min(v, d[i - 1] + 3);
        if (y > 0) {
          v = Math.min(v, d[i - bw] + 3);
          if (x > 0) v = Math.min(v, d[i - bw - 1] + 4);
          if (x < bw - 1) v = Math.min(v, d[i - bw + 1] + 4);
        }
        d[i] = v;
      }
    for (let y = bh - 1; y >= 0; y--)
      for (let x = bw - 1; x >= 0; x--) {
        const i = y * bw + x;
        let v = d[i];
        if (x < bw - 1) v = Math.min(v, d[i + 1] + 3);
        if (y < bh - 1) {
          v = Math.min(v, d[i + bw] + 3);
          if (x < bw - 1) v = Math.min(v, d[i + bw + 1] + 4);
          if (x > 0) v = Math.min(v, d[i + bw - 1] + 4);
        }
        d[i] = v;
      }
    const k = (this.res / 3) ** 2 / (2 * sigma * sigma);
    const cut = (reach * 3) ** 2;
    for (let y = 0; y < bh; y++)
      for (let x = 0; x < bw; x++) {
        const v = d[y * bw + x];
        const v2 = v * v;
        f[(y + y0) * W + x + x0] = v2 < cut ? Math.exp(-v2 * k) : 0;
      }
    this.fieldDirty = false;
    return f;
  }

  /** Occupied-cell count, for "is there enough map to match against". */
  occupiedCount(): number {
    let n = 0;
    for (let i = 0; i < this.cells.length; i++) if (this.cells[i] > L_OCC) n++;
    return n;
  }

  /** Cropped grey image: 0 occupied, 254 free, 205 unknown (map_server colours). */
  toImage(margin = 10): { pixels: Uint8ClampedArray<ArrayBuffer>; width: number; height: number; origin: [number, number] } {
    const x0 = Math.max(0, this.minX - margin), y0 = Math.max(0, this.minY - margin);
    const x1 = Math.min(this.width - 1, this.maxX + margin), y1 = Math.min(this.height - 1, this.maxY + margin);
    const w = Math.max(1, x1 - x0 + 1), h = Math.max(1, y1 - y0 + 1);
    const px = new Uint8ClampedArray(w * h * 4);
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++) {
        const v = this.cells[(y + y0) * this.width + x + x0];
        const grey = v > L_OCC ? 0 : v < -L_FREE ? 254 : 205;
        // image rows run top-down: flip y
        const o = ((h - 1 - y) * w + x) * 4;
        px[o] = px[o + 1] = px[o + 2] = grey;
        px[o + 3] = 255;
      }
    return { pixels: px, width: w, height: h, origin: [this.ox + x0 * this.res, this.oy + y0 * this.res] };
  }

  /** Grid from a saved image (RGBA, top-down rows) and its metadata. */
  static fromImage(pixels: Uint8ClampedArray, meta: MapMeta): OccupancyGrid {
    const g = new OccupancyGrid(meta.width, meta.height, meta.resolution, meta.origin[0], meta.origin[1]);
    for (let y = 0; y < meta.height; y++)
      for (let x = 0; x < meta.width; x++) {
        const grey = pixels[((meta.height - 1 - y) * meta.width + x) * 4];
        const k = y * meta.width + x;
        g.cells[k] = grey < 100 ? L_MAX : grey > 230 ? L_MIN : 0;
        if (grey < 100) g.touch(x, y);
      }
    return g;
  }
}
