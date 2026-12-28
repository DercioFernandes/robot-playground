/**
 * Rooms and doorways taken from the robot's own SLAM map.
 *
 * A real deployment: the robot maps the building, then an operator drops one
 * name pin per room on that map ("Kitchen" here). Everything else comes from the
 * map itself:
 *  - room extents: marker-controlled watershed on the free-space distance
 *    transform (the classic room-segmentation method). Floods grow from each pin
 *    through open space first, so they meet at the narrow places: doorways.
 *  - doorways: where two rooms' cells touch. Their position and clear width come
 *    from the map; whether a door is open right now does not (a door that was
 *    shut while mapping is just wall, and one shut since is only found by the
 *    robot's sensors or camera).
 *
 * No scene geometry, no hand-drawn polygons, no door states.
 */
import type { OccupancyGrid } from '../nav/grid';
import { baseUrl } from '../sim/mujoco';

export interface RoomPin {
  id: string;
  label: string;
  point: [number, number];
  tags: string[];
}

export interface LabelsDoc {
  format: 'robot-playground/labels@1';
  scene: string;
  source: string;
  floor_labels?: Record<string, string>;
  floors: Record<string, RoomPin[]>;
}

export interface MapRoom {
  id: string;
  label: string;
  tags: string[];
  /** Most open spot in the room (largest clearance from walls), map frame. */
  open_spot: [number, number];
  /** Distance from that spot to the nearest thing on the map (m). */
  open_spot_clearance_m: number;
  area_m2: number;
}

export interface MapDoorway {
  between: [string, string];
  point: [number, number];
  /** Clear width of the opening on the map (m). */
  width_m: number;
  /** A point ~0.6 m into each room, lined up with the opening. */
  approach: Record<string, [number, number]>;
}

const labelsCache = new Map<string, Promise<LabelsDoc | null>>();

export function loadLabels(scene: string): Promise<LabelsDoc | null> {
  let p = labelsCache.get(scene);
  if (!p) {
    p = fetch(baseUrl(`sim/scenes/${scene}/labels.json`))
      .then((r) => (r.ok ? (r.json() as Promise<LabelsDoc>) : null))
      .catch(() => null);
    labelsCache.set(scene, p);
  }
  return p;
}

const r2 = (v: number) => Math.round(v * 100) / 100;

export class RoomMap {
  /** Room index per cell (-1 = not free / not reached). */
  private readonly label: Int16Array;
  readonly rooms: MapRoom[] = [];
  readonly doorways: MapDoorway[] = [];
  /** Pins that could not be placed on free map space. */
  readonly unplaced: string[] = [];
  /** Pin id per room index. */
  private readonly pinIds: string[] = [];

  constructor(
    private readonly grid: OccupancyGrid,
    pins: RoomPin[],
  ) {
    const W = grid.width, H = grid.height, N = W * H, res = grid.res;
    const free = new Uint8Array(N);
    for (let k = 0; k < N; k++) free[k] = grid.cells[k] < -0.3 ? 1 : 0;

    // Distance (cells) from each free cell to the nearest non-free cell: 3-4 chamfer.
    const INF = 1e9;
    const d = new Float32Array(N);
    for (let k = 0; k < N; k++) d[k] = free[k] ? INF : 0;
    for (let y = 0; y < H; y++)
      for (let x = 0; x < W; x++) {
        const k = y * W + x;
        if (!d[k]) continue;
        let v = d[k];
        if (x > 0) v = Math.min(v, d[k - 1] + 3);
        if (y > 0) {
          v = Math.min(v, d[k - W] + 3);
          if (x > 0) v = Math.min(v, d[k - W - 1] + 4);
          if (x < W - 1) v = Math.min(v, d[k - W + 1] + 4);
        }
        d[k] = v;
      }
    for (let y = H - 1; y >= 0; y--)
      for (let x = W - 1; x >= 0; x--) {
        const k = y * W + x;
        if (!d[k]) continue;
        let v = d[k];
        if (x < W - 1) v = Math.min(v, d[k + 1] + 3);
        if (y < H - 1) {
          v = Math.min(v, d[k + W] + 3);
          if (x < W - 1) v = Math.min(v, d[k + W + 1] + 4);
          if (x > 0) v = Math.min(v, d[k + W - 1] + 4);
        }
        d[k] = v;
      }
    for (let k = 0; k < N; k++) d[k] = Math.min(d[k], 1e6) / 3; // cells

    // Seeds: each pin, snapped to the most open free cell within 1 m (pins are
    // dropped by hand, so they may land on furniture or a wall pixel).
    const label = new Int16Array(N).fill(-1);
    this.label = label;
    const heap = new MaxHeap(N);
    const placed: RoomPin[] = [];
    const reach = Math.round(1.0 / res);
    for (const pin of pins) {
      const cx = grid.cellX(pin.point[0]), cy = grid.cellY(pin.point[1]);
      let best = -1, bestScore = -Infinity;
      for (let dy = -reach; dy <= reach; dy++)
        for (let dx = -reach; dx <= reach; dx++) {
          const x = cx + dx, y = cy + dy;
          if (x < 0 || y < 0 || x >= W || y >= H) continue;
          const k = y * W + x;
          if (!free[k] || label[k] >= 0) continue;
          const score = Math.min(d[k], 30) - Math.hypot(dx, dy) * 0.2;
          if (score > bestScore) { bestScore = score; best = k; }
        }
      if (best < 0) { this.unplaced.push(pin.label); continue; }
      label[best] = placed.length;
      placed.push(pin);
      this.pinIds.push(pin.id);
      heap.push(best, 1e6);
    }

    // Watershed: flood open space first; fronts meet at narrow passages.
    const nb = [1, -1, W, -W];
    while (heap.size) {
      const k = heap.pop();
      const l = label[k];
      const x = k % W;
      for (const o of nb) {
        const j = k + o;
        if (j < 0 || j >= N || (o === 1 && x === W - 1) || (o === -1 && x === 0)) continue;
        if (!free[j] || label[j] >= 0) continue;
        label[j] = l;
        heap.push(j, d[j]);
      }
    }

    // Rooms: area and the most open spot.
    const area = new Array(placed.length).fill(0);
    const open = new Array(placed.length).fill(-1);
    for (let k = 0; k < N; k++) {
      const l = label[k];
      if (l < 0) continue;
      area[l]++;
      if (open[l] < 0 || d[k] > d[open[l]]) open[l] = k;
    }
    placed.forEach((p, i) => {
      if (!area[i]) return;
      this.rooms.push({ id: p.id, label: p.label, tags: p.tags, open_spot: this.world(open[i]), open_spot_clearance_m: Math.round(d[open[i]] * res * 10) / 10, area_m2: Math.round(area[i] * res * res * 10) / 10 });
    });

    // Doorways: clusters of cells where two rooms touch.
    const pairCells = new Map<string, number[]>();
    for (let k = 0; k < N; k++) {
      const a = label[k];
      if (a < 0) continue;
      const x = k % W;
      for (const o of [1, W]) {
        const j = k + o;
        if (j >= N || (o === 1 && x === W - 1)) continue;
        const b = label[j];
        if (b < 0 || b === a) continue;
        const key = a < b ? `${a},${b}` : `${b},${a}`;
        let list = pairCells.get(key);
        if (!list) pairCells.set(key, (list = []));
        list.push(k, j);
      }
    }
    for (const [key, cells] of pairCells) {
      const [a, b] = key.split(',').map(Number);
      const found: MapDoorway[] = [];
      for (const cluster of clusters(cells, W)) {
        let peak = cluster[0];
        for (const k of cluster) if (d[k] > d[peak]) peak = k;
        const width = 2 * d[peak] * res;
        if (cluster.length < 4 || width < 0.35) continue; // map noise, not a passage
        // Side centroids give the direction through the opening.
        const side = (l: number) => {
          let sx = 0, sy = 0, n = 0;
          for (const k of cluster) if (label[k] === l) { sx += k % W; sy += Math.floor(k / W); n++; }
          return n ? [sx / n, sy / n] : [peak % W, Math.floor(peak / W)];
        };
        const ca = side(a), cb = side(b);
        let nx = ca[0] - cb[0], ny = ca[1] - cb[1];
        const len = Math.hypot(nx, ny) || 1;
        nx /= len; ny /= len;
        const [px, py] = this.world(peak);
        const approach: Record<string, [number, number]> = {};
        approach[placed[a].id] = this.into(px, py, nx, ny, a, d);
        approach[placed[b].id] = this.into(px, py, -nx, -ny, b, d);
        found.push({ between: [placed[a].id, placed[b].id], point: [r2(px), r2(py)], width_m: r2(width), approach });
      }
      // Several touch points close together are one wide opening (open ground): keep the widest.
      found.sort((p, q) => q.width_m - p.width_m);
      for (const dw of found) {
        if (this.doorways.some((o) => o.between[0] === dw.between[0] && o.between[1] === dw.between[1] && Math.hypot(o.point[0] - dw.point[0], o.point[1] - dw.point[1]) < 2)) continue;
        this.doorways.push(dw);
      }
    }
  }

  /** Room id at a map point (nearby cells if the point itself is on a wall pixel). */
  roomAt(x: number, y: number): MapRoom | null {
    const g = this.grid;
    const cx = g.cellX(x), cy = g.cellY(y);
    for (let r = 0; r <= 4; r++)
      for (let dy = -r; dy <= r; dy++)
        for (let dx = -r; dx <= r; dx++) {
          if (Math.max(Math.abs(dx), Math.abs(dy)) !== r) continue;
          const px = cx + dx, py = cy + dy;
          if (!g.inside(px, py)) continue;
          const l = this.label[py * g.width + px];
          if (l >= 0) return this.rooms.find((q) => q.id === this.pinId(l)) ?? null;
        }
    return null;
  }

  private pinId(l: number): string {
    return this.pinIds[l];
  }

  private world(k: number): [number, number] {
    const g = this.grid;
    return [r2(g.ox + ((k % g.width) + 0.5) * g.res), r2(g.oy + (Math.floor(k / g.width) + 0.5) * g.res)];
  }

  /** Walk from the doorway into room `l` along (nx, ny) to the first well-clear cell, ~0.6 m in. */
  private into(px: number, py: number, nx: number, ny: number, l: number, d: Float32Array): [number, number] {
    const g = this.grid;
    let best: [number, number] = [r2(px + nx * 0.6), r2(py + ny * 0.6)];
    let bestD = -1;
    for (let s = 0.4; s <= 1.0001; s += 0.1) {
      const x = px + nx * s, y = py + ny * s;
      const cx = g.cellX(x), cy = g.cellY(y);
      if (!g.inside(cx, cy)) continue;
      const k = cy * g.width + cx;
      if (this.label[k] !== l) continue;
      const v = d[k] - Math.abs(s - 0.6) * 2;
      if (v > bestD) { bestD = v; best = [r2(x), r2(y)]; }
    }
    return best;
  }

}

/** 8-connected clusters of a cell list (duplicates allowed). */
function clusters(cells: number[], W: number): number[][] {
  const set = new Set(cells);
  const seen = new Set<number>();
  const out: number[][] = [];
  for (const s of set) {
    if (seen.has(s)) continue;
    const c: number[] = [];
    const stack = [s];
    seen.add(s);
    while (stack.length) {
      const k = stack.pop()!;
      c.push(k);
      const x = k % W;
      for (let dy = -1; dy <= 1; dy++)
        for (let dx = -1; dx <= 1; dx++) {
          if (!dx && !dy) continue;
          if ((dx === -1 && x === 0) || (dx === 1 && x === W - 1)) continue;
          const j = k + dy * W + dx;
          if (set.has(j) && !seen.has(j)) { seen.add(j); stack.push(j); }
        }
    }
    out.push(c);
  }
  return out;
}

/** Binary max-heap of cell indices keyed by a float priority. */
class MaxHeap {
  private idx: Int32Array;
  private pri: Float32Array;
  size = 0;
  constructor(cap: number) {
    this.idx = new Int32Array(cap);
    this.pri = new Float32Array(cap);
  }
  push(k: number, p: number): void {
    let i = this.size++;
    while (i > 0) {
      const parent = (i - 1) >> 1;
      if (this.pri[parent] >= p) break;
      this.idx[i] = this.idx[parent];
      this.pri[i] = this.pri[parent];
      i = parent;
    }
    this.idx[i] = k;
    this.pri[i] = p;
  }
  pop(): number {
    const top = this.idx[0];
    const k = this.idx[--this.size], p = this.pri[this.size];
    let i = 0;
    for (;;) {
      let c = 2 * i + 1;
      if (c >= this.size) break;
      if (c + 1 < this.size && this.pri[c + 1] > this.pri[c]) c++;
      if (this.pri[c] <= p) break;
      this.idx[i] = this.idx[c];
      this.pri[i] = this.pri[c];
      i = c;
    }
    this.idx[i] = k;
    this.pri[i] = p;
    return top;
  }
}
