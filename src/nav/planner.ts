/**
 * Global planning in two layers:
 *
 *  1. Room graph: regions.json connections searched breadth-first. It answers
 *     "can this robot get there at all?" (stairs it can't climb, rooms on
 *     another floor) and gives the route as a list of rooms, before any metric
 *     search runs.
 *  2. Grid A*: an 8-connected search on the costmap from the pose estimate to
 *     the goal, cost = length x (1 + weight x inflation cost). The result is
 *     shortened by line-of-sight pruning and resampled for the path follower.
 */
import { Costmap, LETHAL } from './costmap';
import { pointInPolygon, type Connection, type Region, type RegionsDoc } from './regions';
import { flightRefusal, stairDirection } from './stairs';
import type { StairSkill } from '../config/catalog';

export type Point = [number, number];

// --- room graph --------------------------------------------------------------

export interface Reachability {
  reachable: boolean;
  /** Region ids from start to goal (inclusive), when reachable. */
  route: string[];
  /** Why not, in plain words. */
  reason?: string;
}

/** Reason shown for rooms on another floor when the active policy can't climb stairs. */
export const NO_STAIRS_REASON = "Other floor: the walking policy can't climb stairs yet";

export class RoomGraph {
  /** Edges per region; `refused`: a stair flight outside the policy's limits in this direction. */
  private readonly adj = new Map<string, { to: string; traversable: boolean; type: string; note?: string; conn: Connection; refused?: string }[]>();
  private readonly byId = new Map<string, Region>();
  readonly canClimbStairs: boolean;

  /**
   * `skill`: the active locomotion policy's stair skill (null: it can't climb). Stair
   * connections that carry flight data (entry/exit poses, geometry) are traversable in
   * each direction whose flight geometry is inside the skill's limits.
   */
  constructor(
    readonly doc: RegionsDoc,
    readonly skill: StairSkill | null = null,
  ) {
    this.canClimbStairs = !!skill;
    for (const r of doc.regions) {
      this.byId.set(r.id, r);
      this.adj.set(r.id, []);
    }
    const edge = (c: Connection, a: string, b: string) => {
      let traversable = c.traversable;
      let refused: string | undefined;
      const fa = this.byId.get(a)?.floor, fb = this.byId.get(b)?.floor;
      const dir = fa && fb ? stairDirection(doc, fa, fb) : null;
      if (!traversable && skill && c.type === 'stairs' && c.stairs && dir) {
        refused = flightRefusal(c.stairs, dir, skill) ?? undefined;
        traversable = !refused;
      }
      this.adj.get(a)?.push({ to: b, traversable, type: c.type, note: c.note, conn: c, refused });
    };
    for (const c of doc.connections) {
      edge(c, c.from, c.to);
      edge(c, c.to, c.from);
    }
  }

  /** The connection between two adjacent regions, if any. */
  connection(a: string, b: string): Connection | undefined {
    return this.adj.get(a)?.find((e) => e.to === b)?.conn;
  }

  region(id: string): Region | undefined {
    return this.byId.get(id);
  }

  /** Region containing (x, y) on `floor`, else the one whose waypoint is nearest. */
  locate(x: number, y: number, floor: string): Region | null {
    const on = this.doc.regions.filter((r) => r.floor === floor);
    const inside = on.find((r) => pointInPolygon(x, y, r.polygon));
    if (inside) return inside;
    let best: Region | null = null, bd = 1.5; // only snap to a region within 1.5 m
    for (const r of on) {
      const d = Math.hypot(r.waypoint.x - x, r.waypoint.y - y);
      if (d < bd) {
        bd = d;
        best = r;
      }
    }
    return best;
  }

  /** Breadth-first search over traversable connections. */
  reach(from: string, to: string): Reachability {
    if (from === to) return { reachable: true, route: [from] };
    const prev = new Map<string, string>([[from, '']]);
    const queue = [from];
    let refused: string | undefined;
    while (queue.length) {
      const cur = queue.shift()!;
      for (const e of this.adj.get(cur) ?? []) {
        if (!e.traversable && e.refused) refused ??= e.refused;
        if (!e.traversable || prev.has(e.to)) continue;
        prev.set(e.to, cur);
        if (e.to === to) {
          const route = [to];
          for (let r = cur; r; r = prev.get(r)!) route.unshift(r);
          return { reachable: true, route };
        }
        queue.push(e.to);
      }
    }
    // Not reachable: say why. A blocked connection on the way is the usual reason.
    const a = this.byId.get(from), b = this.byId.get(to);
    if (a && b && a.floor !== b.floor)
      return { reachable: false, route: [], reason: !this.canClimbStairs ? NO_STAIRS_REASON : refused ? `Other floor: ${refused}` : 'Other floor: no stairs connect it from here' };
    return { reachable: false, route: [], reason: 'No passable connection from here' };
  }
}

// --- grid A* -----------------------------------------------------------------

export interface PlanResult {
  ok: boolean;
  /** Pruned and resampled path (map frame), start first. */
  path: Point[];
  /** Path length (m). */
  length: number;
  reason?: string;
  /** Cells expanded, for diagnostics. */
  expanded: number;
}

/** Min-heap of cell indices keyed by f. */
class Heap {
  private k: number[] = [];
  private f: number[] = [];
  get size(): number {
    return this.k.length;
  }
  push(key: number, f: number): void {
    const a = this.k, b = this.f;
    let i = a.length;
    a.push(key);
    b.push(f);
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (b[p] <= f) break;
      a[i] = a[p];
      b[i] = b[p];
      i = p;
    }
    a[i] = key;
    b[i] = f;
  }
  pop(): number {
    const a = this.k, b = this.f;
    const top = a[0];
    const lk = a.pop()!, lf = b.pop()!;
    if (a.length) {
      let i = 0;
      const n = a.length;
      for (;;) {
        const l = 2 * i + 1, r = l + 1;
        let m = i, mf = lf;
        if (l < n && b[l] < mf) {
          m = l;
          mf = b[l];
        }
        if (r < n && b[r] < mf) m = r;
        if (m === i) break;
        a[i] = a[m];
        b[i] = b[m];
        i = m;
      }
      a[i] = lk;
      b[i] = lf;
    }
    return top;
  }
}

/** Nearest cell (BFS, up to `maxDist` m) with cost below LETHAL. */
export function nearestFree(cm: Costmap, k: number, maxDist: number): number {
  if (k >= 0 && cm.cost[k] < LETHAL) return k;
  if (k < 0) return -1;
  const W = cm.width, H = cm.height;
  const limit = Math.ceil(maxDist / cm.res);
  const seen = new Set<number>([k]);
  let frontier = [k];
  for (let ring = 0; ring < limit && frontier.length; ring++) {
    const next: number[] = [];
    let best = -1, bestDist = Infinity;
    for (const c of frontier) {
      const x = c % W, y = (c - x) / W;
      for (const [dx, dy] of NB4) {
        const nx = x + dx, ny = y + dy;
        if (nx < 0 || ny < 0 || nx >= W || ny >= H) continue;
        const n = ny * W + nx;
        if (seen.has(n)) continue;
        seen.add(n);
        if (cm.cost[n] < LETHAL) {
          // prefer the free cell with the most clearance in this ring
          const d = -cm.dist[n];
          if (d < bestDist) {
            bestDist = d;
            best = n;
          }
        }
        next.push(n);
      }
    }
    if (best >= 0) return best;
    frontier = next;
  }
  return -1;
}

/**
 * Cells reachable from `start` through non-lethal cells (4-connected flood),
 * as a 0/1 mask. One pass answers "can the robot fit there" for every room.
 */
export function reachableMask(cm: Costmap, start: Point, startSnap = 0.6): Uint8Array | null {
  cm.update();
  const s = nearestFree(cm, cm.index(start[0], start[1]), startSnap);
  if (s < 0) return null;
  const W = cm.width, H = cm.height;
  const mask = new Uint8Array(W * H);
  const queue = new Int32Array(W * H);
  let head = 0, tail = 0;
  mask[s] = 1;
  queue[tail++] = s;
  while (head < tail) {
    const k = queue[head++];
    const x = k % W, y = (k - x) / W;
    if (x > 0 && !mask[k - 1] && cm.cost[k - 1] < LETHAL) { mask[k - 1] = 1; queue[tail++] = k - 1; }
    if (x < W - 1 && !mask[k + 1] && cm.cost[k + 1] < LETHAL) { mask[k + 1] = 1; queue[tail++] = k + 1; }
    if (y > 0 && !mask[k - W] && cm.cost[k - W] < LETHAL) { mask[k - W] = 1; queue[tail++] = k - W; }
    if (y < H - 1 && !mask[k + W] && cm.cost[k + W] < LETHAL) { mask[k + W] = 1; queue[tail++] = k + W; }
  }
  return mask;
}

const NB4 = [
  [1, 0],
  [-1, 0],
  [0, 1],
  [0, -1],
];
const NB8: [number, number, number][] = [
  [1, 0, 1],
  [-1, 0, 1],
  [0, 1, 1],
  [0, -1, 1],
  [1, 1, Math.SQRT2],
  [1, -1, Math.SQRT2],
  [-1, 1, Math.SQRT2],
  [-1, -1, Math.SQRT2],
];

export interface PlanOptions {
  /** Weight of the inflation cost against distance. */
  costWeight?: number;
  /** How far (m) the start may be moved to reach free space. */
  startSnap?: number;
  /** How far (m) the goal may be moved to reach free space. */
  goalSnap?: number;
  /** Resample spacing (m). */
  spacing?: number;
}

export function planPath(cm: Costmap, start: Point, goal: Point, opts: PlanOptions = {}): PlanResult {
  const costWeight = opts.costWeight ?? 3;
  const W = cm.width, H = cm.height;
  cm.update();
  const s0 = cm.index(start[0], start[1]);
  const g0 = cm.index(goal[0], goal[1]);
  if (s0 < 0) return { ok: false, path: [], length: 0, reason: 'The robot is outside its map', expanded: 0 };
  if (g0 < 0) return { ok: false, path: [], length: 0, reason: "That spot is outside the robot's map", expanded: 0 };
  const s = nearestFree(cm, s0, opts.startSnap ?? 0.6);
  if (s < 0) return { ok: false, path: [], length: 0, reason: 'The robot is boxed in on its map', expanded: 0 };
  const g = nearestFree(cm, g0, opts.goalSnap ?? 0.8);
  if (g < 0) {
    const reason = cm.isKnown(g0) ? 'That spot is too close to an obstacle' : "That spot isn't mapped as free space";
    return { ok: false, path: [], length: 0, reason, expanded: 0 };
  }
  const n = W * H;
  const gScore = new Float32Array(n).fill(Infinity);
  const came = new Int32Array(n).fill(-1);
  const closed = new Uint8Array(n);
  const gx = g % W, gy = (g - gx) / W;
  const h = (k: number) => {
    const x = k % W, y = (k - x) / W;
    const dx = Math.abs(x - gx), dy = Math.abs(y - gy);
    return (Math.max(dx, dy) + (Math.SQRT2 - 1) * Math.min(dx, dy)) * cm.res;
  };
  const open = new Heap();
  gScore[s] = 0;
  open.push(s, h(s));
  let expanded = 0;
  while (open.size) {
    const cur = open.pop();
    if (closed[cur]) continue;
    closed[cur] = 1;
    expanded++;
    if (cur === g) break;
    const x = cur % W, y = (cur - x) / W;
    for (const [dx, dy, step] of NB8) {
      const nx = x + dx, ny = y + dy;
      if (nx < 0 || ny < 0 || nx >= W || ny >= H) continue;
      const nk = ny * W + nx;
      if (closed[nk] || cm.cost[nk] >= LETHAL) continue;
      // no corner cutting past a blocked cell
      if (dx && dy && (cm.cost[y * W + nx] >= LETHAL || cm.cost[ny * W + x] >= LETHAL)) continue;
      const t = gScore[cur] + step * cm.res * (1 + (costWeight * cm.cost[nk]) / 253);
      if (t < gScore[nk]) {
        gScore[nk] = t;
        came[nk] = cur;
        open.push(nk, t + h(nk));
      }
    }
  }
  if (!closed[g]) return { ok: false, path: [], length: 0, reason: 'No free path on the map (blocked?)', expanded };
  const cells: number[] = [];
  for (let k = g; k !== -1; k = came[k]) cells.push(k);
  cells.reverse();
  const raw = cells.map((k) => cm.centre(k));
  const pruned = prune(cm, raw);
  const path = resample(pruned, opts.spacing ?? 0.1);
  let length = 0;
  for (let i = 1; i < path.length; i++) length += Math.hypot(path[i][0] - path[i - 1][0], path[i][1] - path[i - 1][1]);
  return { ok: true, path, length, expanded };
}

/**
 * Drop points that a straight line can skip, as long as the line stays in
 * cells no costlier than the path it replaces (keeps paths centred).
 */
function prune(cm: Costmap, pts: Point[]): Point[] {
  if (pts.length < 3) return pts;
  const out: Point[] = [pts[0]];
  const costAt = (p: Point) => cm.cost[cm.index(p[0], p[1])];
  let i = 0;
  while (i < pts.length - 1) {
    // extend forward while the shortcut stays visible (greedy, at most 4 m)
    let j = i + 1;
    let limit = Math.max(40, costAt(pts[i]), costAt(pts[j]));
    while (j + 1 < pts.length) {
      const nextLimit = Math.max(limit, costAt(pts[j + 1]));
      const p = pts[j + 1];
      if (Math.hypot(p[0] - pts[i][0], p[1] - pts[i][1]) > 4 || !lineClear(cm, pts[i], p, nextLimit)) break;
      limit = nextLimit;
      j++;
    }
    out.push(pts[j]);
    i = j;
  }
  return out;
}

/** True if every cell on the segment has cost <= limit. */
export function lineClear(cm: Costmap, a: Point, b: Point, limit = LETHAL - 1): boolean {
  const d = Math.hypot(b[0] - a[0], b[1] - a[1]);
  const steps = Math.max(1, Math.ceil(d / (cm.res * 0.5)));
  for (let i = 0; i <= steps; i++) {
    const t = i / steps;
    const k = cm.index(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t);
    if (k < 0 || cm.cost[k] > limit) return false;
  }
  return true;
}

function resample(pts: Point[], spacing: number): Point[] {
  if (pts.length < 2) return pts.slice();
  const out: Point[] = [pts[0]];
  for (let i = 1; i < pts.length; i++) {
    const [ax, ay] = pts[i - 1], [bx, by] = pts[i];
    const d = Math.hypot(bx - ax, by - ay);
    const n = Math.max(1, Math.round(d / spacing));
    for (let k = 1; k <= n; k++) out.push([ax + ((bx - ax) * k) / n, ay + ((by - ay) * k) / n]);
  }
  return out;
}
