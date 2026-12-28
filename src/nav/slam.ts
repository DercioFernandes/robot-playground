/**
 * LiDAR SLAM front end: odometry prediction + correlative scan matching against
 * the map built so far (the approach of Hector SLAM / Karto's front end, without
 * a pose graph or loop closure).
 *
 * The map frame starts where the operator says the robot is (the initial pose),
 * so the room labels drawn in the scene's frame line up with the map. Each sweep:
 *  1. predict the map pose from the odometry change since the last sweep;
 *  2. search a small window of x, y, heading around it for the pose where the
 *     scan points best fit the map's likelihood field (coarse, then fine);
 *  3. if the fit is good, correct the map<-odometry transform; then add the scan
 *     to the map when the robot has moved enough since the last insertion.
 */
import { OccupancyGrid } from './grid';
import type { Pose2D, Scan2D } from './scan2d';

export interface MatchResult {
  pose: Pose2D;
  /** Mean likelihood of the scan points at `pose` (0..1). */
  score: number;
  /** Fraction of the points that fall on mapped cells (seen free or near a wall). */
  known: number;
  /** Mean likelihood over those points only: how well the scan fits where there is map to fit. */
  knownScore: number;
}

/** Fit over the points that land on mapped cells; points in unexplored space don't count against it. */
export function knownFit(grid: OccupancyGrid, field: Float32Array, pts: Float32Array, pose: Pose2D): { known: number; knownScore: number } {
  const c = Math.cos(pose.theta), s = Math.sin(pose.theta);
  const n = pts.length / 2;
  const inv = 1 / grid.res;
  let sum = 0, k = 0;
  for (let i = 0; i < n; i++) {
    const px = pts[i * 2], py = pts[i * 2 + 1];
    const cx = Math.floor((pose.x + c * px - s * py - grid.ox) * inv);
    const cy = Math.floor((pose.y + s * px + c * py - grid.oy) * inv);
    if (cx < 0 || cy < 0 || cx >= grid.width || cy >= grid.height) continue;
    const j = cy * grid.width + cx;
    if (field[j] === 0 && grid.cells[j] === 0) continue; // never observed
    sum += field[j];
    k++;
  }
  return { known: n ? k / n : 0, knownScore: k ? sum / k : 0 };
}

const wrap = (a: number) => Math.atan2(Math.sin(a), Math.cos(a));

/** a (+) b: b expressed in a's frame, composed. */
export function compose(a: Pose2D, b: Pose2D): Pose2D {
  const c = Math.cos(a.theta), s = Math.sin(a.theta);
  return { x: a.x + c * b.x - s * b.y, y: a.y + s * b.x + c * b.y, theta: wrap(a.theta + b.theta) };
}

/** a (-) b: pose of a in b's frame. */
export function relative(a: Pose2D, b: Pose2D): Pose2D {
  const c = Math.cos(b.theta), s = Math.sin(b.theta);
  const dx = a.x - b.x, dy = a.y - b.y;
  return { x: c * dx + s * dy, y: -s * dx + c * dy, theta: wrap(a.theta - b.theta) };
}

/** Evenly thin a scan to at most `n` points. */
export function subsample(scan: Scan2D, n: number): Float32Array {
  if (scan.count <= n) return scan.xy.slice(0, scan.count * 2);
  const out = new Float32Array(n * 2);
  const step = scan.count / n;
  for (let i = 0; i < n; i++) {
    const k = Math.floor(i * step);
    out[i * 2] = scan.xy[k * 2];
    out[i * 2 + 1] = scan.xy[k * 2 + 1];
  }
  return out;
}

/** Mean field value of points `pts` (robot frame) placed at `pose`. */
export function scorePose(grid: OccupancyGrid, field: Float32Array, pts: Float32Array, pose: Pose2D): number {
  const c = Math.cos(pose.theta), s = Math.sin(pose.theta);
  const n = pts.length / 2;
  let sum = 0;
  const inv = 1 / grid.res;
  for (let i = 0; i < n; i++) {
    const px = pts[i * 2], py = pts[i * 2 + 1];
    const cx = Math.floor((pose.x + c * px - s * py - grid.ox) * inv);
    const cy = Math.floor((pose.y + s * px + c * py - grid.oy) * inv);
    if (cx >= 0 && cy >= 0 && cx < grid.width && cy < grid.height) sum += field[cy * grid.width + cx];
  }
  return n ? sum / n : 0;
}

/**
 * Odometry prior for the match: the cost of moving the pose away from the
 * odometry prediction, subtracted from the fit score when choosing the best
 * pose (Cartographer's translation / rotation weights). Where the scan pins the
 * pose (corners, many walls) the fit wins; where it does not (one long aisle,
 * a sparse forward-only scan) the pose stays with odometry instead of sliding
 * along the free direction.
 */
export interface MatchPrior {
  /** Score cost per m² of translation away from the prediction. */
  translation: number;
  /** Score cost per rad² of rotation away from the prediction. */
  rotation: number;
}

export const DEFAULT_PRIOR: MatchPrior = { translation: 2.5, rotation: 8 };

/** Brute-force window search, then two refinements at half the step each. */
export function correlativeMatch(
  grid: OccupancyGrid,
  pts: Float32Array,
  guess: Pose2D,
  win = { xy: 0.2, theta: (4 * Math.PI) / 180 },
  prior: MatchPrior | null = DEFAULT_PRIOR,
): MatchResult {
  const field = grid.likelihood();
  const cost = (p: Pose2D) => {
    if (!prior) return 0;
    const dx = p.x - guess.x, dy = p.y - guess.y, dt = wrap(p.theta - guess.theta);
    return prior.translation * (dx * dx + dy * dy) + prior.rotation * dt * dt;
  };
  let best = { pose: guess, score: scorePose(grid, field, pts, guess) };
  let bestObj = best.score - cost(guess);
  let stepXY = grid.res;
  let stepT = (1 * Math.PI) / 180;
  let rangeXY = win.xy;
  let rangeT = win.theta;
  for (let level = 0; level < 3; level++) {
    const centre = best.pose;
    const nXY = Math.round(rangeXY / stepXY), nT = Math.round(rangeT / stepT);
    for (let it = -nT; it <= nT; it++) {
      const th = centre.theta + it * stepT;
      for (let ix = -nXY; ix <= nXY; ix++)
        for (let iy = -nXY; iy <= nXY; iy++) {
          const p = { x: centre.x + ix * stepXY, y: centre.y + iy * stepXY, theta: th };
          const sc = scorePose(grid, field, pts, p);
          const obj = sc - cost(p);
          if (obj > bestObj) {
            bestObj = obj;
            best = { pose: p, score: sc };
          }
        }
    }
    rangeXY = stepXY;
    rangeT = stepT;
    stepXY /= 2;
    stepT /= 2;
  }
  best.pose.theta = wrap(best.pose.theta);
  return { ...best, ...knownFit(grid, field, pts, best.pose) };
}

export interface SlamStats {
  scans: number;
  matched: number;
  rejected: number;
  lastScore: number;
}

export class ScanMatchSlam {
  readonly grid: OccupancyGrid;
  /** map <- odometry correction. */
  mapFromOdom: Pose2D = { x: 0, y: 0, theta: 0 };
  /** Latest map-frame pose estimate. */
  pose: Pose2D;
  private lastInsert: Pose2D | null = null;
  /** Scans written into the map so far. */
  inserted = 0;
  /** The first few scans go in even standing still, so a new map shows walls at once (two hits mark a cell). */
  private readonly seedScans = 3;
  readonly stats: SlamStats = { scans: 0, matched: 0, rejected: 0, lastScore: 0 };
  /** Matching needs this much map first. */
  private readonly minOccupied = 150;
  private occupied = 0;
  /** Insert a scan after moving this far / turning this much. */
  insertDist = 0.15;
  insertAngle = (6 * Math.PI) / 180;
  /** Below this fit (over the mapped part of the scan) the match is not trusted... */
  minScore = 0.35;
  /** ...nor when less than this fraction of the scan overlaps the map. */
  minKnown = 0.3;

  constructor(initial: Pose2D, size = 48, res = 0.05) {
    this.grid = OccupancyGrid.around(initial.x, initial.y, size, res);
    this.pose = { ...initial };
  }

  /** The odometry pose `odom` (map frame) corresponds to `mapPose`: used at start. */
  anchor(odom: Pose2D, mapPose: Pose2D): void {
    this.mapFromOdom = compose(mapPose, { ...relative({ x: 0, y: 0, theta: 0 }, odom) });
    this.pose = { ...mapPose };
  }

  process(scan: Scan2D): MatchResult | null {
    this.stats.scans++;
    const predicted = compose(this.mapFromOdom, scan.odom);
    if (scan.count < 20) {
      // too little to match or map: dead-reckon on odometry
      this.pose = predicted;
      return null;
    }
    let pose = predicted;
    let result: MatchResult | null = null;
    if (this.occupied >= this.minOccupied) {
      result = correlativeMatch(this.grid, subsample(scan, 220), predicted);
      this.stats.lastScore = result.score;
      if (result.knownScore >= this.minScore && result.known >= this.minKnown) {
        pose = result.pose;
        this.stats.matched++;
        // map<-odom = pose (-) odom, i.e. pose (+) odom^-1
        this.mapFromOdom = compose(pose, relative({ x: 0, y: 0, theta: 0 }, scan.odom));
      } else this.stats.rejected++;
    }
    this.pose = pose;
    const moved =
      !this.lastInsert ||
      Math.hypot(pose.x - this.lastInsert.x, pose.y - this.lastInsert.y) > this.insertDist ||
      Math.abs(wrap(pose.theta - this.lastInsert.theta)) > this.insertAngle;
    // A scan that did not match well (mostly new area) goes in at the odometry
    // prediction, which is good over a short distance.
    if (moved || this.inserted < this.seedScans) {
      this.grid.integrate(scan, pose);
      this.lastInsert = { ...pose };
      this.inserted++;
      if (this.occupied < this.minOccupied || this.stats.scans % 20 === 0) this.occupied = this.grid.occupiedCount();
    }
    return result;
  }
}
