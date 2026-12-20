/**
 * Monte Carlo localization on a saved occupancy map (the method of ROS AMCL):
 *
 *  - Particles start around the operator's initial pose estimate.
 *  - Motion update: each particle moves by the odometry change since the last
 *    sweep plus noise that grows with distance and rotation (odometry is wrong
 *    by a few percent, more when turning).
 *  - Measurement update (only after the robot has moved, as AMCL does): a
 *    likelihood-field model scores where each particle's scan endpoints land
 *    relative to the map's walls.
 *  - Low-variance resampling when the effective sample size drops below half.
 *  - The estimate is the weighted mean; it is published as a map <- odometry
 *    correction, so between sweeps the pose follows odometry smoothly.
 *
 * No global relocalization ("kidnapped robot") beyond a small random-particle
 * injection when every particle fits badly.
 */
import type { OccupancyGrid } from './grid';
import type { Pose2D, Scan2D } from './scan2d';
import { compose, relative, subsample } from './slam';

const wrap = (a: number) => Math.atan2(Math.sin(a), Math.cos(a));

function makeRng(seed: number) {
  let s = seed >>> 0 || 1;
  const uni = () => {
    s ^= s << 13;
    s ^= s >>> 17;
    s ^= s << 5;
    return ((s >>> 0) + 0.5) / 4294967296;
  };
  const randn = () => Math.sqrt(-2 * Math.log(uni())) * Math.cos(2 * Math.PI * uni());
  return { uni, randn };
}

export interface AmclParams {
  particles: number;
  /** Odometry noise: rotation from rotation, rotation from translation (rad/rad, rad/m), translation from translation, translation from rotation (m/m, m/rad). */
  alpha: [number, number, number, number];
  /** Update the filter after this much motion. */
  updateDist: number;
  updateAngle: number;
  /** Scan points used per update. */
  beams: number;
  /** Likelihood mix: P = zHit * field + zRand. */
  zHit: number;
  zRand: number;
  /** Divide the summed log-likelihood by this (beams are not independent). */
  temper: number;
}

export const DEFAULT_AMCL: AmclParams = {
  particles: 400,
  alpha: [0.15, 0.05, 0.1, 0.05],
  updateDist: 0.08,
  updateAngle: (3 * Math.PI) / 180,
  beams: 90,
  zHit: 0.9,
  zRand: 0.1,
  temper: 6,
};

export class ParticleFilter {
  readonly x: Float64Array;
  readonly y: Float64Array;
  readonly t: Float64Array;
  readonly w: Float64Array;
  private readonly rng = makeRng(2024);
  private field: Float32Array;
  /** map <- odometry correction from the last update. */
  mapFromOdom: Pose2D = { x: 0, y: 0, theta: 0 };
  estimate: Pose2D = { x: 0, y: 0, theta: 0 };
  /** 1-sigma spread of the particles (m, rad). */
  spread = { xy: 0, theta: 0 };
  /** Mean per-beam likelihood of the best particle at the last update (0..1): fit quality. */
  fit = 0;
  updates = 0;
  private lastOdom: Pose2D | null = null;
  private sinceUpdate = { d: 0, a: 0 };

  constructor(
    readonly map: OccupancyGrid,
    readonly params: AmclParams = DEFAULT_AMCL,
  ) {
    const n = params.particles;
    this.x = new Float64Array(n);
    this.y = new Float64Array(n);
    this.t = new Float64Array(n);
    this.w = new Float64Array(n).fill(1 / n);
    this.field = map.likelihood(0.1);
  }

  /** Scatter particles around the operator's pose estimate (map frame) and note the odometry there. */
  init(pose: Pose2D, odom: Pose2D, sxy = 0.25, st = (8 * Math.PI) / 180): void {
    const { randn } = this.rng;
    for (let i = 0; i < this.x.length; i++) {
      this.x[i] = pose.x + sxy * randn();
      this.y[i] = pose.y + sxy * randn();
      this.t[i] = wrap(pose.theta + st * randn());
    }
    this.w.fill(1 / this.x.length);
    this.lastOdom = { ...odom };
    this.sinceUpdate = { d: 1, a: 1 }; // update on the first scan
    this.computeEstimate(odom);
  }

  /** One LiDAR sweep. Returns true if the measurement update ran. */
  process(scan: Scan2D): boolean {
    if (!this.lastOdom) return false;
    const delta = relative(scan.odom, this.lastOdom);
    this.lastOdom = { ...scan.odom };
    this.motion(delta);
    this.sinceUpdate.d += Math.hypot(delta.x, delta.y);
    this.sinceUpdate.a += Math.abs(delta.theta);
    let updated = false;
    if ((this.sinceUpdate.d >= this.params.updateDist || this.sinceUpdate.a >= this.params.updateAngle) && scan.count >= 20) {
      this.measure(scan);
      this.sinceUpdate = { d: 0, a: 0 };
      updated = true;
      this.updates++;
    }
    this.computeEstimate(scan.odom);
    return updated;
  }

  private motion(d: Pose2D): void {
    const [a1, a2, a3, a4] = this.params.alpha;
    const trans = Math.hypot(d.x, d.y), rot = Math.abs(d.theta);
    const sT = a3 * trans + a4 * rot + 0.002;
    const sR = a1 * rot + a2 * trans + 0.001;
    const { randn } = this.rng;
    for (let i = 0; i < this.x.length; i++) {
      const dx = d.x + sT * randn(), dy = d.y + sT * randn(), dt = d.theta + sR * randn();
      const c = Math.cos(this.t[i]), s = Math.sin(this.t[i]);
      this.x[i] += c * dx - s * dy;
      this.y[i] += s * dx + c * dy;
      this.t[i] = wrap(this.t[i] + dt);
    }
  }

  private measure(scan: Scan2D): void {
    const pts = subsample(scan, this.params.beams);
    const m = pts.length / 2;
    const g = this.map, f = this.field;
    const inv = 1 / g.res;
    const { zHit, zRand, temper } = this.params;
    const n = this.x.length;
    const logw = new Float64Array(n);
    let best = -Infinity, bestFit = 0;
    for (let i = 0; i < n; i++) {
      const c = Math.cos(this.t[i]), s = Math.sin(this.t[i]);
      let lw = 0, fitSum = 0;
      for (let k = 0; k < m; k++) {
        const px = pts[k * 2], py = pts[k * 2 + 1];
        const cx = Math.floor((this.x[i] + c * px - s * py - g.ox) * inv);
        const cy = Math.floor((this.y[i] + s * px + c * py - g.oy) * inv);
        const v = cx >= 0 && cy >= 0 && cx < g.width && cy < g.height ? f[cy * g.width + cx] : 0;
        lw += Math.log(zHit * v + zRand);
        fitSum += v;
      }
      logw[i] = lw / temper + Math.log(this.w[i] + 1e-300);
      if (logw[i] > best) {
        best = logw[i];
        bestFit = fitSum / m;
      }
    }
    let sum = 0;
    for (let i = 0; i < n; i++) sum += this.w[i] = Math.exp(logw[i] - best);
    for (let i = 0; i < n; i++) this.w[i] /= sum;
    this.fit = bestFit;
    let sq = 0;
    for (let i = 0; i < n; i++) sq += this.w[i] * this.w[i];
    if (1 / sq < n / 2) this.resample();
    // Everything fits badly: re-seed a few particles near the estimate (wider), in case it drifted.
    if (bestFit < 0.2) this.inject(0.05);
  }

  /** Low-variance (systematic) resampling. */
  private resample(): void {
    const n = this.x.length;
    const nx = new Float64Array(n), ny = new Float64Array(n), nt = new Float64Array(n);
    const step = 1 / n;
    let r = this.rng.uni() * step, c = this.w[0], i = 0;
    for (let k = 0; k < n; k++) {
      const u = r + k * step;
      while (u > c && i < n - 1) c += this.w[++i];
      nx[k] = this.x[i];
      ny[k] = this.y[i];
      nt[k] = this.t[i];
    }
    this.x.set(nx);
    this.y.set(ny);
    this.t.set(nt);
    this.w.fill(1 / n);
  }

  private inject(frac: number): void {
    const n = this.x.length, k = Math.floor(n * frac);
    const { randn, uni } = this.rng;
    for (let j = 0; j < k; j++) {
      const i = Math.floor(uni() * n);
      this.x[i] = this.estimate.x + 0.6 * randn();
      this.y[i] = this.estimate.y + 0.6 * randn();
      this.t[i] = wrap(this.estimate.theta + 0.3 * randn());
      this.w[i] = 1 / n;
    }
    let s = 0;
    for (let i = 0; i < n; i++) s += this.w[i];
    for (let i = 0; i < n; i++) this.w[i] /= s;
  }

  private computeEstimate(odom: Pose2D): void {
    let mx = 0, my = 0, cs = 0, sn = 0;
    const n = this.x.length;
    for (let i = 0; i < n; i++) {
      mx += this.w[i] * this.x[i];
      my += this.w[i] * this.y[i];
      cs += this.w[i] * Math.cos(this.t[i]);
      sn += this.w[i] * Math.sin(this.t[i]);
    }
    const th = Math.atan2(sn, cs);
    let vxy = 0, vt = 0;
    for (let i = 0; i < n; i++) {
      vxy += this.w[i] * ((this.x[i] - mx) ** 2 + (this.y[i] - my) ** 2);
      vt += this.w[i] * wrap(this.t[i] - th) ** 2;
    }
    this.estimate = { x: mx, y: my, theta: th };
    this.spread = { xy: Math.sqrt(vxy), theta: Math.sqrt(vt) };
    this.mapFromOdom = compose(this.estimate, relative({ x: 0, y: 0, theta: 0 }, odom));
  }
}
