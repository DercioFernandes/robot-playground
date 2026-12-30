/**
 * Robot-centric 2.5D elevation map from the robot's own depth camera.
 *
 * The G1's head D435 (simulated in src/sim/lidar.ts) returns points in its own
 * frame. Each batch is placed in the odometry frame with the mount pose from
 * encoder kinematics and the odometry pose (attitude filter + leg/IMU velocity
 * estimate), exactly as the 2D scan projector does. Nothing here reads the
 * simulator's true state.
 *
 * Cells (5 cm) live in a scrolling ring buffer, so the map remembers what it saw:
 * the ground under and behind the feet is hidden from the head camera and only
 * known from earlier frames, as on the real robot (elevation_mapping-style).
 *
 * Fusion per cell, aimed at stair treads seen at a grazing angle:
 *  - a return well above the cell (> 4 cm) replaces it: in a 2.5D map the top
 *    surface wins (riser hits fall just below the tread edge);
 *  - returns well below it only replace it after several in a row (a stale
 *    cell after odometry drift, or a noise spike);
 *  - otherwise a running mean, capped so the cell keeps adapting to drift.
 *
 * Scan-to-map registration: leg/IMU odometry drifts on stairs (tens of cm per
 * flight, vertically and along the flight), which would smear the treads the
 * map remembers. Points are buffered for one camera frame, then the buffer is
 * aligned against the cells already in the map (a separate plain running-mean
 * layer: the top-surface rule above inflates step edges by up to a cell, and
 * registering against that would ratchet the map along) with a small search over horizontal
 * offsets scores how well the batch's heights match (robust, after removing the
 * median height difference), and the best offset plus that median height
 * difference become a slowly updated translation correction of the odometry
 * pose. Map and robot stay consistent with each other (the map is a local SLAM
 * frame), which is all the policy needs.
 *
 * ground(x, y) is relative to the height scanner (torso) in the corrected
 * odometry frame, for FootholdRuntime.
 */
import type { Lidar } from './lidar';
import type { ScannerFrame, TerrainHeights } from './foothold';
import type { SensorSuite } from './sensors';

export interface DepthMount {
  body: number;
  pos: [number, number, number];
  pitch: number;
}

const N = 256; // cells per side: 12.8 m at 5 cm
const RES = 0.05;
const STEP_UP = 0.04;
const LOW_VOTES = 4;
const MAX_N = 20;
/** Registration: points per camera frame buffered, sampled, search window and step (m). */
const BUF = 4096;
const FRAME_PTS = 700;
const SAMPLE = 400;
const MIN_MATCH = 120;
const SEARCH = 0.04;
const SEARCH_STEP = 0.01;
/** Residual clip (m), required score gain for a horizontal shift, update gain. */
const CLIP = 0.05;
const XY_MARGIN = 0.0015;
const GAIN = 0.5;
/** Running-mean window of the registration layer, minimum returns per cell, max range (m). */
const MEAN_N = 30;
const MEAN_MIN = 3;
const REG_RANGE = 2.5;
/** Frozen reference layer (registration): returns averaged per cell before it freezes. */
const FREEZE_N = 6;
/** Recency layer gain per return. */
const RECENT_A = 0.2;
/** Footprints: minimum load (N), steady control steps, max sole tilt (cos), sole samples (foot frame, m). */
const FOOT_LOAD = 100;
const FOOT_HOLD = 3;
const FOOT_FLAT = Math.cos((6 * Math.PI) / 180);
const SOLE_X = [-0.07, -0.035, 0, 0.035, 0.07];
const SOLE_Y = [-0.02, 0, 0.02];
/** Height anchoring gain per control step and outlier gate (m). */
const ANCHOR_GAIN = 0.3;
const ANCHOR_GATE = 0.15;

export class ElevationMap implements TerrainHeights {
  readonly kind = 'sensor';
  private readonly z = new Float32Array(N * N);
  private readonly n = new Uint8Array(N * N);
  private readonly low = new Uint8Array(N * N);
  private readonly key = new Int32Array(N * N).fill(-1);
  /** Plain running mean of every return per cell, for registration only. */
  private readonly zm = new Float32Array(N * N);
  private readonly nm = new Uint8Array(N * N);
  /** First-sighting layer: mean of a cell's first FREEZE_N returns, then frozen, for registration. */
  private readonly zf = new Float32Array(N * N);
  private readonly nf = new Uint8Array(N * N);
  /** Recency-weighted height (exponential average per return): newer views win, so
   * odometry drift does not grow step edges the way the top-surface rule does. */
  private readonly zr = new Float32Array(N * N);
  // scanner pose in the odometry frame (set by begin())
  private px = 0;
  private py = 0;
  private pz = 0;
  private c = 1;
  private s = 0;
  /** Points fused since the last reset (diagnostics). */
  fused = 0;
  /** Translation correction added to the odometry pose (m), from registration. */
  readonly corr = new Float64Array(3);
  /** Registrations applied since the last reset (diagnostics). */
  registered = 0;
  /** Set false to fuse raw odometry (diagnostics). */
  register = false;
  /** Erode raised areas by one cell in ground() (see there). */
  erode = true;
  /** Also search horizontal offsets (false: height correction only). */
  registerXY = false;
  /** Apply the registration's height correction (false: horizontal only; the stance-foot anchor sets the height). */
  registerZ = true;
  /**
   * Layer registration matches against: 'mean' (running mean, keeps adapting) or
   * 'frozen' (each cell's first returns, then fixed). A layer that keeps taking new
   * returns placed with the drifting pose moves along with the drift, so matching
   * against it cannot see the drift; the frozen layer keeps where a cell was when
   * first seen.
   */
  regLayer: 'mean' | 'frozen' = 'mean';
  /** Fill small holes with the lowest known neighbour (true) or their mean (false). */
  holeMin = false;
  /** Register only against locally flat cells (corner spread below this, m; Infinity: all). */
  flatOnly = Infinity;
  /** Layer read by ground(): top-surface rule ('max') or plain running mean ('mean'). */
  layer: 'max' | 'mean' | 'recent' = 'recent';
  /** Write the soles of flat, loaded feet into the map (proprioceptive terrain memory). */
  footprints = false;
  private readonly footHold = [0, 0];
  /** Footprint cells written since the last reset (diagnostics). */
  footCells = 0;
  /** Height anchoring to the stance feet (see anchorToFeet). */
  anchorZ = true;
  anchorGain = ANCHOR_GAIN;
  /** Erosion radius in cells. */
  erodeR = 1;
  /**
   * Extra erosion straight ahead (m, 0 = off): ground() also takes the lowest known
   * height up to this far in front of the query point, along the robot's heading.
   * Only a drop ahead changes anything, so it moves the nosings of a descending
   * flight back toward the robot and leaves level ground and ascents alone.
   */
  erodeAhead = 0;
  private readonly anchorHold = [0, 0];
  anchored = 0;
  /** Anchor samples rejected by the gate: cell above / below the sole (diagnostics). */
  anchorRejHi = 0;
  anchorRejLo = 0;
  private readonly buf = new Float32Array(BUF * 3);
  private nbuf = 0;
  private readonly res = new Float64Array(SAMPLE);
  private readonly prevOnPoints: Lidar['onPoints'];

  constructor(
    private readonly sensors: SensorSuite,
    private readonly frame: ScannerFrame,
    private readonly depth: Lidar,
    private readonly mount: DepthMount,
  ) {
    // Share the depth stream with the obstacle layer (perception.attachDepth).
    this.prevOnPoints = depth.onPoints;
    depth.onPoints = (p, k) => {
      this.prevOnPoints?.(p, k);
      this.addPoints(p, k);
    };
  }

  dispose(): void {
    this.depth.onPoints = this.prevOnPoints;
  }

  reset(): void {
    this.key.fill(-1);
    this.n.fill(0);
    this.nm.fill(0);
    this.nf.fill(0);
    this.low.fill(0);
    this.fused = 0;
    this.corr.fill(0);
    this.registered = 0;
    this.footHold[0] = this.footHold[1] = 0;
    this.anchorHold[0] = this.anchorHold[1] = 0;
    this.anchored = 0;
    this.anchorRejHi = this.anchorRejLo = 0;
    this.footCells = 0;
    this.nbuf = 0;
  }

  private static cellKey(ix: number, iy: number): number {
    // Global cell id, as a signed 32-bit int so it survives the Int32Array round trip
    // (the earlier "* 65536" form overflowed for ix >= 0: every cell east of x = 0
    // read back as unknown). The ring index is (ix mod N, iy mod N).
    return (((ix + 32768) & 0xffff) << 16) | ((iy + 32768) & 0xffff);
  }

  private static ring(ix: number, iy: number): number {
    return (((iy % N) + N) % N) * N + (((ix % N) + N) % N);
  }

  /** A batch of depth returns in the sensor frame, just measured. */
  addPoints(pts: Float32Array, count: number): void {
    const s = this.sensors;
    if (-s.gravity[2] < 0.85) return; // tipped over or being carried: don't trust the pose
    const { R: M, t } = s.mountInImu(this.mount.body, this.mount.pos, this.mount.pitch);
    const A = s.imuToOdomRotation();
    const ox = s.odom.x + this.corr[0], oy = s.odom.y + this.corr[1], oz = s.odom.z + this.corr[2];
    for (let i = 0; i < count; i++) {
      const px = pts[i * 3], py = pts[i * 3 + 1], pz = pts[i * 3 + 2];
      const ix = M[0] * px + M[1] * py + M[2] * pz + t[0];
      const iy = M[3] * px + M[4] * py + M[5] * pz + t[1];
      const iz = M[6] * px + M[7] * py + M[8] * pz + t[2];
      const wz = A[6] * ix + A[7] * iy + A[8] * iz;
      if (wz > 0.6) continue; // well above the pelvis: walls and furniture tops, not footholds
      if (ix * ix + iy * iy > REG_RANGE * REG_RANGE) continue; // far returns: small yaw errors move them most
      const X = ox + A[0] * ix + A[1] * iy + A[2] * iz;
      const Y = oy + A[3] * ix + A[4] * iy + A[5] * iz;
      if (this.nbuf === BUF) this.flush();
      const o = this.nbuf++ * 3;
      this.buf[o] = X;
      this.buf[o + 1] = Y;
      this.buf[o + 2] = oz + wz;
    }
    if (this.nbuf >= FRAME_PTS) this.flush();
  }

  /** Register the buffered frame against the map, apply the correction, fuse it. */
  private flush(): void {
    const b = this.buf, n = this.nbuf;
    let dx = 0, dy = 0, dz = 0;
    if (this.register) {
      const step = Math.max(1, Math.floor(n / SAMPLE));
      const m = this.registerXY ? Math.ceil(SEARCH / SEARCH_STEP) : 0;
      let best = Infinity, bx = 0, by = 0, bz = 0, zeroScore = Infinity, zeroZ = 0;
      for (let i = -m; i <= m; i++)
        for (let j = -m; j <= m; j++) {
          const ox = i * SEARCH_STEP, oy = j * SEARCH_STEP;
          const r = this.match(b, n, step, ox, oy);
          if (!r) continue;
          // tiny bias toward no shift so flat ground (no horizontal information) stays put
          const sc = r.score + 0.002 * Math.hypot(ox, oy);
          if (i === 0 && j === 0) {
            zeroScore = r.score;
            zeroZ = r.dz;
          }
          if (sc < best) {
            best = sc;
            bx = ox;
            by = oy;
            bz = r.dz;
          }
        }
      if (best < Infinity) {
        if (!(best < zeroScore - XY_MARGIN)) {
          bx = 0;
          by = 0;
          bz = zeroZ;
        }
        if (Number.isFinite(bz)) {
          dx = GAIN * bx;
          dy = GAIN * by;
          dz = this.registerZ ? GAIN * bz : 0;
          this.corr[0] += dx;
          this.corr[1] += dy;
          this.corr[2] += dz;
          this.registered++;
        }
      }
    }
    for (let i = 0; i < n; i++)
      this.fuse(Math.floor((b[i * 3] + dx) / RES), Math.floor((b[i * 3 + 1] + dy) / RES), b[i * 3 + 2] + dz);
    this.nbuf = 0;
  }

  /** Height disagreement of the buffer shifted by (ox, oy) with the map: median dz and clipped spread. */
  private match(b: Float32Array, n: number, step: number, ox: number, oy: number): { dz: number; score: number } | null {
    const res = this.res;
    let k = 0;
    for (let i = 0; i < n && k < SAMPLE; i += step) {
      const h = this.bilinear(b[i * 3] + ox, b[i * 3 + 1] + oy);
      if (!Number.isNaN(h)) res[k++] = h - b[i * 3 + 2];
    }
    if (k < MIN_MATCH) return null;
    const v = res.slice(0, k).sort();
    const med = v[k >> 1];
    let sc = 0;
    for (let i = 0; i < k; i++) sc += Math.min(Math.abs(v[i] - med), CLIP);
    return { dz: med, score: sc / k };
  }

  /** Registration-layer height of a cell (NaN if unknown or seen too few times). */
  private meanZ(ix: number, iy: number): number {
    const r = ElevationMap.ring(ix, iy);
    if (this.key[r] !== ElevationMap.cellKey(ix, iy)) return NaN;
    if (this.regLayer === 'frozen') return this.nf[r] >= FREEZE_N ? this.zf[r] : NaN;
    return this.nm[r] >= MEAN_MIN ? this.zm[r] : NaN;
  }

  /** Registration-layer height at an odometry-frame point, bilinear over cell centres (NaN if any is unknown). */
  private bilinear(x: number, y: number): number {
    const fx = x / RES - 0.5, fy = y / RES - 0.5;
    const ix = Math.floor(fx), iy = Math.floor(fy);
    const tx = fx - ix, ty = fy - iy;
    const a = this.meanZ(ix, iy), c = this.meanZ(ix + 1, iy), d = this.meanZ(ix, iy + 1), e = this.meanZ(ix + 1, iy + 1);
    // Step edges are where shadows and mixed cells bias the comparison: skip them.
    if (Math.max(a, c, d, e) - Math.min(a, c, d, e) > this.flatOnly) return NaN;
    return (a * (1 - tx) + c * tx) * (1 - ty) + (d * (1 - tx) + e * tx) * ty;
  }

  private fuse(ix: number, iy: number, z: number): void {
    const r = ElevationMap.ring(ix, iy);
    const k = ElevationMap.cellKey(ix, iy);
    this.fused++;
    if (this.key[r] !== k || this.n[r] === 0) {
      this.key[r] = k;
      this.z[r] = z;
      this.n[r] = 1;
      this.low[r] = 0;
      this.zm[r] = z;
      this.nm[r] = 1;
      this.zr[r] = z;
      this.zf[r] = z;
      this.nf[r] = 1;
      return;
    }
    if (this.nf[r] < FREEZE_N) this.zf[r] += (z - this.zf[r]) / ++this.nf[r];
    this.zr[r] += RECENT_A * (z - this.zr[r]);
    const nm = Math.min(this.nm[r] + 1, MEAN_N);
    this.nm[r] = nm;
    this.zm[r] += (z - this.zm[r]) / nm;
    const cz = this.z[r];
    if (z > cz + STEP_UP) {
      this.z[r] = z;
      this.n[r] = 1;
      this.low[r] = 0;
    } else if (z < cz - STEP_UP) {
      if (++this.low[r] >= LOW_VOTES) {
        this.z[r] = z;
        this.n[r] = 1;
        this.low[r] = 0;
      }
    } else {
      const n = Math.min(this.n[r] + 1, MAX_N);
      this.n[r] = n;
      this.z[r] = cz + (z - cz) / n;
      if (this.low[r] > 0) this.low[r]--;
    }
  }

  /** Height of a cell in the odometry frame, or NaN if never seen. */
  cellZ(ix: number, iy: number): number {
    const r = ElevationMap.ring(ix, iy);
    return this.key[r] === ElevationMap.cellKey(ix, iy) && this.n[r] > 0 ? this.z[r] : NaN;
  }

  begin(): void {
    const s = this.sensors, f = this.frame;
    const A = s.imuToOdomRotation();
    const t = f.t, R = f.R;
    this.px = s.odom.x + this.corr[0] + A[0] * t[0] + A[1] * t[1] + A[2] * t[2];
    this.py = s.odom.y + this.corr[1] + A[3] * t[0] + A[4] * t[1] + A[5] * t[2];
    this.pz = s.odom.z + this.corr[2] + A[6] * t[0] + A[7] * t[1] + A[8] * t[2];
    // scanner x axis in the odometry frame -> yaw
    const cx = A[0] * R[0] + A[1] * R[3] + A[2] * R[6];
    const cy = A[3] * R[0] + A[4] * R[3] + A[5] * R[6];
    const yaw = Math.atan2(cy, cx);
    this.c = Math.cos(yaw);
    this.s = Math.sin(yaw);
    if (this.footprints) this.writeFootprints(A);
    if (this.anchorZ) this.anchorToFeet(A);
  }

  /**
   * Height anchoring: a flat, loaded foot stands on the cell under its centre of
   * pressure, and its sole height relative to the torso is known from encoder
   * kinematics. Odometry drifts vertically on stairs; pull the map's height
   * offset toward agreement so the treads around the feet keep the right height
   * relative to the robot.
   */
  private anchorToFeet(A: number[]): void {
    const s = this.sensors, loads = s.loads;
    if (!loads || -s.gravity[2] < 0.85) return;
    const feet = s.feetInImu(), g = s.gravity;
    feet.forEach((f, k) => {
      const L = loads.feet[k];
      const R = f.R;
      const flat = -(R[2] * g[0] + R[5] * g[1] + R[8] * g[2]) > FOOT_FLAT;
      if (!L || !L.loaded || L.fz < FOOT_LOAD || !flat) {
        this.anchorHold[k] = 0;
        return;
      }
      if (++this.anchorHold[k] < FOOT_HOLD) return;
      const c = L.cop;
      const ix = f.p[0] + R[0] * c[0] + R[1] * c[1], iy = f.p[1] + R[3] * c[0] + R[4] * c[1], iz = f.p[2] + R[6] * c[0] + R[7] * c[1];
      const X = s.odom.x + this.corr[0] + A[0] * ix + A[1] * iy + A[2] * iz;
      const Y = s.odom.y + this.corr[1] + A[3] * ix + A[4] * iy + A[5] * iz;
      const Z = s.odom.z + this.corr[2] + A[6] * ix + A[7] * iy + A[8] * iz;
      const cell = this.layerZ(Math.floor(X / RES), Math.floor(Y / RES));
      if (Number.isNaN(cell)) return;
      const r = cell - Z;
      if (Math.abs(r) > ANCHOR_GATE) {
        if (r > 0) this.anchorRejHi++;
        else this.anchorRejLo++;
        return;
      }
      this.corr[2] += this.anchorGain * r;
      this.anchored++;
    });
  }

  /** A flat, loaded foot stands on the ground: its sole height is the terrain under it. */
  private writeFootprints(A: number[]): void {
    const s = this.sensors, loads = s.loads;
    if (!loads || -s.gravity[2] < 0.85) return;
    const feet = s.feetInImu(), g = s.gravity;
    const ox = s.odom.x + this.corr[0], oy = s.odom.y + this.corr[1], oz = s.odom.z + this.corr[2];
    feet.forEach((f, k) => {
      const L = loads.feet[k];
      const R = f.R;
      // foot z axis (column 2) against "up" = -gravity
      const flat = -(R[2] * g[0] + R[5] * g[1] + R[8] * g[2]) > FOOT_FLAT;
      if (!L || !L.loaded || L.fz < FOOT_LOAD || !flat) {
        this.footHold[k] = 0;
        return;
      }
      if (++this.footHold[k] < FOOT_HOLD) return;
      for (const lx of SOLE_X)
        for (const ly of SOLE_Y) {
          const ix = f.p[0] + R[0] * lx + R[1] * ly, iy = f.p[1] + R[3] * lx + R[4] * ly, iz = f.p[2] + R[6] * lx + R[7] * ly;
          const X = ox + A[0] * ix + A[1] * iy + A[2] * iz;
          const Y = oy + A[3] * ix + A[4] * iy + A[5] * iz;
          const Z = oz + A[6] * ix + A[7] * iy + A[8] * iz;
          this.setCell(Math.floor(X / RES), Math.floor(Y / RES), Z);
        }
    });
  }

  private setCell(ix: number, iy: number, z: number): void {
    const r = ElevationMap.ring(ix, iy);
    this.key[r] = ElevationMap.cellKey(ix, iy);
    this.z[r] = this.zm[r] = this.zr[r] = this.zf[r] = z;
    this.nf[r] = FREEZE_N;
    this.n[r] = MAX_N;
    this.nm[r] = MEAN_N;
    this.low[r] = 0;
    this.footCells++;
  }

  /** Scanner pose in the odometry frame from the last begin() (x, y, z, yaw). */
  scannerPose(): { x: number; y: number; z: number; yaw: number } {
    return { x: this.px, y: this.py, z: this.pz, yaw: Math.atan2(this.s, this.c) };
  }

  private layerZ(ix: number, iy: number): number {
    if (this.layer === 'max') return this.cellZ(ix, iy);
    const r = ElevationMap.ring(ix, iy);
    if (this.key[r] !== ElevationMap.cellKey(ix, iy) || this.nm[r] === 0) return NaN;
    return this.layer === 'recent' ? this.zr[r] : this.zm[r];
  }

  ground(x: number, y: number): number {
    const wx = this.px + this.c * x - this.s * y, wy = this.py + this.s * x + this.c * y;
    const ix = Math.floor(wx / RES), iy = Math.floor(wy / RES);
    let z = this.layerZ(ix, iy);
    if (this.erode && !Number.isNaN(z)) {
      // Lowest known value of the 3x3 block: shrinks raised areas by a cell, so a
      // step's nosing never looks further out than it is (going down, a foot
      // planned on an over-wide tread lands on air).
      const e = this.erodeR;
      for (let dy = -e; dy <= e; dy++)
        for (let dx = -e; dx <= e; dx++) {
          const v = this.layerZ(ix + dx, iy + dy);
          if (v < z) z = v;
        }
      for (let d = RES; d <= this.erodeAhead + 1e-9; d += RES) {
        const v = this.layerZ(Math.floor((wx + this.c * d) / RES), Math.floor((wy + this.s * d) / RES));
        if (v < z) z = v;
      }
    }
    if (Number.isNaN(z)) {
      // Small holes: sparse returns, or the shadow just past a step's nosing when
      // looking down a flight. A shadow is lower than what casts it, so by default
      // take the lowest known 8-neighbour rather than their mean.
      let sum = 0, cnt = 0, lo = Infinity;
      for (let dy = -1; dy <= 1; dy++)
        for (let dx = -1; dx <= 1; dx++) {
          const v = this.layerZ(ix + dx, iy + dy);
          if (!Number.isNaN(v)) {
            sum += v;
            cnt++;
            if (v < lo) lo = v;
          }
        }
      if (cnt < 3) return NaN;
      z = this.holeMin ? lo : sum / cnt;
    }
    return z - this.pz;
  }
}
