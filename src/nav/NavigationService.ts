/**
 * NavigationService: turn goals ("go to the kitchen", a tapped map point) into
 * velocity commands.
 *
 * ClassicalNavigator is a conventional mobile-robot stack, fed only by what the
 * robot itself has: its saved LiDAR map, its live 2D scans and its pose
 * estimate (particle filter on that map). No simulator truth is read.
 *
 *   room graph (reachable?) -> grid A* on the costmap -> pure-pursuit follower
 *   -> RobotController.setVelocityCommand, at the 50 Hz policy rate
 *
 * The follower slows for clearance, stops for anything in its path (seen in the
 * current scan), marks it in the costmap's obstacle layer and replans; if still
 * stuck it backs up and tries again, then gives up with a reason.
 *
 * Goals on another floor: the room graph finds the stair flight (only when the
 * active policy is stair-capable, catalog.ts `stairs`), and the trip becomes legs:
 * drive to the flight's entry pose, walk the flight (StairTraversal, stairs.ts:
 * localization held, odometry dead reckoning with scan centring, then the other
 * floor's saved map), drive on to the goal on the new floor.
 *
 * This is the "Classical" mode. The Claude agent is a separate way of
 * navigating and does not call this service.
 */
import type { RobotPerception } from './perception';
import { Costmap, LETHAL, type CostmapParams } from './costmap';
import type { OccupancyGrid } from './grid';
import { NO_STAIRS_REASON, RoomGraph, nearestFree, planPath, reachableMask, type Point, type Reachability } from './planner';
import { pointInPolygon, type RegionsDoc } from './regions';
import { planStairs, StairTraversal, type StairPhase, type StairPlan } from './stairs';
import type { SavedMap } from './mapStore';
import type { MujocoRobotController } from '../sim/RobotController';
import { minForward, stairSkill, type StairSkill } from '../config/catalog';

export type NavState = 'idle' | 'following' | 'turning' | 'blocked' | 'recovering' | 'waiting' | 'arrived' | 'failed' | 'unavailable';

export interface NavGoal {
  /** Region id, for room goals. */
  regionId?: string;
  label: string;
  x: number;
  y: number;
  /** Heading to face on arrival (rad), for room goals. */
  yaw?: number;
}

export interface NavStatus {
  state: NavState;
  goal: NavGoal | null;
  /** Current planned path (map frame). */
  path: Point[];
  /** Rooms the route passes through (labels). */
  route: string[];
  /** Remaining path length (m), while driving. */
  remaining?: number;
  message?: string;
  /** While walking a stair flight (state stays 'following'). */
  stairs?: { phase: StairPhase; dir: 'up' | 'down'; to: string };
}

export interface NavParams extends CostmapParams {
  /** Top speed (m/s) at 100% on the speed slider. */
  maxSpeed: number;
  /** Top turn rate (rad/s). */
  maxTurn: number;
  /** Acceleration limit (m/s^2). */
  accel: number;
  /** Pure-pursuit lookahead (m). */
  lookahead: number;
  /** Arrival tolerance (m). */
  goalTolerance: number;
}

export interface RegionOption {
  id: string;
  label: string;
  floor: string;
  reachable: boolean;
  reason?: string;
}

export interface NavigationService {
  goToRegion(regionId: string): NavStatus;
  goToPoint(x: number, y: number, label?: string): NavStatus;
  cancel(message?: string): void;
  getStatus(): NavStatus;
  onStatus(listener: (s: NavStatus) => void): () => void;
}

const REPLAN_EVERY = 1.0; // s
const BLOCKED_REPLAN = 1.0; // s stopped by an obstacle before replanning around it
const BLOCKED_RECOVER = 4.0; // s before backing up
const MAX_RECOVERIES = 3;
const STALL_TIME = 12; // s without progress
const ACTIVE: NavState[] = ['following', 'turning', 'blocked', 'recovering', 'waiting'];

const wrap = (a: number) => Math.atan2(Math.sin(a), Math.cos(a));
const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));

/** One part of a trip: drive on the current floor's map, or walk a stair flight. */
type Leg = { kind: 'drive'; goal: NavGoal } | { kind: 'stairs'; plan: StairPlan };

export class ClassicalNavigator implements NavigationService {
  private status: NavStatus = { state: 'idle', goal: null, path: [], route: [] };
  private listeners = new Set<(s: NavStatus) => void>();
  costmap: Costmap | null = null;
  private graph: RoomGraph | null = null;
  private graphDoc: RegionsDoc | null = null;
  private graphStairs: StairSkill | null = null;
  /** What the robot is driving to now (the goal itself, or the stair entry on a multi-floor trip). */
  private target: NavGoal | null = null;
  /** Legs still to go after the current one. */
  private legs: Leg[] = [];
  /** The stair flight being walked, or null. */
  stair: StairTraversal | null = null;
  /** Rooms of the whole multi-floor trip (labels), shown instead of the leg's. */
  private tripRoute: string[] | null = null;
  /** Saved maps of other floors (loaded in the background), and their static costmaps. */
  private floorMaps = new Map<string, SavedMap | null | 'loading'>();
  private floorCostmaps = new Map<string, { cm: Costmap; masks: Map<string, Uint8Array | null> }>();
  private floorMapsKey = '';
  private lastScanStamp = -1;
  private lastDepthStamp = -1;
  private pathIdx = 0;
  private lastPlan = -Infinity;
  private cmd = { vx: 0, vy: 0, wz: 0 };
  private blockedSince = -1;
  private recoveries = 0;
  private recoverUntil = -1;
  private recoverStart: Point = [0, 0];
  private bestRemaining = Infinity;
  private progressAt = 0;
  private deadline = Infinity;
  private turnStart = -1;
  private now = 0;
  private lastDt = 0.02;
  /** Wall-clock ms of the last plan, for diagnostics. */
  planMs = 0;
  /** Recent navigation events (sim time + text), for debugging. */
  readonly events: string[] = [];

  private log(text: string): void {
    this.events.push(`${this.now.toFixed(1)} ${text}`);
    if (this.events.length > 80) this.events.shift();
  }

  constructor(
    private readonly perception: () => RobotPerception | null,
    private readonly robot: () => MujocoRobotController | null,
    private readonly regions: () => RegionsDoc | null,
    private readonly params: () => NavParams,
    private readonly speedScale: () => number,
  ) {}

  /** True while a goal is being driven to (the navigator owns the velocity command). */
  get active(): boolean {
    return ACTIVE.includes(this.status.state);
  }

  getStatus(): NavStatus {
    return this.status;
  }

  onStatus(listener: (s: NavStatus) => void): () => void {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  }

  private set(patch: Partial<NavStatus>): void {
    this.status = { ...this.status, ...patch };
    for (const l of this.listeners) l(this.status);
  }

  /** Why Classical navigation can't run right now, or null if it can. */
  unavailableReason(): string | null {
    const p = this.perception();
    if (!p) return 'This robot has no LiDAR, so it has no map to plan on.';
    if (p.mode === 'mapping') return 'Stop mapping first: navigation plans on the saved map.';
    if (p.mode !== 'localizing' || !p.saved) return p.note ?? 'No saved map for this floor, so there is nothing to plan on.';
    return null;
  }

  /** The costmap for the saved map in use (rebuilt when the map changes). */
  ensureCostmap(): Costmap | null {
    const p = this.perception();
    const grid: OccupancyGrid | null = p?.mode === 'localizing' ? (p.saved?.grid ?? null) : null;
    if (!grid) {
      this.costmap = null;
      return null;
    }
    if (!this.costmap || this.costmap.grid !== grid) {
      this.costmap = new Costmap(grid, this.params());
      this.lastScanStamp = -1;
    }
    return this.costmap;
  }

  /** Stair skill of the active policy (null: it can't climb). */
  private skill() {
    return stairSkill(this.robot()?.robotId);
  }

  private roomGraph(): RoomGraph | null {
    const doc = this.regions();
    if (!doc) return null;
    const stairs = this.skill();
    if (this.graphDoc !== doc || this.graphStairs !== stairs) {
      this.graph = new RoomGraph(doc, stairs);
      this.graphDoc = doc;
      this.graphStairs = stairs;
    }
    return this.graph;
  }

  /**
   * Saved map of another floor (null: none), loading it in the background on first
   * use (undefined until loaded).
   */
  private floorMap(floor: string): SavedMap | null | undefined {
    const p = this.perception();
    const key = `${this.regions()?.scene}/${this.robot()?.robotId}`;
    if (key !== this.floorMapsKey) {
      this.floorMapsKey = key;
      this.floorMaps.clear();
      this.floorCostmaps.clear();
    }
    const have = this.floorMaps.get(floor);
    if (have === undefined && p) {
      this.floorMaps.set(floor, 'loading');
      void p.floorMap(floor).then((m) => {
        if (this.floorMapsKey === key) this.floorMaps.set(floor, m);
      });
    }
    return have === 'loading' ? undefined : have;
  }

  /**
   * On another floor's saved map (static layers only): is (x, y) free, and can the
   * robot get there from the stair exit `from`? undefined while the map loads.
   */
  private otherFloorCheck(floor: string, x: number, y: number, from: Point): string | null | undefined {
    const map = this.floorMap(floor);
    if (map === undefined) return undefined;
    if (!map) return 'No saved map for that floor';
    let entry = this.floorCostmaps.get(floor);
    if (!entry || entry.cm.grid !== map.grid) {
      entry = { cm: new Costmap(map.grid, this.params()), masks: new Map() };
      this.floorCostmaps.set(floor, entry);
    }
    const cm = entry.cm;
    if (!this.onMap(cm, x, y)) return "Not on this robot's map (it wasn't mapped there)";
    const key = `${from[0].toFixed(2)},${from[1].toFixed(2)}`;
    if (!entry.masks.has(key)) entry.masks.set(key, reachableMask(cm, from));
    const mask = entry.masks.get(key);
    const k = nearestFree(cm, cm.index(x, y), 0.8);
    if (mask && k >= 0 && !mask[k]) return 'Too tight: no gap on its map wide enough for this robot';
    return null;
  }

  private pose(): { x: number; y: number; theta: number } | null {
    return this.perception()?.pose() ?? null;
  }

  /** Every room in the scene, and whether the robot can drive there from where it thinks it is. */
  regionOptions(): RegionOption[] {
    const doc = this.regions();
    const graph = this.roomGraph();
    if (!doc || !graph) return [];
    const p = this.perception();
    const pose = this.pose();
    const cm = this.ensureCostmap();
    const floor = p?.floor ?? null;
    const here = pose && floor ? graph.locate(pose.x, pose.y, floor) : null;
    const blocked = this.unavailableReason();
    // one flood fill on the costmap: which free cells the robot's footprint can reach
    const mask = cm && pose ? reachableMask(cm, [pose.x, pose.y]) : null;
    return doc.regions.map((r) => {
      const base = { id: r.id, label: r.label, floor: r.floor };
      if (blocked) return { ...base, reachable: false, reason: blocked };
      const res = this.checkRegion(r.id, here?.id ?? null, cm);
      if (res.reachable && cm && mask) {
        // on another floor: the first stair entry must be reachable on this floor
        const legs = floor && r.floor !== floor ? this.tripLegs(res.route, floor) : null;
        const tx = legs?.[0]?.kind === 'stairs' ? legs[0].plan.entry.x : r.waypoint.x;
        const ty = legs?.[0]?.kind === 'stairs' ? legs[0].plan.entry.y : r.waypoint.y;
        const k = nearestFree(cm, cm.index(tx, ty), 0.8);
        if (k >= 0 && !mask[k]) return { ...base, reachable: false, reason: legs ? 'Too tight: no way to the stairs on its map' : 'Too tight: no gap on its map wide enough for this robot' };
      }
      return { ...base, reachable: res.reachable, reason: res.reason };
    });
  }

  /**
   * Stair legs of a room route that changes floors (in order), or null if a floor
   * change has no annotated flight.
   */
  private tripLegs(route: string[], startFloor: string): { kind: 'stairs'; plan: StairPlan }[] | null {
    const graph = this.roomGraph();
    const doc = this.regions();
    const skill = this.skill();
    if (!graph || !doc || !skill) return null;
    const out: { kind: 'stairs'; plan: StairPlan }[] = [];
    let floor = startFloor;
    for (let i = 1; i < route.length; i++) {
      const a = graph.region(route[i - 1]), b = graph.region(route[i]);
      if (!a || !b || a.floor === b.floor) continue;
      const conn = graph.connection(a.id, b.id);
      const plan = conn ? planStairs(doc, floor, b.floor, skill, conn, minForward(this.robot()?.robotId)) : null;
      if (!plan) return null;
      out.push({ kind: 'stairs', plan });
      floor = b.floor;
    }
    return out;
  }

  private checkRegion(goalId: string, hereId: string | null, cm: Costmap | null): Reachability {
    const graph = this.roomGraph();
    const region = graph?.region(goalId);
    if (!graph || !region) return { reachable: false, route: [], reason: 'Unknown room' };
    const floor = this.perception()?.floor;
    if (floor && region.floor !== floor) {
      if (!this.skill()) return { reachable: false, route: [], reason: NO_STAIRS_REASON };
      if (!hereId) return { reachable: false, route: [], reason: "Other floor: it can't tell which room it is in" };
      const r = graph.reach(hereId, goalId);
      if (!r.reachable) return r;
      const legs = this.tripLegs(r.route, floor);
      if (!legs?.length) return { reachable: false, route: [], reason: 'Other floor: the stairs on the way are not on its map' };
      const last = legs[legs.length - 1].plan;
      const why = this.otherFloorCheck(region.floor, region.waypoint.x, region.waypoint.y, [last.exit.x, last.exit.y]);
      if (why) return { reachable: false, route: [], reason: why };
      return r; // (undefined: that floor's map is still loading; checked again on arrival)
    }
    if (hereId) {
      const r = graph.reach(hereId, goalId);
      if (!r.reachable) return r;
      if (cm && !this.onMap(cm, region.waypoint.x, region.waypoint.y)) return { reachable: false, route: [], reason: "Not on this robot's map (it wasn't mapped there)" };
      return r;
    }
    if (cm && !this.onMap(cm, region.waypoint.x, region.waypoint.y)) return { reachable: false, route: [], reason: "Not on this robot's map (it wasn't mapped there)" };
    return { reachable: true, route: [goalId] };
  }

  private onMap(cm: Costmap, x: number, y: number): boolean {
    cm.update();
    return nearestFree(cm, cm.index(x, y), 0.8) >= 0;
  }

  goToRegion(regionId: string): NavStatus {
    const graph = this.roomGraph();
    const region = graph?.region(regionId);
    if (!graph || !region) return this.fail({ label: regionId, x: 0, y: 0, regionId }, `Unknown room "${regionId}".`);
    const goal: NavGoal = { regionId, label: region.label, x: region.waypoint.x, y: region.waypoint.y, yaw: region.waypoint.yaw };
    const why = this.unavailableReason();
    if (why) return this.fail(goal, why, 'unavailable');
    const cm = this.ensureCostmap();
    const pose = this.pose();
    const floor = this.perception()?.floor ?? null;
    const here = pose && floor ? graph.locate(pose.x, pose.y, floor) : null;
    const reach = this.checkRegion(regionId, here?.id ?? null, cm);
    if (!reach.reachable) return this.fail(goal, `Can't reach ${region.label}: ${reach.reason}.`);
    const route = reach.route.map((id) => graph.region(id)?.label ?? id);
    if (floor && region.floor !== floor) {
      // multi-floor trip: drive to each flight's entry, walk it, then drive to the goal
      const stairs = this.tripLegs(reach.route, floor) ?? [];
      const legs: Leg[] = [];
      for (const s of stairs) {
        const e = s.plan.entry;
        legs.push({ kind: 'drive', goal: { label: 'the stairs', x: e.x, y: e.y, yaw: e.yaw } }, s);
      }
      legs.push({ kind: 'drive', goal });
      return this.startTrip(goal, legs, route);
    }
    return this.start(goal, route);
  }

  goToPoint(x: number, y: number, label = 'the selected spot'): NavStatus {
    const goal: NavGoal = { label, x, y };
    const why = this.unavailableReason();
    if (why) return this.fail(goal, why, 'unavailable');
    return this.start(goal, []);
  }

  cancel(message = 'Cancelled.'): void {
    if (!this.active && !this.status.goal) return;
    this.endTrip();
    this.halt();
    this.set({ state: 'idle', path: [], message, remaining: undefined, stairs: undefined });
  }

  /** Forget the goal without a message (robot reset / scene change). */
  reset(): void {
    this.endTrip();
    this.halt();
    this.costmap?.clearLive();
    this.set({ state: 'idle', goal: null, path: [], route: [], message: undefined, remaining: undefined, stairs: undefined });
  }

  /** Drop any multi-floor legs and stop a stair traversal (releasing localization). */
  private endTrip(): void {
    this.stair?.abort();
    this.stair = null;
    this.legs = [];
    this.tripRoute = null;
  }

  private halt(): void {
    this.cmd = { vx: 0, vy: 0, wz: 0 };
    this.robot()?.setVelocityCommand(0, 0, 0);
  }

  private fail(goal: NavGoal, message: string, state: NavState = 'failed'): NavStatus {
    if (this.active) this.halt();
    this.endTrip();
    this.set({ state, goal, path: [], route: [], message, remaining: undefined, stairs: undefined });
    return this.status;
  }

  private start(goal: NavGoal, route: string[]): NavStatus {
    this.endTrip();
    return this.startLeg(goal, goal, route);
  }

  private startTrip(goal: NavGoal, legs: Leg[], route: string[]): NavStatus {
    this.endTrip();
    this.legs = legs.slice(1);
    this.tripRoute = route;
    const first = legs[0];
    if (first.kind !== 'drive') return this.fail(goal, 'Internal: a trip starts with a drive.');
    this.log(`trip: ${legs.map((l) => (l.kind === 'drive' ? `drive ${l.goal.label}` : `stairs ${l.plan.from}->${l.plan.to}`)).join(', ')}`);
    return this.startLeg(goal, first.goal, route);
  }

  /** Next leg of a multi-floor trip, or arrive. */
  private nextLeg(): void {
    const goal = this.status.goal!;
    const leg = this.legs.shift();
    if (!leg) return;
    this.halt();
    if (leg.kind === 'stairs') {
      const prm = this.params();
      this.stair = new StairTraversal(leg.plan, { perception: this.perception, robot: this.robot, command: (vx, vy, wz) => this.drive(vx, wz, this.lastDt, prm, vy) }, prm.radius);
      this.log(`stairs ${leg.plan.dir} to ${leg.plan.to}`);
      this.set({ state: 'following', path: [], remaining: undefined, message: this.stair.message, stairs: { phase: this.stair.phase, dir: leg.plan.dir, to: leg.plan.to } });
      return;
    }
    this.set({ stairs: undefined });
    this.startLeg(goal, leg.goal, this.tripRoute ?? []);
  }

  private startLeg(goal: NavGoal, target: NavGoal, route: string[]): NavStatus {
    this.target = target;
    this.recoveries = 0;
    this.blockedSince = -1;
    this.recoverUntil = -1;
    this.bestRemaining = Infinity;
    this.progressAt = this.now;
    this.pathIdx = 0;
    this.costmap?.clearLive();
    this.set({ goal, route, path: [], message: undefined });
    if (!this.replan()) return this.status;
    this.deadline = this.now + 40 + 8 * (this.status.remaining ?? 0);
    this.set({ state: 'following', message: undefined });
    return this.status;
  }

  /**
   * Plan from the current estimate to the goal. Returns false (and fails) if
   * there is no path. With `keepIfValid`, the current path is kept unless it is
   * now blocked or the new one is clearly shorter (stops route flip-flopping).
   */
  private replan(keepIfValid = false, why = 'plan'): boolean {
    const goal = this.target;
    const cm = this.ensureCostmap();
    const pose = this.pose();
    if (!goal || !cm || !pose) {
      this.fail(this.status.goal ?? goal ?? { label: '?', x: 0, y: 0 }, 'Lost the map or the pose estimate.');
      return false;
    }
    const t0 = performance.now();
    const res = planPath(cm, [pose.x, pose.y], [goal.x, goal.y]);
    this.planMs = performance.now() - t0;
    this.lastPlan = this.now;
    if (!res.ok) {
      this.fail(this.status.goal ?? goal, `No path to ${goal.label}: ${res.reason}.`);
      return false;
    }
    if (keepIfValid && this.status.path.length > 1 && !this.pathBlockedFrom(cm, this.status.path, this.pathIdx)) {
      const cur = this.status.remaining ?? Infinity;
      if (res.length > 0.8 * cur - 0.3) return true;
    }
    this.log(`${why}: ${res.length.toFixed(1)} m from ${pose.x.toFixed(2)},${pose.y.toFixed(2)} (live ${cm.liveObstacles})`);
    this.pathIdx = 0;
    // progress is measured along the new path from here
    this.bestRemaining = res.length;
    this.progressAt = this.now;
    this.set({ path: res.path, remaining: res.length, route: this.tripRoute ?? this.routeOf(res.path) });
    return true;
  }

  /** Rooms the path passes through, in order (labels). */
  private routeOf(path: Point[]): string[] {
    const doc = this.regions();
    const floor = this.perception()?.floor;
    if (!doc || !floor) return [];
    const rooms = doc.regions.filter((r) => r.floor === floor);
    const out: string[] = [];
    for (let i = 0; i < path.length; i += 3) {
      const r = rooms.find((q) => pointInPolygon(path[i][0], path[i][1], q.polygon));
      if (r && out[out.length - 1] !== r.label) out.push(r.label);
    }
    return out;
  }

  /** The rest of `path` (from index `from`) crosses a lethal cell. */
  private pathBlockedFrom(cm: Costmap, path: Point[], from: number): boolean {
    for (let i = from + 2; i < path.length; i++) {
      const k = cm.index(path[i][0], path[i][1]);
      if (k < 0 || cm.cost[k] >= LETHAL) return true;
    }
    return false;
  }

  /**
   * One control step (called by the sim at the policy rate, in sim time). Only
   * the robot's own map, scan and pose estimate are used.
   */
  tick(now: number, dt: number): void {
    this.now = now;
    this.lastDt = dt;
    if (!this.active) return;
    if (this.stair) {
      this.tickStairs(now, dt);
      return;
    }
    const ctl = this.robot();
    const p = this.perception();
    const cm = this.ensureCostmap();
    const pose = this.pose();
    const goal = this.target;
    if (!ctl || !p || !cm || !pose || !goal) {
      this.fail(this.status.goal ?? goal ?? { label: '?', x: 0, y: 0 }, this.unavailableReason() ?? 'Lost localization.');
      return;
    }
    const prm = this.params();
    if (now > this.deadline) {
      this.fail(this.status.goal ?? goal, `Gave up on ${goal.label}: taking far too long.`);
      return;
    }

    // new LiDAR sweep -> obstacle layer (not while tilted: those scans are garbage)
    const scan = p.upright() ? p.lastScan : null;
    if (scan && scan.stamp !== this.lastScanStamp) {
      this.lastScanStamp = scan.stamp;
      cm.addScan(scan, pose, now);
    }
    const depth = p.lastDepthScan;
    if (depth && depth.stamp !== this.lastDepthStamp) {
      this.lastDepthStamp = depth.stamp;
      cm.addScan(depth, pose, now, 1);
    }

    // The robot is down (its own attitude estimate says so): wait for it to stand.
    const up = -(ctl.sensors?.gravity[2] ?? -1);
    if (up < 0.6) {
      this.halt();
      if (this.status.state !== 'waiting') this.set({ state: 'waiting', message: 'Fell over: waiting to stand up.' });
      this.progressAt = now;
      return;
    }
    if (this.status.state === 'waiting') {
      this.set({ state: 'following', message: undefined });
      if (!this.replan()) return;
    }

    // backing up out of a dead end
    if (this.status.state === 'recovering') {
      const backed = Math.hypot(pose.x - this.recoverStart[0], pose.y - this.recoverStart[1]);
      if (now < this.recoverUntil && backed < 0.35 && this.clearBehind(prm.radius)) {
        this.drive(-0.2, 0, dt, prm);
        return;
      }
      this.halt();
      this.set({ state: 'following', message: `Trying again (${this.recoveries}/${MAX_RECOVERIES})` });
      if (!this.replan()) return;
    }

    let path = this.status.path;
    // periodic replan (new obstacles, drift in the estimate), or if the path ahead is now blocked
    if (this.pathAheadBlocked(cm, path)) {
      if (!this.replan(false, 'path blocked')) return;
      path = this.status.path;
    } else if (now - this.lastPlan > REPLAN_EVERY) {
      if (!this.replan(true, 'periodic')) return;
      path = this.status.path;
    }
    if (path.length === 0) return;

    // closest path point, searched forward from the last one
    let best = this.pathIdx, bd = Infinity;
    for (let i = this.pathIdx; i < Math.min(path.length, this.pathIdx + 40); i++) {
      const d = Math.hypot(path[i][0] - pose.x, path[i][1] - pose.y);
      if (d < bd) {
        bd = d;
        best = i;
      }
    }
    this.pathIdx = best;
    let remaining = bd;
    for (let i = best + 1; i < path.length; i++) remaining += Math.hypot(path[i][0] - path[i - 1][0], path[i][1] - path[i - 1][1]);
    const toGoal = Math.hypot(goal.x - pose.x, goal.y - pose.y);
    const end = path[path.length - 1];
    const toEnd = Math.hypot(end[0] - pose.x, end[1] - pose.y);

    // progress watchdog
    if (remaining < this.bestRemaining - 0.15) {
      this.bestRemaining = remaining;
      this.progressAt = now;
    } else if (now - this.progressAt > (toEnd < 0.6 ? 4 : STALL_TIME)) {
      // Stalled right next to the goal (furniture, a tight corner): close enough.
      if (toEnd < 0.6) {
        this.arrive(goal, toGoal);
        return;
      }
      this.startRecovery(pose, 'No progress');
      return;
    }

    // arrived: then turn to the room's heading
    if (toEnd < prm.goalTolerance || (this.status.state === 'turning' && toEnd < prm.goalTolerance * 2)) {
      if (goal.yaw !== undefined) {
        const e = wrap(goal.yaw - pose.theta);
        if (this.status.state !== 'turning') this.turnStart = now;
        // turn to the room's heading (give up on it after 8 s, e.g. wedged in a corner)
        if (Math.abs(e) > 0.12 && now - this.turnStart < 8) {
          if (this.status.state !== 'turning') this.set({ state: 'turning', remaining: 0, message: 'Turning to face the room' });
          this.drive(0, clamp(1.5 * e, -prm.maxTurn, prm.maxTurn), dt, prm, 0, e);
          return;
        }
      }
      this.arrive(goal, toGoal);
      return;
    }

    // pure pursuit: aim at the path point one lookahead ahead
    // shorter lookahead in tight spots, so the robot doesn't cut door jambs
    const v = Math.abs(this.cmd.vx);
    const k0 = cm.index(pose.x, pose.y);
    const room = k0 >= 0 ? cm.dist[k0] : 1;
    const L = clamp(prm.lookahead * (0.7 + 0.6 * v) * clamp((room - prm.radius) / 0.35, 0.5, 1), 0.3, 1.2);
    let target = end;
    for (let i = best; i < path.length; i++) {
      if (Math.hypot(path[i][0] - pose.x, path[i][1] - pose.y) >= L) {
        target = path[i];
        break;
      }
    }
    const dx = target[0] - pose.x, dy = target[1] - pose.y;
    const c = Math.cos(pose.theta), s = Math.sin(pose.theta);
    const lx = c * dx + s * dy, ly = -s * dx + c * dy;
    const alpha = Math.atan2(ly, lx);
    const vmax = prm.maxSpeed * clamp(this.speedScale(), 0.3, 1);

    // Tight spot (doorway): line up first, then go straight through.
    const tight = room < prm.radius + 0.12;
    // Cross-track error to the nearest path point, corrected by side-stepping
    // (both robots can walk sideways).
    const bx = path[best][0] - pose.x, by = path[best][1] - pose.y;
    const cross = -s * bx + c * by;
    const vy = Math.abs(alpha) < 0.5 ? clamp(1.2 * cross, -0.2, 0.2) : 0;

    // turn in place when facing well away from the path
    if (Math.abs(alpha) > (tight ? 0.35 : 0.9)) {
      this.drive(0, Math.sign(alpha) * Math.min(prm.maxTurn, 0.3 + Math.abs(alpha)), dt, prm, 0, alpha);
      this.blockedSince = -1;
      this.set({ state: 'following', remaining });
      return;
    }
    // speed: slower in tight spots, while turning, and on the final approach
    const clearance = room;
    let vx = vmax * clamp(1 - Math.abs(alpha) / 1.2, 0.25, 1);
    vx = Math.min(vx, vmax * clamp((clearance - prm.radius) / 0.4 + 0.4, 0.4, 1));
    vx = Math.min(vx, Math.max(0.15, 0.7 * toEnd));
    const curvature = (2 * Math.sin(alpha)) / Math.max(0.3, Math.hypot(lx, ly));
    const wz = clamp(curvature * vx + 0.6 * alpha, -prm.maxTurn, prm.maxTurn);

    // collision guard on the live scan
    const ahead = this.obstacleAhead(prm.radius, vx);
    if (ahead !== 0) {
      if (this.blockedSince < 0) this.blockedSince = now;
      const stuck = now - this.blockedSince;
      if (stuck > BLOCKED_RECOVER) {
        this.startRecovery(pose, 'Blocked');
        return;
      }
      if (stuck > BLOCKED_REPLAN && now - this.lastPlan > BLOCKED_REPLAN) {
        cm.update();
        if (!this.replan()) return;
      }
      if (this.status.state !== 'blocked') this.set({ state: 'blocked', message: 'Something in the way: replanning' });
      // stop; ease away from the side the obstacle is on (usually a door jamb)
      this.drive(0, -ahead * 0.3, dt, prm, -ahead * 0.12);
      return;
    } else {
      this.blockedSince = -1;
      if (this.status.state !== 'following') this.set({ state: 'following', message: undefined });
    }
    this.drive(vx, wz, dt, prm, vy, alpha);
    if (Math.abs((this.status.remaining ?? 0) - remaining) > 0.05) this.set({ remaining });
  }

  /** Walk the current stair flight; on success go on with the next leg. */
  private tickStairs(now: number, dt: number): void {
    const st = this.stair!;
    const phase = st.tick(now, dt);
    const goal = this.status.goal!;
    if (phase === 'failed') {
      this.log(`stairs failed: ${st.message}`);
      this.fail(goal, `Stopped on the way to ${goal.label}: ${st.message}`);
      return;
    }
    if (phase === 'done') {
      this.log(`stairs done (${st.plan.to})`);
      this.stair = null;
      this.costmap?.clearLive();
      this.nextLeg();
      return;
    }
    const s = this.status.stairs;
    if (!s || s.phase !== phase || this.status.message !== st.message)
      this.set({ message: st.message, stairs: { phase, dir: st.plan.dir, to: st.plan.to } });
  }

  private arrive(goal: NavGoal, toGoal: number): void {
    if (this.legs.length) {
      this.log(`reached ${goal.label} (${toGoal.toFixed(2)} m)`);
      this.nextLeg();
      return;
    }
    this.halt();
    const off = toGoal > 0.35 ? ` (stopped ${toGoal.toFixed(1)} m short)` : '';
    this.log(`arrived ${toGoal.toFixed(2)} m from goal`);
    this.set({ state: 'arrived', remaining: 0, path: [], message: `Arrived at ${goal.label}${off}.` });
  }

  private startRecovery(pose: { x: number; y: number }, why: string): boolean {
    this.recoveries++;
    if (this.recoveries > MAX_RECOVERIES) {
      this.fail(this.status.goal ?? this.target!, `Gave up: ${why.toLowerCase()} after ${MAX_RECOVERIES} tries.`);
      return false;
    }
    this.recoverStart = [pose.x, pose.y];
    this.recoverUntil = this.now + 2.5;
    this.blockedSince = -1;
    this.progressAt = this.now;
    this.bestRemaining = Infinity;
    this.log(`recovery ${this.recoveries}: ${why}`);
    this.set({ state: 'recovering', message: `${why}: backing up` });
    return true;
  }

  /** Acceleration-limited command. */
  private drive(vx: number, wz: number, dt: number, prm: NavParams, vy = 0, headingError?: number): void {
    const dv = prm.accel * dt, dw = 3 * dt;
    this.cmd.vx += clamp(vx - this.cmd.vx, -dv, dv);
    this.cmd.vy += clamp(vy - this.cmd.vy, -dv, dv);
    this.cmd.wz += clamp(wz - this.cmd.wz, -dw, dw);
    this.robot()?.setVelocityCommand(this.cmd.vx, this.cmd.vy, this.cmd.wz, headingError);
  }

  /**
   * Scan returns inside the box the robot is about to drive through (body
   * width, a stopping distance ahead). Returns 0 if clear, else +1 if most of
   * them are on the left, -1 if on the right.
   */
  private obstacleAhead(radius: number, vx: number): number {
    const p = this.perception();
    const reach = radius + 0.15 + 0.6 * Math.max(0, vx);
    const half = radius * 0.75;
    let n = 0, side = 0;
    for (const scan of [p?.lastScan, p?.lastDepthScan]) {
      if (!scan) continue;
      for (let i = 0; i < scan.count; i++) {
        const x = scan.xy[i * 2], y = scan.xy[i * 2 + 1];
        if (x > 0.05 && x < reach && Math.abs(y) < half) {
          n++;
          side += Math.sign(y);
        }
      }
    }
    return n >= 3 ? (side >= 0 ? 1 : -1) : 0;
  }

  private clearBehind(radius: number): boolean {
    const scan = this.perception()?.lastScan;
    if (!scan) return true;
    let n = 0;
    for (let i = 0; i < scan.count; i++) {
      const x = scan.xy[i * 2], y = scan.xy[i * 2 + 1];
      if (x < -0.05 && x > -(radius + 0.3) && Math.abs(y) < radius && ++n >= 3) return false;
    }
    return true;
  }

  /** Any of the next ~2 m of path crosses a lethal cell (a new obstacle). */
  private pathAheadBlocked(cm: Costmap, path: Point[]): boolean {
    if (path.length < 2) return false;
    cm.update();
    const endIdx = Math.min(path.length - 1, this.pathIdx + 20);
    for (let i = this.pathIdx + 3; i < endIdx; i++) {
      const k = cm.index(path[i][0], path[i][1]);
      if (k < 0 || cm.cost[k] >= LETHAL) return true;
    }
    return false;
  }
}

/** Short-hand used by the UI for one-line status. */
export function navSummary(s: NavStatus): string {
  const g = s.goal?.label ?? '';
  switch (s.state) {
    case 'following':
      if (s.stairs) return `${s.message ?? (s.stairs.dir === 'up' ? 'Climbing the stairs' : 'Going down the stairs')} (to ${g})`;
      return `Going to ${g}${s.remaining !== undefined ? ` · ${s.remaining.toFixed(1)} m` : ''}`;
    case 'turning':
      return `At ${g}: turning`;
    case 'blocked':
      return `Blocked on the way to ${g}`;
    case 'recovering':
      return `Backing up (${g})`;
    case 'waiting':
      return 'Fell over: waiting to stand';
    case 'arrived':
      return s.message ?? `Arrived at ${g}`;
    case 'failed':
    case 'unavailable':
      return s.message ?? 'Navigation unavailable';
    default:
      return s.message ?? '';
  }
}

