/**
 * NavigationService: turn goals ("go to the kitchen") into velocity commands.
 *
 * Phase 1 ships only the interface and a stub. A real implementation will plan on
 * the region graph (regions.json connections), then follow a metric path inside
 * each region with a local controller (e.g. pure pursuit or MPC) that calls
 * RobotController.setVelocityCommand at the policy rate.
 */
import type { RobotController } from '../sim/RobotController';
import type { RegionsDoc } from './regions';

export type NavState = 'idle' | 'planning' | 'following' | 'arrived' | 'failed' | 'unavailable';

export interface NavStatus {
  state: NavState;
  goal: { regionId?: string; path?: [number, number][] } | null;
  /** Remaining straight-line distance to the goal (m), if known. */
  remaining?: number;
  message?: string;
}

export interface NavigationService {
  /** Plan to a region's waypoint and start following. Resolves when the goal is accepted. */
  goToRegion(regionId: string): Promise<NavStatus>;
  /** Follow an explicit list of (x, y) points on the current floor. */
  followPath(points: [number, number][]): Promise<NavStatus>;
  /** Cancel any goal and command zero velocity. */
  stop(): void;
  getStatus(): NavStatus;
  /** Subscribe to status changes; returns an unsubscribe function. */
  onStatus(listener: (s: NavStatus) => void): () => void;
}

/** Stub: validates goals against the region list, then reports that navigation is not built yet. */
export class StubNavigationService implements NavigationService {
  private status: NavStatus = { state: 'unavailable', goal: null, message: 'Navigation arrives in a later phase.' };
  private listeners = new Set<(s: NavStatus) => void>();

  constructor(
    private readonly robot: () => RobotController | null,
    private readonly regions: () => RegionsDoc | null,
  ) {}

  async goToRegion(regionId: string): Promise<NavStatus> {
    const doc = this.regions();
    const region = doc?.regions.find((r) => r.id === regionId);
    this.set(
      region
        ? { state: 'unavailable', goal: { regionId }, message: `Would plan to "${region.label}", but navigation is not implemented yet.` }
        : { state: 'failed', goal: { regionId }, message: `Unknown region "${regionId}".` },
    );
    return this.status;
  }

  async followPath(points: [number, number][]): Promise<NavStatus> {
    this.set({ state: 'unavailable', goal: { path: points }, message: 'Path following is not implemented yet.' });
    return this.status;
  }

  stop(): void {
    this.robot()?.setVelocityCommand(0, 0, 0);
    this.set({ state: 'idle', goal: null });
  }

  getStatus(): NavStatus {
    return this.status;
  }

  onStatus(listener: (s: NavStatus) => void): () => void {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  }

  private set(s: NavStatus) {
    this.status = s;
    for (const l of this.listeners) l(s);
  }
}
