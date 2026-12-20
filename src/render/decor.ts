/**
 * Visual-only scene decoration (grass, flowers, bushes, rocks, ...), described by
 * `scene.json` → `decor: DecorItem[]` and built here. Nothing in this module is
 * simulated: anything the robot should collide with belongs in the MJCF.
 *
 * Coordinates are MuJoCo world (meters, z up); the returned object is added under
 * the renderer's z-up root group, so no axis conversion is needed.
 */
import * as THREE from 'three';

export interface DecorItem {
  /** Decor type, e.g. "grass" | "flowers" | "bushes" | "rocks" (see buildDecor). */
  kind: string;
  /** Area to fill, as a 2D polygon in world x/y. */
  polygon?: [number, number][];
  /** Items per square meter (kind-specific meaning). */
  density?: number;
  seed?: number;
  /** Any kind-specific options. */
  [option: string]: unknown;
}

export interface DecorContext {
  sceneId: string;
  /** Height of the highest collision surface under (x, y), or null if none. */
  groundHeight: (x: number, y: number) => number | null;
  /** Resolve a path under public/ (handles the GitHub Pages base path). */
  url: (path: string) => string;
  /** Lower-detail mode for slow / mobile devices. */
  lowQuality: boolean;
}

export interface DecorHandle {
  object: THREE.Object3D;
  /** Called every frame with elapsed seconds (wind sway etc.). */
  update?: (t: number) => void;
  dispose?: () => void;
}

/** Build all decor items for a scene. Unknown kinds are skipped with a warning. */
export async function buildDecor(items: DecorItem[], ctx: DecorContext): Promise<DecorHandle> {
  const group = new THREE.Group();
  group.name = 'decor';
  for (const item of items) console.warn(`decor kind "${item.kind}" not implemented`, ctx.sceneId);
  return { object: group };
}
