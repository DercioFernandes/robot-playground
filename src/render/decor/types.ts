import type * as THREE from 'three';

export interface DecorItem {
  /** "grass" | "flowers" | "bushes" | "rocks" | "trees" | "hedge" (see docs/SCENE_CONTRACT.md). */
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

/** What one kind builder returns. */
export interface DecorPart {
  object: THREE.Object3D;
  update?: (t: number) => void;
  dispose: () => void;
  triangles: number;
}
