/** Shared helpers for decor builders: seeded RNG, polygons, ground sampling, shader patches. */
import * as THREE from 'three';
import type { DecorContext, DecorItem } from './types';

export type Vec2 = [number, number];
export type Rng = () => number;

/** mulberry32: small, fast, deterministic. */
export function makeRng(seed: number): Rng {
  let a = (seed * 2654435761) >>> 0 || 0x9e3779b9;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export const range = (rng: Rng, a: number, b: number) => a + (b - a) * rng();

/** Hash-based 2D value noise in [0, 1] (deterministic, no tables). */
export function hash2(x: number, y: number, seed = 0): number {
  let h = Math.imul(x | 0, 374761393) + Math.imul(y | 0, 668265263) + Math.imul(seed | 0, 1442695041);
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
}

export function valueNoise(x: number, y: number, seed = 0): number {
  const xi = Math.floor(x), yi = Math.floor(y);
  const tx = x - xi, ty = y - yi;
  const sx = tx * tx * (3 - 2 * tx), sy = ty * ty * (3 - 2 * ty);
  const a = hash2(xi, yi, seed), b = hash2(xi + 1, yi, seed);
  const c = hash2(xi, yi + 1, seed), d = hash2(xi + 1, yi + 1, seed);
  return (a + (b - a) * sx) * (1 - sy) + (c + (d - c) * sx) * sy;
}

/** 3D value noise in [0, 1], for displacing rocks and bushes. */
export function noise3(x: number, y: number, z: number, seed = 0): number {
  const zi = Math.floor(z), tz = z - zi;
  const sz = tz * tz * (3 - 2 * tz);
  const a = valueNoise(x + zi * 17.13, y + zi * 31.7, seed);
  const b = valueNoise(x + (zi + 1) * 17.13, y + (zi + 1) * 31.7, seed);
  return a + (b - a) * sz;
}

export function fbm3(x: number, y: number, z: number, seed = 0, oct = 3): number {
  let s = 0, amp = 0.5, f = 1, tot = 0;
  for (let i = 0; i < oct; i++) {
    s += amp * noise3(x * f, y * f, z * f, seed + i * 7);
    tot += amp;
    amp *= 0.5;
    f *= 2.03;
  }
  return s / tot;
}

export function pointInPolygon(x: number, y: number, poly: Vec2[]): boolean {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const [xi, yi] = poly[i];
    const [xj, yj] = poly[j];
    if (yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
}

export function polygonArea(poly: Vec2[]): number {
  let a = 0;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) a += (poly[j][0] + poly[i][0]) * (poly[j][1] - poly[i][1]);
  return Math.abs(a / 2);
}

export function bbox(poly: Vec2[]): { minX: number; minY: number; maxX: number; maxY: number } {
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (const [x, y] of poly) {
    minX = Math.min(minX, x); maxX = Math.max(maxX, x);
    minY = Math.min(minY, y); maxY = Math.max(maxY, y);
  }
  return { minX, minY, maxX, maxY };
}

/** Optional `exclude: [[x,y],...][]` holes on any polygon item. */
export function excludes(item: DecorItem): Vec2[][] {
  const e = item.exclude;
  return Array.isArray(e) ? (e as Vec2[][]).filter((p) => Array.isArray(p) && p.length >= 3) : [];
}

export function insideItem(x: number, y: number, poly: Vec2[], holes: Vec2[][]): boolean {
  if (!pointInPolygon(x, y, poly)) return false;
  for (const h of holes) if (pointInPolygon(x, y, h)) return false;
  return true;
}

/**
 * Candidate points for a kind with `points` or `polygon` + `density` (items / m²), jittered grid so
 * spacing is even but not regular.
 */
export function scatter(item: DecorItem, rng: Rng, defaultDensity: number, lowQuality: boolean, minGap = 0): Vec2[] {
  if (Array.isArray(item.points)) return (item.points as Vec2[]).map((p) => [p[0], p[1]]);
  const poly = item.polygon;
  if (!poly || poly.length < 3) return [];
  const holes = excludes(item);
  let density = typeof item.density === 'number' ? item.density : defaultDensity;
  if (lowQuality) density /= 4;
  if (density <= 0) return [];
  const step = Math.max(1 / Math.sqrt(density), minGap);
  const b = bbox(poly);
  const out: Vec2[] = [];
  for (let y = b.minY + step * rng() * 0.5; y < b.maxY; y += step) {
    for (let x = b.minX + step * rng() * 0.5; x < b.maxX; x += step) {
      const px = x + (rng() - 0.5) * step * 0.9;
      const py = y + (rng() - 0.5) * step * 0.9;
      if (insideItem(px, py, poly, holes)) out.push([px, py]);
    }
  }
  return out;
}

/**
 * Ground under (x, y) for a single item, robust to colliders at the point itself (tree trunks,
 * hedge boxes): average of the lowest 3 of 4 samples on a ring of radius r. Returns null when the
 * ring is not on continuous ground (edge of a step, under a bench, off the map).
 */
export function groundRing(ctx: DecorContext, x: number, y: number, r = 0.35, maxDiff = 0.12): number | null {
  const hs: number[] = [];
  for (const [dx, dy] of [[r, 0], [-r, 0], [0, r], [0, -r]]) {
    const h = ctx.groundHeight(x + dx, y + dy);
    if (h === null) return null;
    hs.push(h);
  }
  hs.sort((a, b) => a - b);
  if (hs[2] - hs[0] > maxDiff + r * 0.5) return null;
  return (hs[0] + hs[1] + hs[2]) / 3;
}

/** Ground at (x, y) for small items (flowers): the point and a small cross must agree. */
export function groundPoint(ctx: DecorContext, x: number, y: number, r = 0.12, maxDiff = 0.05): number | null {
  const h = ctx.groundHeight(x, y);
  if (h === null) return null;
  for (const [dx, dy] of [[r, 0], [-r, 0], [0, r], [0, -r]]) {
    const n = ctx.groundHeight(x + dx, y + dy);
    if (n === null || Math.abs(n - h) > maxDiff) return null;
  }
  return h;
}

export function scaleRange(item: DecorItem, def: [number, number]): [number, number] {
  const s = item.scale;
  if (Array.isArray(s) && s.length === 2) return [Number(s[0]), Number(s[1])];
  if (typeof s === 'number') return [s, s];
  return def;
}

export const prefersReducedMotion = () =>
  typeof matchMedia !== 'undefined' && matchMedia('(prefers-reduced-motion: reduce)').matches;

/**
 * Double-sided foliage keeps its authored normals on both faces (three flips them on back faces,
 * which turns leaf cards with "crown" normals black from behind).
 */
export function keepNormalsOnBackFaces(shader: { fragmentShader: string }): void {
  shader.fragmentShader = shader.fragmentShader.replace(
    '#include <normal_fragment_begin>',
    THREE.ShaderChunk.normal_fragment_begin.replace(/normal \*= faceDirection;/, ''),
  );
}

/** Merge non-indexed or indexed geometries with the same attributes (position, normal, uv, color). */
export function mergeGeometries(geos: THREE.BufferGeometry[]): THREE.BufferGeometry {
  const parts = geos.map((g) => (g.index ? g.toNonIndexed() : g));
  const names = ['position', 'normal', 'uv', 'color'].filter((n) => parts.every((g) => g.getAttribute(n)));
  let count = 0;
  for (const g of parts) count += g.getAttribute('position').count;
  const out = new THREE.BufferGeometry();
  for (const n of names) {
    const size = parts[0].getAttribute(n).itemSize;
    const arr = new Float32Array(count * size);
    let o = 0;
    for (const g of parts) {
      const a = g.getAttribute(n) as THREE.BufferAttribute;
      for (let i = 0; i < a.count; i++) for (let k = 0; k < size; k++) arr[o++] = a.array[i * size + k] as number;
    }
    out.setAttribute(n, new THREE.BufferAttribute(arr, size));
  }
  for (let i = 0; i < parts.length; i++) {
    if (parts[i] !== geos[i]) parts[i].dispose();
  }
  out.computeBoundingSphere();
  out.computeBoundingBox();
  return out;
}

/** Collects disposables so a decor handle can free everything it made. */
export class Bin {
  private items: { dispose: () => void }[] = [];
  add<T extends { dispose: () => void }>(x: T): T {
    this.items.push(x);
    return x;
  }
  dispose(): void {
    for (const x of this.items) x.dispose();
    this.items = [];
  }
}
