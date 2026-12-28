/**
 * Visual-only scene decoration, described by `scene.json` → `decor: DecorItem[]` (schema in
 * docs/SCENE_CONTRACT.md) and built here. Nothing in this module is simulated: anything the robot
 * should collide with belongs in the MJCF.
 *
 * Kinds: grass, flowers, bushes, rocks, trees, hedge, plus the night-scene kinds fireworks, sea,
 * nightsky and shell (a roof / facade glTF that hides while the camera looks inside). Implementations
 * live in ./decor/*.
 * Everything is instanced and generated procedurally (canvas textures, seeded RNG), so the same
 * scene.json always produces the same garden.
 *
 * Coordinates are MuJoCo world (meters, z up); the returned object is added under the renderer's
 * z-up root group, so no axis conversion is needed.
 */
import * as THREE from 'three';
import type { DecorContext, DecorHandle, DecorItem, DecorPart } from './decor/types';
import { buildGrass, GRASS_TRI_BUDGET } from './decor/grass';
import { buildTrees } from './decor/trees';
import { buildBushesAndHedges, buildFlowers } from './decor/plants';
import { buildRocks } from './decor/rocks';
import { buildFireworks } from './decor/fireworks';
import { buildSea } from './decor/sea';
import { buildNightSky } from './decor/nightsky';
import { buildShells } from './decor/shell';

export type { DecorContext, DecorHandle, DecorItem } from './decor/types';

const KINDS = new Set(['grass', 'flowers', 'bushes', 'rocks', 'trees', 'hedge', 'fireworks', 'sea', 'nightsky', 'shell']);

/** Build all decor items for a scene. Unknown kinds are skipped with a warning. */
export async function buildDecor(items: DecorItem[], ctx: DecorContext): Promise<DecorHandle> {
  const t0 = performance.now();
  const group = new THREE.Group();
  group.name = 'decor';
  const byKind = (k: string) => items.filter((i) => i.kind === k);
  for (const item of items) if (!KINDS.has(item.kind)) console.warn(`decor kind "${item.kind}" not implemented`, ctx.sceneId);

  const parts: DecorPart[] = [];
  const add = (p: DecorPart | null) => {
    if (p) {
      parts.push(p);
      group.add(p.object);
    }
  };
  // Yield between kinds so the loading UI stays responsive.
  const tick = () => new Promise((r) => setTimeout(r, 0));
  const grass = byKind('grass');
  for (const g of grass) {
    try {
      add(buildGrass(g, ctx, GRASS_TRI_BUDGET / grass.length));
    } catch (e) {
      console.warn('decor grass', e);
    }
    await tick();
  }
  const builders: [string, () => DecorPart | null][] = [
    ['trees', () => buildTrees(byKind('trees'), ctx)],
    ['bushes', () => buildBushesAndHedges(byKind('bushes'), byKind('hedge'), ctx)],
    ['flowers', () => (byKind('flowers').length ? buildFlowers(byKind('flowers'), ctx) : null)],
    ['rocks', () => (byKind('rocks').length ? buildRocks(byKind('rocks'), ctx) : null)],
    ['nightsky', () => buildNightSky(byKind('nightsky'), ctx)],
    ['sea', () => buildSea(byKind('sea'), ctx)],
    ['fireworks', () => buildFireworks(byKind('fireworks'), ctx)],
    ['shell', () => buildShells(byKind('shell'), ctx)],
  ];
  for (const [name, build] of builders) {
    try {
      add(build());
    } catch (e) {
      console.warn(`decor ${name}`, e);
    }
    await tick();
  }
  const tris = parts.reduce((a, p) => a + p.triangles, 0);
  group.userData.triangles = tris;
  console.info(`decor ${ctx.sceneId}: ${items.length} items, ~${Math.round(tris / 1000)}k tris, ${(performance.now() - t0).toFixed(0)} ms`);
  return {
    object: group,
    update: (t) => {
      for (const p of parts) p.update?.(t);
    },
    dispose: () => {
      for (const p of parts) p.dispose();
      parts.length = 0;
    },
  };
}
