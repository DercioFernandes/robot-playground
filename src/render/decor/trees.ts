/**
 * Procedural trees (broadleaf, conifer, birch): bark tubes for trunk and limbs plus alpha-tested
 * leaf / needle cards. A few variants per species are generated once and drawn with InstancedMesh
 * (random yaw, scale and tint per instance). Units: meters, z up, origin at the trunk base.
 */
import * as THREE from 'three';
import type { DecorContext, DecorItem, DecorPart } from './types';
import { MeshData, tube, card, randomDir, cardAxes, leafMaterial, barkMaterial, instanceMatrix, type V3 } from './foliage';
import { barkTexture, leafTexture, needleTexture } from './textures';
import { groundRing, makeRng, range, scaleRange, type Rng } from './util';

export type Species = 'broadleaf' | 'conifer' | 'birch';
const SPECIES: Species[] = ['broadleaf', 'conifer', 'birch'];
const VARIANTS = 3;

const v3 = (x: number, y: number, z: number) => new THREE.Vector3(x, y, z);

interface TreeGeo {
  wood: THREE.BufferGeometry;
  leaves: THREE.BufferGeometry;
  tris: number;
}

/** Curved limb from p0 along dir, bending toward `pull`; returns points. */
function limb(p0: V3, dir: V3, length: number, segs: number, pull: V3, pullAmt: number, rng: Rng, wobble = 0.08): V3[] {
  const pts = [p0.clone()];
  const d = dir.clone().normalize();
  const p = p0.clone();
  const step = length / segs;
  for (let i = 0; i < segs; i++) {
    d.addScaledVector(pull, pullAmt / segs).add(v3((rng() - 0.5) * wobble, (rng() - 0.5) * wobble, (rng() - 0.5) * wobble)).normalize();
    p.addScaledVector(d, step);
    pts.push(p.clone());
  }
  return pts;
}

const taper = (n: number, r0: number, r1: number, pow = 1) => Array.from({ length: n }, (_, i) => r0 + (r1 - r0) * Math.pow(i / (n - 1), pow));

function pointAt(pts: V3[], u: number): V3 {
  const f = u * (pts.length - 1);
  const i = Math.min(pts.length - 2, Math.floor(f));
  return pts[i].clone().lerp(pts[i + 1], f - i);
}

function dirAt(pts: V3[], u: number): V3 {
  const f = u * (pts.length - 1);
  const i = Math.min(pts.length - 2, Math.floor(f));
  return pts[i + 1].clone().sub(pts[i]).normalize();
}

function broadleaf(seed: number): TreeGeo {
  const rng = makeRng(seed);
  const wood = new MeshData(), leaves = new MeshData();
  const H = range(rng, 6.5, 8);
  const clear = range(rng, 2.0, 2.6);
  // trunk with a flared base, leaning slightly
  const lean = v3((rng() - 0.5) * 0.25, (rng() - 0.5) * 0.25, 1).normalize();
  const trunk = limb(v3(0, 0, -0.15), lean, H * 0.78, 10, v3(0, 0, 1), 0.2, rng, 0.05);
  const trunkR = taper(trunk.length, 0.24, 0.06, 0.8);
  trunkR[0] = 0.34;
  tube(wood, trunk, trunkR, 9, 2, 1.6, 0.55);
  const crown = v3(0, 0, clear + (H - clear) * 0.5);
  const crownScale = v3((H - clear) * 0.62, (H - clear) * 0.62, (H - clear) * 0.55);
  const clusters: V3[] = [];
  const nLimbs = 5 + Math.floor(rng() * 3);
  const golden = 2.39996;
  const a0 = rng() * 6.28;
  for (let i = 0; i < nLimbs; i++) {
    const u = (clear - 0.15) / (H * 0.78) + (i / nLimbs) * 0.5 + rng() * 0.05;
    const base = pointAt(trunk, Math.min(0.92, u));
    const az = a0 + i * golden;
    const elev = range(rng, 0.45, 0.95);
    const dir = v3(Math.cos(az) * Math.cos(elev), Math.sin(az) * Math.cos(elev), Math.sin(elev));
    const len = range(rng, 2.0, 3.0) * (1 - i / nLimbs * 0.35);
    const pts = limb(base, dir, len, 6, v3(0, 0, 1), 0.35, rng);
    const r0 = 0.11 * (1 - i / nLimbs * 0.4);
    tube(wood, pts, taper(pts.length, r0, 0.025), 6, 1, 1.6, 0.75);
    // secondary branches with leaf clusters at their ends
    const nSub = 3 + Math.floor(rng() * 2);
    for (let k = 0; k < nSub; k++) {
      const su = 0.35 + (k / nSub) * 0.6;
      const sb = pointAt(pts, su);
      const sd = dirAt(pts, su).add(randomDir(rng).multiplyScalar(0.9)).add(v3(0, 0, 0.35)).normalize();
      const sl = range(rng, 0.7, 1.4);
      const sp = limb(sb, sd, sl, 3, v3(0, 0, 1), 0.2, rng, 0.15);
      tube(wood, sp, taper(sp.length, r0 * 0.4, 0.008), 4, 1, 1.6, 0.85, false);
      clusters.push(sp[sp.length - 1], pointAt(sp, 0.5));
    }
    clusters.push(pts[pts.length - 1], pointAt(pts, 0.7));
  }
  // fill the crown shell so the canopy has no holes
  for (let i = 0; i < 26; i++) {
    const d = randomDir(rng, v3(0, 0, 1), -0.35);
    const r = 0.7 + 0.3 * Math.sqrt(rng());
    clusters.push(crown.clone().add(d.multiply(crownScale).multiplyScalar(r)));
  }
  const shade = (p: V3): [number, number, number] => {
    const r = p.clone().sub(crown).divide(crownScale);
    const ao = 0.5 + 0.5 * Math.min(1, Math.max(0, r.length() * 0.75 + r.z * 0.3));
    return [ao, ao, ao];
  };
  for (const c of clusters) {
    const out = c.clone().sub(crown).divide(crownScale).normalize();
    const n = 2 + (rng() < 0.5 ? 1 : 0);
    for (let k = 0; k < n; k++) {
      const nn = out.clone().multiplyScalar(0.6).add(randomDir(rng)).normalize();
      const [ax, ay] = cardAxes(nn, rng() * Math.PI * 2);
      const s = range(rng, 1.0, 1.45);
      card(leaves, c.clone().add(randomDir(rng).multiplyScalar(0.25)), ax, ay, s, s, crown, crownScale, shade);
    }
  }
  return { wood: wood.geometry(), leaves: leaves.geometry(), tris: wood.triangles + leaves.triangles };
}

function conifer(seed: number): TreeGeo {
  const rng = makeRng(seed);
  const wood = new MeshData(), leaves = new MeshData();
  const H = range(rng, 7.5, 10);
  const trunk = limb(v3(0, 0, -0.15), v3(0, 0, 1), H, 10, v3(0, 0, 1), 0, rng, 0.015);
  const tr = taper(trunk.length, 0.22, 0.015, 0.9);
  tr[0] = 0.3;
  tube(wood, trunk, tr, 8, 2, 1.4, 0.55);
  const maxR = range(rng, 1.9, 2.4);
  const start = range(rng, 0.7, 1.1);
  const crown = v3(0, 0, start + (H - start) * 0.35);
  const crownScale = v3(maxR, maxR, (H - start) * 0.6);
  const shade = (p: V3): [number, number, number] => {
    const rr = Math.hypot(p.x, p.y);
    const f = (p.z - start) / (H - start);
    const edge = maxR * Math.pow(Math.max(0, 1 - f), 0.95) + 0.2;
    const ao = 0.42 + 0.58 * Math.min(1, (rr / edge) * 0.8 + f * 0.35);
    return [ao * 0.95, ao, ao * 0.95];
  };
  let z = start;
  let wi = 0;
  while (z < H - 0.35) {
    const f = (z - start) / (H - start);
    const L = maxR * Math.pow(1 - f, 0.95) + 0.3;
    const n = Math.max(4, Math.round(6 + rng() * 2 - f * 2));
    const a0 = rng() * Math.PI * 2;
    for (let i = 0; i < n; i++) {
      const az = a0 + (i / n) * Math.PI * 2 + (rng() - 0.5) * 0.4;
      const droop = range(rng, 0.05, 0.25) - f * 0.2;
      const base = v3(0, 0, z);
      const len = L * range(rng, 0.85, 1.1);
      // drooping branch: out and slightly down, tip curling up a little
      const pts = limb(base, v3(Math.cos(az), Math.sin(az), -droop), len, 4, v3(0, 0, 1), 0.25 + f * 0.2, rng, 0.06);
      // overlapping needle sprays along the branch, fanned left/right and rolled for depth
      const k = Math.max(2, Math.round(len / 0.5));
      for (let j = 0; j < k; j++) {
        const u = (j + 0.35) / k;
        const p = pointAt(pts, u * 0.95);
        const d = dirAt(pts, u * 0.95);
        const side = new THREE.Vector3().crossVectors(d, v3(0, 0, 1)).normalize();
        const fan = (j % 2 ? 1 : -1) * range(rng, 0.2, 0.6);
        const along = d.clone().multiplyScalar(Math.cos(fan)).addScaledVector(side, Math.sin(fan)).normalize();
        const across = new THREE.Vector3().crossVectors(v3(0, 0, 1), along).normalize();
        const up = new THREE.Vector3().crossVectors(along, across).normalize();
        const roll = (rng() - 0.5) * 1.1;
        const ay = across.clone().multiplyScalar(Math.cos(roll)).addScaledVector(up, Math.sin(roll));
        const sz = range(rng, 0.65, 0.9) * Math.min(1, 0.45 + len * 0.3);
        card(leaves, p, along, ay, sz * 1.25, sz * 0.85, crown, crownScale, shade, [0, 0, 1, 1], 0.55, 0.15);
      }
    }
    z += range(rng, 0.24, 0.32) * (1 - f * 0.3);
    wi++;
  }
  // leader tip
  for (let k = 0; k < 3; k++) {
    const roll = (k / 3) * Math.PI;
    card(leaves, v3(0, 0, H - 0.25), v3(0, 0, 1), v3(Math.cos(roll), Math.sin(roll), 0), 0.8, 0.45, crown, crownScale, shade, [0, 0, 1, 1], 0.4);
  }
  return { wood: wood.geometry(), leaves: leaves.geometry(), tris: wood.triangles + leaves.triangles };
}

function birch(seed: number): TreeGeo {
  const rng = makeRng(seed);
  const wood = new MeshData(), leaves = new MeshData();
  const stems = rng() < 0.5 ? 1 : 2 + (rng() < 0.3 ? 1 : 0);
  const crownH0 = range(rng, 2.6, 3.4);
  const H = range(rng, 7, 8.5);
  const crown = v3(0, 0, crownH0 + (H - crownH0) * 0.5);
  const crownScale = v3(1.9, 1.9, (H - crownH0) * 0.58);
  const clusters: [V3, V3][] = [];
  for (let s = 0; s < stems; s++) {
    const az = (s / stems) * Math.PI * 2 + rng();
    const tilt = stems > 1 ? 0.12 : 0.04;
    const dir = v3(Math.cos(az) * tilt, Math.sin(az) * tilt, 1).normalize();
    const base = v3(Math.cos(az) * 0.08 * (stems - 1), Math.sin(az) * 0.08 * (stems - 1), -0.15);
    const len = H * (s === 0 ? 1 : range(rng, 0.8, 0.95));
    const pts = limb(base, dir, len, 10, v3(0, 0, 1), 0.08, rng, 0.04);
    const r = (stems > 1 ? 0.1 : 0.14) * (s === 0 ? 1 : 0.85);
    tube(wood, pts, taper(pts.length, r, 0.015, 0.9), 8, 1, 2.2, 0.8);
    const nb = 9 + Math.floor(rng() * 4);
    for (let k = 0; k < nb; k++) {
      const u = (crownH0 / len) * 0.85 + (k / nb) * (0.95 - (crownH0 / len) * 0.85);
      const b = pointAt(pts, u);
      const baz = rng() * Math.PI * 2;
      const bd = v3(Math.cos(baz), Math.sin(baz), range(rng, 0.6, 1.2)).normalize();
      const bl = range(rng, 0.9, 1.8) * (1 - u * 0.4);
      // rises then droops at the tip
      const bp = limb(b, bd, bl, 4, v3(0, 0, -1), 0.9, rng, 0.1);
      tube(wood, bp, taper(bp.length, 0.035, 0.006), 4, 1, 2.2, 0.9, false);
      clusters.push([pointAt(bp, 0.55), dirAt(bp, 0.5)], [bp[bp.length - 1], dirAt(bp, 0.95)]);
    }
  }
  for (let i = 0; i < 14; i++) {
    const d = randomDir(rng, v3(0, 0, 1), -0.4);
    clusters.push([crown.clone().add(d.clone().multiply(crownScale).multiplyScalar(0.8)), v3(0, 0, -1)]);
  }
  const shade = (p: V3): [number, number, number] => {
    const r = p.clone().sub(crown).divide(crownScale);
    const ao = 0.55 + 0.45 * Math.min(1, Math.max(0, r.length() * 0.8 + r.z * 0.25));
    return [ao, ao, ao * 0.95];
  };
  for (const [c] of clusters) {
    for (let k = 0; k < 2; k++) {
      const nn = randomDir(rng);
      nn.z *= 0.4; // hanging, mostly vertical cards
      nn.normalize();
      const [ax, ay] = cardAxes(nn, rng() * 0.6 - 0.3);
      const s = range(rng, 0.75, 1.05);
      card(leaves, c.clone().add(v3(0, 0, -0.2)), ax, ay, s, s * 1.15, crown, crownScale, shade);
    }
  }
  return { wood: wood.geometry(), leaves: leaves.geometry(), tris: wood.triangles + leaves.triangles };
}

const BUILDERS: Record<Species, (seed: number) => TreeGeo> = { broadleaf, conifer, birch };

/** Build every `trees` item in one pass so each species/variant is a single instanced draw. */
export function buildTrees(items: DecorItem[], ctx: DecorContext): DecorPart | null {
  type Inst = { m: THREE.Matrix4; tint: THREE.Color };
  const buckets = new Map<string, Inst[]>();
  for (const item of items) {
    const species: Species = SPECIES.includes(item.species as Species) ? (item.species as Species) : 'broadleaf';
    const rng = makeRng(typeof item.seed === 'number' ? item.seed : 5);
    const [s0, s1] = scaleRange(item, [0.8, 1.3]);
    const pts = (Array.isArray(item.points) ? item.points : []) as [number, number][];
    // optional per-item `tint` (CSS colour) multiplied into every tree, e.g. a cool blue cast for night scenes
    const itemTint = typeof item.tint === 'string' ? new THREE.Color(item.tint) : null;
    for (const [x, y] of pts) {
      const z = groundRing(ctx, x, y, 0.45, 0.4);
      const variant = Math.floor(rng() * VARIANTS);
      const s = range(rng, s0, s1);
      const yaw = rng() * Math.PI * 2;
      // per-tree foliage variation: hue/brightness jitter around white (multiplies the texture)
      const tint = new THREE.Color(range(rng, 0.88, 1.06), range(rng, 0.92, 1.05), range(rng, 0.82, 1.0));
      if (itemTint) tint.multiply(itemTint);
      if (z === null) continue;
      // far-away treelines can opt out of shadow casting (`"shadows": false`) to save GPU time
      const key = `${species}:${variant}:${item.shadows === false ? 0 : 1}`;
      if (!buckets.has(key)) buckets.set(key, []);
      buckets.get(key)!.push({ m: instanceMatrix(x, y, z, yaw, s), tint });
    }
  }
  if (!buckets.size) return null;
  const group = new THREE.Group();
  group.name = 'trees';
  const disposables: { dispose: () => void }[] = [];
  const tex = {
    broadleaf: leafTexture('broadleaf'),
    birch: leafTexture('birch'),
    conifer: needleTexture(),
    barkBrown: barkTexture('brown'),
    barkBirch: barkTexture('birch'),
    barkPine: barkTexture('pine'),
  };
  disposables.push(...Object.values(tex));
  const leafMat: Record<Species, THREE.Material> = {
    broadleaf: leafMaterial(tex.broadleaf, 'broadleaf'),
    birch: leafMaterial(tex.birch, 'birch'),
    conifer: leafMaterial(tex.conifer, 'conifer', 0.35),
  };
  const barkMat: Record<Species, THREE.Material> = {
    broadleaf: barkMaterial(tex.barkBrown),
    birch: barkMaterial(tex.barkBirch),
    conifer: barkMaterial(tex.barkPine),
  };
  disposables.push(...Object.values(leafMat), ...Object.values(barkMat));
  let tris = 0;
  for (const [key, list] of buckets) {
    const [species, variant, shadows] = key.split(':') as [Species, string, string];
    const geo = BUILDERS[species](1000 * (SPECIES.indexOf(species) + 1) + Number(variant) * 17 + 3);
    disposables.push(geo.wood, geo.leaves);
    const wood = new THREE.InstancedMesh(geo.wood, barkMat[species], list.length);
    const leaves = new THREE.InstancedMesh(geo.leaves, leafMat[species], list.length);
    list.forEach((inst, i) => {
      wood.setMatrixAt(i, inst.m);
      leaves.setMatrixAt(i, inst.m);
      leaves.setColorAt(i, inst.tint);
    });
    for (const mesh of [wood, leaves]) {
      mesh.castShadow = shadows === '1';
      mesh.receiveShadow = true;
      mesh.computeBoundingSphere();
      mesh.name = `tree-${key}`;
      group.add(mesh);
      disposables.push(mesh);
    }
    tris += geo.tris * list.length;
  }
  console.info(`decor trees: ${[...buckets.values()].reduce((a, l) => a + l.length, 0)} trees, ${tris} tris`);
  return { object: group, triangles: tris, dispose: () => disposables.forEach((d) => d.dispose()) };
}
