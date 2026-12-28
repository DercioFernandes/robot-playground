/** Flowers, bushes and hedges (visual only, instanced). */
import * as THREE from 'three';
import type { DecorContext, DecorItem, DecorPart } from './types';
import { MeshData, card, cardAxes, randomDir, leafMaterial, instanceMatrix, type V3 } from './foliage';
import { leafTexture } from './textures';
import { fbm3, groundPoint, groundRing, makeRng, range, scaleRange, scatter, type Rng, type Vec2 } from './util';

const v3 = (x: number, y: number, z: number) => new THREE.Vector3(x, y, z);

// ---------------------------------------------------------------------------------------------
// Leafy clump (bush core + leaf cards). Unit size: radius ~1, sits on z = 0.
// ---------------------------------------------------------------------------------------------

function blob(m: MeshData, c: V3, r: V3, rng: Rng, seed: number, color: [number, number, number]): void {
  const ico = new THREE.IcosahedronGeometry(1, 1);
  const g = ico.index ? ico.toNonIndexed() : ico; // polyhedra are already non-indexed in r187
  const p = g.getAttribute('position') as THREE.BufferAttribute;
  const tmp = v3(0, 0, 0);
  const verts: V3[] = [];
  for (let i = 0; i < p.count; i++) {
    tmp.set(p.getX(i), p.getY(i), p.getZ(i));
    const d = 0.78 + 0.45 * fbm3(tmp.x * 1.7 + seed, tmp.y * 1.7, tmp.z * 1.7, seed, 3);
    verts.push(tmp.clone().multiplyScalar(d).multiply(r).add(c));
  }
  for (let i = 0; i < verts.length; i += 3) {
    const a = verts[i], b = verts[i + 1], cc = verts[i + 2];
    const n = new THREE.Vector3().subVectors(b, a).cross(new THREE.Vector3().subVectors(cc, a)).normalize();
    for (const q of [a, b, cc]) {
      const ao = 0.55 + 0.45 * Math.min(1, Math.max(0, q.z / (c.z + r.z)));
      const sn = q.clone().sub(c).normalize().lerp(n, 0.3).normalize();
      const [u, v] = boxUV(q, n, 1.7);
      m.vert(q, sn, u, v, [color[0] * ao, color[1] * ao, color[2] * ao]);
    }
  }
  void rng;
  g.dispose();
}

/** Box-projected UVs (dominant normal axis), `k` texture repeats per unit. */
function boxUV(q: V3, n: V3, k: number): [number, number] {
  const ax = Math.abs(n.x), ay = Math.abs(n.y), az = Math.abs(n.z);
  if (az >= ax && az >= ay) return [q.x * k, q.y * k];
  if (ax >= ay) return [q.y * k, q.z * k];
  return [q.x * k, q.z * k];
}

interface ClumpGeo {
  core: THREE.BufferGeometry;
  leaves: THREE.BufferGeometry;
  tris: number;
}

function bushGeometry(seed: number): ClumpGeo {
  const rng = makeRng(seed);
  const core = new MeshData(), leaves = new MeshData();
  const n = 2 + Math.floor(rng() * 3);
  const centres: [V3, V3][] = [];
  for (let i = 0; i < n; i++) {
    const a = rng() * Math.PI * 2, d = i === 0 ? 0 : range(rng, 0.35, 0.6);
    const r = i === 0 ? range(rng, 0.7, 0.85) : range(rng, 0.45, 0.65);
    const c = v3(Math.cos(a) * d, Math.sin(a) * d, r * 0.75);
    const rr = v3(r, r, r * range(rng, 0.8, 1.0));
    centres.push([c, rr]);
    blob(core, c, rr.clone().multiplyScalar(0.78), rng, seed + i, [0.5, 0.55, 0.45]);
  }
  const crown = v3(0, 0, 0.6);
  const crownScale = v3(1.1, 1.1, 0.9);
  const shade = (p: V3): [number, number, number] => {
    const ao = 0.5 + 0.5 * Math.min(1, Math.max(0, p.z / 1.3));
    return [ao, ao, ao];
  };
  for (const [c, rr] of centres) {
    const cnt = Math.round(70 * rr.x);
    for (let k = 0; k < cnt; k++) {
      const d = randomDir(rng, v3(0, 0, 1), -0.25);
      const p = c.clone().add(d.clone().multiply(rr).multiplyScalar(range(rng, 0.7, 1.12)));
      if (p.z < 0.05) continue;
      const nn = d.clone().multiplyScalar(0.7).add(randomDir(rng).multiplyScalar(0.6)).normalize();
      const [ax, ay] = cardAxes(nn, rng() * Math.PI * 2);
      const s = range(rng, 0.38, 0.6);
      card(leaves, p, ax, ay, s, s, crown, crownScale, shade, [0, 0, 1, 1], 0.45);
    }
  }
  return { core: core.geometry(), leaves: leaves.geometry(), tris: core.triangles + leaves.triangles };
}

/** Hedge block: 1 × 1 × 1 (x along the hedge, y across, z up from 0), rounded and leafy. */
function hedgeGeometry(seed: number): ClumpGeo {
  const rng = makeRng(seed);
  const core = new MeshData(), leaves = new MeshData();
  const box = new THREE.BoxGeometry(1.08, 0.86, 0.9, 6, 4, 4).toNonIndexed();
  const p = box.getAttribute('position') as THREE.BufferAttribute;
  const verts: V3[] = [];
  for (let i = 0; i < p.count; i++) {
    const q = v3(p.getX(i), p.getY(i), p.getZ(i) + 0.45);
    // round the top edges, puff the faces
    const ty = Math.abs(q.y) / 0.43, tz = q.z / 0.9;
    const round = Math.max(0, ty + tz - 1.55) * 0.35;
    q.y *= 1 - round;
    q.z -= round * 0.3;
    const n = fbm3(q.x * 4 + seed, q.y * 4, q.z * 4, seed, 3);
    const s = 0.94 + 0.12 * n;
    q.y *= s;
    if (q.z > 0.1) q.z = 0.1 + (q.z - 0.1) * (0.96 + 0.08 * n);
    verts.push(q);
  }
  for (let i = 0; i < verts.length; i += 3) {
    const a = verts[i], b = verts[i + 1], c = verts[i + 2];
    const n = new THREE.Vector3().subVectors(b, a).cross(new THREE.Vector3().subVectors(c, a)).normalize();
    for (const q of [a, b, c]) {
      const ao = 0.45 + 0.55 * Math.min(1, q.z / 0.9);
      const [u, v] = boxUV(q, n, 2.2);
      core.vert(q, n, u, v, [0.55 * ao, 0.6 * ao, 0.5 * ao]);
    }
  }
  box.dispose();
  const crown = v3(0, 0, 0.45);
  const crownScale = v3(2, 0.5, 0.55);
  const shade = (q: V3): [number, number, number] => {
    const ao = 0.5 + 0.5 * Math.min(1, Math.max(0, q.z / 0.95));
    return [ao, ao, ao];
  };
  const faces: { n: V3; c: (u: number, v: number) => V3; count: number }[] = [
    { n: v3(0, 1, 0), c: (u, v) => v3(u - 0.5, 0.45, 0.06 + v * 0.8), count: 44 },
    { n: v3(0, -1, 0), c: (u, v) => v3(u - 0.5, -0.45, 0.06 + v * 0.8), count: 44 },
    { n: v3(0, 0, 1), c: (u, v) => v3(u - 0.5, (v - 0.5) * 0.8, 0.93), count: 34 },
    { n: v3(1, 0, 0), c: (u, v) => v3(0.52, (u - 0.5) * 0.8, 0.06 + v * 0.8), count: 12 },
    { n: v3(-1, 0, 0), c: (u, v) => v3(-0.52, (u - 0.5) * 0.8, 0.06 + v * 0.8), count: 12 },
  ];
  for (const f of faces) {
    for (let k = 0; k < f.count; k++) {
      const pnt = f.c(rng(), rng()).addScaledVector(f.n, (rng() - 0.3) * 0.08);
      const nn = f.n.clone().multiplyScalar(0.8).add(randomDir(rng).multiplyScalar(0.5)).normalize();
      const [ax, ay] = cardAxes(nn, rng() * Math.PI * 2);
      const s = range(rng, 0.3, 0.42);
      card(leaves, pnt, ax, ay, s, s, crown, crownScale, shade, [0, 0, 1, 1], 0.5);
    }
  }
  return { core: core.geometry(), leaves: leaves.geometry(), tris: core.triangles + leaves.triangles };
}

// ---------------------------------------------------------------------------------------------

type Inst = { m: THREE.Matrix4; tint: THREE.Color };

function instanced(geo: ClumpGeo, list: Inst[], coreMat: THREE.Material, leafMat: THREE.Material, name: string, group: THREE.Group, shadows: boolean): void {
  const core = new THREE.InstancedMesh(geo.core, coreMat, list.length);
  const leaves = new THREE.InstancedMesh(geo.leaves, leafMat, list.length);
  list.forEach((inst, i) => {
    core.setMatrixAt(i, inst.m);
    leaves.setMatrixAt(i, inst.m);
    leaves.setColorAt(i, inst.tint);
    core.setColorAt(i, inst.tint);
  });
  for (const mesh of [core, leaves]) {
    mesh.castShadow = shadows;
    mesh.receiveShadow = true;
    mesh.computeBoundingSphere();
    mesh.name = name;
    group.add(mesh);
  }
}

const tintFor = (rng: Rng) => new THREE.Color(range(rng, 0.85, 1.08), range(rng, 0.9, 1.08), range(rng, 0.8, 1.0));

export function buildBushesAndHedges(bushes: DecorItem[], hedges: DecorItem[], ctx: DecorContext): DecorPart | null {
  if (!bushes.length && !hedges.length) return null;
  const group = new THREE.Group();
  group.name = 'bushes';
  const disposables: { dispose: () => void }[] = [];
  // Cores carry the leaf texture opaque and tiled: transparent texels are black, so the gaps
  // between leaves read as depth instead of a smooth blob surface.
  // Flat dark green (linear colour): the textured core read as pure black behind the leaf cards.
  const coreMat = new THREE.MeshLambertMaterial({ vertexColors: true, color: new THREE.Color(0.2, 0.34, 0.11) });
  disposables.push(coreMat);
  let tris = 0;

  if (bushes.length) {
    const VAR = 4;
    const lists: Inst[][] = Array.from({ length: VAR }, () => []);
    for (const item of bushes) {
      const rng = makeRng(typeof item.seed === 'number' ? item.seed : 9);
      const [s0, s1] = scaleRange(item, [0.5, 1.0]);
      const itemTint = typeof item.tint === 'string' ? new THREE.Color(item.tint) : null; // optional colour cast
      for (const [x, y] of scatter(item, rng, 0.3, ctx.lowQuality, 0.6)) {
        const s = range(rng, s0, s1);
        const z = groundRing(ctx, x, y, Math.min(0.5, s * 0.5), 0.2);
        const v = Math.floor(rng() * VAR);
        const yaw = rng() * Math.PI * 2;
        const tint = tintFor(rng);
        if (itemTint) tint.multiply(itemTint);
        if (z === null) continue;
        lists[v].push({ m: instanceMatrix(x, y, z - 0.05 * s, yaw, s, s * range(rng, 0.85, 1.15), s * range(rng, 0.75, 1.0)), tint });
      }
    }
    const tex = leafTexture('bush');
    const mat = leafMaterial(tex, 'bush');
    disposables.push(tex, mat);
    lists.forEach((list, v) => {
      if (!list.length) return;
      const geo = bushGeometry(300 + v * 13);
      disposables.push(geo.core, geo.leaves);
      instanced(geo, list, coreMat, mat, `bush-${v}`, group, true);
      tris += geo.tris * list.length;
    });
  }

  if (hedges.length) {
    const list: Inst[] = [];
    for (const item of hedges) {
      const rng = makeRng(typeof item.seed === 'number' ? item.seed : 13);
      const path = (Array.isArray(item.path) ? item.path : []) as Vec2[];
      const height = typeof item.height === 'number' ? item.height : 1.0;
      const width = typeof item.width === 'number' ? item.width : 0.6;
      for (let i = 0; i + 1 < path.length; i++) {
        const [x0, y0] = path[i], [x1, y1] = path[i + 1];
        const L = Math.hypot(x1 - x0, y1 - y0);
        if (L < 1e-3) continue;
        const n = Math.max(1, Math.round(L / 0.9));
        const seg = L / n;
        const yaw = Math.atan2(y1 - y0, x1 - x0);
        const px = -Math.sin(yaw), py = Math.cos(yaw);
        for (let k = 0; k < n; k++) {
          const t = (k + 0.5) / n;
          const x = x0 + (x1 - x0) * t, y = y0 + (y1 - y0) * t;
          // sample beside the hedge: its own collider box may sit right under the centre line
          const off = width / 2 + 0.2;
          const a = ctx.groundHeight(x + px * off, y + py * off);
          const b = ctx.groundHeight(x - px * off, y - py * off);
          const z = a === null ? b : b === null ? a : Math.min(a, b);
          if (z === null) continue;
          list.push({
            m: instanceMatrix(x, y, z - 0.03, yaw + (rng() - 0.5) * 0.04, seg * 1.12, width * range(rng, 0.97, 1.05), height * range(rng, 0.96, 1.04)),
            tint: tintFor(rng),
          });
        }
      }
    }
    if (list.length) {
      const tex = leafTexture('hedge');
      const mat = leafMaterial(tex, 'hedge', 0.4);
      disposables.push(tex, mat);
      // two variants alternate so the repeat is not obvious
      const geos = [hedgeGeometry(501), hedgeGeometry(517)];
      geos.forEach((geo, v) => {
        const sub = list.filter((_, i) => i % 2 === v);
        disposables.push(geo.core, geo.leaves);
        if (!sub.length) return;
        instanced(geo, sub, coreMat, mat, `hedge-${v}`, group, true);
        tris += geo.tris * sub.length;
      });
    }
  }
  group.traverse((o) => {
    if ((o as THREE.InstancedMesh).isInstancedMesh) disposables.push(o as THREE.InstancedMesh);
  });
  return { object: group, triangles: tris, dispose: () => disposables.forEach((d) => d.dispose()) };
}

// ---------------------------------------------------------------------------------------------
// Flowers: plant (stems + leaves, leaf texture) and heads (instance-coloured petals).
// ---------------------------------------------------------------------------------------------

interface FlowerGeo {
  plant: THREE.BufferGeometry;
  heads: THREE.Matrix4[];
  tris: number;
}

function flowerPlant(seed: number): FlowerGeo {
  const rng = makeRng(seed);
  const m = new MeshData();
  const heads: THREE.Matrix4[] = [];
  const stems = 1 + Math.floor(rng() * 3);
  const green: [number, number, number] = [0.22, 0.36, 0.12];
  for (let s = 0; s < stems; s++) {
    const h = range(rng, 0.16, 0.34);
    const lean = v3((rng() - 0.5) * 0.12, (rng() - 0.5) * 0.12, 1).normalize();
    const top = lean.clone().multiplyScalar(h);
    const base = v3((rng() - 0.5) * 0.04, (rng() - 0.5) * 0.04, 0);
    top.add(base);
    // stem: two crossed thin quads
    for (const a of [0, Math.PI / 2]) {
      const side = v3(Math.cos(a), Math.sin(a), 0).multiplyScalar(0.004);
      const n = v3(-Math.sin(a), Math.cos(a), 0.3).normalize();
      const p0 = base.clone().sub(side), p1 = base.clone().add(side), p2 = top.clone().add(side), p3 = top.clone().sub(side);
      // uv < 0 marks untextured stem vertices (see the plant material)
      for (const p of [p0, p1, p2, p0, p2, p3]) {
        m.vert(p, n, -1, -1, green);
      }
    }
    const tilt = new THREE.Quaternion().setFromUnitVectors(v3(0, 0, 1), lean.clone().add(v3((rng() - 0.5) * 0.9, (rng() - 0.5) * 0.9, 0.5)).normalize());
    heads.push(new THREE.Matrix4().compose(top, tilt, v3(1, 1, 1).multiplyScalar(range(rng, 0.75, 1.25))));
  }
  // basal leaves (leaf-texture cards, low and splayed)
  const crown = v3(0, 0, -0.05);
  for (let k = 0; k < 4; k++) {
    const a = rng() * Math.PI * 2;
    const nn = v3(Math.cos(a) * 0.5, Math.sin(a) * 0.5, 1).normalize();
    const [ax, ay] = cardAxes(nn, rng() * Math.PI * 2);
    const s = range(rng, 0.18, 0.26);
    card(m, v3(Math.cos(a) * 0.05, Math.sin(a) * 0.05, 0.07), ax, ay, s, s, crown, v3(1, 1, 1), () => [0.8, 0.85, 0.8], [0, 0, 1, 1], 0.5);
  }
  return { plant: m.geometry(), heads, tris: m.triangles };
}

function petalGeometry(): THREE.BufferGeometry {
  const m = new MeshData();
  const petals = 7;
  const c = v3(0, 0, 0.004);
  const n = v3(0, 0, 1);
  for (let i = 0; i < petals; i++) {
    const a0 = (i / petals) * Math.PI * 2;
    const a1 = a0 + (0.42 * Math.PI * 2) / petals;
    const am = (a0 + a1) / 2;
    // cupped petal: tips rise so the head reads as a flower from the side, not a flat star
    const r = 0.04, rm = 0.05;
    const p0 = v3(Math.cos(a0) * r * 0.5, Math.sin(a0) * r * 0.5, 0.008);
    const p1 = v3(Math.cos(am) * rm, Math.sin(am) * rm, 0.024);
    const p2 = v3(Math.cos(a1 + 0.4) * r * 0.5, Math.sin(a1 + 0.4) * r * 0.5, 0.008);
    m.vert(c, n, 0, 0, 0.75);
    m.vert(p0, n, 0, 0, 0.95);
    m.vert(p1, n, 0, 0, 1);
    m.vert(c, n, 0, 0, 0.75);
    m.vert(p1, n, 0, 0, 1);
    m.vert(p2, n, 0, 0, 0.95);
  }
  // centre disc (dark yellow-brown; colour is mixed in the shader via vertex colour sign)
  for (let i = 0; i < 6; i++) {
    const a0 = (i / 6) * Math.PI * 2, a1 = ((i + 1) / 6) * Math.PI * 2;
    m.vert(v3(0, 0, 0.012), n, 1, 1, [0.9, 0.62, 0.12]);
    m.vert(v3(Math.cos(a0) * 0.011, Math.sin(a0) * 0.011, 0.008), n, 1, 1, [0.6, 0.4, 0.08]);
    m.vert(v3(Math.cos(a1) * 0.011, Math.sin(a1) * 0.011, 0.008), n, 1, 1, [0.6, 0.4, 0.08]);
  }
  const g = m.geometry();
  const uv = g.getAttribute('uv') as THREE.BufferAttribute;
  const disc = new Float32Array(uv.count);
  for (let i = 0; i < uv.count; i++) disc[i] = uv.getX(i);
  g.setAttribute('aDisc', new THREE.BufferAttribute(disc, 1));
  return g;
}

export function buildFlowers(items: DecorItem[], ctx: DecorContext): DecorPart | null {
  const VAR = 4;
  const plants = Array.from({ length: VAR }, (_, v) => flowerPlant(700 + v * 11));
  const plantLists: THREE.Matrix4[][] = Array.from({ length: VAR }, () => []);
  const heads: { m: THREE.Matrix4; c: THREE.Color }[] = [];
  for (const item of items) {
    const rng = makeRng(typeof item.seed === 'number' ? item.seed : 21);
    const colors = (Array.isArray(item.colors) && item.colors.length ? item.colors : ['#e84a5f', '#f9d56e', '#ffffff']) as string[];
    const cols = colors.map((c) => new THREE.Color(c));
    for (const [x, y] of scatter(item, rng, 6, ctx.lowQuality)) {
      const v = Math.floor(rng() * VAR);
      const yaw = rng() * Math.PI * 2;
      const s = range(rng, 0.8, 1.2);
      // colour drifts in patches so beds read as planted groups, not confetti
      const ci = Math.floor((fbm3(x * 0.6, y * 0.6, 0, 3, 2) * 1.6 + rng() * 0.35) * cols.length) % cols.length;
      const col = cols[Math.max(0, ci)].clone().multiplyScalar(range(rng, 0.85, 1.05));
      const z = groundPoint(ctx, x, y, 0.08, 0.04);
      if (z === null) continue;
      const m = instanceMatrix(x, y, z - 0.01, yaw, s);
      plantLists[v].push(m);
      for (const hm of plants[v].heads) heads.push({ m: m.clone().multiply(hm), c: col });
    }
  }
  const total = plantLists.reduce((a, l) => a + l.length, 0);
  if (!total) {
    plants.forEach((p) => p.plant.dispose());
    return null;
  }
  const group = new THREE.Group();
  group.name = 'flowers';
  const tex = leafTexture('bush', 256);
  const plantMat = leafMaterial(tex, 'flower-leaf');
  const leafCompile = plantMat.onBeforeCompile;
  plantMat.onBeforeCompile = (shader, r) => {
    leafCompile.call(plantMat, shader, r);
    // stems (uv < 0) skip the leaf texture and its alpha test
    shader.fragmentShader = shader.fragmentShader.replace(
      '#include <map_fragment>',
      '#ifdef USE_MAP\n if (vMapUv.x >= -0.5) diffuseColor *= texture2D(map, vMapUv);\n#endif',
    );
  };
  const headGeo = petalGeometry();
  const headMat = new THREE.MeshLambertMaterial({ vertexColors: true, side: THREE.DoubleSide });
  headMat.onBeforeCompile = (shader) => {
    // the disc keeps its own yellow (vertex uv.x = 1), petals take the instance colour
    shader.vertexShader = shader.vertexShader
      .replace('#include <common>', '#include <common>\nattribute float aDisc;')
      .replace(
        '#include <color_vertex>',
        `#include <color_vertex>
        #ifdef USE_INSTANCING_COLOR
          if (aDisc > 0.5) vColor.rgb = color;
        #endif`,
      );
  };
  headMat.customProgramCacheKey = () => 'decor-flower-head';
  const disposables: { dispose: () => void }[] = [tex, plantMat, headGeo, headMat];
  let tris = 0;
  plantLists.forEach((list, v) => {
    disposables.push(plants[v].plant);
    if (!list.length) return;
    const mesh = new THREE.InstancedMesh(plants[v].plant, plantMat, list.length);
    list.forEach((m, i) => mesh.setMatrixAt(i, m));
    mesh.receiveShadow = true;
    mesh.computeBoundingSphere();
    group.add(mesh);
    disposables.push(mesh);
    tris += plants[v].tris * list.length;
  });
  const hm = new THREE.InstancedMesh(headGeo, headMat, heads.length);
  heads.forEach((h, i) => {
    hm.setMatrixAt(i, h.m);
    hm.setColorAt(i, h.c);
  });
  hm.receiveShadow = true;
  hm.computeBoundingSphere();
  group.add(hm);
  disposables.push(hm);
  tris += (headGeo.getAttribute('position').count / 3) * heads.length;
  return { object: group, triangles: tris, dispose: () => disposables.forEach((d) => d.dispose()) };
}
