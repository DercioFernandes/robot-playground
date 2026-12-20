/** Rocks: noise-displaced stones, partly sunk into the ground, instanced. */
import * as THREE from 'three';
import type { DecorContext, DecorItem, DecorPart } from './types';
import { instanceMatrix } from './foliage';
import { stoneTexture } from './textures';
import { fbm3, groundRing, makeRng, range, scaleRange, scatter } from './util';

function rockGeometry(seed: number): THREE.BufferGeometry {
  const rng = makeRng(seed);
  const g = new THREE.IcosahedronGeometry(1, 2);
  const p = g.getAttribute('position') as THREE.BufferAttribute;
  const sx = range(rng, 0.9, 1.3), sy = range(rng, 0.7, 1.0), sz = range(rng, 0.45, 0.7);
  const v = new THREE.Vector3();
  for (let i = 0; i < p.count; i++) {
    v.set(p.getX(i), p.getY(i), p.getZ(i));
    const n = fbm3(v.x * 1.3 + seed, v.y * 1.3, v.z * 1.3, seed, 4);
    // facets: quantise the radius a little so it reads as fractured stone, not a potato
    let r = 0.72 + 0.55 * n;
    r = r * 0.7 + Math.round(r * 5) / 5 * 0.3;
    v.multiplyScalar(r);
    v.set(v.x * sx, v.y * sy, Math.max(v.z * sz, -0.25));
    p.setXYZ(i, v.x, v.y, v.z);
  }
  const ng = g.index ? g.toNonIndexed() : g;
  if (ng !== g) g.dispose();
  ng.computeVertexNormals();
  // box-projected UVs, AO at the bottom, a hint of moss on top
  const pos = ng.getAttribute('position') as THREE.BufferAttribute;
  const nrm = ng.getAttribute('normal') as THREE.BufferAttribute;
  const uv = new Float32Array(pos.count * 2);
  const col = new Float32Array(pos.count * 3);
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i), y = pos.getY(i), z = pos.getZ(i);
    const nx = Math.abs(nrm.getX(i)), ny = Math.abs(nrm.getY(i)), nz = nrm.getZ(i);
    if (Math.abs(nz) >= nx && Math.abs(nz) >= ny) uv.set([x * 0.8, y * 0.8], i * 2);
    else if (nx >= ny) uv.set([y * 0.8, z * 0.8], i * 2);
    else uv.set([x * 0.8, z * 0.8], i * 2);
    const ao = 0.5 + 0.5 * Math.min(1, Math.max(0, (z + 0.2) / 0.7));
    const moss = Math.max(0, nz - 0.6) * 0.8 * fbm3(x * 3, y * 3, z * 3, seed + 5, 2);
    col.set([ao * (1 - moss * 0.45), ao * (1 - moss * 0.15), ao * (1 - moss * 0.6)], i * 3);
  }
  ng.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
  ng.setAttribute('color', new THREE.BufferAttribute(col, 3));
  return ng;
}

export function buildRocks(items: DecorItem[], ctx: DecorContext): DecorPart | null {
  const VAR = 5;
  const lists: { m: THREE.Matrix4; c: THREE.Color }[][] = Array.from({ length: VAR }, () => []);
  for (const item of items) {
    const rng = makeRng(typeof item.seed === 'number' ? item.seed : 31);
    const [s0, s1] = scaleRange(item, [0.1, 0.4]);
    for (const [x, y] of scatter(item, rng, 0.2, ctx.lowQuality, 0.3)) {
      // small stones are common, big ones rare
      const s = s0 + (s1 - s0) * Math.pow(rng(), 1.8);
      const v = Math.floor(rng() * VAR);
      const yaw = rng() * Math.PI * 2;
      const tone = range(rng, 0.8, 1.1);
      const warm = range(rng, -0.04, 0.04);
      const z = groundRing(ctx, x, y, Math.max(0.1, s * 0.9), 0.15 + s * 0.4);
      if (z === null) continue;
      lists[v].push({ m: instanceMatrix(x, y, z - s * 0.12, yaw, s), c: new THREE.Color(tone + warm, tone, tone - warm) });
    }
  }
  if (!lists.some((l) => l.length)) return null;
  const group = new THREE.Group();
  group.name = 'rocks';
  const tex = stoneTexture();
  const mat = new THREE.MeshStandardMaterial({ map: tex, vertexColors: true, roughness: 0.92, metalness: 0 });
  const disposables: { dispose: () => void }[] = [tex, mat];
  let tris = 0;
  lists.forEach((list, v) => {
    if (!list.length) return;
    const geo = rockGeometry(900 + v * 7);
    const mesh = new THREE.InstancedMesh(geo, mat, list.length);
    list.forEach((it, i) => {
      mesh.setMatrixAt(i, it.m);
      mesh.setColorAt(i, it.c);
    });
    mesh.castShadow = mesh.receiveShadow = true;
    mesh.computeBoundingSphere();
    group.add(mesh);
    disposables.push(geo, mesh);
    tris += (geo.getAttribute('position').count / 3) * list.length;
  });
  return { object: group, triangles: tris, dispose: () => disposables.forEach((d) => d.dispose()) };
}
