/**
 * Grass: blade clumps drawn in a patch that travels with the camera.
 *
 * The lawn area (polygon minus `exclude` holes, minus anything that isn't continuous ground) is
 * rasterised once into a small float texture holding ground height + a coverage mask. Two
 * instanced layers (a dense near patch and a sparser, wider far patch) wrap their clumps around
 * the point the camera looks at, so the robot is always standing in dense grass while the blade
 * count stays fixed. The vertex shader reads the texture for height/coverage and adds wind sway.
 */
import * as THREE from 'three';
import type { DecorContext, DecorItem, DecorPart } from './types';
import { bbox, excludes, pointInPolygon, makeRng, prefersReducedMotion, keepNormalsOnBackFaces, type Vec2 } from './util';

const BLADES_PER_CLUMP = 12;
const TRIS_PER_BLADE = 1;
const TRIS_PER_CLUMP = BLADES_PER_CLUMP * TRIS_PER_BLADE;
/** Contract budget: ≤ 300k grass triangles at full quality (shared by all grass items). */
export const GRASS_TRI_BUDGET = 300_000;

function clumpGeometry(seed: number, spread = 0.06): THREE.InstancedBufferGeometry {
  const rng = makeRng(seed);
  const pos: number[] = [], nrm: number[] = [], col: number[] = [], bend: number[] = [];
  const idx: number[] = [];
  for (let b = 0; b < BLADES_PER_CLUMP; b++) {
    const r = spread * Math.sqrt(rng());
    const a = rng() * Math.PI * 2;
    const bx = Math.cos(a) * r, by = Math.sin(a) * r;
    const face = rng() * Math.PI * 2; // blade facing
    const fx = Math.cos(face), fy = Math.sin(face); // width direction
    const nx = -fy, ny = fx; // face normal (horizontal)
    const w = 0.013 + rng() * 0.01;
    const hScale = 0.55 + rng() * 0.45;
    // lean outward from the clump centre (normalised by blade height in the shader)
    const leanA = a + (rng() - 0.5) * 1.2;
    const lean = 0.1 + rng() * 0.4;
    const lx = Math.cos(leanA) * lean, ly = Math.sin(leanA) * lean;
    const base = pos.length / 3;
    // one triangle: two base corners and a tip that leans (bend grows with height in the shader)
    for (const [u, side] of [[0, -1], [0, 1], [1, 0]] as const) {
      pos.push(bx + fx * w * side * 0.5, by + fy * w * side * 0.5, u * hScale);
      nrm.push(nx, ny, 0);
      col.push(u, rng(), 0);
      bend.push(lx * u * hScale, ly * u * hScale);
    }
    idx.push(base, base + 1, base + 2);
  }
  const g = new THREE.InstancedBufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute('normal', new THREE.Float32BufferAttribute(nrm, 3));
  g.setAttribute('color', new THREE.Float32BufferAttribute(col, 3));
  g.setAttribute('aBend', new THREE.Float32BufferAttribute(bend, 2));
  g.setIndex(idx);
  return g;
}

interface Field {
  tex: THREE.DataTexture;
  origin: Vec2;
  texel: number;
  res: [number, number];
  coveredArea: number;
}

/** Rasterise height + coverage. Rays only where the polygon covers, ≤ ~45k rays. */
function buildField(item: DecorItem, ctx: DecorContext): Field | null {
  const poly = item.polygon as Vec2[] | undefined;
  if (!poly || poly.length < 3) return null;
  const holes = excludes(item);
  const b = bbox(poly);
  const area = (b.maxX - b.minX) * (b.maxY - b.minY);
  const texel = Math.max(0.2, Math.sqrt(area / 45000));
  const nx = Math.ceil((b.maxX - b.minX) / texel) + 1;
  const ny = Math.ceil((b.maxY - b.minY) / texel) + 1;
  const ox = b.minX, oy = b.minY;
  const H = new Float32Array(nx * ny);
  const M = new Uint8Array(nx * ny); // 0 out, 1 in
  // coverage: outer polygon, then clear each hole only inside its own bbox (cheap with many holes)
  for (let j = 0; j < ny; j++) {
    for (let i = 0; i < nx; i++) {
      if (pointInPolygon(ox + (i + 0.5) * texel, oy + (j + 0.5) * texel, poly)) M[j * nx + i] = 1;
    }
  }
  for (const hole of holes) {
    const hb = bbox(hole);
    const i0 = Math.max(0, Math.floor((hb.minX - ox) / texel - 0.5)), i1 = Math.min(nx - 1, Math.ceil((hb.maxX - ox) / texel - 0.5));
    const j0 = Math.max(0, Math.floor((hb.minY - oy) / texel - 0.5)), j1 = Math.min(ny - 1, Math.ceil((hb.maxY - oy) / texel - 0.5));
    for (let j = j0; j <= j1; j++) {
      for (let i = i0; i <= i1; i++) {
        const k = j * nx + i;
        if (M[k] && pointInPolygon(ox + (i + 0.5) * texel, oy + (j + 0.5) * texel, hole)) M[k] = 0;
      }
    }
  }
  for (let j = 0; j < ny; j++) {
    for (let i = 0; i < nx; i++) {
      const k0 = j * nx + i;
      if (!M[k0]) continue;
      M[k0] = 0;
      const x = ox + (i + 0.5) * texel, y = oy + (j + 0.5) * texel;
      const h = ctx.groundHeight(x, y);
      if (h === null) continue;
      H[j * nx + i] = h;
      M[j * nx + i] = 1;
    }
  }
  // Not continuous ground (benches, steps, colliders): height jumps faster than a ~25° slope.
  const maxStep = Math.max(0.06, texel * 0.45);
  const bad = new Uint8Array(nx * ny);
  for (let j = 0; j < ny; j++) {
    for (let i = 0; i < nx; i++) {
      const k = j * nx + i;
      if (!M[k]) continue;
      for (const [di, dj] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
        const ii = i + di, jj = j + dj;
        if (ii < 0 || jj < 0 || ii >= nx || jj >= ny) continue;
        const kk = jj * nx + ii;
        if (M[kk] && Math.abs(H[kk] - H[k]) > maxStep) {
          // mark the higher one (the obstacle top), keep the ground side
          bad[H[kk] > H[k] ? kk : k] = 1;
        }
      }
    }
  }
  // Grow obstacle marks by one texel so blades don't poke through edges, and drop isolated highs.
  const out = new Float32Array(nx * ny * 2);
  let covered = 0;
  for (let j = 0; j < ny; j++) {
    for (let i = 0; i < nx; i++) {
      const k = j * nx + i;
      let ok = M[k] === 1 && !bad[k];
      if (ok) {
        for (const [di, dj] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
          const ii = i + di, jj = j + dj;
          if (ii >= 0 && jj >= 0 && ii < nx && jj < ny && bad[jj * nx + ii]) ok = false;
        }
      }
      out[k * 2] = H[k];
      out[k * 2 + 1] = ok ? 1 : 0;
      if (ok) covered++;
    }
  }
  // Masked texels borrow a neighbour's ground height so bilinear lookups near edges stay on the ground.
  for (let pass = 0; pass < 2; pass++) {
    for (let j = 0; j < ny; j++) {
      for (let i = 0; i < nx; i++) {
        const k = j * nx + i;
        if (out[k * 2 + 1] > 0.5) continue;
        let s = 0, n = 0;
        for (const [di, dj] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
          const ii = i + di, jj = j + dj;
          if (ii < 0 || jj < 0 || ii >= nx || jj >= ny) continue;
          const kk = jj * nx + ii;
          if (out[kk * 2 + 1] > 0.5 || (pass > 0 && M[kk] && !bad[kk])) {
            s += out[kk * 2];
            n++;
          }
        }
        if (n) out[k * 2] = s / n;
      }
    }
  }
  const tex = new THREE.DataTexture(out, nx, ny, THREE.RGFormat, THREE.FloatType);
  tex.magFilter = tex.minFilter = THREE.NearestFilter;
  tex.generateMipmaps = false;
  tex.needsUpdate = true;
  return { tex, origin: [ox, oy], texel, res: [nx, ny], coveredArea: covered * texel * texel };
}

const VERT_PRELUDE = /* glsl */ `
attribute vec4 aOffset;
attribute vec2 aBend;
uniform vec2 uCenter;
uniform float uSize;
uniform float uRadius;
uniform float uInner;
uniform float uTime;
uniform float uHeight;
uniform float uWidth;
uniform vec2 uWindDir;
uniform sampler2D uField;
uniform vec2 uFieldOrigin;
uniform float uFieldTexel;
uniform vec2 uFieldRes;
uniform vec3 uColBase;
uniform vec3 uColTip;
uniform vec3 uColDry;
float gHash(vec2 p) { p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
float gNoise(vec2 p) {
  vec2 i = floor(p), f = fract(p);
  vec2 u = f * f * (3.0 - 2.0 * f);
  return mix(mix(gHash(i), gHash(i + vec2(1, 0)), u.x), mix(gHash(i + vec2(0, 1)), gHash(i + vec2(1, 1)), u.x), u.y);
}
vec2 gField(vec2 p) {
  vec2 g = (p - uFieldOrigin) / uFieldTexel - 0.5;
  if (g.x < 0.0 || g.y < 0.0 || g.x > uFieldRes.x - 1.0 || g.y > uFieldRes.y - 1.0) return vec2(0.0);
  ivec2 i = ivec2(floor(g));
  ivec2 lim = ivec2(uFieldRes) - 2;
  i = clamp(i, ivec2(0), lim);
  vec2 f = clamp(g - vec2(i), 0.0, 1.0);
  vec2 a = texelFetch(uField, i, 0).rg;
  vec2 b = texelFetch(uField, i + ivec2(1, 0), 0).rg;
  vec2 c = texelFetch(uField, i + ivec2(0, 1), 0).rg;
  vec2 d = texelFetch(uField, i + ivec2(1, 1), 0).rg;
  return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}
`;

const VERT_MAIN = /* glsl */ `
  vec2 gBase = uCenter - 0.5 * uSize;
  vec2 gWp = gBase + mod(aOffset.xy * uSize - gBase, uSize);
  vec2 gFld = gField(gWp);
  float gD = length(gWp - uCenter);
  float gFade = (1.0 - smoothstep(uRadius * 0.45, uRadius, gD)) * smoothstep(uInner * 0.8, uInner * 1.05, gD);
  float gPatch = gNoise(gWp * 0.33);
  float gDryN = gNoise(gWp * 0.9 + 17.0) * 0.6 + gNoise(gWp * 3.1 + 5.0) * 0.4;
  float gH = uHeight * (0.55 + 0.75 * aOffset.w) * (0.6 + 0.8 * gPatch);
  gH *= smoothstep(0.0, 0.35, gFade) * (0.55 + 0.45 * gFade);
  if (gFld.g < 0.04 + aOffset.z * 0.9) gH = 0.0;
  float gYaw = fract(aOffset.z * 91.7 + aOffset.w * 13.1) * 6.2831853;
  mat2 gR = mat2(cos(gYaw), sin(gYaw), -sin(gYaw), cos(gYaw));
  float gU = color.r;
  float gSw = uTime > 0.0
    ? (sin(uTime * 1.3 + dot(gWp, vec2(0.45, 0.3))) * 0.55 + sin(uTime * 2.7 + gWp.x * 1.7 + gWp.y * 0.9) * 0.25 + 0.35)
    : 0.35;
  vec2 gWind = uWindDir * gSw * 0.22 * gH * gU * gU;
  vec3 gPos = vec3(gWp + gR * (position.xy * uWidth + aBend * gH) + gWind, gFld.r + position.z * gH);
  if (gH <= 0.002) gPos = vec3(gWp, gFld.r - 0.05);
  vec3 gN = normalize(vec3(gR * normal.xy * 0.5, 1.0));
`;

export function buildGrass(item: DecorItem, ctx: DecorContext, budgetTris: number): DecorPart | null {
  const t0 = performance.now();
  const field = buildField(item, ctx);
  if (!field) return null;
  const height = typeof item.height === 'number' ? item.height : 0.12;
  const density = typeof item.density === 'number' ? item.density : 40;
  const seed = typeof item.seed === 'number' ? item.seed : 1;
  const q = ctx.lowQuality ? 0.25 : 1;

  // Near layer: dense patch around the view target; far layer: sparser, wider, skips the middle.
  const nearSize = ctx.lowQuality ? 9 : 13;
  const farSize = ctx.lowQuality ? 20 : 28;
  const budgetClumps = Math.floor((budgetTris * q) / TRIS_PER_CLUMP);
  let nearCount = Math.round(density * 3 * nearSize * nearSize * q);
  nearCount = Math.min(nearCount, Math.floor(budgetClumps * 0.78));
  const farCount = Math.max(0, budgetClumps - nearCount);

  const group = new THREE.Group();
  group.name = 'grass';
  const disposables: { dispose: () => void }[] = [field.tex];
  const reduced = prefersReducedMotion();
  const palette = Array.isArray(item.colors) ? (item.colors as string[]) : [];
  const colBase = new THREE.Color(palette[0] ?? '#26401a');
  const colTip = new THREE.Color(palette[1] ?? '#6f9a3a');
  const colDry = new THREE.Color(palette[2] ?? '#9c9450');

  const layers: { mesh: THREE.Mesh; size: number; uniforms: Record<string, THREE.IUniform> }[] = [];
  const makeLayer = (count: number, size: number, inner: number, widthMul: number, layerSeed: number, spread: number) => {
    if (count <= 0) return;
    const geo = clumpGeometry(layerSeed, spread);
    const rng = makeRng(layerSeed * 7 + 3);
    const off = new Float32Array(count * 4);
    // stratified so clumps are evenly spread over the patch
    const side = Math.ceil(Math.sqrt(count));
    for (let i = 0; i < count; i++) {
      const gx = i % side, gy = Math.floor(i / side);
      off[i * 4] = (gx + rng()) / side;
      off[i * 4 + 1] = (gy + rng()) / side;
      off[i * 4 + 2] = rng();
      off[i * 4 + 3] = rng();
    }
    geo.setAttribute('aOffset', new THREE.InstancedBufferAttribute(off, 4));
    geo.instanceCount = count;
    const uniforms: Record<string, THREE.IUniform> = {
      uCenter: { value: new THREE.Vector2() },
      uSize: { value: size },
      uRadius: { value: size * 0.5 },
      uInner: { value: inner },
      uTime: { value: 0 },
      uHeight: { value: height },
      uWidth: { value: widthMul },
      uWindDir: { value: new THREE.Vector2(0.8, 0.6) },
      uField: { value: field.tex },
      uFieldOrigin: { value: new THREE.Vector2(field.origin[0], field.origin[1]) },
      uFieldTexel: { value: field.texel },
      uFieldRes: { value: new THREE.Vector2(field.res[0], field.res[1]) },
      uColBase: { value: colBase },
      uColTip: { value: colTip },
      uColDry: { value: colDry },
    };
    // Lambert: no specular sheen (standard materials turn a lawn silver when looking toward the sun)
    const mat = new THREE.MeshLambertMaterial({ vertexColors: true, side: THREE.DoubleSide });
    mat.onBeforeCompile = (shader) => {
      Object.assign(shader.uniforms, uniforms);
      shader.vertexShader = shader.vertexShader
        .replace('#include <common>', `#include <common>\n${VERT_PRELUDE}`)
        .replace(
          '#include <color_vertex>',
          `${VERT_MAIN}
  vec3 gC = mix(uColBase, uColTip, gU);
  gC = mix(gC, uColDry * mix(0.75, 1.0, gU), smoothstep(0.55, 0.9, gDryN) * 0.45);
  gC *= 0.82 + 0.36 * aOffset.w;
  gC *= mix(0.5, 1.0, smoothstep(0.0, 0.6, gU));
  vColor = vec4(gC, 1.0);`,
        )
        .replace('#include <beginnormal_vertex>', 'vec3 objectNormal = gN;')
        .replace('#include <begin_vertex>', 'vec3 transformed = gPos;');
      keepNormalsOnBackFaces(shader);
    };
    mat.customProgramCacheKey = () => 'decor-grass-v2';
    const mesh = new THREE.Mesh(geo, mat);
    mesh.frustumCulled = false;
    mesh.castShadow = false;
    mesh.receiveShadow = true;
    mesh.name = `grass-${size}`;
    mesh.onBeforeRender = (_r, _s, camera) => placePatch(camera, uniforms, size);
    group.add(mesh);
    layers.push({ mesh, size, uniforms });
    disposables.push(geo, mat);
  };
  makeLayer(nearCount, nearSize, 0, 1, seed, 0.06);
  // far clumps are spread wide so they read as an even scatter of blades, not tufts
  makeLayer(farCount, farSize, nearSize * 0.38, 1.5, seed + 101, 0.22);

  const tris = (nearCount + farCount) * TRIS_PER_CLUMP;
  console.info(
    `decor grass: ${nearCount}+${farCount} clumps, ${tris} tris, field ${field.res[0]}x${field.res[1]} @${field.texel.toFixed(2)} m, ${(performance.now() - t0).toFixed(0)} ms`,
  );
  return {
    object: group,
    triangles: tris,
    update: (t) => {
      for (const l of layers) l.uniforms.uTime.value = reduced ? 0 : t + 1;
    },
    dispose: () => disposables.forEach((d) => d.dispose()),
  };
}

const _p = new THREE.Vector3();
const _d = new THREE.Vector3();

/** Centre the patch on where the camera looks (MuJoCo frame: x = three x, y = -three z, z = three y). */
function placePatch(camera: THREE.Camera, u: Record<string, THREE.IUniform>, size: number): void {
  camera.getWorldPosition(_p);
  camera.getWorldDirection(_d);
  const cx = _p.x, cy = -_p.z, cz = _p.y;
  const dx = _d.x, dy = -_d.z, dz = _d.y;
  let tx: number, ty: number;
  if (dz < -0.05) {
    // ground plane at roughly z = 0 (good enough for picking a patch centre)
    const t = Math.min(-cz / dz, size * 0.9);
    tx = cx + dx * t;
    ty = cy + dy * t;
  } else {
    const l = Math.hypot(dx, dy) || 1;
    tx = cx + (dx / l) * size * 0.3;
    ty = cy + (dy / l) * size * 0.3;
  }
  // low cameras: keep the camera itself inside the patch so nearby grass never pops
  const maxOff = size * 0.32;
  const ox = tx - cx, oy = ty - cy, ol = Math.hypot(ox, oy);
  if (cz < 3 && ol > maxOff) {
    tx = cx + (ox / ol) * maxOff;
    ty = cy + (oy / ol) * maxOff;
  }
  (u.uCenter.value as THREE.Vector2).set(tx, ty);
}
