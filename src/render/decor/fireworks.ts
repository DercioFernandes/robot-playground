/**
 * Fireworks show (decor kind "fireworks"): Japanese-style hanabi over the sea.
 *
 *   { "kind": "fireworks", "area": [[x0, y0], [x1, y1]], "height": [55, 105], "interval": [0.6, 1.8],
 *     "colors": ["#ff3b3b", ...], "flash": true, "seed": 7, "level": -0.04 }
 *
 * `level` is the sea level: a second draw of the same points (MIRROR shader variant) shows the bursts
 * reflected in the water, wobbling with the waves.
 * `indoor: [[x0,y0],[x1,y1]]` (optional) scales the unshadowed flash light by `indoorFlash` (0.2) while
 * the camera is over that footprint, so bursts do not wash interiors through the walls.
 *
 * Shells launch from random points in `area` (a rectangle on the water), climb with a sparkling tail and
 * burst into one of four patterns: peony (round dots), chrysanthemum (trailing stars that change colour),
 * willow (long drooping gold) and ring (a tilted flat ring). Everything is one GPU point cloud: a fixed pool
 * of shell slots, each a set of points whose motion is evaluated in the vertex shader from a few per-slot
 * uniforms (launch / burst position and time, colours, type). The CPU only re-arms a slot when it is free,
 * so a frame costs a handful of uniform writes and no allocations. Additive blending, no depth write.
 *
 * Each burst also drives a single far point light (decay 0) and the shared `fireworkFlash` state, which
 * the sea shader uses for coloured glints. lowQuality halves the slots and stars and drops the light;
 * prefers-reduced-motion shows a still frame of three open bursts (no flashes).
 */
import * as THREE from 'three';
import type { DecorContext, DecorItem, DecorPart } from './types';
import { makeRng, prefersReducedMotion, range, type Rng } from './util';

/** Current burst light (linear RGB, strength 0..~1.5, world position), read by the sea shader. */
export const fireworkFlash = { color: new THREE.Color(0, 0, 0), strength: 0, pos: new THREE.Vector3(80, -90, 70) };

/** One shell event for the sound engine. Times are decor seconds; positions are MuJoCo world metres. */
export interface FireworkEvent {
  kind: 'launch' | 'burst';
  t: number;
  pos: [number, number, number];
  /** TYPES index: 0 peony, 1 chrysanthemum, 2 willow, 3 ring */
  type: number;
  radius: number;
  /** launch: seconds until the burst */
  climb: number;
}

/**
 * Shell events for src/audio (presentation only). The show pushes; the sound engine drains `events`
 * and schedules each sound at its event time plus the distance delay. `now` is the current decor time.
 */
export const fireworkAudio = {
  active: false,
  now: 0,
  events: [] as FireworkEvent[],
  /** the fireworks item's `indoor` footprint, for muffling the show indoors */
  indoor: null as [number, number][] | null,
};
const MAX_EVENTS = 64;

const PALETTE = ['#ff3b3b', '#ffc94a', '#59ff7a', '#4aa8ff', '#c46bff', '#fff4e0', '#ff7ac8', '#ff8a2a', '#5ff6ff'];
const ROCKET_PTS = 24;

/** Per-type constants, mirrored in the shader: life (s), radius range (m), weight. */
const TYPES = [
  { life: 2.0, r: [18, 27], w: 0.32 }, // peony
  { life: 2.8, r: [22, 31], w: 0.28 }, // chrysanthemum
  { life: 4.4, r: [20, 28], w: 0.2 }, // willow
  { life: 2.1, r: [16, 23], w: 0.2 }, // ring
];

const vert = (slots: number, trail: number) => /* glsl */ `
#define S ${slots}
#define T ${trail}.0
#define RP ${ROCKET_PTS}.0
attribute vec4 aInfo; // slot, role (0 rocket, 1 star, 2 halo), trail index, seed
uniform float uTime;
uniform float uScale;
uniform vec4 uLaunch[S]; // xyz, launch time
uniform vec4 uBurst[S];  // xyz, burst time
uniform vec4 uCol1[S];   // rgb, type
uniform vec4 uCol2[S];   // rgb, radius
uniform vec4 uAxis[S];   // ring normal, unused
#ifdef MIRROR
uniform float uLevel;    // sea level (local z)
uniform vec3 uCamLocal;  // camera position in the cloud's local frame
#endif
varying vec3 vCol;
varying float vAlpha;
varying float vHalo;

float hash(float n) { return fract(sin(n) * 43758.5453123); }

void main() {
  int s = int(aInfo.x + 0.5);
  float role = aInfo.y, ti = aInfo.z, seed = aInfo.w;
  vec4 L = uLaunch[s], B = uBurst[s], c1 = uCol1[s], c2 = uCol2[s];
  vec3 pos = B.xyz;
  vec3 col = c1.rgb;
  float size = 0.0, alpha = 0.0;
  vHalo = 0.0;
  if (role < 0.5) {
    float u = (uTime - L.w - ti * 0.014) / max(B.w - L.w, 0.01);
    if (u >= 0.0 && u <= 1.0) {
      float e = 1.0 - (1.0 - u) * (1.0 - u);
      pos = mix(L.xyz, B.xyz, e);
      pos += position * ti * 0.05;
      float k = 1.0 - ti / RP;
      size = 0.9 * k + 0.25;
      alpha = k * (0.55 + 0.45 * hash(seed * 13.0 + floor(uTime * 30.0)));
      col = vec3(1.0, 0.62, 0.3);
    }
  } else if (role < 1.5) {
    int type = int(c1.w + 0.5);
    float life = 2.0, k = 2.2, g = 9.8, dt = 0.022, sz = 2.6;
    if (type == 1) { life = 2.8; k = 1.8; dt = 0.04; }
    else if (type == 2) { life = 4.4; k = 2.6; g = 13.0; dt = 0.1; sz = 2.0; }
    else if (type == 3) { life = 2.1; k = 2.4; g = 6.0; dt = 0.018; }
    float lifeJ = life * (0.85 + 0.3 * seed);
    float tau = uTime - B.w - ti * dt;
    if (tau >= 0.0 && tau <= lifeJ) {
      vec3 d = position;
      float R = c2.w * (0.88 + 0.24 * hash(seed * 7.13));
      if (type == 3) { vec3 n = uAxis[s].xyz; d = normalize(d - dot(d, n) * n + 1e-4); R *= 0.95 + 0.05 * hash(seed); }
      float ek = 1.0 - exp(-k * tau);
      pos = B.xyz + d * R * ek;
      pos.z -= (g / k) * (tau - ek / k);
      float f = tau / lifeJ;
      float tk = 1.0 - ti / T;
      alpha = (1.0 - smoothstep(0.55, 1.0, f)) * pow(tk, 1.4);
      if (type == 1) col = mix(c1.rgb, c2.rgb, smoothstep(0.35, 0.7, f));
      else if (type == 2) col = mix(vec3(1.0, 0.66, 0.26), vec3(0.9, 0.38, 0.08), smoothstep(0.0, 0.5, f));
      else col = hash(seed * 3.3) < 0.5 ? c1.rgb : c2.rgb;
      col = mix(vec3(1.0, 0.95, 0.85), col, smoothstep(0.0, 0.12, tau));
      if (f > 0.45 && type != 0) alpha *= step(0.32, hash(seed * 91.7 + floor(uTime * 22.0)));
      size = sz * (1.0 - 0.55 * ti / T) * (1.0 - 0.4 * f);
    }
  } else {
    float tau = uTime - B.w;
    if (tau >= 0.0 && tau < 0.8) {
      size = c2.w * 1.7;
      alpha = pow(1.0 - tau / 0.8, 2.0) * 0.22;
      col = mix(vec3(1.0, 0.95, 0.9), c1.rgb, 0.55);
      vHalo = 1.0;
    }
  }
  bool persp = projectionMatrix[2][3] < -0.5;
#ifdef MIRROR
  // reflection in the sea: mirror about the water level with a wavy wobble, then slide the point along
  // the view ray onto the water plane so land in front hides it and the seabed does not
  vec3 mp = pos;
  mp.z = 2.0 * uLevel - pos.z;
  mp.x += sin(mp.z * 0.35 + uTime * 2.0) * 0.6;
  alpha *= 0.4;
  size *= 1.4;
  vec3 cl = uCamLocal;
  float kk = (uLevel + 0.02 - cl.z) / min(mp.z - cl.z, -1e-3);
  vec3 sp = cl + (mp - cl) * clamp(kk, 0.0, 1.0);
  if (!persp || cl.z <= uLevel + 0.05) alpha = 0.0;
  vec4 mvSize = modelViewMatrix * vec4(mp, 1.0);
  vec4 mv = modelViewMatrix * vec4(sp, 1.0);
  float px = size * uScale / max(-mvSize.z, 0.1);
#else
  vec4 mv = modelViewMatrix * vec4(pos, 1.0);
  float px = persp ? size * uScale / max(-mv.z, 0.1) : size * uScale;
#endif
  vCol = col;
  vAlpha = alpha;
  gl_PointSize = clamp(px, 2.0, 320.0);
  gl_Position = alpha > 0.003 ? projectionMatrix * mv : vec4(2.0, 2.0, 2.0, 1.0);
}`;

const frag = /* glsl */ `
varying vec3 vCol;
varying float vAlpha;
varying float vHalo;
void main() {
  vec2 p = gl_PointCoord * 2.0 - 1.0;
  float r2 = dot(p, p);
  if (r2 > 1.0) discard;
  vec3 c = vCol;
  float a;
  if (vHalo > 0.5) {
    a = exp(-r2 * 6.0) * vAlpha;
  } else {
    float core = exp(-r2 * 10.0);
    a = (core + exp(-r2 * 1.6) * 0.55) * vAlpha;
    c = mix(vCol, vec3(1.0), core * 0.12);
  }
  gl_FragColor = vec4(c, a);
  #include <colorspace_fragment>
}`;

interface Slot {
  free: number; // time after which the slot can be re-armed
  burst: number;
  radius: number;
  col: THREE.Color;
}

export function buildFireworks(items: DecorItem[], ctx: DecorContext): DecorPart | null {
  const item = items[0];
  if (!item) return null;
  const reduced = prefersReducedMotion();
  const slots = ctx.lowQuality ? 6 : 12;
  const stars = ctx.lowQuality ? 80 : 260;
  const trail = ctx.lowQuality ? 3 : 8;
  const level = typeof item.level === 'number' ? item.level : 0;
  // the flash light is unshadowed, so it would wash interiors through walls: dim it while the camera
  // is over this [[x0,y0],[x1,y1]] footprint (e.g. the house)
  const indoor = Array.isArray(item.indoor) ? (item.indoor as [number, number][]) : null;
  const indoorFlash = typeof item.indoorFlash === 'number' ? item.indoorFlash : 0.2;
  const area = (Array.isArray(item.area) ? item.area : [[60, -120], [160, -50]]) as [number, number][];
  const [ax0, ay0] = area[0], [ax1, ay1] = area[1];
  const [h0, h1] = (Array.isArray(item.height) ? item.height : [55, 105]) as [number, number];
  const [i0, i1] = (Array.isArray(item.interval) ? item.interval : [0.6, 1.8]) as [number, number];
  const palette = ((Array.isArray(item.colors) && item.colors.length ? item.colors : PALETTE) as string[]).map((c) => new THREE.Color(c));
  const rng: Rng = makeRng(typeof item.seed === 'number' ? item.seed : 7);

  // --- static geometry: per point (direction or tail jitter) + info --------------------------------
  const perSlot = ROCKET_PTS + stars * trail + 1;
  const n = slots * perSlot;
  const dir = new Float32Array(n * 3);
  const info = new Float32Array(n * 4);
  let k = 0;
  const put = (s: number, role: number, ti: number, seed: number, x: number, y: number, z: number) => {
    dir.set([x, y, z], k * 3);
    info.set([s, role, ti, seed], k * 4);
    k++;
  };
  for (let s = 0; s < slots; s++) {
    for (let i = 0; i < ROCKET_PTS; i++) put(s, 0, i, rng(), rng() - 0.5, rng() - 0.5, -rng());
    for (let j = 0; j < stars; j++) {
      // evenly spread directions (Fibonacci sphere) with a little jitter
      const t = (j + 0.5) / stars;
      const z = 1 - 2 * t;
      const r = Math.sqrt(Math.max(0, 1 - z * z));
      const a = j * 2.39996323 + s;
      const v = new THREE.Vector3(r * Math.cos(a), r * Math.sin(a), z);
      v.x += (rng() - 0.5) * 0.08;
      v.y += (rng() - 0.5) * 0.08;
      v.z += (rng() - 0.5) * 0.08;
      v.normalize();
      const seed = rng();
      for (let ti = 0; ti < trail; ti++) put(s, 1, ti, seed, v.x, v.y, v.z);
    }
    put(s, 2, 0, rng(), 0, 0, 1);
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(dir, 3));
  geo.setAttribute('aInfo', new THREE.BufferAttribute(info, 4));
  geo.boundingSphere = new THREE.Sphere(new THREE.Vector3(), 1e5);

  const vec4s = () => Array.from({ length: slots }, () => new THREE.Vector4(0, 0, -1000, -1000));
  const uniforms = {
    uTime: { value: 0 },
    uScale: { value: 500 },
    uLaunch: { value: vec4s() },
    uBurst: { value: vec4s() },
    uCol1: { value: vec4s() },
    uCol2: { value: vec4s() },
    uAxis: { value: Array.from({ length: slots }, () => new THREE.Vector4(0, 1, 0, 0)) },
  };
  const mat = new THREE.ShaderMaterial({
    vertexShader: vert(slots, trail),
    fragmentShader: frag,
    uniforms,
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    toneMapped: false,
    fog: false,
  });
  const points = new THREE.Points(geo, mat);
  points.name = 'fireworks';
  points.frustumCulled = false;
  points.renderOrder = 20;
  const size = new THREE.Vector2();
  points.onBeforeRender = (renderer, _scene, camera) => {
    renderer.getDrawingBufferSize(size);
    uniforms.uScale.value = camera.projectionMatrix.elements[5] * size.y * 0.5;
  };

  const group = new THREE.Group();
  group.name = 'fireworks';
  group.add(points);

  // reflection on the sea: a second draw of the same geometry (shared uniforms, MIRROR shader variant)
  const camLocal = new THREE.Vector3();
  const mirrorMat = new THREE.ShaderMaterial({
    vertexShader: vert(slots, trail),
    fragmentShader: frag,
    uniforms: { ...uniforms, uLevel: { value: level }, uCamLocal: { value: camLocal } },
    defines: { MIRROR: 1 },
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    toneMapped: false,
    fog: false,
  });
  const mirror = new THREE.Points(geo, mirrorMat);
  mirror.name = 'fireworks-reflection';
  mirror.frustumCulled = false;
  mirror.renderOrder = 19;
  mirror.onBeforeRender = (renderer, _scene, camera) => {
    renderer.getDrawingBufferSize(size);
    uniforms.uScale.value = camera.projectionMatrix.elements[5] * size.y * 0.5;
    camLocal.setFromMatrixPosition(camera.matrixWorld);
    mirror.worldToLocal(camLocal);
  };
  group.add(mirror);
  let light: THREE.PointLight | null = null;
  if (item.flash !== false && !ctx.lowQuality && !reduced) {
    light = new THREE.PointLight(0xffffff, 0, 0, 0);
    light.position.copy(fireworkFlash.pos);
    group.add(light);
  }

  const slot: Slot[] = Array.from({ length: slots }, () => ({ free: -1, burst: -1e3, radius: 25, col: new THREE.Color() }));

  const arm = (s: number, t: number, typeForce = -1) => {
    let type = typeForce;
    if (type < 0) {
      let x = rng();
      type = 0;
      for (; type < TYPES.length - 1; type++) {
        x -= TYPES[type].w;
        if (x < 0) break;
      }
    }
    const T = TYPES[type];
    const lx = range(rng, ax0, ax1), ly = range(rng, ay0, ay1);
    const h = range(rng, h0, h1);
    const climb = 1.5 + h / 70;
    const c1 = palette[Math.floor(rng() * palette.length)];
    const c2 = rng() < 0.6 ? c1 : palette[Math.floor(rng() * palette.length)];
    const radius = range(rng, T.r[0], T.r[1]);
    uniforms.uLaunch.value[s].set(lx, ly, 0.5, t);
    uniforms.uBurst.value[s].set(lx + range(rng, -4, 4), ly + range(rng, -4, 4), h, t + climb);
    uniforms.uCol1.value[s].set(c1.r, c1.g, c1.b, type);
    uniforms.uCol2.value[s].set(c2.r, c2.g, c2.b, radius);
    // ring: face roughly toward the shore (+y), tilted at random
    const nx = range(rng, -0.5, 0.5), nz = range(rng, -0.6, 0.6);
    const inv = 1 / Math.hypot(nx, 1, nz);
    uniforms.uAxis.value[s].set(nx * inv, inv, nz * inv, 0);
    const S = slot[s];
    S.burst = t + climb;
    S.radius = radius;
    S.col.copy(type === 2 ? palette[1] : c1);
    S.free = t + climb + T.life * 1.2 + 0.8;
    if (!reduced) {
      const B = uniforms.uBurst.value[s];
      const ev = fireworkAudio.events;
      ev.push({ kind: 'launch', t, pos: [lx, ly, 0.5], type, radius, climb });
      ev.push({ kind: 'burst', t: t + climb, pos: [B.x, B.y, B.z], type, radius, climb });
      if (ev.length > MAX_EVENTS) ev.splice(0, ev.length - MAX_EVENTS);
    }
  };

  if (reduced) {
    // still frame: three bursts held open
    const t0 = 100;
    for (let s = 0; s < Math.min(3, slots); s++) arm(s, t0 - 2.5 - s * 0.35, [1, 0, 3][s]);
    uniforms.uTime.value = t0;
    return { object: group, triangles: 0, dispose: () => { geo.dispose(); mat.dispose(); mirrorMat.dispose(); } };
  }

  let next = 0;
  let salvo = 0;
  let nextFinale = 0;
  let started = false;
  fireworkAudio.active = true;
  fireworkAudio.indoor = indoor;
  fireworkAudio.events.length = 0;
  const update = (t: number) => {
    uniforms.uTime.value = t;
    fireworkAudio.now = t;
    if (!started) {
      // decor time counts from page load: start the show now, with two shells already in the air
      started = true;
      arm(0, t - 1.2, 1);
      arm(1, t - 0.4, 0);
      next = t + 0.4;
      nextFinale = t + 20;
    }
    if (t >= next) {
      const s = slot.findIndex((x) => x.free < t);
      if (s >= 0) arm(s, t);
      if (salvo > 0) {
        salvo--;
        next = t + range(rng, 0.12, 0.3);
      } else if (t > nextFinale) {
        salvo = Math.min(slots - 2, 5);
        nextFinale = t + range(rng, 18, 30);
        next = t + 0.15;
      } else {
        next = t + range(rng, i0, i1);
      }
    }
    // burst light: sum of fading flashes
    let str = 0, r = 0, g = 0, b = 0, px = 0, py = 0, pz = 0;
    for (let s = 0; s < slots; s++) {
      const dt = t - slot[s].burst;
      if (dt < 0 || dt > 0.9) continue;
      const w = (1 - dt / 0.9) ** 2 * (slot[s].radius / 30);
      const B = uniforms.uBurst.value[s];
      str += w;
      r += slot[s].col.r * w; g += slot[s].col.g * w; b += slot[s].col.b * w;
      px += B.x * w; py += B.y * w; pz += B.z * w;
    }
    fireworkFlash.strength = Math.min(1.5, str);
    if (str > 1e-3) {
      fireworkFlash.color.setRGB(r / str, g / str, b / str);
      fireworkFlash.pos.set(px / str, py / str, pz / str);
    }
    if (light) {
      const inside = indoor !== null && camLocal.x > indoor[0][0] && camLocal.x < indoor[1][0]
        && camLocal.y > indoor[0][1] && camLocal.y < indoor[1][1];
      light.intensity = fireworkFlash.strength * 1.6 * (inside ? indoorFlash : 1);
      light.color.copy(fireworkFlash.color);
      light.position.copy(fireworkFlash.pos);
    }
  };
  return {
    object: group,
    update,
    triangles: 0,
    dispose: () => {
      geo.dispose();
      mat.dispose();
      mirrorMat.dispose();
      light?.dispose();
      fireworkFlash.strength = 0;
      fireworkAudio.active = false;
      fireworkAudio.events.length = 0;
      fireworkAudio.indoor = null;
    },
  };
}
