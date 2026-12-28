/**
 * Night sky (decor kind "nightsky"): a twinkling starfield with a faint Milky Way band and a large,
 * softly glowing moon. Drawn on a sphere far from the scene (keep `viewDistance` above `radius`),
 * unaffected by fog, behind everything else.
 *
 *   { "kind": "nightsky", "stars": 1800, "radius": 1100,
 *     "moon": { "azimuth": -110, "elevation": 20, "size": 2.4, "color": "#fff3dc" }, "seed": 3 }
 *
 * azimuth is measured in degrees from +x toward +y (MuJoCo world), size is the disc's angular
 * diameter in degrees (anime moons are big: 2-3).
 */
import * as THREE from 'three';
import type { DecorContext, DecorItem, DecorPart } from './types';
import { makeRng, prefersReducedMotion } from './util';

const starVert = /* glsl */ `
attribute vec3 aStar; // size px, phase, speed
attribute vec3 color;
uniform float uTime;
uniform float uPx;
varying vec3 vCol;
varying float vA;
void main() {
  vCol = color;
  vA = 0.7 + 0.3 * sin(uTime * aStar.z + aStar.y);
  gl_PointSize = aStar.x * uPx;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}`;
const starFrag = /* glsl */ `
varying vec3 vCol;
varying float vA;
void main() {
  vec2 p = gl_PointCoord * 2.0 - 1.0;
  float a = exp(-dot(p, p) * 4.0) * vA;
  gl_FragColor = vec4(vCol, a);
  #include <colorspace_fragment>
}`;
const moonVert = /* glsl */ `
varying vec2 vUv;
void main() {
  vUv = uv * 2.0 - 1.0;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}`;
const moonFrag = /* glsl */ `
uniform vec3 uCol;
uniform float uDisc; // disc radius in quad units
varying vec2 vUv;
float h21(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float vnoise(vec2 p) {
  vec2 i = floor(p), f = fract(p);
  vec2 u = f * f * (3.0 - 2.0 * f);
  return mix(mix(h21(i), h21(i + vec2(1, 0)), u.x), mix(h21(i + vec2(0, 1)), h21(i + vec2(1, 1)), u.x), u.y);
}
void main() {
  float r = length(vUv);
  float rd = r / uDisc;
  vec3 c;
  float a;
  if (rd < 1.0) {
    vec2 q = vUv / uDisc;
    float maria = vnoise(q * 3.0 + 4.0) * 0.6 + vnoise(q * 7.0) * 0.4;
    float shade = mix(1.0, 0.78, smoothstep(0.45, 0.75, maria));
    float limb = mix(1.0, 0.82, pow(rd, 3.0));
    c = uCol * shade * limb * 1.25;
    a = smoothstep(1.0, 0.97, rd);
  } else {
    c = uCol * 0.9;
    a = 0.0;
  }
  float glow = exp(-(rd - 1.0) * 1.6) * 0.38 + exp(-(rd - 1.0) * 0.35) * 0.12;
  glow *= smoothstep(1.0, 0.7, r); // fade out before the quad edge (no visible square)
  if (rd >= 1.0) a = glow;
  else a = max(a, 0.0);
  gl_FragColor = vec4(c, clamp(a, 0.0, 1.0));
  #include <colorspace_fragment>
}`;

export function buildNightSky(items: DecorItem[], ctx: DecorContext): DecorPart | null {
  const item = items[0];
  if (!item) return null;
  const rng = makeRng(typeof item.seed === 'number' ? item.seed : 3);
  const R = typeof item.radius === 'number' ? item.radius : 1100;
  const count = Math.round((typeof item.stars === 'number' ? item.stars : 1800) * (ctx.lowQuality ? 0.35 : 1));
  const group = new THREE.Group();
  group.name = 'nightsky';

  // --- stars ------------------------------------------------------------------------------------
  const pos = new Float32Array(count * 3);
  const col = new Float32Array(count * 3);
  const st = new Float32Array(count * 3);
  // Milky Way: a tilted great circle
  const band = new THREE.Vector3(0.35, 0.55, 0.76).normalize();
  const tmp = new THREE.Vector3();
  const c = new THREE.Color();
  for (let i = 0; i < count; i++) {
    let x = 0, y = 0, z = 0;
    for (let tries = 0; tries < 8; tries++) {
      z = 0.03 + 0.97 * rng();
      z = Math.pow(z, 0.8);
      const a = rng() * Math.PI * 2;
      const r = Math.sqrt(1 - z * z);
      x = r * Math.cos(a);
      y = r * Math.sin(a);
      // 40% of stars concentrate near the band
      const near = Math.abs(tmp.set(x, y, z).dot(band));
      if (i % 5 < 3 || near < 0.12 + 0.2 * rng()) break;
    }
    pos.set([x * R, y * R, z * R], i * 3);
    const warm = rng();
    c.setRGB(0.85 + 0.15 * warm, 0.88 + 0.08 * rng(), 1.0 - 0.25 * warm);
    const b = 0.45 + 0.55 * Math.pow(rng(), 3);
    col.set([c.r * b, c.g * b, c.b * b], i * 3);
    st.set([1.6 + 3.0 * Math.pow(rng(), 4), rng() * 6.28, 0.6 + rng() * 2.2], i * 3);
  }
  const sg = new THREE.BufferGeometry();
  sg.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  sg.setAttribute('color', new THREE.BufferAttribute(col, 3));
  sg.setAttribute('aStar', new THREE.BufferAttribute(st, 3));
  sg.boundingSphere = new THREE.Sphere(new THREE.Vector3(), R * 1.1);
  const su = { uTime: { value: 0 }, uPx: { value: 1 } };
  const sm = new THREE.ShaderMaterial({
    vertexShader: starVert, fragmentShader: starFrag, uniforms: su,
    transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, toneMapped: false, fog: false,
  });
  const stars = new THREE.Points(sg, sm);
  stars.frustumCulled = false;
  stars.renderOrder = -2;
  stars.onBeforeRender = (renderer) => {
    su.uPx.value = renderer.getPixelRatio();
  };
  group.add(stars);

  // --- moon -------------------------------------------------------------------------------------
  const m = (item.moon ?? {}) as { azimuth?: number; elevation?: number; size?: number; color?: string };
  const az = THREE.MathUtils.degToRad(m.azimuth ?? -110);
  const el = THREE.MathUtils.degToRad(m.elevation ?? 20);
  const dir = new THREE.Vector3(Math.cos(el) * Math.cos(az), Math.cos(el) * Math.sin(az), Math.sin(el));
  const Rm = R * 0.95;
  const discR = Rm * Math.tan(THREE.MathUtils.degToRad((m.size ?? 2.4) / 2));
  const half = discR * 5;
  const right = new THREE.Vector3(0, 0, 1).cross(dir).normalize();
  const up = dir.clone().cross(right).normalize();
  const ctr = dir.clone().multiplyScalar(Rm);
  const corners = [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([a, b]) => ctr.clone().addScaledVector(right, a * half).addScaledVector(up, b * half));
  const mg = new THREE.BufferGeometry();
  mg.setAttribute('position', new THREE.Float32BufferAttribute(corners.flatMap((p) => [p.x, p.y, p.z]), 3));
  mg.setAttribute('uv', new THREE.Float32BufferAttribute([0, 0, 1, 0, 1, 1, 0, 1], 2));
  mg.setIndex([0, 1, 2, 0, 2, 3]);
  const mm = new THREE.ShaderMaterial({
    vertexShader: moonVert, fragmentShader: moonFrag,
    uniforms: { uCol: { value: new THREE.Color(m.color ?? '#fff3dc') }, uDisc: { value: 0.2 } },
    transparent: true, depthWrite: false, toneMapped: false, fog: false, side: THREE.DoubleSide,
  });
  const moon = new THREE.Mesh(mg, mm);
  moon.frustumCulled = false;
  moon.renderOrder = -1;
  group.add(moon);

  const still = prefersReducedMotion();
  return {
    object: group,
    triangles: 2,
    update: (t) => {
      su.uTime.value = still ? 0 : t;
    },
    dispose: () => {
      sg.dispose();
      sm.dispose();
      mg.dispose();
      mm.dispose();
    },
  };
}
