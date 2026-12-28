/**
 * Sea surface (decor kind "sea"): clear shallow water over the sand that deepens to open sea, with
 * lapping foam at the waterline, shoreward wave crests, a moon glitter path and coloured glints from
 * the fireworks. Visual only (the robots never touch it).
 *
 *   { "kind": "sea", "shore": [[x, y], ...], "level": -0.04,
 *     "shallow": "#2f8c8c", "deep": "#06142a", "sky": "#1a2a52", "skyHorizon": "#2a3f7a", "foam": "#c8d6ea",
 *     "moon": [dx, dy, dz], "extent": 2400 }
 *
 * `shore` is the waterline, west to east, land on the +y side; the scene's sand mesh must cross `level`
 * along it. The mesh is a grid in (x, distance from the shore) so the shader gets the distance for free
 * as an attribute: fine rows at the waterline, kilometre rows at the horizon (~3k vertices).
 */
import * as THREE from 'three';
import type { DecorContext, DecorItem, DecorPart } from './types';
import { prefersReducedMotion } from './util';
import { fireworkFlash } from './fireworks';

const vert = /* glsl */ `
attribute float aShore;
varying float vD;
varying vec2 vXY;
varying vec3 vWorld;
#include <fog_pars_vertex>
void main() {
  vD = aShore;
  vXY = position.xy;
  vec4 w = modelMatrix * vec4(position, 1.0);
  vWorld = w.xyz;
  vec4 mvPosition = viewMatrix * w;
  gl_Position = projectionMatrix * mvPosition;
  #include <fog_vertex>
}`;

const frag = /* glsl */ `
uniform float uTime;
uniform vec3 uShallow, uDeep, uSky, uSkyHorizon, uFoam, uMoonDir, uMoonCol, uFlashCol, uFlashPos;
uniform float uFlash;
uniform mat4 uModelM;
varying float vD;
varying vec2 vXY;
varying vec3 vWorld;
#include <fog_pars_fragment>

float h21(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float vnoise(vec2 p) {
  vec2 i = floor(p), f = fract(p);
  vec2 u = f * f * (3.0 - 2.0 * f);
  return mix(mix(h21(i), h21(i + vec2(1, 0)), u.x), mix(h21(i + vec2(0, 1)), h21(i + vec2(1, 1)), u.x), u.y);
}
// sum of directional waves: returns the height gradient (local x, y)
vec2 waveGrad(vec2 p, float t, float fade) {
  vec2 g = vec2(0.0);
  const int N = 5;
  vec2 dirs[5]; dirs[0] = vec2(0.15, 1.0); dirs[1] = vec2(-0.45, 0.9); dirs[2] = vec2(0.7, 0.7); dirs[3] = vec2(-0.9, 0.35); dirs[4] = vec2(0.3, -1.0);
  float freq[5]; freq[0] = 0.35; freq[1] = 0.62; freq[2] = 1.1; freq[3] = 1.9; freq[4] = 3.1;
  float amp[5]; amp[0] = 0.11; amp[1] = 0.08; amp[2] = 0.05; amp[3] = 0.035; amp[4] = 0.02;
  for (int i = 0; i < N; i++) {
    vec2 d = normalize(dirs[i]);
    float w = freq[i];
    float ph = dot(d, p) * w + t * sqrt(9.8 * w) * 0.5;
    float a = amp[i] * (i > 2 ? fade : 1.0);
    g += d * (a * w * cos(ph));
  }
  return g;
}

void main() {
  float t = uTime;
  vec3 V = normalize(cameraPosition - vWorld);
  float dist = length(cameraPosition - vWorld);
  float fade = 1.0 - smoothstep(60.0, 400.0, dist);
  vec2 g = waveGrad(vXY, t, fade);
  g += (vec2(vnoise(vXY * 2.3 + t * 0.6), vnoise(vXY * 2.3 - t * 0.5 + 17.0)) - 0.5) * 0.18 * fade;
  mat3 M = mat3(uModelM);
  vec3 N = normalize(M * normalize(vec3(-g, 1.0)));
  vec3 R = reflect(-V, N);
  vec3 up = normalize(M * vec3(0.0, 0.0, 1.0));

  float depthT = smoothstep(2.0, 38.0, vD);
  vec3 water = mix(uShallow, uDeep, depthT);
  water = mix(water, uDeep * 0.7, smoothstep(60.0, 500.0, vD));
  float fres = 0.02 + 0.98 * pow(1.0 - max(dot(N, V), 0.0), 5.0);
  // reflected sky: bright band at the horizon, darker toward the zenith
  float rel = max(dot(R, up), 0.0);
  vec3 skyR = mix(uSkyHorizon, uSky, smoothstep(0.0, 0.45, rel));
  vec3 col = mix(water, skyR, clamp(fres * 0.95, 0.0, 1.0));

  // moon glitter path: highlights use an exaggerated normal so the path breaks into sparkles
  vec3 moonW = normalize(M * uMoonDir);
  vec2 gh = g * 1.6 + (vec2(vnoise(vXY * 5.0 + t * 1.3), vnoise(vXY * 5.0 - t * 1.1 + 5.0)) - 0.5) * 0.16;
  vec3 Nh = normalize(M * normalize(vec3(-gh, 1.0)));
  vec3 Rh = reflect(-V, Nh);
  float md = max(dot(R, moonW), 0.0);
  float mdh = max(dot(Rh, moonW), 0.0);
  float spark = step(0.55, vnoise(vXY * 6.0 + vec2(t * 1.7, -t * 1.2)));
  vec3 spec = uMoonCol * (pow(mdh, 320.0) * 4.0 * (0.2 + 0.8 * spark) + pow(mdh, 70.0) * 0.3 * (0.4 + 0.6 * spark)
                          + pow(md, 16.0) * 0.05);

  vec3 flashW = (uModelM * vec4(uFlashPos, 1.0)).xyz;
  vec3 Lf = normalize(flashW - vWorld);
  float fd = max(dot(R, Lf), 0.0);
  spec += uFlashCol * uFlash * (pow(fd, 160.0) * 3.0 + pow(fd, 10.0) * 0.3 + fres * 0.12 + 0.015);
  col += spec;

  // foam: lapping swash at the waterline plus crests rolling in
  float n1 = vnoise(vXY * vec2(1.3, 2.6) + vec2(t * 0.15, -t * 0.3));
  float n2 = vnoise(vXY * 4.1 - t * 0.4);
  float swash = 0.8 + 0.45 * sin(t * 0.55 + vXY.x * 0.11) + 0.25 * sin(t * 0.9 + vXY.x * 0.37 + 1.3);
  float edge = 1.0 - smoothstep(swash - 0.9, swash + 0.1, vD);
  float lace = smoothstep(0.3, 0.7, n1 * 0.6 + n2 * 0.4);
  float ph = vD * 0.6 + t * 1.25 + 0.7 * sin(vXY.x * 0.07);
  float crest = smoothstep(0.82, 1.0, sin(ph)) * (1.0 - smoothstep(6.0, 14.0, vD)) * smoothstep(1.2, 2.4, vD);
  float foam = clamp(edge * (0.6 + 0.4 * lace) + crest * (0.35 + 0.65 * lace), 0.0, 1.0);
  col = mix(col, uFoam, foam * 0.9);

  float alpha = mix(0.18, 0.9, smoothstep(0.0, 18.0, vD));
  alpha = max(alpha, smoothstep(28.0, 42.0, vD)); // opaque past the end of the seabed mesh
  alpha = max(alpha, clamp(dot(spec, vec3(0.3, 0.5, 0.2)) * 1.5, 0.0, 1.0)); // highlights are not see-through
  alpha = max(alpha, foam * 0.95);
  alpha = max(alpha, clamp(fres, 0.0, 1.0));
  gl_FragColor = vec4(col, alpha);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
  #include <fog_fragment>
}`;

export function buildSea(items: DecorItem[], ctx: DecorContext): DecorPart | null {
  const item = items[0];
  if (!item) return null;
  const shore = (Array.isArray(item.shore) ? item.shore : [[-100, -12], [100, -12]]) as [number, number][];
  shore.sort((a, b) => a[0] - b[0]);
  const level = typeof item.level === 'number' ? item.level : -0.04;
  const E = typeof item.extent === 'number' ? item.extent : 2400;
  const yAt = (x: number) => {
    if (x <= shore[0][0]) return shore[0][1];
    for (let i = 1; i < shore.length; i++) {
      if (x <= shore[i][0]) {
        const [x0, y0] = shore[i - 1], [x1, y1] = shore[i];
        return y0 + ((y1 - y0) * (x - x0)) / (x1 - x0);
      }
    }
    return shore[shore.length - 1][1];
  };
  // columns: fine where the shore is defined, growing outward
  const xs: number[] = [];
  const xa = shore[0][0], xb = shore[shore.length - 1][0];
  const step = ctx.lowQuality ? 3 : 1.5;
  for (let x = xa; x < xb; x += step) xs.push(x);
  xs.push(xb);
  for (let d = step * 1.4, x = xb; x < E; d *= 1.3) xs.push((x += d));
  for (let d = step * 1.4, x = xa; x > -E; d *= 1.3) xs.unshift((x -= d));
  const ds = [-3, -1.5, 0, 0.3, 0.6, 1, 1.5, 2.2, 3, 4, 5.5, 7.5, 10, 14, 19, 26, 36, 50, 70, 100, 140, 200, 280, 400, 560, 800, 1100, 1500, 2100];
  const pos = new Float32Array(xs.length * ds.length * 3);
  const dsh = new Float32Array(xs.length * ds.length);
  let v = 0;
  for (const x of xs) {
    const y0 = yAt(x);
    for (const d of ds) {
      pos.set([x, y0 - d, level], v * 3);
      dsh[v++] = d;
    }
  }
  const idx: number[] = [];
  const R = ds.length;
  for (let i = 0; i < xs.length - 1; i++) {
    for (let j = 0; j < R - 1; j++) {
      const a = i * R + j, b = (i + 1) * R + j;
      idx.push(a, a + 1, b, b, a + 1, b + 1); // counter-clockwise seen from above (+z): d grows toward -y
    }
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  geo.setAttribute('aShore', new THREE.BufferAttribute(dsh, 1));
  geo.setIndex(idx);
  geo.computeBoundingSphere();

  const col = (k: string, d: string) => new THREE.Color(typeof item[k] === 'string' ? (item[k] as string) : d);
  const moon = (Array.isArray(item.moon) ? item.moon : [-0.35, -0.9, 0.3]) as number[];
  const uniforms = THREE.UniformsUtils.merge([
    THREE.UniformsLib.fog,
    {
      uTime: { value: 0 },
      uShallow: { value: col('shallow', '#2f8c8c') },
      uDeep: { value: col('deep', '#06142a') },
      uSky: { value: col('sky', '#1a2a52') },
      uSkyHorizon: { value: col('skyHorizon', '#2a3f7a') },
      uFoam: { value: col('foam', '#c8d6ea') },
      uMoonCol: { value: col('moonColor', '#fff2d6') },
      uMoonDir: { value: new THREE.Vector3(moon[0], moon[1], moon[2]).normalize() },
      uFlashCol: { value: new THREE.Color(0, 0, 0) },
      uFlashPos: { value: new THREE.Vector3() },
      uFlash: { value: 0 },
      uModelM: { value: new THREE.Matrix4() },
    },
  ]);
  const mat = new THREE.ShaderMaterial({
    vertexShader: vert,
    fragmentShader: frag,
    uniforms,
    transparent: true,
    depthWrite: false,
    fog: true,
  });
  const mesh = new THREE.Mesh(geo, mat);
  mesh.name = 'sea';
  mesh.renderOrder = 1;
  mesh.receiveShadow = false;
  mesh.onBeforeRender = () => {
    (uniforms.uModelM.value as THREE.Matrix4).copy(mesh.matrixWorld);
  };
  const still = prefersReducedMotion();
  const speed = still ? 0 : 1;
  return {
    object: mesh,
    triangles: idx.length / 3,
    update: (t) => {
      uniforms.uTime.value = speed ? t : 40;
      uniforms.uFlash.value = fireworkFlash.strength;
      (uniforms.uFlashCol.value as THREE.Color).copy(fireworkFlash.color);
      (uniforms.uFlashPos.value as THREE.Vector3).copy(fireworkFlash.pos);
    },
    dispose: () => {
      geo.dispose();
      mat.dispose();
    },
  };
}
