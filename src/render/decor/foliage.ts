/** Geometry builders shared by trees, bushes and hedges: bark tubes and leaf cards. */
import * as THREE from 'three';
import { keepNormalsOnBackFaces } from './util';

export type V3 = THREE.Vector3;

/** Growable arrays for one non-indexed mesh (position, normal, uv, color). */
export class MeshData {
  pos: number[] = [];
  nrm: number[] = [];
  uv: number[] = [];
  col: number[] = [];

  vert(p: V3, n: V3, u: number, v: number, c: number | [number, number, number]): void {
    this.pos.push(p.x, p.y, p.z);
    this.nrm.push(n.x, n.y, n.z);
    this.uv.push(u, v);
    if (typeof c === 'number') this.col.push(c, c, c);
    else this.col.push(c[0], c[1], c[2]);
  }

  get triangles(): number {
    return this.pos.length / 9;
  }

  geometry(): THREE.BufferGeometry {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(this.pos, 3));
    g.setAttribute('normal', new THREE.Float32BufferAttribute(this.nrm, 3));
    g.setAttribute('uv', new THREE.Float32BufferAttribute(this.uv, 2));
    g.setAttribute('color', new THREE.Float32BufferAttribute(this.col, 3));
    g.computeBoundingSphere();
    g.computeBoundingBox();
    return g;
  }
}

const UP = new THREE.Vector3(0, 0, 1);

/**
 * Tapered tube through `pts` with radii `rad`. UV: u around (0..uRepeat), v = length / vScale so bark
 * keeps its real-world size. `ao` darkens towards the base.
 */
export function tube(m: MeshData, pts: V3[], rad: number[], sides: number, uRepeat: number, vScale: number, aoBase = 0.65, capTip = true): void {
  const rings: V3[][] = [];
  const normals: V3[][] = [];
  const vs: number[] = [];
  let len = 0;
  let prevSide: V3 | null = null;
  for (let i = 0; i < pts.length; i++) {
    const t = new THREE.Vector3();
    if (i === 0) t.subVectors(pts[1], pts[0]);
    else if (i === pts.length - 1) t.subVectors(pts[i], pts[i - 1]);
    else t.subVectors(pts[i + 1], pts[i - 1]);
    t.normalize();
    if (i > 0) len += pts[i].distanceTo(pts[i - 1]);
    vs.push(len / vScale);
    // parallel-transport-ish frame
    let side: V3 = prevSide ? prevSide.clone().sub(t.clone().multiplyScalar(prevSide.dot(t))) : new THREE.Vector3().crossVectors(t, Math.abs(t.z) < 0.9 ? UP : new THREE.Vector3(1, 0, 0));
    if (side.lengthSq() < 1e-8) side = new THREE.Vector3().crossVectors(t, new THREE.Vector3(1, 0, 0));
    side.normalize();
    prevSide = side;
    const up = new THREE.Vector3().crossVectors(t, side).normalize();
    const ring: V3[] = [], nr: V3[] = [];
    for (let s = 0; s <= sides; s++) {
      const a = (s / sides) * Math.PI * 2;
      const n = side.clone().multiplyScalar(Math.cos(a)).addScaledVector(up, Math.sin(a));
      ring.push(pts[i].clone().addScaledVector(n, rad[i]));
      nr.push(n);
    }
    rings.push(ring);
    normals.push(nr);
  }
  const total = Math.max(len, 1e-6);
  let acc = 0;
  const shade: number[] = [];
  for (let i = 0; i < pts.length; i++) {
    if (i > 0) acc += pts[i].distanceTo(pts[i - 1]);
    shade.push(aoBase + (1 - aoBase) * Math.min(1, acc / total + 0.2));
  }
  for (let i = 0; i < pts.length - 1; i++) {
    for (let s = 0; s < sides; s++) {
      const u0 = (s / sides) * uRepeat, u1 = ((s + 1) / sides) * uRepeat;
      const a = rings[i][s], b = rings[i][s + 1], c = rings[i + 1][s + 1], d = rings[i + 1][s];
      const na = normals[i][s], nb = normals[i][s + 1], nc = normals[i + 1][s + 1], nd = normals[i + 1][s];
      m.vert(a, na, u0, vs[i], shade[i]);
      m.vert(b, nb, u1, vs[i], shade[i]);
      m.vert(c, nc, u1, vs[i + 1], shade[i + 1]);
      m.vert(a, na, u0, vs[i], shade[i]);
      m.vert(c, nc, u1, vs[i + 1], shade[i + 1]);
      m.vert(d, nd, u0, vs[i + 1], shade[i + 1]);
    }
  }
  if (capTip && rad[rad.length - 1] > 0.004) {
    const i = pts.length - 1;
    const tip = pts[i];
    const n = new THREE.Vector3().subVectors(pts[i], pts[i - 1]).normalize();
    for (let s = 0; s < sides; s++) {
      m.vert(rings[i][s], n, 0, vs[i], shade[i]);
      m.vert(rings[i][s + 1], n, 0.1, vs[i], shade[i]);
      m.vert(tip, n, 0.05, vs[i], shade[i]);
    }
  }
}

/**
 * One leaf card: a quad centred at `c`, spanned by unit axes `ax` (u) and `ay` (v), of size w × h.
 * Normals blend the card normal with the direction from `crown` so a canopy shades like a volume.
 * `shade` is per-corner AO.
 */
export function card(
  m: MeshData,
  c: V3,
  ax: V3,
  ay: V3,
  w: number,
  h: number,
  crown: V3 | null,
  crownScale: V3,
  shade: (p: V3) => number | [number, number, number],
  uvRect: [number, number, number, number] = [0, 0, 1, 1],
  normalBlend = 0.8,
  anchorU = 0.5,
): void {
  const fn = new THREE.Vector3().crossVectors(ax, ay).normalize();
  const corners: [number, number][] = [
    [0, 0],
    [1, 0],
    [1, 1],
    [0, 1],
  ];
  const P: V3[] = [], N: V3[] = [], UV: [number, number][] = [];
  for (const [cu, cv] of corners) {
    const p = c.clone().addScaledVector(ax, (cu - anchorU) * w).addScaledVector(ay, (cv - 0.5) * h);
    let n = fn.clone();
    if (crown) {
      const r = p.clone().sub(crown).divide(crownScale);
      if (r.lengthSq() > 1e-6) {
        r.normalize();
        // keep the card's facing sign so the blend never cancels out
        if (r.dot(n) < 0) n.negate();
        n = n.multiplyScalar(1 - normalBlend).addScaledVector(r, normalBlend).normalize();
      }
    }
    P.push(p);
    N.push(n);
    UV.push([uvRect[0] + cu * (uvRect[2] - uvRect[0]), uvRect[1] + cv * (uvRect[3] - uvRect[1])]);
  }
  for (const i of [0, 1, 2, 0, 2, 3]) m.vert(P[i], N[i], UV[i][0], UV[i][1], shade(P[i]));
}

/** Random unit vector, optionally biased (dot with `bias` ≥ minDot). */
export function randomDir(rng: () => number, bias?: V3, minDot = -1): V3 {
  for (let k = 0; k < 20; k++) {
    const z = rng() * 2 - 1;
    const a = rng() * Math.PI * 2;
    const r = Math.sqrt(1 - z * z);
    const v = new THREE.Vector3(r * Math.cos(a), r * Math.sin(a), z);
    if (!bias || v.dot(bias) >= minDot) return v;
  }
  return bias ? bias.clone() : new THREE.Vector3(0, 0, 1);
}

/** Two perpendicular unit axes for a card facing `n`, rolled by `roll`. */
export function cardAxes(n: V3, roll: number): [V3, V3] {
  const ref = Math.abs(n.z) < 0.95 ? UP : new THREE.Vector3(1, 0, 0);
  const a = new THREE.Vector3().crossVectors(ref, n).normalize();
  const b = new THREE.Vector3().crossVectors(n, a).normalize();
  const ax = a.clone().multiplyScalar(Math.cos(roll)).addScaledVector(b, Math.sin(roll));
  const ay = b.clone().multiplyScalar(Math.cos(roll)).addScaledVector(a, -Math.sin(roll));
  return [ax, ay];
}

export function leafMaterial(map: THREE.Texture, key: string, alphaTest = 0.42): THREE.MeshLambertMaterial {
  // Lambert: matte foliage (PBR leaves pick up a grey sky sheen and look plastic)
  const mat = new THREE.MeshLambertMaterial({
    map,
    alphaTest,
    side: THREE.DoubleSide,
    vertexColors: true,
  });
  mat.onBeforeCompile = (shader) => {
    keepNormalsOnBackFaces(shader);
    // Keep coverage at distance: mip levels average alpha down, so boost alpha with the LOD
    // (otherwise canopies thin out and go see-through a few metres away).
    shader.fragmentShader = shader.fragmentShader.replace(
      '#include <alphatest_fragment>',
      `#ifdef USE_MAP
        vec2 lodUv = vMapUv * vec2(textureSize(map, 0));
        vec2 ldx = dFdx(lodUv), ldy = dFdy(lodUv);
        float leafLod = max(0.0, 0.5 * log2(max(dot(ldx, ldx), dot(ldy, ldy))));
        diffuseColor.a *= 1.0 + leafLod * 0.35;
      #endif
      #include <alphatest_fragment>`,
    );
    // cheap translucency: light coming through the canopy edge
    shader.fragmentShader = shader.fragmentShader.replace(
      '#include <emissivemap_fragment>',
      '#include <emissivemap_fragment>\n totalEmissiveRadiance += diffuseColor.rgb * 0.06;',
    );
  };
  mat.customProgramCacheKey = () => `decor-leaf-${key}`;
  return mat;
}

export function barkMaterial(map: THREE.Texture): THREE.MeshStandardMaterial {
  return new THREE.MeshStandardMaterial({ map, vertexColors: true, roughness: 0.95, metalness: 0 });
}

/** Instance transforms: translate, yaw, scale (non-uniform allowed). */
export function instanceMatrix(x: number, y: number, z: number, yaw: number, sx: number, sy = sx, sz = sx): THREE.Matrix4 {
  const m = new THREE.Matrix4().makeRotationZ(yaw);
  m.scale(new THREE.Vector3(sx, sy, sz));
  m.setPosition(x, y, z);
  return m;
}
