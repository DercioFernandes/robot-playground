/**
 * Material presets. Scene MJCF materials are matched by name prefix (see
 * docs/SCENE_CONTRACT.md): "wood_floor_living" gets the oak plank texture set, etc.
 *
 * Textures are CC0 PBR sets (Poly Haven / ambientCG, see
 * tools/model-prep/attribution/textures.md) under public/sim/textures/<set>/.
 * Albedos are near-neutral and bright: the MJCF rgba tints them.
 *
 * UVs are in metres (SceneRenderer generates world-scale UVs for every primitive),
 * so a set's `scale` (metres per texture tile) gives real-world tiling on any face.
 * Sets load lazily: a scene only fetches the sets its materials use.
 */
import * as THREE from 'three';
import { baseUrl } from '../sim/mujoco';

export interface ScenePalette {
  /** Accent used for robot highlights and UI-visible markers. */
  accent: number;
}

/* ------------------------------------------------------------------ texture sets */

interface SetDef {
  /** Folder under public/sim/textures. */
  dir: string;
  /** Metres covered by one texture tile. */
  scale: number;
  /** Multiplies the roughness map. */
  rough: number;
  normal?: number;
  /** Blend two texture scales + macro noise to hide tiling (large outdoor surfaces). */
  antiTile?: boolean;
  /** Polish (0..1): lowers roughness for glossy surfaces. */
  clearcoat?: number;
  /** Metalness (default 0). */
  metal?: number;
  /** Self-illumination (0..1) from the tinted albedo: backlit paper (shoji). */
  glow?: number;
}

const SETS: Record<string, SetDef> = {
  wood_floor: { dir: 'wood_floor', scale: 0.85, rough: 0.85, normal: 0.6, clearcoat: 0.25 },
  wood_dark: { dir: 'wood_dark', scale: 1.0, rough: 0.8, normal: 0.5 },
  tile_floor: { dir: 'tile_floor', scale: 2.0, rough: 0.75, normal: 0.8 },
  tile_wall: { dir: 'tile_wall', scale: 1.0, rough: 0.4, normal: 0.8, clearcoat: 0.4 },
  carpet: { dir: 'carpet', scale: 0.8, rough: 1.0, normal: 1.0 },
  wall_paint: { dir: 'wall_paint', scale: 2.5, rough: 1.0, normal: 0.35 },
  wall_brick: { dir: 'wall_brick', scale: 1.1, rough: 1.0, normal: 1.0 },
  facade: { dir: 'facade', scale: 2.0, rough: 1.0, normal: 0.6 },
  cabinet: { dir: 'cabinet', scale: 1.0, rough: 0.6, normal: 0.3, clearcoat: 0.2 },
  marble: { dir: 'marble', scale: 1.5, rough: 0.35, normal: 0.3, clearcoat: 0.6 },
  fabric: { dir: 'fabric', scale: 0.4, rough: 1.0, normal: 1.0 },
  concrete: { dir: 'concrete', scale: 2.5, rough: 1.0, normal: 0.7, antiTile: true },
  paving: { dir: 'paving', scale: 1.5, rough: 1.0, normal: 1.0 },
  gravel: { dir: 'gravel', scale: 1.5, rough: 1.0, normal: 1.0, antiTile: true },
  asphalt: { dir: 'asphalt', scale: 3.0, rough: 1.0, normal: 0.8, antiTile: true },
  deck_wood: { dir: 'deck_wood', scale: 1.0, rough: 1.0, normal: 0.8 },
  dirt: { dir: 'dirt', scale: 2.0, rough: 1.0, normal: 1.0, antiTile: true },
  grass: { dir: 'grass', scale: 2.0, rough: 1.0, normal: 0.8, antiTile: true },
  stone: { dir: 'stone', scale: 2.0, rough: 1.0, normal: 1.0, antiTile: true },
  bark: { dir: 'bark', scale: 1.0, rough: 1.0, normal: 1.0 },
  leaves: { dir: 'leaves', scale: 1.2, rough: 1.0, normal: 1.2, antiTile: true },
  hedge: { dir: 'leaves', scale: 0.8, rough: 1.0, normal: 1.4 },
  roof_tiles: { dir: 'roof_tiles', scale: 2.0, rough: 1.0, normal: 1.0 },
  // scenes-v2 (scales are the source scans' real-world sizes)
  tatami: { dir: 'tatami', scale: 1.8, rough: 1.0, normal: 0.8 },
  shoji_paper: { dir: 'shoji_paper', scale: 0.6, rough: 1.0, normal: 0.4, glow: 0.35 },
  light_oak: { dir: 'light_oak', scale: 1.7, rough: 0.8, normal: 0.5, clearcoat: 0.3 },
  painted_metal: { dir: 'painted_metal', scale: 2.5, rough: 0.7, normal: 0.4, clearcoat: 0.3, metal: 0.25 },
  brushed_metal: { dir: 'brushed_metal', scale: 1.0, rough: 0.55, normal: 0.25, metal: 0.9 },
  epoxy_floor: { dir: 'epoxy_floor', scale: 2.0, rough: 0.5, normal: 0.15, clearcoat: 0.6, antiTile: true },
  vinyl_floor: { dir: 'vinyl_floor', scale: 1.2, rough: 1.0, normal: 0.6 },
  stone_paving: { dir: 'stone_paving', scale: 2.0, rough: 1.0, normal: 0.9 },
  hotel_carpet: { dir: 'hotel_carpet', scale: 1.6, rough: 1.0, normal: 0.8 },
  leather: { dir: 'leather', scale: 0.3, rough: 0.7, normal: 0.6, clearcoat: 0.2 },
  terrazzo: { dir: 'terrazzo', scale: 2.0, rough: 0.5, normal: 0.3, clearcoat: 0.5 },
  polished_stone: { dir: 'polished_stone', scale: 1.5, rough: 0.4, normal: 0.3, clearcoat: 0.6 },
};

/** Name prefix -> set. Order matters: more specific prefixes first. */
const PREFIXES: [string, keyof typeof SETS][] = [
  // scenes-v2 sets (none of these names start with an older prefix)
  ['light_oak', 'light_oak'],
  ['oak', 'light_oak'],
  ['tatami', 'tatami'],
  ['shoji', 'shoji_paper'],
  ['painted_metal', 'painted_metal'],
  ['brushed_metal', 'brushed_metal'],
  ['stainless', 'brushed_metal'],
  ['epoxy', 'epoxy_floor'],
  ['vinyl', 'vinyl_floor'],
  ['hotel_carpet', 'hotel_carpet'],
  ['leather', 'leather'],
  ['terrazzo', 'terrazzo'],
  ['polished_stone', 'polished_stone'],
  ['granite', 'polished_stone'],
  ['wood_floor', 'wood_floor'],
  ['wood_dark', 'wood_dark'],
  ['deck_wood', 'deck_wood'],
  ['deck', 'deck_wood'],
  ['wood', 'wood_floor'],
  ['tile_floor', 'tile_floor'],
  ['tile_wall', 'tile_wall'],
  ['tile', 'tile_floor'],
  ['carpet', 'carpet'],
  ['rug', 'carpet'],
  ['wall_brick', 'wall_brick'],
  ['brick', 'wall_brick'],
  ['wall_paint', 'wall_paint'],
  ['wall', 'wall_paint'],
  ['plaster', 'wall_paint'],
  ['facade', 'facade'],
  ['cabinet', 'cabinet'],
  ['marble', 'marble'],
  ['stone_counter', 'marble'],
  ['counter', 'marble'],
  ['fabric', 'fabric'],
  ['concrete', 'concrete'],
  ['paving', 'paving'],
  ['pavers', 'paving'],
  ['path', 'paving'],
  ['stone_path', 'paving'],
  ['stone_paving', 'paving'],
  ['gravel', 'gravel'],
  ['asphalt', 'asphalt'],
  ['dirt', 'dirt'],
  ['soil', 'dirt'],
  ['mulch', 'dirt'],
  ['grass', 'grass'],
  ['lawn', 'grass'],
  ['stone', 'stone'],
  ['rock', 'stone'],
  ['bark', 'bark'],
  ['trunk', 'bark'],
  ['leaves', 'leaves'],
  ['leaf', 'leaves'],
  ['foliage', 'leaves'],
  ['canopy', 'leaves'],
  ['hedge', 'hedge'],
  ['roof', 'roof_tiles'],
];

export function setForName(name: string): keyof typeof SETS | null {
  const n = name.toLowerCase();
  // "stone_path" / "stone_paving" must beat "stone"
  if (n.startsWith('stone_paving')) return 'stone_paving';
  if (n.startsWith('stone_path')) return 'paving';
  for (const [p, s] of PREFIXES) if (n.startsWith(p)) return s;
  return null;
}

interface LoadedSet {
  map: THREE.Texture;
  normalMap: THREE.Texture;
  roughnessMap: THREE.Texture;
}

const loader = new THREE.TextureLoader();
const baseTex = new Map<string, THREE.Texture>();
const setCache = new Map<string, LoadedSet>();

function loadTex(path: string, srgb: boolean): THREE.Texture {
  let t = baseTex.get(path);
  if (!t) {
    t = loader.load(baseUrl(path));
    t.wrapS = t.wrapT = THREE.RepeatWrapping;
    t.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
    t.anisotropy = 8;
    baseTex.set(path, t);
  }
  return t;
}

/** One texture triple per (folder, scale); clones share the GPU image. */
function texSet(def: SetDef): LoadedSet {
  const key = `${def.dir}:${def.scale}`;
  let s = setCache.get(key);
  if (!s) {
    const rep = 1 / def.scale;
    const mk = (file: string, srgb: boolean) => {
      const base = loadTex(`sim/textures/${def.dir}/${file}.jpg`, srgb);
      let t = base;
      if (base.userData.rpRepeat !== undefined && base.userData.rpRepeat !== rep) t = base.clone();
      else base.userData.rpRepeat = rep;
      t.repeat.set(rep, rep);
      return t;
    };
    s = { map: mk('albedo', true), normalMap: mk('normal', false), roughnessMap: mk('rough', false) };
    setCache.set(key, s);
  }
  return s;
}

/* ------------------------------------------------------------- shader patches */

const NOISE_GLSL = /* glsl */ `
float rp_hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float rp_vnoise(vec2 p) {
  vec2 i = floor(p), f = fract(p);
  vec2 u = f * f * (3.0 - 2.0 * f);
  return mix(mix(rp_hash(i), rp_hash(i + vec2(1.0, 0.0)), u.x), mix(rp_hash(i + vec2(0.0, 1.0)), rp_hash(i + vec2(1.0, 1.0)), u.x), u.y);
}
`;

/** Sample the albedo at two rotated scales, blend by low-frequency noise and add macro brightness variation. */
const ANTI_TILE_MAP = /* glsl */ `
#ifdef USE_MAP
  vec4 rpA = texture2D( map, vMapUv );
  vec2 rpUvB = mat2( 0.8, -0.6, 0.6, 0.8 ) * vMapUv * 0.43 + vec2( 0.31, 0.77 );
  vec4 rpB = texture2D( map, rpUvB );
  float rpN = rp_vnoise( vMapUv * 0.21 ) * 0.65 + rp_vnoise( vMapUv * 0.67 + 7.3 ) * 0.35;
  vec4 sampledDiffuseColor = mix( rpA, rpB, smoothstep( 0.3, 0.7, rpN ) );
  sampledDiffuseColor.rgb *= mix( 0.72, 1.18, rp_vnoise( vMapUv * 0.06 + 3.1 ) ) * mix( vec3( 1.0 ), vec3( 1.06, 1.0, 0.86 ), rp_vnoise( vMapUv * 0.13 + 9.7 ) );
  diffuseColor *= sampledDiffuseColor;
#endif
`;

function patchAntiTile(m: THREE.MeshStandardMaterial): void {
  m.onBeforeCompile = (sh) => {
    sh.fragmentShader = sh.fragmentShader
      .replace('#include <common>', `#include <common>\n${NOISE_GLSL}`)
      .replace('#include <map_fragment>', ANTI_TILE_MAP);
  };
  m.customProgramCacheKey = () => 'rp-antitile';
}

/**
 * Heightfield terrain: grass albedo (anti-tiled) tinted by vertex colour, blended into
 * a dirt texture by a per-vertex `dirt` attribute (slopes, worn patches).
 */
function terrainMaterial(): THREE.MeshStandardMaterial {
  const g = texSet(SETS.grass);
  const dirtMap = loadTex(`sim/textures/${SETS.dirt.dir}/albedo.jpg`, true);
  const m = new THREE.MeshStandardMaterial({
    map: g.map,
    normalMap: g.normalMap,
    normalScale: new THREE.Vector2(0.8, 0.8),
    roughnessMap: g.roughnessMap,
    roughness: 1,
    metalness: 0,
    vertexColors: true,
  });
  m.onBeforeCompile = (sh) => {
    sh.uniforms.dirtMap = { value: dirtMap };
    sh.uniforms.dirtScale = { value: SETS.grass.scale / 2.5 };
    sh.vertexShader = sh.vertexShader
      .replace('#include <common>', '#include <common>\nattribute float dirt;\nvarying float vDirt;')
      .replace('#include <begin_vertex>', '#include <begin_vertex>\nvDirt = dirt;');
    sh.fragmentShader = sh.fragmentShader
      .replace('#include <common>', `#include <common>\n${NOISE_GLSL}\nuniform sampler2D dirtMap;\nuniform float dirtScale;\nvarying float vDirt;`)
      .replace('#include <map_fragment>', ANTI_TILE_MAP)
      .replace(
        '#include <color_fragment>',
        /* glsl */ `
#if defined( USE_COLOR )
  vec3 rpDirt = texture2D( dirtMap, vMapUv * dirtScale ).rgb * vec3( 0.62, 0.5, 0.38 );
  // break the dirt edge up with noise so patches look organic
  float rpEdge = vDirt + ( rp_vnoise( vMapUv * 1.7 ) - 0.5 ) * 0.45;
  diffuseColor.rgb = mix( diffuseColor.rgb * vColor.rgb, rpDirt, smoothstep( 0.35, 0.75, rpEdge ) );
#endif`,
      );
  };
  m.customProgramCacheKey = () => 'rp-terrain';
  return m;
}

/* ------------------------------------------------------------------- grid (flat) */

let gridTex: THREE.CanvasTexture | null = null;
function grid(): THREE.CanvasTexture {
  if (gridTex) return gridTex;
  const c = document.createElement('canvas');
  c.width = c.height = 512;
  const g = c.getContext('2d')!;
  const s = 512;
  g.fillStyle = '#1b1f27';
  g.fillRect(0, 0, s, s);
  g.strokeStyle = 'rgba(148,163,184,0.18)';
  g.lineWidth = 2;
  for (let i = 0; i <= 8; i++) {
    const p = (i * s) / 8;
    g.beginPath(); g.moveTo(p, 0); g.lineTo(p, s); g.stroke();
    g.beginPath(); g.moveTo(0, p); g.lineTo(s, p); g.stroke();
  }
  g.strokeStyle = 'rgba(94,234,212,0.35)';
  g.lineWidth = 3;
  g.strokeRect(0, 0, s, s);
  gridTex = new THREE.CanvasTexture(c);
  gridTex.wrapS = gridTex.wrapT = THREE.RepeatWrapping;
  gridTex.repeat.set(1 / 8, 1 / 8); // UVs are metres: one minor line per metre
  gridTex.colorSpace = THREE.SRGBColorSpace;
  gridTex.anisotropy = 8;
  return gridTex;
}

/* --------------------------------------------------------------------- lookup */

export interface MaterialQuery {
  color: number[];
  matName: string;
  geomName: string;
  isRobot: boolean;
  type: number;
  palette: ScenePalette;
  size: number[];
}

const matCache = new Map<string, THREE.Material>();

function cached(key: string, make: () => THREE.Material): THREE.Material {
  let m = matCache.get(key);
  if (!m) {
    m = make();
    matCache.set(key, m);
  }
  return m;
}

function textured(setName: keyof typeof SETS, color: THREE.Color, opacity: number): THREE.Material {
  const def = SETS[setName];
  return cached(`tex:${setName}:${color.getHexString()}:${opacity}`, () => {
    const t = texSet(def);
    const params: THREE.MeshStandardMaterialParameters = {
      map: t.map,
      normalMap: t.normalMap,
      normalScale: new THREE.Vector2(def.normal ?? 1, def.normal ?? 1),
      roughnessMap: t.roughnessMap,
      roughness: def.rough,
      metalness: def.metal ?? 0,
      color,
      transparent: opacity < 1,
      opacity,
    };
    // Polished sets get a lower roughness instead of a (costly) clear-coat layer.
    if (def.clearcoat) params.roughness = def.rough * (1 - def.clearcoat * 0.5);
    if (def.glow) {
      params.emissive = color.clone().multiplyScalar(def.glow);
      params.emissiveMap = t.map;
    }
    const m = new THREE.MeshStandardMaterial(params);
    if (def.antiTile) patchAntiTile(m);
    return m;
  });
}

/** True if the material name maps to an outdoor-only surface (used to decide on a sky). */
export function isOutdoorMaterial(name: string): boolean {
  const s = setForName(name);
  return s === 'grass' || s === 'dirt' || s === 'gravel' || s === 'asphalt' || s === 'paving' || s === 'stone_paving' || s === 'leaves' || s === 'hedge';
}

/** Glass, light panels and mirrors don't cast shadows (windows must let the sun in). */
export function castsShadow(matName: string): boolean {
  const n = matName.toLowerCase();
  return !(n.startsWith('glass') || n.startsWith('mirror') || isLightName(n));
}

/** `light_*` = emissive panel, except the `light_oak` wood set. */
function isLightName(n: string): boolean {
  return n.startsWith('light_') && !n.startsWith('light_oak');
}

export function materialFor(q: MaterialQuery): THREE.Material {
  const c = new THREE.Color().setRGB(q.color[0], q.color[1], q.color[2], THREE.SRGBColorSpace);
  const transparent = q.color[3] < 1;
  const n = q.matName.toLowerCase();

  if (q.isRobot) {
    // Keep the model's own colors; dark parts read as rubber/plastic, light parts as painted metal.
    const lum = 0.2126 * c.r + 0.7152 * c.g + 0.0722 * c.b;
    const dark = lum < 0.12;
    return cached(`robot:${c.getHexString()}`, () =>
      new THREE.MeshStandardMaterial({
        color: dark ? new THREE.Color(0x15181d) : c.clone().lerp(new THREE.Color(0xe2e6ec), 0.25),
        roughness: dark ? 0.6 : 0.35,
        metalness: dark ? 0.15 : 0.45,
      }),
    );
  }
  if (n.startsWith('collider')) {
    return cached('collider', () => new THREE.MeshBasicMaterial({ visible: false, transparent: true, opacity: 0 }));
  }
  if (q.type === 1) {
    // heightfield: vertex colours + dirt mask from SceneRenderer.hfieldGeometry
    return cached('hfield', terrainMaterial);
  }
  if (n.startsWith('grid') || (q.type === 0 && !n)) {
    return cached('grid', () => new THREE.MeshStandardMaterial({ map: grid(), roughness: 0.9, metalness: 0 }));
  }
  if (n.startsWith('glass')) {
    // Alpha-blended, glossy (env-map reflections, stronger at grazing angles). No
    // transmission pass: that re-renders the scene every frame. rgba alpha = opacity
    // (alpha 1 is taken as "unspecified" -> 0.3). glass_frosted_*: matte, more opaque.
    const frosted = n.startsWith('glass_frosted');
    const a = q.color[3] >= 0.999 ? 0.3 : q.color[3];
    const opacity = frosted ? Math.max(a, 0.55) : Math.min(Math.max(a, 0.08), 0.95);
    return cached(`glass:${c.getHexString()}:${opacity}:${frosted}`, () =>
      new THREE.MeshPhysicalMaterial({
        color: c,
        roughness: frosted ? 0.45 : 0.03,
        metalness: 0,
        ior: 1.5,
        specularIntensity: 1,
        envMapIntensity: 1.4,
        transparent: true,
        opacity,
        depthWrite: false,
        side: THREE.DoubleSide,
      }),
    );
  }
  if (n.startsWith('mirror')) {
    // Cheap mirror: chrome that reflects the environment map (not the live scene).
    return cached(`mirror:${c.getHexString()}`, () => new THREE.MeshStandardMaterial({ color: c, roughness: 0.03, metalness: 1, envMapIntensity: 1.2 }));
  }
  if (isLightName(n)) {
    // Light panels, lit signs and windows: glow in the rgba colour (rgba brightness = strength).
    return cached(`light:${c.getHexString()}`, () =>
      new THREE.MeshStandardMaterial({ color: c, emissive: c, emissiveIntensity: 2.2, roughness: 0.7, metalness: 0 }),
    );
  }
  if (n.startsWith('metal')) {
    return cached(`metal:${c.getHexString()}`, () => new THREE.MeshStandardMaterial({ color: c, roughness: 0.35, metalness: 0.8 }));
  }
  if (n.startsWith('glow')) {
    return cached(`glow:${c.getHexString()}`, () => new THREE.MeshStandardMaterial({ color: c, emissive: c, emissiveIntensity: 1.2 }));
  }
  if (n.startsWith('water')) {
    return cached(`water:${c.getHexString()}`, () => {
      const nm = texSet({ dir: 'stone', scale: 3, rough: 1 }).normalMap;
      return new THREE.MeshPhysicalMaterial({
        color: c,
        roughness: 0.04,
        metalness: 0,
        normalMap: nm,
        normalScale: new THREE.Vector2(0.15, 0.15),
        transparent: true,
        opacity: Math.min(q.color[3], 0.85),
        clearcoat: 1,
        clearcoatRoughness: 0.05,
      });
    });
  }
  const set = setForName(n);
  if (set) return textured(set, c, q.color[3]);
  return cached(`plain:${c.getHexString()}:${q.color[3]}`, () =>
    new THREE.MeshStandardMaterial({ color: c, roughness: 0.75, metalness: 0.05, transparent, opacity: q.color[3] }),
  );
}
