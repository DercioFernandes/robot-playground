/**
 * three.js view of a compiled MuJoCo model.
 *
 * Geometry is built from the compiled model (mesh_vert/mesh_face, hfield_data,
 * primitive sizes) so what you see is what MuJoCo simulates. A root group rotated
 * -90 deg about X maps MuJoCo's z-up frame onto three's y-up frame; everything
 * under it is positioned in MuJoCo coordinates.
 */
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { FreeCamera } from './FreeCamera';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { HDRLoader } from 'three/examples/jsm/loaders/HDRLoader.js';
import type { MjData, MjModel, Mujoco, ScenePropConfig } from '../sim/mujoco';
import { baseUrl } from '../sim/mujoco';
import { buildDecor, type DecorHandle, type DecorItem } from './decor';
import { RectAreaLightUniformsLib } from 'three/examples/jsm/lights/RectAreaLightUniformsLib.js';
import { castsShadow, isOutdoorMaterial, materialFor, type ScenePalette } from './materials';

/** scene.json `lights[]` entry (MuJoCo world frame, z up, metres). See docs/SCENE_CONTRACT.md. */
export interface SceneLight {
  type: 'point' | 'spot' | 'rect';
  pos: [number, number, number];
  /** Spot/rect aim point (default: straight down). */
  target?: [number, number, number];
  /** "#rrggbb" or [r, g, b] in 0..1 (default warm white). */
  color?: string | [number, number, number];
  /** three.js physical units: candela for point/spot, nits for rect. */
  intensity: number;
  /** Point/spot cut-off range in metres (0 = unlimited). */
  distance?: number;
  /** Spot cone half-angle in degrees (default 45) and edge softness 0..1 (default 0.5). */
  angle?: number;
  penumbra?: number;
  /** Rect panel width and height in metres (default 0.6 x 0.6). */
  size?: [number, number];
  /** Point/spot only; at most MAX_SHADOW_LIGHTS honoured, and only with shadows on. */
  castShadow?: boolean;
}

/** scene.json lighting fields. */
export interface SceneLighting {
  lights?: SceneLight[];
  /** Tone-mapping exposure (default 0.95). */
  exposure?: number;
  /** false: no sun (interiors lit by `lights`); or a sun override. */
  sun?: boolean | { intensity?: number; color?: string };
  /** Force the HDRI sky background on (city view through windows) or off (indoor scene with outdoor materials). */
  sky?: boolean;
  /** Multiplies the hemisphere fill and environment-map lighting (default 1). */
  ambient?: number;
  /** Hemisphere fill colours [sky, ground] (default warm ["#fff4e6", "#6b5a45"]); e.g. cool blue for night scenes. */
  ambientColor?: [string, string];
  /** Indoor scenes: fog override (default: background colour, 25-90 m), or false for none. */
  fog?: false | { color?: string; near?: number; far?: number };
  /**
   * Indoor scenes: a world-locked gradient sky instead of the flat background colour.
   * Stops are [elevation in degrees (-90..90), CSS colour], e.g. a night sky over a city glow.
   */
  skyGradient?: [number, string][];
  /** Camera far plane in metres for big city views (default 400; robot eye 300). */
  viewDistance?: number;
}

const MAX_LIGHTS = 16;
const MAX_LIGHTS_LOW = 8;
const MAX_SHADOW_LIGHTS = 2;

function lightColor(c: SceneLight['color']): THREE.Color {
  if (Array.isArray(c)) return new THREE.Color().setRGB(c[0], c[1], c[2], THREE.SRGBColorSpace);
  return new THREE.Color(c ?? '#fff1e0');
}

export type CameraMode = 'orbit' | 'follow' | 'free' | 'map' | 'eye';

export interface RenderQuality {
  pixelRatio: number;
  shadows: boolean;
  antialias: boolean;
}

const GEOM = { PLANE: 0, HFIELD: 1, SPHERE: 2, CAPSULE: 3, ELLIPSOID: 4, CYLINDER: 5, BOX: 6, MESH: 7 };

/** MuJoCo world point -> three world point. */
export const mjToThree = (x: number, y: number, z: number) => new THREE.Vector3(x, z, -y);
export const threeToMj = (v: THREE.Vector3): [number, number, number] => [v.x, -v.z, v.y];

export interface DragState {
  body: number;
  /** Anchor in body-local coordinates (MuJoCo frame). */
  localAnchor: [number, number, number];
  /** Target in world coordinates (MuJoCo frame). */
  target: [number, number, number];
}

export class SceneRenderer {
  readonly renderer: THREE.WebGLRenderer;
  readonly scene = new THREE.Scene();
  readonly root = new THREE.Group();
  readonly perspective: THREE.PerspectiveCamera;
  readonly ortho: THREE.OrthographicCamera;
  /** Onboard robot camera ("eye" mode), posed each frame by SimRuntime.setEyePose. */
  readonly eye = new THREE.PerspectiveCamera(58, 1, 0.03, 300);
  readonly controls: OrbitControls;
  /** Free-fly camera ("free" mode): moves anywhere, not tied to the robot. */
  readonly free: FreeCamera;
  private lastRender = 0;
  private geoms: { mesh: THREE.Object3D; id: number }[] = [];
  private dynamicGeoms: { mesh: THREE.Object3D; id: number }[] = [];
  private robotMeshes: THREE.Object3D[] = [];
  /** Walls that fade out when they stand between the camera and the robot. */
  private occluders: THREE.Mesh[] = [];
  private faded = new Set<THREE.Mesh>();
  private fadeMats = new Map<THREE.Material, THREE.Material>();
  private sun: THREE.DirectionalLight;
  private hemi: THREE.HemisphereLight;
  private pmrem: THREE.PMREMGenerator;
  private roomEnv: THREE.Texture;
  /** Poly Haven HDRI: PMREM for lighting, raw equirect for the sky background. */
  private skyEnv: THREE.Texture | null = null;
  private skyTex: THREE.Texture | null = null;
  private outdoor = false;
  private bgColor = 0x0d1117;
  private mode: CameraMode = 'follow';
  private lastFocus = new THREE.Vector3();
  private dragLine: THREE.Line;
  private dragDot: THREE.Mesh;
  private resizeObs: ResizeObserver;
  private raycaster = new THREE.Raycaster();
  private mapExtent = 12;
  /** Map view tracks the robot (large scenes) or stays centred on the world origin (scenes that fit). */
  private mapFollow = true;
  private props = new THREE.Group();
  private decor: DecorHandle | null = null;
  private decorToken = 0;
  private readonly startTime = performance.now();
  private propToken = 0;
  /** scene.json lighting (lights, exposure, sun, sky, ambient). */
  private lighting: SceneLighting = {};
  private sceneLights: THREE.Object3D[] = [];
  private shadowsOn: boolean;
  private static rectLibReady = false;
  overlay: THREE.Group = new THREE.Group();

  constructor(
    private readonly container: HTMLElement,
    quality: RenderQuality,
  ) {
    this.shadowsOn = quality.shadows;
    this.renderer = new THREE.WebGLRenderer({ antialias: quality.antialias, powerPreference: 'high-performance' });
    this.renderer.setPixelRatio(quality.pixelRatio);
    this.renderer.shadowMap.enabled = quality.shadows;
    this.renderer.shadowMap.type = THREE.PCFShadowMap;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 0.95;
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    container.appendChild(this.renderer.domElement);
    this.renderer.domElement.style.touchAction = 'none';
    this.renderer.domElement.setAttribute('aria-label', 'Robot simulation view');
    this.renderer.domElement.setAttribute('role', 'img');

    this.root.rotation.x = -Math.PI / 2;
    this.scene.add(this.root);
    this.root.add(this.props);
    this.scene.add(this.overlay);

    // Image-based lighting: RoomEnvironment until the HDRI sky arrives (~1.4 MB, cached).
    this.pmrem = new THREE.PMREMGenerator(this.renderer);
    this.roomEnv = this.pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    this.scene.environment = this.roomEnv;
    this.scene.environmentIntensity = 0.45;
    new HDRLoader().load(
      baseUrl('sim/env/sky_1k.hdr'),
      (tex) => {
        tex.mapping = THREE.EquirectangularReflectionMapping;
        this.skyTex = tex;
        this.skyEnv = this.pmrem.fromEquirectangular(tex).texture;
        this.applySky();
      },
      undefined,
      () => {
        /* keep RoomEnvironment if the HDRI fails to load */
      },
    );

    this.perspective = new THREE.PerspectiveCamera(45, 1, 0.05, 400);
    this.perspective.position.set(3, 2, 3);
    this.ortho = new THREE.OrthographicCamera(-10, 10, 10, -10, 0.1, 200);
    this.ortho.up.set(0, 0, -1);
    this.controls = new OrbitControls(this.perspective, this.renderer.domElement);
    this.controls.enableDamping = !matchMedia('(prefers-reduced-motion: reduce)').matches;
    this.controls.dampingFactor = 0.08;
    this.controls.maxPolarAngle = Math.PI * 0.495;
    this.controls.minDistance = 0.8;
    this.controls.maxDistance = 30;
    this.free = new FreeCamera(this.perspective, this.renderer.domElement);

    this.hemi = new THREE.HemisphereLight(0xfff4e6, 0x6b5a45, 0.35);
    this.scene.add(this.hemi);
    this.sun = new THREE.DirectionalLight(0xfff0d8, 2.6);
    this.sun.castShadow = quality.shadows;
    this.sun.shadow.mapSize.set(2048, 2048);
    const s = this.sun.shadow.camera;
    s.left = -9; s.right = 9; s.top = 9; s.bottom = -9; s.near = 0.5; s.far = 45;
    this.sun.shadow.bias = -0.0004;
    this.sun.shadow.normalBias = 0.02;
    this.sun.shadow.radius = 2.5;
    this.scene.add(this.sun, this.sun.target);

    const lineGeo = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]);
    this.dragLine = new THREE.Line(lineGeo, new THREE.LineBasicMaterial({ color: 0x5eead4, depthTest: false, transparent: true }));
    this.dragLine.renderOrder = 10;
    this.dragDot = new THREE.Mesh(
      new THREE.SphereGeometry(0.035, 16, 12),
      new THREE.MeshBasicMaterial({ color: 0x5eead4, depthTest: false, transparent: true }),
    );
    this.dragDot.renderOrder = 10;
    this.dragLine.visible = this.dragDot.visible = false;
    this.scene.add(this.dragLine, this.dragDot);

    this.resizeObs = new ResizeObserver(() => this.resize());
    this.resizeObs.observe(container);
    this.resize();
  }

  setQuality(q: RenderQuality): void {
    this.renderer.setPixelRatio(q.pixelRatio);
    this.renderer.shadowMap.enabled = q.shadows;
    this.shadowsOn = q.shadows;
    this.sun.castShadow = q.shadows && this.lighting.sun !== false;
    for (const l of this.sceneLights) if ((l as THREE.Light).userData.wantsShadow) l.castShadow = q.shadows;
    this.resize();
  }

  /**
   * Apply scene.json lighting: extra point / spot / rect lights, exposure, sun and sky
   * overrides. Call after build() on every scene load (an empty object resets).
   */
  setLighting(cfg: SceneLighting, lowQuality = false): void {
    for (const l of this.sceneLights) {
      this.scene.remove(l);
      (l as THREE.Light).dispose?.();
    }
    this.sceneLights = [];
    this.lighting = cfg ?? {};
    this.renderer.toneMappingExposure = this.lighting.exposure ?? 0.95;
    const max = lowQuality ? MAX_LIGHTS_LOW : MAX_LIGHTS;
    const specs = (this.lighting.lights ?? []).slice(0, max);
    if ((this.lighting.lights?.length ?? 0) > max) console.warn(`scene lights: ${this.lighting.lights!.length} given, only the first ${max} are used`);
    let shadowBudget = MAX_SHADOW_LIGHTS;
    for (const s of specs) {
      const color = lightColor(s.color);
      const pos = mjToThree(s.pos[0], s.pos[1], s.pos[2]);
      const tgt = s.target ? mjToThree(s.target[0], s.target[1], s.target[2]) : mjToThree(s.pos[0], s.pos[1], s.pos[2] - 1);
      let light: THREE.Light;
      if (s.type === 'rect') {
        if (!SceneRenderer.rectLibReady) {
          RectAreaLightUniformsLib.init();
          SceneRenderer.rectLibReady = true;
        }
        const [w, h] = s.size ?? [0.6, 0.6];
        const r = new THREE.RectAreaLight(color, s.intensity, w, h);
        r.position.copy(pos);
        r.lookAt(tgt);
        light = r;
      } else if (s.type === 'spot') {
        const sp = new THREE.SpotLight(color, s.intensity, s.distance ?? 0, ((s.angle ?? 45) * Math.PI) / 180, s.penumbra ?? 0.5, 2);
        sp.position.copy(pos);
        sp.target.position.copy(tgt);
        this.scene.add(sp.target);
        this.sceneLights.push(sp.target);
        light = sp;
      } else {
        const p = new THREE.PointLight(color, s.intensity, s.distance ?? 0, 2);
        p.position.copy(pos);
        light = p;
      }
      if (s.castShadow && s.type !== 'rect' && shadowBudget > 0) {
        shadowBudget--;
        light.userData.wantsShadow = true;
        light.castShadow = this.shadowsOn && !lowQuality;
        const sh = (light as THREE.PointLight | THREE.SpotLight).shadow;
        sh.mapSize.set(512, 512);
        sh.bias = -0.002;
        sh.normalBias = 0.03;
        sh.camera.near = 0.1;
        sh.camera.far = s.distance || 25;
      }
      this.scene.add(light);
      this.sceneLights.push(light);
    }
    this.applySky();
  }

  get domElement(): HTMLCanvasElement {
    return this.renderer.domElement;
  }

  private resize(): void {
    const w = this.container.clientWidth || 1;
    const h = this.container.clientHeight || 1;
    this.renderer.setSize(w, h, false);
    this.renderer.domElement.style.width = '100%';
    this.renderer.domElement.style.height = '100%';
    this.perspective.aspect = w / h;
    // tall phone screens: shift the view so the robot sits below the top-of-screen panels
    let shift = h / w > 1.3 ? -h * 0.12 : 0;
    // a HUD panel covering the screen bottom: lift the view so the robot (screen centre) stays above it
    if (this.occludedFrom !== null) {
      const centre = h / 2 - shift;
      const lift = Math.max(0, centre + Math.max(90, h * 0.14) - this.occludedFrom);
      shift += Math.min(lift, Math.max(0, centre - 260)); // never under the top-of-screen panels
    }
    // a panel docked on the right: keep the robot centred in what is left of the view
    const side = this.rightInset / 2;
    if (shift !== 0 || side !== 0) this.perspective.setViewOffset(w, h, side, shift, w, h);
    else this.perspective.clearViewOffset();
    if (side !== 0) this.ortho.setViewOffset(w, h, side, 0, w, h);
    else this.ortho.clearViewOffset();
    this.perspective.updateProjectionMatrix();
    this.updateOrtho();
  }

  private occludedFrom: number | null = null;

  /** Screen y (px, container top = 0) below which a HUD panel covers the view, or null. */
  setBottomOcclusion(y: number | null): void {
    const v = y === null ? null : Math.round(y / 8) * 8;
    if (v === this.occludedFrom) return;
    this.occludedFrom = v;
    this.resize();
  }

  private rightInset = 0;

  /** Width (px) of a panel docked over the right edge of the view; 0 when there is none. */
  setRightInset(px: number): void {
    if (px === this.rightInset) return;
    this.rightInset = px;
    this.resize();
  }

  private updateOrtho(): void {
    const w = this.container.clientWidth || 1;
    const h = this.container.clientHeight || 1;
    const e = this.mapExtent;
    const a = w / h;
    this.ortho.left = -e * Math.max(a, 1);
    this.ortho.right = e * Math.max(a, 1);
    this.ortho.top = e / Math.min(a, 1);
    this.ortho.bottom = -e / Math.min(a, 1);
    this.ortho.updateProjectionMatrix();
  }

  /** Rebuild all geometry for a new model. */
  build(mj: Mujoco, model: MjModel, robotRootBody: number, palette: ScenePalette, background: number): void {
    this.clearGeoms();
    this.bgColor = background;
    this.outdoor = false;
    const type = model.geom_type as Int32Array;
    const group = model.geom_group as Int32Array;
    const size = model.geom_size as Float64Array;
    const rgba = model.geom_rgba as Float32Array;
    const matid = model.geom_matid as Int32Array;
    const matRgba = model.mat_rgba as Float32Array;
    const dataid = model.geom_dataid as Int32Array;
    const bodyid = model.geom_bodyid as Int32Array;
    const rootid = model.body_rootid as Int32Array;
    const gpos = model.geom_pos as Float64Array;
    const gquat = model.geom_quat as Float64Array;
    const meshCache = new Map<number, THREE.BufferGeometry>();
    const geomMatrix = new THREE.Matrix4();
    const q = new THREE.Quaternion();

    for (let i = 0; i < model.ngeom; i++) {
      if (group[i] > 2) continue; // groups 3+ are collision-only
      const t = type[i];
      const sz = [size[i * 3], size[i * 3 + 1], size[i * 3 + 2]];
      const isRobot = rootid[bodyid[i]] === robotRootBody && bodyid[i] !== 0;
      // Static (world body) geoms get UVs in world metres, so textures line up across
      // neighbouring walls/floors; moving geoms use their local frame.
      const world = bodyid[i] === 0;
      if (world) {
        q.set(gquat[i * 4 + 1], gquat[i * 4 + 2], gquat[i * 4 + 3], gquat[i * 4]);
        geomMatrix.compose(new THREE.Vector3(gpos[i * 3], gpos[i * 3 + 1], gpos[i * 3 + 2]), q, new THREE.Vector3(1, 1, 1));
      }
      const uvMatrix = world ? geomMatrix : null;
      let geo: THREE.BufferGeometry;
      switch (t) {
        case GEOM.PLANE:
          geo = new THREE.PlaneGeometry(sz[0] > 0 ? sz[0] * 2 : 400, sz[1] > 0 ? sz[1] * 2 : 400);
          if (!isRobot) boxProjectUV(geo, uvMatrix);
          break;
        case GEOM.SPHERE:
          geo = new THREE.SphereGeometry(sz[0], 24, 16);
          scaleUV(geo, 2 * Math.PI * sz[0], Math.PI * sz[0]);
          break;
        case GEOM.CAPSULE:
          geo = new THREE.CapsuleGeometry(sz[0], sz[1] * 2, 8, 16);
          scaleUV(geo, 2 * Math.PI * sz[0], Math.PI * sz[0] + sz[1] * 2);
          geo.rotateX(Math.PI / 2);
          break;
        case GEOM.ELLIPSOID:
          geo = new THREE.SphereGeometry(1, 24, 16).scale(sz[0], sz[1], sz[2]);
          scaleUV(geo, Math.PI * (sz[0] + sz[1]), Math.PI * sz[2]);
          break;
        case GEOM.CYLINDER:
          geo = new THREE.CylinderGeometry(sz[0], sz[0], sz[1] * 2, 24);
          cylinderUV(geo, sz[0], sz[1] * 2);
          geo.rotateX(Math.PI / 2);
          break;
        case GEOM.BOX:
          geo = new THREE.BoxGeometry(sz[0] * 2, sz[1] * 2, sz[2] * 2);
          if (!isRobot) boxProjectUV(geo, uvMatrix);
          break;
        case GEOM.MESH: {
          const m = dataid[i];
          let g = meshCache.get(m);
          if (!g) {
            g = this.meshGeometry(model, m);
            if (!isRobot) boxProjectUV(g, null);
            meshCache.set(m, g);
          }
          geo = g;
          break;
        }
        case GEOM.HFIELD:
          geo = this.hfieldGeometry(model, dataid[i]);
          break;
        default:
          continue;
      }
      const color =
        matid[i] >= 0
          ? [matRgba[matid[i] * 4], matRgba[matid[i] * 4 + 1], matRgba[matid[i] * 4 + 2], matRgba[matid[i] * 4 + 3]]
          : [rgba[i * 4], rgba[i * 4 + 1], rgba[i * 4 + 2], rgba[i * 4 + 3]];
      const matName = matid[i] >= 0 ? mj.mj_id2name(model, mj.mjtObj.mjOBJ_MATERIAL.value, matid[i]) ?? '' : '';
      // Invisible colliders (alpha 0, or the near-zero "collider" material that
      // keeps them visible to LiDAR/depth rays) are not drawn: props draw them.
      if (color[3] < 0.01 || matName === 'collider') continue;
      const geomName = mj.mj_id2name(model, mj.mjtObj.mjOBJ_GEOM.value, i) ?? '';
      if (!isRobot && (t === GEOM.HFIELD || isOutdoorMaterial(matName))) this.outdoor = true;
      const material = materialFor({ color, matName, geomName, isRobot, type: t, palette, size: sz });
      const mesh = new THREE.Mesh(geo, material);
      mesh.castShadow = t !== GEOM.PLANE && t !== GEOM.HFIELD && castsShadow(matName);
      mesh.receiveShadow = true;
      mesh.matrixAutoUpdate = false;
      mesh.userData.body = bodyid[i];
      mesh.userData.geom = i;
      mesh.userData.name = geomName;
      this.root.add(mesh);
      const entry = { mesh, id: i };
      this.geoms.push(entry);
      if (bodyid[i] !== 0) this.dynamicGeoms.push(entry);
      if (isRobot) this.robotMeshes.push(mesh);
      if (/_wall|_rail/.test(geomName)) this.occluders.push(mesh);
      if (matName.toLowerCase().startsWith('mirror')) mesh.userData.mirror = true;
    }
    this.applySky();
  }

  /**
   * Outdoor-feeling scenes (grass, terrain) get the HDRI sky as background, HDRI
   * lighting and light aerial fog; the bare test floor keeps its dark studio look.
   */
  private applySky(): void {
    const L = this.lighting;
    const outdoor = L.sky ?? this.outdoor;
    if (outdoor && this.skyTex) {
      this.scene.background = this.skyTex;
      this.scene.backgroundIntensity = 1.0;
      this.scene.backgroundBlurriness = 0.0;
    } else if (!outdoor && L.skyGradient?.length) {
      this.scene.background = this.gradientSky(L.skyGradient);
      this.scene.backgroundIntensity = 1.0;
      this.scene.backgroundBlurriness = 0.0;
    } else {
      this.scene.background = new THREE.Color(outdoor ? 0xb8cde0 : this.bgColor);
    }
    const far = L.viewDistance ?? 400;
    if (this.perspective.far !== far) {
      this.perspective.far = far;
      this.perspective.updateProjectionMatrix();
      this.eye.far = L.viewDistance ?? 300;
      this.eye.updateProjectionMatrix();
    }
    const fogCfg = L.fog;
    this.scene.fog = outdoor
      ? new THREE.Fog(0xc4d3e0, 30, 140)
      : fogCfg === false
        ? null
        : new THREE.Fog(fogCfg?.color ? new THREE.Color(fogCfg.color) : this.bgColor, fogCfg?.near ?? 25, fogCfg?.far ?? 90);
    this.scene.environment = outdoor ? (this.skyEnv ?? this.roomEnv) : this.roomEnv;
    const ambient = L.ambient ?? 1;
    this.scene.environmentIntensity = (outdoor ? 0.6 : 0.5) * ambient;
    this.hemi.intensity = (outdoor ? 0.45 : 0.6) * ambient;
    this.hemi.color.set(L.ambientColor?.[0] ?? 0xfff4e6);
    this.hemi.groundColor.set(L.ambientColor?.[1] ?? 0x6b5a45);
    // sun: false removes the directional light (and its shadow pass) entirely
    const sunOn = L.sun !== false;
    this.sun.visible = sunOn;
    this.sun.castShadow = sunOn && this.shadowsOn;
    const sunCfg = typeof L.sun === 'object' ? L.sun : null;
    this.sun.intensity = sunCfg?.intensity ?? (outdoor ? 3.0 : 2.4);
    this.sun.color.set(sunCfg?.color ?? 0xfff0d8);
  }

  private gradientTex: { key: string; tex: THREE.Texture } | null = null;

  /** Vertical gradient as an equirect texture: background that stays put when the camera tilts. */
  private gradientSky(stops: [number, string][]): THREE.Texture {
    const key = JSON.stringify(stops);
    if (this.gradientTex?.key === key) return this.gradientTex.tex;
    this.gradientTex?.tex.dispose();
    const c = document.createElement('canvas');
    c.width = 4;
    c.height = 512;
    const ctx = c.getContext('2d')!;
    const g = ctx.createLinearGradient(0, 0, 0, c.height);
    for (const [elev, col] of [...stops].sort((a, b) => b[0] - a[0])) {
      g.addColorStop(THREE.MathUtils.clamp((90 - elev) / 180, 0, 1), col);
    }
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, c.width, c.height);
    const tex = new THREE.CanvasTexture(c);
    tex.mapping = THREE.EquirectangularReflectionMapping;
    tex.colorSpace = THREE.SRGBColorSpace;
    this.gradientTex = { key, tex };
    return tex;
  }

  private meshGeometry(model: MjModel, m: number): THREE.BufferGeometry {
    const vAdr = (model.mesh_vertadr as Int32Array)[m];
    const vNum = (model.mesh_vertnum as Int32Array)[m];
    const fAdr = (model.mesh_faceadr as Int32Array)[m];
    const fNum = (model.mesh_facenum as Int32Array)[m];
    const verts = (model.mesh_vert as Float32Array).slice(vAdr * 3, (vAdr + vNum) * 3);
    const faces = (model.mesh_face as Int32Array).slice(fAdr * 3, (fAdr + fNum) * 3);
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(verts, 3));
    g.setIndex(new THREE.BufferAttribute(new Uint32Array(faces), 1));
    const flat = g.toNonIndexed();
    flat.computeVertexNormals();
    g.dispose();
    return flat;
  }

  private hfieldGeometry(model: MjModel, h: number): THREE.BufferGeometry {
    const nrow = (model.hfield_nrow as Int32Array)[h];
    const ncol = (model.hfield_ncol as Int32Array)[h];
    const adr = (model.hfield_adr as Int32Array)[h];
    const size = (model.hfield_size as Float64Array).slice(h * 4, h * 4 + 4);
    const data = model.hfield_data as Float32Array;
    const geo = new THREE.PlaneGeometry(size[0] * 2, size[1] * 2, ncol - 1, nrow - 1);
    const pos = geo.attributes.position as THREE.BufferAttribute;
    const heights = new Float32Array(pos.count);
    for (let r = 0; r < nrow; r++) {
      for (let c = 0; c < ncol; c++) {
        const vi = r * ncol + c; // PlaneGeometry rows run from +y to -y
        const mr = nrow - 1 - r;
        const hgt = data[adr + mr * ncol + c];
        heights[vi] = hgt;
        pos.setZ(vi, hgt * size[2]);
      }
    }
    geo.computeVertexNormals();
    // UVs in metres (the grass/dirt sets tile at real scale).
    const uv = geo.attributes.uv as THREE.BufferAttribute;
    for (let i = 0; i < pos.count; i++) uv.setXY(i, pos.getX(i), pos.getY(i));
    // Vertex colour tints the neutral grass albedo (divide by its ~0.48 linear mean):
    // lush green low, drier/yellower high, grey on the tops. `dirt` blends to bare earth
    // on slopes and in a few noisy worn patches (see materials.terrainMaterial).
    const nrm = geo.attributes.normal as THREE.BufferAttribute;
    const colors = new Float32Array(pos.count * 3);
    const dirtMask = new Float32Array(pos.count);
    const k = 1 / 0.48;
    const lush = new THREE.Color().setRGB(0.3, 0.47, 0.2, THREE.SRGBColorSpace).multiplyScalar(k);
    const lush2 = new THREE.Color().setRGB(0.36, 0.5, 0.2, THREE.SRGBColorSpace).multiplyScalar(k);
    const dry = new THREE.Color().setRGB(0.52, 0.55, 0.28, THREE.SRGBColorSpace).multiplyScalar(k);
    const rock = new THREE.Color().setRGB(0.56, 0.54, 0.5, THREE.SRGBColorSpace).multiplyScalar(k);
    const tmp = new THREE.Color();
    const clamp01 = (v: number) => Math.min(1, Math.max(0, v));
    const vnoise = (x: number, y: number) => {
      const h = (a: number, b: number) => {
        const s = Math.sin(a * 127.1 + b * 311.7) * 43758.5453;
        return s - Math.floor(s);
      };
      const ix = Math.floor(x), iy = Math.floor(y), fx = x - ix, fy = y - iy;
      const ux = fx * fx * (3 - 2 * fx), uy = fy * fy * (3 - 2 * fy);
      const a = h(ix, iy) + (h(ix + 1, iy) - h(ix, iy)) * ux;
      const b = h(ix, iy + 1) + (h(ix + 1, iy + 1) - h(ix, iy + 1)) * ux;
      return a + (b - a) * uy;
    };
    for (let i = 0; i < pos.count; i++) {
      const slope = 1 - nrm.getZ(i);
      const h = heights[i];
      const x = pos.getX(i), y = pos.getY(i);
      const n1 = vnoise(x * 0.15, y * 0.15);
      const n2 = vnoise(x * 0.45 + 13, y * 0.45 + 7);
      tmp.copy(lush).lerp(lush2, n1);
      tmp.lerp(dry, clamp01((h - 0.3) * 2.2 + (n2 - 0.5) * 0.4));
      tmp.lerp(rock, clamp01((h - 0.75) * 4));
      colors[i * 3] = tmp.r; colors[i * 3 + 1] = tmp.g; colors[i * 3 + 2] = tmp.b;
      dirtMask[i] = clamp01((slope - 0.07) * 5) + clamp01((n2 - 0.78) * 3) * 0.7;
    }
    geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
    geo.setAttribute('dirt', new THREE.BufferAttribute(dirtMask, 1));
    return geo;
  }

  private reflectionTargets: THREE.WebGLCubeRenderTarget[] = [];
  private reflectionToken = 0;

  /**
   * One-time reflections for `mirror_*` geoms: a cube map of the finished room taken
   * from the mirror's centre (props included, robot and overlays hidden). Call once
   * after props and decor are placed. Static: the robot does not appear in mirrors.
   */
  captureReflections(retake = true): void {
    this.disposeReflections();
    // wall/floor textures stream in after load: take the shot again once they are in
    const token = ++this.reflectionToken;
    if (retake) setTimeout(() => token === this.reflectionToken && this.captureReflections(false), 2500);
    const mirrors = this.geoms.map((g) => g.mesh as THREE.Mesh).filter((m) => m.userData.mirror).slice(0, 4);
    if (!mirrors.length) return;
    this.root.updateMatrixWorld(true);
    const hidden = [...this.robotMeshes, this.overlay, this.regionLines, this.dragLine, this.dragDot, ...mirrors].filter((o) => o.visible);
    for (const o of hidden) o.visible = false;
    const centre = new THREE.Vector3();
    for (const m of mirrors) {
      const rt = new THREE.WebGLCubeRenderTarget(512, { type: THREE.HalfFloatType });
      const cam = new THREE.CubeCamera(0.03, 60, rt);
      new THREE.Box3().setFromObject(m).getCenter(centre);
      cam.position.copy(centre);
      this.scene.add(cam);
      cam.update(this.renderer, this.scene);
      this.scene.remove(cam);
      const mat = (m.material as THREE.MeshStandardMaterial).clone();
      mat.envMap = rt.texture;
      m.material = mat;
      this.reflectionTargets.push(rt);
    }
    for (const o of hidden) o.visible = true;
  }

  private disposeReflections(): void {
    for (const rt of this.reflectionTargets) rt.dispose();
    this.reflectionTargets = [];
  }

  private clearGeoms(): void {
    this.disposeReflections();
    for (const { mesh } of this.geoms) {
      this.root.remove(mesh);
      const m = mesh as THREE.Mesh;
      m.geometry?.dispose();
    }
    this.geoms = [];
    this.dynamicGeoms = [];
    this.robotMeshes = [];
    this.occluders = [];
    this.faded.clear();
    this.clearProps();
    // decor too: a scene with no decor skips loadDecor, so the last scene's garden would linger
    this.clearDecor();
  }

  /** Visual-only glTF props (furniture, trees). Collisions come from boxes in the MJCF. */
  async loadProps(sceneId: string, props: ScenePropConfig[]): Promise<void> {
    this.clearProps();
    const token = ++this.propToken;
    const loader = new GLTFLoader();
    const cache = new Map<string, Promise<THREE.Group>>();
    await Promise.all(
      props.map(async (p) => {
        const url = baseUrl(`sim/scenes/${sceneId}/${p.url}`);
        if (!cache.has(url)) cache.set(url, loader.loadAsync(url).then((g) => g.scene));
        const src = await cache.get(url)!;
        if (token !== this.propToken) return;
        const obj = src.clone(true);
        obj.traverse((o) => {
          if ((o as THREE.Mesh).isMesh) {
            o.castShadow = true;
            o.receiveShadow = true;
          }
        });
        // glTF is y-up; the root group is MuJoCo z-up, so stand the prop upright.
        const holder = new THREE.Group();
        obj.rotation.x = Math.PI / 2;
        holder.add(obj);
        holder.position.set(p.pos[0], p.pos[1], p.pos[2]);
        holder.rotation.z = p.yaw ?? 0;
        holder.scale.setScalar(p.scale ?? 1);
        holder.userData.floor = p.floor;
        holder.visible = !(this.cutaway && p.floor === this.cutaway.floor && this.cutawayHidden);
        this.props.add(holder);
      }),
    );
  }

  /** Build visual-only decor (grass, flowers, ...) from scene.json `decor`. See decor.ts. */
  async loadDecor(sceneId: string, items: DecorItem[], groundHeight: (x: number, y: number) => number | null, lowQuality: boolean): Promise<void> {
    this.clearDecor();
    const token = this.decorToken;
    const handle = await buildDecor(items, { sceneId, groundHeight, url: baseUrl, lowQuality });
    if (token !== this.decorToken) {
      handle.dispose?.();
      return;
    }
    this.decor = handle;
    this.root.add(handle.object);
  }

  private clearDecor(): void {
    this.decorToken++;
    if (this.decor) {
      this.root.remove(this.decor.object);
      this.decor.dispose?.();
      this.decor = null;
    }
  }

  private clearProps(): void {
    this.propToken++;
    this.props.clear();
  }

  private cutaway: { prefix: string; floor: string } | null = null;
  private cutawayHidden = false;

  setCutawayRule(rule: { prefix: string; floor: string } | null): void {
    this.cutaway = rule;
    this.cutawayHidden = false;
    this.applyCutaway();
  }

  // --- LiDAR point cloud (RViz-style, coloured by height) ------------------------
  private lidarPoints: THREE.Points | null = null;
  lidarVisible = false;

  private odomMarker: THREE.Group | null = null;

  /** Draw where the robot thinks it is (odometry), MuJoCo world frame. */
  setOdomMarker(x: number, y: number, z: number, yaw: number): void {
    if (!this.odomMarker) {
      const g = new THREE.Group();
      const mat = new THREE.MeshBasicMaterial({ color: 0xf472b6, depthTest: false, transparent: true, opacity: 0.9 });
      const ring = new THREE.Mesh(new THREE.RingGeometry(0.22, 0.26, 40), mat);
      const arrow = new THREE.Mesh(new THREE.ConeGeometry(0.07, 0.22, 3), mat);
      arrow.rotation.z = -Math.PI / 2; // cone points +x (heading)
      arrow.position.x = 0.36;
      arrow.scale.z = 0.25;
      g.add(ring, arrow);
      g.renderOrder = 10;
      for (const c of g.children) c.renderOrder = 10;
      this.root.add(g);
      this.odomMarker = g;
    }
    const m = this.odomMarker;
    m.visible = this.lidarVisible && this.mode !== 'eye';
    m.position.set(x, y, z);
    m.rotation.set(0, 0, yaw);
  }

  /** Upload the LiDAR display buffer (MuJoCo world frame, xyz interleaved). */
  setLidarCloud(buf: Float32Array, count: number): void {
    if (!this.lidarVisible && !this.lidarPoints) return;
    if (!this.lidarPoints || (this.lidarPoints.geometry.attributes.position.array as Float32Array).length !== buf.length) {
      if (this.lidarPoints) {
        this.root.remove(this.lidarPoints);
        this.lidarPoints.geometry.dispose();
      }
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(buf.length), 3));
      g.setAttribute('color', new THREE.BufferAttribute(new Float32Array(buf.length), 3));
      const m = new THREE.PointsMaterial({ size: 2.5, sizeAttenuation: false, vertexColors: true, depthWrite: false, transparent: true, opacity: 0.9 });
      this.lidarPoints = new THREE.Points(g, m);
      this.lidarPoints.frustumCulled = false;
      this.lidarPoints.renderOrder = 5;
      this.root.add(this.lidarPoints);
    }
    const pts = this.lidarPoints;
    // In the eye view the cloud renders through the onboard camera: a LiDAR-on-camera overlay.
    pts.visible = this.lidarVisible;
    if (!pts.visible) return;
    const pos = pts.geometry.attributes.position as THREE.BufferAttribute;
    const col = pts.geometry.attributes.color as THREE.BufferAttribute;
    const p = pos.array as Float32Array, c = col.array as Float32Array;
    p.set(buf.subarray(0, count * 3));
    const z0 = this.lastFocus.y - 1.0; // three y = MuJoCo z; colour band around the robot
    for (let i = 0; i < count; i++) {
      const t = Math.min(Math.max((p[i * 3 + 2] - z0) / 3.0, 0), 1);
      // turbo-like ramp: blue -> cyan -> yellow -> red
      c[i * 3] = Math.min(1, Math.max(0, 1.6 * t - 0.3));
      c[i * 3 + 1] = Math.min(1, Math.max(0, 1.4 - Math.abs(2.6 * t - 1.3)));
      c[i * 3 + 2] = Math.min(1, Math.max(0, 1.1 - 1.6 * t));
    }
    pos.needsUpdate = col.needsUpdate = true;
    pts.geometry.setDrawRange(0, count);
  }

  /** Hide (or show) the cut-away floor; cheap to call every frame. */
  setCutawayHidden(hidden: boolean): void {
    if (hidden === this.cutawayHidden) return;
    this.cutawayHidden = hidden;
    this.applyCutaway();
  }

  private applyCutaway(): void {
    const rule = this.cutaway;
    for (const { mesh } of this.geoms) {
      mesh.visible = !(rule && this.cutawayHidden && String(mesh.userData.name).startsWith(rule.prefix));
    }
    for (const holder of this.props.children) {
      holder.visible = !(rule && this.cutawayHidden && holder.userData.floor === rule.floor);
    }
  }

  private regionLines = new THREE.Group();
  private regionFloor = new Map<THREE.Object3D, string>();
  visibleFloor: string | null = null;

  /** Outline named regions (map view only). `floors` maps floor id -> height. */
  setRegions(regions: { id: string; floor: string; polygon: [number, number][] }[], floors: Record<string, number>): void {
    this.root.remove(this.regionLines);
    this.regionLines = new THREE.Group();
    this.regionFloor.clear();
    const mat = new THREE.LineBasicMaterial({ color: 0x5eead4, transparent: true, opacity: 0.85, depthTest: false });
    for (const r of regions) {
      const z = (floors[r.floor] ?? 0) + 0.05;
      const pts = r.polygon.map(([x, y]) => new THREE.Vector3(x, y, z));
      const line = new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(pts), mat);
      line.renderOrder = 5;
      this.regionLines.add(line);
      this.regionFloor.set(line, r.floor);
    }
    this.regionLines.visible = false;
    this.root.add(this.regionLines);
  }

  /** Project a MuJoCo world point to CSS pixels in the canvas; null when behind the camera. */
  projectToScreen(x: number, y: number, z: number): { x: number; y: number } | null {
    const v = mjToThree(x, y, z).project(this.activeCamera);
    if (v.z > 1 || v.z < -1) return null;
    const w = this.container.clientWidth, h = this.container.clientHeight;
    return { x: (v.x * 0.5 + 0.5) * w, y: (-v.y * 0.5 + 0.5) * h };
  }

  /** Copy body poses from MuJoCo into the scene graph. */
  sync(data: MjData, full = false): void {
    const xpos = data.geom_xpos as Float64Array;
    const xmat = data.geom_xmat as Float64Array;
    const list = full ? this.geoms : this.dynamicGeoms;
    const m = new THREE.Matrix4();
    for (const { mesh, id } of list) {
      const p = id * 3;
      const r = id * 9;
      m.set(
        xmat[r], xmat[r + 1], xmat[r + 2], xpos[p],
        xmat[r + 3], xmat[r + 4], xmat[r + 5], xpos[p + 1],
        xmat[r + 6], xmat[r + 7], xmat[r + 8], xpos[p + 2],
        0, 0, 0, 1,
      );
      mesh.matrix.copy(m);
      mesh.matrixWorldNeedsUpdate = true;
    }
  }

  setCameraMode(mode: CameraMode, focus: THREE.Vector3): void {
    this.mode = mode;
    this.controls.enabled = this.usesOrbitControls;
    if (mode === 'free') {
      if (!this.free.enabled) this.free.enable();
      return;
    }
    this.free.disable();
    if (mode === 'map') {
      this.placeMap(focus);
    } else {
      this.controls.target.copy(focus);
      this.lastFocus.copy(focus);
    }
  }

  getCameraMode(): CameraMode {
    return this.mode;
  }

  /** Follow and orbit views are steered by OrbitControls; map and eye are not. */
  get usesOrbitControls(): boolean {
    return this.mode === 'follow' || this.mode === 'orbit';
  }

  /** Pose the onboard camera (three.js world frame); hfov in degrees, aspect = width / height. */
  setEyePose(pos: THREE.Vector3, forward: THREE.Vector3, up: THREE.Vector3, hfov: number, aspect: number): void {
    const cam = this.eye;
    const vfov = (2 * Math.atan(Math.tan((hfov * Math.PI) / 360) / aspect) * 180) / Math.PI;
    if (cam.fov !== vfov || cam.aspect !== aspect) {
      cam.fov = vfov;
      cam.aspect = aspect;
      cam.updateProjectionMatrix();
    }
    cam.position.copy(pos);
    cam.up.copy(up);
    cam.lookAt(pos.add(forward));
  }

  setMapExtent(e: number, follow = true): void {
    this.mapExtent = e;
    this.mapFollow = follow;
    this.updateOrtho();
  }

  private placeMap(focus: THREE.Vector3): void {
    const x = this.mapFollow ? focus.x : 0;
    const z = this.mapFollow ? focus.z : 0;
    this.ortho.position.set(x, focus.y + 50, z);
    this.ortho.lookAt(x, focus.y, z);
  }

  /** Place the orbit camera behind the robot heading. */
  frameRobot(focus: THREE.Vector3, yaw: number, distance = 3.2, height = 1.3): void {
    const dir = new THREE.Vector3(Math.cos(yaw), 0, -Math.sin(yaw));
    this.perspective.position.copy(focus).addScaledVector(dir, -distance).add(new THREE.Vector3(0, height, 0));
    this.controls.target.copy(focus);
    this.lastFocus.copy(focus);
    this.controls.update();
  }

  get activeCamera(): THREE.Camera {
    return this.mode === 'map' ? this.ortho : this.mode === 'eye' ? this.eye : this.perspective;
  }

  /** Per-frame: follow the robot, move the shadow frustum, draw. */
  private captureQueue: { w: number; h: number; resolve: (v: Blob | null) => void }[] = [];

  /**
   * One RGB frame from the onboard camera, as the robot would see it: no debug
   * overlays (LiDAR cloud, odometry marker, region lines, drag line), no faded
   * walls and no cut-away ceiling. Rendered at the start of the next frame, into
   * the corner of the canvas, then copied out before the normal frame paints over it.
   */
  captureEye(width: number): Promise<Blob | null> {
    return new Promise((resolve) => this.captureQueue.push({ w: width, h: Math.round(width / this.eye.aspect), resolve }));
  }

  get capturePending(): boolean {
    return this.captureQueue.length > 0;
  }

  private runCaptures(): void {
    const jobs = this.captureQueue.splice(0);
    if (!jobs.length) return;
    const r = this.renderer;
    const canvas = r.domElement;
    const pr = r.getPixelRatio();
    const hidden: { o: THREE.Object3D; v: boolean }[] = [];
    const hide = (o: THREE.Object3D | null | undefined) => {
      if (o && o.visible) { hidden.push({ o, v: true }); o.visible = false; }
    };
    hide(this.overlay); hide(this.regionLines); hide(this.dragLine); hide(this.dragDot);
    hide(this.lidarPoints); hide(this.odomMarker);
    const faded = [...this.faded];
    for (const m of faded) m.material = m.userData.baseMaterial;
    const cut = this.cutawayHidden;
    if (cut) this.setCutawayHidden(false);
    for (const job of jobs) {
      // The capture must fit in the drawing buffer (small screens).
      const maxW = Math.floor(canvas.width / pr), maxH = Math.floor(canvas.height / pr);
      const s = Math.min(1, maxW / job.w, maxH / job.h);
      const w = Math.max(16, Math.floor(job.w * s)), h = Math.max(9, Math.floor(job.h * s));
      r.setScissorTest(true);
      r.setViewport(0, 0, w, h);
      r.setScissor(0, 0, w, h);
      r.render(this.scene, this.eye);
      r.setScissorTest(false);
      const out = document.createElement('canvas');
      out.width = job.w; out.height = job.h;
      out.getContext('2d')!.drawImage(canvas, 0, canvas.height - h * pr, w * pr, h * pr, 0, 0, job.w, job.h);
      out.toBlob((b) => job.resolve(b), 'image/jpeg', 0.72);
    }
    r.setViewport(0, 0, this.container.clientWidth || 1, this.container.clientHeight || 1);
    if (cut) this.setCutawayHidden(true);
    for (const m of faded) {
      const f = this.fadeMats.get(m.userData.baseMaterial);
      if (f) m.material = f;
    }
    for (const { o, v } of hidden) o.visible = v;
  }

  render(focus: THREE.Vector3, drag: { anchorWorld: THREE.Vector3; target: THREE.Vector3 } | null): void {
    this.decor?.update?.((performance.now() - this.startTime) / 1000);
    this.runCaptures();
    const now = performance.now();
    const dt = this.lastRender ? Math.min(0.1, (now - this.lastRender) / 1000) : 0;
    this.lastRender = now;
    if (this.mode === 'free') {
      this.free.update(dt);
      // light and shadows follow the view, not the robot
      focus = this.free.focusPoint();
    } else if (this.mode === 'follow') {
      const delta = focus.clone().sub(this.lastFocus);
      this.perspective.position.add(delta);
      this.controls.target.add(delta);
      this.lastFocus.copy(focus);
    } else if (this.mode === 'map') {
      this.placeMap(focus);
    }
    if (this.usesOrbitControls) this.controls.update();
    this.updateOcclusion(focus);
    this.regionLines.visible = this.mode === 'map';
    if (this.regionLines.visible) {
      for (const l of this.regionLines.children) l.visible = !this.visibleFloor || this.regionFloor.get(l) === this.visibleFloor;
    }
    this.sun.position.copy(focus).add(new THREE.Vector3(4, 9, 3));
    this.sun.target.position.copy(focus);
    if (drag) {
      const pos = this.dragLine.geometry.attributes.position as THREE.BufferAttribute;
      pos.setXYZ(0, drag.anchorWorld.x, drag.anchorWorld.y, drag.anchorWorld.z);
      pos.setXYZ(1, drag.target.x, drag.target.y, drag.target.z);
      pos.needsUpdate = true;
      this.dragDot.position.copy(drag.target);
    }
    this.dragLine.visible = this.dragDot.visible = !!drag;
    if (this.mode === 'eye') this.renderLetterboxed(this.eye);
    else this.renderer.render(this.scene, this.activeCamera);
  }

  /** Draw a fixed-aspect camera feed centred in the canvas, black bars around it. */
  private renderLetterboxed(cam: THREE.PerspectiveCamera): void {
    const w = this.container.clientWidth || 1;
    const h = this.container.clientHeight || 1;
    const room = Math.max(1, w - this.rightInset);
    const fw = Math.min(room, h * cam.aspect);
    const fh = fw / cam.aspect;
    const x = (room - fw) / 2, y = (h - fh) / 2;
    const r = this.renderer;
    const prev = r.getClearColor(new THREE.Color());
    const prevAlpha = r.getClearAlpha();
    r.setViewport(0, 0, w, h);
    r.setScissorTest(false);
    r.setClearColor(0x000000, 1);
    r.clear();
    r.setClearColor(prev, prevAlpha);
    r.setViewport(x, y, fw, fh);
    r.setScissor(x, y, fw, fh);
    r.setScissorTest(true);
    r.render(this.scene, cam);
    r.setScissorTest(false);
    r.setViewport(0, 0, w, h);
  }

  private updateOcclusion(focus: THREE.Vector3): void {
    if (!this.occluders.length) return;
    const now = new Set<THREE.Mesh>();
    if (this.usesOrbitControls) {
      const cam = this.perspective.position;
      // Rays to the robot (feet, middle, head) and to the floor around it, so any wall
      // hiding the robot or its immediate surroundings fades out.
      const targets: THREE.Vector3[] = [0.1, 0.5, 1.0].map((dy) => focus.clone().add(new THREE.Vector3(0, dy - 0.5, 0)));
      for (const [dx, dz] of [[1.4, 0], [-1.4, 0], [0, 1.4], [0, -1.4], [1, 1], [-1, 1], [1, -1], [-1, -1]]) {
        targets.push(focus.clone().add(new THREE.Vector3(dx, -0.4, dz)));
      }
      for (const target of targets) {
        const dir = target.clone().sub(cam);
        const dist = dir.length();
        this.raycaster.set(cam, dir.normalize());
        this.raycaster.far = dist;
        for (const h of this.raycaster.intersectObjects(this.occluders, false)) if (h.object.visible) now.add(h.object as THREE.Mesh);
      }
      this.raycaster.far = Infinity;
    }
    for (const m of this.faded) {
      if (!now.has(m)) m.material = m.userData.baseMaterial;
    }
    for (const m of now) {
      if (this.faded.has(m)) continue;
      const base = (m.userData.baseMaterial ??= m.material) as THREE.Material;
      let f = this.fadeMats.get(base);
      if (!f) {
        f = base.clone();
        f.transparent = true;
        f.opacity = 0.14;
        f.depthWrite = false;
        this.fadeMats.set(base, f);
      }
      m.material = f;
      m.castShadow = true;
    }
    this.faded = now;
  }

  /** Raycast the robot under a pointer; returns body id and world hit point (three frame). */
  pickRobot(clientX: number, clientY: number): { body: number; point: THREE.Vector3 } | null {
    if (this.mode === 'eye') return null; // the robot can't be grabbed through its own camera
    const rect = this.renderer.domElement.getBoundingClientRect();
    const ndc = new THREE.Vector2(((clientX - rect.left) / rect.width) * 2 - 1, -((clientY - rect.top) / rect.height) * 2 + 1);
    this.raycaster.setFromCamera(ndc, this.activeCamera);
    this.root.updateMatrixWorld(true);
    const hit = this.raycaster.intersectObjects(this.robotMeshes, false)[0];
    if (!hit) return null;
    return { body: hit.object.userData.body as number, point: hit.point.clone() };
  }

  /** Intersect the pointer ray with a plane through `point`, facing the camera. */
  pointerOnPlane(clientX: number, clientY: number, point: THREE.Vector3): THREE.Vector3 | null {
    const rect = this.renderer.domElement.getBoundingClientRect();
    const ndc = new THREE.Vector2(((clientX - rect.left) / rect.width) * 2 - 1, -((clientY - rect.top) / rect.height) * 2 + 1);
    this.raycaster.setFromCamera(ndc, this.activeCamera);
    const normal = new THREE.Vector3();
    this.activeCamera.getWorldDirection(normal);
    const plane = new THREE.Plane().setFromNormalAndCoplanarPoint(normal, point);
    return this.raycaster.ray.intersectPlane(plane, new THREE.Vector3());
  }

  dispose(): void {
    this.resizeObs.disconnect();
    this.clearGeoms();
    this.controls.dispose();
    this.free.dispose();
    this.renderer.dispose();
    this.renderer.domElement.remove();
  }
}

/* ------------------------------------------------------------------ world-scale UVs */

/**
 * Box projection: each vertex takes the two coordinates (metres) orthogonal to its
 * dominant normal axis. With `m` (geom -> world) the projection happens in world
 * space so neighbouring static geoms tile continuously.
 */
function boxProjectUV(geo: THREE.BufferGeometry, m: THREE.Matrix4 | null): void {
  const pos = geo.attributes.position as THREE.BufferAttribute;
  const nrm = geo.attributes.normal as THREE.BufferAttribute | undefined;
  if (!nrm) return;
  const uv = new Float32Array(pos.count * 2);
  const p = new THREE.Vector3(), n = new THREE.Vector3();
  const nm = m ? new THREE.Matrix3().getNormalMatrix(m) : null;
  for (let i = 0; i < pos.count; i++) {
    p.fromBufferAttribute(pos, i);
    n.fromBufferAttribute(nrm, i);
    if (m && nm) {
      p.applyMatrix4(m);
      n.applyMatrix3(nm);
    }
    const ax = Math.abs(n.x), ay = Math.abs(n.y), az = Math.abs(n.z);
    let u: number, v: number;
    if (az >= ax && az >= ay) { u = p.x; v = p.y; }
    else if (ax >= ay) { u = Math.sign(n.x) * p.y; v = p.z; }
    else { u = -Math.sign(n.y) * p.x; v = p.z; }
    uv[i * 2] = u; uv[i * 2 + 1] = v;
  }
  geo.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
}

/** Parametric UVs (0..1) -> metres. */
function scaleUV(geo: THREE.BufferGeometry, su: number, sv: number): void {
  const uv = geo.attributes.uv as THREE.BufferAttribute;
  for (let i = 0; i < uv.count; i++) uv.setXY(i, uv.getX(i) * su, uv.getY(i) * sv);
}

/** Cylinder (axis = y, before rotation): side wraps the circumference, caps span the diameter. */
function cylinderUV(geo: THREE.BufferGeometry, r: number, h: number): void {
  const uv = geo.attributes.uv as THREE.BufferAttribute;
  const nrm = geo.attributes.normal as THREE.BufferAttribute;
  for (let i = 0; i < uv.count; i++) {
    if (Math.abs(nrm.getY(i)) > 0.5) uv.setXY(i, uv.getX(i) * 2 * r, uv.getY(i) * 2 * r);
    else uv.setXY(i, uv.getX(i) * 2 * Math.PI * r, uv.getY(i) * h);
  }
}
