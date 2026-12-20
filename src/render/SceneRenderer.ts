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
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import type { MjData, MjModel, Mujoco, ScenePropConfig } from '../sim/mujoco';
import { baseUrl } from '../sim/mujoco';
import { buildDecor, type DecorHandle, type DecorItem } from './decor';
import { materialFor, type ScenePalette } from './materials';

export type CameraMode = 'orbit' | 'follow' | 'map';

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
  readonly controls: OrbitControls;
  private geoms: { mesh: THREE.Object3D; id: number }[] = [];
  private dynamicGeoms: { mesh: THREE.Object3D; id: number }[] = [];
  private robotMeshes: THREE.Object3D[] = [];
  /** Walls that fade out when they stand between the camera and the robot. */
  private occluders: THREE.Mesh[] = [];
  private faded = new Set<THREE.Mesh>();
  private fadeMats = new Map<THREE.Material, THREE.Material>();
  private sun: THREE.DirectionalLight;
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
  private clock = new THREE.Clock();
  private propToken = 0;
  overlay: THREE.Group = new THREE.Group();

  constructor(
    private readonly container: HTMLElement,
    quality: RenderQuality,
  ) {
    this.renderer = new THREE.WebGLRenderer({ antialias: quality.antialias, powerPreference: 'high-performance' });
    this.renderer.setPixelRatio(quality.pixelRatio);
    this.renderer.shadowMap.enabled = quality.shadows;
    this.renderer.shadowMap.type = THREE.PCFShadowMap;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.0;
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    container.appendChild(this.renderer.domElement);
    this.renderer.domElement.style.touchAction = 'none';
    this.renderer.domElement.setAttribute('aria-label', 'Robot simulation view');
    this.renderer.domElement.setAttribute('role', 'img');

    this.root.rotation.x = -Math.PI / 2;
    this.scene.add(this.root);
    this.root.add(this.props);
    this.scene.add(this.overlay);

    const pmrem = new THREE.PMREMGenerator(this.renderer);
    this.scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    this.scene.environmentIntensity = 0.45;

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

    this.scene.add(new THREE.HemisphereLight(0xcfe3ff, 0x2a2622, 0.9));
    this.sun = new THREE.DirectionalLight(0xfff2e0, 2.2);
    this.sun.castShadow = true;
    this.sun.shadow.mapSize.set(2048, 2048);
    const s = this.sun.shadow.camera;
    s.left = -8; s.right = 8; s.top = 8; s.bottom = -8; s.near = 0.5; s.far = 40;
    this.sun.shadow.bias = -0.0004;
    this.sun.shadow.normalBias = 0.02;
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
    this.sun.castShadow = q.shadows;
    this.resize();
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
    if (h / w > 1.3) this.perspective.setViewOffset(w, h, 0, -h * 0.12, w, h);
    else this.perspective.clearViewOffset();
    this.perspective.updateProjectionMatrix();
    this.updateOrtho();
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
    this.scene.background = new THREE.Color(background);
    this.scene.fog = new THREE.Fog(background, 25, 90);
    const type = model.geom_type as Int32Array;
    const group = model.geom_group as Int32Array;
    const size = model.geom_size as Float64Array;
    const rgba = model.geom_rgba as Float32Array;
    const matid = model.geom_matid as Int32Array;
    const matRgba = model.mat_rgba as Float32Array;
    const dataid = model.geom_dataid as Int32Array;
    const bodyid = model.geom_bodyid as Int32Array;
    const rootid = model.body_rootid as Int32Array;
    const meshCache = new Map<number, THREE.BufferGeometry>();

    for (let i = 0; i < model.ngeom; i++) {
      if (group[i] > 2) continue; // groups 3+ are collision-only
      const t = type[i];
      const sz = [size[i * 3], size[i * 3 + 1], size[i * 3 + 2]];
      let geo: THREE.BufferGeometry;
      switch (t) {
        case GEOM.PLANE:
          geo = new THREE.PlaneGeometry(sz[0] > 0 ? sz[0] * 2 : 400, sz[1] > 0 ? sz[1] * 2 : 400);
          break;
        case GEOM.SPHERE:
          geo = new THREE.SphereGeometry(sz[0], 24, 16);
          break;
        case GEOM.CAPSULE:
          geo = new THREE.CapsuleGeometry(sz[0], sz[1] * 2, 8, 16).rotateX(Math.PI / 2);
          break;
        case GEOM.ELLIPSOID:
          geo = new THREE.SphereGeometry(1, 24, 16).scale(sz[0], sz[1], sz[2]);
          break;
        case GEOM.CYLINDER:
          geo = new THREE.CylinderGeometry(sz[0], sz[0], sz[1] * 2, 24).rotateX(Math.PI / 2);
          break;
        case GEOM.BOX:
          geo = new THREE.BoxGeometry(sz[0] * 2, sz[1] * 2, sz[2] * 2);
          break;
        case GEOM.MESH: {
          const m = dataid[i];
          let g = meshCache.get(m);
          if (!g) {
            g = this.meshGeometry(model, m);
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
      const isRobot = rootid[bodyid[i]] === robotRootBody && bodyid[i] !== 0;
      const color =
        matid[i] >= 0
          ? [matRgba[matid[i] * 4], matRgba[matid[i] * 4 + 1], matRgba[matid[i] * 4 + 2], matRgba[matid[i] * 4 + 3]]
          : [rgba[i * 4], rgba[i * 4 + 1], rgba[i * 4 + 2], rgba[i * 4 + 3]];
      if (color[3] === 0) continue;
      const matName = matid[i] >= 0 ? mj.mj_id2name(model, mj.mjtObj.mjOBJ_MATERIAL.value, matid[i]) ?? '' : '';
      const geomName = mj.mj_id2name(model, mj.mjtObj.mjOBJ_GEOM.value, i) ?? '';
      const material = materialFor({ color, matName, geomName, isRobot, type: t, palette, size: sz });
      const mesh = new THREE.Mesh(geo, material);
      mesh.castShadow = t !== GEOM.PLANE && t !== GEOM.HFIELD;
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
    }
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
    // Color by height and slope: lush grass low, dry grass mid, dirt on slopes, rock high.
    const nrm = geo.attributes.normal as THREE.BufferAttribute;
    const colors = new Float32Array(pos.count * 3);
    const grass = new THREE.Color(0x3f6b2a), dry = new THREE.Color(0x7a8a3c), dirt = new THREE.Color(0x6b5139), rock = new THREE.Color(0x7d7a74);
    const tmp = new THREE.Color();
    for (let i = 0; i < pos.count; i++) {
      const slope = 1 - nrm.getZ(i);
      const h = heights[i];
      tmp.copy(grass).lerp(dry, Math.min(1, Math.max(0, (h - 0.25) * 2.5)));
      tmp.lerp(dirt, Math.min(1, Math.max(0, (slope - 0.06) * 6)));
      tmp.lerp(rock, Math.min(1, Math.max(0, (h - 0.7) * 4)));
      colors[i * 3] = tmp.r; colors[i * 3 + 1] = tmp.g; colors[i * 3 + 2] = tmp.b;
    }
    geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
    return geo;
  }

  private clearGeoms(): void {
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
    this.controls.enabled = mode !== 'map';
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
    return this.mode === 'map' ? this.ortho : this.perspective;
  }

  /** Per-frame: follow the robot, move the shadow frustum, draw. */
  render(focus: THREE.Vector3, drag: { anchorWorld: THREE.Vector3; target: THREE.Vector3 } | null): void {
    this.decor?.update?.(this.clock.getElapsedTime());
    if (this.mode === 'follow') {
      const delta = focus.clone().sub(this.lastFocus);
      this.perspective.position.add(delta);
      this.controls.target.add(delta);
      this.lastFocus.copy(focus);
    } else if (this.mode === 'map') {
      this.placeMap(focus);
    }
    if (this.mode !== 'map') this.controls.update();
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
    this.renderer.render(this.scene, this.activeCamera);
  }

  private updateOcclusion(focus: THREE.Vector3): void {
    if (!this.occluders.length) return;
    const now = new Set<THREE.Mesh>();
    if (this.mode !== 'map') {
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
    this.renderer.dispose();
    this.renderer.domElement.remove();
  }
}
