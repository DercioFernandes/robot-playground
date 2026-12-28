/**
 * Building shell (decor kind "shell"): a visual-only glTF (roofs, upper-floor facade, eaves) that is
 * drawn while the camera looks at the building from outside and disappears as soon as the camera looks
 * into its footprint, so the interior stays visible from above (dollhouse view) like a roofless scene.
 *
 *   { "kind": "shell", "url": "shell/shell.gltf", "footprint": [[x, y], ...], "z": 1.0, "margin": 0.8 }
 *
 * Rule, evaluated per camera every frame: cast the camera's centre ray onto the plane z = `z`; if it hits
 * inside the footprint (grown by `margin`), the shell is hidden (fragments discarded through a shared
 * uniform, so no material or draw-list changes). The robot's eye camera looks out horizontally from
 * outside and sees the roofs; looking around inside the house it hides them, so give each floor its own
 * downward-facing ceiling planes in the MJCF. The glTF is authored like scene props (y up, metres) and
 * placed at the origin. Faces that sit in front of MJCF walls should be single-sided, facing outward.
 */
import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import type { DecorContext, DecorItem, DecorPart } from './types';
import { pointInPolygon, type Vec2 } from './util';

function segDist2(px: number, py: number, ax: number, ay: number, bx: number, by: number): number {
  const dx = bx - ax, dy = by - ay;
  const l2 = dx * dx + dy * dy || 1;
  const t = Math.max(0, Math.min(1, ((px - ax) * dx + (py - ay) * dy) / l2));
  const qx = ax + t * dx - px, qy = ay + t * dy - py;
  return qx * qx + qy * qy;
}

export function buildShells(items: DecorItem[], ctx: DecorContext): DecorPart | null {
  if (!items.length) return null;
  const group = new THREE.Group();
  group.name = 'shells';
  const disposables: { dispose: () => void }[] = [];
  let alive = true;
  const loader = new GLTFLoader();
  const inv = new THREE.Matrix4();
  const o = new THREE.Vector3();
  const d = new THREE.Vector3();

  for (const item of items) {
    if (typeof item.url !== 'string') continue;
    const fp = (Array.isArray(item.footprint) ? item.footprint : []) as Vec2[];
    const zRef = typeof item.z === 'number' ? item.z : 1.0;
    const m2 = (typeof item.margin === 'number' ? item.margin : 0.8) ** 2;
    const hide = { value: 0 };
    const holder = new THREE.Group();
    holder.name = `shell:${item.url}`;
    group.add(holder);

    const looksInside = (camera: THREE.Camera): boolean => {
      if (!fp.length) return false;
      inv.copy(holder.matrixWorld).invert();
      camera.getWorldPosition(o).applyMatrix4(inv);
      camera.getWorldDirection(d).transformDirection(inv);
      // top-down map (orthographic): always show the floors, never the roofs
      if ((camera as THREE.OrthographicCamera).isOrthographicCamera) return true;
      if (d.z > -0.05) return false;
      const t = (zRef - o.z) / d.z;
      if (t < 0) return false;
      const x = o.x + d.x * t, y = o.y + d.y * t;
      if (pointInPolygon(x, y, fp)) return true;
      for (let i = 0; i < fp.length; i++) {
        const a = fp[i], b = fp[(i + 1) % fp.length];
        if (segDist2(x, y, a[0], a[1], b[0], b[1]) < m2) return true;
      }
      return false;
    };

    loader.loadAsync(ctx.url(`sim/scenes/${ctx.sceneId}/${item.url}`)).then(
      (gltf) => {
        if (!alive) return;
        const obj = gltf.scene;
        obj.rotation.x = Math.PI / 2; // glTF y-up -> MuJoCo z-up root
        const patched = new Set<THREE.Material>();
        obj.traverse((n) => {
          const mesh = n as THREE.Mesh;
          if (!mesh.isMesh) return;
          mesh.castShadow = true;
          mesh.receiveShadow = true;
          const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
          for (const mat of mats) {
            disposables.push(mat);
            if (patched.has(mat)) continue;
            patched.add(mat);
            mat.onBeforeCompile = (shader) => {
              shader.uniforms.uShellHide = hide;
              shader.fragmentShader = 'uniform float uShellHide;\n' + shader.fragmentShader.replace(
                'void main() {',
                'void main() {\n  if (uShellHide > 0.5) discard;',
              );
            };
            mat.customProgramCacheKey = () => 'shell-hide';
          }
          disposables.push(mesh.geometry);
          mesh.onBeforeRender = (_r, _s, camera) => {
            hide.value = looksInside(camera) ? 1 : 0;
          };
        });
        holder.add(obj);
      },
      (e) => console.warn('decor shell', item.url, e),
    );
  }
  return {
    object: group,
    triangles: 0,
    dispose: () => {
      alive = false;
      for (const x of disposables) x.dispose();
      disposables.length = 0;
    },
  };
}
