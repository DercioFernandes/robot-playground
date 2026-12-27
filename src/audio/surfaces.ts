/**
 * Which floor is under a foot, for footstep sounds. Presentation only: it reads the scene's
 * static geoms (world body) and their material names; nothing here feeds the robot or the
 * controllers.
 */
import type { MjData, MjModel, Mujoco } from '../sim/mujoco';

export type Surface = 'wood' | 'soft' | 'tile' | 'metal' | 'grass' | 'gravel' | 'concrete';

const RULES: [RegExp, Surface][] = [
  [/tatami|carpet|rug|fabric|cloth|mat\b|bath_mat|linen/, 'soft'],
  [/grass|lawn|turf|moss/, 'grass'],
  [/gravel|dirt|soil|mulch|sand|bark/, 'gravel'],
  [/epoxy|concrete|asphalt|paving|kerb|apron/, 'concrete'],
  [/metal|steel|alu|grate|iron|brass|chrome|tread_plate/, 'metal'],
  [/tile|marble|stone|terrazzo|polished|ceramic|granite|porcelain|bath|vinyl/, 'tile'],
  [/wood|oak|veneer|deck|walnut|timber|parquet|bamboo|tatami/, 'wood'],
];

export function surfaceForMaterial(name: string): Surface {
  const n = name.toLowerCase();
  for (const [re, s] of RULES) if (re.test(n)) return s;
  return 'concrete';
}

interface FloorGeom {
  c: [number, number, number];
  /** rows of the world rotation matrix (geom_xmat) */
  r: Float64Array;
  half: [number, number];
  top: number;
  plane: boolean;
  surface: Surface;
}

const GEOM_PLANE = 0;
const GEOM_BOX = 6;

export class SurfaceProbe {
  private floors: FloorGeom[] = [];

  constructor(mj: Mujoco, model: MjModel, data: MjData) {
    const type = model.geom_type as Int32Array;
    const size = model.geom_size as Float64Array;
    const body = model.geom_bodyid as Int32Array;
    const matid = model.geom_matid as Int32Array;
    const xpos = data.geom_xpos as Float64Array;
    const xmat = data.geom_xmat as Float64Array;
    for (let i = 0; i < model.ngeom; i++) {
      if (body[i] !== 0) continue; // robots and other moving bodies
      const t = type[i];
      if (t !== GEOM_BOX && t !== GEOM_PLANE) continue;
      const r = xmat.slice(i * 9, i * 9 + 9);
      if (Math.abs(r[8]) < 0.99) continue; // only level surfaces (local z = world z)
      const mat = matid[i] >= 0 ? (mj.mj_id2name(model, mj.mjtObj.mjOBJ_MATERIAL.value, matid[i]) ?? '') : '';
      if (/collider|glass|mirror/.test(mat) || (mat.startsWith('light_') && !mat.startsWith('light_oak'))) continue; // invisible colliders, glass, emitters (as materials.ts)
      const c: [number, number, number] = [xpos[i * 3], xpos[i * 3 + 1], xpos[i * 3 + 2]];
      const plane = t === GEOM_PLANE;
      if (plane && r[8] < 0) continue; // downward ceilings
      const sx = size[i * 3], sy = size[i * 3 + 1], sz = plane ? 0 : size[i * 3 + 2];
      this.floors.push({
        c,
        r,
        half: plane && sx === 0 ? [1e6, 1e6] : [sx, sy],
        top: c[2] + sz,
        plane,
        surface: surfaceForMaterial(mat),
      });
    }
  }

  /** Surface (and its height) of the highest level face just below (x, y, z). */
  at(x: number, y: number, z: number): { surface: Surface; top: number } {
    let best: FloorGeom | null = null;
    for (const f of this.floors) {
      if (f.top > z + 0.04 || f.top < z - 0.25) continue;
      const dx = x - f.c[0], dy = y - f.c[1];
      // local = R^T (p - c), R row-major
      const lx = f.r[0] * dx + f.r[3] * dy;
      const ly = f.r[1] * dx + f.r[4] * dy;
      if (Math.abs(lx) > f.half[0] || Math.abs(ly) > f.half[1]) continue;
      // highest face wins; on a tie a finish box beats the ground plane
      if (!best || f.top > best.top + 1e-4 || (Math.abs(f.top - best.top) <= 1e-4 && best.plane && !f.plane)) best = f;
    }
    return best ? { surface: best.surface, top: best.top } : { surface: 'concrete', top: -Infinity };
  }
}
