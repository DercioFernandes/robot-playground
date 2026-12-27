/**
 * Footstep events for the audio layer: a foot that was lifted comes down and stops.
 * Reads foot collision geoms from the sim (presentation only, never fed back to control).
 */
import type { MjData, MjModel, Mujoco } from '../sim/mujoco';
import { SurfaceProbe, type Surface } from './surfaces';

export interface Footstep {
  pos: [number, number, number];
  surface: Surface;
  /** 0..1, from the downward speed just before contact */
  strength: number;
}

interface Foot {
  geoms: number[];
  radius: number;
  z: number;
  vz: number;
  lifted: boolean;
  contactZ: number;
}

// G1: four small capsules per sole; Go2: one sphere per leg
const FOOT_RE = /^(left|right)_foot\d_collision$|^(FL|FR|RL|RR)_foot_collision$/;

export class FootstepDetector {
  private feet: Foot[] = [];
  private probe: SurfaceProbe;

  constructor(
    mj: Mujoco,
    model: MjModel,
    private readonly data: MjData,
  ) {
    this.probe = new SurfaceProbe(mj, model, data);
    const size = model.geom_size as Float64Array;
    const groups = new Map<string, number[]>();
    for (let i = 0; i < model.ngeom; i++) {
      const name = mj.mj_id2name(model, mj.mjtObj.mjOBJ_GEOM.value, i) ?? '';
      const m = FOOT_RE.exec(name);
      if (!m) continue;
      const key = m[1] ?? m[2];
      groups.set(key, [...(groups.get(key) ?? []), i]);
    }
    for (const geoms of groups.values()) {
      this.feet.push({ geoms, radius: size[geoms[0] * 3], z: NaN, vz: 0, lifted: false, contactZ: NaN });
    }
  }

  get footCount(): number {
    return this.feet.length;
  }

  /** Call once per rendered frame; returns the footsteps since the last call. */
  update(dt: number): Footstep[] {
    if (dt <= 0) return [];
    const xpos = this.data.geom_xpos as Float64Array;
    const out: Footstep[] = [];
    for (const f of this.feet) {
      let x = 0, y = 0, bottom = Infinity;
      for (const g of f.geoms) {
        x += xpos[g * 3];
        y += xpos[g * 3 + 1];
        bottom = Math.min(bottom, xpos[g * 3 + 2] - f.radius);
      }
      x /= f.geoms.length;
      y /= f.geoms.length;
      if (Number.isNaN(f.z)) {
        f.z = bottom;
        f.contactZ = bottom;
        continue;
      }
      const vz = (bottom - f.z) / dt;
      if (!f.lifted && bottom > f.contactZ + 0.015) f.lifted = true;
      if (f.lifted && f.vz < -0.1 && vz > -0.03) {
        const under = this.probe.at(x, y, bottom + 0.02);
        const nearGround = !Number.isFinite(under.top) || bottom - under.top < 0.035;
        if (nearGround) {
          out.push({ pos: [x, y, bottom], surface: under.surface, strength: Math.min(1, -f.vz / 1.2) });
          f.lifted = false;
          f.contactZ = bottom;
        }
      }
      if (!f.lifted) f.contactZ = Math.min(f.contactZ, bottom) * 0.9 + bottom * 0.1;
      f.z = bottom;
      f.vz = vz;
    }
    return out;
  }
}
