import loadMujoco from '@mujoco/mujoco';
import type { MainModule, MjData, MjModel } from '@mujoco/mujoco';
import type { DecorItem } from '../render/decor';
import type { SceneLighting } from '../render/SceneRenderer';

export type Mujoco = MainModule;
export type { MjData, MjModel };

let modulePromise: Promise<Mujoco> | null = null;

/** Load the MuJoCo WASM module once per page (single-threaded build; GitHub Pages has no COOP/COEP). */
export function getMujoco(): Promise<Mujoco> {
  modulePromise ??= loadMujoco();
  return modulePromise;
}

export function baseUrl(path: string): string {
  return `${import.meta.env.BASE_URL}${path.replace(/^\//, '')}`;
}

async function fetchBytes(url: string, signal?: AbortSignal): Promise<Uint8Array> {
  const res = await fetch(url, { signal });
  if (!res.ok) throw new Error(`Failed to fetch ${url}: ${res.status}`);
  return new Uint8Array(await res.arrayBuffer());
}

/** Lighting fields (lights, exposure, sun, sky, ambient) are documented in docs/SCENE_CONTRACT.md. */
export interface SceneManifest extends SceneLighting {
  id: string;
  mjcf: string;
  /** Extra files the MJCF references, relative to the scene folder (heightfields, textures). */
  assets: string[];
  /** Optional per-robot spawn override, keyed by robot id. */
  spawn?: Record<string, { pos: [number, number, number]; yaw?: number }>;
  /** Optional visual-only glTF props (not simulated). */
  props?: ScenePropConfig[];
  /** Region/waypoint file for navigation (see docs/ARCHITECTURE.md). */
  regions?: string;
  /** Hide geoms named `${prefix}*` and props on `floor` while the robot is below `showAboveZ`. */
  cutaway?: { prefix: string; floor: string; showAboveZ: number };
  /** Follow-camera framing for this scene. */
  camera?: { distance: number; height: number };
  /** Visual-only decoration (grass, flowers, bushes...). See src/render/decor.ts. */
  decor?: DecorItem[];
}

export interface ScenePropConfig {
  url: string;
  pos: [number, number, number];
  yaw?: number;
  scale?: number;
  /** Floor id (for the cutaway view). */
  floor?: string;
}

export interface RobotManifest {
  id: string;
  /** Mesh file names in public/sim/robots/<id>/<id>/ */
  meshes: string[];
}

export interface LoadedModel {
  model: MjModel;
  data: MjData;
  scene: SceneManifest;
  /** Total bytes downloaded (for the loading UI). */
  bytes: number;
}

/**
 * Build one MuJoCo model from a scene + robot, mirroring tools/model-prep/verify_policy.py:
 * the VFS holds scene.xml, robot.xml (included by the scene), robot meshes under
 * "<robot>/", and scene assets under their scene-relative paths.
 */
export async function loadSceneModel(
  mj: Mujoco,
  sceneId: string,
  robotId: string,
  onProgress?: (msg: string) => void,
  signal?: AbortSignal,
): Promise<LoadedModel> {
  const sceneRoot = baseUrl(`sim/scenes/${sceneId}/`);
  const robotRoot = baseUrl(`sim/robots/${robotId}/`);
  onProgress?.('Fetching scene');
  const scene: SceneManifest = await (await fetch(`${sceneRoot}scene.json`, { signal })).json();
  const robotManifest: RobotManifest = await (await fetch(`${robotRoot}manifest.json`, { signal })).json();

  const files: [string, string][] = [
    ['scene.xml', `${sceneRoot}${scene.mjcf}`],
    ['robot.xml', `${robotRoot}robot.xml`],
    ...robotManifest.meshes.map((m): [string, string] => [`${robotId}/${m}`, `${robotRoot}${robotId}/${m}`]),
    ...scene.assets.map((a): [string, string] => [a, `${sceneRoot}${a}`]),
  ];
  let done = 0;
  let bytes = 0;
  const blobs = await Promise.all(
    files.map(async ([path, url]) => {
      const b = await fetchBytes(url, signal);
      done++;
      bytes += b.byteLength;
      onProgress?.(`Downloading assets ${done}/${files.length}`);
      return [path, b] as const;
    }),
  );

  onProgress?.('Compiling physics model');
  const vfs = new mj.MjVFS();
  try {
    for (const [path, b] of blobs) vfs.addBuffer(path, b);
    const xml = new TextDecoder().decode(blobs[0][1]);
    const model = mj.MjModel.from_xml_string(xml, vfs);
    const data = new mj.MjData(model);
    return { model, data, scene, bytes };
  } finally {
    vfs.delete();
  }
}
