/**
 * Saved maps (built by the robots' own SLAM, see tools/map-drive.js):
 * public/sim/maps.json lists them; each is maps/<robot>-<floor>.png + .json in
 * the scene folder, in the ROS map_server style.
 */
import { baseUrl } from '../sim/mujoco';
import { OccupancyGrid, type MapMeta } from './grid';

export type MapIndex = Record<string, Record<string, string[]>>;

let indexPromise: Promise<MapIndex> | null = null;

export function loadMapIndex(): Promise<MapIndex> {
  indexPromise ??= fetch(baseUrl('sim/maps.json'))
    .then((r) => (r.ok ? (r.json() as Promise<MapIndex>) : {}))
    .catch(() => ({}));
  return indexPromise;
}

export interface SavedMap {
  meta: MapMeta;
  grid: OccupancyGrid;
  /** The map image, for drawing. */
  image: ImageBitmap;
}

const cache = new Map<string, Promise<SavedMap | null>>();

export function loadMap(scene: string, robot: string, floor: string): Promise<SavedMap | null> {
  const key = `${scene}/${robot}-${floor}`;
  let p = cache.get(key);
  if (!p) {
    p = (async () => {
      const idx = await loadMapIndex();
      if (!idx[scene]?.[robot]?.includes(floor)) return null;
      const dir = `sim/scenes/${scene}/maps/`;
      const meta = (await (await fetch(baseUrl(`${dir}${robot}-${floor}.json`))).json()) as MapMeta;
      if (meta.format !== 'robot-playground/map@1') throw new Error(`Unknown map format ${meta.format}`);
      const blob = await (await fetch(baseUrl(dir + meta.image))).blob();
      const image = await createImageBitmap(blob);
      const cv = new OffscreenCanvas(image.width, image.height);
      const ctx = cv.getContext('2d')!;
      ctx.drawImage(image, 0, 0);
      const px = ctx.getImageData(0, 0, image.width, image.height).data;
      return { meta, grid: OccupancyGrid.fromImage(px, meta), image };
    })().catch((e) => {
      console.warn('map load failed', key, e);
      return null;
    });
    cache.set(key, p);
  }
  return p;
}
