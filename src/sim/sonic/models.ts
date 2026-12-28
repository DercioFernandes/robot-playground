/**
 * SONIC model files. They are too big for the repo (and GitHub's 100 MB file
 * limit), so the browser fetches them from Hugging Face once and keeps them in
 * the Cache API. Pinned to a commit; NVIDIA Open Model License.
 */
const REVISION = '6733128a3d8a523b1418b06bca3cdf61c8b0987f';
const BASE = import.meta.env.VITE_SONIC_MODELS ?? `https://huggingface.co/nvidia/GEAR-SONIC/resolve/${REVISION}`;
const CACHE = 'sonic-models-v1';

export const SONIC_FILES = {
  encoder: { name: 'model_encoder.onnx', bytes: 50_100_513 },
  decoder: { name: 'model_decoder.onnx', bytes: 40_900_688 },
  planner: { name: 'planner_sonic.onnx', bytes: 773_952_989 },
} as const;
export type SonicFile = keyof typeof SONIC_FILES;
export const SONIC_TOTAL_BYTES = Object.values(SONIC_FILES).reduce((a, f) => a + f.bytes, 0);

export async function fetchModel(file: SonicFile, onBytes: (n: number) => void): Promise<Uint8Array> {
  const { name, bytes } = SONIC_FILES[file];
  const url = `${BASE}/${name}`;
  const cache = await globalThis.caches?.open(CACHE).catch(() => undefined);
  const hit = await cache?.match(url);
  if (hit) {
    const buf = new Uint8Array(await hit.arrayBuffer());
    if (buf.byteLength === bytes) {
      onBytes(bytes);
      return buf;
    }
    await cache!.delete(url);
  }
  const res = await fetch(url);
  if (!res.ok || !res.body) throw new Error(`Could not download ${name} (HTTP ${res.status})`);
  // Fill one preallocated buffer: collecting chunks first would double the peak memory.
  const out = new Uint8Array(bytes);
  const reader = res.body.getReader();
  let at = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (at + value.length > bytes) throw new Error(`${name} is larger than expected`);
    out.set(value, at);
    at += value.length;
    onBytes(value.length);
  }
  if (at !== bytes) throw new Error(`${name} download was cut short`);
  // Out of storage is not an error: the next visit downloads again.
  await cache?.put(url, new Response(out)).catch((e) => console.warn('SONIC cache', e));
  return out;
}
