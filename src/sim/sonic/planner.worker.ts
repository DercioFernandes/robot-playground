/** Runs the 774 MB SONIC kinematic planner off the main thread (~0.1-0.25 s per plan). */
import * as ort from 'onnxruntime-web/wasm';
import ortWasm from 'onnxruntime-web/ort-wasm-simd-threaded.wasm?url';
import ortMjs from 'onnxruntime-web/ort-wasm-simd-threaded.mjs?url';
import type { PlanRequest } from './core';
import { fetchModel } from './models';

ort.env.wasm.wasmPaths = { wasm: ortWasm, mjs: ortMjs };
// Threads need cross-origin isolation, which GitHub Pages cannot provide on its own.
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, Math.max(1, navigator.hardwareConcurrency >> 1)) : 1;

export type PlannerMessage =
  | { type: 'bytes'; n: number }
  | { type: 'starting' }
  | { type: 'ready' }
  | { type: 'plan'; id: number; qpos: Float32Array; frames: number; ms: number }
  | { type: 'error'; id?: number; message: string };
const post = (m: PlannerMessage, transfer: Transferable[] = []) => (self as unknown as Worker).postMessage(m, transfer);

const f32 = (d: ArrayLike<number>, s: number[]) => new ort.Tensor('float32', Float32Array.from(d), s);
const i64 = (d: number[], s: number[]) => new ort.Tensor('int64', BigInt64Array.from(d, BigInt), s);
let session: ort.InferenceSession | null = null;

async function load(): Promise<void> {
  const bytes = await fetchModel('planner', (n) => post({ type: 'bytes', n }));
  post({ type: 'starting' });
  session = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
  post({ type: 'ready' });
}

async function plan(id: number, r: PlanRequest): Promise<void> {
  const t = performance.now();
  const o = await session!.run({
    context_mujoco_qpos: f32(r.context, [1, 4, 36]),
    target_vel: f32([r.speed], [1]),
    mode: i64([r.mode], [1]),
    movement_direction: f32(r.move, [1, 3]),
    facing_direction: f32(r.face, [1, 3]),
    height: f32([-1], [1]),
    random_seed: i64([1234], [1]),
    has_specific_target: i64([0], [1, 1]),
    specific_target_positions: f32(new Float32Array(12), [1, 4, 3]),
    specific_target_headings: f32(new Float32Array(4), [1, 4]),
    allowed_pred_num_tokens: i64(new Array(11).fill(1), [1, 11]),
  });
  const frames = Number((o.num_pred_frames.data as BigInt64Array)[0]);
  const qpos = (o.mujoco_qpos.data as Float32Array).slice(0, frames * 36);
  if (frames < 2 || frames > 64 || !qpos.every(Number.isFinite)) throw new Error('planner returned an invalid motion');
  post({ type: 'plan', id, qpos, frames, ms: performance.now() - t }, [qpos.buffer]);
}

self.onmessage = (e: MessageEvent<{ type: 'load' } | { type: 'plan'; id: number; req: PlanRequest }>) => {
  const m = e.data;
  const id = m.type === 'plan' ? m.id : undefined;
  (m.type === 'load' ? load() : plan(m.id, m.req)).catch((err: Error) => post({ type: 'error', id, message: err.message }));
};
