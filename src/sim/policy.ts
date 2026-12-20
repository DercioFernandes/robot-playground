import * as ort from 'onnxruntime-web/wasm';
import ortWasm from 'onnxruntime-web/ort-wasm-simd-threaded.wasm?url';
import ortMjs from 'onnxruntime-web/ort-wasm-simd-threaded.mjs?url';
import type { PolicyConfig } from './types';

// Single-threaded wasm: GitHub Pages cannot send COOP/COEP headers, and these MLPs
// run in well under a millisecond anyway.
ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = { wasm: ortWasm, mjs: ortMjs };

/** ONNX policy wrapper: one session, one in-flight run at a time. */
export class OnnxPolicy {
  private constructor(
    readonly cfg: PolicyConfig,
    private readonly session: ort.InferenceSession,
  ) {}

  static async load(onnxUrl: string, cfg: PolicyConfig): Promise<OnnxPolicy> {
    const bytes = new Uint8Array(await (await fetch(onnxUrl)).arrayBuffer());
    const session = await ort.InferenceSession.create(bytes, {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'all',
    });
    if (!session.inputNames.includes(cfg.input_name)) {
      throw new Error(`Policy input "${cfg.input_name}" not found (has ${session.inputNames.join(', ')})`);
    }
    return new OnnxPolicy(cfg, session);
  }

  async run(obs: Float32Array): Promise<Float32Array> {
    const input = new ort.Tensor('float32', obs, [1, this.cfg.obs_dim]);
    const out = await this.session.run({ [this.cfg.input_name]: input });
    const t = out[this.cfg.output_name] ?? out[this.session.outputNames[0]];
    const data = t.data as Float32Array;
    if (data.length !== this.cfg.action_dim) {
      throw new Error(`Policy output size ${data.length} != action_dim ${this.cfg.action_dim}`);
    }
    return data;
  }

  dispose(): void {
    void this.session.release();
  }
}
