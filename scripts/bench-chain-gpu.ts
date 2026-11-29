/**
 * GPU chain mode vs interpreter mode (src/shaders/fit-eval.wgsl) on random
 * left-deep chains, Node + Dawn:
 *
 *   npx vite-node scripts/bench-chain-gpu.ts [-- --n 16,32,64,128,200 --samples 16384 --iters 100 --jobs 1,8]
 *
 * Prints the wall time of a refineBatch (Adam, all parameters) per chain
 * length, job count and mode.
 */

import { GpuRefiner } from '../src/fit-gpu';
import { parameterize } from '../src/fit/params';
import { randomChain } from '../src/fit/chain-eval';
import { makeRng, type SampleSet } from '../src/fit/samples';

const arg = (name: string, def: string) => {
  const i = process.argv.indexOf(`--${name}`);
  return i >= 0 ? process.argv[i + 1] : def;
};
const ns = arg('n', '16,32,64,128,200').split(',').map(Number);
const N = Number(arg('samples', '16384'));
const iterations = Number(arg('iters', '100'));
const jobCounts = arg('jobs', '1,8').split(',').map(Number);

const { create, globals } = await import('webgpu');
Object.assign(globalThis, globals);
const gpu = create([]);
const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
if (!adapter) throw new Error('no WebGPU adapter');
const device = await adapter.requestDevice({ requiredLimits: { maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize } });
const refiner = new GpuRefiner(device);

const rng = makeRng(11);
const s: SampleSet = {
  x: new Float64Array(N), y: new Float64Array(N), z: new Float64Array(N),
  ref: new Float64Array(N), weight: new Float64Array(N), index: new Uint32Array(N),
};
for (let i = 0; i < N; i++) {
  s.x[i] = rng() * 2 - 1; s.y[i] = rng() * 2 - 1; s.z[i] = rng() * 2 - 1;
  s.ref[i] = Math.hypot(s.x[i], s.y[i], s.z[i]) - 0.6; s.weight[i] = 1; s.index[i] = i;
}
const gs = refiner.uploadSamples(s);

for (const n of ns) {
  for (const smooth of [0, 1]) {
    const { param, raw } = parameterize(randomChain(n, { seed: n, subtract: 0.2, smooth }));
    for (const J of jobCounts) {
      const row: Record<string, unknown> = { n, smooth, jobs: J, params: param.size };
      for (const [mode, chainMinLinks] of [['chain', 2], ['interp', Infinity]] as const) {
        const jobs = (it: number) => Array.from({ length: J }, () => ({ param, raw: Float64Array.from(raw), options: { iterations: it, patience: 1e9 } }));
        try {
          await refiner.refineBatch(jobs(2), gs, { chainMinLinks }); // compile
          const t0 = performance.now();
          const r = await refiner.refineBatch(jobs(iterations), gs, { chainMinLinks });
          row[`${mode}Ms`] = +(performance.now() - t0).toFixed(1);
          row[`${mode}Loss`] = +r[0].loss.toPrecision(5);
        } catch (e) {
          row[`${mode}Ms`] = `error: ${(e as Error).message.slice(0, 80)}`;
        }
      }
      console.log(JSON.stringify(row));
    }
  }
}
device.destroy();
void gpu;
process.exit(0);
