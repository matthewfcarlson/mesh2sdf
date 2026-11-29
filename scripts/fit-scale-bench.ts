/**
 * Large-budget scaling benchmark (GPU under Node + Dawn, or CPU): wall time
 * and quality against the primitive count.
 *
 *   npx vite-node scripts/fit-scale-bench.ts -- --mesh suzanne,teapot,bunny --budget 32,64,128 \
 *     --seeds 1,2,3 [--res 32] [--backend gpu] [--mode grid] [--opts '{"scale":{...}}'] [--out f.jsonl] [--dense 1]
 *
 * Prints one JSON line per fit: primitives, wall time, the time at which the
 * fit reached each primitive count (`curve`: [primitives, seconds, loss]),
 * the time per stage, GPU batches / jobs, and (with --dense 1, default) the
 * dense mesh metric of src/fit/dense-eval.ts (Chamfer / Hausdorff in 32^3
 * voxels, mean normal angle in degrees) plus the 32^3 grid weighted RMS.
 */

import * as fs from 'node:fs';
import * as path from 'node:path';
import { parseOBJ } from '../src/mesh/obj-loader';
import { computeDistanceFieldCPU } from '../src/sdf/cpu-distance-field';
import { evaluateFitDense, fitMesh, makeObjective, parameterize, selectSamples, voxelSizeOf, type FitOptions, type FitProgressEvent, type SampleMode } from '../src/fit';
import { fitMeshGpu, GpuRefiner } from '../src/fit-gpu';
import { buildSteps } from '../src/rpn/prefix';

const arg = (name: string, def: string) => {
  const i = process.argv.indexOf(`--${name}`);
  return i >= 0 ? process.argv[i + 1] : def;
};
const meshes = arg('mesh', 'suzanne').split(',');
const resList = arg('res', '32').split(',').map(Number);
const budgets = arg('budget', '32').split(',').map(Number);
const seeds = arg('seeds', '1').split(',').map(Number);
const backend = arg('backend', 'gpu');
const mode = arg('mode', 'grid') as SampleMode;
const extra: FitOptions = JSON.parse(arg('opts', '{}'));
const out = arg('out', '');
const dense = arg('dense', '1') !== '0';
const evalRes = Number(arg('evalRes', '128'));
const verbose = arg('verbose', '0') !== '0';
if (out) fs.mkdirSync(path.dirname(path.resolve(out)), { recursive: true });

let refiner: GpuRefiner | null = null;
let keep: unknown;
if (backend === 'gpu') {
  const { create, globals } = await import('webgpu');
  Object.assign(globalThis, globals);
  const gpu = create([]);
  keep = gpu;
  const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw new Error('no WebGPU adapter');
  const device = await adapter.requestDevice({ requiredLimits: { maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize, maxBufferSize: adapter.limits.maxBufferSize } });
  device.addEventListener?.('uncapturederror', (e: Event) => console.error('GPU error', (e as unknown as { error: { message: string } }).error.message));
  refiner = new GpuRefiner(device);
}
void keep;

const r4 = (v: number) => +v.toFixed(4);
for (const name of meshes) {
  const mesh = parseOBJ(fs.readFileSync(path.resolve(__dirname, `../public/meshes/${name}.obj`), 'utf-8'));
  const field32 = computeDistanceFieldCPU(mesh, { resolution: 32 });
  const s32 = selectSamples(field32);
  const vs32 = voxelSizeOf(field32);
  for (const res of resList) {
    const field = res === 32 ? field32 : computeDistanceFieldCPU(mesh, { resolution: res });
    const vs = voxelSizeOf(field);
    for (const budget of budgets) {
      for (const seed of seeds) {
        const { sampling: extraSampling, ...rest } = extra as FitOptions & { sampling?: Record<string, unknown> };
        const curve: [number, number, number][] = [];
        const stages: Record<string, number> = {};
        let stage = 'search', stageT = performance.now();
        const t0 = performance.now();
        let batchMs = 0, removed = 0;
        const onProgress = (e: FitProgressEvent) => {
          const t = (performance.now() - t0) / 1000;
          if (e.type === 'prune') removed += e.removed;
          if (e.type === 'extend' && e.added > 0) curve.push([e.primitives, +t.toFixed(2), +(Math.sqrt(e.loss) / vs).toFixed(4)]);
          if (e.type === 'stage' || e.type === 'done') {
            const now = performance.now();
            stages[stage] = +(((stages[stage] ?? 0) + (now - stageT) / 1000)).toFixed(2);
            stage = e.type === 'stage' ? e.stage : 'done';
            stageT = now;
          }
          if (verbose && (e.type === 'stage' || e.type === 'prune' || (e.type === 'extend' && (e.primitives % 8 === 0 || e.added === 0)))) console.error(t.toFixed(1), JSON.stringify(e));
        };
        const opts: FitOptions = {
          maxPrimitives: budget, ...rest, sampling: { ...extraSampling, mode, seed }, mesh: mode === 'grid' ? undefined : mesh, onProgress,
        };
        const r = backend === 'gpu'
          ? await fitMeshGpu(refiner!, field, { ...opts, onBatch: (_j, ms) => { batchMs += ms; } })
          : fitMesh(field, opts);
        const time = (performance.now() - t0) / 1000;
        const { param, raw } = parameterize(r.tree);
        const wrms32 = Math.sqrt(makeObjective(param, s32).distanceLoss(raw)) / vs32;
        const line: Record<string, unknown> = {
          variant: arg('label', ''), name, res, budget, mode, backend, seed, prims: r.primitiveCount, removed, time: +time.toFixed(1),
          gpuBatchS: +(batchMs / 1000).toFixed(1), batches: (r as { batches?: number }).batches, jobs: (r as { jobs?: number }).jobs,
          wrms32: r4(wrms32), lossVox: r4(Math.sqrt(r.loss) / vs), stages, curve,
          // primitive kinds in the result
          kinds: buildSteps(r.tree).reduce<Record<string, number>>((m, st) => ({ ...m, [st.primitive.kind]: (m[st.primitive.kind] ?? 0) + 1 }), {}),
        };
        if (dense) {
          const td = performance.now();
          const d = evaluateFitDense(mesh, r.tree, { gridResolution: evalRes, farFieldCells: 0 });
          const vox = (x: number) => r4(x / d.vox32);
          Object.assign(line, { chamferVox: vox(d.chamfer), hausVox: vox(d.hausdorff), haus99Vox: vox(d.hausdorff99), normalDeg: r4(d.normalAngleMeanDeg), denseS: +((performance.now() - td) / 1000).toFixed(1) });
        }
        console.log(JSON.stringify(line));
        if (out) fs.appendFileSync(out, JSON.stringify(line) + '\n');
      }
    }
  }
}
process.exit(0);
