/**
 * Greedy vs greedy + anneal on the GPU backend (Node + Dawn):
 *
 *   npx vite-node scripts/anneal-compare.ts -- --mesh suzanne,teapot,bunny --budget 24 --seeds 1,2,3 \
 *     [--variants greedy,restarts2,anneal1x,anneal2x] [--anneal '{"lambda":2e-4}']
 *
 * Variants: 'greedy' (default options), 'restartsN' (searchRestarts N: the
 * equal-wall-clock greedy baseline), 'annealNx' (anneal with a time budget of
 * N x this seed's greedy time, so the total is (N + 1) x), 'annealI' with
 * --iters (fixed iteration count); combine with '+', e.g. restarts2+anneal1x. Prints JSON lines with the metrics of
 * scripts/fit-compare.ts.
 */

import * as fs from 'node:fs';
import * as path from 'node:path';
import { parseOBJ } from '../src/mesh/obj-loader';
import { computeDistanceFieldCPU } from '../src/sdf/cpu-distance-field';
import { evaluateTreeOnField, makeObjective, parameterize, selectSamples, voxelSizeOf, type AnnealOptions, type FitOptions, type FitResult, type ReferenceField } from '../src/fit';
import { fitMeshGpu, GpuRefiner } from '../src/fit-gpu';

const arg = (name: string, def: string) => {
  const i = process.argv.indexOf(`--${name}`);
  return i >= 0 ? process.argv[i + 1] : def;
};
const meshes = arg('mesh', 'suzanne').split(',');
const res = Number(arg('res', '32'));
const budgets = arg('budget', '24').split(',').map(Number);
const seeds = arg('seeds', '1').split(',').map(Number);
const variants = arg('variants', 'greedy,restarts2,anneal1x,anneal2x').split(',');
const annealBase: AnnealOptions = JSON.parse(arg('anneal', '{}'));

function metrics(field: ReferenceField, r: FitResult) {
  const vs = voxelSizeOf(field);
  const s = selectSamples(field);
  const { param, raw } = parameterize(r.tree);
  const w = Math.sqrt(makeObjective(param, s).distanceLoss(raw)) / vs;
  const m = evaluateTreeOnField(r.tree, field);
  let a = 0, b = 0;
  for (let i = 0; i < m.length; i++) {
    if (Math.abs(field.data[i]) <= 0.5 * vs) a = Math.max(a, Math.abs(m[i]));
    if (Math.abs(m[i]) <= 0.5 * vs) b = Math.max(b, Math.abs(field.data[i]));
  }
  return { w, near: Math.sqrt(r.fieldLoss.nearSurfaceMse) / vs, nmax: r.fieldLoss.nearSurfaceMaxError / vs, haus: Math.max(a, b) / vs, prims: r.primitiveCount };
}

const { create, globals } = await import('webgpu');
Object.assign(globalThis, globals);
const gpu = create([]);
const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
if (!adapter) throw new Error('no WebGPU adapter');
const device = await adapter.requestDevice({ requiredLimits: { maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize, maxBufferSize: adapter.limits.maxBufferSize } });
const refiner = new GpuRefiner(device);
// warm the pipelines
{
  const mesh = parseOBJ(fs.readFileSync(path.resolve(__dirname, '../public/meshes/suzanne.obj'), 'utf-8'));
  await fitMeshGpu(refiner, computeDistanceFieldCPU(mesh, { resolution: 24 }), { maxPrimitives: 6 });
}
for (const name of meshes) {
  const mesh = parseOBJ(fs.readFileSync(path.resolve(__dirname, `../public/meshes/${name}.obj`), 'utf-8'));
  const field = computeDistanceFieldCPU(mesh, { resolution: res });
  for (const budget of budgets) {
    for (const seed of seeds) {
      let greedyMs = 0;
      for (const v of variants) {
        const opts: FitOptions = { maxPrimitives: budget, sampling: { seed } };
        const part = (re: RegExp) => v.split('+').map((x) => re.exec(x)).find((m) => m) ?? null;
        const mr = part(/^restarts(\d+)$/), ma = part(/^anneal(\d+(?:\.\d+)?)x$/), mi = part(/^anneal(\d+)$/);
        if (mr) opts.searchRestarts = Number(mr[1]);
        if (ma) opts.anneal = { ...annealBase, seed, iterations: 10_000, timeBudgetMs: Number(ma[1]) * greedyMs };
        if (mi) opts.anneal = { ...annealBase, seed, iterations: Number(mi[1]) };
        let annealIt = 0, annealAcc = 0, moves = {};
        opts.onProgress = (e) => { if (e.type === 'anneal') { annealIt = e.iteration; annealAcc = e.accepted; moves = e.moves; } };
        const t0 = performance.now();
        const r = await fitMeshGpu(refiner, field, opts);
        const ms = performance.now() - t0;
        if (v === 'greedy') greedyMs = ms;
        const m = metrics(field, r);
        console.log(JSON.stringify({
          name, budget, seed, variant: v, ...Object.fromEntries(Object.entries(m).map(([k, x]) => [k, +x.toFixed(4)])),
          time: +(ms / 1000).toFixed(1), annealIt, annealAcc, moves: process.argv.includes('--moves') ? moves : undefined,
        }));
      }
    }
  }
}
device.destroy();
void gpu;
process.exit(0);
