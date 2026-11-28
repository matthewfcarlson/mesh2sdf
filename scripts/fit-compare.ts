/**
 * CPU vs GPU fitMesh comparison (Node + Dawn):
 *
 *   npx vite-node scripts/fit-compare.ts -- --mesh suzanne,teapot,bunny --res 32 --budget 12,24 --seeds 1,2,3 [--backend cpu,gpu]
 *
 * Prints weighted RMS (fixed default sample set), near-surface RMS / max
 * (|ref| <= 2 voxels, full grid), a two-sided surface max ("Hausdorff-like":
 * max |model| where |ref| <= 0.5 voxel and max |ref| where |model| <= 0.5
 * voxel), primitive count and wall time, all distances in fit-grid voxels.
 */

import * as fs from 'node:fs';
import * as path from 'node:path';
import { parseOBJ } from '../src/mesh/obj-loader';
import { computeDistanceFieldCPU } from '../src/sdf/cpu-distance-field';
import { evaluateTreeOnField, fitMesh, makeObjective, parameterize, selectSamples, voxelSizeOf, type FitOptions, type FitResult, type ReferenceField } from '../src/fit';
import { fitMeshGpu, GpuRefiner } from '../src/fit-gpu';

const arg = (name: string, def: string) => {
  const i = process.argv.indexOf(`--${name}`);
  return i >= 0 ? process.argv[i + 1] : def;
};
const meshes = arg('mesh', 'suzanne').split(',');
const res = Number(arg('res', '32'));
const budgets = arg('budget', '12').split(',').map(Number);
const seeds = arg('seeds', '1').split(',').map(Number);
const backends = arg('backend', 'cpu,gpu').split(',');
const extra: FitOptions = JSON.parse(arg('opts', '{}'));

export function metrics(field: ReferenceField, r: FitResult) {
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

let refiner: GpuRefiner | null = null;
let keep: unknown;
if (backends.includes('gpu')) {
  const { create, globals } = await import('webgpu');
  Object.assign(globalThis, globals);
  const gpu = create([]);
  keep = gpu;
  const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw new Error('no WebGPU adapter');
  const device = await adapter.requestDevice({ requiredLimits: { maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize, maxBufferSize: adapter.limits.maxBufferSize } });
  refiner = new GpuRefiner(device);
}
void keep;
for (const name of meshes) {
  const mesh = parseOBJ(fs.readFileSync(path.resolve(__dirname, `../public/meshes/${name}.obj`), 'utf-8'));
  const field = computeDistanceFieldCPU(mesh, { resolution: res });
  for (const budget of budgets) {
    for (const backend of backends) {
      for (const seed of seeds) {
        const opts: FitOptions = { maxPrimitives: budget, sampling: { seed }, ...extra };
        const t0 = performance.now();
        const r = backend === 'gpu' ? await fitMeshGpu(refiner!, field, opts) : fitMesh(field, opts);
        const t = (performance.now() - t0) / 1000;
        const m = metrics(field, r);
        const info = 'batches' in r ? ` batches ${(r as { batches: number }).batches} jobs ${(r as { jobs: number }).jobs}` : '';
        console.log(JSON.stringify({ name, res, budget, backend, seed, ...Object.fromEntries(Object.entries(m).map(([k, v]) => [k, +v.toFixed(4)])), time: +t.toFixed(1) }) + info);
      }
    }
  }
}
process.exit(0);
