/**
 * Sampling-mode benchmark (grid vs surface vs hybrid samples), CPU and/or GPU
 * (Node + Dawn), every fit scored by the same dense mesh-based metric
 * (src/fit/dense-eval.ts) plus the old 32^3 grid weighted RMS:
 *
 *   npx vite-node scripts/fit-sampling-bench.ts -- --mesh suzanne,teapot,bunny --budget 12,24 \
 *     --seeds 1,2,3 --mode grid,surface,hybrid --backend cpu,gpu [--res 32] [--counts 12k] [--out file.jsonl]
 *
 * --res      field resolution(s) of the fit (grid: the sampling grid; surface /
 *            hybrid: only bounds, voxel scale, symmetry)
 * --counts   surface / hybrid sample totals (2/3 shells, 1/3 volume), e.g. 8k,24k,50k;
 *            'default' = 8192 shells + 4096 volume
 * --opts     extra FitOptions JSON (an `anneal` object gets this fit's seed)
 * --far      grid farWeight value(s), e.g. 1,0.3,0.1 (default: the library default)
 * --vw       hybrid volumeWeight value(s), e.g. 1,0.1 (default: the library default)
 * --trees    directory: write each fitted tree as JSON (for scripts/raymarch-safety.ts)
 * Prints one JSON line per fit: distances in 32^3 voxels (vox) and in 1e-3 of
 * the mesh diagonal (pm = per mille). ff* = far-field error per |true
 * distance| bin [0,1), [1,3), [3,8), [8,inf) vox (evaluateFarField): ffAbs mean
 * |m - t|, ffSigned mean m - t, ffOver / ffUnder rates of |m| > |t| + 0.1 vox /
 * |m| < |t| - 0.1 vox; ffMaxOver max |m| - |t| over the volume.
 */

import * as fs from 'node:fs';
import * as path from 'node:path';
import { parseOBJ } from '../src/mesh/obj-loader';
import { computeDistanceFieldCPU } from '../src/sdf/cpu-distance-field';
import { evaluateFitDense, fitMesh, makeObjective, parameterize, selectSamples, voxelSizeOf, type FitOptions, type SampleMode } from '../src/fit';
import { fitMeshGpu, GpuRefiner } from '../src/fit-gpu';

const arg = (name: string, def: string) => {
  const i = process.argv.indexOf(`--${name}`);
  return i >= 0 ? process.argv[i + 1] : def;
};
const meshes = arg('mesh', 'suzanne').split(',');
const resList = arg('res', '32').split(',').map(Number);
const budgets = arg('budget', '12').split(',').map(Number);
const seeds = arg('seeds', '1').split(',').map(Number);
const backends = arg('backend', 'cpu').split(',');
const modes = arg('mode', 'grid,surface,hybrid').split(',') as SampleMode[];
const counts = arg('counts', 'default').split(',');
const extra: FitOptions = JSON.parse(arg('opts', '{}'));
const out = arg('out', '');
const evalRes = Number(arg('evalRes', '128'));
const farList = arg('far', 'default').split(',');
const vwList = arg('vw', 'default').split(',');
const treesDir = arg('trees', '');
if (treesDir) fs.mkdirSync(treesDir, { recursive: true });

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

const r4 = (v: number) => +v.toFixed(4);
for (const name of meshes) {
  const mesh = parseOBJ(fs.readFileSync(path.resolve(__dirname, `../public/meshes/${name}.obj`), 'utf-8'));
  const field32 = computeDistanceFieldCPU(mesh, { resolution: 32 });
  const s32 = selectSamples(field32);
  const vs32 = voxelSizeOf(field32);
  for (const res of resList) {
    const field = res === 32 ? field32 : computeDistanceFieldCPU(mesh, { resolution: res });
    for (const budget of budgets) {
      for (const mode of modes) {
        for (const count of mode === 'grid' ? ['-'] : counts) {
          for (const wt of mode === 'grid' ? farList : mode === 'hybrid' ? vwList : ['default']) {
          for (const backend of backends) {
            for (const seed of seeds) {
              const sampling: Record<string, unknown> = { mode, seed };
              if (mode !== 'grid' && count !== 'default') {
                const total = Number(count.replace(/k$/, '')) * (count.endsWith('k') ? 1000 : 1);
                sampling.surfaceCount = Math.round((2 * total) / 3);
                sampling.volumeCount = Math.round(total / 3);
              }
              if (wt !== 'default') sampling[mode === 'grid' ? 'farWeight' : 'volumeWeight'] = Number(wt);
              const { sampling: extraSampling, ...rest } = extra as FitOptions & { sampling?: Record<string, unknown> };
              const opts: FitOptions = { maxPrimitives: budget, ...rest, sampling: { ...extraSampling, ...sampling, mode, seed }, mesh: mode === 'grid' ? undefined : mesh };
              if (opts.anneal) opts.anneal = { ...opts.anneal, seed };
              const t0 = performance.now();
              const r = backend === 'gpu' ? await fitMeshGpu(refiner!, field, opts) : fitMesh(field, opts);
              const time = (performance.now() - t0) / 1000;
              const { param, raw } = parameterize(r.tree);
              const wrms32 = Math.sqrt(makeObjective(param, s32).distanceLoss(raw)) / vs32;
              const d = evaluateFitDense(mesh, r.tree, { gridResolution: evalRes });
              const vox = (x: number) => r4(x / d.vox32), pm = (x: number) => r4((1000 * x) / d.diag);
              const ff = d.farField!;
              const line = {
                variant: arg('label', ''), name, res, budget, mode, count, weight: wt, backend, seed, prims: r.primitiveCount, samples: r.sampleCount, time: +time.toFixed(1),
                chamferVox: vox(d.chamfer), hausVox: vox(d.hausdorff), haus99Vox: vox(d.hausdorff99),
                m2mMeanVox: vox(d.meshToModel.mean), mod2mMeanVox: vox(d.modelToMesh.mean),
                m2mMaxVox: vox(d.meshToModel.max), mod2mMaxVox: vox(d.modelToMesh.max),
                chamferPm: pm(d.chamfer), hausPm: pm(d.hausdorff),
                normalDeg: r4(d.normalAngleMeanDeg), normalP95Deg: r4(d.normalAngleP95Deg),
                wrms32: r4(wrms32), modelSurfPts: d.modelToMesh.count,
                ffAbs: ff.bins.map((q) => vox(q.meanAbs)), ffSigned: ff.bins.map((q) => vox(q.meanSigned)),
                ffOver: ff.bins.map((q) => r4(q.overRate)), ffUnder: ff.bins.map((q) => r4(q.underRate)),
                ffOverBig: ff.bins.map((q) => r4(q.overRateBig)),
                ffMaxOver: vox(ff.all.maxOver), ffSign: r4(ff.all.signMismatchRate), ffAbsAll: vox(ff.all.meanAbs),
              };
              if (treesDir) fs.writeFileSync(path.join(treesDir, `${name}-${budget}-${mode}-${wt}-${backend}-${seed}${arg('label', '') ? '-' + arg('label', '') : ''}.json`), JSON.stringify(r.tree));
              console.log(JSON.stringify(line));
              if (out) fs.appendFileSync(out, JSON.stringify(line) + '\n');
            }
          }
          }
        }
      }
    }
  }
}
process.exit(0);
