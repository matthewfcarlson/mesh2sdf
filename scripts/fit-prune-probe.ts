/**
 * Dead-primitive probe: fit (GPU, Node + Dawn) with the given options, then for every link of the final chain
 * remove it (re-linking the chain, see src/fit/prune.ts), and re-score the full tree exactly on the fit's sample
 * set, before and after a brief local refine of its 12 nearest neighbours. Reports how many links are dead
 * (removal raises the loss by < 0.5 %) or harmful (removal lowers it), split by op.
 *
 *   npx vite-node scripts/fit-prune-probe.ts -- --mesh suzanne,teapot,bunny --budget 64,100 --seeds 1 [--res 48] \
 *     [--opts '{"prune":false}'] [--out out/prune-probe.jsonl]
 */
import * as fs from 'node:fs';
import * as path from 'node:path';
import { parseOBJ } from '../src/mesh/obj-loader';
import { computeDistanceFieldCPU } from '../src/sdf/cpu-distance-field';
import { buildBvh } from '../src/sdf/bvh';
import {
  HYBRID_VOLUME_WEIGHT, hybridSampleSet, linkMask, linksToTree, makeObjective, mirrorGroups, parameterize,
  refine, removalCosts, removalNeighbours, resolveMirror, treeToLinks, voxelSizeOf, type FitOptions, type SampleSet,
} from '../src/fit';
import { SURFACE_SAMPLES_BVH_MIN_TRIANGLES } from '../src/fit/surface-samples';
import { nodeSphere, pointsNear } from '../src/fit/chain-eval';
import { fitMeshGpu, GpuRefiner } from '../src/fit-gpu';

const arg = (name: string, def: string) => {
  const i = process.argv.indexOf(`--${name}`);
  return i >= 0 ? process.argv[i + 1] : def;
};
const meshes = arg('mesh', 'suzanne').split(',');
const budgets = arg('budget', '64').split(',').map(Number);
const seeds = arg('seeds', '1').split(',').map(Number);
const RES = Number(arg('res', '48'));
const extra: FitOptions = JSON.parse(arg('opts', '{}'));
const out = arg('out', '');
const DEAD = 0.005;

const { create, globals } = await import('webgpu');
Object.assign(globalThis, globals);
const gpu = create([]);
const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
if (!adapter) throw new Error('no WebGPU adapter');
const device = await adapter.requestDevice({
  requiredLimits: { maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize, maxBufferSize: adapter.limits.maxBufferSize },
});
const refiner = new GpuRefiner(device);

const subset = (s: SampleSet, idx: number[]): SampleSet => {
  const p = <A extends Float64Array | Uint32Array>(a: A): A => {
    const o = new (a.constructor as new (n: number) => A)(idx.length);
    idx.forEach((i, t) => { o[t] = a[i]; });
    return o;
  };
  return { x: p(s.x), y: p(s.y), z: p(s.z), ref: p(s.ref), weight: p(s.weight), index: p(s.index) };
};

for (const name of meshes) {
  const mesh = parseOBJ(fs.readFileSync(path.resolve(__dirname, `../public/meshes/${name}.obj`), 'utf-8'));
  const field = computeDistanceFieldCPU(mesh, { resolution: RES });
  const vs = voxelSizeOf(field);
  const extent = field.bounds.max.x - field.bounds.min.x;
  for (const budget of budgets) for (const seed of seeds) {
    const t0 = performance.now();
    const r = await fitMeshGpu(refiner, field, {
      maxPrimitives: budget, sampling: { mode: 'hybrid', seed }, mesh, symmetry: 'auto', targetLoss: (0.1 * vs) ** 2, ...extra,
    });
    const fitSecs = (performance.now() - t0) / 1000;
    // the fit's full sample set (same construction as fitMeshCore)
    const bvh = mesh.triangleCount >= SURFACE_SAMPLES_BVH_MIN_TRIANGLES ? buildBvh(mesh) : undefined;
    const samples = hybridSampleSet(mesh, field, { seed, band: 2 * vs, bounds: field.bounds, voxelSize: vs, bvh });
    for (let i = 0; i < samples.weight.length; i++) if (samples.kind[i] === 1) samples.weight[i] *= HYBRID_VOLUME_WEIGHT;
    const links = treeToLinks(r.tree)!;
    const { param, raw } = parameterize(r.tree);
    const L0 = makeObjective(param, samples).distanceLoss(raw);
    const singles = links.map((_, i) => [i]);
    const { costs, model } = removalCosts({ tree: r.tree, param, raw, loss: L0, distanceLoss: L0, history: [] }, links, singles, samples);
    const rows = costs.map((c) => {
      const i = c.group[0];
      const raw0 = c.delta / L0;
      let refined = raw0;
      if (raw0 < 0.03) {
        const neigh = removalNeighbours(links, c.removal, 12);
        const idx = pointsNear(samples, model, [...c.removal.removed.map((j) => nodeSphere(links[j].node)), ...neigh.map((j) => nodeSphere(c.removal.links[j].node))], 4 * vs);
        const tree = linksToTree(c.removal.links);
        const rr = refine(tree, subset(samples, idx), { mask: linkMask(c.removal.links, neigh), iterations: 100, lr: 0.02, lengthScale: extent, patience: 30, tolerance: 1e-4 });
        const { param: p2, raw: r2 } = parameterize(rr.tree);
        const L = makeObjective(p2, samples).distanceLoss(r2);
        refined = Math.min(raw0, (L - L0) / L0);
      }
      return { i, op: links[i].op, smooth: links[i].k > 0, removed: c.removal.removed.length, raw: raw0, refined };
    });
    const groups = mirrorGroups(links, resolveMirror(field, 'auto'), 1.5 * vs);
    const stat = (op: string) => {
      const rs = rows.filter((x) => x.op === op);
      return {
        n: rs.length, deadRaw: rs.filter((x) => x.raw < DEAD).length, dead: rs.filter((x) => x.refined < DEAD).length,
        harmfulRaw: rs.filter((x) => x.raw < 0).length, harmful: rs.filter((x) => x.refined < 0).length,
        under01: rs.filter((x) => x.refined < 0.001).length,
      };
    };
    const line = {
      mesh: name, budget, seed, prims: r.primitiveCount, fitSecs: +fitSecs.toFixed(1), loss: L0,
      pairs: groups.filter((g) => g.length === 2).length, union: stat('union'), subtract: stat('subtract'),
      cheapest: rows.slice().sort((a, b) => a.refined - b.refined).slice(0, 8).map((x) => [x.i, x.op, +(100 * x.raw).toFixed(3), +(100 * x.refined).toFixed(3)]),
    };
    console.log(JSON.stringify(line));
    if (out) fs.appendFileSync(out, JSON.stringify({ ...line, rows }) + '\n');
  }
}
device.destroy();
process.exit(0);
