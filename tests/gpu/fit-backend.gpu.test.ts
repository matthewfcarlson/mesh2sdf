import { afterAll, describe, expect, it } from 'vitest';
import * as T from '../../src/rpn/tree';
import { parameterize } from '../../src/fit/params';
import { appendBounds, appendedObjective, evaluateNode, frozenObjective } from '../../src/fit/chain';
import { evaluateFitDense, fitMesh, GRID_FAR_WEIGHT, makeObjective, selectSamples, voxelSizeOf, type FitProgressEvent } from '../../src/fit';
import { computeDistanceFieldCPU } from '../../src/sdf/cpu-distance-field';
import { GpuRefiner, fitMeshGpu } from '../../src/fit-gpu';
import { getNodeGPU, loadSampleMesh, nodeGpuSkipReason, withValidation } from './node-gpu';
import { relErr, syntheticSamples } from './fit-gpu-cases';

const gpu = await getNodeGPU();
if (!gpu) console.warn(`[gpu tests] skipping fit backend: ${nodeGpuSkipReason}`);
afterAll(() => gpu?.device.destroy());

describe.skipIf(!gpu)('GPU frozen-outer jobs and fitMeshGpu', () => {
  const refiner = gpu ? new GpuRefiner(gpu.device) : null!;
  const samples = syntheticSamples(2500, 5);
  const gs = gpu ? refiner.uploadSamples(samples) : null!;
  const base = T.union(T.translate(T.sphere(0.45), 0.25, 0, 0), T.translate(T.box(0.3, 0.2, 0.3), -0.3, 0.1, 0));
  const node = T.translate(T.rotateAxisAngle(T.cylinder(0.2, 0.5), 1, 0, 0.3, 0.6), -0.1, 0.2, 0.05);
  const bv = evaluateNode(base, samples);

  it.each(['union', 'subtract'] as const)('clamp outer (%s) matches frozenObjective: values, loss, gradient', async (op) => {
    const b = appendBounds(bv, op, samples.x.length);
    const { param, raw } = parameterize(node);
    const g = new Float64Array(param.size);
    const L = frozenObjective(param, samples, b, { negative: 2 }).f(Float64Array.from(raw), g);
    const outer = { mode: 'clamp' as const, sign: b.sign, lo: b.lo, hi: b.hi };
    const job = { param, raw, outer, options: { asymmetry: { negative: 2 } } };
    const [[d], [lg]] = await withValidation(gpu!.device, async () => [await refiner.evaluate([job], gs), await refiner.lossAndGrad([job], gs)] as const);
    expect(relErr(d, evaluateNode(op === 'union' ? T.union(base, node) : T.subtract(base, node), samples), 1)).toBeLessThan(2e-6);
    expect(Math.abs(lg.loss - L) / L).toBeLessThan(1e-4);
    expect(relErr(lg.grad, g)).toBeLessThan(1e-4);
  });

  it.each(['smoothUnion', 'smoothSubtract'] as const)('smooth outer (%s) matches appendedObjective', async (mode) => {
    const { param, raw } = parameterize(node);
    const k = 0.15;
    const g = new Float64Array(param.size);
    const L = appendedObjective(param, samples, bv, mode === 'smoothUnion' ? 'union' : 'subtract', k)(Float64Array.from(raw), g);
    const [lg] = await withValidation(gpu!.device, () => refiner.lossAndGrad([{ param, raw, outer: { mode, base: bv, k } }], gs));
    expect(Math.abs(lg.loss - L) / L).toBeLessThan(1e-4);
    expect(relErr(lg.grad, g)).toBeLessThan(1e-4);
  });

  it('batchAbort stops the jobs it selects at the given iteration', async () => {
    const { param, raw } = parameterize(node);
    const jobs = [0, 1, 2].map(() => ({ param, raw }));
    let seen: Float64Array | null = null;
    const res = await refiner.refineBatch(jobs, gs, {
      iterations: 40, batchAbort: { iteration: 10, decide: (l) => { seen = l; return [false, true, false]; } },
    });
    expect(seen![0]).toBeCloseTo(res[0].history[10], 6);
    expect(res[1].iterations).toBe(11);
    expect(res[0].iterations).toBe(40);
  });

  // Same primitive kind and quality as the CPU on the single-primitive sample meshes.
  it.each([['cube', 'box'], ['sphere', 'sphere'], ['torus', 'torus']])('%s.obj -> one %s, like the CPU', async (name, kind) => {
    const field = computeDistanceFieldCPU(loadSampleMesh(name), { resolution: 24 });
    const vs = voxelSizeOf(field);
    const cpu = fitMesh(field);
    const r = await withValidation(gpu!.device, () => fitMeshGpu(refiner, field));
    expect(r.backend).toBe('gpu');
    expect(r.primitiveCount).toBe(1);
    expect(r.history[0].kind.startsWith(kind)).toBe(true);
    expect(r.history[0].kind).toBe(cpu.history[0].kind);
    expect(Math.sqrt(r.loss) / vs).toBeLessThan(Math.sqrt(cpu.loss) / vs + 0.01);
  });

  it('suzanne 32^3, 12 primitives: CPU-comparable loss, mirrored pairs, progress events, cancel', async () => {
    const field = computeDistanceFieldCPU(loadSampleMesh('suzanne'), { resolution: 32 });
    const vs = voxelSizeOf(field);
    const events: FitProgressEvent[] = [];
    const r = await fitMeshGpu(refiner, field, { maxPrimitives: 12, onProgress: (e) => events.push(e) });
    // CPU (seed 1): weighted RMS 0.288 voxel at farWeight 1 (lower at the default GRID_FAR_WEIGHT)
    expect(Math.sqrt(r.loss) / vs).toBeLessThan(0.33);
    expect(r.primitiveCount).toBe(12);
    expect(r.history.some((h) => h.kind.endsWith(':pair'))).toBe(true);
    expect(events.at(-1)!.type).toBe('done');
    expect(new Set(events.map((e) => e.type))).toEqual(new Set(['depth', 'candidate', 'stage', 'extend', 'done']));
    // the reported loss is re-scored in f64
    const { param, raw } = parameterize(r.tree);
    expect(r.loss).toBeCloseTo(makeObjective(param, selectSamples(field, { farWeight: GRID_FAR_WEIGHT })).distanceLoss(raw), 10);
    // cancel between batches
    const ac = new AbortController();
    const p = fitMeshGpu(refiner, field, { maxPrimitives: 12, signal: ac.signal, onBatch: () => ac.abort() });
    await expect(p).rejects.toMatchObject({ name: 'AbortError' });
  });

  it.each([['cube', 'box'], ['sphere', 'sphere']])('%s.obj on hybrid mesh samples -> one %s', async (name, kind) => {
    const mesh = loadSampleMesh(name);
    const field = computeDistanceFieldCPU(mesh, { resolution: 24 });
    const r = await withValidation(gpu!.device, () => fitMeshGpu(refiner, field, { mesh, sampling: 'hybrid' }));
    expect(r.backend).toBe('gpu');
    expect(r.sampling).toBe('hybrid');
    expect(r.primitiveCount).toBe(1);
    expect(r.history[0].kind.startsWith(kind)).toBe(true);
  });

  it('suzanne 32^3, 12 primitives on hybrid samples: dense error like the grid fit', async () => {
    const mesh = loadSampleMesh('suzanne');
    const field = computeDistanceFieldCPU(mesh, { resolution: 32 });
    const r = await fitMeshGpu(refiner, field, { maxPrimitives: 12, mesh, sampling: { mode: 'hybrid', seed: 2 } });
    expect(r.primitiveCount).toBe(12);
    const d = evaluateFitDense(mesh, r.tree, { surfacePoints: 50000, gridResolution: 96, normalPoints: 5000 });
    // grid fits (GPU, 3 seeds): chamfer 0.23-0.26 vox32
    expect(d.chamfer / d.vox32).toBeLessThan(0.32);
    // the reported loss is re-scored in f64 on the mesh samples
    expect(r.sampleCount).toBeGreaterThan(4000);
  });

  it('normal term falls back to the CPU', async () => {
    const field = computeDistanceFieldCPU(loadSampleMesh('sphere'), { resolution: 16 });
    const r = await fitMeshGpu(refiner, field, { normalWeight: 0.5, maxPrimitives: 1 });
    expect(r.backend).toBe('cpu');
    expect(r.primitiveCount).toBe(1);
  });

  it('initialTree continuation and coarse-to-fine run on the GPU', async () => {
    const field = computeDistanceFieldCPU(loadSampleMesh('suzanne'), { resolution: 32 });
    const vs = voxelSizeOf(field);
    const c2f = await fitMeshGpu(refiner, field, { maxPrimitives: 8, coarseToFine: 0.5 });
    expect(c2f.primitiveCount).toBeGreaterThan(4);
    const cont = await fitMeshGpu(refiner, field, { maxPrimitives: 10, initialTree: c2f.tree, initialHistory: c2f.history });
    expect(cont.primitiveCount).toBeGreaterThanOrEqual(c2f.primitiveCount);
    expect(Math.sqrt(cont.loss) / vs).toBeLessThanOrEqual(Math.sqrt(c2f.loss) / vs + 1e-3);
  });

  it('anneal stage on the GPU: deterministic, never worse in energy, valid tree within the budget', async () => {
    const field = computeDistanceFieldCPU(loadSampleMesh('suzanne'), { resolution: 24 });
    const vs = voxelSizeOf(field);
    const base = { maxPrimitives: 8, extendSmooth: 0 };
    const anneal = { iterations: 4, chains: 3, proposals: 4, seed: 2 };
    const g = await fitMeshGpu(refiner, field, base);
    const events: FitProgressEvent[] = [];
    const a = await withValidation(gpu!.device, () => fitMeshGpu(refiner, field, { ...base, anneal, onProgress: (e) => events.push(e) }));
    const b = await fitMeshGpu(refiner, field, { ...base, anneal });
    expect(a.tree).toEqual(b.tree);
    const E = (r: { loss: number; primitiveCount: number }) => r.loss / vs ** 2 + 2e-4 * r.primitiveCount;
    expect(E(a)).toBeLessThanOrEqual(E(g) * (1 + 1e-5));
    expect(a.primitiveCount).toBeLessThanOrEqual(8);
    expect(a.encoded.maxValueDepth).toBeLessThanOrEqual(16);
    expect(events.filter((e) => e.type === 'anneal').length).toBe(4);
    // cancel during the anneal stage
    const ac = new AbortController();
    const p = fitMeshGpu(refiner, field, { ...base, anneal: { ...anneal, iterations: 50 }, signal: ac.signal, onProgress: (e) => { if (e.type === 'anneal') ac.abort(); } });
    await expect(p).rejects.toMatchObject({ name: 'AbortError' });
  });
});
