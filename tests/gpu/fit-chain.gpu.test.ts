/**
 * GPU chain mode (fit-eval.wgsl: per-link tape, bounding-sphere culling,
 * streaming backward, per-link workgroup reduction) against the CPU
 * BatchEvaluator on long left-deep chains: hard / smooth / mixed ops,
 * mirrored-pair-like links, every loss shape, up to 200 links.
 */
import { afterAll, describe, expect, it } from 'vitest';
import { BatchEvaluator, compileProgram } from '../../src/fit/program';
import { parameterize } from '../../src/fit/params';
import { adam, refine, stepScaleFor } from '../../src/fit/optimize';
import { normalizeRaw } from '../../src/fit/params';
import { GpuRefiner, refineOnGpu } from '../../src/fit-gpu';
import { randomChain } from '../../src/fit/chain-eval';
import { getNodeGPU, nodeGpuSkipReason, withValidation } from './node-gpu';
import { ASYMMETRIES, relErr, syntheticSamples } from './fit-gpu-cases';

const gpu = await getNodeGPU();
if (!gpu) console.warn(`[gpu tests] skipping chain-mode parity: ${nodeGpuSkipReason}`);
afterAll(() => gpu?.device.destroy());

const samples = syntheticSamples(4000, 9);
const worst = { dist: 0, loss: 0, grad: 0 };
afterAll(() => void (gpu && console.log('[chain-mode parity] worst relative errors', JSON.stringify(worst))));

describe.skipIf(!gpu)('GPU chain mode vs CPU BatchEvaluator', () => {
  const refiner = gpu ? new GpuRefiner(gpu.device) : null!;
  const gs = gpu ? refiner.uploadSamples(samples) : null!;

  const cases: [string, number, Parameters<typeof randomChain>[1]][] = [
    ['hard union 16', 16, { subtract: 0, smooth: 0 }],
    ['hard mixed 64', 64, { subtract: 0.25, smooth: 0 }],
    ['smooth mixed 64', 64, { subtract: 0.25, smooth: 1 }],
    ['half smooth 128', 128, { subtract: 0.2, smooth: 0.5, intersect: 0.05 }],
    ['hard mixed 200', 200, { subtract: 0.2, smooth: 0 }],
    ['smooth 200', 200, { subtract: 0.15, smooth: 1 }],
    ['extra kinds hard 64', 64, { subtract: 0.25, smooth: 0, extraKinds: true }],
    ['extra kinds smooth 96', 96, { subtract: 0.2, smooth: 1, extraKinds: true }],
    ['sharp kinds hard 64', 64, { subtract: 0.25, smooth: 0, extraKinds: true, sharpKinds: true }],
    ['sharp kinds smooth 96', 96, { subtract: 0.2, smooth: 1, extraKinds: true, sharpKinds: true }],
  ];
  it.each(cases)('forward + gradient parity: %s', async (_name, n, o) => {
    const tree = randomChain(n, { seed: n * 7 + 1, ...o });
    const { param, raw } = parameterize(tree);
    const r32 = Float64Array.from(raw, Math.fround);
    const ev = new BatchEvaluator(compileProgram(param), samples);
    const jobs = Object.values(ASYMMETRIES).map((a) => ({ param, raw: r32, options: { asymmetry: a } }));
    const [dist, lg] = await withValidation(gpu!.device, async () =>
      [await refiner.evaluate(jobs, gs), await refiner.lossAndGrad(jobs, gs, { chainMinLinks: 2 })] as const);
    jobs.forEach((job, k) => {
      const d = ev.forward(job.raw);
      const ed = relErr(dist[k], d, 1);
      const g = new Float64Array(param.size);
      const L = ev.lossAndGrad(job.raw, samples.ref, samples.weight, g, job.options.asymmetry);
      const el = Math.abs(lg[k].loss - L) / L, eg = relErr(lg[k].grad, g);
      worst.dist = Math.max(worst.dist, ed); worst.loss = Math.max(worst.loss, el); worst.grad = Math.max(worst.grad, eg);
      expect(ed).toBeLessThan(2e-6);
      expect(el).toBeLessThan(1e-4);
      expect(eg).toBeLessThan(2e-4);
    });
  });

  it('chain mode and interpreter mode agree; Adam on a 48-link chain matches the CPU refine', async () => {
    const tree = randomChain(48, { seed: 5, subtract: 0.2, smooth: 0.5 });
    const { param, raw } = parameterize(tree);
    const r32 = Float64Array.from(raw, Math.fround);
    const job = [{ param, raw: r32 }];
    const [a] = await refiner.lossAndGrad(job, gs, { chainMinLinks: 2 });
    const [b] = await refiner.lossAndGrad(job, gs, { chainMinLinks: Infinity });
    expect(Math.abs(a.loss - b.loss) / b.loss).toBeLessThan(1e-5);
    expect(relErr(a.grad, b.grad)).toBeLessThan(1e-4);
    const opts = { iterations: 40, lr: 0.01, lengthScale: 1 };
    const cpu = refine({ param, raw: r32 }, samples, opts);
    const [g] = await withValidation(gpu!.device, () => refineOnGpu(refiner, [{ param, raw: r32 }], gs, opts));
    expect(Math.abs(g.loss - cpu.loss) / cpu.loss).toBeLessThan(0.02);
  });

  it('large-job Adam (group per thread, > ADAM_SMALL_MAX_PARAMS parameters) matches the CPU step for step', async () => {
    // Adam's m / sqrt(v) turns round-off-sized gradients into full-size steps
    // of random sign (e.g. the rotation of a sphere link, which has no
    // effect), so the raw vectors are compared only on parameters with a
    // real gradient; hard ops so chain mode keeps every contribution (CMAX).
    const tree = randomChain(160, { seed: 77, subtract: 0.2, smooth: 0 });
    const { param, raw } = parameterize(tree);
    expect(param.size).toBeGreaterThan(1024);
    const x0 = Float64Array.from(raw, Math.fround);
    normalizeRaw(param, x0);
    const mask = Array.from({ length: param.size }, (_, i) => i % 7 !== 3);
    const opts = { iterations: 10, lr: 0.01, mask, lengthScale: 1.3 };
    const ev = new BatchEvaluator(compileProgram(param), samples);
    const cpu = adam((x, g) => ev.lossAndGrad(x, samples.ref, samples.weight, g), x0,
      { ...opts, stepScale: stepScaleFor(param, opts.lengthScale), project: (x) => void normalizeRaw(param, x) });
    const [r] = await withValidation(gpu!.device, () => refiner.refineBatch([{ param, raw: x0 }], gs, opts));
    expect(r.history.length).toBe(cpu.history.length);
    r.history.forEach((L, i) => expect(Math.abs(L - cpu.history[i]) / cpu.history[i]).toBeLessThan(1e-4));
    const g0 = new Float64Array(param.size);
    ev.lossAndGrad(x0, samples.ref, samples.weight, g0);
    const gmax = Math.max(...Array.from(g0, Math.abs));
    const live = Array.from({ length: param.size }, (_, i) => i).filter((i) => Math.abs(g0[i]) > 1e-6 * gmax);
    expect(live.length).toBeGreaterThan(0.3 * param.size);
    expect(relErr(live.map((i) => r.raw[i]), live.map((i) => cpu.x[i]), 1)).toBeLessThan(1e-4);
    // masked scalars stay put (masked quaternion members move with their group's renormalisation, as on the CPU)
    for (const sp of param.specs) if (sp.size === 1 && !mask[sp.index]) expect(r.raw[sp.index]).toBe(Math.fround(x0[sp.index]));
  });
});
