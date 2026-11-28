import { afterAll, describe, expect, it } from 'vitest';
import { BatchEvaluator, compileProgram } from '../../src/fit/program';
import { parameterize } from '../../src/fit/params';
import { adam, refine, stepScaleFor } from '../../src/fit/optimize';
import { normalizeRaw } from '../../src/fit/params';
import * as T from '../../src/rpn/tree';
import { GpuRefiner, readReferenceField, refineOnGpu } from '../../src/fit-gpu';
import { selectSamples } from '../../src/fit/samples';
import { getNodeGPU, nodeGpuSkipReason, withValidation } from './node-gpu';
import { ASYMMETRIES, OPCODE_CASES, perturb, relErr, samplesOfTree, syntheticSamples } from './fit-gpu-cases';

const gpu = await getNodeGPU();
if (!gpu) console.warn(`[gpu tests] skipping fit-gpu parity: ${nodeGpuSkipReason}`);
afterAll(() => gpu?.device.destroy());

const N = 3000;
const samples = syntheticSamples(N);
const worst = { dist: 0, loss: 0, grad: 0, adamRaw: 0 };
afterAll(() => void (gpu && console.log('[fit-gpu parity] worst relative errors', JSON.stringify(worst))));

describe.skipIf(!gpu)('GPU fit evaluator vs CPU BatchEvaluator', () => {
  const refiner = gpu ? new GpuRefiner(gpu.device) : null!;
  const gs = gpu ? refiner.uploadSamples(samples) : null!;

  it.each(Object.keys(OPCODE_CASES))('forward + gradient parity: %s', async (name) => {
    const { param, raw } = parameterize(OPCODE_CASES[name]);
    const ev = new BatchEvaluator(compileProgram(param), samples);
    // the unperturbed start plus random parameter vectors, all in one batch, x every loss shape
    const raws = [raw, ...[1, 2, 3].map((s) => perturb(raw, 0.08, s * 17 + name.length))].map((r) => Float64Array.from(r, Math.fround));
    const shapes = Object.entries(ASYMMETRIES);
    const jobs = raws.flatMap((r) => shapes.map(([, a]) => ({ param, raw: r, options: { asymmetry: a } })));
    const [dist, lg] = await withValidation(gpu!.device, async () => [await refiner.evaluate(jobs, gs), await refiner.lossAndGrad(jobs, gs)] as const);
    jobs.forEach((job, k) => {
      const d = ev.forward(job.raw);
      const ed = relErr(dist[k], d, 1);
      const g = new Float64Array(param.size);
      const L = ev.lossAndGrad(job.raw, samples.ref, samples.weight, g, job.options.asymmetry);
      const el = Math.abs(lg[k].loss - L) / L, eg = relErr(lg[k].grad, g);
      worst.dist = Math.max(worst.dist, ed); worst.loss = Math.max(worst.loss, el); worst.grad = Math.max(worst.grad, eg);
      expect(ed).toBeLessThan(2e-6);
      expect(el).toBeLessThan(1e-4);
      expect(eg).toBeLessThan(1e-4);
    });
  });

  it('heterogeneous batch (different programs, sample sets, masks) and Adam parity', async () => {
    const target = T.translate(T.rotateAxisAngle(T.box(0.45, 0.3, 0.2), 1, 1, 0, 0.6), 0.1, 0.05, -0.1);
    const s2 = samplesOfTree(target, 2500, 11);
    const starts = [
      T.translate(T.rotateAxisAngle(T.box(0.4, 0.35, 0.25), 1, 0.8, 0.1, 0.4), 0.05, 0, 0),
      T.translate(T.sphere(0.4), 0.1, 0, 0),
      T.union(T.translate(T.sphere(0.3), 0.2, 0, 0), T.translate(T.sphere(0.3), -0.2, 0, 0)),
    ];
    const opts = { iterations: 80, lr: 0.03, lengthScale: 1, patience: 25, tolerance: 1e-4 };
    const cpu = starts.map((s) => refine(s, s2, opts));
    const g = await withValidation(gpu!.device, () => refineOnGpu(refiner, starts, s2, opts));
    g.forEach((r, k) => {
      // f32 vs f64 trajectories drift slowly; compare outcomes
      expect(Math.abs(r.loss - cpu[k].loss) / cpu[k].loss).toBeLessThan(0.05);
      const ev = new BatchEvaluator(compileProgram(r.param), s2);
      const Lcpu = ev.lossAndGrad(r.raw, s2.ref, s2.weight);
      expect(Math.abs(Lcpu - r.loss) / Lcpu).toBeLessThan(1e-3);
    });
  });

  it('Adam trajectory matches the CPU step for step (mask, stepScale, asymmetry, quaternion renormalisation)', async () => {
    const tree = OPCODE_CASES.mixed;
    const { param, raw } = parameterize(tree);
    const x0 = Float64Array.from(perturb(raw, 0.05, 99), Math.fround);
    normalizeRaw(param, x0);
    const mask = Array.from({ length: param.size }, (_, i) => i % 5 !== 2);
    const opts = { iterations: 12, lr: 0.01, mask, asymmetry: { negative: 2 }, lengthScale: 1.7 };
    const ev = new BatchEvaluator(compileProgram(param), samples);
    const cpu = adam((x, g) => ev.lossAndGrad(x, samples.ref, samples.weight, g, opts.asymmetry), x0,
      { ...opts, stepScale: stepScaleFor(param, opts.lengthScale), project: (x) => void normalizeRaw(param, x) });
    const [r] = await withValidation(gpu!.device, () => refiner.refineBatch([{ param, raw: x0 }], gs, opts));
    expect(r.iterations).toBe(cpu.iterations);
    expect(r.history.length).toBe(cpu.history.length);
    r.history.forEach((L, i) => expect(Math.abs(L - cpu.history[i]) / cpu.history[i]).toBeLessThan(1e-4));
    const e = relErr(r.raw, cpu.x, 1);
    worst.adamRaw = Math.max(worst.adamRaw, e);
    expect(e).toBeLessThan(1e-4);
    mask.forEach((m, i) => { if (!m) expect(r.raw[i]).toBe(Math.fround(x0[i])); });
  });

  it('patience early stop, abort checkpoints and per-job sample sets', async () => {
    const target = T.translate(T.sphere(0.5), 0.1, 0, 0);
    const sA = samplesOfTree(target, 1200, 21), sB = samplesOfTree(T.box(0.4, 0.3, 0.3), 1700, 22);
    const both = refiner.uploadSamples([sA, sB]);
    const start = parameterize(T.translate(T.sphere(0.45), 0, 0, 0));
    const jobs = [
      { param: start.param, raw: start.raw, samples: 0, options: { patience: 5, tolerance: 0.5 } },
      { param: start.param, raw: start.raw, samples: 1 },
      { param: start.param, raw: start.raw, samples: 1 },
    ];
    const res = await withValidation(gpu!.device, () => refiner.refineBatch(jobs, both, {
      iterations: 60, lr: 0.02, checkEvery: 10, abort: (job, it) => job === 2 && it === 10,
    }));
    const cpu0 = refine(start, sA, { iterations: 60, lr: 0.02, patience: 5, tolerance: 0.5 });
    const cpu1 = refine(start, sB, { iterations: 60, lr: 0.02 });
    expect(res[0].iterations).toBe(cpu0.history.length - 1);
    expect(Math.abs(res[0].loss - cpu0.loss) / cpu0.loss).toBeLessThan(1e-3);
    expect(res[1].iterations).toBe(60);
    expect(Math.abs(res[1].loss - cpu1.loss) / cpu1.loss).toBeLessThan(1e-3);
    // abort fires for iteration 10, seen at the checkpoint after iterations 10..19
    expect(res[2].iterations).toBe(20);
    expect(res[2].history.length).toBe(20);
    both.destroy();
  });

  it('reference field from a GPU texture gives the same samples as the CPU field', async () => {
    const res = 24;
    const data = Float32Array.from({ length: res ** 3 }, (_, i) => {
      const x = i % res, y = Math.floor(i / res) % res, z = Math.floor(i / res / res);
      return Math.hypot(x - 11.5, y - 12, z - 12.5) / res - 0.3;
    });
    const bounds = { min: { x: -1, y: -1, z: -1 }, max: { x: 1, y: 1, z: 1 } };
    const tex = gpu!.device.createTexture({
      size: [res, res, res], format: 'r32float', dimension: '3d',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.COPY_SRC,
    });
    gpu!.device.queue.writeTexture({ texture: tex }, data, { bytesPerRow: res * 4, rowsPerImage: res }, [res, res, res]);
    const field = await withValidation(gpu!.device, () => readReferenceField(gpu!.device, tex, bounds));
    tex.destroy();
    expect(Array.from(field.data)).toEqual(Array.from(data));
    const a = selectSamples(field), b = selectSamples({ data, resolution: res, bounds });
    expect(Array.from(a.index)).toEqual(Array.from(b.index));
  });
});
