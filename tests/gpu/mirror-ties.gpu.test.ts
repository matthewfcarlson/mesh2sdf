import { afterAll, describe, expect, it } from 'vitest';
import { BatchEvaluator, compileProgram } from '../../src/fit/program';
import { normalizeRaw, parameterize } from '../../src/fit/params';
import { adam, stepScaleFor } from '../../src/fit/optimize';
import { treeToLinks } from '../../src/fit/anneal';
import { mirrorNode, type MirrorPlane } from '../../src/fit/symmetry';
import { mirrorTies, projectTies } from '../../src/fit/mirror-ties';
import { ADAM_SMALL_MAX_PARAMS } from '../../src/fit-gpu/pack';
import { GpuRefiner } from '../../src/fit-gpu';
import { evaluateTree } from '../../src/rpn';
import * as T from '../../src/rpn/tree';
import { getNodeGPU, nodeGpuSkipReason, withValidation } from './node-gpu';
import { perturb, relErr, syntheticSamples } from './fit-gpu-cases';

const gpu = await getNodeGPU();
if (!gpu) console.warn(`[gpu tests] skipping mirror-tie parity: ${nodeGpuSkipReason}`);
afterAll(() => gpu?.device.destroy());

const plane: MirrorPlane = { axis: 0, center: 0.05 };

/** Smooth chain: on-plane body plus `pairs` mirrored ellipsoid pairs. */
function chain(pairs: number): T.SdfNode {
  let t: T.SdfNode = T.translate(T.rotateAxisAngle(T.ellipsoid(0.5, 0.4, 0.35), 0, 1, 0, 0.001), plane.center, 0, 0);
  for (let k = 0; k < pairs; k++) {
    const a = (k * 2.399) % (2 * Math.PI);
    const e = T.translate(T.rotateAxisAngle(T.ellipsoid(0.12 + 0.01 * (k % 5), 0.06, 0.09), 0.3, 1, 0.2 * k, 0.5 + 0.1 * k),
      plane.center + 0.35 + 0.05 * (k % 4), 0.45 * Math.sin(a), 0.45 * Math.cos(a));
    t = T.smoothUnion(T.smoothUnion(t, e, 0.04), mirrorNode(e, plane), 0.04);
  }
  return t;
}

/** Largest mismatch of tied pairs / on-plane links (f32 parameters). */
function tiedMismatch(tree: T.SdfNode, pairs: [number, number][], selfs: number[]): number {
  const links = treeToLinks(tree)!;
  const pts = Array.from({ length: 60 }, (_, i) => [Math.sin(i) * 0.9, Math.cos(1.3 * i) * 0.9, Math.sin(2.1 * i) * 0.9] as [number, number, number]);
  const refl = (p: [number, number, number]): [number, number, number] => [2 * plane.center - p[0], p[1], p[2]];
  let e = 0;
  for (const [i, j] of pairs) {
    const m = mirrorNode(links[i].node, plane);
    for (const p of pts) e = Math.max(e, Math.abs(evaluateTree(links[j].node, p) - evaluateTree(m, p)));
  }
  for (const i of selfs) for (const p of pts) e = Math.max(e, Math.abs(evaluateTree(links[i].node, p) - evaluateTree(links[i].node, refl(p))));
  return e;
}

describe.skipIf(!gpu)('GPU refiner with mirror ties', () => {
  const refiner = gpu ? new GpuRefiner(gpu.device) : null!;
  const samples = syntheticSamples(3000, 41);
  const gs = gpu ? refiner.uploadSamples(samples) : null!;

  it('Adam with ties matches the CPU step for step and keeps pairs mirrored (small kernel)', async () => {
    const { param, raw } = parameterize(chain(3));
    const x0 = Float64Array.from(perturb(raw, 0.01, 5), Math.fround);
    normalizeRaw(param, x0);
    const ties = mirrorTies(param, x0, plane, { tol: 0.1 })!;
    expect(ties.pairs.length).toBe(3);
    projectTies(ties, x0);
    normalizeRaw(param, x0);
    x0.forEach((v, i) => { x0[i] = Math.fround(v); });
    const opts = { iterations: 12, lr: 0.01, lengthScale: 1.5 };
    const ev = new BatchEvaluator(compileProgram(param), samples);
    const cpu = adam((x, g) => ev.lossAndGrad(x, samples.ref, samples.weight, g), x0,
      { ...opts, ties, stepScale: stepScaleFor(param, opts.lengthScale), project: (x) => void normalizeRaw(param, x) });
    const [r] = await withValidation(gpu!.device, () => refiner.refineBatch([{ param, raw: x0, options: { ties } }], gs, opts));
    expect(r.history.length).toBe(cpu.history.length);
    r.history.forEach((L, i) => expect(Math.abs(L - cpu.history[i]) / cpu.history[i]).toBeLessThan(1e-4));
    expect(relErr(r.raw, cpu.x, 1)).toBeLessThan(1e-4);
    const { decode } = await import('../../src/fit/params');
    expect(tiedMismatch(decode(param, r.raw), ties.pairs, ties.selfs)).toBeLessThan(1e-5);
    // without ties the same refine breaks the symmetry
    const [u] = await refiner.refineBatch([{ param, raw: x0 }], gs, opts);
    expect(tiedMismatch(decode(param, u.raw), ties.pairs, ties.selfs)).toBeGreaterThan(1e-3);
  });

  it('large kernel (more than ADAM_SMALL_MAX_PARAMS parameters) keeps ties and matches the CPU loss', async () => {
    const { param, raw } = parameterize(chain(60));
    expect(param.size).toBeGreaterThan(ADAM_SMALL_MAX_PARAMS);
    const x0 = Float64Array.from(perturb(raw, 0.005, 9), Math.fround);
    normalizeRaw(param, x0);
    const ties = mirrorTies(param, x0, plane, { tol: 0.1 })!;
    expect(ties.pairs.length).toBe(60);
    const opts = { iterations: 8, lr: 0.01, lengthScale: 1.5, chainMinLinks: Infinity };
    const ev = new BatchEvaluator(compileProgram(param), samples);
    const cpu = adam((x, g) => ev.lossAndGrad(x, samples.ref, samples.weight, g), x0,
      { ...opts, ties, stepScale: stepScaleFor(param, opts.lengthScale), project: (x) => void normalizeRaw(param, x) });
    const [r] = await withValidation(gpu!.device, () => refiner.refineBatch([{ param, raw: x0, options: { ties } }], gs, opts));
    r.history.forEach((L, i) => expect(Math.abs(L - cpu.history[i]) / cpu.history[i]).toBeLessThan(1e-3));
    const { decode } = await import('../../src/fit/params');
    expect(tiedMismatch(decode(param, r.raw), ties.pairs, ties.selfs)).toBeLessThan(1e-5);
  });
});
