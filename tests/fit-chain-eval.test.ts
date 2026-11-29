import { describe, expect, it } from 'vitest';
import { BatchEvaluator, compileProgram } from '../src/fit/program';
import { parameterize } from '../src/fit/params';
import { ChainEvaluator, chainStructure, linkSphere, makeEvaluator, randomChain } from '../src/fit/chain-eval';
import { makeRng, type SampleSet } from '../src/fit/samples';
import * as T from '../src/rpn/tree';
import { encodeRPN, evaluateOnGrid } from '../src/rpn';
import { fitMesh, type FitProgressEvent } from '../src/fit';

function points(n: number, seed: number): SampleSet {
  const rng = makeRng(seed);
  const s: SampleSet = {
    x: new Float64Array(n), y: new Float64Array(n), z: new Float64Array(n),
    ref: new Float64Array(n), weight: new Float64Array(n), index: new Uint32Array(n),
  };
  for (let i = 0; i < n; i++) {
    s.x[i] = (rng() * 2 - 1) * 1.1; s.y[i] = (rng() * 2 - 1) * 1.1; s.z[i] = (rng() * 2 - 1) * 1.1;
    s.ref[i] = Math.hypot(s.x[i], s.y[i], s.z[i]) - 0.6;
    s.weight[i] = 0.2 + rng();
  }
  return s;
}

describe('ChainEvaluator (culled left-deep chains)', () => {
  const pts = points(3000, 4);
  const cases: [string, number, Parameters<typeof randomChain>[1]][] = [
    ['hard union', 40, { subtract: 0 }],
    ['hard mixed', 80, { subtract: 0.25 }],
    ['smooth mixed', 80, { subtract: 0.25, smooth: 1 }],
    ['half smooth + intersect', 120, { subtract: 0.2, smooth: 0.5, intersect: 0.05 }],
  ];
  it.each(cases)('bit-identical to BatchEvaluator: %s', (_name, n, o) => {
    const tree = randomChain(n, { seed: n + 3, ...o });
    const { param, raw } = parameterize(tree);
    const be = new BatchEvaluator(compileProgram(param), pts);
    const ce = new ChainEvaluator(param, pts);
    const d0 = Float64Array.from(be.forward(raw));
    const d1 = ce.forward(raw);
    expect(Array.from(d1)).toEqual(Array.from(d0));
    // culling skips most (link, point) pairs
    expect(ce.lastActive).toBeLessThan(0.5 * n * pts.x.length);
    const g0 = new Float64Array(param.size), g1 = new Float64Array(param.size);
    const asym = { negative: 3, positive: 0.5 };
    const L0 = be.lossAndGrad(raw, pts.ref, pts.weight, g0, asym);
    const L1 = ce.lossAndGrad(raw, pts.ref, pts.weight, g1, asym);
    expect(L1).toBe(L0);
    expect(Array.from(g1)).toEqual(Array.from(g0));
  });

  it('structure, link spheres and the evaluator factory', () => {
    const l0 = T.translate(T.rotate(T.box(0.1, 0.2, 0.3), 0.2, 0.1, 0, 1), 0.5, 0, 0);
    const l1 = T.translate(T.scale(T.translate(T.sphere(0.2), 0.1, 0, 0), 2), 0, 1, 0);
    const st = chainStructure(T.smoothUnion(l0, l1, 0.1))!;
    expect(st.map((l) => [l.op, l.kIndex, l.pStart, l.pCount])).toEqual([[0, -1, 1, 10], [0x13, 0, 11, 8]]);
    const s0 = linkSphere(l0, parameterize(l0).raw.map((v, i) => (i >= 7 ? Math.exp(v) : v)) as unknown as Float64Array)!;
    expect(s0[0]).toBeCloseTo(0.5); expect(s0[3]).toBeCloseTo(Math.hypot(0.1, 0.2, 0.3));
    // scaled, nested translate: centre (0.2, 1, 0), radius 0.4
    const nat1 = [0, 1, 0, 2, 0.1, 0, 0, 0.2];
    expect(linkSphere(l1, nat1)).toEqual([0.2, 1, 0, 0.4]);
    expect(linkSphere(T.plane(0, 1, 0, 0), [0, 1, 0, 0])).toBeNull();
    expect(chainStructure(T.union(l0, T.union(l0, l1)))).toBeNull();
    const { param } = parameterize(randomChain(30));
    expect(makeEvaluator(param, pts)).toBeInstanceOf(ChainEvaluator);
    expect(makeEvaluator(param, pts, Infinity)).toBeInstanceOf(BatchEvaluator);
  });
});

describe('large-budget extension (FitOptions.scale)', () => {
  it('batched local accepts: budget respected, losses non-increasing, better than the search alone', () => {
    const RES = 20;
    const bounds = { min: { x: -1, y: -1, z: -1 }, max: { x: 1, y: 1, z: 1 } };
    let truth: T.SdfNode = T.translate(T.sphere(0.3), -0.5, 0, 0);
    const spots: [number, number, number, number][] = [[0.5, 0, 0, 0.3], [0, 0.5, 0, 0.25], [0, -0.5, 0.1, 0.25], [0, 0, 0.55, 0.2], [0, 0, -0.5, 0.22]];
    for (const [x, y, z, r] of spots) truth = T.union(truth, T.translate(T.sphere(r), x, y, z));
    const field = { data: evaluateOnGrid(encodeRPN(truth), bounds, RES), resolution: RES, bounds };
    const events: FitProgressEvent[] = [];
    const r = fitMesh(field, {
      maxPrimitives: 8, searchPrimitives: 2, primitives: ['sphere'], extendSmooth: 0, smoothUnion: false, restarts: 0,
      scale: { from: 2, batch: 3, localIterations: 40, polishEvery: 4, polishIterations: 20 }, onProgress: (e) => events.push(e),
    });
    expect(r.primitiveCount).toBeLessThanOrEqual(8);
    expect(r.primitiveCount).toBeGreaterThan(2);
    const ext = events.filter((e): e is Extract<FitProgressEvent, { type: 'extend' }> => e.type === 'extend' && e.added > 0);
    expect(ext.length).toBeGreaterThan(0);
    for (let i = 1; i < ext.length; i++) expect(ext[i].loss).toBeLessThanOrEqual(ext[i - 1].loss * (1 + 1e-9));
    const searchOnly = fitMesh(field, { maxPrimitives: 2, primitives: ['sphere'], smoothUnion: false, restarts: 0 });
    expect(r.loss).toBeLessThan(searchOnly.loss);
  });
});
