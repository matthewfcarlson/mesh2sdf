/**
 * Normal-aware polish and feature pass (RESEARCH.md 2026-11-30 "normal-aware
 * polish and feature pass"): FitOptions.normalPolish, featureClusters,
 * featureCandidates and featurePass (src/fit/feature-pass.ts).
 */
import { describe, expect, it } from 'vitest';
import { encodeRPN, ellipsoid, evaluateOnGrid, smoothUnion, sphere, translate, type SdfNode } from '../src/rpn';
import { fitMesh, type ReferenceField } from '../src/fit';
import { featureCandidates, featureClusters, featurePass, sampleNormalAngles } from '../src/fit/feature-pass';
import { attachNormals, NormalObjective } from '../src/fit/normal-loss';
import { referenceNormals, selectSamples } from '../src/fit/samples';
import { refine } from '../src/fit/optimize';
import { parameterize } from '../src/fit/params';
import { evaluateNode } from '../src/fit/chain';
import { compileProgram } from '../src/fit/program';

const RES = 24;
const bounds = { min: { x: -1, y: -1, z: -1 }, max: { x: 1, y: 1, z: 1 } };
const vs = 2 / RES;
const fieldOf = (tree: SdfNode): ReferenceField => ({ data: evaluateOnGrid(encodeRPN(tree), bounds, RES), resolution: RES, bounds });
// a ball with a mirrored pair of flat bumps on its +z face (eyes on a head)
const bump = (x: number) => translate(ellipsoid(0.2, 0.2, 0.12), x, 0.1, 0.52);
const target = smoothUnion(smoothUnion(sphere(0.55), bump(0.22), 0.05), bump(-0.22), 0.05);
const field = fieldOf(target);
const samplesOf = () => {
  const s = selectSamples(field, { band: 2 * vs, seed: 3 });
  return attachNormals(s, referenceNormals(field));
};
const normalLoss = (tree: SdfNode, s: ReturnType<typeof samplesOf>) => {
  const { param, raw } = parameterize(tree);
  return new NormalObjective(compileProgram(param), s, { weight: 1, band: 0.5 * vs, h: 0.5 * vs }).terms(raw).normal;
};

describe('feature clusters', () => {
  const s = samplesOf();
  const base = refine(sphere(0.55), s, { iterations: 60, lengthScale: 2 }).tree;

  it('sampleNormalAngles is ~0 for the target itself and large near the missing bumps', () => {
    const a0 = sampleNormalAngles(target, s, 0.5 * vs, 0.5 * vs);
    const a1 = sampleNormalAngles(base, s, 0.5 * vs, 0.5 * vs);
    const finite = (a: Float64Array) => Array.from(a).filter((v) => Number.isFinite(v));
    const mean = (a: number[]) => a.reduce((x, y) => x + y, 0) / a.length;
    expect(finite(a0).length).toBeGreaterThan(50);
    expect(mean(finite(a0))).toBeLessThan(mean(finite(a1)));
    expect(Math.max(...finite(a1))).toBeGreaterThan(35);
  });

  it('finds the bump on the kept side of the mirror plane, normal along +z', () => {
    const cl = featureClusters(base, s, { voxel: vs, mirror: { axis: 0, center: 0 }, minPoints: 3, angle: 25 });
    expect(cl.length).toBeGreaterThan(0);
    const c = cl[0];
    expect(c.centre[0]).toBeGreaterThan(0);
    expect(c.centre[2]).toBeGreaterThan(0.3);
    expect(c.normal[2]).toBeGreaterThan(0.5);
    // all clusters on the +x side (or on the plane)
    for (const k of cl) expect(k.centre[0]).toBeGreaterThan(-vs);
  });

  it('featureCandidates gives a torus, a bump and a cut of at least the minimum radius', () => {
    const cl = featureClusters(base, s, { voxel: vs, mirror: { axis: 0, center: 0 }, minPoints: 3, angle: 25 })[0];
    const cands = featureCandidates(cl, vs, 1.5 * vs);
    expect(cands.map((c) => c.op)).toContain('subtract');
    expect(cands.some((c) => c.kind.startsWith('ellipsoid'))).toBe(true);
    for (const c of cands) {
      let n = c.node;
      while (n.type === 'translate' || n.type === 'rotate') n = n.child;
      if (n.type === 'ellipsoid') for (const r of n.r) expect(r).toBeGreaterThanOrEqual(1.5 * vs - 1e-12);
      if (n.type === 'torus') expect(n.major).toBeGreaterThanOrEqual(1.5 * vs - 1e-12);
    }
  });
});

describe('featurePass', () => {
  it('adds a mirrored pair that lowers the normal loss, leaving the start links unchanged before the polish', () => {
    const s = samplesOf();
    const start = refine(sphere(0.55), s, { iterations: 80, lengthScale: 2 });
    const before = normalLoss(start.tree, s);
    const out = featurePass(start, s, {
      voxel: vs, mirror: { axis: 0, center: 0 }, room: 2, angle: 25, minPoints: 3,
      normalTerm: { weight: 3 * vs * vs, band: 0.5 * vs, h: 0.5 * vs },
      refine: { lengthScale: 2, iterations: 80 },
      tiesOf: () => null, guard: () => true,
    });
    expect(out.added.length).toBe(1);
    expect(out.added[0].endsWith(':pair')).toBe(true);
    expect(normalLoss(out.res.tree, s)).toBeLessThan(before);
    // the first link (the sphere) is frozen during the feature fit
    const first = (t: SdfNode): SdfNode => ('a' in t ? first(t.a) : t);
    expect(first(out.res.tree)).toEqual(first(start.tree));
  });

  it('room 0 or a failing guard returns the start unchanged', () => {
    const s = samplesOf();
    const start = refine(sphere(0.55), s, { iterations: 40, lengthScale: 2 });
    const o = {
      voxel: vs, mirror: { axis: 0 as const, center: 0 }, room: 0,
      normalTerm: { weight: 3 * vs * vs, band: 0.5 * vs, h: 0.5 * vs },
      refine: { lengthScale: 2, iterations: 40 }, tiesOf: () => null, guard: () => true,
    };
    expect(featurePass(start, s, o).res).toBe(start);
    expect(featurePass(start, s, { ...o, room: 2, guard: () => false }).res).toBe(start);
  });
});

describe('fitMesh normalPolish / featurePass options', () => {
  const opts = { maxPrimitives: 3, primitives: ['sphere' as const, 'ellipsoid' as const], restarts: 0, symmetry: 'x' as const, searchPrimitives: 1, clean: false };

  it('normalPolish 0 and featurePass 0 are bit-identical to the default', () => {
    const a = fitMesh(field, opts);
    expect(fitMesh(field, { ...opts, normalPolish: 0, featurePass: 0 }).loss).toBe(a.loss);
  });

  it('normalPolish lowers the normal loss of the result at a small distance cost', () => {
    const s = samplesOf();
    const a = fitMesh(field, opts);
    const b = fitMesh(field, { ...opts, normalPolish: 3 });
    expect(normalLoss(b.tree, s)).toBeLessThanOrEqual(normalLoss(a.tree, s) + 1e-9);
    expect(b.loss).toBeLessThan(a.loss * 1.25 + (0.1 * vs) ** 2);
    expect(b.primitiveCount).toBe(a.primitiveCount);
  });

  it('featurePass stays within the budget', () => {
    const r = fitMesh(field, { ...opts, maxPrimitives: 3, featurePass: 2, normalPolish: 1 });
    expect(r.primitiveCount).toBeLessThanOrEqual(3);
    const v = evaluateNode(r.tree, { x: Float64Array.of(0), y: Float64Array.of(0), z: Float64Array.of(0) });
    expect(v[0]).toBeLessThan(0);
  });
});
