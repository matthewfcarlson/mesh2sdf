import { describe, it, expect } from 'vitest';
import {
  box, encodeRPN, evaluateOnGrid, rotateAxisAngle, scale, smoothSubtract, smoothUnion, sphere, subtract, translate, union, type SdfNode,
} from '../src/rpn';
import { fitMesh, refine, selectSamples, voxelSizeOf, type ReferenceField } from '../src/fit';

const RES = 24;
const bounds = { min: { x: -1, y: -1, z: -1 }, max: { x: 1, y: 1, z: 1 } };

function fieldOf(tree: SdfNode): ReferenceField {
  return { data: evaluateOnGrid(encodeRPN(tree), bounds, RES), resolution: RES, bounds };
}

const vs = 2 / RES;

describe('parameter refinement recovers ground truth', () => {
  it('offset + scaled sphere', () => {
    const truth = translate(scale(sphere(0.4), 1.25), 0.2, -0.1, 0.15);
    const field = fieldOf(truth);
    const samples = selectSamples(field);
    const res = refine(translate(scale(sphere(0.3), 1), 0, 0, 0), samples, { lengthScale: 2, iterations: 300 });
    expect(res.loss).toBeLessThan(1e-6);
    const t = res.tree as Extract<SdfNode, { type: 'translate' }>;
    const s = t.child as Extract<SdfNode, { type: 'scale' }>;
    const r = (s.child as { r: number }).r;
    expect(t.t[0]).toBeCloseTo(0.2, 2);
    expect(t.t[1]).toBeCloseTo(-0.1, 2);
    expect(t.t[2]).toBeCloseTo(0.15, 2);
    // radius and scale are only identified through their product
    expect(r * s.s).toBeCloseTo(0.5, 2);
  });

  it('rotated box', () => {
    const truth = translate(rotateAxisAngle(box(0.5, 0.3, 0.15), 1, 1, 0, 0.6), 0.05, 0.1, -0.05);
    const field = fieldOf(truth);
    const res = refine(
      translate(rotateAxisAngle(box(0.4, 0.35, 0.2), 1, 0.8, 0.2, 0.45), 0, 0, 0),
      selectSamples(field),
      { lengthScale: 2, iterations: 400 }
    );
    expect(res.loss).toBeLessThan(1e-5);
    const t = res.tree as Extract<SdfNode, { type: 'translate' }>;
    const rot = t.child as Extract<SdfNode, { type: 'rotate' }>;
    const h = (rot.child as { h: number[] }).h;
    const qt = (truth as Extract<SdfNode, { type: 'translate' }>).child as Extract<SdfNode, { type: 'rotate' }>;
    expect(Math.abs(rot.q.reduce((s, v, i) => s + v * qt.q[i], 0))).toBeGreaterThan(0.999);
    [0.5, 0.3, 0.15].forEach((v, i) => expect(Math.abs(h[i] - v)).toBeLessThan(0.01));
    [0.05, 0.1, -0.05].forEach((v, i) => expect(Math.abs(t.t[i] - v)).toBeLessThan(0.01));
  });

  it('analytic and finite-difference gradients give the same fit', () => {
    const field = fieldOf(translate(sphere(0.45), 0.1, 0, 0));
    const s = selectSamples(field);
    const a = refine(translate(sphere(0.3), 0, 0.1, 0), s, { lengthScale: 2, iterations: 150 });
    const f = refine(translate(sphere(0.3), 0, 0.1, 0), s, { lengthScale: 2, iterations: 150, gradient: 'fd' });
    expect(a.loss).toBeLessThan(1e-5);
    expect(f.loss).toBeLessThan(1e-5);
  });
});

describe('fitMesh recovers structure', () => {
  it('single sphere', () => {
    const field = fieldOf(translate(sphere(0.45), 0.1, -0.2, 0.05));
    const fit = fitMesh(field);
    expect(fit.primitiveCount).toBe(1);
    expect(fit.loss).toBeLessThan((0.05 * vs) ** 2);
  });

  it('union of two spheres', () => {
    const truth = union(translate(sphere(0.35), -0.35, 0, 0), translate(sphere(0.3), 0.4, 0.1, 0));
    const fit = fitMesh(fieldOf(truth));
    expect(fit.loss).toBeLessThan((0.1 * vs) ** 2);
    expect(fit.primitiveCount).toBe(2);
  });

  it('sphere minus box', () => {
    const truth = subtract(sphere(0.6), translate(box(0.3, 0.3, 0.3), 0.5, 0.5, 0));
    const fit = fitMesh(fieldOf(truth));
    expect(fit.loss).toBeLessThan((0.1 * vs) ** 2);
    expect(fit.history.some((h) => h.accepted && h.op === 'subtract')).toBe(true);
  });
});

describe('fitMesh smooth refinement', () => {
  const hasType = (n: SdfNode, t: string): boolean =>
    n.type === t || ('a' in n && (hasType(n.a, t) || hasType(n.b, t))) || ('child' in n && hasType(n.child, t));

  it('fits a smooth union with a SMOOTH_UNION node', () => {
    const truth = smoothUnion(translate(sphere(0.35), -0.3, 0, 0), translate(sphere(0.3), 0.35, 0.05, 0), 0.3);
    const field = fieldOf(truth);
    // a hard union is off by up to k/4 (~0.9 voxel) along the seam
    const soft = fitMesh(field, { maxPrimitives: 2 });
    expect(hasType(soft.tree, 'smoothUnion')).toBe(true);
    expect(soft.loss).toBeLessThan((0.1 * vs) ** 2);
    // the encoded program reproduces the fit
    const g = evaluateOnGrid(soft.encoded, bounds, RES);
    let mse = 0;
    for (let i = 0; i < g.length; i++) mse += (g[i] - field.data[i]) ** 2;
    expect(mse / g.length).toBeCloseTo(soft.fieldLoss.mse, 8);
  });

  it('refines a smooth subtract back to its blend width', () => {
    const truth = smoothSubtract(sphere(0.6), translate(sphere(0.35), 0.45, 0.2, 0), 0.25);
    const field = fieldOf(truth);
    const start = smoothSubtract(sphere(0.55), translate(sphere(0.3), 0.4, 0.15, 0), 0.1);
    const res = refine(start, selectSamples(field), { lengthScale: 2, iterations: 300 });
    expect(res.loss).toBeLessThan(1e-6);
    expect((res.tree as { k: number }).k).toBeCloseTo(0.25, 2);
  });
});

describe('fitMesh output', () => {
  it('encoded program evaluates to the fitted field', () => {
    const field = fieldOf(translate(box(0.4, 0.3, 0.2), 0.1, 0, 0));
    const fit = fitMesh(field, { maxPrimitives: 1 });
    const g = evaluateOnGrid(fit.encoded, bounds, RES);
    let maxDiff = 0;
    for (let i = 0; i < g.length; i++) maxDiff = Math.max(maxDiff, Math.abs(g[i] - field.data[i]));
    expect(maxDiff).toBeLessThan(0.5 * voxelSizeOf(field));
    expect(fit.fieldLoss.nearSurfaceMaxError).toBeLessThan(0.5 * vs);
  });
});
