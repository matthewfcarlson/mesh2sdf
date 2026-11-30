/**
 * Adaptive thickness floor (RESEARCH.md 2026-11-29 "adaptive thickness floor"):
 * the reference openness around a primitive (local-thickness.ts) and
 * FitOptions.thinPartOpenness.
 */
import { describe, expect, it } from 'vitest';
import { capsule, encodeRPN, evaluateOnGrid, sphere, translate, union, ellipsoid, type SdfNode } from '../src/rpn';
import { fitMesh, type ReferenceField } from '../src/fit';
import { nodeSphere } from '../src/fit/chain-eval';
import { opennessAt, primitiveCoreVoxels, primitiveOpenness, thinClosedLinks } from '../src/fit/local-thickness';
import { primitiveThickness, thickenTo } from '../src/fit/greedy';
import { rotate, scale } from '../src/rpn';

const RES = 32;
const bounds = { min: { x: -1, y: -1, z: -1 }, max: { x: 1, y: 1, z: 1 } };
const fieldOf = (tree: SdfNode): ReferenceField => ({ data: evaluateOnGrid(encodeRPN(tree), bounds, RES), resolution: RES, bounds });
const open = (field: ReferenceField, n: SdfNode) => primitiveOpenness(field, n, nodeSphere(n), primitiveThickness(n));
const leaves = (t: SdfNode): SdfNode[] => ('a' in t ? [...leaves(t.a), ...leaves(t.b)] : [t]);

describe('reference openness', () => {
  it('is 0 deep inside and 1 far outside', () => {
    const f = fieldOf(sphere(0.8));
    expect(opennessAt(f, [16, 16, 16], 0.2)).toBe(0);
    expect(opennessAt(f, [0, 0, 0], 0.2)).toBe(1);
  });

  it('core voxels lie inside the primitive', () => {
    const f = fieldOf(sphere(0.8));
    const n = translate(ellipsoid(0.3, 0.1, 0.2), 0.1, 0, 0);
    const core = primitiveCoreVoxels(f, n, nodeSphere(n)!);
    expect(core.length).toBeGreaterThan(1);
    for (const [i, j, k] of core) {
      const p = [-1 + (i + 0.5) / 16, -1 + (j + 0.5) / 16, -1 + (k + 0.5) / 16];
      expect(((p[0] - 0.1) / 0.3) ** 2 + (p[1] / 0.1) ** 2 + (p[2] / 0.2) ** 2).toBeLessThan(1);
    }
  });

  it('separates a free-standing rod from a bar lying on a body', () => {
    const rod = translate(capsule(0.08, 0.25), 0, 0.62, 0); // sticks up out of the sphere
    const bar = translate(capsule(0.08, 0.25), 0.6, 0, 0); // lies along the side of a larger sphere
    const oRod = open(fieldOf(union(sphere(0.4), rod)), rod);
    const oBar = open(fieldOf(union(sphere(0.6), bar)), bar);
    expect(oRod).toBeGreaterThan(0.75);
    expect(oBar).toBeLessThan(0.7);
  });
});

describe('thickenTo', () => {
  it('raises the thin half-extents to the floor and keeps thick ones', () => {
    const e = thickenTo(translate(rotate(ellipsoid(0.3, 0.05, 0.2), 0, 0, 0, 1), 1, 2, 3), 0.1);
    expect(primitiveThickness(e)).toBeCloseTo(0.1);
    expect(e).toEqual(translate(rotate(ellipsoid(0.3, 0.1, 0.2), 0, 0, 0, 1), 1, 2, 3));
    expect(primitiveThickness(thickenTo(scale(capsule(0.02, 0.5), 2), 0.1))).toBeCloseTo(0.1);
    expect(thickenTo(sphere(0.5), 0.1)).toEqual(sphere(0.5));
  });
});

describe('thinPartOpenness', () => {
  it('keeps a thin free-standing part that the fixed floor drops', () => {
    const target = union(sphere(0.4), translate(capsule(0.06, 0.25), 0, 0.65, 0));
    const field = fieldOf(target);
    const opts = { maxPrimitives: 3, primitives: ['sphere' as const, 'capsule' as const], restarts: 0, symmetry: 'none' as const, searchPrimitives: 1, minPrimitiveThickness: 2 };
    const thin = (t: SdfNode) => leaves(t).some((n) => primitiveThickness(n) < 2 * (2 / RES) * 0.999);
    const fixed = fitMesh(field, opts);
    const adaptive = fitMesh(field, { ...opts, thinPartOpenness: 0.7 });
    expect(thin(fixed.tree)).toBe(false);
    expect(thin(adaptive.tree)).toBe(true);
    expect(adaptive.loss).toBeLessThan(fixed.loss);
  });

  it('thickenThin keeps no link below the floor on a bar lying on a body', () => {
    const target = union(sphere(0.5), translate(capsule(0.05, 0.25), 0.52, 0, 0));
    const field = fieldOf(target);
    const opts = { maxPrimitives: 3, primitives: ['sphere' as const, 'capsule' as const], restarts: 0, symmetry: 'none' as const, searchPrimitives: 1, minPrimitiveThickness: 2, thinPartOpenness: 0.7, thickenThin: true };
    const r = fitMesh(field, opts);
    for (const n of leaves(r.tree).slice(1)) expect(primitiveThickness(n)).toBeGreaterThanOrEqual(2 * (2 / RES) * 0.999);
  });

  it('0 (default) is the fixed floor', () => {
    const target = union(sphere(0.4), translate(capsule(0.06, 0.25), 0, 0.65, 0));
    const field = fieldOf(target);
    const opts = { maxPrimitives: 2, primitives: ['sphere' as const, 'capsule' as const], restarts: 0, symmetry: 'none' as const, searchPrimitives: 1, minPrimitiveThickness: 2 };
    expect(fitMesh(field, { ...opts, thinPartOpenness: 0 }).loss).toBe(fitMesh(field, opts).loss);
  });
});

describe('initMinThickness (openness floor on the ellipsoid init)', () => {
  const base = { primitives: ['sphere' as const, 'ellipsoid' as const, 'capsule' as const], restarts: 0, symmetry: 'none' as const, init: 'ellipsoids' as const, extendGain: 0, replacePasses: 0 };
  const floor = 2 * (2 / RES);

  it('thinClosedLinks picks thin links lying on the body (with mirrored partners), not free-standing ones', () => {
    const barR = translate(capsule(0.05, 0.25), 0.55, 0, 0), barL = translate(capsule(0.05, 0.25), -0.55, 0, 0);
    const rod = translate(capsule(0.05, 0.2), 0, 0.72, 0);
    const nodes = [sphere(0.55), barR, barL, rod];
    const field = fieldOf(union(union(union(nodes[0], barR), barL), rod));
    expect(thinClosedLinks(field, nodes, floor, 0.7, null, primitiveThickness)).toEqual([1, 2]);
    expect(thinClosedLinks(field, nodes, floor, 0.7, { axis: 0, center: 0 }, primitiveThickness)).toEqual([1, 2]);
    expect(thinClosedLinks(field, nodes, 0.25 * floor, 0.7, null, primitiveThickness)).toEqual([]);
    // a mirrored partner goes with its link even when only one side is found thin
    const oneSide = (n: SdfNode) => (n === barL ? 1 : primitiveThickness(n));
    expect(thinClosedLinks(field, nodes, floor, 0.7, null, oneSide)).toEqual([1]);
    expect(thinClosedLinks(field, nodes, floor, 0.7, { axis: 0, center: 0 }, oneSide)).toEqual([1, 2]);
  });

  it('keeps a thin free-standing part', () => {
    const target = union(sphere(0.4), translate(capsule(0.06, 0.25), 0, 0.65, 0));
    const field = fieldOf(target);
    const opts = { ...base, maxPrimitives: 4 };
    const plain = fitMesh(field, opts);
    const floored = fitMesh(field, { ...opts, initMinThickness: 2 });
    expect(leaves(floored.tree).some((n) => primitiveThickness(n) < floor)).toBe(true);
    expect(floored.loss).toBeLessThanOrEqual(plain.loss * 1.05);
  });

  it('0 (default) is bit-identical', () => {
    const field = fieldOf(union(sphere(0.5), translate(capsule(0.06, 0.3), 0.5, 0, 0)));
    const opts = { ...base, maxPrimitives: 4 };
    expect(fitMesh(field, { ...opts, initMinThickness: 0 }).loss).toBe(fitMesh(field, opts).loss);
  });
});
