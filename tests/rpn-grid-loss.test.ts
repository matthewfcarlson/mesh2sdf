import { describe, it, expect } from 'vitest';
import { sphere, translate, encodeRPN, evaluateOnGrid, evaluateRPN, computeLoss } from '../src/rpn';

const bounds = { min: { x: -2, y: -2, z: -2 }, max: { x: 2, y: 2, z: 2 } };

describe('evaluateOnGrid', () => {
  it('uses x-fastest voxel-centre layout', () => {
    const enc = encodeRPN(translate(sphere(0.5), 1, 0, 0));
    const res = 4;
    const g = evaluateOnGrid(enc, bounds, res);
    expect(g.length).toBe(64);
    const [x, y, z] = [3, 1, 2];
    const p: [number, number, number] = [-2 + (x + 0.5), -2 + (y + 0.5), -2 + (z + 0.5)];
    expect(g[(z * res + y) * res + x]).toBeCloseTo(evaluateRPN(enc, p), 6);
    // x varies fastest
    expect(g[1]).toBeCloseTo(evaluateRPN(enc, [-0.5, -1.5, -1.5]), 6);
  });
});

describe('computeLoss', () => {
  it('zero for identical fields', () => {
    const a = new Float32Array([1, -1, 0.5]);
    const l = computeLoss(a, a, 1);
    expect(l.mse).toBe(0);
    expect(l.maxError).toBe(0);
  });
  it('computes mse, max and near-surface error', () => {
    const ref = new Float32Array([0, 0.1, 5, -5]);
    const cand = new Float32Array([1, 0.1, 6, -5]);
    const l = computeLoss(ref, cand, 0.5);
    expect(l.mse).toBeCloseTo(0.5);
    expect(l.maxError).toBeCloseTo(1);
    expect(l.nearSurfaceCount).toBe(2);
    expect(l.nearSurfaceMse).toBeCloseTo(0.5);
    expect(l.nearSurfaceMaxError).toBeCloseTo(1);
  });
  it('no near-surface voxels gives NaN mse; size mismatch throws', () => {
    expect(computeLoss(new Float32Array([5]), new Float32Array([5]), 0.1).nearSurfaceMse).toBeNaN();
    expect(() => computeLoss(new Float32Array(2), new Float32Array(3), 1)).toThrow();
  });
});
