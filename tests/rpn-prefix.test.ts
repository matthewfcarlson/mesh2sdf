import { describe, it, expect } from 'vitest';
import {
  sphere, box, cylinder, union, subtract, smoothUnion, smoothSubtract, intersect, translate, scale,
  rotateAxisAngle, evaluateTree, evaluateRPN, buildSteps, encodeSteps, countPrimitives,
  type SdfNode,
} from '../src/rpn';

const pts: [number, number, number][] = [];
for (let i = 0; i < 40; i++) pts.push([Math.sin(i * 1.7) * 2, Math.cos(i * 2.3) * 2, Math.sin(i * 0.9 + 1) * 2]);

const chain: SdfNode = smoothSubtract(
  subtract(
    union(sphere(1), translate(box(0.5, 0.6, 0.7), 1, 0, 0)),
    scale(rotateAxisAngle(cylinder(0.3, 1), 1, 0, 0, 0.7), 0.8),
  ),
  translate(sphere(0.4), 0.5, 0.5, 0.5),
  0.2,
);

describe('buildSteps', () => {
  it('left-deep chain: counts, ops, final == original', () => {
    const steps = buildSteps(chain);
    expect(steps.length).toBe(4);
    expect(countPrimitives(chain)).toBe(4);
    expect(steps.map((s) => s.op)).toEqual(['base', 'union', 'subtract', 'smoothSubtract']);
    expect(steps.map((s) => s.primitive.kind)).toEqual(['sphere', 'box', 'cylinder', 'sphere']);
    expect(steps[3].k).toBe(0.2);
    expect(steps[1].label).toContain('box');
    expect(steps[2].primitive.transforms.map((t) => t.type)).toEqual(['scale', 'rotate']);
    expect(steps[3].tree).toEqual(chain);
    for (const p of pts) expect(evaluateTree(steps[3].tree, p)).toBe(evaluateTree(chain, p));
  });

  it('intermediate steps equal the partial tree', () => {
    const steps = buildSteps(chain);
    const partial = [
      sphere(1),
      union(sphere(1), translate(box(0.5, 0.6, 0.7), 1, 0, 0)),
      (chain as any).a as SdfNode,
    ];
    for (let k = 0; k < 3; k++) {
      expect(steps[k].tree).toEqual(partial[k]);
      for (const p of pts) expect(evaluateTree(steps[k].tree, p)).toBe(evaluateTree(partial[k], p));
    }
  });

  it('encodes each step to RPN matching tree evaluation', () => {
    const steps = buildSteps(chain);
    const enc = encodeSteps(steps);
    expect(enc.length).toBe(4);
    for (let k = 0; k < 4; k++)
      for (const p of pts) expect(evaluateRPN(enc[k], p)).toBeCloseTo(evaluateTree(steps[k].tree, p), 4);
  });

  it('single primitive', () => {
    const s = buildSteps(sphere(1));
    expect(s.length).toBe(1);
    expect(s[0].op).toBe('base');
  });

  it('non-left-deep tree: prefixes are valid, last equals original', () => {
    const t = smoothUnion(union(sphere(1), box(1, 1, 1)), intersect(translate(sphere(0.5), 1, 0, 0), cylinder(0.5, 2)), 0.1);
    const steps = buildSteps(t);
    expect(steps.map((s) => s.op)).toEqual(['base', 'union', 'smoothUnion', 'intersect']);
    expect(steps[2].tree).toEqual(smoothUnion(union(sphere(1), box(1, 1, 1)), translate(sphere(0.5), 1, 0, 0), 0.1));
    expect(steps[3].tree).toEqual(t);
    for (const s of steps) expect(() => evaluateTree(s.tree, [0, 0, 0])).not.toThrow();
  });
});
