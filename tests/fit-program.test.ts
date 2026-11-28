import { describe, it, expect } from 'vitest';
import {
  box, cylinder, evaluateTree, intersect, plane, rotateAxisAngle, scale, smoothSubtract, smoothUnion, sphere, subtract,
  torus, translate, union, type SdfNode,
} from '../src/rpn';
import {
  BatchEvaluator, compileProgram, decode, finiteDifferenceGrad, makeRng, parameterize, rawToNatural,
} from '../src/fit';

// Exercises every node type, nested transforms and all binary ops.
const kitchenSink: SdfNode = smoothUnion(
  subtract(
    translate(rotateAxisAngle(box(0.4, 0.3, 0.2), 1, 2, 0.5, 0.7), 0.1, -0.2, 0.05),
    scale(translate(cylinder(0.15, 0.5), 0.05, 0, 0.1), 1.3)
  ),
  intersect(
    smoothSubtract(
      union(translate(sphere(0.3), -0.4, 0.3, 0), rotateAxisAngle(torus(0.35, 0.1), 0, 0, 1, 0.4)),
      translate(sphere(0.2), -0.3, 0.4, 0.1),
      0.15
    ),
    plane(0.2, 1, 0.1, 0.25)
  ),
  0.12
);

function randomPoints(n: number, seed = 3) {
  const rng = makeRng(seed);
  const pts = { x: new Float64Array(n), y: new Float64Array(n), z: new Float64Array(n) };
  for (let i = 0; i < n; i++) {
    pts.x[i] = rng() * 2 - 1; pts.y[i] = rng() * 2 - 1; pts.z[i] = rng() * 2 - 1;
  }
  return pts;
}

describe('parameterize / decode', () => {
  it('round-trips the tree', () => {
    const { param, raw } = parameterize(kitchenSink);
    const back = decode(param, raw);
    const pts = randomPoints(50);
    for (let i = 0; i < 50; i++) {
      const p: [number, number, number] = [pts.x[i], pts.y[i], pts.z[i]];
      expect(evaluateTree(back, p)).toBeCloseTo(evaluateTree(kitchenSink, p), 10);
    }
  });
  it('keeps positive params positive and quaternions unit', () => {
    const { param, raw } = parameterize(kitchenSink);
    const x = Float64Array.from(raw, (v) => v - 3);
    const nat = rawToNatural(param, x);
    for (const s of param.specs) {
      if (s.kind === 'log') expect(nat[s.index]).toBeGreaterThan(0);
      if (s.kind === 'quat') expect(Math.hypot(...nat.subarray(s.index, s.index + 4))).toBeCloseTo(1, 12);
    }
  });
});

describe('BatchEvaluator', () => {
  const { param, raw } = parameterize(kitchenSink);
  const pts = randomPoints(400);
  const ev = new BatchEvaluator(compileProgram(param), pts);

  it('forward matches evaluateTree', () => {
    const d = ev.forward(raw);
    for (let i = 0; i < pts.x.length; i++) {
      expect(d[i]).toBeCloseTo(evaluateTree(kitchenSink, [pts.x[i], pts.y[i], pts.z[i]]), 10);
    }
  });

  it('analytic gradient matches central finite differences', () => {
    const ref = new Float64Array(pts.x.length).map((_, i) => 0.3 * Math.sin(5 * pts.x[i]) - 0.1);
    const w = new Float64Array(pts.x.length).fill(1);
    const g = new Float64Array(param.size);
    ev.lossAndGrad(raw, ref, w, g);
    const fd = finiteDifferenceGrad((x) => ev.lossAndGrad(x, ref, w), Float64Array.from(raw), 1e-6);
    for (let i = 0; i < param.size; i++) {
      expect(g[i]).toBeCloseTo(fd[i], 4);
    }
    // and the gradient is not trivially zero
    expect(Math.max(...g.map(Math.abs))).toBeGreaterThan(1e-3);
  });
});
