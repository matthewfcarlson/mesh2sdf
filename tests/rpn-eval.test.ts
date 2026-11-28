import { describe, it, expect } from 'vitest';
import {
  sphere, box, cylinder, torus, plane, union, intersect, subtract, smoothUnion, smoothSubtract,
  translate, rotateAxisAngle, rotate, scale, encodeRPN, evaluateRPN, evaluateTree,
  INSTRUCTION_FLOATS, Op, RPNError, type SdfNode,
} from '../src/rpn';

type V = [number, number, number];
const pts: V[] = [[0, 0, 0], [1, 0.5, -0.3], [-2, 1, 0.7], [0.3, -0.8, 2], [3, 3, 3], [0.1, 0.2, 0.3]];

function both(n: SdfNode, p: V) {
  const t = evaluateTree(n, p);
  const r = evaluateRPN(encodeRPN(n), p);
  expect(r).toBeCloseTo(t, 5);
  return t;
}

describe('primitives', () => {
  it('sphere', () => pts.forEach((p) => expect(both(sphere(1.5), p)).toBeCloseTo(Math.hypot(...p) - 1.5, 6)));
  it('box', () => {
    expect(both(box(1, 2, 3), [3, 0, 0])).toBeCloseTo(2);
    expect(both(box(1, 2, 3), [0, 0, 0])).toBeCloseTo(-1);
    expect(both(box(1, 1, 1), [2, 2, 0])).toBeCloseTo(Math.SQRT2);
    pts.forEach((p) => both(box(1, 2, 3), p));
  });
  it('torus', () => {
    expect(both(torus(2, 0.5), [2, 0, 0])).toBeCloseTo(-0.5);
    expect(both(torus(2, 0.5), [3, 0, 0])).toBeCloseTo(0.5);
    expect(both(torus(2, 0.5), [0, 0, 0])).toBeCloseTo(1.5);
  });
  it('cylinder (Y axis)', () => {
    expect(both(cylinder(1, 2), [3, 0, 0])).toBeCloseTo(2);
    expect(both(cylinder(1, 2), [0, 5, 0])).toBeCloseTo(3);
    expect(both(cylinder(1, 2), [0, 0, 0])).toBeCloseTo(-1);
    expect(both(cylinder(1, 2), [2, 4, 0])).toBeCloseTo(Math.sqrt(5));
  });
  it('plane normalizes and offsets', () => {
    expect(both(plane(0, 2, 0, 1), [5, 3, 1])).toBeCloseTo(2.5);
    expect(both(plane(0, 1, 0, 0), [0, -1, 0])).toBeCloseTo(-1);
  });
});

describe('CSG', () => {
  const a = sphere(1), b = translate(sphere(1), 1, 0, 0);
  it('union/intersect/subtract', () => {
    const p: V = [0.5, 0, 0];
    expect(both(union(a, b), p)).toBeCloseTo(-0.5);
    expect(both(intersect(a, b), p)).toBeCloseTo(-0.5);
    expect(both(subtract(a, b), p)).toBeCloseTo(0.5);
    expect(both(subtract(a, b), [-0.8, 0, 0])).toBeCloseTo(-0.2);
    pts.forEach((q) => { both(union(a, b), q); both(subtract(a, b), q); both(intersect(a, b), q); });
  });
  it('smooth union properties', () => {
    const k = 0.5;
    pts.forEach((p) => {
      const s = both(smoothUnion(a, b, k), p);
      const u = evaluateTree(union(a, b), p);
      expect(s).toBeLessThanOrEqual(u + 1e-9);
      expect(s).toBeGreaterThanOrEqual(u - k / 4 - 1e-9);
    });
    // far from the blend zone it equals union
    expect(both(smoothUnion(a, b, k), [10, 0, 0])).toBeCloseTo(evaluateTree(union(a, b), [10, 0, 0]));
    // symmetric
    const p: V = [0.4, 0.2, 0.1];
    expect(evaluateTree(smoothUnion(a, b, k), p)).toBeCloseTo(evaluateTree(smoothUnion(b, a, k), p), 9);
    // k=0 degenerates to union
    expect(both(smoothUnion(a, b, 0), p)).toBeCloseTo(evaluateTree(union(a, b), p));
  });
  it('smooth subtract properties', () => {
    const k = 0.5;
    pts.forEach((p) => {
      const s = both(smoothSubtract(a, b, k), p);
      const d = evaluateTree(subtract(a, b), p);
      expect(s).toBeGreaterThanOrEqual(d - 1e-9);
      expect(s).toBeLessThanOrEqual(d + k / 4 + 1e-9);
    });
    expect(both(smoothSubtract(a, b, k), [-0.9, 0, 0])).toBeCloseTo(evaluateTree(subtract(a, b), [-0.9, 0, 0]));
    expect(both(smoothSubtract(a, b, 0), [0.4, 0.2, 0.1])).toBeCloseTo(evaluateTree(subtract(a, b), [0.4, 0.2, 0.1]));
  });
});

describe('transforms', () => {
  it('translate', () => expect(both(translate(sphere(1), 1, 2, 3), [1, 2, 5])).toBeCloseTo(1));
  it('rotate 90deg about z maps +x extent to +y', () => {
    const n = rotateAxisAngle(box(2, 1, 1), 0, 0, 1, Math.PI / 2);
    expect(both(n, [0, 3, 0])).toBeCloseTo(1);
    expect(both(n, [3, 0, 0])).toBeCloseTo(2);
    const q = Math.SQRT1_2;
    expect(both(rotate(box(2, 1, 1), 0, 0, q, q), [0, 2, 0])).toBeCloseTo(0);
  });
  it('uniform scale scales distance', () => {
    expect(both(scale(sphere(1), 3), [5, 0, 0])).toBeCloseTo(2);
    expect(both(scale(box(1, 1, 1), 2), [5, 0, 0])).toBeCloseTo(3);
  });
  it('nested transforms and siblings are scoped', () => {
    const inner = translate(scale(sphere(1), 2), 1, 0, 0);
    const n = union(rotateAxisAngle(inner, 0, 0, 1, Math.PI / 2), translate(box(1, 1, 1), -5, 0, 0));
    // inner sphere: radius 2 centred (1,0,0) rotated -> centre (0,1,0)
    expect(both(n, [0, 4, 0])).toBeCloseTo(1);
    expect(both(n, [-5, 0, 3])).toBeCloseTo(2);
    pts.forEach((p) => both(n, p));
  });
});

describe('encoder', () => {
  it('layout and counts', () => {
    const e = encodeRPN(translate(sphere(2), 1, 2, 3));
    expect(e.count).toBe(3);
    expect(e.data.length).toBe(3 * INSTRUCTION_FLOATS);
    expect(Array.from(e.data.slice(0, 4))).toEqual([Op.TRANSLATE, 1, 2, 3]);
    expect(e.data[8]).toBe(Op.SPHERE);
    expect(e.data[16]).toBe(Op.POP_XFORM);
    expect(e.maxValueDepth).toBe(1);
    expect(e.maxXformDepth).toBe(1);
  });
  it('raw array with zero padding works', () => {
    const e = encodeRPN(sphere(1));
    const padded = new Float32Array(INSTRUCTION_FLOATS * 4);
    padded.set(e.data);
    expect(evaluateRPN(padded, [3, 0, 0])).toBeCloseTo(2);
  });
  it('errors on value stack overflow (right-deep tree)', () => {
    let n: SdfNode = sphere(1);
    for (let i = 0; i < 20; i++) n = union(sphere(1), n);
    expect(() => encodeRPN(n)).toThrow(RPNError);
    // left-deep needs only depth 2
    let m: SdfNode = sphere(1);
    for (let i = 0; i < 40; i++) m = union(m, sphere(1));
    expect(encodeRPN(m).maxValueDepth).toBe(2);
  });
  it('errors on transform overflow', () => {
    let n: SdfNode = sphere(1);
    for (let i = 0; i < 17; i++) n = translate(n, 1, 0, 0);
    expect(() => encodeRPN(n)).toThrow(/transform stack/);
  });
  it('evaluator rejects malformed programs', () => {
    const bad = new Float32Array(INSTRUCTION_FLOATS);
    bad[0] = Op.UNION;
    expect(() => evaluateRPN(bad, [0, 0, 0])).toThrow(RPNError);
  });
});
