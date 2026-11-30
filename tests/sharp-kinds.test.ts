/**
 * Round cone (tapered capsule) and rounded cylinder (disc): formulas,
 * encoder / evaluators, fitter gradients, chain culling, codegen, render-side
 * culling, proposal variants and mirror ties.
 */
import { describe, expect, it } from 'vitest';
import {
  cylinder, encodeRPN, evaluateOnGrid, evaluateRPN, evaluateTree, rotateAxisAngle, roundCone, roundCylinder,
  scale, smoothSubtract, smoothUnion, sphere, subtract, translate, union, type SdfNode,
} from '../src/rpn';
import { primCylinder, primRoundCone, type V3 } from '../src/rpn/math';
import { Op } from '../src/rpn/opcodes';
import { BatchEvaluator, compileProgram, decode, finiteDifferenceGrad, fitMesh, makeRng, parameterize, type ReferenceField } from '../src/fit';
import { ChainEvaluator, linkSphere, randomChain } from '../src/fit/chain-eval';
import { DEFAULT_KINDS, generatorKinds, withKindVariants } from '../src/fit/kinds';
import { compileSdf, evaluatePlan } from '../src/rpn/codegen';
import { evaluateWithOwner } from '../src/viz/raymarch-cpu';
import { buildCullGrid, evaluateFlat, flattenProgram, gridLayout } from '../src/viz/raymarch-cull';
import { buildSteps } from '../src/rpn/prefix';
import { mirrorNode } from '../src/fit/symmetry';
import { mirrorTies } from '../src/fit/mirror-ties';
import { rng } from './codegen-cases';
import { loadShader, vec4Array, type Value } from './shader-interp';

const rand = (r: () => number, h: number): V3 => [(r() * 2 - 1) * h, (r() * 2 - 1) * h, (r() * 2 - 1) * h];

/** Round cone as the union of the interpolated spheres (exact outside), dense in t. */
function sweptCone(p: V3, r1: number, r2: number, hh: number): number {
  let d = Infinity;
  for (let i = 0; i <= 4000; i++) {
    const t = i / 4000;
    d = Math.min(d, Math.hypot(p[0], p[1] - (-hh + 2 * hh * t), p[2]) - (r1 + (r2 - r1) * t));
  }
  return d;
}

describe('primitive formulas', () => {
  it('round cone = swept spheres outside, negative inside; degenerate cases are the bigger sphere', () => {
    const r = rng(1);
    for (let i = 0; i < 300; i++) {
      const p = rand(r, 1);
      const [r1, r2, hh] = [0.05 + 0.3 * r(), 0.05 + 0.3 * r(), 0.1 + 0.4 * r()];
      const a = primRoundCone(p, r1, r2, hh), s = sweptCone(p, r1, r2, hh);
      if (s > 0) expect(Math.abs(a - s)).toBeLessThan(2e-5);
      else expect(a).toBeLessThanOrEqual(1e-12);
      // inside: at least as deep as the deepest swept sphere (equal up to the t sampling)
      if (s < 0) expect(a).toBeLessThanOrEqual(s + 1e-6);
    }
    // r1 = r2: a capsule
    for (let i = 0; i < 50; i++) {
      const p = rand(r, 1);
      const y = Math.max(-0.3, Math.min(0.3, p[1]));
      expect(primRoundCone(p, 0.2, 0.2, 0.3)).toBeCloseTo(Math.hypot(p[0], p[1] - y, p[2]) - 0.2, 12);
    }
    // one sphere contains the other: that sphere
    expect(primRoundCone([0.1, 0.2, 0.3], 0.6, 0.1, 0.1)).toBeCloseTo(Math.hypot(0.1, 0.3, 0.3) - 0.6, 12);
    expect(primRoundCone([0.1, 0.2, 0.3], 0.1, 0.6, 0.1)).toBeCloseTo(Math.hypot(0.1, 0.1, 0.3) - 0.6, 12);
  });

  it('rounded cylinder = cylinder - rr', () => {
    const r = rng(2);
    for (let i = 0; i < 200; i++) {
      const p = rand(r, 1);
      expect(evaluateTree(roundCylinder(0.4, 0.05, 0.03), p)).toBeCloseTo(primCylinder(p, 0.4, 0.05) - 0.03, 12);
    }
  });
});

const sink: SdfNode = smoothUnion(
  subtract(
    translate(rotateAxisAngle(roundCylinder(0.35, 0.06, 0.04), 1, 2, 0.5, 0.7), 0.1, -0.2, 0.05),
    scale(translate(rotateAxisAngle(roundCone(0.15, 0.06, 0.3), 1, 0, 0.3, 0.9), 0.05, 0, 0.1), 1.3),
  ),
  smoothSubtract(
    union(translate(rotateAxisAngle(roundCone(0.08, 0.2, 0.25), 0, 1, 1, 0.4), -0.35, 0.3, 0), translate(roundCylinder(0.1, 0.25, 0.05), 0.4, 0.3, -0.2)),
    translate(roundCone(0.3, 0.05, 0.1), -0.3, 0.45, 0.1), // degenerate: r1 - r2 > 2 hh
    0.12,
  ),
  0.1,
);

describe('encoder, CPU evaluators and parameterization', () => {
  it('evaluateRPN == evaluateTree; decode round-trips; build steps', () => {
    const enc = encodeRPN(sink);
    const ops = Array.from(enc.data).filter((_, i) => i % 8 === 0);
    expect(ops).toContain(Op.ROUND_CONE);
    expect(ops).toContain(Op.ROUND_CYLINDER);
    const { param, raw } = parameterize(sink);
    const back = decode(param, raw);
    const r = rng(3);
    for (let i = 0; i < 300; i++) {
      const p = rand(r, 1);
      const t = evaluateTree(sink, p);
      expect(evaluateRPN(enc, p)).toBeCloseTo(t, 5);
      expect(evaluateTree(back, p)).toBeCloseTo(t, 10);
      expect(evaluateWithOwner(enc, p).d).toBeCloseTo(evaluateRPN(enc, p), 12);
    }
    expect(buildSteps(sink).map((s) => s.primitive.kind)).toEqual(['roundCylinder', 'roundCone', 'roundCone', 'roundCylinder', 'roundCone']);
  });

  it('BatchEvaluator forward == evaluateTree, analytic gradient == finite differences', () => {
    const { param, raw } = parameterize(sink);
    const rr = makeRng(5);
    const n = 600;
    const pts = { x: new Float64Array(n), y: new Float64Array(n), z: new Float64Array(n) };
    for (let i = 0; i < n; i++) { pts.x[i] = rr() * 2 - 1; pts.y[i] = rr() * 2 - 1; pts.z[i] = rr() * 2 - 1; }
    const ev = new BatchEvaluator(compileProgram(param), pts);
    const d = ev.forward(raw);
    for (let i = 0; i < n; i++) expect(d[i]).toBeCloseTo(evaluateTree(sink, [pts.x[i], pts.y[i], pts.z[i]]), 10);
    const ref = new Float64Array(n).map((_, i) => 0.3 * Math.sin(5 * pts.x[i]) - 0.1);
    const w = new Float64Array(n).fill(1);
    const g = new Float64Array(param.size);
    ev.lossAndGrad(raw, ref, w, g);
    const fd = finiteDifferenceGrad((x) => ev.lossAndGrad(x, ref, w), Float64Array.from(raw), 1e-6);
    for (let i = 0; i < param.size; i++) expect(g[i]).toBeCloseTo(fd[i], 4);
    // every parameter gets a real gradient, except the hidden end of the degenerate cone (r2 inside r1)
    const prim = param.specs.filter((s) => /roundCone|roundCylinder/.test(s.name));
    expect(prim.filter((s) => Math.abs(g[s.index]) > 1e-6).length).toBeGreaterThanOrEqual(prim.length - 1);
  });

  it('per-primitive gradients (point and parameters) at many random poses', () => {
    const r = rng(6);
    for (let k = 0; k < 40; k++) {
      const leaf = k % 2
        ? roundCone(0.05 + 0.3 * r(), 0.05 + 0.3 * r(), 0.05 + 0.4 * r())
        : roundCylinder(0.05 + 0.3 * r(), 0.02 + 0.3 * r(), 0.01 + 0.1 * r());
      const tree = translate(rotateAxisAngle(scale(leaf, 0.8 + 0.5 * r()), r(), r(), r() + 0.1, 3 * r()), r() - 0.5, r() - 0.5, r() - 0.5);
      const { param, raw } = parameterize(tree);
      const pts = { x: new Float64Array(64), y: new Float64Array(64), z: new Float64Array(64) };
      for (let i = 0; i < 64; i++) { const p = rand(r, 1); pts.x[i] = p[0]; pts.y[i] = p[1]; pts.z[i] = p[2]; }
      const ev = new BatchEvaluator(compileProgram(param), pts);
      const ref = new Float64Array(64).map(() => r() - 0.5), w = new Float64Array(64).map(() => 0.5 + r());
      const g = new Float64Array(param.size);
      ev.lossAndGrad(raw, ref, w, g);
      const fd = finiteDifferenceGrad((x) => ev.lossAndGrad(x, ref, w), Float64Array.from(raw), 1e-6);
      for (let i = 0; i < param.size; i++) expect(Math.abs(g[i] - fd[i])).toBeLessThan(1e-4 * Math.max(1, Math.abs(fd[i])));
    }
  });
});

describe('chain culling and bounds', () => {
  it('ChainEvaluator stays bit-identical to BatchEvaluator with the sharp kinds', () => {
    const n = 3000, rr = makeRng(4);
    const pts = { x: new Float64Array(n), y: new Float64Array(n), z: new Float64Array(n), ref: new Float64Array(n), weight: new Float64Array(n) };
    for (let i = 0; i < n; i++) {
      pts.x[i] = (rr() * 2 - 1) * 1.1; pts.y[i] = (rr() * 2 - 1) * 1.1; pts.z[i] = (rr() * 2 - 1) * 1.1;
      pts.ref[i] = Math.hypot(pts.x[i], pts.y[i], pts.z[i]) - 0.6; pts.weight[i] = 0.2 + rr();
    }
    for (const o of [{ subtract: 0.25 }, { subtract: 0.25, smooth: 1 }]) {
      const tree = randomChain(60, { seed: 9, extraKinds: true, sharpKinds: true, ...o });
      const { param, raw } = parameterize(tree);
      const be = new BatchEvaluator(compileProgram(param), pts);
      const ce = new ChainEvaluator(param, pts);
      expect(Array.from(ce.forward(raw))).toEqual(Array.from(be.forward(raw)));
      const g0 = new Float64Array(param.size), g1 = new Float64Array(param.size);
      expect(ce.lossAndGrad(raw, pts.ref, pts.weight, g1)).toBe(be.lossAndGrad(raw, pts.ref, pts.weight, g0));
      expect(Array.from(g1)).toEqual(Array.from(g0));
    }
  });

  it('link spheres are lower bounds of the distance (exact kinds)', () => {
    const r = rng(7);
    for (const leaf of [roundCone(0.2, 0.05, 0.3), roundCone(0.05, 0.25, 0.1), roundCone(0.4, 0.05, 0.05), roundCylinder(0.3, 0.05, 0.04)]) {
      const { param, raw } = parameterize(leaf);
      const nat = Array.from(raw, Math.exp);
      const s = linkSphere(leaf, nat)!;
      expect(s).not.toBeNull();
      for (let i = 0; i < 500; i++) {
        const p = rand(r, 1.2);
        expect(Math.hypot(p[0] - s[0], p[1] - s[1], p[2] - s[2]) - s[3]).toBeLessThanOrEqual(evaluateTree(leaf, p) + 1e-12);
      }
      expect(param.size).toBe(3);
    }
  });
});

describe('codegen and render culling', () => {
  const trees: SdfNode[] = [
    sink,
    union(translate(roundCone(0.2, 0.08, 0.3), 0.3, 0, 0), translate(rotateAxisAngle(roundCylinder(0.25, 0.04, 0.03), 1, 0, 0, 1.2), -0.3, 0.1, 0)),
    smoothUnion(sphere(0.4), translate(roundCone(0.1, 0.3, 0.2), 0, 0.5, 0), 0.1),
  ];
  it('compiled plan (culled) == evaluateTree; shader text == evaluateRPN (WGSL / GLSL, inline / buffer)', () => {
    const r = rng(11);
    for (const tree of trees) {
      const enc = encodeRPN(tree);
      const plan = compileSdf(tree).plan;
      for (let i = 0; i < 200; i++) {
        const p = rand(r, 1.4);
        expect(Math.abs(evaluatePlan(plan, p).d - evaluateTree(tree, p))).toBeLessThan(1e-9);
        expect(evaluatePlan(plan, p).owner).toBe(evaluateWithOwner(enc, p).owner);
      }
      for (const language of ['wgsl', 'glsl'] as const) for (const params of ['inline', 'buffer'] as const) {
        const c = compileSdf(tree, { language, params, tables: params === 'buffer' });
        const globals: Record<string, Value> = { m2s_params: vec4Array(c.params) };
        const prog = loadShader(c.source, language, globals);
        for (let j = 0; j < 30; j++) {
          const p = rand(r, 1.4);
          const ref = evaluateRPN(enc, p);
          expect(Math.abs((prog.call('map', p) as number) - ref) / Math.max(1, Math.abs(ref))).toBeLessThan(1e-5);
          const o = prog.call('map_owner', p) as unknown as { d: number };
          expect(Math.abs(o.d - ref) / Math.max(1, Math.abs(ref))).toBeLessThan(1e-5);
        }
      }
    }
  });

  it('helpers only emitted when used', () => {
    expect(compileSdf(union(sphere(0.3), translate(cylinder(0.1, 0.3), 0.3, 0, 0))).source).not.toContain('m2s_rcone');
    expect(compileSdf(union(sphere(0.3), roundCone(0.1, 0.2, 0.3))).source).toContain('m2s_rcone');
  });

  it('cull grid stays exact with round cones and rounded cylinders', () => {
    const tree = trees[0];
    const enc = encodeRPN(tree);
    const flat = flattenProgram(enc)!;
    expect(flat).not.toBeNull();
    const B = { min: { x: -1.3, y: -1.3, z: -1.3 }, max: { x: 1.3, y: 1.3, z: 1.3 } };
    const grid = buildCullGrid(flat, gridLayout(B, 12));
    const r = rng(12);
    for (let i = 0; i < 2000; i++) {
      const p = rand(r, 1.25);
      const full = evaluateFlat(flat, p), culled = evaluateFlat(flat, p, { grid });
      expect(culled.d).toBe(full.d);
      expect(culled.owner).toBe(full.owner);
      expect(full.d).toBeCloseTo(evaluateRPN(enc, p), 5);
    }
  });
});

describe('proposal variants and mirror ties', () => {
  const props = [
    { op: 'union' as const, kind: 'cylinderx', node: translate(cylinder(0.1, 0.5), 0, 0, 0) },
    { op: 'union' as const, kind: 'sphere', node: translate(sphere(0.2), 0, 0, 0) },
  ];
  it('roundCone / roundCylinder derive from cylinder proposals', () => {
    expect(generatorKinds(['sphere', 'roundCone'])).toEqual(['sphere', 'roundCone', 'cylinder']);
    const out = withKindVariants(props, ['sphere', 'roundCone', 'roundCylinder']);
    expect(out.map((p) => p.kind)).toEqual(['roundConex', 'roundCylinderx', 'sphere']);
    // same outer length as the cylinder; the disc keeps the outer radius and height
    expect(evaluateTree(out[0].node, [0, -0.5, 0])).toBeCloseTo(0, 9);
    expect(evaluateTree(out[1].node, [0.1, 0, 0])).toBeCloseTo(0, 9);
    expect(evaluateTree(out[1].node, [0, 0.5, 0])).toBeCloseTo(0, 9);
    expect(withKindVariants(props, DEFAULT_KINDS)).toBe(props);
  });

  it('mirrored round cones are tied (no y flip: a cone is not symmetric along its axis)', () => {
    const plane = { axis: 0 as const, center: 0 };
    const c = translate(rotateAxisAngle(roundCone(0.15, 0.05, 0.3), 0.2, 0.3, 1, 0.8), 0.5, 0.1, 0);
    const tree = union(union(sphere(0.4), c), mirrorNode(c, plane));
    const { param, raw } = parameterize(tree);
    const t = mirrorTies(param, raw, plane, { tol: 0.05 })!;
    expect(t.pairs).toEqual([[1, 2]]);
    // a cone flipped end for end is not its mirror
    const flipped = translate(rotateAxisAngle(roundCone(0.15, 0.05, 0.3), 0.2, 0.3, 1, 0.8 + Math.PI), -0.5, 0.1, 0);
    const p2 = parameterize(union(union(sphere(0.4), c), flipped));
    expect(mirrorTies(p2.param, p2.raw, plane, { tol: 0.05 })?.pairs ?? []).toEqual([]);
  });
});

describe('fitting with the sharp kinds', () => {
  const RES = 20;
  const bounds = { min: { x: -1, y: -1, z: -1 }, max: { x: 1, y: 1, z: 1 } };
  const fieldOf = (tree: SdfNode): ReferenceField => ({ data: evaluateOnGrid(encodeRPN(tree), bounds, RES), resolution: RES, bounds });
  it('a tapered target is fitted better with round cones enabled', () => {
    const field = fieldOf(translate(rotateAxisAngle(roundCone(0.3, 0.08, 0.35), 0, 0, 1, 0.5), 0.05, 0, 0));
    const opts = { maxPrimitives: 1, restarts: 0, smoothUnion: false as const };
    const caps = fitMesh(field, { ...opts, primitives: [...DEFAULT_KINDS, 'capsule'] });
    const cones = fitMesh(field, { ...opts, primitives: [...DEFAULT_KINDS, 'capsule', 'roundCone'] });
    expect(cones.history[0].kind.startsWith('roundCone')).toBe(true);
    expect(cones.loss).toBeLessThan(0.5 * caps.loss);
  });
});
