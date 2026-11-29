/**
 * Newer primitive kinds (roundBox, capsule, ellipsoid): formulas, encoder /
 * evaluators, fitter gradients, chain culling, codegen, render-side culling and
 * the proposal variants (src/fit/kinds.ts).
 */
import { describe, expect, it } from 'vitest';
import {
  box, capsule, cylinder, ellipsoid, encodeRPN, evaluateOnGrid, evaluateRPN, evaluateTree, intersect, rotateAxisAngle,
  roundBox, scale, smoothSubtract, smoothUnion, sphere, subtract, translate, union, type SdfNode,
} from '../src/rpn';
import { primBox, primCapsule, primEllipsoid, type V3 } from '../src/rpn/math';
import { Op } from '../src/rpn/opcodes';
import { BatchEvaluator, compileProgram, decode, finiteDifferenceGrad, fitMesh, makeRng, parameterize, type ReferenceField } from '../src/fit';
import { ChainEvaluator, linkSphere, nodeSphere, randomChain } from '../src/fit/chain-eval';
import { DEFAULT_KINDS, generatorKinds, withKindVariants } from '../src/fit/kinds';
import { compileSdf, evaluatePlan } from '../src/rpn/codegen';
import { evaluateWithOwner } from '../src/viz/raymarch-cpu';
import { buildCullGrid, evaluateFlat, flattenProgram, gridLayout } from '../src/viz/raymarch-cull';
import { buildSteps } from '../src/rpn/prefix';
import { randomChain as randomCodegenChain, randomTree, rng } from './codegen-cases';
import { loadShader, vec4Array, type Value } from './shader-interp';

const rand = (r: () => number, h: number): V3 => [(r() * 2 - 1) * h, (r() * 2 - 1) * h, (r() * 2 - 1) * h];

/** Exact ellipsoid distance (bisection on the Lagrange multiplier). */
function exactEllipsoid(p: V3, r: V3): number {
  const out = Math.hypot(p[0] / r[0], p[1] / r[1], p[2] / r[2]) > 1;
  const F = (t: number) => (p[0] * r[0] / (r[0] ** 2 + t)) ** 2 + (p[1] * r[1] / (r[1] ** 2 + t)) ** 2 + (p[2] * r[2] / (r[2] ** 2 + t)) ** 2 - 1;
  let lo = out ? 0 : -(Math.min(...r) ** 2) * (1 - 1e-12), hi = out ? 1 : 0;
  while (out && F(hi) > 0) hi *= 2;
  for (let k = 0; k < 200; k++) { const m = (lo + hi) / 2; if (F(m) > 0) lo = m; else hi = m; }
  const t = (lo + hi) / 2;
  const d = Math.hypot(...[0, 1, 2].map((i) => p[i] - (p[i] * r[i] ** 2) / (r[i] ** 2 + t)));
  return out ? d : -d;
}

describe('primitive formulas', () => {
  it('roundBox = box - r, capsule = distance to the segment - r', () => {
    const r = rng(1);
    for (let i = 0; i < 500; i++) {
      const p = rand(r, 1);
      expect(evaluateTree(roundBox(0.3, 0.2, 0.1, 0.05), p)).toBeCloseTo(primBox(p, [0.3, 0.2, 0.1]) - 0.05, 12);
      const y = Math.max(-0.4, Math.min(0.4, p[1]));
      expect(primCapsule(p, 0.15, 0.4)).toBeCloseTo(Math.hypot(p[0], p[1] - y, p[2]) - 0.15, 12);
    }
  });

  it('ellipsoid: exact for spheres, zero set on the surface, never above the true distance outside', () => {
    const r = rng(2);
    for (let i = 0; i < 300; i++) {
      const p = rand(r, 1.2);
      expect(primEllipsoid(p, [0.4, 0.4, 0.4])).toBeCloseTo(Math.hypot(...p) - 0.4, 12);
      const rad: V3 = [0.1 + 0.5 * r(), 0.1 + 0.5 * r(), 0.1 + 0.5 * r()];
      const u = rand(r, 1), l = Math.hypot(...u);
      const s: V3 = [rad[0] * u[0] / l, rad[1] * u[1] / l, rad[2] * u[2] / l];
      expect(Math.abs(primEllipsoid(s, rad))).toBeLessThan(1e-12);
      const e = exactEllipsoid(p, rad), a = primEllipsoid(p, rad);
      if (e > 0) {
        expect(a).toBeLessThanOrEqual(e + 1e-9);
        expect(a).toBeGreaterThan(0);
      } else {
        expect(a).toBeLessThanOrEqual(0);
        expect(a).toBeGreaterThanOrEqual(-Math.min(...rad) - 1e-12);
      }
    }
    // centre: -min(r) from every direction (continuous)
    expect(primEllipsoid([0, 0, 0], [0.3, 0.2, 0.5])).toBe(-0.2);
    expect(primEllipsoid([1e-9, 0, 0], [0.3, 0.2, 0.5])).toBeCloseTo(-0.2, 6);
  });
});

// Every new kind under translate / rotate / scale, with hard and smooth ops.
const sink: SdfNode = smoothUnion(
  subtract(
    translate(rotateAxisAngle(roundBox(0.35, 0.25, 0.15, 0.06), 1, 2, 0.5, 0.7), 0.1, -0.2, 0.05),
    scale(translate(rotateAxisAngle(capsule(0.12, 0.3), 1, 0, 0.3, 0.9), 0.05, 0, 0.1), 1.3),
  ),
  smoothSubtract(
    union(translate(rotateAxisAngle(ellipsoid(0.45, 0.25, 0.15), 0, 1, 1, 0.4), -0.35, 0.3, 0), translate(capsule(0.1, 0.25), 0.4, 0.3, -0.2)),
    translate(ellipsoid(0.2, 0.3, 0.15), -0.3, 0.45, 0.1),
    0.12,
  ),
  0.1,
);

describe('encoder, CPU evaluators and parameterization', () => {
  it('evaluateRPN == evaluateTree; decode round-trips', () => {
    const enc = encodeRPN(sink);
    const ops = Array.from(enc.data).filter((_, i) => i % 8 === 0);
    expect(ops).toContain(Op.ROUND_BOX);
    expect(ops).toContain(Op.CAPSULE);
    expect(ops).toContain(Op.ELLIPSOID);
    const { param, raw } = parameterize(sink);
    const back = decode(param, raw);
    const r = rng(3);
    for (let i = 0; i < 300; i++) {
      const p = rand(r, 1);
      const t = evaluateTree(sink, p);
      expect(evaluateRPN(enc, p)).toBeCloseTo(t, 5); // f32 parameters
      expect(evaluateTree(back, p)).toBeCloseTo(t, 10);
      expect(evaluateWithOwner(enc, p).d).toBeCloseTo(evaluateRPN(enc, p), 12);
    }
    expect(buildSteps(sink).map((s) => s.primitive.kind)).toEqual(['roundBox', 'capsule', 'ellipsoid', 'capsule', 'ellipsoid']);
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
    // every primitive parameter gets a real gradient
    for (const s of param.specs) {
      if (/roundBox|capsule|ellipsoid/.test(s.name)) expect(Math.abs(g[s.index])).toBeGreaterThan(1e-6);
    }
  });

  it('per-primitive gradients (point and parameters) at many random poses', () => {
    const r = rng(6);
    for (let k = 0; k < 30; k++) {
      const leaf = [roundBox(0.1 + 0.3 * r(), 0.1 + 0.3 * r(), 0.1 + 0.3 * r(), 0.02 + 0.1 * r()),
        capsule(0.05 + 0.2 * r(), 0.05 + 0.4 * r()), ellipsoid(0.1 + 0.4 * r(), 0.1 + 0.4 * r(), 0.1 + 0.4 * r())][k % 3];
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

describe('chain culling', () => {
  it('ChainEvaluator stays bit-identical to BatchEvaluator with the new kinds (ellipsoids never culled)', () => {
    const n = 3000, rr = makeRng(4);
    const pts = {
      x: new Float64Array(n), y: new Float64Array(n), z: new Float64Array(n), ref: new Float64Array(n), weight: new Float64Array(n),
    };
    for (let i = 0; i < n; i++) {
      pts.x[i] = (rr() * 2 - 1) * 1.1; pts.y[i] = (rr() * 2 - 1) * 1.1; pts.z[i] = (rr() * 2 - 1) * 1.1;
      pts.ref[i] = Math.hypot(pts.x[i], pts.y[i], pts.z[i]) - 0.6; pts.weight[i] = 0.2 + rr();
    }
    for (const o of [{ subtract: 0.25 }, { subtract: 0.25, smooth: 1 }]) {
      const tree = randomChain(60, { seed: 9, extraKinds: true, ...o });
      const { param, raw } = parameterize(tree);
      const be = new BatchEvaluator(compileProgram(param), pts);
      const ce = new ChainEvaluator(param, pts);
      expect(Array.from(ce.forward(raw))).toEqual(Array.from(be.forward(raw)));
      expect(ce.lastActive).toBeLessThan(0.7 * 60 * n);
      const g0 = new Float64Array(param.size), g1 = new Float64Array(param.size);
      expect(ce.lossAndGrad(raw, pts.ref, pts.weight, g1)).toBe(be.lossAndGrad(raw, pts.ref, pts.weight, g0));
      expect(Array.from(g1)).toEqual(Array.from(g0));
    }
  });

  it('link spheres', () => {
    expect(linkSphere(roundBox(0.1, 0.2, 0.2, 0.05), [0.1, 0.2, 0.2, 0.05])![3]).toBeCloseTo(0.35, 12);
    expect(linkSphere(capsule(0.1, 0.3), [0.1, 0.3])![3]).toBeCloseTo(0.4, 12);
    expect(linkSphere(ellipsoid(0.1, 0.3, 0.2), [0.1, 0.3, 0.2])).toBeNull();
    const ns = nodeSphere(translate(ellipsoid(0.1, 0.3, 0.2), 1, 0, 0))!;
    expect(ns.slice(0, 3)).toEqual([1, 0, 0]);
    expect(ns[3]).toBeCloseTo(0.3, 12);
  });
});

describe('codegen and render culling', () => {
  it('compiled plan (culled) == evaluateTree; shader text == evaluateRPN (WGSL / GLSL, inline / buffer)', () => {
    const r = rng(11);
    for (let k = 0; k < 16; k++) {
      const tree = k % 2 ? randomTree(r, 4, true) : randomCodegenChain(r, 2 + Math.floor(r() * 40), 1.2, true);
      const enc = encodeRPN(tree);
      const plan = compileSdf(tree).plan;
      for (let i = 0; i < 100; i++) {
        const p = rand(r, 1.4);
        expect(Math.abs(evaluatePlan(plan, p).d - evaluateTree(tree, p))).toBeLessThan(1e-9);
        const ref = evaluateWithOwner(enc, p);
        expect(evaluatePlan(plan, p).owner).toBe(ref.owner);
      }
      for (const language of ['wgsl', 'glsl'] as const) for (const params of ['inline', 'buffer'] as const) {
        const c = compileSdf(tree, { language, params, tables: params === 'buffer' });
        const globals: Record<string, Value> = { m2s_params: vec4Array(c.params) };
        const prog = loadShader(c.source, language, globals);
        for (let j = 0; j < 20; j++) {
          const p = rand(r, 1.4);
          const ref = evaluateRPN(enc, p);
          expect(Math.abs((prog.call('map', p) as number) - ref) / Math.max(1, Math.abs(ref))).toBeLessThan(1e-5);
          const o = prog.call('map_owner', p) as unknown as { d: number };
          expect(Math.abs(o.d - ref) / Math.max(1, Math.abs(ref))).toBeLessThan(1e-5);
        }
      }
    }
  });

  it('shaders without the new kinds do not change', () => {
    const t = union(box(0.3, 0.2, 0.1), translate(cylinder(0.1, 0.3), 0.3, 0, 0));
    expect(compileSdf(t).source).not.toContain('m2s_capsule');
    expect(compileSdf(t).source).not.toContain('m2s_ellipsoid');
    expect(compileSdf(union(t, capsule(0.1, 0.2))).source).toContain('m2s_capsule');
  });

  it('cull grid stays exact with roundBox / capsule; ellipsoid programs fall back', () => {
    const tree = smoothUnion(subtract(translate(roundBox(0.5, 0.3, 0.4, 0.1), 0.2, 0, 0), translate(capsule(0.15, 0.6), 0, 0.2, 0)),
      intersect(translate(capsule(0.3, 0.2), -0.4, 0.3, 0), sphere(0.9)), 0.15);
    const enc = encodeRPN(tree);
    const flat = flattenProgram(enc)!;
    expect(flat).not.toBeNull();
    const B = { min: { x: -1.3, y: -1.3, z: -1.3 }, max: { x: 1.3, y: 1.3, z: 1.3 } };
    const layout = gridLayout(B, 12);
    const grid = buildCullGrid(flat, layout);
    const r = rng(12);
    for (let i = 0; i < 2000; i++) {
      const p = rand(r, 1.25);
      const full = evaluateFlat(flat, p), culled = evaluateFlat(flat, p, { grid });
      expect(culled.d).toBe(full.d);
      expect(culled.owner).toBe(full.owner);
      expect(full.d).toBeCloseTo(evaluateRPN(enc, p), 5);
    }
    expect(flattenProgram(encodeRPN(union(tree, ellipsoid(0.2, 0.3, 0.4))))).toBeNull();
  });
});

describe('proposal variants (kinds.ts)', () => {
  const props = [
    { op: 'union' as const, kind: 'box:peak', node: translate(rotateAxisAngle(box(0.4, 0.2, 0.1), 0, 1, 0, 0.3), 0.1, 0, 0) },
    { op: 'union' as const, kind: 'cylinderx', node: translate(cylinder(0.1, 0.5), 0, 0, 0) },
    { op: 'union' as const, kind: 'sphere', node: translate(sphere(0.2), 0, 0, 0) },
  ];
  it('identity without extra kinds', () => {
    expect(withKindVariants(props, DEFAULT_KINDS)).toBe(props);
    expect(generatorKinds(['sphere', 'capsule'])).toEqual(['sphere', 'capsule', 'cylinder']);
    expect(generatorKinds(['roundBox'])).toEqual(['roundBox', 'box']);
  });
  it('derives roundBox / ellipsoid from boxes and capsules from cylinders, same placement', () => {
    const out = withKindVariants(props, ['sphere', 'roundBox', 'capsule', 'ellipsoid']);
    expect(out.map((p) => p.kind)).toEqual(['roundBox:peak', 'ellipsoid:peak', 'capsulex', 'sphere']);
    // roundBox keeps the box's outer extents; capsule keeps the cylinder's length
    const p: V3 = [0.6, 0.05, 0.02];
    expect(evaluateTree(out[0].node, p)).toBeCloseTo(evaluateTree(props[0].node, p), 1);
    expect(evaluateTree(out[2].node, [0, 0.7, 0])).toBeCloseTo(0.2, 9);
    expect(withKindVariants(props, ['box', 'roundBox']).map((q) => q.kind)).toEqual(['box:peak', 'roundBox:peak']);
  });
});

describe('fitting with the new kinds', () => {
  const RES = 20;
  const bounds = { min: { x: -1, y: -1, z: -1 }, max: { x: 1, y: 1, z: 1 } };
  const fieldOf = (tree: SdfNode): ReferenceField => ({ data: evaluateOnGrid(encodeRPN(tree), bounds, RES), resolution: RES, bounds });
  it('a capsule target is fitted better with capsules enabled at the same primitive count', () => {
    const field = fieldOf(translate(rotateAxisAngle(capsule(0.22, 0.4), 0, 0, 1, 0.5), 0.05, 0, 0));
    const opts = { maxPrimitives: 1, restarts: 0, smoothUnion: false as const };
    const plain = fitMesh(field, opts);
    const withCaps = fitMesh(field, { ...opts, primitives: [...DEFAULT_KINDS, 'capsule'] });
    expect(withCaps.history[0].kind.startsWith('capsule')).toBe(true);
    expect(withCaps.loss).toBeLessThan(0.5 * plain.loss);
  });
});
