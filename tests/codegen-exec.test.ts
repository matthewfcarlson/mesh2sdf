/**
 * Runs the GENERATED shader text (WGSL and GLSL ES 3.00, inline and buffer
 * parameters, straight-line and table-driven owner passes) through the small
 * interpreter in tests/shader-interp.ts and compares it with the CPU RPN
 * evaluators: map() vs evaluateRPN, map_owner() vs evaluateWithOwner (owner /
 * owner2 / blend), map_prim() vs the primitive alone, plus the grow-in and
 * prefix-visibility hooks and the exported function / Shadertoy sources.
 */

import { describe, expect, it } from 'vitest';
import { encodeRPN, evaluateRPN, evaluateTree, prefixTree, type SdfNode } from '../src/rpn';
import { compileSdf, evaluateLeaf, type ShaderLanguage } from '../src/rpn/codegen';
import { exportShader } from '../src/rpn/export-shader';
import { evaluateWithOwner } from '../src/viz/raymarch-cpu';
import type { V3 } from '../src/rpn/math';
import { randomChain, randomTree, rng } from './codegen-cases';
import { loadShader, vec4Array, type Value } from './shader-interp';

const LANGS: ShaderLanguage[] = ['wgsl', 'glsl'];
const pt = (r: () => number, h: number): V3 => [(r() * 2 - 1) * h, (r() * 2 - 1) * h, (r() * 2 - 1) * h];
const relErr = (a: number, b: number) => Math.abs(a - b) / Math.max(1, Math.abs(b));
type MR = { d: number; owner: number; owner2: number; w: number };

function load(tree: SdfNode, language: ShaderLanguage, params: 'inline' | 'buffer', tables: boolean, hooks = false) {
  const c = compileSdf(tree, {
    language, params, tables,
    ...(hooks ? { grow: { prim: 'm2s_gp', amount: 'm2s_ga' }, visible: 'm2s_vis' } : {}),
  });
  const globals: Record<string, Value> = { m2s_params: vec4Array(c.params), m2s_gp: -1, m2s_ga: 1, m2s_vis: 0xffffffff };
  return { c, globals, prog: loadShader(c.source, language, globals) };
}

describe('generated shader text vs CPU RPN evaluator (Node interpreter)', () => {
  it('map() == evaluateRPN on random trees and chains (WGSL / GLSL, inline / buffer)', () => {
    const r = rng(101);
    let worst = 0, checked = 0;
    for (let k = 0; k < 24; k++) {
      const tree = k % 2 ? randomTree(r, 4) : randomChain(r, 2 + Math.floor(r() * 50));
      const enc = encodeRPN(tree);
      for (const language of LANGS) for (const params of ['inline', 'buffer'] as const) {
        const { prog } = load(tree, language, params, params === 'buffer');
        for (let j = 0; j < 40; j++) {
          const p = pt(r, 1.4);
          const got = prog.call('map', p) as number;
          const ref = evaluateRPN(enc, p);
          worst = Math.max(worst, relErr(got, ref));
          checked++;
        }
      }
    }
    expect(checked).toBe(24 * 4 * 40);
    expect(worst).toBeLessThan(1e-5); // reference reads f32-rounded parameters
  });

  it('map_owner() / map_prim() reproduce evaluateWithOwner (owner, owner2, blend, highlight)', () => {
    const r = rng(102);
    let ownerMiss = 0, n = 0;
    for (let k = 0; k < 16; k++) {
      const tree = k % 2 ? randomTree(r, 4) : randomChain(r, 2 + Math.floor(r() * 40));
      const enc = encodeRPN(tree);
      for (const language of LANGS) for (const [params, tables] of [['inline', false], ['buffer', true], ['inline', true], ['buffer', false]] as const) {
        const { c, prog } = load(tree, language, params, tables);
        for (let j = 0; j < 25; j++) {
          const p = pt(r, 1.3);
          const hl = Math.floor(r() * c.ownerCount);
          const ref = evaluateWithOwner(enc, p, { highlight: hl });
          const got = prog.call('map_owner', p) as unknown as MR;
          expect(relErr(got.d, ref.d)).toBeLessThan(1e-5);
          if (got.owner !== ref.owner) ownerMiss++;
          n++;
          const hd = prog.call('map_prim', p, hl) as number;
          expect(relErr(hd, ref.hd)).toBeLessThan(1e-5);
          expect(prog.call('map_prim', p, c.ownerCount)).toBe(1e9);
        }
      }
    }
    // f64 here vs f32 parameters in the reference: only exact ties could flip an owner
    expect(ownerMiss).toBeLessThanOrEqual(Math.ceil(n * 1e-3));
  });

  it('owner2 / blend weight match the CPU owner rules on smooth chains', () => {
    const r = rng(103);
    for (let k = 0; k < 6; k++) {
      const tree = randomChain(r, 20, 0.6);
      const enc = encodeRPN(tree);
      for (const language of LANGS) for (const tables of [false, true]) {
        const { prog } = load(tree, language, 'buffer', tables);
        const { prog: plain } = load(tree, language, 'inline', false);
        for (let j = 0; j < 30; j++) {
          const p = pt(r, 1);
          const a = prog.call('map_owner', p) as unknown as MR;
          const b = plain.call('map_owner', p) as unknown as MR;
          expect(a.owner).toBe(b.owner);
          expect(a.owner2).toBe(b.owner2);
          expect(Math.abs(a.w - b.w)).toBeLessThan(1e-5); // buffer mode reads f32 parameters
          expect(a.owner).toBe(evaluateWithOwner(enc, p).owner);
        }
      }
    }
  });

  it('grow hook scales one primitive like evaluateWithOwner(growPrimitive, growAmount)', () => {
    const r = rng(104);
    for (let k = 0; k < 8; k++) {
      const tree = k % 2 ? randomTree(r, 4) : randomChain(r, 30);
      const enc = encodeRPN(tree);
      for (const language of LANGS) for (const params of ['inline', 'buffer'] as const) {
        const { c, globals, prog } = load(tree, language, params, params === 'buffer', true);
        for (let j = 0; j < 20; j++) {
          const gp = Math.floor(r() * c.ownerCount), ga = 0.2 + 0.8 * r();
          globals.m2s_gp = gp; globals.m2s_ga = ga;
          const p = pt(r, 1.3);
          const ref = evaluateWithOwner(enc, p, { growPrimitive: gp, growAmount: ga, highlight: gp });
          expect(relErr(prog.call('map', p) as number, ref.d)).toBeLessThan(1e-5);
          expect(relErr((prog.call('map_owner', p) as unknown as MR).d, ref.d)).toBeLessThan(1e-5);
          expect(relErr(prog.call('map_prim', p, gp) as number, evaluateLeaf(c.plan.leaves[gp], p, ga))).toBeLessThan(1e-5);
        }
      }
    }
  });

  it('visible hook reproduces evaluateRPN(prefixTree(tree, k))', () => {
    const r = rng(105);
    for (let k = 0; k < 6; k++) {
      const tree = k % 2 ? randomTree(r, 4) : randomChain(r, 26);
      for (const language of LANGS) for (const params of ['inline', 'buffer'] as const) {
        const { c, globals, prog } = load(tree, language, params, params === 'buffer', true);
        for (let n = 1; n <= c.ownerCount; n += Math.max(1, Math.floor(c.ownerCount / 7))) {
          globals.m2s_vis = n;
          const enc = encodeRPN(prefixTree(tree, n));
          for (let j = 0; j < 8; j++) {
            const p = pt(r, 1.3);
            const ref = evaluateRPN(enc, p);
            expect(relErr(prog.call('map', p) as number, ref)).toBeLessThan(1e-5);
            expect(relErr((prog.call('map_owner', p) as unknown as MR).d, ref)).toBeLessThan(1e-5);
          }
        }
      }
    }
  });

  it('long chains (300 primitives, chunked into sub-functions) still match', () => {
    const r = rng(106);
    const tree = randomChain(r, 300, 1.6);
    const enc = encodeRPN(tree);
    for (const language of LANGS) for (const params of ['inline', 'buffer'] as const) {
      const { c, prog } = load(tree, language, params, params === 'buffer');
      expect(c.stats.functions).toBeGreaterThan(10);
      for (let j = 0; j < 60; j++) {
        const p = pt(r, 1.9);
        expect(relErr(prog.call('map', p) as number, evaluateRPN(enc, p))).toBeLessThan(1e-5);
      }
    }
  });

  it('exported function and Shadertoy sources evaluate to the same map()', () => {
    const r = rng(107);
    const tree = randomChain(r, 40);
    const enc = encodeRPN(tree);
    const wgsl = loadShader(exportShader(tree, { language: 'wgsl', target: 'function' }), 'wgsl');
    const glsl = loadShader(exportShader(tree, { language: 'glsl', target: 'function' }), 'glsl');
    // the Shadertoy file = map source + viewer; evaluate its map part
    const toy = exportShader(tree, { language: 'glsl', target: 'shadertoy' });
    const toyMap = loadShader(toy.slice(0, toy.indexOf('// ---------------------------------------------------------------- viewer')), 'glsl');
    for (let j = 0; j < 100; j++) {
      const p = pt(r, 1.4);
      const ref = evaluateRPN(enc, p);
      expect(relErr(wgsl.call('map', p) as number, ref)).toBeLessThan(1e-5);
      expect(relErr(glsl.call('map', p) as number, ref)).toBeLessThan(1e-5);
      expect(relErr(toyMap.call('map', p) as number, ref)).toBeLessThan(1e-5);
      expect(relErr((toyMap.call('map_owner', p) as unknown as MR).d, ref)).toBeLessThan(1e-5);
    }
    expect(Math.abs((wgsl.call('map', [0.1, 0.2, 0.3]) as number) - evaluateTree(tree, [0.1, 0.2, 0.3]))).toBeLessThan(1e-5);
  });
});

describe('shader interpreter sanity', () => {
  it('detects a tampered source (the comparison is not vacuous)', () => {
    const r = rng(108);
    const tree = randomChain(r, 30);
    const enc = encodeRPN(tree);
    const c = compileSdf(tree, { language: 'wgsl', owner: false });
    const bad = loadShader(c.source.replace('h * h * k * 0.25', 'h * h * k * 0.3').replace(/m2s_box\(q(\d+), vec3f\(/, 'm2s_box(q$1 * 1.01, vec3f('), 'wgsl');
    let worst = 0;
    for (let j = 0; j < 400; j++) {
      const p = pt(r, 1.3);
      worst = Math.max(worst, relErr(bad.call('map', p) as number, evaluateRPN(enc, p)));
    }
    expect(worst).toBeGreaterThan(1e-3);
  });
});
