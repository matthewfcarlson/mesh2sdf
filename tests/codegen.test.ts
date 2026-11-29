import { describe, expect, it } from 'vitest';
import {
  box, cylinder, encodeRPN, evaluateTree, plane, prefixTree, rotateAxisAngle, scale, smoothSubtract, smoothUnion, sphere,
  subtract, torus, translate, union, intersect, type SdfNode,
} from '../src/rpn';
import {
  CodegenError, compileSdf, compileToGLSL, compileToWGSL, evaluatePlan, formatFloat, hashString, lowerTree, packParams,
  structureSignature, LEAF_VEC4,
} from '../src/rpn/codegen';
import { exportFileInfo, exportShader, wrapShadertoyForWebGL2 } from '../src/rpn/export-shader';
import { evaluateWithOwner } from '../src/viz/raymarch-cpu';
import type { V3 } from '../src/rpn/math';
import { randomChain, randomTree, rng } from './codegen-cases';

const small = (): SdfNode => smoothSubtract(
  smoothUnion(translate(box(0.6, 0.4, 0.5), 0.2, 0, 0), scale(translate(rotateAxisAngle(torus(0.5, 0.15), 1, 0, 0, 0.6), 0, 0.3, 0), 1.3), 0.2),
  translate(sphere(0.3), 0.5, 0.2, 0.1), 0.1);

const randPoint = (r: () => number, h: number): V3 => [(r() * 2 - 1) * h, (r() * 2 - 1) * h, (r() * 2 - 1) * h];

/** Structural checks every generated source must pass. */
function checkSource(withComments: string, lang: 'wgsl' | 'glsl') {
  const src = withComments.replace(/\/\/[^\n]*/g, '');
  const count = (c: string) => src.split(c).length - 1;
  expect(count('{')).toBe(count('}'));
  expect(count('(')).toBe(count(')'));
  expect(count('[')).toBe(count(']'));
  expect(src).not.toMatch(/NaN|Infinity|undefined|null/);
  expect(src).not.toMatch(/--|\+-|\+ -[0-9]/); // negatives are parenthesized
  // every numeric literal with a fraction or exponent is a valid float literal
  for (const m of src.matchAll(/(?<![\w.])(\d+\.\d*(?:e-?\d+)?|\d+e-?\d+)(?![\w.])/g)) expect(Number.isFinite(Number(m[1]))).toBe(true);
  // declared identifiers are plain ASCII, not starting with a digit, not reserved-looking
  for (const m of src.matchAll(lang === 'wgsl' ? /\b(?:let|var|fn)\s+([^\s:(=<]+)/g : /\b(?:float|vec[234]|uint|int|MapResult)\s+([A-Za-z_]\w*)\s*[=(]/g)) {
    expect(m[1]).toMatch(/^[A-Za-z_][A-Za-z0-9_]*$/);
    expect(m[1]).not.toMatch(/^__/);
  }
  if (lang === 'glsl') expect(src).not.toMatch(/\bvec3f\b|\blet\b|\bfn\b|->|\bf32\b|\bselect\(/);
  else expect(src).not.toMatch(/\bfloat\b|\bvec3\(/);
}

describe('formatFloat', () => {
  it('round-trips f32, always has a fraction or exponent, parenthesizes negatives', () => {
    const r = rng(1);
    for (let i = 0; i < 2000; i++) {
      const x = (r() - 0.5) * 10 ** Math.floor(r() * 12 - 6);
      const s = formatFloat(x);
      expect(s).toMatch(/^\(?-?\d+(\.\d+)?(e-?\d+)?\)?$/);
      expect(s.includes('.') || s.includes('e')).toBe(true);
      expect(Math.fround(Number(s.replace(/[()]/g, '')))).toBe(Math.fround(x) || 0);
      if (x < 0 && Math.fround(x) !== 0) expect(s.startsWith('(-')).toBe(true);
    }
    expect(formatFloat(0)).toBe('0.0');
    expect(formatFloat(-0)).toBe('0.0');
    expect(formatFloat(1)).toBe('1.0');
    expect(formatFloat(0.1)).toBe('0.1');
    expect(formatFloat(1e-7)).toBe('1e-7');
  });
  it('rejects NaN / infinity / f32 overflow', () => {
    expect(() => formatFloat(NaN)).toThrow(CodegenError);
    expect(() => formatFloat(Infinity)).toThrow(CodegenError);
    expect(() => formatFloat(1e40)).toThrow(CodegenError);
  });
});

describe('compileSdf source', () => {
  it('is deterministic (same tree -> same source and key)', () => {
    for (const lang of ['wgsl', 'glsl'] as const) for (const params of ['inline', 'buffer'] as const) {
      const a = compileSdf(randomChain(rng(9), 40), { language: lang, params });
      const b = compileSdf(randomChain(rng(9), 40), { language: lang, params });
      expect(a.source).toBe(b.source);
      expect(a.key).toBe(b.key);
    }
  });

  it('passes structural checks for random programs in every language / mode', () => {
    const r = rng(2);
    for (let i = 0; i < 30; i++) {
      const tree = i % 3 === 0 ? randomChain(r, 1 + Math.floor(r() * 80)) : randomTree(r, 5);
      for (const language of ['wgsl', 'glsl'] as const) for (const params of ['inline', 'buffer'] as const) for (const tables of [false, true]) {
        const c = compileSdf(tree, { language, params, tables, grow: { prim: language === 'wgsl' ? 'u.gp' : 'gp', amount: 'ga' }, visible: 'vis' });
        checkSource(c.source, language);
        expect(c.ownerCount).toBe(lowerTree(tree).leaves.length);
        expect(c.source).toContain(language === 'wgsl' ? 'fn map(p: vec3f) -> f32' : 'float map(vec3 p)');
        expect(c.source).toContain(language === 'wgsl' ? 'fn map_owner(p: vec3f) -> MapResult' : 'MapResult map_owner(vec3 p)');
        if (params === 'buffer' || tables) expect(c.params!.length).toBe(c.paramLayout.vec4Count * 4);
        else expect(c.params).toBeNull();
      }
    }
  });

  it('splits long programs into sub-functions of chunkSize leaves', () => {
    const c = compileToWGSL(randomChain(rng(3), 300), { chunkSize: 24 });
    const chunks = c.source.match(/fn map_c\d+\(/g) ?? [];
    expect(chunks.length).toBeGreaterThanOrEqual(Math.floor(300 / 24));
    const unchunked = compileToWGSL(randomChain(rng(3), 300), { chunkSize: 1e6 });
    expect(unchunked.source.match(/fn map_c\d+\(/g)).toBeNull();
  });

  it('rejects non-finite parameters with a CodegenError (no NaN literals)', () => {
    expect(() => compileToWGSL(sphere(NaN))).toThrow(CodegenError);
    expect(() => compileToWGSL(translate(sphere(1), Infinity, 0, 0))).toThrow(CodegenError);
    expect(() => compileToWGSL(smoothUnion(sphere(1), sphere(2), NaN))).toThrow(CodegenError);
  });

  it('golden: small program (inline WGSL, distance only)', () => {
    expect(compileToWGSL(small(), { owner: false }).source).toMatchSnapshot();
  });
  it('golden: small program (buffer GLSL with owner)', () => {
    expect(compileToGLSL(small(), { params: 'buffer', declareParams: true }).source).toMatchSnapshot();
  });
});

describe('buffer mode parameters', () => {
  it('key depends on structure only; packParams reproduces a fresh compile', () => {
    const a = randomChain(rng(4), 30), b = randomChain(rng(5), 30);
    const ca = compileToWGSL(a, { params: 'buffer' });
    const cb = compileToWGSL(b, { params: 'buffer' });
    if (structureSignature(a) === structureSignature(b)) expect(cb.key).toBe(ca.key);
    // same structure, different numbers: jitter a copy
    const jit = JSON.parse(JSON.stringify(a), (k, v) => (typeof v === 'number' && k !== 'type' ? v * 1.1 : v)) as SdfNode;
    const cj = compileToWGSL(jit, { params: 'buffer' });
    expect(cj.key).toBe(ca.key);
    expect(cj.source).toBe(ca.source);
    expect(Array.from(packParams(jit, ca))).toEqual(Array.from(cj.params!));
    // a different structure is rejected
    expect(() => packParams(union(a, sphere(1)), ca)).toThrow(CodegenError);
    // inline keys change with the numbers
    expect(compileToWGSL(jit).key).not.toBe(compileToWGSL(a).key);
  });
  it('layout: leaf rows hold R | c, params, then the table entry', () => {
    const t = translate(box(1, 2, 3), 1, 2, 3);
    const c = compileToWGSL(t, { params: 'buffer' });
    const p = c.params!;
    expect(Array.from(p.subarray(0, 12))).toEqual([1, 0, 0, 1, 0, 1, 0, 2, 0, 0, 1, 3]);
    expect(Array.from(p.subarray(12, 16))).toEqual([1, 2, 3, 0]);
    expect(p[18]).toBe(2); // kind code BOX
    expect(c.paramLayout.kOffset).toBe(LEAF_VEC4);
  });
});

describe('CPU plan mirror (culling is exact)', () => {
  it('matches evaluateTree and the owner rules of evaluateWithOwner on random programs', () => {
    const r = rng(6);
    let culled = 0, evals = 0, plain = 0;
    for (let k = 0; k < 40; k++) {
      const tree = k % 2 ? randomTree(r, 4) : randomChain(r, 2 + Math.floor(r() * 60));
      const c = compileToWGSL(tree);
      const enc = encodeRPN(tree);
      const leaves = c.ownerCount;
      for (let i = 0; i < 300; i++) {
        const p = randPoint(r, 1.4);
        const gp = Math.floor(r() * leaves), ga = 0.2 + 0.8 * r();
        const st = { culled: 0, leafEvals: 0 };
        const s = evaluatePlan(c.plan, p, { growPrimitive: gp, growAmount: ga, stats: st });
        const ns = evaluatePlan(c.plan, p, { growPrimitive: gp, growAmount: ga, noCull: true, stats: { culled: 0, leafEvals: 0 } });
        const ref = evaluateWithOwner(enc, p, { growPrimitive: gp, growAmount: ga });
        expect(Math.abs(s.d - ref.d)).toBeLessThan(1e-6 * Math.max(1, Math.abs(ref.d))); // ref reads f32 params
        expect(s.owner).toBe(ref.owner);
        expect(s).toEqual(ns); // culling changes nothing (incl. owner2 / blend)
        culled += st.culled; evals += st.leafEvals; plain += leaves;
      }
      const p = randPoint(r, 1.4);
      expect(Math.abs(evaluatePlan(c.plan, p).d - evaluateTree(tree, p))).toBeLessThan(1e-9);
    }
    expect(culled).toBeGreaterThan(0);
    expect(evals).toBeLessThan(plain);
  });
  it('visible = k reproduces prefixTree(tree, k)', () => {
    const r = rng(7);
    for (let k = 0; k < 10; k++) {
      const tree = k % 2 ? randomTree(r, 4) : randomChain(r, 30);
      const c = compileToWGSL(tree, { visible: 'u.vis' });
      for (let n = 1; n <= c.ownerCount; n++) {
        const pre = prefixTree(tree, n);
        for (let i = 0; i < 20; i++) {
          const p = randPoint(r, 1.3);
          expect(Math.abs(evaluatePlan(c.plan, p, { visible: n }).d - evaluateTree(pre, p))).toBeLessThan(1e-9);
        }
      }
    }
  });
  it('folds transforms: nested scale / rotate / translate scope distances', () => {
    const t = translate(scale(rotateAxisAngle(union(cylinder(0.2, 0.5), translate(scale(plane(0, 1, 0, 0.1), 2), 0, 0.3, 0)), 1, 1, 0, 0.7), 1.7), 0.3, -0.2, 0.1);
    const c = compileToWGSL(t);
    const r = rng(8);
    for (let i = 0; i < 500; i++) {
      const p = randPoint(r, 2);
      expect(Math.abs(evaluatePlan(c.plan, p).d - evaluateTree(t, p))).toBeLessThan(1e-12);
    }
    expect(c.source).toContain('mat3x3f(');
  });
  it('handles trees the interpreter cannot (value stack deeper than 16)', () => {
    let t: SdfNode = sphere(0.1);
    for (let i = 0; i < 40; i++) t = union(translate(sphere(0.05), 0.02 * i, 0, 0), t); // right-deep
    expect(() => encodeRPN(t)).toThrow();
    const c = compileToWGSL(t);
    expect(c.ownerCount).toBe(41);
    expect(Math.abs(evaluatePlan(c.plan, [0.3, 0, 0]).d - evaluateTree(t, [0.3, 0, 0]))).toBeLessThan(1e-12);
  });
});

describe('exportShader', () => {
  const tree = union(subtract(sphere(0.8), translate(box(0.3, 0.3, 1), 0.4, 0, 0)), intersect(torus(0.6, 0.15), plane(0, 1, 0, 0.05)));
  const bounds = { min: { x: -1, y: -1, z: -1 }, max: { x: 1, y: 1, z: 1 } };
  it('function targets: bare map in WGSL and GLSL', () => {
    const w = exportShader(tree, { language: 'wgsl', target: 'function' });
    const g = exportShader(tree, { language: 'glsl', target: 'function' });
    checkSource(w, 'wgsl'); checkSource(g, 'glsl');
    expect(w).toContain('fn map(p: vec3f) -> f32');
    expect(g).toContain('float map(vec3 p)');
    expect(w).not.toContain('map_owner');
  });
  it('shadertoy: mainImage with an orbit camera; wraps into a WebGL2 shader', () => {
    const s = exportShader(tree, { language: 'glsl', target: 'shadertoy', bounds });
    checkSource(s, 'glsl');
    expect(s).toContain('void mainImage(out vec4 fragColor, in vec2 fragCoord)');
    expect(s).toMatch(/iMouse/);
    expect(s).not.toMatch(/#version|uniform /); // Shadertoy provides those
    const w = wrapShadertoyForWebGL2(s);
    expect(w.startsWith('#version 300 es')).toBe(true);
    expect(w).toContain('uniform vec3 iResolution;');
    expect(() => exportShader(tree, { language: 'wgsl', target: 'shadertoy' })).toThrow();
  });
  it('standalone HTML: single file, no external resources', () => {
    for (const language of ['wgsl', 'glsl'] as const) {
      const h = exportShader(tree, { language, target: 'standalone-html', bounds, title: 'Test <model>' });
      expect(h.startsWith('<!doctype html>')).toBe(true);
      expect(h).toContain('<canvas id="c">');
      expect(h).toContain(language === 'wgsl' ? 'navigator.gpu' : "getContext('webgl2')");
      expect(h).not.toMatch(/\b(src|href)=["']?https?:/);
      expect(h).not.toMatch(/import\s.*from/);
      expect(h).toContain('Test &lt;model&gt;');
      expect(h.match(/<\/script>/g)!.length).toBe(1);
    }
    expect(exportFileInfo({ language: 'wgsl', target: 'standalone-html' }, 'teapot').name).toBe('teapot.html');
    expect(exportFileInfo({ language: 'glsl', target: 'shadertoy' }).name).toBe('sdf-model-shadertoy.glsl');
  });
  it('hashString is stable', () => {
    expect(hashString('abc')).toBe(hashString('abc'));
    expect(hashString('abc')).not.toBe(hashString('abd'));
    expect(hashString('')).toMatch(/^[0-9a-f]{16}$/);
  });
});
