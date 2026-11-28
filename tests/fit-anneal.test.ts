import { describe, expect, it } from 'vitest';
import * as T from '../src/rpn/tree';
import { encodeRPN } from '../src/rpn/encode';
import { parameterize } from '../src/fit/params';
import {
  ALL_MOVES, annealStructure, linkParamRanges, linksToTree, proposeMove, treeToLinks, validLinks, type Link, type MoveContext,
} from '../src/fit/anneal';
import { runFitCpu } from '../src/fit/jobs';
import { fitMesh, evaluateTreeOnField, makeRng, selectSamples, voxelSizeOf, refine, proposeFromPeaks, type ReferenceField } from '../src/fit';

const res = 16;
const bounds = { min: { x: -1, y: -1, z: -1 }, max: { x: 1, y: 1, z: 1 } };
/** Two spheres mirrored across x = 0 joined to a box, with a spherical bite: a symmetric field. */
const target = T.subtract(
  T.union(T.union(T.translate(T.sphere(0.35), 0.4, 0, 0), T.translate(T.sphere(0.35), -0.4, 0, 0)), T.translate(T.rotate(T.box(0.5, 0.2, 0.2), 0, 0, 0, 1), 0, -0.2, 0)),
  T.translate(T.sphere(0.2), 0, 0.3, 0));
const field: ReferenceField = (() => {
  const f = { data: new Float32Array(res ** 3), resolution: res, bounds };
  f.data.set(evaluateTreeOnField(target, f));
  return f;
})();
const tr = (n: T.SdfNode, x: number, y: number, z: number) => T.translate(T.rotate(n, 0, 0, 0, 1), x, y, z);
const start: Link[] = [
  { op: 'union', k: 0, node: tr(T.sphere(0.3), 0.35, 0, 0) },
  { op: 'union', k: 0.1, node: tr(T.box(0.4, 0.2, 0.2), 0, -0.2, 0) },
  { op: 'subtract', k: 0, node: tr(T.sphere(0.15), 0, 0.3, 0) },
  { op: 'union', k: 0.1, node: tr(T.cylinder(0.2, 0.3), -0.35, 0, 0) },
];

describe('anneal moves', () => {
  it('links <-> tree round trip and parameter ranges match parameterize', () => {
    const tree = linksToTree(start);
    expect(treeToLinks(tree)).toEqual(start);
    const { param } = parameterize(tree);
    const ranges = linkParamRanges(start);
    expect(ranges.at(-1)![1]).toBe(param.size);
    ranges.forEach(([a, b], i) => {
      expect(b - a).toBe(parameterize(start[i].node).param.size);
    });
    // the first parameter of each link's block is its translation
    const names = param.specs.map((s) => s.name);
    ranges.forEach(([a]) => expect(names[param.specs.findIndex((s) => s.index === a)]).toMatch(/translate\.t0$/));
    expect(treeToLinks(T.union(T.sphere(1), T.union(T.sphere(1), T.sphere(1))))).toBeNull();
  });

  it('every move keeps the chain valid, encodable (stacks <= 16) and within the budget', () => {
    const model = evaluateTreeOnField(linksToTree(start), field);
    const peaks = (['union', 'subtract'] as const).flatMap((op) => proposeFromPeaks(field, model, op));
    const rng = makeRng(5);
    for (const maxPrimitives of [4, 5, 8]) {
      const ctx: MoveContext = {
        field, kinds: ['sphere', 'box', 'cylinder', 'torus'], mirror: { axis: 0, center: 0 }, maxPrimitives,
        allowSubtract: true, extent: 2, peaks: () => peaks,
      };
      const seen = new Set<string>();
      let links = start;
      for (let i = 0; i < 400; i++) {
        const move = ALL_MOVES[i % ALL_MOVES.length];
        const nb = proposeMove(links, move, ctx, rng);
        if (!nb) continue;
        seen.add(move);
        expect(nb.move).toBe(move);
        expect(validLinks(nb.links, maxPrimitives)).toBe(true);
        expect(nb.links.length).toBeLessThanOrEqual(maxPrimitives);
        const enc = encodeRPN(linksToTree(nb.links));
        expect(enc.maxValueDepth).toBeLessThanOrEqual(16);
        expect(enc.maxXformDepth).toBeLessThanOrEqual(16);
        expect(treeToLinks(linksToTree(nb.links))!.length).toBe(nb.links.length);
        expect(nb.links[0].k).toBe(0);
        for (const p of nb.prefit) expect(p).toBeLessThan(nb.links.length);
        if (i % 3 === 0) links = nb.links; // random walk
      }
      expect(seen.size).toBeGreaterThanOrEqual(maxPrimitives > 4 ? 8 : 7);
    }
  });

  it('is deterministic for a seed and returns the best-ever state (CPU fallback)', () => {
    const samples = selectSamples(field);
    const vs = voxelSizeOf(field);
    const r0 = refine(linksToTree(start), samples, { iterations: 60, lengthScale: 2 });
    const ctx = {
      field, samples, kinds: ['sphere', 'box', 'cylinder'], mirror: { axis: 0 as const, center: 0 }, maxPrimitives: 6,
      allowSubtract: true, lr: 0.02, extent: 2, evaluateOnGrid: (t: T.SdfNode) => evaluateTreeOnField(t, field),
    };
    const opts = { iterations: 3, chains: 2, proposals: 3, refineIterations: 15, prefitIterations: 10, polishIterations: 20, seed: 3 };
    const a = runFitCpu(annealStructure(r0, ctx, opts));
    const b = runFitCpu(annealStructure(r0, ctx, opts));
    expect(a.res.raw).toEqual(b.res.raw);
    expect(a.energy).toBe(b.energy);
    expect(a.energy).toBeLessThanOrEqual(a.startEnergy);
    expect(a.energy).toBeCloseTo(a.res.distanceLoss / vs ** 2 + 2e-4 * treeToLinks(a.res.tree)!.length, 12);
    expect(a.proposed).toBeGreaterThan(0);
    expect(validLinks(treeToLinks(a.res.tree)!, 6)).toBe(true);
  });

  it('fitMesh with anneal is deterministic and never worse in energy than without', () => {
    const base = { maxPrimitives: 4, symmetry: 'x' as const, restarts: 0, extendSmooth: 0 };
    const anneal = { iterations: 2, chains: 2, proposals: 2, refineIterations: 10, prefitIterations: 8, polishIterations: 10, seed: 1 };
    const a = fitMesh(field, { ...base, anneal });
    const b = fitMesh(field, { ...base, anneal });
    const g = fitMesh(field, base);
    const vs = voxelSizeOf(field);
    expect(a.tree).toEqual(b.tree);
    const E = (r: typeof a) => r.loss / vs ** 2 + 2e-4 * r.primitiveCount;
    expect(E(a)).toBeLessThanOrEqual(E(g) + 1e-12);
    expect(a.history.length).toBe(a.primitiveCount);
  });
});
