import { describe, it, expect } from 'vitest';
import {
  encodeRPN, evaluateOnGrid, evaluateTree, rotate, smoothSubtract, smoothUnion, sphere, subtract, translate, union, box, cylinder, type SdfNode,
} from '../src/rpn';
import {
  fitMesh, linkMask, linkParamRanges, linksToTree, makeObjective, makeRng, mirrorGroups, mirrorNode, parameterize, removalCosts,
  removalNeighbours, removeLinks, treeToLinks, type Link, type ReferenceField, type SampleSet,
} from '../src/fit';
import { randomChain } from '../src/fit/chain-eval';

const P = (n: SdfNode, x: number, y: number, z: number) => translate(rotate(n, 0, 0, 0, 1), x, y, z);
const a = P(sphere(0.4), 0, 0, 0);
const b = P(box(0.2, 0.3, 0.2), 0.3, 0, 0);
const c = P(sphere(0.15), 0.1, 0.2, 0);
const d = P(cylinder(0.1, 0.4), -0.3, 0, 0.1);

function randomPoints(n: number, seed = 5) {
  const rng = makeRng(seed);
  const p = { x: new Float64Array(n), y: new Float64Array(n), z: new Float64Array(n) };
  for (let i = 0; i < n; i++) { p.x[i] = 2 * rng() - 1; p.y[i] = 2 * rng() - 1; p.z[i] = 2 * rng() - 1; }
  return p;
}
const valuesOf = (t: SdfNode, pts: ReturnType<typeof randomPoints>) =>
  Array.from({ length: pts.x.length }, (_, i) => evaluateTree(t, [pts.x[i], pts.y[i], pts.z[i]]));
const expectSameField = (t1: SdfNode, t2: SdfNode) => {
  const pts = randomPoints(400);
  const v1 = valuesOf(t1, pts), v2 = valuesOf(t2, pts);
  for (let i = 0; i < v1.length; i++) expect(v1[i]).toBeCloseTo(v2[i], 12);
};

describe('removeLinks', () => {
  const hard: Link[] = [
    { op: 'union', k: 0, node: a }, { op: 'union', k: 0, node: b }, { op: 'subtract', k: 0, node: c }, { op: 'union', k: 0, node: d },
  ];
  it('re-links a hard chain without the removed link', () => {
    const r = removeLinks(hard, [1])!;
    expect(r.removed).toEqual([1]);
    expect(r.kept).toEqual([0, 2, 3]);
    expectSameField(linksToTree(r.links), union(subtract(a, c), d));
  });
  it('drops leading SUBTRACTs that are left with nothing to cut', () => {
    const r = removeLinks(hard, [0, 1])!;
    expect(r.removed).toEqual([0, 1, 2]);
    expect(r.links.map((l) => l.op)).toEqual(['union']);
    expectSameField(linksToTree(r.links), d);
    expect(removeLinks([hard[0], hard[2]], [0])).toBeNull();
  });
  it('re-links smooth chains: the new base loses its blend width, the rest keep theirs', () => {
    const k = 0.08;
    const smooth: Link[] = [
      { op: 'union', k: 0, node: a }, { op: 'union', k, node: b }, { op: 'subtract', k, node: c }, { op: 'union', k: 0.05, node: d },
    ];
    expectSameField(linksToTree(smooth), smoothUnion(smoothSubtract(smoothUnion(a, b, k), c, k), d, 0.05));
    const r0 = removeLinks(smooth, [0])!;
    expect(r0.links[0]).toMatchObject({ op: 'union', k: 0 });
    expectSameField(linksToTree(r0.links), smoothUnion(smoothSubtract(b, c, k), d, 0.05));
    const r2 = removeLinks(smooth, [2])!;
    expectSameField(linksToTree(r2.links), smoothUnion(smoothUnion(a, b, k), d, 0.05));
    // first link and a smooth subtract after it: the subtract goes too
    const r01 = removeLinks(smooth, [0, 1])!;
    expect(r01.removed).toEqual([0, 1, 2]);
    expectSameField(linksToTree(r01.links), d);
  });
  it('linkMask frees exactly the parameters (and blend widths) of the chosen links', () => {
    const smooth: Link[] = [
      { op: 'union', k: 0, node: a }, { op: 'union', k: 0.1, node: b }, { op: 'subtract', k: 0.1, node: c }, { op: 'union', k: 0, node: d },
    ];
    const { param } = parameterize(linksToTree(smooth));
    const mask = linkMask(smooth, [2]);
    expect(mask.length).toBe(param.size);
    const ranges = linkParamRanges(smooth);
    const count = mask.filter(Boolean).length;
    expect(count).toBe(ranges[2][1] - ranges[2][0] + 1); // + its k
    for (let p = ranges[2][0]; p < ranges[2][1]; p++) expect(mask[p]).toBe(true);
    // pre-order: the outermost op's k (link 3 is hard, so link 2's k is the first parameter)
    expect(mask[0]).toBe(true);
    expect(mask[1]).toBe(false);
  });
});

describe('mirrorGroups', () => {
  const plane = { axis: 0 as const, center: 0.1 };
  const ear = P(cylinder(0.1, 0.05), 0.6, 0.3, 0);
  const eye = P(sphere(0.08), 0.35, 0.1, 0.3);
  const links: Link[] = [
    { op: 'union', k: 0, node: P(sphere(0.4), 0.1, 0, 0) }, // on the plane
    { op: 'union', k: 0, node: ear },
    { op: 'subtract', k: 0, node: eye },
    { op: 'union', k: 0, node: P(box(0.1, 0.1, 0.1), 0.5, -0.4, 0) }, // no partner
    { op: 'subtract', k: 0, node: mirrorNode(eye, plane) },
    { op: 'union', k: 0, node: mirrorNode(ear, plane) },
    { op: 'union', k: 0, node: mirrorNode(eye, plane) }, // same place as the eye's partner but a union: not its pair
  ];
  it('pairs mirror images with the same op and kind, everything else stays single', () => {
    const g = mirrorGroups(links, plane, 0.03);
    expect(g).toEqual([[0], [1, 5], [2, 4], [3], [6]]);
    expect(g.flat().sort((x, y) => x - y)).toEqual([0, 1, 2, 3, 4, 5, 6]);
    expect(mirrorGroups(links, null, 0.03).every((x) => x.length === 1)).toBe(true);
  });
  it('a pair is removed together', () => {
    const g = mirrorGroups(links, plane, 0.03).find((x) => x.includes(1))!;
    const r = removeLinks(links, g)!;
    expect(r.links.map((l) => l.node)).not.toContain(ear);
    expect(r.links.map((l) => l.node)).not.toContain(links[5].node);
    expect(r.links.length).toBe(5);
  });
});

describe('removalCosts', () => {
  const pts = randomPoints(3000, 9);
  const samples = (t: SdfNode): SampleSet => {
    const ref = Float64Array.from(valuesOf(t, pts));
    const rng = makeRng(4);
    return { ...pts, ref, weight: Float64Array.from(ref, () => 0.5 + rng()), index: Uint32Array.from(ref, (_, i) => i) };
  };
  for (const smooth of [0, 0.5]) {
    it(`gives the exact loss change of every removal (${smooth ? 'smooth' : 'hard'} chain)`, () => {
      const tree = randomChain(40, { seed: 3, subtract: 0.3, smooth, extent: 0.7 });
      const target = randomChain(10, { seed: 8, extent: 0.5 });
      const set = samples(target);
      const { param, raw } = parameterize(tree);
      const L = makeObjective(param, set).distanceLoss(raw);
      const links = treeToLinks(tree)!;
      const groups = links.map((_, i) => [i]);
      const { costs } = removalCosts({ tree, param, raw, loss: L, distanceLoss: L, history: [] }, links, groups, set);
      expect(costs.length).toBe(40);
      let zero = 0;
      for (const cst of costs) {
        const p2 = parameterize(linksToTree(cst.removal.links));
        const L2 = makeObjective(p2.param, set).distanceLoss(p2.raw);
        expect(cst.delta).toBeCloseTo(L2 - L, 12);
        if (cst.delta === 0) zero++;
        // neighbours index the remaining links
        for (const i of removalNeighbours(links, cst.removal, 5)) expect(i).toBeLessThan(cst.removal.links.length);
      }
      expect(zero).toBeLessThan(40);
    });
  }
});

describe('fitMesh prune (large budget)', () => {
  const RES = 16;
  const bounds = { min: { x: -1, y: -1, z: -1 }, max: { x: 1, y: 1, z: 1 } };
  const target = subtract(union(P(sphere(0.5), 0, 0, 0), P(box(0.45, 0.15, 0.15), 0, 0.3, 0)), P(sphere(0.2), 0, 0, 0.5));
  const field: ReferenceField = { data: evaluateOnGrid(encodeRPN(target), bounds, RES), resolution: RES, bounds };
  // A start that fills the budget with dead links: small spheres deep inside the main one, a cut in empty space.
  const dead: SdfNode[] = [];
  // (deep enough that even the widest smooth blend, 3 voxels, does not reach them)
  for (let i = 0; i < 24; i++) dead.push(P(sphere(0.02), 0.04 * Math.cos(i), 0.04 * Math.sin(i), 0.01 * ((i % 5) - 2)));
  let start: SdfNode = union(P(sphere(0.48), 0, 0, 0), P(box(0.4, 0.14, 0.14), 0, 0.3, 0));
  for (const n of dead) start = union(start, n);
  start = subtract(start, P(sphere(0.1), 0.9, 0.9, 0.9));
  const budget = 28; // one free slot: a start at the full budget skips the extension
  // hard chain (smooth blends would let the inner spheres deepen the field)
  const opts = { maxPrimitives: budget, initialTree: start, symmetry: 'none' as const, restarts: 0, extendSmooth: 0, smoothUnion: false, scale: { from: 0, localIterations: 60 } };

  it('removes dead links, stays within the budget and does not lose quality', () => {
    const removals: number[] = [];
    const withPrune = fitMesh(field, { ...opts, onProgress: (e) => { if (e.type === 'prune') removals.push(e.removed); } });
    const without = fitMesh(field, { ...opts, prune: false });
    expect(without.primitiveCount).toBeLessThanOrEqual(budget);
    expect(withPrune.primitiveCount).toBeLessThanOrEqual(budget);
    expect(removals.reduce((s, x) => s + x, 0)).toBeGreaterThanOrEqual(10);
    expect(withPrune.history.some((h) => h.kind.startsWith('remove:'))).toBe(true);
    expect(withPrune.primitiveCount).toBeLessThan(without.primitiveCount);
    expect(withPrune.loss).toBeLessThanOrEqual(without.loss * 1.02);
    const links = treeToLinks(withPrune.tree)!;
    expect(links[0].op).toBe('union');
  }, 120_000);

  it('prune is off at budgets <= 24 unless asked for, and needs the scale mode', () => {
    const base = { maxPrimitives: 3, symmetry: 'none' as const, restarts: 0, replacePasses: 0 };
    const r1 = fitMesh(field, base);
    const r2 = fitMesh(field, { ...base, prune: true }); // no scale mode: no effect
    expect(r2.loss).toBe(r1.loss);
    expect(Array.from(encodeRPN(r2.tree).data)).toEqual(Array.from(encodeRPN(r1.tree).data));
  }, 120_000);
});
