import { describe, expect, it } from 'vitest';
import { capsule, ellipsoid, rotateAxisAngle, smoothUnion, sphere, translate, union, type SdfNode } from '../src/rpn/tree';
import { evaluateTree } from '../src/rpn';
import { treeToLinks } from '../src/fit/anneal';
import { decode, normalizeRaw, parameterize } from '../src/fit/params';
import { makeObjective, refine } from '../src/fit/optimize';
import { makeRng, type SampleSet } from '../src/fit/samples';
import { mirrorNode, type MirrorPlane } from '../src/fit/symmetry';
import { expandTieMask, mirrorTies, projectTieGrad, projectTies, quatMirrorMap } from '../src/fit/mirror-ties';
import { fitMesh, resolveCleanDefaults } from '../src/fit/greedy';
import { encodeRPN, evaluateOnGrid } from '../src/rpn';

const plane: MirrorPlane = { axis: 0, center: 0.1 };
const reflect = (p: [number, number, number], pl = plane): [number, number, number] => {
  const q = [...p] as [number, number, number];
  q[pl.axis] = 2 * pl.center - q[pl.axis];
  return q;
};

function points(n: number, seed: number) {
  const rng = makeRng(seed);
  return Array.from({ length: n }, () => [2 * rng() - 0.9, 2 * rng() - 1, 2 * rng() - 1] as [number, number, number]);
}

/** max |f(p) - f(Mp)| of a tree over random points. */
function asymmetry(tree: SdfNode, pts = points(400, 5)): number {
  let e = 0;
  for (const p of pts) e = Math.max(e, Math.abs(evaluateTree(tree, p) - evaluateTree(tree, reflect(p))));
  return e;
}

/**
 * Mirror mismatch of the tree's links: max over tied pairs (i, j) of
 * |link_j(p) - mirror(link_i)(p)| and over on-plane links of |link(p) - link(Mp)|,
 * plus the number of links tied. (A smooth chain itself is only nearly
 * symmetric off the surface: the polynomial blends are not associative.)
 */
function linkAsymmetry(tree: SdfNode, tol = 0.15): { err: number; tied: number; links: number } {
  const { param, raw } = parameterize(tree);
  const links = treeToLinks(tree)!;
  const ties = mirrorTies(param, raw, plane, { tol });
  if (!ties) return { err: Infinity, tied: 0, links: links.length };
  const pts = points(200, 8);
  let err = 0;
  for (const [i, j] of ties.pairs) {
    const m = mirrorNode(links[i].node, plane);
    for (const p of pts) err = Math.max(err, Math.abs(evaluateTree(links[j].node, p) - evaluateTree(m, p)));
    err = Math.max(err, Math.abs(links[i].k - links[j].k));
  }
  for (const i of ties.selfs) err = Math.max(err, asymmetry(links[i].node, pts));
  return { err, tied: 2 * ties.pairs.length + ties.selfs.length, links: links.length };
}

/** Head on the plane, a mirrored pair of ears, an on-plane snout (smooth chain). */
function model(jitter = 0): SdfNode {
  const ear = translate(rotateAxisAngle(ellipsoid(0.25, 0.08, 0.18), 0.3, 1, 0.2, 0.9), plane.center + 0.55, 0.3, 0.05);
  const ear2 = mirrorNode(ear, plane);
  const head = translate(rotateAxisAngle(ellipsoid(0.45, 0.4, 0.38), 0, 1, 0, 0.0001), plane.center, 0, 0);
  const snout = translate(rotateAxisAngle(capsule(0.1, 0.15), 0, 0, 1, Math.PI / 2 + 0.01), plane.center, -0.1, 0.4);
  let t: SdfNode = smoothUnion(smoothUnion(smoothUnion(head, ear, 0.05), ear2, 0.06), snout, 0.04);
  if (jitter) {
    const { param, raw } = parameterize(t);
    const rng = makeRng(3);
    for (let i = 0; i < raw.length; i++) raw[i] += jitter * (rng() - 0.5);
    normalizeRaw(param, raw);
    t = decode(param, raw);
  }
  return t;
}

/** Samples of an asymmetric target (the model plus a bump on one side only). */
function asymmetricSamples(n: number): SampleSet {
  const target = smoothUnion(model(), translate(sphere(0.12), plane.center + 0.35, 0.35, 0.25), 0.05);
  const pts = points(n, 9);
  return {
    x: Float64Array.from(pts, (p) => p[0]), y: Float64Array.from(pts, (p) => p[1]), z: Float64Array.from(pts, (p) => p[2]),
    ref: Float64Array.from(pts, (p) => evaluateTree(target, p)), weight: new Float64Array(n).fill(1), index: new Uint32Array(n),
  };
}

describe('mirror ties', () => {
  it('quaternion map e_a q e_k is an involutive signed permutation matching mirrorNode', () => {
    for (const a of [0, 1, 2]) {
      const { perm, sign } = quatMirrorMap(a, 0);
      const q = [0.3, -0.5, 0.2, 0.78];
      const m = perm.map((j, i) => sign[i] * q[j]);
      const mm = perm.map((j, i) => sign[i] * m[j]);
      mm.forEach((v, i) => expect(v).toBeCloseTo(q[i], 12));
      // the mirrored node built from the map equals mirrorNode
      const pl: MirrorPlane = { axis: a as 0 | 1 | 2, center: 0.1 };
      const l = Math.hypot(...q);
      const n = translate({ type: 'rotate', q: q.map((v) => v / l) as [number, number, number, number], child: ellipsoid(0.3, 0.1, 0.2) }, 0.4, 0.2, -0.1);
      const ref = mirrorNode(n, pl);
      const t = [0.4, 0.2, -0.1] as [number, number, number];
      t[a] = 2 * pl.center - t[a];
      const mine = translate({ type: 'rotate', q: m.map((v) => v / l) as [number, number, number, number], child: ellipsoid(0.3, 0.1, 0.2) }, ...t);
      for (const p of points(50, a + 1)) expect(evaluateTree(mine, p)).toBeCloseTo(evaluateTree(ref, p), 10);
    }
  });

  it('finds the pair and the on-plane links; projection makes the model exactly symmetric', () => {
    const t = model(0.02);
    expect(asymmetry(t)).toBeGreaterThan(1e-3);
    const { param, raw } = parameterize(t);
    const ties = mirrorTies(param, raw, plane, { tol: 0.15 })!;
    expect(ties).not.toBeNull();
    expect(ties.pairs).toEqual([[1, 2]]);
    expect(ties.selfs.sort()).toEqual([0, 3]);
    const x = Float64Array.from(raw);
    projectTies(ties, x);
    normalizeRaw(param, x);
    const la = linkAsymmetry(decode(param, x));
    expect(la.err).toBeLessThan(1e-9);
    expect(la.tied).toBe(4);
    // with hard unions the whole model is then exactly symmetric
    const hard = treeToLinks(decode(param, x))!.reduce<SdfNode | null>((a, l) => (a ? union(a, l.node) : l.node), null)!;
    expect(asymmetry(hard)).toBeLessThan(1e-9);
    // projection is idempotent
    const y = Float64Array.from(x);
    projectTies(ties, y);
    y.forEach((v, i) => expect(v).toBeCloseTo(x[i], 12));
  });

  it('does not tie far-apart or differently shaped links', () => {
    const a = translate(sphere(0.2), plane.center + 0.5, 0, 0);
    const b = translate(sphere(0.2), plane.center - 0.2, 0.3, 0);
    const c = translate(ellipsoid(0.2, 0.1, 0.1), plane.center - 0.5, 0, 0);
    const { param, raw } = parameterize(union(union(a, b), c));
    expect(mirrorTies(param, raw, plane, { tol: 0.05 })).toBeNull();
  });

  it('refine keeps tied parameters mirrored on asymmetric samples (and drifts without ties)', () => {
    const samples = asymmetricSamples(1500);
    const start = model(0.02);
    const { param, raw } = parameterize(start);
    const ties = mirrorTies(param, raw, plane, { tol: 0.15 });
    const opts = { iterations: 60, lr: 0.02, lengthScale: 2 };
    const tied = refine(start, samples, { ...opts, ties });
    const free = refine(start, samples, opts);
    expect(linkAsymmetry(tied.tree).err).toBeLessThan(1e-9);
    expect(linkAsymmetry(free.tree, 0.5).err).toBeGreaterThan(1e-3);
    // tied parameters as stored: the partner block is the reflection of the primary block
    const links = treeToLinks(tied.tree)!;
    const mirrored = mirrorNode(links[1].node, plane);
    for (const p of points(100, 4)) expect(evaluateTree(links[2].node, p)).toBeCloseTo(evaluateTree(mirrored, p), 8);
    expect(tied.loss).toBeLessThan(refine(start, samples, { ...opts, iterations: 0, ties }).loss);
  });

  it('projected gradient is the gradient of the loss restricted to the tied subspace', () => {
    const samples = asymmetricSamples(600);
    const t = model(0.02);
    const { param, raw } = parameterize(t);
    const ties = mirrorTies(param, raw, plane, { tol: 0.15 })!;
    const x = projectTies(ties, Float64Array.from(raw));
    normalizeRaw(param, x);
    const { f, loss } = makeObjective(param, samples);
    const g = new Float64Array(param.size);
    f(x, g);
    const pg = projectTieGrad(ties, Float64Array.from(g));
    // S pg = pg (it lies in the subspace)
    const again = projectTieGrad(ties, Float64Array.from(pg));
    again.forEach((v, i) => expect(v).toBeCloseTo(pg[i], 12));
    // directional derivatives along tied directions (x + h d stays symmetric for linear d = P d)
    const rng = makeRng(17);
    for (let trial = 0; trial < 4; trial++) {
      const d = projectTieGrad(ties, Float64Array.from({ length: param.size }, () => rng() - 0.5));
      const h = 1e-6;
      const xp = Float64Array.from(x, (v, i) => v + h * d[i]), xm = Float64Array.from(x, (v, i) => v - h * d[i]);
      expect(linkAsymmetry(decode(param, xp)).err).toBeLessThan(1e-5);
      const fd = (loss(xp) - loss(xm)) / (2 * h);
      let an = 0;
      for (let i = 0; i < d.length; i++) an += pg[i] * d[i];
      expect(Math.abs(fd - an)).toBeLessThan(1e-5 * Math.max(1, Math.abs(fd)));
    }
    // mask expansion: freeing one ear frees its partner
    const mask = new Array<boolean>(param.size).fill(false);
    const k = ties.partner.findIndex((j, i) => j !== i);
    mask[k] = true;
    const m2 = expandTieMask(ties, mask);
    expect(m2.filter(Boolean).length).toBe(2);
    expect(m2[ties.partner[k]]).toBe(true);
  });

  it('tieMirror fit on a symmetric field stays exactly symmetric', () => {
    const bounds = { min: { x: -0.9, y: -1, z: -1 }, max: { x: 1.1, y: 1, z: 1 } };
    const R = 20;
    const target = model();
    const field = { data: evaluateOnGrid(encodeRPN(target), bounds, R), resolution: R, bounds };
    const r = fitMesh(field, { maxPrimitives: 16, tieMirror: true, symmetry: 'x', seed: 1, sampling: { maxSamples: 3000 } } as never);
    const la = linkAsymmetry(r.tree, 0.2);
    expect(la.err).toBeLessThan(1e-9);
    expect(la.links).toBeGreaterThan(3);
    expect(la.tied).toBe(la.links);
  }, 60000);
});

describe('tieMirror defaults', () => {
  it('clean recipe ties pairs below 24 primitives, everything from 24; other budgets unchanged', () => {
    expect(resolveCleanDefaults({ maxPrimitives: 16 }).tieMirror).toBe('pairs');
    expect(resolveCleanDefaults({ maxPrimitives: 24 }).tieMirror).toBe(true);
    expect(resolveCleanDefaults({ maxPrimitives: 48 }).tieMirror).toBe(true);
    expect(resolveCleanDefaults({ maxPrimitives: 12 }).tieMirror).toBeUndefined();
    expect(resolveCleanDefaults({ maxPrimitives: 64 }).tieMirror).toBeUndefined();
    expect(resolveCleanDefaults({ maxPrimitives: 32, tieMirror: false }).tieMirror).toBe(false);
  });
});
