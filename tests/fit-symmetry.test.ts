import { describe, it, expect } from 'vitest';
import {
  box, cylinder, encodeRPN, evaluateOnGrid, evaluateTree, plane, rotateAxisAngle, sphere, torus, translate, union, type SdfNode,
} from '../src/rpn';
import {
  appendBounds, appendedObjective, detectSymmetry, evaluateNode, finiteDifferenceGrad, fitAppended, fitFrozen, fitFrozenMirrored, fitMesh,
  makeRng, mirrorNode, parameterize, proposeFromPeaks, residualLoss, selectSamples, symmetryScores, voxelSizeOf,
  withReflections, type ReferenceField, type SampleSet,
} from '../src/fit';

const RES = 24;
// Off-centre volume: the mirror plane x = 0.3 is not at the origin.
const bounds = { min: { x: -0.7, y: -1, z: -1 }, max: { x: 1.3, y: 1, z: 1 } };
const C = 0.3;
const fieldOf = (tree: SdfNode): ReferenceField => ({ data: evaluateOnGrid(encodeRPN(tree), bounds, RES), resolution: RES, bounds });

/** Head with two mirrored ears about x = C (like suzanne, on a non-origin plane). */
const ear = translate(rotateAxisAngle(cylinder(0.22, 0.06), 1, 0.3, 0.2, 1.2), C + 0.62, 0.35, 0.05);
const head = translate(sphere(0.45), C, 0, 0);
const symmetric = union(union(head, ear), mirrorNode(ear, { axis: 0, center: C }));

function randomPoints(n: number, seed = 3) {
  const rng = makeRng(seed);
  const p = { x: new Float64Array(n), y: new Float64Array(n), z: new Float64Array(n) };
  for (let i = 0; i < n; i++) {
    p.x[i] = bounds.min.x + 2 * rng(); p.y[i] = -1 + 2 * rng(); p.z[i] = -1 + 2 * rng();
  }
  return p;
}

describe('mirror symmetry', () => {
  it('mirrorNode reflects primitives exactly (any rotation, any plane)', () => {
    const nodes: SdfNode[] = [
      translate(rotateAxisAngle(box(0.3, 0.1, 0.2), 1, 2, 3, 0.7), 0.4, -0.2, 0.1),
      translate(rotateAxisAngle(cylinder(0.2, 0.4), -1, 0.5, 2, 1.1), 0.1, 0.3, -0.2),
      translate(rotateAxisAngle(torus(0.3, 0.08), 0.3, 1, -0.4, 2.0), -0.3, 0.1, 0.2),
      translate(sphere(0.25), 0.2, 0.1, 0),
      sphere(0.3),
      plane(0.3, 0.8, -0.5, 0.2),
    ];
    const pts = randomPoints(200);
    for (const axis of [0, 1, 2] as const) {
      const pl = { axis, center: 0.15 * (axis + 1) };
      const refl = withReflections(pts, pl);
      for (const n of nodes) {
        const m = mirrorNode(n, pl);
        const a = evaluateNode(n, refl), b = evaluateNode(m, pts);
        for (let i = 0; i < 200; i++) expect(b[i]).toBeCloseTo(a[200 + i], 9);
        // mirroring twice is the identity
        const mm = evaluateNode(mirrorNode(m, pl), pts);
        for (let i = 0; i < 200; i++) expect(mm[i]).toBeCloseTo(a[i], 9);
      }
    }
  });

  it('detects the plane of a symmetric field and rejects an asymmetric one', () => {
    const f = fieldOf(symmetric);
    const s = detectSymmetry(f);
    expect(s).not.toBeNull();
    expect(s!.axis).toBe(0);
    expect(s!.center).toBeCloseTo(C, 9);
    expect(s!.rmsVoxels).toBeLessThan(0.01);
    // one ear only: no plane within tolerance
    const lopsided = fieldOf(union(head, ear));
    expect(detectSymmetry(lopsided)).toBeNull();
    expect(symmetryScores(lopsided)[0].rmsVoxels).toBeGreaterThan(0.25);
  });

  it('fits a mirrored pair with tied parameters against a frozen base', () => {
    const f = fieldOf(symmetric);
    const samples = selectSamples(f);
    const base = evaluateNode(head, samples);
    const pl = detectSymmetry(f)!;
    // perturbed start on one side only
    const start = translate(rotateAxisAngle(cylinder(0.17, 0.1), 1, 0, 0, 1.0), C + 0.55, 0.3, 0.1);
    const pair = fitFrozenMirrored(start, samples, appendBounds(base, 'union', samples.x.length), pl, { iterations: 300, lengthScale: 2 });
    const single = fitFrozen(start, samples, appendBounds(base, 'union', samples.x.length), { iterations: 300, lengthScale: 2 });
    // the pair explains both ears: far lower loss than one primitive
    expect(pair.loss).toBeLessThan(0.3 * single.loss);
    const vs = voxelSizeOf(f);
    expect(Math.sqrt(pair.loss)).toBeLessThan(0.25 * vs);
    // the fitted pair as two explicit links reproduces the frozen objective
    const tree = union(union(head, pair.node), mirrorNode(pair.node, pl));
    const vals = evaluateNode(tree, samples);
    expect(residualLoss(vals, samples.ref, samples.weight)).toBeCloseTo(pair.loss, 9);
  });

  it('fitAppended matches the frozen clamp for hard ops and has exact smooth gradients', () => {
    const f = fieldOf(symmetric);
    const s: SampleSet = selectSamples(f, { maxNear: 300, stride: 4 });
    const base = evaluateNode(head, s);
    const node = translate(sphere(0.2), C + 0.5, 0.3, 0);
    const hard = fitAppended(node, s, base, 'subtract', 0, { iterations: 1 });
    const ref = fitFrozen(node, s, appendBounds(base, 'subtract', s.x.length), { iterations: 1 });
    expect(hard.loss).toBeCloseTo(ref.loss, 12);
    // analytic gradient of the smooth (and mirrored) objective vs finite differences
    const { param, raw } = parameterize(node);
    for (const [op, refl] of [['union', false], ['subtract', true]] as const) {
      const f = appendedObjective(param, s, base, op, 0.15, undefined, refl ? withReflections(s, { axis: 0, center: C }) : undefined);
      const x = Float64Array.from(raw);
      const g = new Float64Array(param.size), gfd = new Float64Array(param.size), tmp = new Float64Array(param.size);
      f(x, g);
      finiteDifferenceGrad((y) => f(y, tmp), x, 1e-6, gfd);
      const scale = Math.max(...gfd.map(Math.abs));
      expect(scale).toBeGreaterThan(0);
      for (let i = 0; i < g.length; i++) expect(Math.abs(g[i] - gfd[i])).toBeLessThan(1e-4 * scale + 1e-9);
    }
  });

  it('proposes seeds at several residual peaks, one side of the plane when asked', () => {
    const f = fieldOf(symmetric);
    const model = Float64Array.from(evaluateNode(head, {
      x: Float64Array.from({ length: RES ** 3 }, (_, i) => bounds.min.x + ((i % RES) + 0.5) * (2 / RES)),
      y: Float64Array.from({ length: RES ** 3 }, (_, i) => -1 + ((Math.floor(i / RES) % RES) + 0.5) * (2 / RES)),
      z: Float64Array.from({ length: RES ** 3 }, (_, i) => -1 + (Math.floor(i / RES ** 2) + 0.5) * (2 / RES)),
    }));
    const both = proposeFromPeaks(f, model, 'union').filter((p) => p.kind === 'sphere:peak');
    const xs = both.map((p) => (p.node as Extract<SdfNode, { type: 'translate' }>).t[0]);
    expect(xs.some((x) => x > C + 0.3)).toBe(true);
    expect(xs.some((x) => x < C - 0.3)).toBe(true);
    const half = proposeFromPeaks(f, model, 'union', { halfSpace: { axis: 0, center: C } });
    expect(half.length).toBeGreaterThan(0);
    for (const p of half) expect((p.node as Extract<SdfNode, { type: 'translate' }>).t[0]).toBeGreaterThan(C - 2 / RES);
  });

  it('fitMesh fills a larger budget with mirrored pairs and improves monotonically', () => {
    const f = fieldOf(symmetric);
    const small = fitMesh(f, { maxPrimitives: 1, smoothUnion: false });
    const big = fitMesh(f, { maxPrimitives: 3, searchPrimitives: 1, smoothUnion: false, extendSmooth: 0 });
    expect(big.primitiveCount).toBe(3);
    expect(big.history.some((h) => h.kind.endsWith(':pair'))).toBe(true);
    expect(big.loss).toBeLessThan(0.5 * small.loss);
    // the two ears come out as exact mirror images
    const pts = randomPoints(100, 9);
    const t = big.tree;
    const a = evaluateNode(t, withReflections(pts, { axis: 0, center: C }));
    for (let i = 0; i < 100; i++) expect(Math.abs(a[i] - a[100 + i])).toBeLessThan(0.02);
    // symmetry: 'none' gives no pairs
    const none = fitMesh(f, { maxPrimitives: 3, searchPrimitives: 1, smoothUnion: false, extendSmooth: 0, symmetry: 'none' });
    expect(none.history.some((h) => h.kind.endsWith(':pair'))).toBe(false);
    expect(evaluateTree(t, [C, 0, 0])).toBeLessThan(0);
  });
});
