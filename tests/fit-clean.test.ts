/**
 * Clean-fit options and measures (RESEARCH.md 2026-11-29 "clean fits"):
 * the k-means ellipsoid init (ellipsoid-init.ts, FitOptions.init), the
 * roughness probe (roughness.ts, FitOptions.roughnessWeight), the minimum
 * primitive size (FitOptions.minPrimitiveSize) and the shape-quality
 * measures of dense-eval.ts (evaluateQuality).
 */
import * as fs from 'node:fs';
import * as path from 'node:path';
import { describe, expect, it } from 'vitest';
import { box, encodeRPN, ellipsoid, evaluateOnGrid, evaluateTree, sphere, translate, union, type SdfNode } from '../src/rpn';
import { fitMesh, type ReferenceField, type SampleSet } from '../src/fit';
import { ellipsoidInitTree, initEllipsoids, kMeans } from '../src/fit/ellipsoid-init';
import { makeRoughnessProbe, treeRoughness } from '../src/fit/roughness';
import { evaluateFitDense, evaluateQuality } from '../src/fit/dense-eval';
import { nodeSphere } from '../src/fit/chain-eval';
import { CLEAN_KINDS, CLEAN_MAX_BUDGET, CLEAN_MIN_BUDGET, resolveCleanDefaults } from '../src/fit/greedy';
import { parseOBJ } from '../src/mesh/obj-loader';

const RES = 24;
const bounds = { min: { x: -1, y: -1, z: -1 }, max: { x: 1, y: 1, z: 1 } };
const fieldOf = (tree: SdfNode): ReferenceField => ({ data: evaluateOnGrid(encodeRPN(tree), bounds, RES), resolution: RES, bounds });
const leaves = (t: SdfNode): SdfNode[] => (t.type === 'union' ? [...leaves(t.a), ...leaves(t.b)] : [t]);
const centreOf = (n: SdfNode): number[] => (n.type === 'translate' ? n.t : [0, 0, 0]);

describe('k-means ellipsoid init', () => {
  it('kMeans separates two blobs', () => {
    const p: number[] = [];
    for (let i = 0; i < 50; i++) p.push(-1 + 0.01 * i, 0, 0, 1 - 0.01 * i, 0.5, 0);
    const a = kMeans(Float64Array.from(p), 2, 20, 3);
    for (let i = 0; i < 100; i += 2) {
      expect(a[i]).toBe(a[0]);
      expect(a[i + 1]).toBe(a[1]);
    }
    expect(a[0]).not.toBe(a[1]);
  });

  it('recovers two separated ellipsoids (centres, semi-axes within a voxel)', () => {
    const target = union(translate(ellipsoid(0.3, 0.15, 0.15), -0.45, 0, 0), translate(ellipsoid(0.15, 0.3, 0.15), 0.45, 0.1, 0));
    const es = initEllipsoids(fieldOf(target), { count: 2 });
    expect(es).toHaveLength(2);
    const vs = 2 / RES;
    const left = es.find((e) => e.centre[0] < 0)!, right = es.find((e) => e.centre[0] > 0)!;
    expect(Math.hypot(left.centre[0] + 0.45, left.centre[1], left.centre[2])).toBeLessThan(0.5 * vs);
    expect(Math.hypot(right.centre[0] - 0.45, right.centre[1] - 0.1, right.centre[2])).toBeLessThan(0.5 * vs);
    expect(Math.abs(left.radii[0] - 0.3)).toBeLessThan(vs);
    expect(Math.abs(right.radii[0] - 0.3)).toBeLessThan(vs);
    expect(Math.abs(left.radii[2] - 0.15)).toBeLessThan(vs);
  });

  it('with a mirror plane: mirrored pairs and on-plane singles, within the count, symmetric', () => {
    const target = union(union(sphere(0.35), translate(sphere(0.2), 0.6, 0.1, 0)), translate(sphere(0.2), -0.6, 0.1, 0));
    const mirror = { axis: 0 as const, center: 0 };
    const tree = ellipsoidInitTree(fieldOf(target), { count: 3, mirror })!;
    const ls = leaves(tree);
    expect(ls.length).toBeLessThanOrEqual(3);
    expect(ls.length).toBe(3);
    // the largest (on-plane) ellipsoid first, centred on the plane
    expect(Math.abs(centreOf(ls[0])[0])).toBeLessThan(1e-9);
    // the pair: mirror images
    expect(centreOf(ls[1])[0]).toBeCloseTo(-centreOf(ls[2])[0], 9);
    for (const p of [[0.3, 0.2, 0.1], [0.6, -0.1, 0.05], [0.1, 0.4, -0.2]]) {
      expect(evaluateTree(tree, p as [number, number, number])).toBeCloseTo(evaluateTree(tree, [-p[0], p[1], p[2]]), 9);
    }
  });

  it("fitMesh init: 'ellipsoids' starts from the init and keeps the budget", () => {
    const target = union(translate(ellipsoid(0.4, 0.2, 0.2), -0.2, 0, 0), translate(sphere(0.25), 0.4, 0.15, 0));
    const r = fitMesh(fieldOf(target), { maxPrimitives: 3, init: 'ellipsoids', initPrimitives: 2, primitives: ['sphere', 'ellipsoid'], restarts: 0, symmetry: 'none' });
    expect(r.primitiveCount).toBeLessThanOrEqual(3);
    expect(r.history.slice(0, 2).every((h) => h.kind === 'ellipsoid:init')).toBe(true);
    expect(Math.sqrt(r.loss)).toBeLessThan(0.5 * (2 / RES));
  });
});

/** Near-surface sample set of a tree (points on random rays, ref = exact distance). */
function surfaceSet(tree: SdfNode, n: number): SampleSet {
  const x: number[] = [], y: number[] = [], z: number[] = [], ref: number[] = [];
  let s = 7;
  const rnd = () => ((s = (s * 16807) % 2147483647) / 2147483647);
  while (x.length < n) {
    const p: [number, number, number] = [rnd() * 2 - 1, rnd() * 2 - 1, rnd() * 2 - 1];
    const d = evaluateTree(tree, p);
    if (Math.abs(d) > 0.04) continue;
    x.push(p[0]); y.push(p[1]); z.push(p[2]); ref.push(d);
  }
  const f = (a: number[]) => Float64Array.from(a);
  return { x: f(x), y: f(y), z: f(z), ref: f(ref), weight: new Float64Array(n).fill(1) } as SampleSet;
}

describe('roughness probe', () => {
  it('a sphere is smooth, a box (edges) and a lumpy union are rough', () => {
    const vs = 0.08;
    const smooth = sphere(0.6);
    const lumpy = union(sphere(0.6), union(translate(sphere(0.12), 0.6, 0, 0), translate(sphere(0.12), 0, 0.6, 0)));
    const probe = makeRoughnessProbe(surfaceSet(smooth, 3000), vs, { bandVox: 0.5 });
    expect(probe.n).toBe(384);
    const rs = treeRoughness(smooth, probe);
    expect(rs).toBeLessThan(0.02);
    expect(treeRoughness(box(0.5, 0.5, 0.5), makeRoughnessProbe(surfaceSet(box(0.5, 0.5, 0.5), 3000), vs))).toBeGreaterThan(10 * Math.max(rs, 0.005));
    expect(treeRoughness(lumpy, probe)).toBeGreaterThan(5 * Math.max(rs, 0.005));
  });

  it('roughnessWeight 0 changes nothing; minPrimitiveSize drops small additions', () => {
    const target = union(sphere(0.5), translate(sphere(0.12), 0.55, 0.3, 0));
    const field = fieldOf(target);
    const opts = { maxPrimitives: 3, primitives: ['sphere' as const], restarts: 0, symmetry: 'none' as const, searchPrimitives: 1 };
    const a = fitMesh(field, opts);
    const b = fitMesh(field, { ...opts, roughnessWeight: 0 });
    expect(b.loss).toBe(a.loss);
    const c = fitMesh(field, { ...opts, minPrimitiveSize: 3 }); // 3 voxels = 0.25: the 0.12 bump cannot be added
    const smallAdded = leaves(c.tree).slice(1).some((n) => (nodeSphere(n)?.[3] ?? 1) < 3 * (2 / RES));
    expect(smallAdded).toBe(false);
  });
});

describe('shape-quality measures', () => {
  const mesh = parseOBJ(fs.readFileSync(path.join(__dirname, '..', 'public', 'meshes', 'sphere.obj'), 'utf-8'));
  const b = mesh.bounds;
  const c: [number, number, number] = [(b.min.x + b.max.x) / 2, (b.min.y + b.max.y) / 2, (b.min.z + b.max.z) / 2];
  const r = (b.max.x - b.min.x) / 2;
  const opts = { views: 4, imageSize: 48, curvaturePoints: 800, gridResolution: 48, mirror: { axis: 0 as const, center: c[0] } };

  it('the matching sphere scores near-perfectly, a lumpy / floating fit does not', () => {
    const good = translate(sphere(r), ...c);
    const q = evaluateQuality(mesh, good, opts);
    expect(q.areaRatio).toBeGreaterThan(0.95);
    expect(q.areaRatio).toBeLessThan(1.05);
    expect(q.components).toBe(1);
    expect(q.outsideVolumeFrac).toBeLessThan(0.03);
    expect(q.missingVolumeFrac).toBeLessThan(0.03);
    expect(q.silhouetteErr).toBeLessThan(0.03);
    expect(q.asymmetryVox).toBeLessThan(0.02);
    const bad = union(union(translate(sphere(0.8 * r), ...c), translate(sphere(0.4 * r), c[0] + 0.9 * r, c[1], c[2])),
      translate(sphere(0.12 * r), c[0] - 1.05 * r, c[1], c[2])); // detached: 0.8 r + gap
    const qb = evaluateQuality(mesh, bad, opts);
    expect(qb.componentsSignificant).toBe(2);
    expect(qb.outsideVolumeFrac).toBeGreaterThan(q.outsideVolumeFrac);
    expect(qb.missingVolumeFrac).toBeGreaterThan(0.2);
    expect(qb.silhouetteErr).toBeGreaterThan(q.silhouetteErr + 0.05);
    expect(qb.asymmetryVox).toBeGreaterThan(0.2);
    expect(qb.roughnessFit).toBeGreaterThan(q.roughnessFit);
  });

  it('evaluateFitDense reports the quality block and the p90 normal angle on request', () => {
    const d = evaluateFitDense(mesh, translate(sphere(r), ...c), { surfacePoints: 5000, gridResolution: 48, normalPoints: 1000, farFieldCells: 0, quality: { views: 2, imageSize: 24, curvaturePoints: 300 } });
    expect(d.quality).toBeDefined();
    expect(d.normalAngleP90Deg).toBeLessThanOrEqual(d.normalAngleP95Deg);
    expect(evaluateFitDense(mesh, translate(sphere(r), ...c), { surfacePoints: 2000, gridResolution: 32, normalPoints: 500, farFieldCells: 0 }).quality).toBeUndefined();
  });
});

describe('clean recipe defaults and mirror pairs', () => {
  it('resolveCleanDefaults fills budgets 16..48 only, keeps explicit values, clean: false / true', () => {
    for (const o of [{}, { maxPrimitives: 12 }, { maxPrimitives: CLEAN_MIN_BUDGET - 1 }, { maxPrimitives: CLEAN_MAX_BUDGET + 1 }, { maxPrimitives: 24, clean: false }]) {
      expect(resolveCleanDefaults(o)).toBe(o);
    }
    const r = resolveCleanDefaults({ maxPrimitives: 32 });
    expect(r).toMatchObject({ init: 'ellipsoids', initPrimitives: 18, primitives: CLEAN_KINDS, roughnessWeight: 0.3, minPrimitiveSize: 2, mirrorPairsOnly: true, replacePasses: 0, extendSmooth: 1 });
    expect(resolveCleanDefaults({ maxPrimitives: 16 }).initPrimitives).toBe(12);
    const k = resolveCleanDefaults({ maxPrimitives: 24, init: 'search', roughnessWeight: 0, primitives: ['box'] });
    expect(k).toMatchObject({ init: 'search', roughnessWeight: 0, primitives: ['box'] });
    expect(resolveCleanDefaults({ maxPrimitives: 8, clean: true }).init).toBe('ellipsoids');
  });

  it('mirrorPairsOnly: the extension adds off-plane primitives only as mirrored pairs', () => {
    const target = union(union(sphere(0.4), translate(sphere(0.18), 0.55, 0.15, 0)), translate(sphere(0.18), -0.55, 0.15, 0));
    const r = fitMesh(fieldOf(target), { maxPrimitives: 3, searchPrimitives: 1, primitives: ['sphere'], symmetry: 'x', mirrorPairsOnly: true, restarts: 0, clean: false });
    const added = r.history.slice(1).filter((h) => h.accepted);
    expect(added.length).toBeGreaterThan(0);
    for (const h of added) expect(h.kind.endsWith(':pair')).toBe(true);
    const t = r.tree;
    for (const p of [[0.5, 0.2, 0.05], [0.2, -0.1, 0.1]]) {
      expect(Math.abs(evaluateTree(t, p as [number, number, number]) - evaluateTree(t, [-p[0], p[1], p[2]]))).toBeLessThan(0.05);
    }
  });
});
