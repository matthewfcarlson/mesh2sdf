/**
 * Algorithmic initialisation (RESEARCH.md 2026-11-29 "clean fits"): a
 * left-deep UNION of ellipsoids from k-means clusters of the mesh's inside
 * voxels, instead of the greedy beam search.
 *
 *   inside points  voxel centres with field < 0 (on one side of the mirror
 *                  plane when there is one, the plane itself included)
 *   k-means        k-means++ seeding (seeded rng), Lloyd iterations
 *   ellipsoids     per cluster: centre = mean, axes = covariance eigenvectors,
 *                  semi-axes sqrt(5 lambda) (a solid ellipsoid with semi-axis a
 *                  has variance a^2 / 5 along it), at least `minRadiusVox`
 *   mirror         a cluster that reaches the plane (within a voxel) and whose
 *                  centre is within half the extent (along the plane normal)
 *                  of the ellipsoid of the cluster plus its reflection becomes
 *                  that one on-plane, symmetric ellipsoid; every
 *                  other cluster becomes a mirrored pair. The half-space
 *                  cluster count is the largest whose primitive count fits
 *                  `count`.
 *
 * Chain order: largest volume first. The result is refined (and extended)
 * by fitMeshCore like any `initialTree`.
 */

import { ellipsoid, rotate, translate, union, type SdfNode } from '../rpn/tree';
import { quatFromFrame, symmetricEigen3, type V3 } from './proposals';
import { makeRng, voxelCenter, voxelSizeOf, type ReferenceField } from './samples';
import { mirrorNode, type MirrorPlane } from './symmetry';

export interface EllipsoidInitOptions {
  /** Primitives in the result (upper bound) */
  count: number;
  /** Mirror plane: clusters on one half, mirrored pairs / on-plane ellipsoids */
  mirror?: MirrorPlane | null;
  /** k-means++ seed; default 1 */
  seed?: number;
  /** Lloyd iterations; default 40 */
  iterations?: number;
  /** Smallest semi-axis, voxels; default 0.75 */
  minRadiusVox?: number;
  /** Scale on the semi-axes (the volume ellipsoids are inscribed; > 1 grows them); default 1 */
  inflate?: number;
}

export interface InitEllipsoid {
  centre: V3;
  /** Semi-axes along `axes` */
  radii: V3;
  axes: [V3, V3, V3];
  /** Mirrored pair (true) or a single on-plane / plain ellipsoid */
  pair: boolean;
}

/** k-means of points (flat xyz) into k clusters; returns the assignment. */
export function kMeans(p: Float64Array, k: number, iterations: number, seed: number): Int32Array {
  const n = p.length / 3;
  const rng = makeRng(seed);
  const cen = new Float64Array(3 * k);
  const d2 = new Float64Array(n).fill(Infinity);
  // k-means++ seeding
  let first = Math.min(n - 1, Math.floor(rng() * n));
  for (let c = 0; c < k; c++) {
    cen.set(p.subarray(3 * first, 3 * first + 3), 3 * c);
    let tot = 0;
    for (let i = 0; i < n; i++) {
      const d = (p[3 * i] - cen[3 * c]) ** 2 + (p[3 * i + 1] - cen[3 * c + 1]) ** 2 + (p[3 * i + 2] - cen[3 * c + 2]) ** 2;
      if (d < d2[i]) d2[i] = d;
      tot += d2[i];
    }
    let r = rng() * tot;
    first = n - 1;
    for (let i = 0; i < n; i++) { r -= d2[i]; if (r <= 0) { first = i; break; } }
  }
  const asg = new Int32Array(n);
  const sum = new Float64Array(3 * k), cnt = new Float64Array(k);
  for (let it = 0; it < iterations; it++) {
    let changed = 0;
    for (let i = 0; i < n; i++) {
      let best = 0, bd = Infinity;
      for (let c = 0; c < k; c++) {
        const d = (p[3 * i] - cen[3 * c]) ** 2 + (p[3 * i + 1] - cen[3 * c + 1]) ** 2 + (p[3 * i + 2] - cen[3 * c + 2]) ** 2;
        if (d < bd) { bd = d; best = c; }
      }
      if (asg[i] !== best || it === 0) changed++;
      asg[i] = best;
    }
    sum.fill(0); cnt.fill(0);
    for (let i = 0; i < n; i++) {
      const c = asg[i];
      sum[3 * c] += p[3 * i]; sum[3 * c + 1] += p[3 * i + 1]; sum[3 * c + 2] += p[3 * i + 2]; cnt[c]++;
    }
    for (let c = 0; c < k; c++) if (cnt[c] > 0) for (let a = 0; a < 3; a++) cen[3 * c + a] = sum[3 * c + a] / cnt[c];
    if (!changed) break;
  }
  return asg;
}

/** Ellipsoid of a point cloud (mean, covariance eigenvectors, semi-axes sqrt(5 lambda)). */
function cloudEllipsoid(xs: number[], minR: number, inflate: number): Omit<InitEllipsoid, 'pair'> {
  const n = xs.length / 3;
  const m: V3 = [0, 0, 0];
  for (let i = 0; i < n; i++) for (let a = 0; a < 3; a++) m[a] += xs[3 * i + a] / n;
  const cov = new Float64Array(9);
  for (let i = 0; i < n; i++) {
    const d = [xs[3 * i] - m[0], xs[3 * i + 1] - m[1], xs[3 * i + 2] - m[2]];
    for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) cov[3 * a + b] += (d[a] * d[b]) / n;
  }
  const { values, vectors } = symmetricEigen3(cov);
  const radii = values.map((l) => Math.max(minR, inflate * Math.sqrt(5 * Math.max(0, l)))) as V3;
  return { centre: m, radii, axes: vectors };
}

/** The init ellipsoids (see the file comment); empty if the field has no inside voxels. */
export function initEllipsoids(field: ReferenceField, options: EllipsoidInitOptions): InitEllipsoid[] {
  const vs = voxelSizeOf(field);
  const minR = (options.minRadiusVox ?? 0.75) * vs, inflate = options.inflate ?? 1;
  const mirror = options.mirror ?? null;
  const pts: number[] = [];
  for (let i = 0; i < field.data.length; i++) {
    if (!(field.data[i] < 0)) continue;
    const c = voxelCenter(field, i);
    if (mirror && c[mirror.axis] < mirror.center - 0.25 * vs) continue;
    pts.push(c[0], c[1], c[2]);
  }
  const n = pts.length / 3;
  if (!n) return [];
  const P = Float64Array.from(pts);
  const build = (k: number): InitEllipsoid[] => {
    const asg = kMeans(P, k, options.iterations ?? 40, options.seed ?? 1);
    const groups: number[][] = Array.from({ length: k }, () => []);
    for (let i = 0; i < n; i++) groups[asg[i]].push(P[3 * i], P[3 * i + 1], P[3 * i + 2]);
    const out: InitEllipsoid[] = [];
    for (const g of groups) {
      if (g.length < 3) continue;
      const e = cloudEllipsoid(g, minR, inflate);
      if (!mirror) { out.push({ ...e, pair: false }); continue; }
      // On-plane test on the cluster united with its reflection: it must reach the plane and its
      // centre must lie within half of the united ellipsoid's extent along the normal (a half-space
      // cluster of a body that straddles the plane is itself cut in half, so its own extent is not used).
      const off = e.centre[mirror.axis] - mirror.center;
      let reach = Infinity;
      for (let i = mirror.axis; i < g.length; i += 3) reach = Math.min(reach, g[i] - mirror.center);
      const both = [...g];
      for (let i = 0; i < g.length; i += 3) {
        const q = [g[i], g[i + 1], g[i + 2]];
        q[mirror.axis] = 2 * mirror.center - q[mirror.axis];
        both.push(...q);
      }
      const u = cloudEllipsoid(both, minR, inflate);
      const ext = Math.sqrt(u.axes.reduce((s, ax, a) => s + (ax[mirror.axis] * u.radii[a]) ** 2, 0));
      if (reach > vs || off > 0.5 * ext) out.push({ ...e, pair: true });
      else out.push({ ...u, pair: false });
    }
    return out;
  };
  const prims = (es: InitEllipsoid[]) => es.reduce((s, e) => s + (e.pair ? 2 : 1), 0);
  let k = Math.min(n, options.count);
  let es = build(k);
  while (k > 1 && prims(es) > options.count) es = build(--k);
  return es.sort((a, b) => b.radii[0] * b.radii[1] * b.radii[2] - a.radii[0] * a.radii[1] * a.radii[2]);
}

/** Primitive node of an init ellipsoid (translate(rotate(ellipsoid))). */
export function ellipsoidNode(e: Omit<InitEllipsoid, 'pair'>): SdfNode {
  return translate(rotate(ellipsoid(...e.radii), ...quatFromFrame(e.axes[0], e.axes[1])), ...e.centre);
}

/** Left-deep UNION chain of the init ellipsoids (pairs as two links), or null if there are none. */
export function ellipsoidInitTree(field: ReferenceField, options: EllipsoidInitOptions): SdfNode | null {
  const es = initEllipsoids(field, options);
  let tree: SdfNode | null = null;
  for (const e of es) {
    const node = ellipsoidNode(e);
    const nodes = e.pair && options.mirror ? [node, mirrorNode(node, options.mirror)] : [node];
    for (const x of nodes) tree = tree ? union(tree, x) : x;
  }
  return tree;
}
