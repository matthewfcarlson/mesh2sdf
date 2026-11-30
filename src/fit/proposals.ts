/**
 * Structure proposals from the reference normals and the uncovered region
 * (RESEARCH.md option C). Each generator looks at the region the current
 * model still gets wrong (inside the mesh but outside the model for UNION,
 * the reverse for SUBTRACT), splits it into 6-connected components and
 * proposes oriented primitives per component:
 *
 *   components   PCA-oriented box / cylinder / torus and a deepest-voxel
 *                sphere for each component (not just the global deepest seed)
 *   normalBox    box whose axes are the 3 dominant (near-orthogonal) normal
 *                clusters of the component's surface; faces from the clusters
 *   cylinderFit  RANSAC cylinder of any axis: two point+normal samples give
 *                axis = n1 x n2 and a centre in the plane across it; refined
 *                by the null vector of sum(n n^T) and a 2D circle fit
 *   sphereFit    RANSAC sphere from two point+normal samples (radially
 *                consistent normals), refined by an algebraic sphere fit
 *   planeCut     (SUBTRACT only) half-space cut along a dominant normal
 *                cluster of the excess region's surface
 *
 * Surface samples are component voxels within `SURFACE_BAND` voxels of the
 * reference surface, projected onto it with q = p - ref * n. Their normal is
 * oriented as the proposed primitive's outward normal (the mesh normal for
 * UNION, its negation for SUBTRACT). All proposals are translate(rotate(prim))
 * (or a bare plane), so they keep greedy.ts's left-deep stack bounds.
 */

import { box, cylinder, plane, rotate, sphere, torus, translate, type SdfNode } from '../rpn/tree';
import { makeRng, voxelCenter, voxelSizeOf, type ReferenceField } from './samples';

export type V3 = [number, number, number];
export type Quat = [number, number, number, number];

export type ProposalGenerator = 'components' | 'normalBox' | 'cylinderFit' | 'sphereFit' | 'planeCut';
export const ALL_GENERATORS: ProposalGenerator[] = ['components', 'normalBox', 'cylinderFit', 'sphereFit', 'planeCut'];

export interface Proposal {
  op: 'union' | 'subtract';
  kind: string;
  node: SdfNode;
}

export interface ProposalOptions {
  /** Generators to run; default ALL_GENERATORS */
  generators?: ProposalGenerator[];
  /** Primitive kinds allowed ('plane' enables planeCut); default all */
  kinds?: string[];
  /** Largest components examined per call; default 3 */
  maxComponents?: number;
  /** Smallest component (voxels) worth a primitive; default 8 */
  minComponentSize?: number;
  /** RANSAC hypotheses per shape; default 150 */
  ransacIterations?: number;
  seed?: number;
}

/** Region voxels / samples within this many voxels of the surface give the oriented surface samples. */
export const SURFACE_BAND = 1.5;

// ---------- small vector / linear algebra helpers ----------

const dot = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const sub = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const add = (a: V3, b: V3): V3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const mul = (a: V3, s: number): V3 => [a[0] * s, a[1] * s, a[2] * s];
const cross = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const len = (a: V3) => Math.hypot(a[0], a[1], a[2]);
const unit = (a: V3): V3 => mul(a, 1 / (len(a) || 1));

/** Any unit vector perpendicular to unit `a`. */
function perpendicular(a: V3): V3 {
  const t: V3 = Math.abs(a[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0];
  return unit(cross(a, t));
}

/**
 * Eigen-decomposition of a symmetric 3x3 matrix (row-major, 9 entries) by
 * cyclic Jacobi. Returns eigenvalues in descending order with unit eigenvectors.
 */
export function symmetricEigen3(m: ArrayLike<number>): { values: V3; vectors: [V3, V3, V3] } {
  const a = [[m[0], m[1], m[2]], [m[3], m[4], m[5]], [m[6], m[7], m[8]]];
  const v = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  for (let sweep = 0; sweep < 50; sweep++) {
    const off = a[0][1] ** 2 + a[0][2] ** 2 + a[1][2] ** 2;
    if (off < 1e-30 * (a[0][0] ** 2 + a[1][1] ** 2 + a[2][2] ** 2 + 1e-300)) break;
    for (const [p, q] of [[0, 1], [0, 2], [1, 2]]) {
      if (Math.abs(a[p][q]) < 1e-300) continue;
      const theta = (a[q][q] - a[p][p]) / (2 * a[p][q]);
      const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
      const c = 1 / Math.sqrt(t * t + 1), s = t * c;
      for (let k = 0; k < 3; k++) {
        const akp = a[k][p], akq = a[k][q];
        a[k][p] = c * akp - s * akq;
        a[k][q] = s * akp + c * akq;
      }
      for (let k = 0; k < 3; k++) {
        const apk = a[p][k], aqk = a[q][k];
        a[p][k] = c * apk - s * aqk;
        a[q][k] = s * apk + c * aqk;
      }
      for (let k = 0; k < 3; k++) {
        const vkp = v[k][p], vkq = v[k][q];
        v[k][p] = c * vkp - s * vkq;
        v[k][q] = s * vkp + c * vkq;
      }
    }
  }
  const order = [0, 1, 2].sort((i, j) => a[j][j] - a[i][i]);
  return {
    values: order.map((i) => a[i][i]) as V3,
    vectors: order.map((i) => unit([v[0][i], v[1][i], v[2][i]])) as [V3, V3, V3],
  };
}

/**
 * Quaternion (x,y,z,w) of the rotation whose matrix columns are the
 * orthonormal frame (x, y, x cross y): it maps the primitive's local X/Y/Z
 * axes to x, y, z in world space (rotate() evaluates the child at R^-1 p).
 */
export function quatFromFrame(x: V3, y: V3): Quat {
  const ux = unit(x);
  const uy = unit(sub(y, mul(ux, dot(y, ux))));
  const uz = cross(ux, uy);
  // R = [ux uy uz] as columns
  const m00 = ux[0], m10 = ux[1], m20 = ux[2];
  const m01 = uy[0], m11 = uy[1], m21 = uy[2];
  const m02 = uz[0], m12 = uz[1], m22 = uz[2];
  const tr = m00 + m11 + m22;
  let q: Quat;
  if (tr > 0) {
    const s = Math.sqrt(tr + 1) * 2;
    q = [(m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s, s / 4];
  } else if (m00 > m11 && m00 > m22) {
    const s = Math.sqrt(1 + m00 - m11 - m22) * 2;
    q = [s / 4, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s];
  } else if (m11 > m22) {
    const s = Math.sqrt(1 + m11 - m00 - m22) * 2;
    q = [(m01 + m10) / s, s / 4, (m12 + m21) / s, (m02 - m20) / s];
  } else {
    const s = Math.sqrt(1 + m22 - m00 - m11) * 2;
    q = [(m02 + m20) / s, (m12 + m21) / s, s / 4, (m10 - m01) / s];
  }
  const l = Math.hypot(...q);
  return q.map((c) => c / l) as Quat;
}

/** Solve A x = b (n x n, row-major) by Gaussian elimination; null if singular. */
export function solveLinear(A: number[][], b: number[]): number[] | null {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]]);
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    if (Math.abs(M[p][c]) < 1e-12 * (Math.abs(M[c][c]) + 1e-300) || Math.abs(M[p][c]) < 1e-300) return null;
    [M[c], M[p]] = [M[p], M[c]];
    for (let r = 0; r < n; r++) {
      if (r === c) continue;
      const f = M[r][c] / M[c][c];
      for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k];
    }
  }
  return M.map((row, i) => row[n] / row[i]);
}

/** Algebraic least-squares sphere through points: |p|^2 = 2 c.p + k. */
export function fitSphere(points: V3[]): { center: V3; radius: number } | null {
  if (points.length < 4) return null;
  // centre the data for conditioning
  const m = mul(points.reduce((s, p) => add(s, p), [0, 0, 0] as V3), 1 / points.length);
  const A = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]];
  const b = [0, 0, 0, 0];
  for (const p0 of points) {
    const p = sub(p0, m);
    const row = [2 * p[0], 2 * p[1], 2 * p[2], 1], y = dot(p, p);
    for (let i = 0; i < 4; i++) {
      b[i] += row[i] * y;
      for (let j = 0; j < 4; j++) A[i][j] += row[i] * row[j];
    }
  }
  const x = solveLinear(A, b);
  if (!x) return null;
  const c: V3 = [x[0], x[1], x[2]];
  const r2 = x[3] + dot(c, c);
  if (!(r2 > 0)) return null;
  return { center: add(c, m), radius: Math.sqrt(r2) };
}

/** Algebraic least-squares (Kasa) circle through 2D points. */
export function fitCircle2D(points: [number, number][]): { center: [number, number]; radius: number } | null {
  if (points.length < 3) return null;
  let mx = 0, my = 0;
  for (const [x, y] of points) { mx += x; my += y; }
  mx /= points.length; my /= points.length;
  const A = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  const b = [0, 0, 0];
  for (const [x0, y0] of points) {
    const x = x0 - mx, y = y0 - my;
    const row = [2 * x, 2 * y, 1], v = x * x + y * y;
    for (let i = 0; i < 3; i++) {
      b[i] += row[i] * v;
      for (let j = 0; j < 3; j++) A[i][j] += row[i] * row[j];
    }
  }
  const s = solveLinear(A, b);
  if (!s) return null;
  const r2 = s[2] + s[0] * s[0] + s[1] * s[1];
  if (!(r2 > 0)) return null;
  return { center: [s[0] + mx, s[1] + my], radius: Math.sqrt(r2) };
}

/**
 * 6-connected components of a voxel mask (layout (z*res+y)*res+x), largest
 * first. Each component is the list of its voxel indices.
 */
export function connectedComponents(mask: ArrayLike<boolean | number>, res: number): number[][] {
  const n = res * res * res;
  const seen = new Uint8Array(n);
  const comps: number[][] = [];
  const stack: number[] = [];
  for (let s = 0; s < n; s++) {
    if (!mask[s] || seen[s]) continue;
    const comp: number[] = [];
    seen[s] = 1;
    stack.push(s);
    while (stack.length) {
      const i = stack.pop()!;
      comp.push(i);
      const x = i % res, y = Math.floor(i / res) % res, z = Math.floor(i / (res * res));
      const nb = [
        x > 0 ? i - 1 : -1, x < res - 1 ? i + 1 : -1,
        y > 0 ? i - res : -1, y < res - 1 ? i + res : -1,
        z > 0 ? i - res * res : -1, z < res - 1 ? i + res * res : -1,
      ];
      for (const j of nb) {
        if (j >= 0 && mask[j] && !seen[j]) {
          seen[j] = 1;
          stack.push(j);
        }
      }
    }
    comps.push(comp);
  }
  return comps.sort((a, b) => b.length - a.length);
}

// ---------- point / normal samples ----------

/** Oriented surface samples: points on the reference surface and the proposed primitive's outward normals. */
export interface SurfaceSamples {
  p: V3[];
  n: V3[];
}

/** Mean and covariance (row-major 3x3) of a point list. */
function moments(pts: V3[]): { mean: V3; cov: number[] } {
  const mean = mul(pts.reduce((s, p) => add(s, p), [0, 0, 0] as V3), 1 / pts.length);
  const cov = new Array(9).fill(0);
  for (const p of pts) {
    const d = sub(p, mean);
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) cov[i * 3 + j] += d[i] * d[j];
  }
  return { mean, cov: cov.map((c) => c / pts.length) };
}

/** Axis-aligned extents of points in a frame: per axis [min, max] of (p - origin) . e */
function frameRange(pts: V3[], origin: V3, axes: V3[]): [number, number][] {
  return axes.map((e) => {
    let lo = Infinity, hi = -Infinity;
    for (const p of pts) {
      const t = dot(sub(p, origin), e);
      if (t < lo) lo = t;
      if (t > hi) hi = t;
    }
    return [lo, hi] as [number, number];
  });
}

/** Box from a frame and a point set's range in it (voxel centres; +half a voxel per side). */
function boxFromRange(origin: V3, axes: [V3, V3, V3], range: [number, number][], pad: number): SdfNode {
  let c = origin;
  const h = range.map(([lo, hi], k) => {
    c = add(c, mul(axes[k], (lo + hi) / 2));
    return Math.max(pad, (hi - lo) / 2 + pad);
  });
  return translate(rotate(box(h[0], h[1], h[2]), ...quatFromFrame(axes[0], axes[1])), ...c);
}

/** Cylinder with axis `a` (local Y) at centre c. */
export function orientedCylinder(c: V3, a: V3, r: number, hh: number): SdfNode {
  const x = perpendicular(a);
  return translate(rotate(cylinder(r, hh), ...quatFromFrame(x, a)), ...c);
}

/** Torus with axis `a` (local Y) at centre c. */
export function orientedTorus(c: V3, a: V3, major: number, minor: number): SdfNode {
  const x = perpendicular(a);
  return translate(rotate(torus(major, minor), ...quatFromFrame(x, a)), ...c);
}

// ---------- RANSAC shape fits ----------

export interface SphereFit { center: V3; radius: number; inliers: number[] }
export interface CylinderFit { center: V3; axis: V3; radius: number; halfHeight: number; inliers: number[] }

interface RansacOptions {
  /** distance tolerance (length units) */
  tol: number;
  iterations: number;
  minInliers: number;
  maxRadius: number;
  minRadius: number;
  rng: () => number;
  /** sample indices to draw from (default all) */
  active?: number[];
}

const COS_30 = Math.cos(Math.PI / 6);
const SIN_20 = Math.sin(Math.PI / 9);

function sphereInliers(s: SurfaceSamples, idx: number[], c: V3, r: number, tol: number): number[] {
  const out: number[] = [];
  for (const i of idx) {
    const d = sub(s.p[i], c), l = len(d);
    if (Math.abs(l - r) < tol && l > 0 && dot(d, s.n[i]) > COS_30 * l) out.push(i);
  }
  return out;
}

/** RANSAC sphere from oriented surface samples (outward normals). */
export function ransacSphere(s: SurfaceSamples, o: RansacOptions): SphereFit | null {
  const idx = o.active ?? s.p.map((_, i) => i);
  if (idx.length < Math.max(4, o.minInliers)) return null;
  let best: SphereFit | null = null;
  for (let it = 0; it < o.iterations; it++) {
    const i = idx[Math.floor(o.rng() * idx.length)], j = idx[Math.floor(o.rng() * idx.length)];
    if (i === j) continue;
    // closest points of the inward normal lines p_i - t n_i and p_j - u n_j
    const p1 = s.p[i], p2 = s.p[j], d1 = mul(s.n[i], -1), d2 = mul(s.n[j], -1);
    const w = sub(p1, p2), b = dot(d1, d2), den = 1 - b * b;
    if (den < 0.05) continue; // nearly parallel normals
    const dd = dot(d1, w), e = dot(d2, w);
    const t = (b * e - dd) / den, u = (e - b * dd) / den;
    if (t <= 0 || u <= 0) continue;
    const c1 = add(p1, mul(d1, t)), c2 = add(p2, mul(d2, u));
    if (len(sub(c1, c2)) > 2 * o.tol) continue;
    if (Math.abs(t - u) > 2 * o.tol) continue;
    const c = mul(add(c1, c2), 0.5), r = (t + u) / 2;
    if (r < o.minRadius || r > o.maxRadius) continue;
    const inl = sphereInliers(s, idx, c, r, o.tol);
    if (!best || inl.length > best.inliers.length) best = { center: c, radius: r, inliers: inl };
  }
  if (!best || best.inliers.length < o.minInliers) return null;
  // two rounds of least-squares refinement on the inliers
  for (let round = 0; round < 2; round++) {
    const f = fitSphere(best.inliers.map((i) => s.p[i]));
    if (!f || f.radius < o.minRadius || f.radius > o.maxRadius) break;
    const inl = sphereInliers(s, idx, f.center, f.radius, o.tol);
    if (inl.length < best.inliers.length * 0.9) break;
    best = { center: f.center, radius: f.radius, inliers: inl };
  }
  return best;
}

function cylinderInliers(s: SurfaceSamples, idx: number[], c: V3, a: V3, r: number, tol: number): number[] {
  const out: number[] = [];
  for (const i of idx) {
    const n = s.n[i];
    if (Math.abs(dot(n, a)) > SIN_20) continue;
    const d = sub(s.p[i], c), radial = sub(d, mul(a, dot(d, a))), l = len(radial);
    if (Math.abs(l - r) < tol && l > 0 && dot(radial, n) > COS_30 * l) out.push(i);
  }
  return out;
}

/** RANSAC cylinder of arbitrary axis from oriented surface samples (outward normals). */
export function ransacCylinder(s: SurfaceSamples, o: RansacOptions): CylinderFit | null {
  const idx = o.active ?? s.p.map((_, i) => i);
  if (idx.length < Math.max(4, o.minInliers)) return null;
  let best: { c: V3; a: V3; r: number; inliers: number[] } | null = null;
  for (let it = 0; it < o.iterations; it++) {
    const i = idx[Math.floor(o.rng() * idx.length)], j = idx[Math.floor(o.rng() * idx.length)];
    if (i === j) continue;
    const n1 = s.n[i], n2 = s.n[j];
    const ax = cross(n1, n2), sl = len(ax);
    if (sl < Math.sin(Math.PI / 12)) continue; // need distinct normals
    const a = mul(ax, 1 / sl);
    // 2D frame across the axis
    const u = perpendicular(a), v = cross(a, u);
    const to2 = (p: V3): [number, number] => [dot(p, u), dot(p, v)];
    const q1 = to2(s.p[i]), q2 = to2(s.p[j]), m1 = to2(n1), m2 = to2(n2);
    // q1 - t m1 = q2 - k m2  ->  [-m1 m2] [t k]^T = q2 - q1
    const det = -m1[0] * m2[1] + m2[0] * m1[1];
    if (Math.abs(det) < 1e-9) continue;
    const rx = q2[0] - q1[0], ry = q2[1] - q1[1];
    const t = (rx * m2[1] - m2[0] * ry) / det;
    const k = (-m1[0] * ry + m1[1] * rx) / det;
    const l1 = Math.hypot(m1[0], m1[1]), l2 = Math.hypot(m2[0], m2[1]);
    if (t <= 0 || k <= 0) continue;
    const r1 = t * l1, r2 = k * l2;
    if (Math.abs(r1 - r2) > 2 * o.tol) continue;
    const r = (r1 + r2) / 2;
    if (r < o.minRadius || r > o.maxRadius) continue;
    const c2: [number, number] = [q1[0] - t * m1[0], q1[1] - t * m1[1]];
    const c = add(mul(u, c2[0]), mul(v, c2[1]));
    const inl = cylinderInliers(s, idx, c, a, r, o.tol);
    if (!best || inl.length > best.inliers.length) best = { c, a, r, inliers: inl };
  }
  if (!best || best.inliers.length < o.minInliers) return null;
  // refine: axis = null vector of sum(n n^T), then a 2D circle fit across it
  for (let round = 0; round < 2; round++) {
    const S = new Array(9).fill(0);
    for (const i of best.inliers) {
      const n = s.n[i];
      for (let p = 0; p < 3; p++) for (let q = 0; q < 3; q++) S[p * 3 + q] += n[p] * n[q];
    }
    let a = symmetricEigen3(S).vectors[2];
    if (dot(a, best.a) < 0) a = mul(a, -1);
    const u = perpendicular(a), v = cross(a, u);
    const circ = fitCircle2D(best.inliers.map((i) => [dot(s.p[i], u), dot(s.p[i], v)]));
    if (!circ || circ.radius < o.minRadius || circ.radius > o.maxRadius) break;
    const c = add(mul(u, circ.center[0]), mul(v, circ.center[1]));
    const inl = cylinderInliers(s, idx, c, a, circ.radius, o.tol);
    if (inl.length < best.inliers.length * 0.9) break;
    best = { c, a, r: circ.radius, inliers: inl };
  }
  // height and centre along the axis from the inliers' span
  let lo = Infinity, hi = -Infinity;
  for (const i of best.inliers) {
    const t = dot(sub(s.p[i], best.c), best.a);
    lo = Math.min(lo, t);
    hi = Math.max(hi, t);
  }
  return {
    center: add(best.c, mul(best.a, (lo + hi) / 2)), axis: best.a, radius: best.r,
    halfHeight: (hi - lo) / 2, inliers: best.inliers,
  };
}

/**
 * Dominant direction clusters of unit vectors (within `angle` of the cluster
 * axis). `signed` false treats n and -n alike (box face pairs). Returns up to
 * `max` clusters, each refined to the principal direction of its members.
 */
export function normalClusters(
  normals: V3[], options: { angle?: number; signed?: boolean; max?: number; minCount?: number; exclude?: (n: V3) => boolean; rng?: () => number } = {}
): { axis: V3; members: number[] }[] {
  const cosA = Math.cos(options.angle ?? Math.PI / 12);
  const signed = options.signed ?? false;
  const rng = options.rng ?? makeRng(3);
  const out: { axis: V3; members: number[] }[] = [];
  const free = new Set(normals.map((_, i) => i).filter((i) => !options.exclude?.(normals[i])));
  const sim = (a: V3, b: V3) => (signed ? dot(a, b) : Math.abs(dot(a, b)));
  while (out.length < (options.max ?? 3) && free.size) {
    const pool = [...free];
    const tries = pool.length <= 200 ? pool : Array.from({ length: 200 }, () => pool[Math.floor(rng() * pool.length)]);
    let bestAxis: V3 | null = null, bestCount = 0;
    for (const t of tries) {
      let c = 0;
      for (const i of pool) if (sim(normals[i], normals[t]) > cosA) c++;
      if (c > bestCount) { bestCount = c; bestAxis = normals[t]; }
    }
    if (!bestAxis || bestCount < (options.minCount ?? 3)) break;
    // refine the axis: mean (signed) or principal direction (unsigned)
    let axis: V3 = bestAxis;
    for (let round = 0; round < 2; round++) {
      const mem = pool.filter((i) => sim(normals[i], axis) > cosA);
      if (signed) axis = unit(mem.reduce((s, i) => add(s, normals[i]), [0, 0, 0] as V3));
      else {
        const S = new Array(9).fill(0);
        for (const i of mem) for (let p = 0; p < 3; p++) for (let q = 0; q < 3; q++) S[p * 3 + q] += normals[i][p] * normals[i][q];
        const e = symmetricEigen3(S).vectors[0];
        axis = dot(e, axis) < 0 ? mul(e, -1) : e;
      }
    }
    const members = pool.filter((i) => sim(normals[i], axis) > cosA);
    if (members.length < (options.minCount ?? 3)) break;
    for (const i of members) free.delete(i);
    out.push({ axis, members });
    // later clusters must be (near-)orthogonal to this one for boxes; callers filter
  }
  return out;
}

// ---------- residual peaks ----------

export interface PeakOptions {
  /** Primitive kinds allowed; default sphere, box, cylinder */
  kinds?: string[];
  /** Seeds per call (after non-maximum suppression); default 6 */
  maxSeeds?: number;
  /** Smallest seed score (voxels); default 0.5 */
  minScoreVoxels?: number;
  /** Keep only seeds with coordinate[axis] >= center - half a voxel (one side of a mirror plane) */
  halfSpace?: { axis: number; center: number };
}

/**
 * Multi-scale seeds from local maxima of the residual, not just the deepest
 * voxel of the largest region. For UNION the score of a voxel inside the
 * mesh is min(-ref, model - ref) (how much material is missing there, capped
 * by the room inside the mesh); for SUBTRACT, min(ref, ref - model) outside
 * it. Every 26-neighbourhood maximum above `minScoreVoxels` seeds a sphere
 * (radius: the room on that side of the surface), an axis-aligned box from
 * the region's extent through the seed, and a cylinder along the region's
 * longest axis. Seeds closer than the larger radius to a better seed are
 * suppressed. Thin residuals (under a voxel deep) still yield small seeds.
 */
export function proposeFromPeaks(
  field: ReferenceField, model: Float64Array, op: 'union' | 'subtract', options: PeakOptions = {}
): Proposal[] {
  const kinds = new Set(options.kinds ?? ['sphere', 'box', 'cylinder']);
  const ref = field.data, vs = voxelSizeOf(field), r = field.resolution;
  const minScore = (options.minScoreVoxels ?? 0.5) * vs;
  const score = new Float64Array(ref.length);
  for (let j = 0; j < ref.length; j++) {
    const s = op === 'union' ? Math.min(-ref[j], model[j] - ref[j]) : Math.min(ref[j], ref[j] - model[j]);
    score[j] = s > 0 ? s : 0;
  }
  const seeds: number[] = [];
  for (let z = 0; z < r; z++)
    for (let y = 0; y < r; y++)
      for (let x = 0; x < r; x++) {
        const j = (z * r + y) * r + x;
        const s = score[j];
        if (s < minScore) continue;
        let isMax = true;
        for (let dz = -1; dz <= 1 && isMax; dz++)
          for (let dy = -1; dy <= 1 && isMax; dy++)
            for (let dx = -1; dx <= 1; dx++) {
              const X = x + dx, Y = y + dy, Z = z + dz;
              if ((!dx && !dy && !dz) || X < 0 || Y < 0 || Z < 0 || X >= r || Y >= r || Z >= r) continue;
              const k = (Z * r + Y) * r + X;
              // ties: the lower index wins
              if (score[k] > s || (score[k] === s && k < j)) { isMax = false; break; }
            }
        if (isMax) seeds.push(j);
      }
  seeds.sort((a, b) => score[b] - score[a]);
  const hs = options.halfSpace;
  const kept: { c: V3; rad: number; j: number }[] = [];
  for (const j of seeds) {
    if (kept.length >= (options.maxSeeds ?? 6)) break;
    const c = voxelCenter(field, j);
    if (hs && c[hs.axis] < hs.center - 0.5 * vs) continue;
    const rad = Math.abs(ref[j]);
    if (kept.some((k) => len(sub(k.c, c)) < Math.max(k.rad, rad, 1.5 * vs))) continue;
    kept.push({ c, rad, j });
  }
  const out: Proposal[] = [];
  const inRegion = (j: number) => score[j] > 0.25 * vs;
  for (const { c, rad, j } of kept) {
    if (kinds.has('sphere')) out.push({ op, kind: 'sphere:peak', node: translate(sphere(Math.max(0.5 * vs, rad)), ...c) });
    // region extent through the seed along each axis
    const ext = [0, 1, 2].map((a) => {
      const m = [0, 0];
      [1, -1].forEach((dir, k) => {
        const p = [j % r, Math.floor(j / r) % r, Math.floor(j / (r * r))];
        for (;;) {
          p[a] += dir;
          if (p[a] < 0 || p[a] >= r) break;
          if (!inRegion((p[2] * r + p[1]) * r + p[0])) break;
          m[k]++;
        }
      });
      return m;
    });
    const half = ext.map(([p, m]) => Math.max(0.5 * vs, ((p + m + 1) * vs) / 2));
    const cs = c.map((v, a) => v + ((ext[a][0] - ext[a][1]) * vs) / 2) as V3;
    if (kinds.has('box')) out.push({ op, kind: 'box:peak', node: translate(rotate(box(half[0], half[1], half[2]), 0, 0, 0, 1), ...cs) });
    if (kinds.has('cylinder')) {
      const a = half.indexOf(Math.max(...half));
      const axis: V3 = [0, 0, 0];
      axis[a] = 1;
      const radius = Math.max(0.5 * vs, Math.min(...half.filter((_, k) => k !== a)));
      const t = [...c] as V3;
      t[a] = cs[a];
      out.push({ op, kind: 'cylinder:peak', node: orientedCylinder(t, axis, radius, half[a]) });
      // a disk across the thinnest axis (flat features such as ears)
      const s = half.indexOf(Math.min(...half));
      if (s !== a) {
        const dAxis: V3 = [0, 0, 0];
        dAxis[s] = 1;
        const others = half.filter((_, k) => k !== s);
        const td = [...c] as V3;
        td[s] = cs[s];
        out.push({ op, kind: 'cylinder:peak-disk', node: orientedCylinder(td, dAxis, (others[0] + others[1]) / 2, half[s]) });
      }
    }
  }
  return out;
}

/** One region component, in grid voxels (proposeFromRegions) or sample points (point-proposals.ts). */
export interface RegionComponent {
  /** Region points (voxel centres or samples) */
  pts: V3[];
  /** Volume represented by each point (weighted moments); default equal */
  wts?: number[];
  /** Deepest point (largest region score) and its score */
  deepest: V3;
  depth: number;
  /** The component holds the global deepest seed (already proposed by the axis-aligned seeds) */
  hasGlobalSeed: boolean;
  /** Oriented surface samples of the component */
  surf: SurfaceSamples;
}

export interface ComponentContext {
  op: 'union' | 'subtract';
  gens: Set<ProposalGenerator>;
  kinds: Set<string>;
  /** Length scale ("voxel") of the tolerances */
  vs: number;
  extent: number;
  rng: () => number;
  /** A ring (torus) is proposed when the centroid is farther than this from every region point */
  ringGap: number;
  ransacIterations?: number;
  push: (kind: string, node: SdfNode) => void;
}

/** Weighted mean and covariance of a point list. */
function weightedMoments(pts: V3[], w: number[]): { mean: V3; cov: number[] } {
  let W = 0;
  const m: V3 = [0, 0, 0];
  pts.forEach((p, i) => { W += w[i]; m[0] += w[i] * p[0]; m[1] += w[i] * p[1]; m[2] += w[i] * p[2]; });
  W = W || 1;
  const mean = mul(m, 1 / W);
  const cov = new Array(9).fill(0);
  pts.forEach((p, i) => {
    const d = sub(p, mean);
    for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) cov[a * 3 + b] += w[i] * d[a] * d[b];
  });
  return { mean, cov: cov.map((c) => c / W) };
}

/** Shape proposals for one component (the generators of the file comment). */
export function proposeForComponent(comp: RegionComponent, ctx: ComponentContext): void {
  const { op, gens, vs, extent, rng, push } = ctx;
  const tol = 0.5 * vs;
  const { pts, wts, depth, surf } = comp;
  const { mean, cov } = wts ? weightedMoments(pts, wts) : moments(pts);
  const { values: lam, vectors: E } = symmetricEigen3(cov);

  if (gens.has('components')) {
    const frame: [V3, V3, V3] = [E[0], E[1], cross(E[0], E[1])];
    push('box:pca', boxFromRange(mean, frame, frameRange(pts, mean, frame), tol));
    // cylinder along the longest axis; a disk along the shortest if the region is flat
    const [r0] = frameRange(pts, mean, [E[0]]);
    push('cylinder:pca', orientedCylinder(add(mean, mul(E[0], (r0[0] + r0[1]) / 2)), E[0],
      Math.max(tol, Math.sqrt(2 * (lam[1] + lam[2]))), Math.max(tol, (r0[1] - r0[0]) / 2 + tol)));
    if (lam[2] < 0.5 * lam[1]) {
      const [r2] = frameRange(pts, mean, [E[2]]);
      push('cylinder:pca-disk', orientedCylinder(add(mean, mul(E[2], (r2[0] + r2[1]) / 2)), E[2],
        Math.max(tol, Math.sqrt(2 * (lam[0] + lam[1]))), Math.max(tol, (r2[1] - r2[0]) / 2 + tol)));
    }
    // a ring when the centroid is far from every region voxel
    let near = Infinity;
    for (const p of pts) near = Math.min(near, len(sub(p, mean)));
    if (near > ctx.ringGap) {
      const a = E[2];
      let major = 0;
      for (const p of pts) { const d = sub(p, mean); major += len(sub(d, mul(a, dot(d, a)))); }
      major /= pts.length;
      let m2 = 0;
      for (const p of pts) { const d = sub(p, mean); const h = dot(d, a); m2 += (len(sub(d, mul(a, h))) - major) ** 2 + h * h; }
      const minor = Math.max(tol, Math.min(0.9 * major, Math.sqrt(2 * m2 / pts.length)));
      if (major > minor) push('torus:pca', orientedTorus(mean, a, major, minor));
    }
    // deepest-voxel sphere for components other than the global seed's
    if (!comp.hasGlobalSeed && depth >= tol) push('sphere:component', translate(sphere(depth), ...comp.deepest));
  }

  const minInliers = Math.max(10, Math.floor(0.1 * surf.p.length));
  const ransac = (active?: number[]): RansacOptions => ({
    tol: 0.75 * vs, iterations: ctx.ransacIterations ?? 150, minInliers,
    minRadius: tol, maxRadius: extent / 2, rng, active,
  });

  if (gens.has('normalBox') && surf.p.length >= 12) {
    const cl = normalClusters(surf.n, { max: 1, minCount: Math.max(4, Math.floor(0.08 * surf.p.length)), rng });
    if (cl.length) {
      const a1 = cl[0].axis;
      const cosOrtho = Math.cos((75 * Math.PI) / 180);
      const cl2 = normalClusters(surf.n, {
        max: 1, minCount: Math.max(4, Math.floor(0.05 * surf.p.length)), rng,
        exclude: (n) => Math.abs(dot(n, a1)) > cosOrtho,
      });
      const a2 = cl2.length ? unit(sub(cl2[0].axis, mul(a1, dot(cl2[0].axis, a1)))) : null;
      if (a2) {
        const frame: [V3, V3, V3] = [a1, a2, cross(a1, a2)];
        // per axis: face planes from the surface points of each signed cluster, else the voxel range
        const vr = frameRange(pts, mean, frame);
        const range = frame.map((e, k) => {
          let sp = 0, np = 0, sn = 0, nn = 0;
          const cosA = Math.cos(Math.PI / 12);
          surf.n.forEach((n, i) => {
            const c = dot(n, e), t = dot(sub(surf.p[i], mean), e);
            if (c > cosA) { sp += t; np++; } else if (c < -cosA) { sn += t; nn++; }
          });
          const lo = nn >= 3 ? sn / nn + tol : vr[k][0], hi = np >= 3 ? sp / np - tol : vr[k][1];
          return (hi > lo ? [lo, hi] : vr[k]) as [number, number];
        });
        push('box:normals', boxFromRange(mean, frame, range, tol));
      }
    }
  }

  if (gens.has('cylinderFit')) {
    let active: number[] | undefined;
    for (let k = 0; k < 2; k++) {
      const cf = ransacCylinder(surf, ransac(active));
      if (!cf || cf.halfHeight < vs) break;
      push('cylinder:fit', orientedCylinder(cf.center, cf.axis, cf.radius, cf.halfHeight + tol));
      const used = new Set(cf.inliers);
      active = (active ?? surf.p.map((_, i) => i)).filter((i) => !used.has(i));
    }
  }

  if (gens.has('sphereFit')) {
    let active: number[] | undefined;
    for (let k = 0; k < 2; k++) {
      const sf = ransacSphere(surf, ransac(active));
      if (!sf) break;
      push('sphere:fit', translate(sphere(sf.radius), ...sf.center));
      const used = new Set(sf.inliers);
      active = (active ?? surf.p.map((_, i) => i)).filter((i) => !used.has(i));
    }
  }

  if (gens.has('planeCut') && op === 'subtract' && surf.p.length >= 6) {
    // surf.n is already the cut's outward normal (-mesh normal)
    for (const c of normalClusters(surf.n, { signed: true, max: 2, minCount: Math.max(4, Math.floor(0.15 * surf.p.length)), rng })) {
      let off = 0;
      for (const i of c.members) off += dot(surf.p[i], c.axis);
      push('plane:cut', plane(...c.axis, off / c.members.length));
    }
  }
}

// ---------- the proposal driver ----------

/**
 * Propose primitives for the region the current model gets wrong.
 * `model` is the current tree evaluated on every voxel (null before the
 * first primitive). `normals` are unit reference normals per voxel
 * (referenceNormals(field)).
 */
export function proposeFromRegions(
  field: ReferenceField,
  normals: Float32Array,
  model: Float64Array | null,
  op: 'union' | 'subtract',
  options: ProposalOptions = {}
): Proposal[] {
  const gens = new Set(options.generators ?? ALL_GENERATORS);
  const kinds = new Set(options.kinds ?? ['sphere', 'box', 'cylinder', 'torus', 'plane']);
  const ref = field.data, vs = voxelSizeOf(field), tol = 0.5 * vs, res = field.resolution;
  const extent = field.bounds.max.x - field.bounds.min.x;
  if (op === 'subtract' && !model) return [];
  const inRegion = (j: number) =>
    op === 'union' ? ref[j] < -tol && (!model || model[j] > tol) : ref[j] > tol && model![j] < -tol;
  const score = (j: number) => (op === 'union' ? Math.min(-ref[j], model ? model[j] : Infinity) : Math.min(ref[j], -model![j]));
  const mask = new Uint8Array(ref.length);
  let globalSeed = -1, globalBest = 0;
  for (let j = 0; j < ref.length; j++) {
    if (!inRegion(j)) continue;
    mask[j] = 1;
    if (score(j) > globalBest) { globalBest = score(j); globalSeed = j; }
  }
  const comps = connectedComponents(mask, res)
    .filter((c) => c.length >= (options.minComponentSize ?? 8))
    .slice(0, options.maxComponents ?? 3);
  const sgn = op === 'union' ? 1 : -1;
  const rng = makeRng(options.seed ?? 11);
  const out: Proposal[] = [];
  const push = (kind: string, node: SdfNode) => {
    if (kinds.has(kind.split(':')[0])) out.push({ op, kind, node });
  };

  const ctx: ComponentContext = {
    op, gens, kinds, vs, extent, rng, ringGap: 1.5 * vs, ransacIterations: options.ransacIterations, push,
  };
  comps.forEach((comp) => {
    const pts = comp.map((j) => voxelCenter(field, j));
    let depth = 0, deepest = comp[0];
    for (const j of comp) if (score(j) > depth) { depth = score(j); deepest = j; }

    // oriented surface samples (component voxels near the reference surface)
    const surf: SurfaceSamples = { p: [], n: [] };
    for (const j of comp) {
      if (Math.abs(ref[j]) > SURFACE_BAND * vs) continue;
      const n: V3 = [normals[j * 3], normals[j * 3 + 1], normals[j * 3 + 2]];
      if (!(len(n) > 0.5)) continue;
      surf.p.push(sub(voxelCenter(field, j), mul(n, ref[j])));
      surf.n.push(mul(unit(n), sgn));
    }
    proposeForComponent({ pts, deepest: voxelCenter(field, deepest), depth, hasGlobalSeed: comp.includes(globalSeed), surf }, ctx);
  });
  return out;
}
