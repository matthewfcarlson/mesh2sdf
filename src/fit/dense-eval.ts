/**
 * Dense, sampling-independent evaluation of a fitted tree against its mesh
 * (used to compare fits made with different sample sources / resolutions):
 *
 *   mesh -> model   |model(p)| at N area-uniform points p on the mesh surface
 *   model -> mesh   |d_mesh(q)| (exact BVH distance) at points q on the
 *                   model's zero level set: sign changes of the model along
 *                   the edges of a fine G^3 lattice over the volume, linearly
 *                   interpolated and projected with two Newton steps; each
 *                   crossing is weighted 1 / (|n_x| + |n_y| + |n_z|) so the
 *                   weighted mean is area-uniform (edge crossings along axis a
 *                   have density |n_a| per unit area)
 *   chamfer         (mean mesh->model + weighted mean model->mesh) / 2
 *   hausdorff       max of both maxima (also the 99th percentiles)
 *   normals         angle between the model gradient (central differences)
 *                   and the face normal at a subset of the mesh points
 *   farField        model vs exact signed mesh distance at jittered volume
 *                   points, binned by the true |distance| (evaluateFarField):
 *                   signed / absolute error, over- and underestimation rates
 *
 * Distances are world units; callers divide by the mesh diagonal or a voxel.
 */

import { makeEvaluator } from './chain-eval';
import type { Mesh } from '../mesh/types';
import type { BoundingBox } from '../mesh/types';
import { buildBvh } from '../sdf/bvh';
import { computeVolumeBounds } from '../sdf/distance-field';
import { meshSignedDistance } from '../sdf/cpu-distance-field';
import { computePseudonormals, type MeshPseudonormals } from '../sdf/pseudonormals';
import type { Bvh } from '../sdf/bvh';
import type { SdfNode } from '../rpn/tree';
import { parameterize } from './params';
import type { PointSet } from './program';
import { makeRng } from './samples';
import { triangleAreas } from './surface-samples';

export interface DenseEvalOptions {
  /** Mesh surface points (default 200000) */
  surfacePoints?: number;
  /** Lattice cells per axis for the model's zero level set (default 128) */
  gridResolution?: number;
  /** Mesh points used for the normal angle (default 20000) */
  normalPoints?: number;
  /** Volume to search the model surface in (default: the padded 32^3 fit volume) */
  bounds?: BoundingBox;
  seed?: number;
  /**
   * Far-field error (evaluateFarField): jittered stratified volume points,
   * cells per axis (default 32; 0 skips it)
   */
  farFieldCells?: number;
  /** Shape-quality measures (evaluateQuality): true / options computes them; default off */
  quality?: boolean | QualityOptions;
}

export interface DistanceStats { mean: number; rms: number; p99: number; max: number; count: number }

export interface DenseEvalResult {
  meshToModel: DistanceStats;
  modelToMesh: DistanceStats;
  chamfer: number;
  hausdorff: number;
  hausdorff99: number;
  normalAngleMeanDeg: number;
  normalAngleP95Deg: number;
  normalAngleP90Deg: number;
  /** Shape-quality measures (with options.quality) */
  quality?: QualityResult;
  /** Mesh bounding-box diagonal */
  diag: number;
  /** Voxel of the default padded 32^3 volume */
  vox32: number;
  /** Model vs true mesh distance through the volume (absent with farFieldCells: 0) */
  farField?: FarFieldResult;
}

/** Default far-field bins: |true distance| edges in vox32 (last bin open). */
export const FAR_FIELD_BINS_VOX = [0, 1, 3, 8] as const;

/**
 * Errors of the model distance m against the true signed mesh distance t in
 * one |t| bin. Distances are world units. "Over" means |m| > |t| + tol: the
 * model claims more free space than there is around the mesh surface, so a
 * sphere tracer stepping by |m| can step past the mesh surface (though not
 * past the model's own zero set while the model is 1-Lipschitz).
 */
export interface FarFieldBin {
  /** |t| range in vox32 ([lo, hi), hi Infinity for the last bin) */
  loVox: number;
  hiVox: number;
  count: number;
  /** mean of m - t */
  meanSigned: number;
  /** mean / rms of |m - t| */
  meanAbs: number;
  rms: number;
  /** fraction with |m| > |t| + tol */
  overRate: number;
  /** fraction with |m| > |t| + bigTol (default 1 vox) */
  overRateBig: number;
  /** fraction with |m| < |t| - tol */
  underRate: number;
  /** max of |m| - |t| (0 if never above) */
  maxOver: number;
  /** fraction with sign(m) != sign(t) */
  signMismatchRate: number;
}

export interface FarFieldResult {
  bins: FarFieldBin[];
  /** Tolerance used for over / under (world units) */
  tol: number;
  /** All points together */
  all: FarFieldBin;
}

export interface FarFieldOptions {
  /** Volume (default: the padded 32^3 fit volume of the mesh) */
  bounds?: BoundingBox;
  /** Jittered stratified points: one per cell of cells^3 (default 32) */
  cells?: number;
  /** Bin edges of |t| in vox32 (default FAR_FIELD_BINS_VOX) */
  binsVox?: readonly number[];
  /** over / under tolerance in vox32 (default 0.1) */
  tolVox?: number;
  /** overRateBig tolerance in vox32 (default 1) */
  bigTolVox?: number;
  seed?: number;
}

/**
 * Far-field error of a fitted tree: model vs exact signed mesh distance (BVH,
 * pseudonormal sign) at one jittered point per cell of a cells^3 lattice over
 * the volume, binned by the true |distance| (see FarFieldBin).
 */
export function evaluateFarField(mesh: Mesh, tree: SdfNode, options: FarFieldOptions = {}): FarFieldResult {
  const vol = computeVolumeBounds(mesh.bounds, { resolution: 32, padding: 0.1 });
  const b = options.bounds ?? vol.bounds;
  const vox = vol.voxelSize;
  const C = Math.max(1, Math.floor(options.cells ?? 32));
  const edges = (options.binsVox ?? FAR_FIELD_BINS_VOX).map((e) => e * vox);
  const tol = (options.tolVox ?? 0.1) * vox, bigTol = (options.bigTolVox ?? 1) * vox;
  const rng = makeRng(options.seed ?? 7);
  const n = C * C * C;
  const pts = { x: new Float64Array(n), y: new Float64Array(n), z: new Float64Array(n) };
  const sx = (b.max.x - b.min.x) / C, sy = (b.max.y - b.min.y) / C, sz = (b.max.z - b.min.z) / C;
  let o = 0;
  for (let k = 0; k < C; k++)
    for (let j = 0; j < C; j++)
      for (let i = 0; i < C; i++, o++) {
        pts.x[o] = b.min.x + (i + rng()) * sx;
        pts.y[o] = b.min.y + (j + rng()) * sy;
        pts.z[o] = b.min.z + (k + rng()) * sz;
      }
  const m = evaluateTreeAt(tree, pts);
  const bvh = mesh.triangleCount >= 16 ? buildBvh(mesh) : undefined;
  const pn = computePseudonormals(mesh);
  const t = new Float64Array(n);
  for (let i = 0; i < n; i++) t[i] = meshSignedDistance(mesh, [pts.x[i], pts.y[i], pts.z[i]], pn, { bvh }).distance;
  const binOf = (a: number) => {
    let k = 0;
    while (k + 1 < edges.length && a >= edges[k + 1]) k++;
    return k;
  };
  const acc = (lo: number, hi: number) => ({ lo, hi, count: 0, s: 0, a: 0, a2: 0, over: 0, overBig: 0, under: 0, maxOver: 0, sign: 0 });
  const bins = edges.map((e, k) => acc(e, k + 1 < edges.length ? edges[k + 1] : Infinity));
  const all = acc(0, Infinity);
  for (let i = 0; i < n; i++) {
    const at = Math.abs(t[i]), am = Math.abs(m[i]), e = m[i] - t[i];
    for (const q of [bins[binOf(at)], all]) {
      q.count++; q.s += e; q.a += Math.abs(e); q.a2 += e * e;
      if (am > at + tol) q.over++;
      if (am > at + bigTol) q.overBig++;
      if (am < at - tol) q.under++;
      q.maxOver = Math.max(q.maxOver, am - at);
      if ((m[i] < 0) !== (t[i] < 0)) q.sign++;
    }
  }
  const fin = (q: ReturnType<typeof acc>): FarFieldBin => {
    const c = q.count || 1;
    return {
      loVox: q.lo / vox, hiVox: q.hi / vox, count: q.count,
      meanSigned: q.s / c, meanAbs: q.a / c, rms: Math.sqrt(q.a2 / c),
      overRate: q.over / c, overRateBig: q.overBig / c, underRate: q.under / c, maxOver: q.maxOver, signMismatchRate: q.sign / c,
    };
  };
  return { bins: bins.map(fin), tol, all: fin(all) };
}

/** Evaluate a tree at many points in chunks (bounded evaluator memory). */
export function evaluateTreeAt(tree: SdfNode, pts: PointSet, chunk = 65536): Float64Array {
  const { param, raw } = parameterize(tree);
  const n = pts.x.length, out = new Float64Array(n);
  for (let a = 0; a < n; a += chunk) {
    const b = Math.min(n, a + chunk);
    const sub = { x: pts.x.subarray(a, b), y: pts.y.subarray(a, b), z: pts.z.subarray(a, b) };
    out.set(makeEvaluator(param, sub).forward(raw), a);
  }
  return out;
}

function stats(v: ArrayLike<number>, w?: ArrayLike<number>): DistanceStats {
  const n = v.length;
  if (!n) return { mean: 0, rms: 0, p99: 0, max: 0, count: 0 };
  let s = 0, s2 = 0, W = 0, max = 0;
  for (let i = 0; i < n; i++) {
    const wi = w ? w[i] : 1;
    s += wi * v[i]; s2 += wi * v[i] * v[i]; W += wi;
    if (v[i] > max) max = v[i];
  }
  // weighted 99th percentile
  const idx = Array.from({ length: n }, (_, i) => i).sort((a, b) => v[a] - v[b]);
  let acc = 0, p99 = max;
  for (const i of idx) {
    acc += w ? w[i] : 1;
    if (acc >= 0.99 * W) { p99 = v[i]; break; }
  }
  return { mean: s / W, rms: Math.sqrt(s2 / W), p99, max, count: n };
}

/** Area-uniform random points on the mesh surface (with their triangle). */
export function meshSurfacePoints(mesh: Mesh, count: number, seed = 1): { pts: PointSet; tri: Uint32Array } {
  const areas = triangleAreas(mesh);
  const cum = new Float64Array(areas.length);
  let A = 0;
  for (let t = 0; t < areas.length; t++) { A += areas[t]; cum[t] = A; }
  const rng = makeRng(seed);
  const v = mesh.vertices, ix = mesh.indices;
  const pts = { x: new Float64Array(count), y: new Float64Array(count), z: new Float64Array(count) };
  const tri = new Uint32Array(count);
  for (let i = 0; i < count; i++) {
    const target = rng() * A;
    let lo = 0, hi = areas.length - 1;
    while (lo < hi) { const m = (lo + hi) >> 1; if (cum[m] < target) lo = m + 1; else hi = m; }
    const t = lo;
    const p = ix[t * 3] * 3, q = ix[t * 3 + 1] * 3, r = ix[t * 3 + 2] * 3;
    const s = Math.sqrt(rng()), u = rng();
    const a = 1 - s, b = s * (1 - u), c = s * u;
    pts.x[i] = a * v[p] + b * v[q] + c * v[r];
    pts.y[i] = a * v[p + 1] + b * v[q + 1] + c * v[r + 1];
    pts.z[i] = a * v[p + 2] + b * v[q + 2] + c * v[r + 2];
    tri[i] = t;
  }
  return { pts, tri };
}

/** Central-difference gradients of the tree at points (step h). */
function gradients(tree: SdfNode, pts: PointSet, h: number): { gx: Float64Array; gy: Float64Array; gz: Float64Array } {
  const shift = (axis: number, s: number): PointSet => {
    const q = { x: Float64Array.from(pts.x), y: Float64Array.from(pts.y), z: Float64Array.from(pts.z) };
    const c = axis === 0 ? q.x : axis === 1 ? q.y : q.z;
    for (let i = 0; i < c.length; i++) c[i] += s;
    return q;
  };
  const g = [0, 1, 2].map((a) => {
    const fp = evaluateTreeAt(tree, shift(a, h)), fm = evaluateTreeAt(tree, shift(a, -h));
    return fp.map((v, i) => (v - fm[i]) / (2 * h));
  });
  return { gx: g[0], gy: g[1], gz: g[2] };
}

/** Points on the tree's zero level set (lattice edge crossings, Newton-projected) and their area weights. */
export function modelSurfacePoints(tree: SdfNode, bounds: BoundingBox, G: number): { pts: PointSet; weight: Float64Array; lattice: Float64Array; cell: number[] } {
  const N = G + 1;
  const size = [bounds.max.x - bounds.min.x, bounds.max.y - bounds.min.y, bounds.max.z - bounds.min.z];
  const cell = size.map((s) => s / G);
  const lat = { x: new Float64Array(N * N * N), y: new Float64Array(N * N * N), z: new Float64Array(N * N * N) };
  for (let k = 0; k < N; k++)
    for (let j = 0; j < N; j++)
      for (let i = 0; i < N; i++) {
        const o = (k * N + j) * N + i;
        lat.x[o] = bounds.min.x + i * cell[0]; lat.y[o] = bounds.min.y + j * cell[1]; lat.z[o] = bounds.min.z + k * cell[2];
      }
  const f = evaluateTreeAt(tree, lat);
  const xs: number[] = [], ys: number[] = [], zs: number[] = [];
  const strides = [1, N, N * N];
  for (let k = 0; k < N; k++)
    for (let j = 0; j < N; j++)
      for (let i = 0; i < N; i++) {
        const o = (k * N + j) * N + i;
        const c = [i, j, k];
        for (let a = 0; a < 3; a++) {
          if (c[a] === G) continue;
          const o2 = o + strides[a];
          const f0 = f[o], f1 = f[o2];
          if ((f0 < 0) === (f1 < 0)) continue;
          const t = f0 / (f0 - f1);
          xs.push(lat.x[o] + t * (lat.x[o2] - lat.x[o]));
          ys.push(lat.y[o] + t * (lat.y[o2] - lat.y[o]));
          zs.push(lat.z[o] + t * (lat.z[o2] - lat.z[o]));
        }
      }
  const pts = { x: Float64Array.from(xs), y: Float64Array.from(ys), z: Float64Array.from(zs) };
  const h = 1e-3 * Math.min(...cell);
  let g = gradients(tree, pts, h);
  for (let it = 0; it < 2; it++) {
    const v = evaluateTreeAt(tree, pts);
    for (let i = 0; i < v.length; i++) {
      const l2 = g.gx[i] ** 2 + g.gy[i] ** 2 + g.gz[i] ** 2;
      if (!(l2 > 1e-12)) continue;
      // keep the step within a cell (no jumps to another sheet)
      const s = Math.max(-cell[0], Math.min(cell[0], v[i] / Math.sqrt(l2))) / Math.sqrt(l2);
      pts.x[i] -= s * g.gx[i]; pts.y[i] -= s * g.gy[i]; pts.z[i] -= s * g.gz[i];
    }
    g = gradients(tree, pts, h);
  }
  const weight = new Float64Array(pts.x.length);
  for (let i = 0; i < weight.length; i++) {
    const l = Math.hypot(g.gx[i], g.gy[i], g.gz[i]) || 1;
    weight[i] = 1 / Math.max(1, (Math.abs(g.gx[i]) + Math.abs(g.gy[i]) + Math.abs(g.gz[i])) / l);
  }
  return { pts, weight, lattice: f, cell };
}

export function evaluateFitDense(mesh: Mesh, tree: SdfNode, options: DenseEvalOptions = {}): DenseEvalResult {
  const vol = computeVolumeBounds(mesh.bounds, { resolution: 32, padding: 0.1 });
  const bounds = options.bounds ?? vol.bounds;
  const b = mesh.bounds;
  const diag = Math.hypot(b.max.x - b.min.x, b.max.y - b.min.y, b.max.z - b.min.z);
  const { pts, tri } = meshSurfacePoints(mesh, options.surfacePoints ?? 200000, options.seed ?? 1);
  const fm = evaluateTreeAt(tree, pts);
  const meshToModel = stats(fm.map(Math.abs));

  const ms = modelSurfacePoints(tree, bounds, options.gridResolution ?? 128);
  const bvh = mesh.triangleCount >= 16 ? buildBvh(mesh) : undefined;
  const pn = computePseudonormals(mesh);
  const dm = new Float64Array(ms.pts.x.length);
  for (let i = 0; i < dm.length; i++) {
    dm[i] = Math.abs(meshSignedDistance(mesh, [ms.pts.x[i], ms.pts.y[i], ms.pts.z[i]], pn, { bvh }).distance);
  }
  const modelToMesh = stats(dm, ms.weight);

  // normal angle at a subset of the mesh points
  const nN = Math.min(options.normalPoints ?? 20000, pts.x.length);
  const sub = { x: pts.x.slice(0, nN), y: pts.y.slice(0, nN), z: pts.z.slice(0, nN) };
  const g = gradients(tree, sub, 1e-3 * vol.voxelSize);
  const v = mesh.vertices, ix = mesh.indices;
  const angles = new Float64Array(nN);
  for (let i = 0; i < nN; i++) {
    const t = tri[i];
    const p = ix[t * 3] * 3, q = ix[t * 3 + 1] * 3, r = ix[t * 3 + 2] * 3;
    const ux = v[q] - v[p], uy = v[q + 1] - v[p + 1], uz = v[q + 2] - v[p + 2];
    const wx = v[r] - v[p], wy = v[r + 1] - v[p + 1], wz = v[r + 2] - v[p + 2];
    const nx = uy * wz - uz * wy, ny = uz * wx - ux * wz, nz = ux * wy - uy * wx;
    const ln = Math.hypot(nx, ny, nz) || 1, lg = Math.hypot(g.gx[i], g.gy[i], g.gz[i]) || 1;
    const c = Math.max(-1, Math.min(1, (nx * g.gx[i] + ny * g.gy[i] + nz * g.gz[i]) / (ln * lg)));
    angles[i] = (Math.acos(c) * 180) / Math.PI;
  }
  const as = stats(angles);
  const ffCells = options.farFieldCells ?? 32;
  const q = options.quality;
  const quality = q
    ? evaluateQuality(mesh, tree, { ...(typeof q === 'object' ? q : {}), bounds, modelSurface: { weight: ms.weight, lattice: ms.lattice, cell: ms.cell, G: options.gridResolution ?? 128 }, bvh, pn })
    : undefined;
  return {
    ...(quality ? { quality } : {}),
    ...(ffCells > 0 ? { farField: evaluateFarField(mesh, tree, { bounds, cells: ffCells, seed: (options.seed ?? 1) + 6 }) } : {}),
    meshToModel, modelToMesh,
    chamfer: (meshToModel.mean + modelToMesh.mean) / 2,
    hausdorff: Math.max(meshToModel.max, modelToMesh.max),
    hausdorff99: Math.max(meshToModel.p99, modelToMesh.p99),
    normalAngleMeanDeg: as.mean, normalAngleP95Deg: percentile(angles, 0.95), normalAngleP90Deg: percentile(angles, 0.9),
    diag, vox32: vol.voxelSize,
  };
}

function percentile(v: ArrayLike<number>, q: number): number {
  const s = Float64Array.from(v).sort();
  return s.length ? s[Math.min(s.length - 1, Math.floor(q * s.length))] : 0;
}

/** Options of evaluateQuality (shape-quality measures beyond distance / normal error). */
export interface QualityOptions {
  /** Volume for the model surface lattice (default: the padded 32^3 fit volume) */
  bounds?: BoundingBox;
  /** Lattice cells per axis when no `modelSurface` is passed (default 128) */
  gridResolution?: number;
  /** Mesh points for the curvature / roughness measure (default 4000) */
  curvaturePoints?: number;
  /** Finite-difference step of the Laplacian, vox32 (default 1) */
  curvatureStepVox?: number;
  /** Neighbours of the local curvature mean (default 12) */
  curvatureNeighbours?: number;
  /** Orthographic views at azimuth 360 k / views, elevation 15 deg (default 8; 0 skips the image measures) */
  views?: number;
  /** Pixels per side of each view (default 128) */
  imageSize?: number;
  /** A component counts as significant at >= this fraction of the model's inside volume (default 0.002) */
  componentMinFraction?: number;
  seed?: number;
  /** Mirror plane of the mesh for the asymmetry measure (e.g. resolveMirror(field)); none: asymmetry 0 */
  mirror?: { axis: 0 | 1 | 2; center: number } | null;
  /** Reuse of evaluateFitDense's work (internal) */
  modelSurface?: { weight: Float64Array; lattice: Float64Array; cell: number[]; G: number };
  bvh?: Bvh;
  pn?: MeshPseudonormals;
}

/**
 * Shape-quality measures of a fit (RESEARCH.md 2026-11-29 "clean fits"). Curvatures and
 * depths are in vox32 units (curvature = Laplacian of the distance at mesh surface points,
 * i.e. the sum of principal curvatures, times vox32).
 */
export interface QualityResult {
  /** Model surface area / mesh surface area (lumpy or cut-up fits have extra area) */
  areaRatio: number;
  /** 6-connected inside components of the model on the lattice, and those >= componentMinFraction of its volume */
  components: number;
  componentsSignificant: number;
  /** Model material outside the mesh / mesh volume */
  outsideVolumeFrac: number;
  /** Mesh volume not covered by the model / mesh volume */
  missingVolumeFrac: number;
  /** mean |curvature_fit - curvature_mesh| at mesh points */
  curvatureErr: number;
  /** Local curvature variation |k - mean of its neighbours' k| of the fit / of the mesh (mean over all points) */
  roughnessFit: number;
  roughnessRef: number;
  /** mean(roughness_fit - roughness_mesh) over the points where the mesh is smooth (its variation <= median) */
  roughnessExcess: number;
  /** mean |fit(p) - fit(mirror(p))| at mesh points (vox32), and the same for the mesh's own distance */
  asymmetryVox: number;
  asymmetryRefVox: number;
  /** Silhouette error per view: |fit XOR mesh| / |fit OR mesh| pixel masks, mean over views */
  silhouetteErr: number;
  /** mean |depth_fit - depth_mesh| (vox32) where both are hit */
  depthErrVox: number;
  /** mean angle between the fit gradient and the hit face normal (deg) where both are hit */
  imageNormalDeg: number;
}

/** First hit of a ray with the mesh (BVH traversal): distance and unit face normal, or null. */
export function rayMesh(bvh: Bvh, o: number[], d: number[]): { t: number; n: number[]; tri: number } | null {
  const m = bvh.mesh, v = m.vertices, ix = m.indices;
  const inv = [1 / d[0], 1 / d[1], 1 / d[2]];
  let best = Infinity, bestTri = -1;
  const stack = [0];
  while (stack.length) {
    const node = stack.pop()!;
    const b = bvh.bounds;
    let t0 = 0, t1 = best;
    for (let k = 0; k < 3; k++) {
      let a = (b[node * 6 + k] - o[k]) * inv[k], c = (b[node * 6 + 3 + k] - o[k]) * inv[k];
      if (a > c) [a, c] = [c, a];
      if (a > t0) t0 = a;
      if (c < t1) t1 = c;
    }
    if (t0 > t1) continue;
    const cnt = bvh.count[node];
    if (cnt > 0) {
      for (let i = bvh.start[node]; i < bvh.start[node] + cnt; i++) {
        const t = bvh.order[i];
        const i0 = ix[3 * t] * 3, i1 = ix[3 * t + 1] * 3, i2 = ix[3 * t + 2] * 3;
        const e1x = v[i1] - v[i0], e1y = v[i1 + 1] - v[i0 + 1], e1z = v[i1 + 2] - v[i0 + 2];
        const e2x = v[i2] - v[i0], e2y = v[i2 + 1] - v[i0 + 1], e2z = v[i2 + 2] - v[i0 + 2];
        const px = d[1] * e2z - d[2] * e2y, py = d[2] * e2x - d[0] * e2z, pz = d[0] * e2y - d[1] * e2x;
        const det = e1x * px + e1y * py + e1z * pz;
        if (Math.abs(det) < 1e-14) continue;
        const id = 1 / det;
        const tx = o[0] - v[i0], ty = o[1] - v[i0 + 1], tz = o[2] - v[i0 + 2];
        const u = (tx * px + ty * py + tz * pz) * id;
        if (u < 0 || u > 1) continue;
        const qx = ty * e1z - tz * e1y, qy = tz * e1x - tx * e1z, qz = tx * e1y - ty * e1x;
        const w = (d[0] * qx + d[1] * qy + d[2] * qz) * id;
        if (w < 0 || u + w > 1) continue;
        const tt = (e2x * qx + e2y * qy + e2z * qz) * id;
        if (tt > 0 && tt < best) { best = tt; bestTri = t; }
      }
    } else {
      stack.push(bvh.right[node], node + 1);
    }
  }
  if (bestTri < 0) return null;
  const i0 = ix[3 * bestTri] * 3, i1 = ix[3 * bestTri + 1] * 3, i2 = ix[3 * bestTri + 2] * 3;
  const e1 = [v[i1] - v[i0], v[i1 + 1] - v[i0 + 1], v[i1 + 2] - v[i0 + 2]], e2 = [v[i2] - v[i0], v[i2 + 1] - v[i0 + 1], v[i2 + 2] - v[i0 + 2]];
  const n = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
  const l = Math.hypot(n[0], n[1], n[2]) || 1;
  return { t: best, n: n.map((x) => x / l), tri: bestTri };
}

/** Laplacian (sum of second central differences, step h) of a distance function at points. */
function laplacian(f: (q: PointSet) => Float64Array, pts: PointSet, h: number): Float64Array {
  const n = pts.x.length;
  const q = { x: new Float64Array(7 * n), y: new Float64Array(7 * n), z: new Float64Array(7 * n) };
  for (let i = 0; i < n; i++) {
    for (let k = 0; k < 7; k++) {
      const a = k === 0 ? -1 : (k - 1) >> 1, s = k === 0 ? 0 : k % 2 ? h : -h;
      q.x[k * n + i] = pts.x[i] + (a === 0 ? s : 0);
      q.y[k * n + i] = pts.y[i] + (a === 1 ? s : 0);
      q.z[k * n + i] = pts.z[i] + (a === 2 ? s : 0);
    }
  }
  const v = f(q), out = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let s = -6 * v[i];
    for (let k = 1; k < 7; k++) s += v[k * n + i];
    out[i] = s / (h * h);
  }
  return out;
}

/** k nearest neighbours (brute force) of each point, by index. */
function knn(pts: PointSet, k: number): Int32Array {
  const n = pts.x.length, out = new Int32Array(n * k);
  const bd = new Float64Array(k), bi = new Int32Array(k);
  for (let i = 0; i < n; i++) {
    bd.fill(Infinity); bi.fill(-1);
    for (let j = 0; j < n; j++) {
      if (j === i) continue;
      const d = (pts.x[i] - pts.x[j]) ** 2 + (pts.y[i] - pts.y[j]) ** 2 + (pts.z[i] - pts.z[j]) ** 2;
      if (d >= bd[k - 1]) continue;
      let m = k - 1;
      while (m > 0 && bd[m - 1] > d) { bd[m] = bd[m - 1]; bi[m] = bi[m - 1]; m--; }
      bd[m] = d; bi[m] = j;
    }
    out.set(bi, i * k);
  }
  return out;
}

/** Local variation |k_i - mean of k over its neighbours| per point. */
function localVariation(k: Float64Array, nb: Int32Array, K: number): Float64Array {
  const out = new Float64Array(k.length);
  for (let i = 0; i < k.length; i++) {
    let s = 0, c = 0;
    for (let j = 0; j < K; j++) { const o = nb[i * K + j]; if (o >= 0) { s += k[o]; c++; } }
    out[i] = Math.abs(k[i] - (c ? s / c : k[i]));
  }
  return out;
}

/** Shape-quality measures of a fitted tree against its mesh (see QualityResult). */
export function evaluateQuality(mesh: Mesh, tree: SdfNode, options: QualityOptions = {}): QualityResult {
  const vol = computeVolumeBounds(mesh.bounds, { resolution: 32, padding: 0.1 });
  const vox = vol.voxelSize;
  const bounds = options.bounds ?? vol.bounds;
  const bvh = options.bvh ?? buildBvh(mesh);
  const pn = options.pn ?? computePseudonormals(mesh);
  const meshDist = (q: PointSet) => {
    const o = new Float64Array(q.x.length);
    for (let i = 0; i < o.length; i++) o[i] = meshSignedDistance(mesh, [q.x[i], q.y[i], q.z[i]], pn, { bvh }).distance;
    return o;
  };
  const seed = options.seed ?? 1;

  // (b) area and (c) components / volumes from the model lattice
  let msurf = options.modelSurface;
  if (!msurf) {
    const G = options.gridResolution ?? 128;
    const r = modelSurfacePoints(tree, bounds, G);
    msurf = { weight: r.weight, lattice: r.lattice, cell: r.cell, G };
  }
  const { lattice: f, cell, G } = msurf;
  let wsum = 0;
  for (let i = 0; i < msurf.weight.length; i++) wsum += msurf.weight[i];
  const fitArea = wsum * cell[0] * cell[1]; // crossings per unit area = |n|_1 / cell^2 (cubic cells)
  const meshArea = triangleAreas(mesh).reduce((a, b) => a + b, 0);
  const N = G + 1, NN = N * N * N;
  const label = new Int32Array(NN).fill(-1);
  const sizes: number[] = [];
  const queue = new Int32Array(NN);
  let insideCount = 0;
  for (let s0 = 0; s0 < NN; s0++) {
    if (!(f[s0] < 0) || label[s0] >= 0) continue;
    const id = sizes.length;
    let head = 0, tail = 0, size = 0;
    queue[tail++] = s0; label[s0] = id;
    while (head < tail) {
      const o = queue[head++];
      size++;
      const i = o % N, j = Math.floor(o / N) % N, k = Math.floor(o / (N * N));
      const nbs = [i > 0 ? o - 1 : -1, i < G ? o + 1 : -1, j > 0 ? o - N : -1, j < G ? o + N : -1, k > 0 ? o - N * N : -1, k < G ? o + N * N : -1];
      for (const q of nbs) if (q >= 0 && f[q] < 0 && label[q] < 0) { label[q] = id; queue[tail++] = q; }
    }
    sizes.push(size);
    insideCount += size;
  }
  const minC = (options.componentMinFraction ?? 0.002) * insideCount;
  // outside / missing volume on a stride-s sub-lattice (mesh distance only at model-inside nodes)
  const st = Math.max(1, Math.round(G / 64));
  const sub: number[] = [];
  for (let k = 0; k < N; k += st) for (let j = 0; j < N; j += st) for (let i = 0; i < N; i += st) {
    sub.push((k * N + j) * N + i);
  }
  const sp = { x: new Float64Array(sub.length), y: new Float64Array(sub.length), z: new Float64Array(sub.length) };
  sub.forEach((o, n) => {
    sp.x[n] = bounds.min.x + (o % N) * cell[0];
    sp.y[n] = bounds.min.y + (Math.floor(o / N) % N) * cell[1];
    sp.z[n] = bounds.min.z + Math.floor(o / (N * N)) * cell[2];
  });
  const td = meshDist(sp);
  const cellVol = cell[0] * cell[1] * cell[2] * st * st * st;
  let outside = 0, both = 0, inMesh = 0;
  for (let n = 0; n < td.length; n++) {
    const a = f[sub[n]] < 0, m = td[n] <= 0;
    if (m) inMesh++;
    if (a && !m) outside++;
    if (a && m) both++;
  }
  // (sampled rather than meshVolume(): meshes with overlapping shells, e.g. suzanne's eyes, would count twice)
  const mvol = Math.max(inMesh * cellVol, 1e-30);

  // (e) curvature / roughness at mesh points
  const nc = options.curvaturePoints ?? 4000;
  const { pts } = meshSurfacePoints(mesh, nc, seed + 11);
  const h = (options.curvatureStepVox ?? 1) * vox;
  const kFit = laplacian((q) => evaluateTreeAt(tree, q), pts, h).map((x) => x * vox);
  const kRef = laplacian(meshDist, pts, h).map((x) => x * vox);
  const K = options.curvatureNeighbours ?? 12;
  const nb = knn(pts, K);
  const rFit = localVariation(kFit, nb, K), rRef = localVariation(kRef, nb, K);
  const medRef = percentile(rRef, 0.5);
  let cErr = 0, rf = 0, rr = 0, ex = 0, exN = 0;
  for (let i = 0; i < nc; i++) {
    cErr += Math.abs(kFit[i] - kRef[i]); rf += rFit[i]; rr += rRef[i];
    if (rRef[i] <= medRef) { ex += rFit[i] - rRef[i]; exN++; }
  }

  // mirror asymmetry at the curvature points
  let asym = 0, asymRef = 0;
  if (options.mirror) {
    const { axis, center } = options.mirror;
    const mp = { x: Float64Array.from(pts.x), y: Float64Array.from(pts.y), z: Float64Array.from(pts.z) };
    const c = axis === 0 ? mp.x : axis === 1 ? mp.y : mp.z;
    for (let i = 0; i < c.length; i++) c[i] = 2 * center - c[i];
    const a = evaluateTreeAt(tree, pts), b = evaluateTreeAt(tree, mp), rb = meshDist(mp);
    for (let i = 0; i < nc; i++) { asym += Math.abs(a[i] - b[i]); asymRef += Math.abs(rb[i]); }
    asym /= nc * vox; asymRef /= nc * vox;
  }

  // (f) orthographic views: silhouette / depth / normal error
  const views = options.views ?? 8, S = options.imageSize ?? 128;
  let silErr = 0, depthErr = 0, depthN = 0, nAng = 0;
  if (views > 0) {
    const b = mesh.bounds;
    const c = [(b.min.x + b.max.x) / 2, (b.min.y + b.max.y) / 2, (b.min.z + b.max.z) / 2];
    const R = Math.hypot(b.max.x - b.min.x, b.max.y - b.min.y, b.max.z - b.min.z) / 2 * 1.05;
    const nr = views * S * S;
    const ox = new Float64Array(nr), oy = new Float64Array(nr), oz = new Float64Array(nr);
    const dirs: number[][] = [];
    const meshT = new Float64Array(nr).fill(Infinity);
    const meshN: number[][] = new Array(nr);
    for (let vi = 0; vi < views; vi++) {
      const az = (2 * Math.PI * vi) / views, el = (15 * Math.PI) / 180;
      const back = [Math.sin(az) * Math.cos(el), Math.sin(el), Math.cos(az) * Math.cos(el)];
      const d = back.map((x) => -x);
      const rl = Math.hypot(d[0], d[2]);
      const r0 = [-d[2] / rl, 0, d[0] / rl]; // normalize(cross(d, +Y))
      const up = [r0[1] * d[2] - r0[2] * d[1], r0[2] * d[0] - r0[0] * d[2], r0[0] * d[1] - r0[1] * d[0]];
      dirs.push(d);
      for (let py = 0; py < S; py++) for (let px = 0; px < S; px++) {
        const u = ((px + 0.5) / S * 2 - 1) * R, w = (1 - (py + 0.5) / S * 2) * R;
        const r = vi * S * S + py * S + px;
        ox[r] = c[0] + back[0] * 2 * R + u * r0[0] + w * up[0];
        oy[r] = c[1] + back[1] * 2 * R + u * r0[1] + w * up[1];
        oz[r] = c[2] + back[2] * 2 * R + u * r0[2] + w * up[2];
        const hit = rayMesh(bvh, [ox[r], oy[r], oz[r]], d);
        if (hit) { meshT[r] = hit.t; meshN[r] = hit.n; }
      }
    }
    // batched sphere tracing of the fit
    const fitT = new Float64Array(nr).fill(Infinity);
    const t = new Float64Array(nr).fill(R); // start at distance R (the bounding sphere is 2R ahead)
    let active = Array.from({ length: nr }, (_, i) => i);
    const eps = 1e-3 * vox, tMax = 3 * R;
    for (let step = 0; step < 160 && active.length; step++) {
      const q = { x: new Float64Array(active.length), y: new Float64Array(active.length), z: new Float64Array(active.length) };
      active.forEach((r, n) => {
        const d = dirs[Math.floor(r / (S * S))];
        q.x[n] = ox[r] + d[0] * t[r]; q.y[n] = oy[r] + d[1] * t[r]; q.z[n] = oz[r] + d[2] * t[r];
      });
      const dv = evaluateTreeAt(tree, q);
      const next: number[] = [];
      active.forEach((r, n) => {
        if (dv[n] < eps) { fitT[r] = t[r]; return; }
        t[r] += dv[n];
        if (t[r] < tMax) next.push(r);
      });
      active = next;
    }
    // fit normals at the both-hit pixels
    const hitIdx: number[] = [];
    for (let r = 0; r < nr; r++) if (fitT[r] < Infinity && meshT[r] < Infinity) hitIdx.push(r);
    const hp = { x: new Float64Array(hitIdx.length), y: new Float64Array(hitIdx.length), z: new Float64Array(hitIdx.length) };
    hitIdx.forEach((r, n) => {
      const d = dirs[Math.floor(r / (S * S))];
      hp.x[n] = ox[r] + d[0] * fitT[r]; hp.y[n] = oy[r] + d[1] * fitT[r]; hp.z[n] = oz[r] + d[2] * fitT[r];
    });
    const g = gradients(tree, hp, 1e-2 * vox);
    hitIdx.forEach((r, n) => {
      depthErr += Math.abs(fitT[r] - meshT[r]) / vox;
      const mn = meshN[r], d = dirs[Math.floor(r / (S * S))];
      const sgn = mn[0] * d[0] + mn[1] * d[1] + mn[2] * d[2] > 0 ? -1 : 1; // face toward the camera
      const lg = Math.hypot(g.gx[n], g.gy[n], g.gz[n]) || 1;
      const cs = Math.max(-1, Math.min(1, sgn * (mn[0] * g.gx[n] + mn[1] * g.gy[n] + mn[2] * g.gz[n]) / lg));
      nAng += (Math.acos(cs) * 180) / Math.PI;
    });
    depthN = hitIdx.length;
    for (let vi = 0; vi < views; vi++) {
      let x = 0, u = 0;
      for (let p = vi * S * S; p < (vi + 1) * S * S; p++) {
        const a = fitT[p] < Infinity, m = meshT[p] < Infinity;
        if (a || m) u++;
        if (a !== m) x++;
      }
      silErr += u ? x / u : 0;
    }
    silErr /= views;
  }

  return {
    areaRatio: fitArea / meshArea,
    components: sizes.length,
    componentsSignificant: sizes.filter((s) => s >= minC).length,
    outsideVolumeFrac: (outside * cellVol) / mvol,
    missingVolumeFrac: Math.max(0, mvol - both * cellVol) / mvol,
    curvatureErr: cErr / nc,
    roughnessFit: rf / nc,
    roughnessRef: rr / nc,
    roughnessExcess: exN ? ex / exN : 0,
    asymmetryVox: asym,
    asymmetryRefVox: asymRef,
    silhouetteErr: silErr,
    depthErrVox: depthN ? depthErr / depthN : 0,
    imageNormalDeg: depthN ? nAng / depthN : 0,
  };
}
