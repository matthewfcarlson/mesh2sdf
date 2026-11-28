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

import type { Mesh } from '../mesh/types';
import type { BoundingBox } from '../mesh/types';
import { buildBvh } from '../sdf/bvh';
import { computeVolumeBounds } from '../sdf/distance-field';
import { meshSignedDistance } from '../sdf/cpu-distance-field';
import { computePseudonormals } from '../sdf/pseudonormals';
import type { SdfNode } from '../rpn/tree';
import { parameterize } from './params';
import { BatchEvaluator, compileProgram, type PointSet } from './program';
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
  const prog = compileProgram(param);
  const n = pts.x.length, out = new Float64Array(n);
  for (let a = 0; a < n; a += chunk) {
    const b = Math.min(n, a + chunk);
    const sub = { x: pts.x.subarray(a, b), y: pts.y.subarray(a, b), z: pts.z.subarray(a, b) };
    out.set(new BatchEvaluator(prog, sub).forward(raw), a);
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
export function modelSurfacePoints(tree: SdfNode, bounds: BoundingBox, G: number): { pts: PointSet; weight: Float64Array } {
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
  return { pts, weight };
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
  return {
    ...(ffCells > 0 ? { farField: evaluateFarField(mesh, tree, { bounds, cells: ffCells, seed: (options.seed ?? 1) + 6 }) } : {}),
    meshToModel, modelToMesh,
    chamfer: (meshToModel.mean + modelToMesh.mean) / 2,
    hausdorff: Math.max(meshToModel.max, modelToMesh.max),
    hausdorff99: Math.max(meshToModel.p99, modelToMesh.p99),
    normalAngleMeanDeg: as.mean, normalAngleP95Deg: percentile(angles, 0.95),
    diag, vox32: vol.voxelSize,
  };
}

function percentile(v: ArrayLike<number>, q: number): number {
  const s = Float64Array.from(v).sort();
  return s.length ? s[Math.min(s.length - 1, Math.floor(q * s.length))] : 0;
}
