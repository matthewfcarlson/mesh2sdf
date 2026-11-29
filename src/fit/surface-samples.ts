/**
 * Mesh-direct sample generation for fitting (no voxel grid).
 *
 * Produces the same SampleSet layout as `selectSamples` (x/y/z, ref, weight,
 * index, nx/ny/nz) from a Mesh: area-weighted surface "shells" (points on the
 * surface pushed along the face normal by a list of offsets) plus a sparse
 * jittered volume set. Every sample's distance, sign and gradient normal come
 * from an exact BVH closest-triangle query, never from the nominal offset.
 *
 * Weights (`weight`), with h = voxelSize, g(d) = 1 / (1 + |d| / band):
 *   target integral    I[f] = (1/h^3) * integral over padded volume of f(x) g(d(x)) dx
 *   (the continuous counterpart of selectSamples, whose weighted sum is the
 *    sum over voxels of f g, i.e. I[f] with h the voxel size).
 * The volume is partitioned exactly into the "shell region"
 *   S = { x : closest feature is the interior of a triangle t, and
 *             s(x) = (x - c(x)) . n_t / L lies in [lo, hi] }
 * (c = closest point, n_t the unit face normal, [lo, hi] the union of the
 * offset slabs) and its complement:
 *   shell sample: surface point p_i (area-uniform: jittered along cumulative
 *     area so counts per triangle follow area), pushed to p_i + o_k L n_t.
 *     Because n_t is the FACE normal the map (p, o) -> p + o n_t is a prism
 *     with unit Jacobian (dV = dA do), no curvature correction is needed:
 *       w = ell_k * (A / n_k) / h^3 * g(d_i)
 *     A = total area, n_k = points drawn for offset k, ell_k = length (distance
 *     units) of offset k's slab (Voronoi cell of o_k among the sorted offsets,
 *     times L; the outermost slabs extend half a gap past the last offset)
 *     clipped to the volume box along the ray. A clipped slab places its sample
 *     at the middle of the surviving interval instead of at o_k.
 *     A shell point is kept only when it truly lies in its own prism, i.e. its
 *     closest feature is the Face of its source triangle (otherwise another
 *     triangle's prism owns that location). This makes the estimator exactly
 *     unbiased for the integral over S even for curved, concave, thin or
 *     inverted-orientation meshes; the cost is some dropped points.
 *   volume sample (one jittered point per cell of an m^3 grid over the bounds):
 *       w = (Vol / m^3) / h^3 * g(d_i)
 *     and points in S are dropped, so it estimates the integral over the
 *     complement (sharp-edge wedges, vertex caps, far field).
 *   Importance sampling (areaWeight / curvatureWeight / residualWeight): the
 *     surface points are drawn with density m_t / M per unit area on triangle
 *     t (M = sum A_t m_t, m_t constant per triangle, `triangleDensity`), and A
 *     above becomes M / m_t, so the estimator stays unbiased.
 * Shell-only sets (surfaceSampleSet) estimate the integral over S only.
 * Normals are the reference gradient: sign (p - c) / |p - c|, or the closest
 * feature's pseudonormal when p is within 1e-4 voxels of the surface.
 */

import type { BoundingBox, Mesh } from '../mesh/types';
import { boundsSize } from '../mesh/types';
import { computeVolumeBounds, SURFACE_EPS_VOXELS } from '../sdf/distance-field';
import { buildBvh, type Bvh } from '../sdf/bvh';
import { computePseudonormals, TriangleFeature } from '../sdf/pseudonormals';
import { resolveSignMode, type SignMode, type SignModeOption } from '../sdf/winding-number';
import { meshSignedDistance, type SignedDistanceResult, type Vec3Tuple } from '../sdf/cpu-distance-field';
import { makeRng, type ReferenceField, type SampleSet } from './samples';
import { symmetricEigen3 } from './proposals';

/** Offsets in units of lengthScale (default shells: +-0.25, +-1, +-3). */
export const DEFAULT_SHELL_OFFSETS = [-3, -1, -0.25, 0.25, 1, 3];

/** Tiny meshes use brute force instead of a BVH. */
export const SURFACE_SAMPLES_BVH_MIN_TRIANGLES = 16;

export interface SurfaceSampleOptions {
  seed?: number;
  /** Surface-shell sample count (default 8192; split evenly over offsets) */
  surfaceCount?: number;
  /** Volume sample count, rounded up to a cube m^3 (hybridSampleSet only; default 4096) */
  volumeCount?: number;
  /**
   * 1 (default): offsets are drawn uniformly within each offset's slab, which makes the
   * weights exactly unbiased (with 0, samples sit exactly at the offsets, and the within-slab variation of the
   * own-prism validity test and of f is resolved by one point: O(slab) bias,
   * ~1-2% on smooth integrands at the default offsets). In between blends.
   * The offset list then only fixes the slab layout (slab centres).
   */
  jitter?: number;
  /** Shell offsets in lengthScale units (default DEFAULT_SHELL_OFFSETS) */
  offsets?: number[];
  /** Default: padded-volume diagonal / 32 */
  lengthScale?: number;
  /** Reference "voxel" h that weights are expressed in (default volume side / 32) */
  voxelSize?: number;
  /** Near-surface emphasis half-width (default 2 * voxelSize) */
  band?: number;
  /** Volume padding as in DistanceFieldConfig (default 0.1) */
  padding?: number;
  /** Explicit volume bounds (overrides padding / field bounds) */
  bounds?: BoundingBox;
  /** 'auto' (default) picks winding for non-watertight meshes */
  signMode?: SignModeOption;
  /** Prebuilt BVH to reuse */
  bvh?: Bvh;
  /**
   * Importance sampling of the shells (see `triangleDensity`): the surface
   * point density per unit area on triangle t is proportional to
   *   m_t = areaWeight + curvatureWeight * min(kappa_t / mean kappa, featureClamp)
   *                    + residualWeight * min(r_t / mean r, featureClamp)
   * and every shell sample's weight carries 1 / density, so the weighted sums
   * stay unbiased estimates of the same integral (importanceBias 0). All
   * three default to the plain area-uniform sampling (1, 0, 0).
   */
  areaWeight?: number;
  /** Weight of the absolute-curvature term (kappa ~ (|k1| + |k2|) / 2, `triangleCurvature`); default 0 */
  curvatureWeight?: number;
  /** Weight of the residual term (needs `residual`); default 0 */
  residualWeight?: number;
  /** Cap on the normalised curvature / residual features (default FEATURE_CLAMP) */
  featureClamp?: number;
  /** Per-triangle curvature feature (default: triangleCurvature(mesh, FEATURE_CELL * lengthScale) when curvatureWeight > 0) */
  curvature?: Float64Array;
  /** Per-triangle residual feature |fit - ref| (e.g. `triangleResidual`), required by residualWeight > 0 */
  residual?: Float64Array;
  /**
   * 0 (default): weights 1 / density (unbiased). 1: weights as area-uniform
   * sampling, i.e. the dense regions also weigh more in the loss (biased
   * emphasis of the features). In between: weight * (m_t / mean m)^bias.
   */
  importanceBias?: number;
}

/** Default SurfaceSampleOptions.featureClamp (a feature may raise the density by at most this times its weight). */
export const FEATURE_CLAMP = 6;

/** Hash cell of the curvature / residual box filters, in units of the shell lengthScale. */
export const FEATURE_CELL = 0.5;

export interface SurfaceSampleSet extends SampleSet {
  nx: Float64Array;
  ny: Float64Array;
  nz: Float64Array;
  /** 0 = surface shell, 1 = volume */
  kind: Uint8Array;
  /** Nominal offset (lengthScale units) for shell samples, 0 otherwise */
  offset: Float64Array;
  /** For each sample, the closest triangle */
  triangle: Uint32Array;
  info: {
    lengthScale: number; voxelSize: number; band: number;
    bounds: BoundingBox; signMode: SignMode;
    /** Outer shell half-width R (distance units) */
    shellRadius: number;
    surfaceArea: number;
    shellCount: number; volumeCount: number;
  };
}

interface Context {
  bvh?: Bvh;
  pn: ReturnType<typeof computePseudonormals>;
  signMode: SignMode;
  surfaceEps: number;
}

export function triangleAreas(mesh: Mesh): Float64Array {
  const v = mesh.vertices, ix = mesh.indices;
  const a = new Float64Array(mesh.triangleCount);
  for (let t = 0; t < a.length; t++) {
    const p = ix[t * 3] * 3, q = ix[t * 3 + 1] * 3, r = ix[t * 3 + 2] * 3;
    const ux = v[q] - v[p], uy = v[q + 1] - v[p + 1], uz = v[q + 2] - v[p + 2];
    const wx = v[r] - v[p], wy = v[r + 1] - v[p + 1], wz = v[r + 2] - v[p + 2];
    a[t] = 0.5 * Math.hypot(uy * wz - uz * wy, uz * wx - ux * wz, ux * wy - uy * wx);
  }
  return a;
}

/**
 * Box filter on a spatial hash: value at each query point = sum of `num` over
 * the source items in the 3x3x3 cells around the query's cell / sum of `den`
 * there (NaN where that is 0). Cells of edge `cell` from `origin`.
 */
function cellFilter(
  cell: number, origin: Vec3Tuple,
  src: { x: ArrayLike<number>; y: ArrayLike<number>; z: ArrayLike<number> }, num: ArrayLike<number>, den: ArrayLike<number>,
  qry: { x: ArrayLike<number>; y: ArrayLike<number>; z: ArrayLike<number> }
): Float64Array {
  const K = 1 << 16;
  const key = (i: number, j: number, k: number) => (i * K + j) * K + k;
  const ci = (v: number, o: number) => Math.floor((v - o) / cell) + 2;
  const N = new Map<number, number>(), D = new Map<number, number>();
  for (let s = 0; s < num.length; s++) {
    const kk = key(ci(src.x[s], origin[0]), ci(src.y[s], origin[1]), ci(src.z[s], origin[2]));
    N.set(kk, (N.get(kk) ?? 0) + num[s]);
    D.set(kk, (D.get(kk) ?? 0) + den[s]);
  }
  const out = new Float64Array(qry.x.length);
  for (let q = 0; q < out.length; q++) {
    const a = ci(qry.x[q], origin[0]), b = ci(qry.y[q], origin[1]), c = ci(qry.z[q], origin[2]);
    let n = 0, d = 0;
    for (let i = -1; i <= 1; i++) for (let j = -1; j <= 1; j++) for (let k = -1; k <= 1; k++) {
      const kk = key(a + i, b + j, c + k);
      const dv = D.get(kk);
      if (dv !== undefined) { d += dv; n += N.get(kk)!; }
    }
    out[q] = d > 0 ? n / d : NaN;
  }
  return out;
}

/** Triangle centroids. */
function triangleCentroids(mesh: Mesh): { x: Float64Array; y: Float64Array; z: Float64Array } {
  const v = mesh.vertices, ix = mesh.indices, T = mesh.triangleCount;
  const c = { x: new Float64Array(T), y: new Float64Array(T), z: new Float64Array(T) };
  for (let t = 0; t < T; t++) {
    const p = ix[t * 3] * 3, q = ix[t * 3 + 1] * 3, r = ix[t * 3 + 2] * 3;
    c.x[t] = (v[p] + v[q] + v[r]) / 3; c.y[t] = (v[p + 1] + v[q + 1] + v[r + 1]) / 3; c.z[t] = (v[p + 2] + v[q + 2] + v[r + 2]) / 3;
  }
  return c;
}

/**
 * Per-triangle absolute curvature density (1 / length), robust to tessellation:
 * every interior edge e contributes its integrated absolute mean curvature
 * |e| |theta_e| / 2 (theta = dihedral angle between the face normals; vertices
 * are welded by position first), placed at the edge midpoint; triangle t gets
 * the sum of those over the 3x3x3 hash cells of edge `cell` around its
 * centroid divided by the triangle area in the same cells. On a smooth mesh
 * this is ~(|k1| + |k2|) / 2 smoothed over ~1.5 cells (sphere 1/R, cylinder
 * 1/(2R), creases spread over their cell neighbourhood). Boundary edges add
 * nothing; non-manifold edges use their first two faces.
 */
export function triangleCurvature(mesh: Mesh, cell: number): Float64Array {
  const v = mesh.vertices, ix = mesh.indices, T = mesh.triangleCount;
  const b = mesh.bounds;
  const tol = 1e-7 * Math.max(Math.hypot(b.max.x - b.min.x, b.max.y - b.min.y, b.max.z - b.min.z), 1e-12);
  const weld = new Map<string, number>();
  const wid = new Int32Array(v.length / 3);
  for (let i = 0; i < wid.length; i++) {
    const k = `${Math.round(v[i * 3] / tol)},${Math.round(v[i * 3 + 1] / tol)},${Math.round(v[i * 3 + 2] / tol)}`;
    let w = weld.get(k);
    if (w === undefined) weld.set(k, (w = weld.size));
    wid[i] = w;
  }
  const NW = weld.size;
  const normals = new Float64Array(T * 3);
  for (let t = 0; t < T; t++) { const n = faceNormal(mesh, t); normals.set(n, t * 3); }
  const first = new Map<number, number>();
  const mx: number[] = [], my: number[] = [], mz: number[] = [], cv: number[] = [];
  for (let t = 0; t < T; t++) {
    for (let e = 0; e < 3; e++) {
      const i0 = ix[t * 3 + e], i1 = ix[t * 3 + ((e + 1) % 3)];
      const a = wid[i0], c = wid[i1];
      if (a === c) continue;
      const key = Math.min(a, c) * NW + Math.max(a, c);
      const o = first.get(key);
      if (o === undefined) { first.set(key, t); continue; }
      if (o < 0) continue; // third face of a non-manifold edge
      first.set(key, -1);
      const d = normals[o * 3] * normals[t * 3] + normals[o * 3 + 1] * normals[t * 3 + 1] + normals[o * 3 + 2] * normals[t * 3 + 2];
      const theta = Math.acos(Math.max(-1, Math.min(1, d)));
      const len = Math.hypot(v[i1 * 3] - v[i0 * 3], v[i1 * 3 + 1] - v[i0 * 3 + 1], v[i1 * 3 + 2] - v[i0 * 3 + 2]);
      mx.push((v[i0 * 3] + v[i1 * 3]) / 2); my.push((v[i0 * 3 + 1] + v[i1 * 3 + 1]) / 2); mz.push((v[i0 * 3 + 2] + v[i1 * 3 + 2]) / 2);
      cv.push((len * theta) / 2);
    }
  }
  const areas = triangleAreas(mesh), cen = triangleCentroids(mesh);
  const origin: Vec3Tuple = [b.min.x, b.min.y, b.min.z];
  // numerator: curvature at the edge midpoints; denominator: area at the centroids (two passes share the cells)
  const src = {
    x: Float64Array.from([...mx, ...cen.x]), y: Float64Array.from([...my, ...cen.y]), z: Float64Array.from([...mz, ...cen.z]),
  };
  const num = Float64Array.from([...cv, ...new Array<number>(T).fill(0)]);
  const den = Float64Array.from([...new Array<number>(cv.length).fill(0), ...areas]);
  const k = cellFilter(cell, origin, src, num, den, cen);
  for (let t = 0; t < T; t++) if (!Number.isFinite(k[t])) k[t] = 0;
  return k;
}

/**
 * Per-triangle residual feature: weighted mean |model - ref| of the shell
 * samples (kind 0) in the 3x3x3 hash cells of edge `cell` around each
 * triangle's centroid (cells without samples get the overall mean).
 * `model` holds the fitted tree's values at the samples of `set`.
 */
export function triangleResidual(mesh: Mesh, set: SurfaceSampleSet, model: ArrayLike<number>, cell: number): Float64Array {
  const idx: number[] = [];
  for (let i = 0; i < set.kind.length; i++) if (set.kind[i] === 0) idx.push(i);
  const src = { x: Float64Array.from(idx, (i) => set.x[i]), y: Float64Array.from(idx, (i) => set.y[i]), z: Float64Array.from(idx, (i) => set.z[i]) };
  const den = Float64Array.from(idx, (i) => set.weight[i]);
  const num = Float64Array.from(idx, (i) => set.weight[i] * Math.abs(model[i] - set.ref[i]));
  let sn = 0, sd = 0;
  for (let j = 0; j < idx.length; j++) { sn += num[j]; sd += den[j]; }
  const mean = sd > 0 ? sn / sd : 0;
  const b = mesh.bounds;
  const r = cellFilter(cell, [b.min.x, b.min.y, b.min.z], src, num, den, triangleCentroids(mesh));
  for (let t = 0; t < r.length; t++) if (!Number.isFinite(r[t])) r[t] = mean;
  return r;
}

/**
 * Relative surface density per unit area of each triangle (see
 * SurfaceSampleOptions.areaWeight), or null for plain area-uniform sampling.
 * Features are normalised by their area-weighted mean and clamped; the area
 * term is floored at 1e-3 of the total weight so every triangle keeps a
 * positive density (unbiasedness needs that).
 */
export function triangleDensity(
  areas: Float64Array, o: { areaWeight?: number; curvatureWeight?: number; residualWeight?: number; featureClamp?: number; curvature?: Float64Array; residual?: Float64Array }
): Float64Array | null {
  const bw = Math.max(0, o.curvatureWeight ?? 0), cw = o.residual ? Math.max(0, o.residualWeight ?? 0) : 0;
  if (!(bw > 0 && o.curvature) && !(cw > 0)) return null;
  const aw = Math.max(o.areaWeight ?? 1, 1e-3 * (Math.max(0, o.areaWeight ?? 1) + bw + cw));
  const clamp = o.featureClamp ?? FEATURE_CLAMP;
  const m = new Float64Array(areas.length).fill(aw);
  let A = 0;
  for (let t = 0; t < areas.length; t++) A += areas[t];
  const add = (f: Float64Array, w: number) => {
    let s = 0;
    for (let t = 0; t < areas.length; t++) s += areas[t] * f[t];
    const mean = A > 0 ? s / A : 0;
    if (!(mean > 0)) return;
    for (let t = 0; t < areas.length; t++) m[t] += w * Math.min(f[t] / mean, clamp);
  };
  if (bw > 0 && o.curvature) add(o.curvature, bw);
  if (cw > 0) add(o.residual!, cw);
  return m;
}

/** Interval of o with p + o d inside the box (empty: [1, 0]). */
function rayBoxInterval(p: Vec3Tuple, d: Vec3Tuple, b: BoundingBox): [number, number] {
  let t0 = -Infinity, t1 = Infinity;
  const lo = [b.min.x, b.min.y, b.min.z], hi = [b.max.x, b.max.y, b.max.z];
  for (let k = 0; k < 3; k++) {
    if (Math.abs(d[k]) < 1e-14) {
      if (p[k] < lo[k] || p[k] >= hi[k]) return [1, 0];
      continue;
    }
    let a = (lo[k] - p[k]) / d[k], c = (hi[k] - p[k]) / d[k];
    if (a > c) [a, c] = [c, a];
    t0 = Math.max(t0, a); t1 = Math.min(t1, c);
  }
  return [t0, t1];
}

function faceNormal(mesh: Mesh, t: number): Vec3Tuple {
  const v = mesh.vertices, ix = mesh.indices;
  const p = ix[t * 3] * 3, q = ix[t * 3 + 1] * 3, r = ix[t * 3 + 2] * 3;
  const ux = v[q] - v[p], uy = v[q + 1] - v[p + 1], uz = v[q + 2] - v[p + 2];
  const wx = v[r] - v[p], wy = v[r + 1] - v[p + 1], wz = v[r + 2] - v[p + 2];
  const x = uy * wz - uz * wy, y = uz * wx - ux * wz, z = ux * wy - uy * wx;
  const l = Math.hypot(x, y, z) || 1;
  return [x / l, y / l, z / l];
}

/** Slab thickness per sorted offset (units of L) and the outer half-width R (units of L). */
export function offsetSlabs(sorted: number[]): { thickness: number[]; radius: number; edges: [number, number][] } {
  const K = sorted.length;
  if (K === 1) return { thickness: [1], radius: Math.abs(sorted[0]) + 0.5, edges: [[sorted[0] - 0.5, sorted[0] + 0.5]] };
  const lo = sorted[0] - (sorted[1] - sorted[0]) / 2;
  const hi = sorted[K - 1] + (sorted[K - 1] - sorted[K - 2]) / 2;
  const edges = sorted.map((_, k): [number, number] => [
    k === 0 ? lo : (sorted[k - 1] + sorted[k]) / 2,
    k === K - 1 ? hi : (sorted[k] + sorted[k + 1]) / 2,
  ]);
  return { thickness: edges.map(([a, b]) => b - a), radius: Math.max(Math.abs(lo), Math.abs(hi)), edges };
}

function resolveVolume(mesh: Mesh, o: SurfaceSampleOptions, field?: ReferenceField) {
  let bounds: BoundingBox;
  let side: number;
  if (o.bounds) bounds = o.bounds;
  else if (field) bounds = field.bounds;
  else bounds = computeVolumeBounds(mesh.bounds, { resolution: 32, padding: o.padding ?? 0.1 }).bounds;
  const s = boundsSize(bounds);
  side = Math.max(s.x, s.y, s.z);
  const diag = Math.hypot(s.x, s.y, s.z);
  const voxelSize = o.voxelSize ?? (field ? side / field.resolution : side / 32);
  return { bounds, size: s, side, lengthScale: o.lengthScale ?? diag / 32, voxelSize };
}

function makeContext(mesh: Mesh, o: SurfaceSampleOptions, voxelSize: number): Context {
  const bvh = o.bvh ?? (mesh.triangleCount >= SURFACE_SAMPLES_BVH_MIN_TRIANGLES ? buildBvh(mesh) : undefined);
  return {
    bvh,
    pn: computePseudonormals(mesh),
    signMode: resolveSignMode(mesh, o.signMode),
    surfaceEps: SURFACE_EPS_VOXELS * voxelSize,
  };
}

interface Builder {
  x: number[]; y: number[]; z: number[]; ref: number[]; w: number[];
  nx: number[]; ny: number[]; nz: number[]; kind: number[]; off: number[]; tri: number[];
}

function pushSample(
  mesh: Mesh, ctx: Context, b: Builder, p: Vec3Tuple, kind: number, offset: number,
  baseWeight: number, band: number, accept: (r: SignedDistanceResult) => boolean
): void {
  const r = meshSignedDistance(mesh, p, ctx.pn, {
    signMode: ctx.signMode, surfaceEps: ctx.surfaceEps, bvh: ctx.bvh,
  });
  if (!accept(r)) return;
  b.x.push(p[0]); b.y.push(p[1]); b.z.push(p[2]);
  b.ref.push(r.distance);
  b.w.push(baseWeight / (1 + Math.abs(r.distance) / band));
  b.nx.push(r.normal[0]); b.ny.push(r.normal[1]); b.nz.push(r.normal[2]);
  b.kind.push(kind); b.off.push(offset); b.tri.push(r.triangle);
}

function generate(mesh: Mesh, field: ReferenceField | undefined, opts: SurfaceSampleOptions, withVolume: boolean): SurfaceSampleSet {
  if (mesh.triangleCount === 0) throw new Error('surface samples: empty mesh');
  const vol = resolveVolume(mesh, opts, field);
  const { lengthScale: L, voxelSize: h } = vol;
  const band = opts.band ?? 2 * h;
  const rng = makeRng(opts.seed ?? 1);
  const ctx = makeContext(mesh, opts, h);
  const h3 = h * h * h;

  const offsets = [...(opts.offsets ?? DEFAULT_SHELL_OFFSETS)].sort((a, c) => a - c);
  const { edges, radius } = offsets.length ? offsetSlabs(offsets) : { edges: [], radius: 0 };
  const K = offsets.length;
  const R = radius * L;
  const jitter = Math.min(1, Math.max(0, opts.jitter ?? 1));
  const nSurf = K ? Math.max(0, Math.floor(opts.surfaceCount ?? 8192)) : 0;

  const areas = triangleAreas(mesh);
  const cum = new Float64Array(areas.length);
  let A = 0;
  for (let t = 0; t < areas.length; t++) A += areas[t];
  // Importance sampling: draw along cumulative mass A_t m_t (M in total); a
  // point on t then has density m_t / M per unit area and carries M / m_t in
  // place of A (identical to the area-uniform path when density is null).
  const curvature = (opts.curvatureWeight ?? 0) > 0 ? opts.curvature ?? triangleCurvature(mesh, FEATURE_CELL * L) : undefined;
  const density = nSurf > 0 ? triangleDensity(areas, { ...opts, curvature }) : null;
  const mass = density ? areas.map((a, t) => a * density[t]) : areas;
  let M = 0;
  for (let t = 0; t < mass.length; t++) { M += mass[t]; cum[t] = M; }
  const bias = density ? Math.max(0, Math.min(1, opts.importanceBias ?? 0)) : 0;
  const meanDensity = A > 0 ? M / A : 1;
  const areaPer = (t: number) => !density ? A : bias > 0 ? (M / density[t]) * (density[t] / meanDensity) ** bias : M / density[t];

  const b: Builder = { x: [], y: [], z: [], ref: [], w: [], nx: [], ny: [], nz: [], kind: [], off: [], tri: [] };
  const v = mesh.vertices, ix = mesh.indices;

  // Shells: i-th point is jittered inside the i-th equal slice of cumulative area.
  if (nSurf > 0 && A > 0) {
    const perOffset = new Array<number>(K).fill(0);
    for (let i = 0; i < nSurf; i++) perOffset[i % K]++;
    let t = 0;
    for (let i = 0; i < nSurf; i++) {
      const target = ((i + rng()) / nSurf) * M;
      while (t < areas.length - 1 && (cum[t] < target || mass[t] === 0)) t++;
      const p = ix[t * 3] * 3, q = ix[t * 3 + 1] * 3, r = ix[t * 3 + 2] * 3;
      const s = Math.sqrt(rng()), u = rng();
      const a = 1 - s, bb = s * (1 - u), c = s * u;
      const px = a * v[p] + bb * v[q] + c * v[r];
      const py = a * v[p + 1] + bb * v[q + 1] + c * v[r + 1];
      const pz = a * v[p + 2] + bb * v[q + 2] + c * v[r + 2];
      const ux = v[q] - v[p], uy = v[q + 1] - v[p + 1], uz = v[q + 2] - v[p + 2];
      const wx = v[r] - v[p], wy = v[r + 1] - v[p + 1], wz = v[r + 2] - v[p + 2];
      let fx = uy * wz - uz * wy, fy = uz * wx - ux * wz, fz = ux * wy - uy * wx;
      const fl = Math.hypot(fx, fy, fz) || 1;
      fx /= fl; fy /= fl; fz /= fl;
      const k = i % K;
      // Clip the slab [a, b] * L along the ray p + o n to the volume box; the
      // sample sits at the middle of the clipped part (== offsets[k] unclipped).
      const [ea, eb] = edges[k];
      const [t0, t1] = rayBoxInterval([px, py, pz], [fx, fy, fz], vol.bounds);
      const oa = Math.max(ea * L, t0), ob = Math.min(eb * L, t1);
      if (!(ob > oa)) continue;
      const clipped = oa > ea * L || ob < eb * L;
      const base = clipped ? (oa + ob) / 2 : offsets[k] * L;
      const o = jitter > 0 ? (1 - jitter) * base + jitter * (oa + rng() * (ob - oa)) : base;
      const q3: Vec3Tuple = [px + fx * o, py + fy * o, pz + fz * o];
      const src = t;
      pushSample(
        mesh, ctx, b, q3, 0, o / L,
        ((ob - oa) * areaPer(src)) / perOffset[k] / h3, band,
        (r) => r.triangle === src && r.feature === TriangleFeature.Face
      );
    }
  }
  const shellCount = b.x.length;

  if (withVolume) {
    const m = Math.max(1, Math.ceil(Math.cbrt(opts.volumeCount ?? 4096)));
    const cell = [vol.size.x / m, vol.size.y / m, vol.size.z / m];
    const volume = vol.size.x * vol.size.y * vol.size.z;
    const base = volume / (m * m * m) / h3;
    const lo = offsets[0] - (K > 1 ? (offsets[1] - offsets[0]) / 2 : 0.5);
    const hi = offsets[K - 1] + (K > 1 ? (offsets[K - 1] - offsets[K - 2]) / 2 : 0.5);
    const inShell = (r: SignedDistanceResult, p: Vec3Tuple) => {
      if (!K || r.feature !== TriangleFeature.Face) return false;
      const fn = faceNormal(mesh, r.triangle);
      const sOff = ((p[0] - r.closestPoint[0]) * fn[0] + (p[1] - r.closestPoint[1]) * fn[1] + (p[2] - r.closestPoint[2]) * fn[2]) / L;
      return sOff >= lo && sOff < hi;
    };
    for (let k = 0; k < m; k++)
      for (let j = 0; j < m; j++)
        for (let i = 0; i < m; i++) {
          const p: Vec3Tuple = [
            vol.bounds.min.x + (i + rng()) * cell[0],
            vol.bounds.min.y + (j + rng()) * cell[1],
            vol.bounds.min.z + (k + rng()) * cell[2],
          ];
          pushSample(mesh, ctx, b, p, 1, 0, base, band, (r) => !inShell(r, p));
        }
  }

  const n = b.x.length;
  return {
    x: Float64Array.from(b.x), y: Float64Array.from(b.y), z: Float64Array.from(b.z),
    ref: Float64Array.from(b.ref), weight: Float64Array.from(b.w),
    index: Uint32Array.from({ length: n }, (_, i) => i),
    nx: Float64Array.from(b.nx), ny: Float64Array.from(b.ny), nz: Float64Array.from(b.nz),
    kind: Uint8Array.from(b.kind), offset: Float64Array.from(b.off), triangle: Uint32Array.from(b.tri),
    info: {
      lengthScale: L, voxelSize: h, band, bounds: vol.bounds, signMode: ctx.signMode,
      shellRadius: R, surfaceArea: A, shellCount, volumeCount: n - shellCount,
    },
  };
}

/** Surface-shell samples only. */
export function surfaceSampleSet(mesh: Mesh, options: SurfaceSampleOptions = {}): SurfaceSampleSet {
  return generate(mesh, undefined, options, false);
}

/**
 * Shells plus a sparse jittered volume set. `field` (optional) only supplies
 * the volume bounds and voxel size convention (its distances are not used).
 */
export function hybridSampleSet(mesh: Mesh, field?: ReferenceField, options: SurfaceSampleOptions = {}): SurfaceSampleSet {
  return generate(mesh, field, options, true);
}

// ---------- residual clustering ----------

export type V3 = [number, number, number];

export interface ResidualCluster {
  /** Sample indices */
  members: number[];
  count: number;
  /** Sum of weight * |residual| over members */
  mass: number;
  /** Weight*|residual|-weighted centroid */
  centroid: V3;
  /** Principal axes (unit, descending variance), right-handed */
  axes: [V3, V3, V3];
  /** Per-axis standard deviation (mass weighted) */
  sigma: V3;
  /** Half-extent along each axis about `center` */
  extents: V3;
  /** Midpoint of the member range in the PCA frame (box centre) */
  center: V3;
  /** Normalized mean of member normals, or null if normals absent / cancel */
  meanNormal: V3 | null;
  meanResidual: number;
  maxResidual: number;
}

export interface ResidualClusterOptions {
  /** Include samples with |residual| > threshold (default 0.5 * max |residual|) */
  threshold?: number;
  /** Spatial hash cell edge (default: 2 * lengthScale-like spacing = bbox diag / 32) */
  cellSize?: number;
  /** Drop clusters with fewer members (default 3) */
  minCount?: number;
  /** Return at most this many clusters, by mass (default unlimited) */
  max?: number;
}

/**
 * Point-based replacement for grid connected components: samples above the
 * residual threshold are hashed into cells; 26-connected occupied cells form a
 * cluster. Sorted by descending mass.
 */
export function residualClusters(
  samples: { x: ArrayLike<number>; y: ArrayLike<number>; z: ArrayLike<number>; weight?: ArrayLike<number>; nx?: ArrayLike<number>; ny?: ArrayLike<number>; nz?: ArrayLike<number> },
  residuals: ArrayLike<number>,
  options: ResidualClusterOptions = {}
): ResidualCluster[] {
  const n = residuals.length;
  let maxAbs = 0;
  for (let i = 0; i < n; i++) maxAbs = Math.max(maxAbs, Math.abs(residuals[i]));
  if (maxAbs === 0) return [];
  const thr = options.threshold ?? 0.5 * maxAbs;
  const minCount = options.minCount ?? 3;
  const sel: number[] = [];
  for (let i = 0; i < n; i++) if (Math.abs(residuals[i]) > thr) sel.push(i);
  if (!sel.length) return [];

  let cell = options.cellSize;
  if (!cell) {
    let lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    for (const i of sel) {
      const p = [samples.x[i], samples.y[i], samples.z[i]];
      for (let k = 0; k < 3; k++) { lo[k] = Math.min(lo[k], p[k]); hi[k] = Math.max(hi[k], p[k]); }
    }
    cell = Math.max(Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]) / 32, 1e-9);
  }
  const c = cell;
  let mx = Infinity, my = Infinity, mz = Infinity;
  for (const i of sel) { mx = Math.min(mx, samples.x[i]); my = Math.min(my, samples.y[i]); mz = Math.min(mz, samples.z[i]); }
  const K = 1 << 17; // cell coordinate range; key stays below 2^53
  const cx = (i: number) => Math.floor((samples.x[i] - mx) / c) + 1;
  const cy = (i: number) => Math.floor((samples.y[i] - my) / c) + 1;
  const cz = (i: number) => Math.floor((samples.z[i] - mz) / c) + 1;
  const key = (a: number, b: number, d: number) => (a * K + b) * K + d;
  const cells = new Map<number, number[]>();
  for (const i of sel) {
    const kk = key(cx(i), cy(i), cz(i));
    const l = cells.get(kk);
    if (l) l.push(i); else cells.set(kk, [i]);
  }

  const seen = new Set<number>();
  const clusters: ResidualCluster[] = [];
  for (const [startKey, startList] of cells) {
    if (seen.has(startKey)) continue;
    seen.add(startKey);
    const members: number[] = [];
    const queue = [startKey];
    const lists = new Map<number, number[]>([[startKey, startList]]);
    for (let qi = 0; qi < queue.length; qi++) {
      const kk = queue[qi];
      const list = lists.get(kk)!;
      members.push(...list);
      const d = kk % K, b = Math.floor(kk / K) % K, a = Math.floor(kk / K / K);
      for (let da = -1; da <= 1; da++)
        for (let db = -1; db <= 1; db++)
          for (let dd = -1; dd <= 1; dd++) {
            if (!da && !db && !dd) continue;
            const nk = key(a + da, b + db, d + dd);
            if (seen.has(nk)) continue;
            const nl = cells.get(nk);
            if (!nl) continue;
            seen.add(nk);
            lists.set(nk, nl);
            queue.push(nk);
          }
    }
    if (members.length < minCount) continue;
    clusters.push(summarize(samples, residuals, members));
  }
  clusters.sort((a, b) => b.mass - a.mass);
  return options.max ? clusters.slice(0, options.max) : clusters;
}

function summarize(
  s: Parameters<typeof residualClusters>[0], res: ArrayLike<number>, members: number[]
): ResidualCluster {
  let mass = 0, sx = 0, sy = 0, sz = 0, maxR = 0, sumR = 0;
  for (const i of members) {
    const m = (s.weight ? s.weight[i] : 1) * Math.abs(res[i]);
    mass += m; sx += m * s.x[i]; sy += m * s.y[i]; sz += m * s.z[i];
    maxR = Math.max(maxR, Math.abs(res[i])); sumR += Math.abs(res[i]);
  }
  const ctr: V3 = mass > 0 ? [sx / mass, sy / mass, sz / mass] : [s.x[members[0]], s.y[members[0]], s.z[members[0]]];
  const cov = new Array(9).fill(0);
  const wsum = mass > 0 ? mass : members.length;
  for (const i of members) {
    const m = mass > 0 ? (s.weight ? s.weight[i] : 1) * Math.abs(res[i]) : 1;
    const d = [s.x[i] - ctr[0], s.y[i] - ctr[1], s.z[i] - ctr[2]];
    for (let p = 0; p < 3; p++) for (let q = 0; q < 3; q++) cov[p * 3 + q] += (m * d[p] * d[q]) / wsum;
  }
  const eig = symmetricEigen3(cov);
  const e = eig.vectors.map((v) => [...v]) as V3[];
  // right-handed frame
  const cr: V3 = [
    e[0][1] * e[1][2] - e[0][2] * e[1][1],
    e[0][2] * e[1][0] - e[0][0] * e[1][2],
    e[0][0] * e[1][1] - e[0][1] * e[1][0],
  ];
  if (cr[0] * e[2][0] + cr[1] * e[2][1] + cr[2] * e[2][2] < 0) e[2] = [-e[2][0], -e[2][1], -e[2][2]];
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (const i of members)
    for (let k = 0; k < 3; k++) {
      const pr = (s.x[i] - ctr[0]) * e[k][0] + (s.y[i] - ctr[1]) * e[k][1] + (s.z[i] - ctr[2]) * e[k][2];
      lo[k] = Math.min(lo[k], pr); hi[k] = Math.max(hi[k], pr);
    }
  const mid = [0, 1, 2].map((k) => (lo[k] + hi[k]) / 2);
  let meanNormal: V3 | null = null;
  if (s.nx && s.ny && s.nz) {
    let a = 0, b = 0, d = 0;
    for (const i of members) { a += s.nx[i]; b += s.ny[i]; d += s.nz[i]; }
    const l = Math.hypot(a, b, d);
    if (l > 1e-9) meanNormal = [a / l, b / l, d / l];
  }
  return {
    members, count: members.length, mass, centroid: ctr,
    axes: e as [V3, V3, V3],
    sigma: eig.values.map((x) => Math.sqrt(Math.max(0, x))) as V3,
    extents: [0, 1, 2].map((k) => (hi[k] - lo[k]) / 2) as V3,
    center: [
      ctr[0] + mid[0] * e[0][0] + mid[1] * e[1][0] + mid[2] * e[2][0],
      ctr[1] + mid[0] * e[0][1] + mid[1] * e[1][1] + mid[2] * e[2][1],
      ctr[2] + mid[0] * e[0][2] + mid[1] * e[1][2] + mid[2] * e[2][2],
    ],
    meanNormal, meanResidual: sumR / members.length, maxResidual: maxR,
  };
}
