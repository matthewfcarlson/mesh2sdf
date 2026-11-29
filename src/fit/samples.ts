/** Reference-field access and sample selection for fitting. */

import type { BoundingBox } from '../mesh/types';
import type { PointSet } from './program';

/** Any cubic voxel field in the computeDistanceFieldCPU layout (CpuDistanceField satisfies this). */
export interface ReferenceField {
  /** index = (z*res + y)*res + x, voxel centres */
  data: Float32Array;
  resolution: number;
  bounds: BoundingBox;
  /**
   * Optional unit normals (gradient of the signed distance), 3 floats per
   * voxel in `data` order, e.g. computeDistanceFieldCPU(..., { withNormals: true }).
   */
  normals?: Float32Array;
}

export function voxelSizeOf(field: ReferenceField): number {
  return (field.bounds.max.x - field.bounds.min.x) / field.resolution;
}

/** Voxel-centre position of linear index i. */
export function voxelCenter(field: ReferenceField, i: number): [number, number, number] {
  const r = field.resolution, vs = voxelSizeOf(field);
  const x = i % r, y = Math.floor(i / r) % r, z = Math.floor(i / (r * r));
  return [
    field.bounds.min.x + (x + 0.5) * vs,
    field.bounds.min.y + (y + 0.5) * vs,
    field.bounds.min.z + (z + 0.5) * vs,
  ];
}

/**
 * The field's normals, or (if it has none) unit central-difference gradients
 * of its distances. The fallback blurs sharp edges over a voxel; prefer
 * computing the reference with `withNormals`.
 */
export function referenceNormals(field: ReferenceField): Float32Array {
  if (field.normals) return field.normals;
  const r = field.resolution, d = field.data;
  const out = new Float32Array(d.length * 3);
  const at = (x: number, y: number, z: number) =>
    d[(Math.min(r - 1, Math.max(0, z)) * r + Math.min(r - 1, Math.max(0, y))) * r + Math.min(r - 1, Math.max(0, x))];
  for (let z = 0; z < r; z++)
    for (let y = 0; y < r; y++)
      for (let x = 0; x < r; x++) {
        const gx = at(x + 1, y, z) - at(x - 1, y, z);
        const gy = at(x, y + 1, z) - at(x, y - 1, z);
        const gz = at(x, y, z + 1) - at(x, y, z - 1);
        const l = Math.hypot(gx, gy, gz) || 1;
        const o = ((z * r + y) * r + x) * 3;
        out[o] = gx / l; out[o + 1] = gy / l; out[o + 2] = gz / l;
      }
  return out;
}

/** All voxel centres of the field, as a PointSet. */
export function gridPoints(field: ReferenceField): PointSet {
  const n = field.data.length;
  const pts = { x: new Float64Array(n), y: new Float64Array(n), z: new Float64Array(n) };
  for (let i = 0; i < n; i++) {
    const c = voxelCenter(field, i);
    pts.x[i] = c[0]; pts.y[i] = c[1]; pts.z[i] = c[2];
  }
  return pts;
}

/** Small deterministic PRNG (mulberry32). */
export function makeRng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export interface SampleSet extends PointSet {
  ref: Float64Array;
  weight: Float64Array;
  /** Voxel index of each sample */
  index: Uint32Array;
  /** Reference unit normal per sample (present when the field has `normals`) */
  nx?: Float64Array;
  ny?: Float64Array;
  nz?: Float64Array;
}

/**
 * Where the fit's samples come from: 'grid' (default) voxel centres of the
 * reference field (selectSamples); 'surface' area-weighted shells around the
 * mesh surface offset along the face normals; 'hybrid' the shells plus a
 * sparse jittered volume set (surface-samples.ts). Surface / hybrid need the
 * mesh (FitOptions.mesh) and use exact BVH distances and normals.
 */
export type SampleMode = 'grid' | 'surface' | 'hybrid';

/** Default SampleOptions.volumeWeight of 'hybrid' sampling (see RESEARCH.md, sampling modes). */
export const HYBRID_VOLUME_WEIGHT = 0.1;

/**
 * Default SampleOptions.farWeight of a 'grid' fit (fitMesh / fitMeshGpu; see
 * RESEARCH.md, far-field weight). selectSamples itself defaults to 1, the
 * unbiased full-grid weighting used as an evaluation metric. Pass
 * `sampling: { farWeight: 1 }` for the fits of before this default (0.1).
 */
export const GRID_FAR_WEIGHT = 0.1;

/** The far-field weight a fit in `mode` uses: grid farWeight / hybrid volumeWeight (surface: none, 0). */
export function effectiveFarFieldWeight(o: SampleOptions | undefined): number {
  const mode = o?.mode ?? 'grid';
  return mode === 'grid' ? o?.farWeight ?? GRID_FAR_WEIGHT : mode === 'hybrid' ? o?.volumeWeight ?? HYBRID_VOLUME_WEIGHT : 0;
}

export interface SampleOptions {
  /** Sample source; default 'grid' */
  mode?: SampleMode;
  /** surface / hybrid: shell samples (default 8192) */
  surfaceCount?: number;
  /** hybrid: volume samples, rounded up to a cube (default 4096) */
  volumeCount?: number;
  /** surface / hybrid: shell offsets in lengthScale units (default DEFAULT_SHELL_OFFSETS) */
  offsets?: number[];
  /** surface / hybrid: shell offset unit (default volume diagonal / 32) */
  lengthScale?: number;
  /**
   * hybrid: multiplier on the volume samples' weights. 1 is the unbiased
   * volume integral (the grid's weighting); default HYBRID_VOLUME_WEIGHT
   * (0.1): the volume samples mostly guard against spurious surfaces away
   * from the shells, and the fit spends its capacity near the surface.
   */
  volumeWeight?: number;
  /**
   * grid: multiplier on the far (stratified, |ref| > band) samples' weights.
   * selectSamples defaults to 1 (the unbiased full-grid weighting); fitMesh
   * defaults to GRID_FAR_WEIGHT (0.1).
   */
  farWeight?: number;
  /**
   * surface / hybrid: importance sampling of the shells (SurfaceSampleOptions:
   * density per area ~ areaWeight + curvatureWeight * curvature +
   * residualWeight * residual, each feature normalised by its mean and
   * clamped at featureClamp; weights 1 / density). Defaults 1 / 0 / 0
   * (area-uniform). With residualWeight > 0 the fit redraws its samples from
   * the current tree's residual before the extension and every
   * `residualEvery` added primitives.
   */
  areaWeight?: number;
  curvatureWeight?: number;
  residualWeight?: number;
  featureClamp?: number;
  /** 0 (default) unbiased 1 / density weights; 1 area-uniform weights (biased feature emphasis) */
  importanceBias?: number;
  /** Extension primitives between residual redraws (default 8; 0: only before the extension) */
  residualEvery?: number;
  /** Near-surface half-width (distance units); default 2 voxels */
  band?: number;
  /** Stratification block edge in voxels for far samples; default 2 */
  stride?: number;
  /** Cap on near-surface samples (randomly subsampled beyond); default 4000 */
  maxNear?: number;
  seed?: number;
}

/** `sampling` as an options object (a bare mode string becomes { mode }). */
export function normalizeSampling(s: SampleOptions | SampleMode | undefined): SampleOptions | undefined {
  return typeof s === 'string' ? { mode: s } : s;
}

/**
 * Pick sample voxels: every voxel with |ref| <= band (capped at maxNear), plus
 * one random far voxel per stride^3 block. Each sample carries an
 * inverse-probability weight (so the weighted sum estimates the full grid)
 * times the near-surface emphasis 1 / (1 + |ref| / band).
 */
export function selectSamples(field: ReferenceField, options: SampleOptions = {}): SampleSet {
  const res = field.resolution;
  const band = options.band ?? 2 * voxelSizeOf(field);
  const stride = Math.max(1, Math.floor(options.stride ?? 2));
  const maxNear = options.maxNear ?? 4000;
  const farWeight = options.farWeight ?? 1;
  const rng = makeRng(options.seed ?? 1);
  const d = field.data;

  const near: number[] = [];
  for (let i = 0; i < d.length; i++) if (Math.abs(d[i]) <= band) near.push(i);
  let nearWeight = 1;
  if (near.length > maxNear) {
    for (let i = near.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [near[i], near[j]] = [near[j], near[i]];
    }
    nearWeight = near.length / maxNear;
    near.length = maxNear;
  }

  const idx: number[] = [...near];
  const pw: number[] = near.map(() => nearWeight);
  const block: number[] = [];
  for (let bz = 0; bz < res; bz += stride)
    for (let by = 0; by < res; by += stride)
      for (let bx = 0; bx < res; bx += stride) {
        block.length = 0;
        for (let z = bz; z < Math.min(res, bz + stride); z++)
          for (let y = by; y < Math.min(res, by + stride); y++)
            for (let x = bx; x < Math.min(res, bx + stride); x++) {
              const i = (z * res + y) * res + x;
              if (Math.abs(d[i]) > band) block.push(i);
            }
        if (block.length) {
          idx.push(block[Math.floor(rng() * block.length)]);
          pw.push(block.length);
        }
      }

  const n = idx.length;
  const s: SampleSet = {
    x: new Float64Array(n), y: new Float64Array(n), z: new Float64Array(n),
    ref: new Float64Array(n), weight: new Float64Array(n), index: Uint32Array.from(idx),
  };
  for (let k = 0; k < n; k++) {
    const c = voxelCenter(field, idx[k]);
    s.x[k] = c[0]; s.y[k] = c[1]; s.z[k] = c[2];
    s.ref[k] = d[idx[k]];
    s.weight[k] = pw[k] / (1 + Math.abs(d[idx[k]]) / band);
    if (farWeight !== 1 && k >= near.length) s.weight[k] *= farWeight;
  }
  if (field.normals) {
    const fn = field.normals;
    s.nx = new Float64Array(n); s.ny = new Float64Array(n); s.nz = new Float64Array(n);
    for (let k = 0; k < n; k++) {
      s.nx[k] = fn[idx[k] * 3]; s.ny[k] = fn[idx[k] * 3 + 1]; s.nz[k] = fn[idx[k] * 3 + 2];
    }
  }
  return s;
}
