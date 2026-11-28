/**
 * Pure-TypeScript reference implementation of the mesh -> signed distance
 * field algorithm used by `src/shaders/mesh-distance.wgsl`.
 *
 * Distance: exact closest point on each triangle (Ericson, "Real-Time
 * Collision Detection", 5.1.5), with a segment-based fallback for degenerate
 * triangles. Sign: either the angle-weighted pseudonormal of the closest
 * feature (Baerentzen & Aanaes 2005), or the generalized winding number
 * (Jacobson et al. 2013), which is robust to holes in the mesh.
 *
 * Keep this in sync with the WGSL shader; it exists so the algorithm can be
 * tested in Node where no GPU is available.
 */

import type { Mesh, BoundingBox, Vec3 } from '../mesh/types';
import { computeVolumeBounds, SURFACE_EPS_VOXELS, type DistanceFieldConfig } from './distance-field';
import {
  computePseudonormals,
  getPseudonormal,
  TriangleFeature,
  type MeshPseudonormals,
} from './pseudonormals';
import { resolveSignMode, windingNumber, triangleSolidAngle, type SignMode } from './winding-number';
import {
  buildBvh,
  bvhClosestTriangle,
  bvhWindingNumber,
  BVH_TRIANGLE_THRESHOLD,
  type Bvh,
} from './bvh';

export type Vec3Tuple = [number, number, number];

export interface ClosestPointResult {
  /** Closest point on the triangle */
  point: Vec3Tuple;
  /** Which feature of the triangle the closest point lies on */
  feature: TriangleFeature;
  /** Squared distance from the query point to `point` */
  distSq: number;
}

/**
 * Relative threshold below which a triangle is treated as degenerate:
 * |cross(ab, ac)|^2 <= DEGENERATE_EPS * (max edge length^2)^2.
 * Must match the shader.
 */
export const DEGENERATE_EPS = 1e-12;

function sub(a: Vec3Tuple, b: Vec3Tuple): Vec3Tuple {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}
function dot(a: Vec3Tuple, b: Vec3Tuple): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
function madd(a: Vec3Tuple, d: Vec3Tuple, s: number): Vec3Tuple {
  return [a[0] + d[0] * s, a[1] + d[1] * s, a[2] + d[2] * s];
}
function distSq(a: Vec3Tuple, b: Vec3Tuple): number {
  const d = sub(a, b);
  return dot(d, d);
}

/** Closest point on segment a-b; returns parameter t in [0,1]. */
function closestOnSegment(p: Vec3Tuple, a: Vec3Tuple, b: Vec3Tuple): { point: Vec3Tuple; t: number } {
  const ab = sub(b, a);
  const len2 = dot(ab, ab);
  let t = len2 > 0 ? dot(sub(p, a), ab) / len2 : 0;
  t = Math.min(1, Math.max(0, t));
  return { point: madd(a, ab, t), t };
}

/**
 * Closest point on a degenerate (zero-area) triangle: the nearest point on
 * its three edges, classified as an edge or vertex feature.
 */
function closestPointDegenerate(p: Vec3Tuple, a: Vec3Tuple, b: Vec3Tuple, c: Vec3Tuple): ClosestPointResult {
  const segs: [Vec3Tuple, Vec3Tuple, TriangleFeature, TriangleFeature, TriangleFeature][] = [
    [a, b, TriangleFeature.Edge01, TriangleFeature.Vertex0, TriangleFeature.Vertex1],
    [b, c, TriangleFeature.Edge12, TriangleFeature.Vertex1, TriangleFeature.Vertex2],
    [c, a, TriangleFeature.Edge20, TriangleFeature.Vertex2, TriangleFeature.Vertex0],
  ];
  let best: ClosestPointResult | null = null;
  for (const [s0, s1, edge, v0, v1] of segs) {
    const { point, t } = closestOnSegment(p, s0, s1);
    const d = distSq(p, point);
    if (best === null || d < best.distSq) {
      const feature = t <= 0 ? v0 : t >= 1 ? v1 : edge;
      best = { point, feature, distSq: d };
    }
  }
  return best!;
}

/**
 * Exact closest point on triangle (a, b, c) to p, plus the Voronoi feature
 * region it lies in. Robust to degenerate triangles.
 */
export function closestPointOnTriangle(
  p: Vec3Tuple,
  a: Vec3Tuple,
  b: Vec3Tuple,
  c: Vec3Tuple
): ClosestPointResult {
  const ab = sub(b, a);
  const ac = sub(c, a);
  const bc = sub(c, b);

  // Degeneracy check (relative to triangle scale).
  const cx = ab[1] * ac[2] - ab[2] * ac[1];
  const cy = ab[2] * ac[0] - ab[0] * ac[2];
  const cz = ab[0] * ac[1] - ab[1] * ac[0];
  const area2 = cx * cx + cy * cy + cz * cz;
  const maxLen2 = Math.max(dot(ab, ab), dot(ac, ac), dot(bc, bc));
  if (area2 <= DEGENERATE_EPS * maxLen2 * maxLen2) {
    return closestPointDegenerate(p, a, b, c);
  }

  const result = (point: Vec3Tuple, feature: TriangleFeature): ClosestPointResult => ({
    point,
    feature,
    distSq: distSq(p, point),
  });

  const ap = sub(p, a);
  const d1 = dot(ab, ap);
  const d2 = dot(ac, ap);
  if (d1 <= 0 && d2 <= 0) return result(a, TriangleFeature.Vertex0);

  const bp = sub(p, b);
  const d3 = dot(ab, bp);
  const d4 = dot(ac, bp);
  if (d3 >= 0 && d4 <= d3) return result(b, TriangleFeature.Vertex1);

  const vc = d1 * d4 - d3 * d2;
  if (vc <= 0 && d1 >= 0 && d3 <= 0) {
    const v = d1 / (d1 - d3);
    return result(madd(a, ab, v), TriangleFeature.Edge01);
  }

  const cp = sub(p, c);
  const d5 = dot(ab, cp);
  const d6 = dot(ac, cp);
  if (d6 >= 0 && d5 <= d6) return result(c, TriangleFeature.Vertex2);

  const vb = d5 * d2 - d1 * d6;
  if (vb <= 0 && d2 >= 0 && d6 <= 0) {
    const w = d2 / (d2 - d6);
    return result(madd(a, ac, w), TriangleFeature.Edge20);
  }

  const va = d3 * d6 - d5 * d4;
  if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) {
    const w = (d4 - d3) / (d4 - d3 + (d5 - d6));
    return result(madd(b, bc, w), TriangleFeature.Edge12);
  }

  const denom = 1 / (va + vb + vc);
  const v = vb * denom;
  const w = vc * denom;
  return result(madd(madd(a, ab, v), ac, w), TriangleFeature.Face);
}

function vertexAt(mesh: Mesh, index: number): Vec3Tuple {
  const o = index * 3;
  return [mesh.vertices[o], mesh.vertices[o + 1], mesh.vertices[o + 2]];
}

export interface SignedDistanceResult {
  /** Signed distance (negative inside) */
  distance: number;
  /** Index of the closest triangle */
  triangle: number;
  /** Feature of the closest triangle the closest point lies on */
  feature: TriangleFeature;
  /** Closest point on the mesh */
  closestPoint: Vec3Tuple;
  /**
   * Unit gradient of the signed distance at the query point:
   * sign * (p - closestPoint) / |p - closestPoint|. Smooth and exact for
   * face, edge and vertex features alike (it points away from the nearest
   * feature, outward). When the point lies on the surface (distance <=
   * `surfaceEps`) the gradient is undefined and the closest feature's
   * pseudonormal is returned instead.
   */
  normal: Vec3Tuple;
}

export interface SignedDistanceOptions {
  /** Sign determination (default 'pseudonormal') */
  signMode?: SignMode;
  /**
   * Distance at or below which `normal` falls back to the feature
   * pseudonormal (default 0: only exact surface hits).
   */
  surfaceEps?: number;
  /**
   * Triangle BVH (from `buildBvh(mesh)`) to accelerate the closest-triangle
   * search; results are identical to brute force. Omit for brute force.
   */
  bvh?: Bvh;
  /**
   * With a `bvh` and winding sign mode: use the exact O(T) winding number
   * instead of the hierarchical approximation (default false).
   */
  exactWinding?: boolean;
}

/**
 * Unit gradient of the signed distance, sign * (p - c) / |p - c|, or the
 * closest feature's pseudonormal when |p - c| <= surfaceEps. Shared by the
 * CPU reference; the shader implements the same rule.
 */
export function distanceGradient(
  p: Vec3Tuple,
  closest: Vec3Tuple,
  sign: number,
  dist: number,
  surfaceEps: number,
  fallback: () => Vec3Tuple
): Vec3Tuple {
  if (dist > surfaceEps && dist > 0) {
    const s = sign / dist;
    return [(p[0] - closest[0]) * s, (p[1] - closest[1]) * s, (p[2] - closest[2]) * s];
  }
  const n = fallback();
  const l = Math.hypot(n[0], n[1], n[2]);
  return l > 0 ? [n[0] / l, n[1] / l, n[2] / l] : [0, 0, 0];
}

/**
 * Signed distance from `p` to `mesh` (brute force over all triangles).
 * Pass precomputed `normals` when evaluating many points.
 */
export function meshSignedDistance(
  mesh: Mesh,
  p: Vec3Tuple | Vec3,
  normals?: MeshPseudonormals,
  options: SignedDistanceOptions = {}
): SignedDistanceResult {
  const signMode = options.signMode ?? 'pseudonormal';
  const q: Vec3Tuple = Array.isArray(p) ? p : [p.x, p.y, p.z];
  let best: ClosestPointResult | null = null;
  let bestTri = 0;
  const triResult = (t: number) =>
    closestPointOnTriangle(
      q,
      vertexAt(mesh, mesh.indices[t * 3]),
      vertexAt(mesh, mesh.indices[t * 3 + 1]),
      vertexAt(mesh, mesh.indices[t * 3 + 2])
    );

  if (options.bvh && mesh.triangleCount > 0) {
    let cand: ClosestPointResult | null = null;
    const tri = bvhClosestTriangle(options.bvh, q, (t) => {
      const r = triResult(t);
      // Keep the record of the best candidate so far (strictly better, or an
      // equal-distance lower index, mirroring bvhClosestTriangle's rule).
      if (cand === null || r.distSq < cand.distSq || (r.distSq === cand.distSq && t < bestTri)) {
        cand = r;
        bestTri = t;
      }
      return r.distSq;
    });
    best = cand;
    bestTri = tri;
  } else {
    for (let t = 0; t < mesh.triangleCount; t++) {
      const r = triResult(t);
      if (best === null || r.distSq < best.distSq) {
        best = r;
        bestTri = t;
      }
    }
  }

  if (best === null) {
    return { distance: Infinity, triangle: -1, feature: TriangleFeature.Face, closestPoint: [0, 0, 0], normal: [0, 0, 0] };
  }

  const r = best;
  let pn: MeshPseudonormals | undefined = normals;
  const pseudonormal = (): Vec3Tuple => {
    pn ??= computePseudonormals(mesh);
    return getPseudonormal(pn, bestTri, r.feature);
  };
  let s: number;
  if (signMode === 'winding') {
    let w: number;
    if (options.bvh && !options.exactWinding) {
      const idx = mesh.indices;
      w = bvhWindingNumber(options.bvh, q, (t) =>
        triangleSolidAngle(
          q,
          vertexAt(mesh, idx[t * 3]),
          vertexAt(mesh, idx[t * 3 + 1]),
          vertexAt(mesh, idx[t * 3 + 2])
        )
      );
    } else {
      w = windingNumber(mesh, q);
    }
    s = w > 0.5 ? -1 : 1;
  } else {
    s = dot(sub(q, r.point), pseudonormal()) < 0 ? -1 : 1;
  }
  const dist = Math.sqrt(r.distSq);
  return {
    distance: s * dist,
    triangle: bestTri,
    feature: r.feature,
    closestPoint: r.point,
    normal: distanceGradient(q, r.point, s, dist, options.surfaceEps ?? 0, pseudonormal),
  };
}

export interface CpuDistanceField {
  /** Signed distances, x fastest then y then z (same layout as GPU readback) */
  data: Float32Array;
  resolution: number;
  bounds: BoundingBox;
  voxelSize: number;
  /** Sign mode actually used (after resolving 'auto') */
  signMode: SignMode;
  /**
   * With `withNormals`: unit gradient of the signed distance per voxel, 3
   * floats (xyz) per voxel in the same order as `data`. See
   * SignedDistanceResult.normal.
   */
  normals?: Float32Array;
}

export interface CpuFieldOptions {
  /**
   * Closest-triangle acceleration: 'auto' (default) builds a BVH when the
   * mesh has at least BVH_TRIANGLE_THRESHOLD triangles, 'bvh' always does,
   * 'brute' never does (the exact oracle).
   */
  accel?: 'auto' | 'bvh' | 'brute';
  /** Use exact (O(T)) winding numbers even when a BVH is used. */
  exactWinding?: boolean;
}

/**
 * CPU equivalent of `computeDistanceField`: samples voxel centres of the
 * same padded cubic volume. `signMode` defaults to 'auto'.
 */
export function computeDistanceFieldCPU(
  mesh: Mesh,
  config: Partial<DistanceFieldConfig> = {},
  cpuOptions: CpuFieldOptions = {}
): CpuDistanceField {
  const cfg: DistanceFieldConfig = { resolution: 64, padding: 0.1, ...config };
  const { bounds, voxelSize } = computeVolumeBounds(mesh.bounds, cfg);
  const res = cfg.resolution;
  const signMode = resolveSignMode(mesh, cfg.signMode);
  const withNormals = cfg.withNormals ?? false;
  const normals = signMode === 'pseudonormal' || withNormals ? computePseudonormals(mesh) : undefined;
  const data = new Float32Array(res * res * res);
  const outNormals = withNormals ? new Float32Array(res * res * res * 3) : undefined;
  const surfaceEps = SURFACE_EPS_VOXELS * voxelSize;
  const accel = cpuOptions.accel ?? 'auto';
  const bvh =
    accel === 'bvh' || (accel === 'auto' && mesh.triangleCount >= BVH_TRIANGLE_THRESHOLD)
      ? buildBvh(mesh)
      : undefined;
  const exactWinding = cpuOptions.exactWinding;

  for (let z = 0; z < res; z++) {
    for (let y = 0; y < res; y++) {
      for (let x = 0; x < res; x++) {
        const p: Vec3Tuple = [
          bounds.min.x + (x + 0.5) * voxelSize,
          bounds.min.y + (y + 0.5) * voxelSize,
          bounds.min.z + (z + 0.5) * voxelSize,
        ];
        const i = (z * res + y) * res + x;
        const r = meshSignedDistance(mesh, p, normals, { signMode, surfaceEps, bvh, exactWinding });
        data[i] = r.distance;
        if (outNormals) outNormals.set(r.normal, i * 3);
      }
    }
  }

  return { data, resolution: res, bounds, voxelSize, signMode, ...(outNormals ? { normals: outNormals } : {}) };
}
