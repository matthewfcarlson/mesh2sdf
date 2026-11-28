/**
 * Mesh diagnostics: topology/orientation checks that predict whether
 * pseudonormal-based sign determination is reliable.
 */

import type { Mesh } from './types';

export interface MeshDiagnostics {
  /** Vertex count after merging coincident vertices */
  mergedVertexCount: number;
  triangleCount: number;
  /** Undirected edges used by exactly 1 (non-degenerate) triangle */
  boundaryEdgeCount: number;
  /** Undirected edges used by more than 2 triangles */
  nonManifoldEdgeCount: number;
  /** Edges used by exactly 2 triangles that traverse the edge in the same direction */
  inconsistentEdgeCount: number;
  /** Signed volume (positive for outward/CCW winding on a closed mesh) */
  signedVolume: number;
  /** Triangles with repeated vertex indices (after merge) or near-zero area */
  degenerateTriangleCount: number;
  /** True when closed, manifold, consistently oriented, and positive volume */
  isWatertight: boolean;
}

export interface DiagnosticsOptions {
  /** Merge tolerance as a fraction of the bounding box diagonal (default 1e-6) */
  mergeTolerance?: number;
  /** Area threshold as a fraction of diagonal squared (default 1e-12) */
  areaTolerance?: number;
}

export function computeMeshDiagnostics(mesh: Mesh, options: DiagnosticsOptions = {}): MeshDiagnostics {
  const { vertices, indices } = mesh;
  const triCount = Math.floor(indices.length / 3);

  const b = mesh.bounds;
  const dx = b.max.x - b.min.x;
  const dy = b.max.y - b.min.y;
  const dz = b.max.z - b.min.z;
  const diag = Math.sqrt(dx * dx + dy * dy + dz * dz) || 1;
  const cell = diag * (options.mergeTolerance ?? 1e-6);
  const areaEps = diag * diag * (options.areaTolerance ?? 1e-12);

  // Merge coincident vertices by quantizing positions.
  const remap = new Uint32Array(vertices.length / 3);
  const lookup = new Map<string, number>();
  let merged = 0;
  for (let i = 0; i < remap.length; i++) {
    const key =
      Math.round(vertices[i * 3] / cell) + ',' +
      Math.round(vertices[i * 3 + 1] / cell) + ',' +
      Math.round(vertices[i * 3 + 2] / cell);
    let id = lookup.get(key);
    if (id === undefined) {
      id = merged++;
      lookup.set(key, id);
    }
    remap[i] = id;
  }

  // Directed edge usage: key = min*N+max, track forward (min->max) and backward counts.
  const N = merged;
  const edges = new Map<number, { fwd: number; bwd: number }>();
  const addEdge = (a: number, b2: number) => {
    const lo = a < b2 ? a : b2;
    const hi = a < b2 ? b2 : a;
    const key = lo * N + hi;
    let e = edges.get(key);
    if (!e) {
      e = { fwd: 0, bwd: 0 };
      edges.set(key, e);
    }
    if (a === lo) e.fwd++;
    else e.bwd++;
  };

  let degenerate = 0;
  let volume6 = 0;
  for (let t = 0; t < triCount; t++) {
    const i0 = indices[t * 3], i1 = indices[t * 3 + 1], i2 = indices[t * 3 + 2];
    const a = remap[i0], c = remap[i1], d = remap[i2];

    const ax = vertices[i0 * 3], ay = vertices[i0 * 3 + 1], az = vertices[i0 * 3 + 2];
    const bx = vertices[i1 * 3], by = vertices[i1 * 3 + 1], bz = vertices[i1 * 3 + 2];
    const cx = vertices[i2 * 3], cy = vertices[i2 * 3 + 1], cz = vertices[i2 * 3 + 2];

    // a . (b x c)
    volume6 += ax * (by * cz - bz * cy) - ay * (bx * cz - bz * cx) + az * (bx * cy - by * cx);

    const ux = bx - ax, uy = by - ay, uz = bz - az;
    const vx = cx - ax, vy = cy - ay, vz = cz - az;
    const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    const area = 0.5 * Math.sqrt(nx * nx + ny * ny + nz * nz);

    if (a === c || c === d || a === d || area <= areaEps) {
      degenerate++;
      continue; // degenerate triangles don't contribute to edge topology
    }
    addEdge(a, c);
    addEdge(c, d);
    addEdge(d, a);
  }

  let boundary = 0, nonManifold = 0, inconsistent = 0;
  for (const e of edges.values()) {
    const n = e.fwd + e.bwd;
    if (n === 1) boundary++;
    else if (n > 2) nonManifold++;
    else if (e.fwd === 2 || e.bwd === 2) inconsistent++;
  }

  const signedVolume = volume6 / 6;
  return {
    mergedVertexCount: merged,
    triangleCount: triCount,
    boundaryEdgeCount: boundary,
    nonManifoldEdgeCount: nonManifold,
    inconsistentEdgeCount: inconsistent,
    signedVolume,
    degenerateTriangleCount: degenerate,
    isWatertight: boundary === 0 && nonManifold === 0 && inconsistent === 0 && signedVolume > 0,
  };
}
