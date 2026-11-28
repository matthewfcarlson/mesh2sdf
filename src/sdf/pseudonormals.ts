/**
 * Angle-weighted pseudonormals (Baerentzen & Aanaes, "Signed Distance
 * Computation Using the Angle Weighted Pseudonormal", 2005).
 *
 * For a closed, consistently oriented mesh, the sign of
 * dot(p - c, n) is the inside/outside sign of p, where c is the closest
 * point on the mesh to p and n is the pseudonormal of the feature (face,
 * edge or vertex) that c lies on:
 *  - face:   the face normal
 *  - edge:   the sum of the normals of the faces sharing the edge
 *  - vertex: the sum of incident face normals, each weighted by the
 *            incident angle of the face at that vertex
 *
 * The same data is used by the CPU reference and uploaded to the GPU shader,
 * so the layout is GPU-friendly: for each triangle, NORMALS_PER_TRIANGLE
 * vec4-padded normals indexed by `TriangleFeature`.
 */

import type { Mesh } from '../mesh/types';

/**
 * Feature of a triangle that a closest point lies on. The numeric values are
 * shared with `mesh-distance.wgsl` and index the per-triangle normal block.
 */
export enum TriangleFeature {
  Face = 0,
  /** Edge v0 -> v1 */
  Edge01 = 1,
  /** Edge v1 -> v2 */
  Edge12 = 2,
  /** Edge v2 -> v0 */
  Edge20 = 3,
  Vertex0 = 4,
  Vertex1 = 5,
  Vertex2 = 6,
}

/** Number of normals stored per triangle (face + 3 edges + 3 vertices). */
export const NORMALS_PER_TRIANGLE = 7;
/** Floats per stored normal (vec4 padding to match WGSL `array<vec4f>`). */
export const FLOATS_PER_NORMAL = 4;
/** Floats per triangle in `MeshPseudonormals.triangleNormals`. */
export const FLOATS_PER_TRIANGLE = NORMALS_PER_TRIANGLE * FLOATS_PER_NORMAL;

export interface MeshPseudonormals {
  /**
   * Per-triangle pseudonormal block, `FLOATS_PER_TRIANGLE` floats per
   * triangle. Normal for feature `f` of triangle `t` starts at
   * `(t * NORMALS_PER_TRIANGLE + f) * FLOATS_PER_NORMAL` (xyz, w = 0).
   * Normals are unit length, or zero where undefined (degenerate geometry).
   */
  triangleNormals: Float32Array;
  /**
   * Welded vertex id for every input vertex. Vertices at the same position
   * (within tolerance) share an id so that seams and per-face (STL) meshes
   * get correct edge/vertex pseudonormals.
   */
  weldedIds: Uint32Array;
  /** Number of distinct welded vertices. */
  weldedVertexCount: number;
}

export interface PseudonormalOptions {
  /**
   * Weld tolerance relative to the mesh bounding-box diagonal.
   * Defaults to 1e-6.
   */
  weldTolerance?: number;
}

/**
 * Merge vertices that share a position (within `tolerance`, absolute).
 * Returns a welded id per input vertex.
 */
export function weldVertices(
  vertices: ArrayLike<number>,
  tolerance: number
): { ids: Uint32Array; count: number } {
  const n = Math.floor(vertices.length / 3);
  const ids = new Uint32Array(n);
  const inv = tolerance > 0 ? 1 / tolerance : 0;
  // Hash on quantized cells; also check neighbouring cells so points that
  // straddle a cell boundary still weld.
  const cells = new Map<string, number[]>();
  const reps: number[] = []; // representative input index per welded id
  let count = 0;

  for (let i = 0; i < n; i++) {
    const x = vertices[i * 3];
    const y = vertices[i * 3 + 1];
    const z = vertices[i * 3 + 2];
    const cx = Math.floor(x * inv);
    const cy = Math.floor(y * inv);
    const cz = Math.floor(z * inv);

    let found = -1;
    search: for (let dx = -1; dx <= 1; dx++) {
      for (let dy = -1; dy <= 1; dy++) {
        for (let dz = -1; dz <= 1; dz++) {
          const bucket = cells.get(`${cx + dx},${cy + dy},${cz + dz}`);
          if (!bucket) continue;
          for (const id of bucket) {
            const r = reps[id] * 3;
            if (
              Math.abs(vertices[r] - x) <= tolerance &&
              Math.abs(vertices[r + 1] - y) <= tolerance &&
              Math.abs(vertices[r + 2] - z) <= tolerance
            ) {
              found = id;
              break search;
            }
          }
        }
      }
    }

    if (found < 0) {
      found = count++;
      reps.push(i);
      const key = `${cx},${cy},${cz}`;
      const bucket = cells.get(key);
      if (bucket) bucket.push(found);
      else cells.set(key, [found]);
    }
    ids[i] = found;
  }

  return { ids, count };
}

function normalizeInto(out: Float32Array, offset: number, x: number, y: number, z: number): void {
  const len = Math.sqrt(x * x + y * y + z * z);
  if (len > 1e-30) {
    out[offset] = x / len;
    out[offset + 1] = y / len;
    out[offset + 2] = z / len;
  } else {
    out[offset] = 0;
    out[offset + 1] = 0;
    out[offset + 2] = 0;
  }
  out[offset + 3] = 0;
}

/** Angle at vertex `a` between edges (a->b) and (a->c); 0 if degenerate. */
function cornerAngle(
  ax: number, ay: number, az: number,
  bx: number, by: number, bz: number,
  cx: number, cy: number, cz: number
): number {
  const ux = bx - ax, uy = by - ay, uz = bz - az;
  const vx = cx - ax, vy = cy - ay, vz = cz - az;
  const crx = uy * vz - uz * vy;
  const cry = uz * vx - ux * vz;
  const crz = ux * vy - uy * vx;
  const s = Math.sqrt(crx * crx + cry * cry + crz * crz);
  const c = ux * vx + uy * vy + uz * vz;
  if (s === 0 && c === 0) return 0;
  return Math.atan2(s, c);
}

/**
 * Compute face, edge and vertex angle-weighted pseudonormals for a mesh.
 */
export function computePseudonormals(
  mesh: Mesh,
  options: PseudonormalOptions = {}
): MeshPseudonormals {
  const { vertices, indices } = mesh;
  const triCount = mesh.triangleCount;

  const dx = mesh.bounds.max.x - mesh.bounds.min.x;
  const dy = mesh.bounds.max.y - mesh.bounds.min.y;
  const dz = mesh.bounds.max.z - mesh.bounds.min.z;
  const diag = Math.sqrt(dx * dx + dy * dy + dz * dz);
  const tolerance = (options.weldTolerance ?? 1e-6) * (diag > 0 ? diag : 1);

  const { ids, count } = weldVertices(vertices, tolerance);

  // Unit face normals (float64 for accumulation).
  const faceN = new Float64Array(triCount * 3);
  const vertexAcc = new Float64Array(count * 3);
  const edgeAcc = new Map<number, [number, number, number]>();
  const edgeKey = (a: number, b: number) => (a < b ? a * count + b : b * count + a);

  const addEdge = (a: number, b: number, nx: number, ny: number, nz: number) => {
    const key = edgeKey(a, b);
    const acc = edgeAcc.get(key);
    if (acc) {
      acc[0] += nx;
      acc[1] += ny;
      acc[2] += nz;
    } else {
      edgeAcc.set(key, [nx, ny, nz]);
    }
  };

  for (let t = 0; t < triCount; t++) {
    const i0 = indices[t * 3], i1 = indices[t * 3 + 1], i2 = indices[t * 3 + 2];
    const ax = vertices[i0 * 3], ay = vertices[i0 * 3 + 1], az = vertices[i0 * 3 + 2];
    const bx = vertices[i1 * 3], by = vertices[i1 * 3 + 1], bz = vertices[i1 * 3 + 2];
    const cx = vertices[i2 * 3], cy = vertices[i2 * 3 + 1], cz = vertices[i2 * 3 + 2];

    const e0x = bx - ax, e0y = by - ay, e0z = bz - az;
    const e1x = cx - ax, e1y = cy - ay, e1z = cz - az;
    let nx = e0y * e1z - e0z * e1y;
    let ny = e0z * e1x - e0x * e1z;
    let nz = e0x * e1y - e0y * e1x;
    const len = Math.sqrt(nx * nx + ny * ny + nz * nz);
    if (len > 1e-30) {
      nx /= len;
      ny /= len;
      nz /= len;
    } else {
      nx = ny = nz = 0;
    }
    faceN[t * 3] = nx;
    faceN[t * 3 + 1] = ny;
    faceN[t * 3 + 2] = nz;

    const w0 = ids[i0], w1 = ids[i1], w2 = ids[i2];

    // Edge pseudonormal: plain sum of adjacent face normals.
    addEdge(w0, w1, nx, ny, nz);
    addEdge(w1, w2, nx, ny, nz);
    addEdge(w2, w0, nx, ny, nz);

    // Vertex pseudonormal: angle-weighted sum.
    const a0 = cornerAngle(ax, ay, az, bx, by, bz, cx, cy, cz);
    const a1 = cornerAngle(bx, by, bz, cx, cy, cz, ax, ay, az);
    const a2 = cornerAngle(cx, cy, cz, ax, ay, az, bx, by, bz);
    vertexAcc[w0 * 3] += a0 * nx; vertexAcc[w0 * 3 + 1] += a0 * ny; vertexAcc[w0 * 3 + 2] += a0 * nz;
    vertexAcc[w1 * 3] += a1 * nx; vertexAcc[w1 * 3 + 1] += a1 * ny; vertexAcc[w1 * 3 + 2] += a1 * nz;
    vertexAcc[w2 * 3] += a2 * nx; vertexAcc[w2 * 3 + 1] += a2 * ny; vertexAcc[w2 * 3 + 2] += a2 * nz;
  }

  const out = new Float32Array(triCount * FLOATS_PER_TRIANGLE);
  const slot = (t: number, f: TriangleFeature) => (t * NORMALS_PER_TRIANGLE + f) * FLOATS_PER_NORMAL;

  for (let t = 0; t < triCount; t++) {
    const w = [ids[indices[t * 3]], ids[indices[t * 3 + 1]], ids[indices[t * 3 + 2]]];

    normalizeInto(out, slot(t, TriangleFeature.Face), faceN[t * 3], faceN[t * 3 + 1], faceN[t * 3 + 2]);

    const edges: [number, number, TriangleFeature][] = [
      [w[0], w[1], TriangleFeature.Edge01],
      [w[1], w[2], TriangleFeature.Edge12],
      [w[2], w[0], TriangleFeature.Edge20],
    ];
    for (const [a, b, f] of edges) {
      const acc = edgeAcc.get(edgeKey(a, b))!;
      normalizeInto(out, slot(t, f), acc[0], acc[1], acc[2]);
    }

    for (let k = 0; k < 3; k++) {
      const v = w[k];
      normalizeInto(
        out,
        slot(t, TriangleFeature.Vertex0 + k),
        vertexAcc[v * 3],
        vertexAcc[v * 3 + 1],
        vertexAcc[v * 3 + 2]
      );
    }
  }

  return { triangleNormals: out, weldedIds: ids, weldedVertexCount: count };
}

/** Read the pseudonormal for `feature` of triangle `tri`. */
export function getPseudonormal(
  normals: MeshPseudonormals,
  tri: number,
  feature: TriangleFeature
): [number, number, number] {
  const o = (tri * NORMALS_PER_TRIANGLE + feature) * FLOATS_PER_NORMAL;
  const n = normals.triangleNormals;
  return [n[o], n[o + 1], n[o + 2]];
}
