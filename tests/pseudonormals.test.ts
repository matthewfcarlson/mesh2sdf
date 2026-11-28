import { describe, it, expect } from 'vitest';
import * as fs from 'fs';
import * as path from 'path';
import { parseOBJ } from '../src/mesh/obj-loader';
import { parseSTL } from '../src/mesh/stl-loader';
import { computeBounds, type Mesh } from '../src/mesh/types';
import {
  computePseudonormals,
  getPseudonormal,
  weldVertices,
  TriangleFeature,
  FLOATS_PER_TRIANGLE,
} from '../src/sdf/pseudonormals';

const MESHES_DIR = path.join(__dirname, '..', 'public', 'meshes');
const loadOBJ = (f: string) => parseOBJ(fs.readFileSync(path.join(MESHES_DIR, f), 'utf-8'));

function vertexOf(mesh: Mesh, tri: number, corner: number): [number, number, number] {
  const i = mesh.indices[tri * 3 + corner] * 3;
  return [mesh.vertices[i], mesh.vertices[i + 1], mesh.vertices[i + 2]];
}

describe('weldVertices', () => {
  it('merges coincident positions and keeps distinct ones', () => {
    const v = new Float32Array([0, 0, 0, 1, 0, 0, 0, 0, 1e-9, 1, 0, 0, 0, 1, 0]);
    const { ids, count } = weldVertices(v, 1e-6);
    expect(count).toBe(3);
    expect(ids[0]).toBe(ids[2]);
    expect(ids[1]).toBe(ids[3]);
    expect(new Set([ids[0], ids[1], ids[4]]).size).toBe(3);
  });

  it('welds points that straddle a quantization cell boundary', () => {
    const v = new Float32Array([0.9999999e-3, 0, 0, 1.0000001e-3, 0, 0]);
    expect(weldVertices(v, 1e-3).count).toBe(1);
  });
});

describe('computePseudonormals - cube', () => {
  const cube = loadOBJ('cube.obj');
  const pn = computePseudonormals(cube);

  it('has one normal block per triangle', () => {
    expect(pn.triangleNormals.length).toBe(cube.triangleCount * FLOATS_PER_TRIANGLE);
    expect(pn.weldedVertexCount).toBe(8);
  });

  it('face normals are outward unit axis vectors', () => {
    for (let t = 0; t < cube.triangleCount; t++) {
      const n = getPseudonormal(pn, t, TriangleFeature.Face);
      const c = [0, 1, 2].map((k) => (vertexOf(cube, t, 0)[k] + vertexOf(cube, t, 1)[k] + vertexOf(cube, t, 2)[k]) / 3);
      expect(Math.hypot(...n)).toBeCloseTo(1, 6);
      // Outward: aligned with the centroid direction on a centred cube.
      expect(n[0] * c[0] + n[1] * c[1] + n[2] * c[2]).toBeCloseTo(0.5, 5);
    }
  });

  it('vertex pseudonormals point along the corner diagonal', () => {
    const inv = 1 / Math.sqrt(3);
    for (let t = 0; t < cube.triangleCount; t++) {
      for (let k = 0; k < 3; k++) {
        const v = vertexOf(cube, t, k);
        const n = getPseudonormal(pn, t, TriangleFeature.Vertex0 + k);
        for (let a = 0; a < 3; a++) expect(n[a]).toBeCloseTo(Math.sign(v[a]) * inv, 5);
      }
    }
  });

  it('edge pseudonormals: face normal on diagonals, bisector on box edges', () => {
    const edges = [
      [TriangleFeature.Edge01, 0, 1],
      [TriangleFeature.Edge12, 1, 2],
      [TriangleFeature.Edge20, 2, 0],
    ] as const;
    for (let t = 0; t < cube.triangleCount; t++) {
      const face = getPseudonormal(pn, t, TriangleFeature.Face);
      for (const [f, i, j] of edges) {
        const a = vertexOf(cube, t, i);
        const b = vertexOf(cube, t, j);
        const mid = [0, 1, 2].map((k) => (a[k] + b[k]) / 2);
        const n = getPseudonormal(pn, t, f);
        const zeros = mid.filter((m) => Math.abs(m) < 1e-6).length;
        if (zeros === 2) {
          // Face diagonal (midpoint is face centre): both faces coplanar.
          for (let k = 0; k < 3; k++) expect(n[k]).toBeCloseTo(face[k], 5);
        } else {
          // Box edge: normalized sum of the two face normals.
          expect(zeros).toBe(1);
          for (let k = 0; k < 3; k++) {
            expect(n[k]).toBeCloseTo(Math.abs(mid[k]) < 1e-6 ? 0 : Math.sign(mid[k]) / Math.SQRT2, 5);
          }
        }
      }
    }
  });
});

describe('computePseudonormals - sphere', () => {
  function checkRadial(mesh: Mesh) {
    const pn = computePseudonormals(mesh);
    let minDot = 1;
    for (let t = 0; t < mesh.triangleCount; t++) {
      for (let k = 0; k < 3; k++) {
        const v = vertexOf(mesh, t, k);
        const len = Math.hypot(...v);
        const n = getPseudonormal(pn, t, TriangleFeature.Vertex0 + k);
        minDot = Math.min(minDot, (n[0] * v[0] + n[1] * v[1] + n[2] * v[2]) / len);
      }
    }
    return minDot;
  }

  it('vertex pseudonormals are radial, including seam and pole vertices', () => {
    expect(checkRadial(loadOBJ('sphere.obj'))).toBeGreaterThan(0.99);
  });

  it('welds unindexed STL triangles so vertex normals are still radial', () => {
    const data = fs.readFileSync(path.join(MESHES_DIR, 'sphere.stl'));
    const stl = parseSTL(data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength));
    expect(checkRadial(stl)).toBeGreaterThan(0.99);
  });
});

describe('computePseudonormals - degenerate triangles', () => {
  it('produces finite (zero) face normal for zero-area triangles', () => {
    const vertices = new Float32Array([0, 0, 0, 1, 0, 0, 2, 0, 0]);
    const mesh: Mesh = {
      vertices,
      indices: new Uint32Array([0, 1, 2]),
      triangleCount: 1,
      bounds: computeBounds(vertices),
    };
    const pn = computePseudonormals(mesh);
    for (const x of pn.triangleNormals) expect(Number.isFinite(x)).toBe(true);
    expect(getPseudonormal(pn, 0, TriangleFeature.Face)).toEqual([0, 0, 0]);
  });
});
