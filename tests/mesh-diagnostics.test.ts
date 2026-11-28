import { describe, it, expect } from 'vitest';
import * as fs from 'fs';
import * as path from 'path';
import { computeMeshDiagnostics } from '../src/mesh/diagnostics';
import { computeBounds, type Mesh } from '../src/mesh/types';
import { parseOBJ } from '../src/mesh/obj-loader';
import { parseSTL } from '../src/mesh/stl-loader';

function makeMesh(verts: number[], idx: number[]): Mesh {
  const vertices = new Float32Array(verts);
  return {
    vertices,
    indices: new Uint32Array(idx),
    triangleCount: idx.length / 3,
    bounds: computeBounds(vertices),
  };
}

// Unit cube, outward CCW winding.
const CUBE_V = [0,0,0, 1,0,0, 1,1,0, 0,1,0, 0,0,1, 1,0,1, 1,1,1, 0,1,1];
const CUBE_F = [
  0,2,1, 0,3,2, // -z
  4,5,6, 4,6,7, // +z
  0,1,5, 0,5,4, // -y
  3,6,2, 3,7,6, // +y
  0,4,7, 0,7,3, // -x
  1,2,6, 1,6,5, // +x
];

describe('computeMeshDiagnostics (synthetic)', () => {
  it('closed cube is watertight with volume 1', () => {
    const d = computeMeshDiagnostics(makeMesh(CUBE_V, CUBE_F));
    expect(d.boundaryEdgeCount).toBe(0);
    expect(d.nonManifoldEdgeCount).toBe(0);
    expect(d.inconsistentEdgeCount).toBe(0);
    expect(d.degenerateTriangleCount).toBe(0);
    expect(d.signedVolume).toBeCloseTo(1, 6);
    expect(d.mergedVertexCount).toBe(8);
    expect(d.isWatertight).toBe(true);
  });

  it('cube with a missing face has 4 boundary edges', () => {
    const d = computeMeshDiagnostics(makeMesh(CUBE_V, CUBE_F.slice(6))); // drop -z
    expect(d.boundaryEdgeCount).toBe(4);
    expect(d.nonManifoldEdgeCount).toBe(0);
    expect(d.inconsistentEdgeCount).toBe(0);
    expect(d.isWatertight).toBe(false);
  });

  it('flipped triangle yields 3 inconsistent edges', () => {
    const f = CUBE_F.slice();
    [f[1], f[2]] = [f[2], f[1]];
    const d = computeMeshDiagnostics(makeMesh(CUBE_V, f));
    expect(d.inconsistentEdgeCount).toBe(3);
    expect(d.boundaryEdgeCount).toBe(0);
    expect(d.isWatertight).toBe(false);
  });

  it('fully inverted cube has negative volume', () => {
    const f: number[] = [];
    for (let i = 0; i < CUBE_F.length; i += 3) f.push(CUBE_F[i], CUBE_F[i + 2], CUBE_F[i + 1]);
    const d = computeMeshDiagnostics(makeMesh(CUBE_V, f));
    expect(d.inconsistentEdgeCount).toBe(0);
    expect(d.signedVolume).toBeCloseTo(-1, 6);
    expect(d.isWatertight).toBe(false);
  });

  it('merges coincident (duplicated) vertices', () => {
    // Each triangle gets its own copies of vertices (like STL).
    const verts: number[] = [];
    const idx: number[] = [];
    for (const i of CUBE_F) {
      verts.push(CUBE_V[i * 3], CUBE_V[i * 3 + 1], CUBE_V[i * 3 + 2]);
      idx.push(idx.length);
    }
    const d = computeMeshDiagnostics(makeMesh(verts, idx));
    expect(d.mergedVertexCount).toBe(8);
    expect(d.boundaryEdgeCount).toBe(0);
    expect(d.isWatertight).toBe(true);
  });

  it('counts non-manifold edges and degenerate triangles', () => {
    // Three triangles sharing edge (0,1) plus a collapsed triangle.
    const v = [0,0,0, 1,0,0, 0,1,0, 0,-1,0, 0,0,1, 5,5,5];
    const f = [0,1,2, 1,0,3, 0,1,4, 5,5,5];
    const d = computeMeshDiagnostics(makeMesh(v, f));
    expect(d.nonManifoldEdgeCount).toBe(1);
    expect(d.degenerateTriangleCount).toBe(1);
  });
});

describe('computeMeshDiagnostics (public/meshes)', () => {
  const dir = path.join(__dirname, '..', 'public', 'meshes');
  const files = fs.readdirSync(dir).filter((f) => /\.(obj|stl)$/.test(f));

  function load(file: string): Mesh {
    if (file.endsWith('.obj')) return parseOBJ(fs.readFileSync(path.join(dir, file), 'utf-8'));
    const buf = fs.readFileSync(path.join(dir, file));
    return parseSTL(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength) as ArrayBuffer);
  }

  const synthetic = ['cube.obj', 'sphere.obj', 'sphere.stl', 'cylinder.obj', 'cylinder.stl', 'torus.obj'];

  it('finds the sample meshes', () => {
    expect(files.length).toBeGreaterThanOrEqual(9);
  });

  it.each(files)('%s has sane diagnostics', (file) => {
    const d = computeMeshDiagnostics(load(file));
    expect(d.triangleCount).toBeGreaterThan(0);
    expect(d.mergedVertexCount).toBeGreaterThan(0);
    expect(d.nonManifoldEdgeCount).toBeGreaterThanOrEqual(0);
    expect(Number.isFinite(d.signedVolume)).toBe(true);
    if (process.env.MESH_DIAG_LOG) console.log(file, JSON.stringify(d));
  });

  it.each(synthetic)('generated mesh %s is closed, manifold, consistently wound', (file) => {
    const d = computeMeshDiagnostics(load(file));
    expect(d.boundaryEdgeCount).toBe(0);
    expect(d.nonManifoldEdgeCount).toBe(0);
    expect(d.inconsistentEdgeCount).toBe(0);
    expect(d.signedVolume).toBeGreaterThan(0);
  });
});
