import { describe, it, expect } from 'vitest';
import * as fs from 'fs';
import * as path from 'path';
import { parseOBJ } from '../src/mesh/obj-loader';
import { parseSTL } from '../src/mesh/stl-loader';
import { computeBounds, type Mesh } from '../src/mesh/types';
import {
  closestPointOnTriangle,
  meshSignedDistance,
  computeDistanceFieldCPU,
  type Vec3Tuple,
} from '../src/sdf/cpu-distance-field';
import { computePseudonormals, TriangleFeature } from '../src/sdf/pseudonormals';

const MESHES_DIR = path.join(__dirname, '..', 'public', 'meshes');
const loadOBJ = (f: string) => parseOBJ(fs.readFileSync(path.join(MESHES_DIR, f), 'utf-8'));
const loadSTL = (f: string) => {
  const data = fs.readFileSync(path.join(MESHES_DIR, f));
  return parseSTL(data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength));
};

/** Deterministic PRNG (mulberry32). */
function rng(seed: number) {
  return () => {
    seed |= 0;
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const sub = (a: Vec3Tuple, b: Vec3Tuple): Vec3Tuple => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const dot = (a: Vec3Tuple, b: Vec3Tuple) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a: Vec3Tuple, b: Vec3Tuple): Vec3Tuple => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];

function segDistSq(p: Vec3Tuple, a: Vec3Tuple, b: Vec3Tuple) {
  const ab = sub(b, a);
  const t = Math.min(1, Math.max(0, dot(sub(p, a), ab) / dot(ab, ab)));
  const d = sub(p, [a[0] + ab[0] * t, a[1] + ab[1] * t, a[2] + ab[2] * t]);
  return dot(d, d);
}

/** Independent reference: plane projection if inside, else nearest edge. */
function bruteTriangleDistSq(p: Vec3Tuple, a: Vec3Tuple, b: Vec3Tuple, c: Vec3Tuple) {
  const n = cross(sub(b, a), sub(c, a));
  const nn = dot(n, n);
  const h = dot(sub(p, a), n) / nn;
  const q: Vec3Tuple = [p[0] - n[0] * h, p[1] - n[1] * h, p[2] - n[2] * h];
  const inside =
    dot(cross(sub(b, a), sub(q, a)), n) >= 0 &&
    dot(cross(sub(c, b), sub(q, b)), n) >= 0 &&
    dot(cross(sub(a, c), sub(q, c)), n) >= 0;
  if (inside) return h * h * nn;
  return Math.min(segDistSq(p, a, b), segDistSq(p, b, c), segDistSq(p, c, a));
}

function boxSDF(p: Vec3Tuple, half: number) {
  const q = p.map((x) => Math.abs(x) - half);
  const outside = Math.hypot(...q.map((x) => Math.max(x, 0)));
  return outside + Math.min(Math.max(q[0], q[1], q[2]), 0);
}

describe('closestPointOnTriangle', () => {
  const a: Vec3Tuple = [0, 0, 0];
  const b: Vec3Tuple = [1, 0, 0];
  const c: Vec3Tuple = [0, 1, 0];

  it('classifies each Voronoi region', () => {
    const cases: [Vec3Tuple, TriangleFeature, Vec3Tuple][] = [
      [[0.2, 0.2, 1], TriangleFeature.Face, [0.2, 0.2, 0]],
      [[-1, -1, 0.5], TriangleFeature.Vertex0, a],
      [[2, -0.5, 0], TriangleFeature.Vertex1, b],
      [[-0.5, 2, 0], TriangleFeature.Vertex2, c],
      [[0.5, -1, 0], TriangleFeature.Edge01, [0.5, 0, 0]],
      [[1, 1, 0], TriangleFeature.Edge12, [0.5, 0.5, 0]],
      [[-1, 0.5, 0], TriangleFeature.Edge20, [0, 0.5, 0]],
    ];
    for (const [p, feature, expected] of cases) {
      const r = closestPointOnTriangle(p, a, b, c);
      expect(r.feature).toBe(feature);
      for (let k = 0; k < 3; k++) expect(r.point[k]).toBeCloseTo(expected[k], 10);
    }
  });

  it('fixes the old clamp-and-rescale bug in the hypotenuse region', () => {
    // Old code rescaled (s, t) = (1.5, 0.8) to (0.652, 0.348), distance
    // ~0.961. The true closest point is (0.85, 0.15) on the hypotenuse.
    const p: Vec3Tuple = [1.5, 0.8, 0];
    const r = closestPointOnTriangle(p, a, b, c);
    expect(r.feature).toBe(TriangleFeature.Edge12);
    expect(r.point[0]).toBeCloseTo(0.85, 10);
    expect(r.point[1]).toBeCloseTo(0.15, 10);
    expect(Math.sqrt(r.distSq)).toBeCloseTo(0.65 * Math.SQRT2, 10);
  });

  it('matches an independent brute-force reference on random inputs', () => {
    const rand = rng(1234);
    const v = (): Vec3Tuple => [rand() * 4 - 2, rand() * 4 - 2, rand() * 4 - 2];
    for (let i = 0; i < 2000; i++) {
      const [p, ta, tb, tc] = [v(), v(), v(), v()];
      const r = closestPointOnTriangle(p, ta, tb, tc);
      expect(r.distSq).toBeCloseTo(bruteTriangleDistSq(p, ta, tb, tc), 9);
      // distSq must be consistent with the returned point.
      const d = sub(p, r.point);
      expect(r.distSq).toBeCloseTo(dot(d, d), 12);
    }
  });

  it('handles degenerate triangles (collinear and coincident vertices)', () => {
    const r1 = closestPointOnTriangle([0.5, 1, 0], [0, 0, 0], [1, 0, 0], [2, 0, 0]);
    expect(Number.isFinite(r1.distSq)).toBe(true);
    expect(Math.sqrt(r1.distSq)).toBeCloseTo(1, 10);
    expect(r1.feature).toBe(TriangleFeature.Edge01);

    const r2 = closestPointOnTriangle([3, 0, 0], [0, 0, 0], [1, 0, 0], [2, 0, 0]);
    expect(Math.sqrt(r2.distSq)).toBeCloseTo(1, 10);
    expect(r2.feature).toBe(TriangleFeature.Vertex2);

    const r3 = closestPointOnTriangle([1, 2, 2], [1, 0, 0], [1, 0, 0], [1, 0, 0]);
    expect(Math.sqrt(r3.distSq)).toBeCloseTo(Math.sqrt(8), 10);
    expect([TriangleFeature.Vertex0, TriangleFeature.Vertex1, TriangleFeature.Vertex2]).toContain(r3.feature);
  });
});

describe('meshSignedDistance - cube (box SDF)', () => {
  const cube = loadOBJ('cube.obj');
  const normals = computePseudonormals(cube);
  const sd = (p: Vec3Tuple) => meshSignedDistance(cube, p, normals).distance;

  it('is exact at named points inside, outside, near faces/edges/corners', () => {
    const points: Vec3Tuple[] = [
      [0, 0, 0],
      [0.45, 0.45, 0.45], // inside near corner
      [0.49, 0.49, 0], // inside near edge
      [0.6, 0.6, 0.6], // outside corner region
      [0.6, 0.6, 0], // outside edge region
      [0.55, 0.6, -0.1], // outside edge region, off-centre
      [0.7, 0, 0], // outside face
      [0, 0, -0.51],
      [0.5001, 0.5001, 0.5001], // just outside corner
      [0.4999, 0.4999, 0.4999], // just inside corner
      [0.6, 0.2, 0.2], // outside near face diagonal (shared coplanar edge)
      [0.6, 0.1, -0.1],
      [2, 3, -1],
      [-0.25, 0.3, 0.1],
    ];
    for (const p of points) expect(sd(p)).toBeCloseTo(boxSDF(p, 0.5), 6);
  });

  it('matches the box SDF on random points (sign and magnitude)', () => {
    const rand = rng(42);
    for (let i = 0; i < 3000; i++) {
      const p: Vec3Tuple = [rand() * 1.6 - 0.8, rand() * 1.6 - 0.8, rand() * 1.6 - 0.8];
      expect(sd(p)).toBeCloseTo(boxSDF(p, 0.5), 6);
    }
  });
});

describe('meshSignedDistance - sphere (|p| - r)', () => {
  // Radius 0.5, 24x32 tessellation. Max deviation of the polyhedron from the
  // true sphere is ~r*(1-cos(pi/24)) + small ≈ 0.005.
  const TOL = 0.008;

  for (const [name, mesh] of [
    ['sphere.obj', loadOBJ('sphere.obj')],
    ['sphere.stl', loadSTL('sphere.stl')],
  ] as const) {
    it(`${name}: distance within tessellation tolerance and signs correct`, () => {
      const normals = computePseudonormals(mesh);
      const rand = rng(7);
      for (let i = 0; i < 400; i++) {
        // Random direction, radius in [0.05, 0.9], biased toward the surface
        const dir: Vec3Tuple = [rand() * 2 - 1, rand() * 2 - 1, rand() * 2 - 1];
        const len = Math.hypot(...dir) || 1;
        const r = i % 2 === 0 ? 0.5 + (rand() - 0.5) * 0.1 : 0.05 + rand() * 0.85;
        const p: Vec3Tuple = [(dir[0] / len) * r, (dir[1] / len) * r, (dir[2] / len) * r];
        const d = meshSignedDistance(mesh, p, normals).distance;
        expect(Math.abs(d - (r - 0.5))).toBeLessThan(TOL);
        if (Math.abs(r - 0.5) > TOL) expect(Math.sign(d)).toBe(Math.sign(r - 0.5));
      }
    });
  }

  it('gets the sign right exactly at mesh vertices and edges (offset along the normal)', () => {
    const mesh = loadOBJ('sphere.obj');
    const normals = computePseudonormals(mesh);
    for (let t = 0; t < mesh.triangleCount; t += 7) {
      const i0 = mesh.indices[t * 3] * 3;
      const i1 = mesh.indices[t * 3 + 1] * 3;
      const v0: Vec3Tuple = [mesh.vertices[i0], mesh.vertices[i0 + 1], mesh.vertices[i0 + 2]];
      const v1: Vec3Tuple = [mesh.vertices[i1], mesh.vertices[i1 + 1], mesh.vertices[i1 + 2]];
      for (const q of [v0, [(v0[0] + v1[0]) / 2, (v0[1] + v1[1]) / 2, (v0[2] + v1[2]) / 2] as Vec3Tuple]) {
        const len = Math.hypot(...q);
        for (const s of [1.01, 0.99]) {
          const p: Vec3Tuple = [q[0] * s, q[1] * s, q[2] * s];
          const d = meshSignedDistance(mesh, p, normals).distance;
          expect(Math.sign(d)).toBe(s > 1 ? 1 : -1);
          expect(Math.abs(d)).toBeLessThan(len * 0.011);
        }
      }
    }
  });
});

describe('meshSignedDistance - torus (non-convex)', () => {
  it('matches the analytic torus SDF', () => {
    const mesh = loadOBJ('torus.obj');
    const normals = computePseudonormals(mesh);
    const torus = (p: Vec3Tuple) => Math.hypot(Math.hypot(p[0], p[2]) - 0.35, p[1]) - 0.15;
    const rand = rng(99);
    for (let i = 0; i < 300; i++) {
      const p: Vec3Tuple = [rand() * 1.2 - 0.6, rand() * 0.5 - 0.25, rand() * 1.2 - 0.6];
      const expected = torus(p);
      const d = meshSignedDistance(mesh, p, normals).distance;
      expect(Math.abs(d - expected)).toBeLessThan(0.01);
      if (Math.abs(expected) > 0.01) expect(Math.sign(d)).toBe(Math.sign(expected));
    }
  });
});

describe('sample analytic meshes are outward-oriented', () => {
  // Pseudonormal signing requires outward (CCW-from-outside) winding.
  const signedVolume = (m: Mesh) => {
    let v = 0;
    const V = m.vertices;
    for (let t = 0; t < m.triangleCount; t++) {
      const [a, b, c] = [0, 1, 2].map((k) => m.indices[t * 3 + k] * 3);
      v +=
        (V[a] * (V[b + 1] * V[c + 2] - V[b + 2] * V[c + 1]) -
          V[a + 1] * (V[b] * V[c + 2] - V[b + 2] * V[c]) +
          V[a + 2] * (V[b] * V[c + 1] - V[b + 1] * V[c])) /
        6;
    }
    return v;
  };
  const cases: [string, Mesh, number][] = [
    ['cube.obj', loadOBJ('cube.obj'), 1],
    ['sphere.obj', loadOBJ('sphere.obj'), (4 / 3) * Math.PI * 0.125],
    ['sphere.stl', loadSTL('sphere.stl'), (4 / 3) * Math.PI * 0.125],
    ['torus.obj', loadOBJ('torus.obj'), 2 * Math.PI * Math.PI * 0.35 * 0.15 * 0.15],
    ['cylinder.obj', loadOBJ('cylinder.obj'), Math.PI * 0.25],
    ['cylinder.stl', loadSTL('cylinder.stl'), Math.PI * 0.25],
  ];
  for (const [name, mesh, analytic] of cases) {
    it(`${name} has positive volume close to analytic`, () => {
      const v = signedVolume(mesh);
      expect(v).toBeGreaterThan(0);
      expect(Math.abs(v - analytic) / analytic).toBeLessThan(0.05);
    });
  }
});

describe('meshSignedDistance - cylinder', () => {
  it('matches the analytic capped-cylinder SDF away from the tessellated rim', () => {
    const mesh = loadOBJ('cylinder.obj');
    const normals = computePseudonormals(mesh);
    const cyl = (p: Vec3Tuple) => {
      const dx = Math.hypot(p[0], p[2]) - 0.5;
      const dy = Math.abs(p[1]) - 0.5;
      return Math.min(Math.max(dx, dy), 0) + Math.hypot(Math.max(dx, 0), Math.max(dy, 0));
    };
    const rand = rng(5);
    for (let i = 0; i < 300; i++) {
      const p: Vec3Tuple = [rand() * 1.6 - 0.8, rand() * 1.6 - 0.8, rand() * 1.6 - 0.8];
      const expected = cyl(p);
      const d = meshSignedDistance(mesh, p, normals).distance;
      // 32 segments: radial deviation <= 0.5 * (1 - cos(pi/32)) ~ 0.0024
      expect(Math.abs(d - expected)).toBeLessThan(0.005);
      if (Math.abs(expected) > 0.005) expect(Math.sign(d)).toBe(Math.sign(expected));
    }
  });
});

describe('computeDistanceFieldCPU', () => {
  it('produces a cube grid matching the box SDF in GPU texture layout', () => {
    const cube = loadOBJ('cube.obj');
    const df = computeDistanceFieldCPU(cube, { resolution: 8, padding: 0.5 });
    expect(df.data.length).toBe(512);
    expect(df.voxelSize).toBeCloseTo(1.5 / 8, 10);
    for (let z = 0; z < 8; z++) {
      for (let y = 0; y < 8; y++) {
        for (let x = 0; x < 8; x++) {
          const p: Vec3Tuple = [
            df.bounds.min.x + (x + 0.5) * df.voxelSize,
            df.bounds.min.y + (y + 0.5) * df.voxelSize,
            df.bounds.min.z + (z + 0.5) * df.voxelSize,
          ];
          expect(df.data[(z * 8 + y) * 8 + x]).toBeCloseTo(boxSDF(p, 0.5), 5);
        }
      }
    }
  });

  it('handles a mesh containing a degenerate triangle without NaNs', () => {
    const cube = loadOBJ('cube.obj');
    // Append a zero-area triangle lying on an existing cube edge.
    const indices = new Uint32Array(cube.indices.length + 3);
    indices.set(cube.indices);
    indices.set([5, 6, 6], cube.indices.length);
    const mesh: Mesh = {
      vertices: cube.vertices,
      indices,
      triangleCount: cube.triangleCount + 1,
      bounds: computeBounds(cube.vertices),
    };
    const df = computeDistanceFieldCPU(mesh, { resolution: 6, padding: 0.5 });
    for (let i = 0; i < df.data.length; i++) expect(Number.isNaN(df.data[i])).toBe(false);
    const p: Vec3Tuple = [0.6, -0.6, 0.6];
    expect(meshSignedDistance(mesh, p).distance).toBeCloseTo(boxSDF(p, 0.5), 6);
  });
});
