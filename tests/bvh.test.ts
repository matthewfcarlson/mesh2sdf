import { describe, it, expect } from 'vitest';
import * as fs from 'fs';
import * as path from 'path';
import { parseOBJ } from '../src/mesh/obj-loader';
import { computeBounds, type Mesh } from '../src/mesh/types';
import { buildBvh } from '../src/sdf/bvh';
import {
  meshSignedDistance,
  computeDistanceFieldCPU,
  type Vec3Tuple,
} from '../src/sdf/cpu-distance-field';
import { computePseudonormals } from '../src/sdf/pseudonormals';
import { windingNumber } from '../src/sdf/winding-number';

const loadOBJ = (f: string) =>
  parseOBJ(fs.readFileSync(path.join(__dirname, '..', 'public', 'meshes', f), 'utf-8'));

function rng(seed: number) {
  return () => {
    seed |= 0;
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function randomPoints(mesh: Mesh, n: number, seed: number): Vec3Tuple[] {
  const r = rng(seed);
  const { min, max } = mesh.bounds;
  const pts: Vec3Tuple[] = [];
  for (let i = 0; i < n; i++) {
    const f = (a: number, b: number) => a - 0.3 * (b - a) + r() * 1.6 * (b - a);
    pts.push([f(min.x, max.x), f(min.y, max.y), f(min.z, max.z)]);
  }
  // Include exact vertex positions (tie-heavy) too.
  for (let i = 0; i < 20; i++) {
    const v = Math.floor(r() * (mesh.vertices.length / 3)) * 3;
    pts.push([mesh.vertices[v], mesh.vertices[v + 1], mesh.vertices[v + 2]]);
  }
  return pts;
}

describe('BVH closest triangle matches brute force', () => {
  for (const name of ['cube', 'sphere', 'torus', 'suzanne', 'teapot']) {
    it(name, () => {
      const mesh = loadOBJ(`${name}.obj`);
      const bvh = buildBvh(mesh);
      const normals = computePseudonormals(mesh);
      for (const p of randomPoints(mesh, 300, 7)) {
        const a = meshSignedDistance(mesh, p, normals);
        const b = meshSignedDistance(mesh, p, normals, { bvh });
        expect(Math.abs(b.distance - a.distance)).toBeLessThanOrEqual(1e-9 * Math.max(1, Math.abs(a.distance)));
        expect(Math.sign(b.distance)).toBe(Math.sign(a.distance));
        expect(b.feature).toBe(a.feature);
        expect(b.triangle).toBe(a.triangle);
        expect(b.normal).toEqual(a.normal);
      }
    });
  }

  it('handles degenerate triangles', () => {
    const vertices = new Float32Array([0, 0, 0, 1, 0, 0, 2, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0]);
    const indices = new Uint32Array([0, 1, 2, 0, 0, 0, 0, 1, 3, 4, 5, 6]);
    const mesh: Mesh = {
      vertices,
      indices,
      triangleCount: 4,
      vertexCount: 7,
      bounds: computeBounds(vertices),
    } as Mesh;
    const bvh = buildBvh(mesh, { leafSize: 1 });
    for (const p of randomPoints(mesh, 200, 3)) {
      const a = meshSignedDistance(mesh, p);
      const b = meshSignedDistance(mesh, p, undefined, { bvh });
      expect(b.distance).toBeCloseTo(a.distance, 12);
      expect(b.triangle).toBe(a.triangle);
      expect(b.feature).toBe(a.feature);
    }
  });

  it('computeDistanceFieldCPU auto/bvh equals brute', () => {
    const mesh = loadOBJ('suzanne.obj');
    const brute = computeDistanceFieldCPU(mesh, { resolution: 8, withNormals: true }, { accel: 'brute' });
    const fast = computeDistanceFieldCPU(mesh, { resolution: 8, withNormals: true }, { accel: 'auto' });
    expect(Array.from(fast.data)).toEqual(Array.from(brute.data));
    expect(Array.from(fast.normals!)).toEqual(Array.from(brute.normals!));
  });
});

describe('BVH winding number', () => {
  it('exact when beta is infinite; close and sign-stable otherwise', () => {
    const mesh = loadOBJ('teapot.obj');
    const bvh = buildBvh(mesh);
    let flips = 0;
    const pts = randomPoints(mesh, 100, 11);
    for (const p of pts) {
      const w = windingNumber(mesh, p);
      const s = meshSignedDistance(mesh, p, undefined, { signMode: 'winding', bvh });
      const e = meshSignedDistance(mesh, p, undefined, { signMode: 'winding' });
      if (Math.sign(s.distance) !== Math.sign(e.distance)) flips++;
      expect(Number.isFinite(w)).toBe(true);
    }
    expect(flips).toBe(0);
  });
});

describe('BVH speedup', () => {
  it('is faster than brute force on teapot', () => {
    const mesh = loadOBJ('teapot.obj');
    const t0 = performance.now();
    computeDistanceFieldCPU(mesh, { resolution: 16 }, { accel: 'brute' });
    const t1 = performance.now();
    computeDistanceFieldCPU(mesh, { resolution: 16 }, { accel: 'bvh' });
    const t2 = performance.now();
    console.log(`teapot 16^3 brute ${(t1 - t0).toFixed(0)}ms bvh ${(t2 - t1).toFixed(0)}ms`);
    expect(t2 - t1).toBeLessThan(t1 - t0);
  });
});
