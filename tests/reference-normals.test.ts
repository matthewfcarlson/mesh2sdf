import { describe, it, expect } from 'vitest';
import * as fs from 'fs';
import * as path from 'path';
import { parseOBJ } from '../src/mesh/obj-loader';
import {
  computeDistanceFieldCPU,
  meshSignedDistance,
  distanceGradient,
  type Vec3Tuple,
} from '../src/sdf/cpu-distance-field';
import { computePseudonormals } from '../src/sdf/pseudonormals';
import { distanceShaderSource } from '../src/sdf/distance-field';
import type { SignMode } from '../src/sdf/winding-number';

const loadOBJ = (f: string) =>
  parseOBJ(fs.readFileSync(path.join(__dirname, '..', 'public', 'meshes', f), 'utf-8'));
const norm = (v: Vec3Tuple): Vec3Tuple => {
  const l = Math.hypot(...v);
  return [v[0] / l, v[1] / l, v[2] / l];
};
const expectVec = (a: Vec3Tuple, b: Vec3Tuple, digits = 9) => {
  for (let k = 0; k < 3; k++) expect(a[k]).toBeCloseTo(b[k], digits);
};

const cube = loadOBJ('cube.obj'); // [-0.5, 0.5]^3
const cubeNormals = computePseudonormals(cube);
const modes: SignMode[] = ['pseudonormal', 'winding'];

describe('meshSignedDistance normal (cube)', () => {
  for (const signMode of modes) {
    const n = (p: Vec3Tuple) => meshSignedDistance(cube, p, cubeNormals, { signMode }).normal;
    it(`faces, edges and corners (${signMode})`, () => {
      // outside a face / inside near a face: the face normal
      expectVec(n([0.8, 0.1, -0.2]), [1, 0, 0]);
      expectVec(n([0.3, 0.1, -0.1]), [1, 0, 0]);
      expectVec(n([0.1, -0.2, -0.9]), [0, 0, -1]);
      // outside near an edge: radial from the edge (not the blended edge pseudonormal)
      expectVec(n([0.6, 0.7, 0]), norm([0.1, 0.2, 0]));
      expectVec(n([-0.51, 0.2, 0.9]), norm([-0.01, 0, 0.4]));
      // outside near a corner: radial from the corner
      expectVec(n([0.6, 0.6, 0.7]), norm([0.1, 0.1, 0.2]));
      expectVec(n([-0.5001, -0.6, 0.5002]), norm([-0.0001, -0.1, 0.0002]));
      // inside near an edge / corner: the nearest face's normal (sharp, not blended)
      expectVec(n([0.45, 0.4, 0]), [1, 0, 0]);
      expectVec(n([0.4, 0.45, -0.42]), [0, 1, 0]);
    });
    it(`falls back to the feature pseudonormal on the surface (${signMode})`, () => {
      const r = (p: Vec3Tuple) => meshSignedDistance(cube, p, cubeNormals, { signMode, surfaceEps: 1e-9 }).normal;
      expectVec(r([0.5, 0.1, 0.2]), [1, 0, 0]);
      expectVec(r([0.5, 0.5, 0]), norm([1, 1, 0]), 6);
      expectVec(r([0.5, 0.5, 0.5]), norm([1, 1, 1]), 6);
    });
  }

  it('distanceGradient uses the fallback only within surfaceEps', () => {
    const fb = (): Vec3Tuple => [0, 2, 0];
    expectVec(distanceGradient([1, 0, 0], [0, 0, 0], -1, 1, 0.5, fb), [-1, 0, 0]);
    expectVec(distanceGradient([0.1, 0, 0], [0, 0, 0], 1, 0.1, 0.5, fb), [0, 1, 0]);
  });
});

describe('computeDistanceFieldCPU withNormals', () => {
  it('omits normals by default', () => {
    expect(computeDistanceFieldCPU(cube, { resolution: 4 }).normals).toBeUndefined();
  });

  for (const signMode of modes) {
    it(`cube: exact box gradient outside, nearest-face normal inside (${signMode})`, () => {
      const res = 14;
      const f = computeDistanceFieldCPU(cube, { resolution: res, signMode, withNormals: true });
      expect(f.normals!.length).toBe(res ** 3 * 3);
      let outside = 0, inside = 0;
      for (let z = 0; z < res; z++)
        for (let y = 0; y < res; y++)
          for (let x = 0; x < res; x++) {
            const i = (z * res + y) * res + x;
            const p: Vec3Tuple = [x, y, z].map((c, k) => [f.bounds.min.x, f.bounds.min.y, f.bounds.min.z][k] + (c + 0.5) * f.voxelSize) as Vec3Tuple;
            const nv: Vec3Tuple = [f.normals![i * 3], f.normals![i * 3 + 1], f.normals![i * 3 + 2]];
            expect(Math.hypot(...nv)).toBeCloseTo(1, 5);
            const q = p.map((c) => Math.abs(c) - 0.5) as Vec3Tuple;
            if (f.data[i] > 0) {
              // analytic box SDF gradient: sign(p) * max(q, 0) / |max(q, 0)|
              const m = q.map((c) => Math.max(c, 0)) as Vec3Tuple;
              const l = Math.hypot(...m);
              expectVec(nv, m.map((c, k) => (Math.sign(p[k]) * c) / l) as Vec3Tuple, 5);
              outside++;
            } else {
              // one of the (possibly tied) nearest faces
              const qmax = Math.max(...q);
              const k = nv.findIndex((c) => Math.abs(c) > 0.99);
              expect(k).toBeGreaterThanOrEqual(0);
              expect(q[k]).toBeCloseTo(qmax, 5);
              expect(Math.sign(nv[k])).toBe(Math.sign(p[k]));
              inside++;
            }
          }
      expect(outside).toBeGreaterThan(0);
      expect(inside).toBeGreaterThan(0);
    });
  }

  it('sphere: radial normals', () => {
    const mesh = loadOBJ('sphere.obj'); // radius 0.5, faceted
    const res = 12;
    for (const signMode of modes) {
      const f = computeDistanceFieldCPU(mesh, { resolution: res, signMode, withNormals: true });
      let worst = 1;
      for (let i = 0; i < res ** 3; i++) {
        const x = i % res, y = Math.floor(i / res) % res, z = Math.floor(i / res ** 2);
        const p: Vec3Tuple = [
          f.bounds.min.x + (x + 0.5) * f.voxelSize,
          f.bounds.min.y + (y + 0.5) * f.voxelSize,
          f.bounds.min.z + (z + 0.5) * f.voxelSize,
        ];
        // skip the interior where the faceting dominates the direction
        if (Math.hypot(...p) < 0.3) continue;
        const c = (f.normals![i * 3] * p[0] + f.normals![i * 3 + 1] * p[1] + f.normals![i * 3 + 2] * p[2]) / Math.hypot(...p);
        worst = Math.min(worst, c);
      }
      expect(worst).toBeGreaterThan(Math.cos((15 * Math.PI) / 180));
    }
  });

  it('distances are unchanged by withNormals', () => {
    const a = computeDistanceFieldCPU(cube, { resolution: 8 });
    const b = computeDistanceFieldCPU(cube, { resolution: 8, withNormals: true });
    expect(Array.from(b.data)).toEqual(Array.from(a.data));
  });
});

describe('distanceShaderSource', () => {
  it('builds the rgba32float normals variant', () => {
    const base = distanceShaderSource(false);
    expect(base).toContain('texture_storage_3d<r32float, write>');
    expect(base).toContain('const WITH_NORMALS: bool = false;');
    const v = distanceShaderSource(true);
    expect(v).toContain('texture_storage_3d<rgba32float, write>');
    expect(v).toContain('const WITH_NORMALS: bool = true;');
    expect(v).not.toContain('<r32float');
  });
});
