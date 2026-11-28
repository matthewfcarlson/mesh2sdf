import { describe, it, expect } from 'vitest';
import * as fs from 'fs';
import * as path from 'path';
import { parseOBJ } from '../src/mesh/obj-loader';
import { computeBounds, boundsCenter, type Mesh } from '../src/mesh/types';
import {
  triangleSolidAngle,
  windingNumber,
  resolveSignMode,
} from '../src/sdf/winding-number';
import { computeDistanceFieldCPU, meshSignedDistance } from '../src/sdf/cpu-distance-field';

const MESHES_DIR = path.join(__dirname, '..', 'public', 'meshes');
const loadOBJ = (f: string) => parseOBJ(fs.readFileSync(path.join(MESHES_DIR, f), 'utf-8'));

function makeMesh(verts: number[], idx: number[]): Mesh {
  const vertices = new Float32Array(verts);
  return {
    vertices,
    indices: new Uint32Array(idx),
    triangleCount: idx.length / 3,
    bounds: computeBounds(vertices),
  };
}

// Unit cube [0,1]^3, outward CCW winding.
const CUBE_V = [0,0,0, 1,0,0, 1,1,0, 0,1,0, 0,0,1, 1,0,1, 1,1,1, 0,1,1];
const CUBE_F = [
  0,2,1, 0,3,2, // -z
  4,5,6, 4,6,7, // +z
  0,1,5, 0,5,4, // -y
  3,6,2, 3,7,6, // +y
  0,4,7, 0,7,3, // -x
  1,2,6, 1,6,5, // +x
];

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

describe('triangleSolidAngle', () => {
  it('octant triangle subtends 4π/8 from the origin', () => {
    // Normal (1,1,1) points away from the origin, so the origin is "behind": positive.
    const o = triangleSolidAngle([0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]);
    expect(o).toBeCloseTo(Math.PI / 2, 10);
    expect(triangleSolidAngle([0, 0, 0], [1, 0, 0], [0, 0, 1], [0, 1, 0])).toBeCloseTo(-Math.PI / 2, 10);
  });

  it('is zero in the triangle plane outside the triangle and at a vertex', () => {
    expect(triangleSolidAngle([5, 5, 0], [0, 0, 0], [1, 0, 0], [0, 1, 0])).toBeCloseTo(0, 12);
    expect(triangleSolidAngle([0, 0, 0], [0, 0, 0], [1, 0, 0], [0, 1, 0])).toBeCloseTo(0, 12);
  });

  it('approaches ±2π just behind/in front of the triangle interior', () => {
    const a: [number, number, number] = [-1, -1, 0];
    const b: [number, number, number] = [1, -1, 0];
    const c: [number, number, number] = [0, 1, 0];
    expect(triangleSolidAngle([0, 0, -1e-6], a, b, c)).toBeCloseTo(2 * Math.PI, 4);
    expect(triangleSolidAngle([0, 0, 1e-6], a, b, c)).toBeCloseTo(-2 * Math.PI, 4);
  });
});

describe('windingNumber', () => {
  it('closed cube: 1 inside, 0 outside', () => {
    const cube = makeMesh(CUBE_V, CUBE_F);
    const r = rng(1);
    for (let k = 0; k < 200; k++) {
      const p: [number, number, number] = [0.02 + 0.96 * r(), 0.02 + 0.96 * r(), 0.02 + 0.96 * r()];
      expect(windingNumber(cube, p)).toBeCloseTo(1, 9);
      const q: [number, number, number] = [3 * r() - 1, 3 * r() - 1, 1.05 + r()];
      expect(windingNumber(cube, q)).toBeCloseTo(0, 9);
    }
  });

  it('closed sphere: ~1 inside, ~0 outside', () => {
    const sphere = loadOBJ('sphere.obj'); // radius 0.5 at origin
    const r = rng(2);
    for (let k = 0; k < 100; k++) {
      const d = [r() - 0.5, r() - 0.5, r() - 0.5];
      const len = Math.hypot(d[0], d[1], d[2]) || 1;
      const u = d.map((x) => x / len);
      const pin = u.map((x) => x * 0.45 * r()) as [number, number, number];
      const pout = u.map((x) => x * (0.55 + r())) as [number, number, number];
      expect(windingNumber(sphere, pin)).toBeCloseTo(1, 5);
      expect(windingNumber(sphere, pout)).toBeCloseTo(0, 5);
    }
  });

  it('cube with a missing face still separates inside from outside', () => {
    const open = makeMesh(CUBE_V, CUBE_F.slice(6)); // drop the -z face (z = 0 is a hole)
    // Center: the hole subtends 1/6 of the sphere.
    expect(windingNumber(open, [0.5, 0.5, 0.5])).toBeCloseTo(5 / 6, 6);
    const r = rng(3);
    for (let k = 0; k < 200; k++) {
      const pin: [number, number, number] = [0.05 + 0.9 * r(), 0.05 + 0.9 * r(), 0.25 + 0.7 * r()];
      expect(windingNumber(open, pin)).toBeGreaterThan(0.6);
      // Outside: below the hole, beside the cube, or above it.
      const pout: [number, number, number][] = [
        [r(), r(), -0.1 - r()],
        [1.1 + r(), r(), r()],
        [r(), r(), 1.1 + r()],
      ];
      for (const q of pout) expect(windingNumber(open, q)).toBeLessThan(0.5);
    }
  });

  it('missing-face cube: winding signs points that pseudonormals get wrong', () => {
    const open = makeMesh(CUBE_V, CUBE_F.slice(6));
    let wrongPseudo = 0;
    const r = rng(4);
    for (let k = 0; k < 200; k++) {
      // Outside, just below the hole: the nearest feature is the rim, whose
      // one-sided pseudonormal points sideways and gives the wrong sign.
      const p: [number, number, number] = [0.2 + 0.6 * r(), 0.2 + 0.6 * r(), -0.05 - 0.2 * r()];
      expect(meshSignedDistance(open, p, undefined, { signMode: 'winding' }).distance).toBeGreaterThan(0);
      if (meshSignedDistance(open, p).distance < 0) wrongPseudo++;
    }
    // Sanity: the case actually exercises the pseudonormal failure mode.
    expect(wrongPseudo).toBeGreaterThan(0);
  });
});

describe('winding number on non-watertight sample meshes', () => {
  for (const [name, interior] of [
    ['suzanne.obj', [[-2.494, 1.252, 4.104]]],
    ['teapot.obj', [[0.217, 1.575, 0], [0, 1, 0], [0, 2, 0], [1, 1.5, 0]]],
  ] as [string, [number, number, number][]][]) {
    describe(name, () => {
      const mesh = loadOBJ(name);

      it('is classified for winding by auto mode', () => {
        expect(resolveSignMode(mesh)).toBe('winding');
        expect(resolveSignMode(mesh, 'pseudonormal')).toBe('pseudonormal');
      });

      it('interior points have w clearly above 0.5', () => {
        for (const p of interior) expect(windingNumber(mesh, p)).toBeGreaterThan(0.9);
        const c = boundsCenter(mesh.bounds);
        expect(windingNumber(mesh, c)).toBeGreaterThan(0.9);
      });

      it('points outside the bounds have w near 0', () => {
        const b = mesh.bounds;
        const pad = 0.1 * Math.max(b.max.x - b.min.x, b.max.y - b.min.y, b.max.z - b.min.z);
        for (const x of [b.min.x - pad, b.max.x + pad])
          for (const y of [b.min.y - pad, b.max.y + pad])
            for (const z of [b.min.z - pad, b.max.z + pad])
              expect(Math.abs(windingNumber(mesh, [x, y, z]))).toBeLessThan(0.1);
      });

      it('the winding field is nearly binary (few ambiguous voxels)', () => {
        const res = 16;
        const df = computeDistanceFieldCPU(mesh, { resolution: res, signMode: 'winding' });
        expect(df.signMode).toBe('winding');
        let ambiguous = 0;
        let inside = 0;
        for (let z = 0; z < res; z++)
          for (let y = 0; y < res; y++)
            for (let x = 0; x < res; x++) {
              const w = windingNumber(mesh, [
                df.bounds.min.x + (x + 0.5) * df.voxelSize,
                df.bounds.min.y + (y + 0.5) * df.voxelSize,
                df.bounds.min.z + (z + 0.5) * df.voxelSize,
              ]);
              if (w > 0.3 && w < 0.7) ambiguous++;
              const d = df.data[(z * res + y) * res + x];
              expect(d < 0).toBe(w > 0.5);
              if (d < 0) inside++;
            }
        expect(inside).toBeGreaterThan(0);
        expect(ambiguous).toBeLessThan(res ** 3 * 0.002);
      });
    });
  }
});

describe('resolveSignMode / computeDistanceFieldCPU auto', () => {
  it('uses pseudonormal for watertight meshes and winding for open ones', () => {
    expect(resolveSignMode(makeMesh(CUBE_V, CUBE_F))).toBe('pseudonormal');
    expect(resolveSignMode(makeMesh(CUBE_V, CUBE_F.slice(6)))).toBe('winding');
    expect(computeDistanceFieldCPU(loadOBJ('cube.obj'), { resolution: 4 }).signMode).toBe('pseudonormal');
    expect(computeDistanceFieldCPU(makeMesh(CUBE_V, CUBE_F.slice(6)), { resolution: 4 }).signMode).toBe('winding');
  });

  it('both modes agree on a closed mesh', () => {
    const torus = loadOBJ('torus.obj');
    const a = computeDistanceFieldCPU(torus, { resolution: 12, signMode: 'pseudonormal' }).data;
    const b = computeDistanceFieldCPU(torus, { resolution: 12, signMode: 'winding' }).data;
    expect(Array.from(b)).toEqual(Array.from(a));
  });
});
