import { describe, it, expect } from 'vitest';
import * as fs from 'fs';
import * as path from 'path';
import { parseOBJ } from '../src/mesh/obj-loader';
import type { Mesh } from '../src/mesh/types';
import { computeBounds } from '../src/mesh/types';
import { computeDistanceFieldCPU, meshSignedDistance, type Vec3Tuple } from '../src/sdf/cpu-distance-field';
import { windingNumber } from '../src/sdf/winding-number';
import { computePseudonormals } from '../src/sdf/pseudonormals';
import {
  surfaceSampleSet, hybridSampleSet, residualClusters, triangleAreas, offsetSlabs,
} from '../src/fit/surface-samples';
import { selectSamples, type SampleSet } from '../src/fit/samples';

const load = (f: string) =>
  parseOBJ(fs.readFileSync(path.join(__dirname, '..', 'public', 'meshes', f), 'utf-8'));

/** Closed cube with the +z face removed. */
function openBox(): Mesh {
  const full = load('cube.obj');
  // drop triangles whose normal points to +z with centroid at max z
  const v = full.vertices, keep: number[] = [];
  const maxZ = full.bounds.max.z;
  for (let t = 0; t < full.triangleCount; t++) {
    const zs = [0, 1, 2].map((k) => v[full.indices[t * 3 + k] * 3 + 2]);
    if (zs.every((z) => Math.abs(z - maxZ) < 1e-6)) continue;
    keep.push(...[0, 1, 2].map((k) => full.indices[t * 3 + k]));
  }
  return { vertices: v, indices: Uint32Array.from(keep), triangleCount: keep.length / 3, bounds: computeBounds(v) };
}

const opts = { seed: 5, surfaceCount: 600, volumeCount: 343 };

describe('surface samples', () => {
  it('is deterministic by seed and differs across seeds', () => {
    const m = load('torus.obj');
    const a = hybridSampleSet(m, undefined, opts), b = hybridSampleSet(m, undefined, opts);
    expect(Array.from(a.x)).toEqual(Array.from(b.x));
    expect(Array.from(a.weight)).toEqual(Array.from(b.weight));
    const c = hybridSampleSet(m, undefined, { ...opts, seed: 6 });
    expect(Array.from(c.x)).not.toEqual(Array.from(a.x));
  });

  it.each(['cube.obj', 'sphere.obj', 'torus.obj', 'suzanne.obj'])('true distance/sign/normal match brute force: %s', (f) => {
    const m = load(f);
    const s = hybridSampleSet(m, undefined, { ...opts, signMode: 'pseudonormal' });
    const pn = computePseudonormals(m);
    const step = Math.max(1, Math.floor(s.x.length / 150));
    for (let i = 0; i < s.x.length; i += step) {
      const r = meshSignedDistance(m, [s.x[i], s.y[i], s.z[i]] as Vec3Tuple, pn, { signMode: 'pseudonormal', surfaceEps: s.info.voxelSize * 1e-4 });
      expect(s.ref[i]).toBeCloseTo(r.distance, 9);
      expect(Math.hypot(s.nx[i], s.ny[i], s.nz[i])).toBeCloseTo(1, 6);
      expect(s.nx[i] * r.normal[0] + s.ny[i] * r.normal[1] + s.nz[i] * r.normal[2]).toBeGreaterThan(0.999999);
    }
    // the true distance is not |offset|: shells see both signs on a closed mesh
    let neg = 0, pos = 0;
    for (let i = 0; i < s.x.length; i++) if (s.kind[i] === 0) (s.ref[i] < 0 ? neg++ : pos++);
    expect(neg).toBeGreaterThan(0);
    expect(pos).toBeGreaterThan(0);
  });

  it('winding sign is correct on open meshes and winding-mode suzanne/teapot', () => {
    for (const m of [openBox(), load('suzanne.obj'), load('teapot.obj')]) {
      const s = hybridSampleSet(m, undefined, { ...opts, signMode: 'winding' });
      expect(s.info.signMode).toBe('winding');
      const step = Math.max(1, Math.floor(s.x.length / 120));
      for (let i = 0; i < s.x.length; i += step) {
        const w = windingNumber(m, [s.x[i], s.y[i], s.z[i]]);
        if (Math.abs(w - 0.5) < 0.05) continue; // hierarchical winding approximation near threshold
        expect(s.ref[i] < 0).toBe(w > 0.5);
      }
    }
    // 'auto' resolves open box to winding
    expect(surfaceSampleSet(openBox(), opts).info.signMode).toBe('winding');
  });

  it('shell points are area-uniform (counts per triangle proportional to area)', () => {
    // offset 0 puts samples on the surface, so the closest triangle is the source triangle
    for (const f of ['sphere.obj', 'torus.obj', 'teapot.obj']) {
      const m = load(f);
      const N = 60000;
      const s = surfaceSampleSet(m, { seed: 3, surfaceCount: N, offsets: [0] });
      const areas = triangleAreas(m);
      const A = areas.reduce((a, b) => a + b, 0);
      const counts = new Float64Array(m.triangleCount);
      for (let i = 0; i < s.x.length; i++) counts[s.triangle[i]]++;
      let chi = 0, dof = 0;
      for (let t = 0; t < m.triangleCount; t++) {
        const e = (N * areas[t]) / A;
        if (e < 5) continue;
        chi += (counts[t] - e) ** 2 / e; dof++;
      }
      // Poisson sampling would give ~1; stratifying along cumulative area gives far less.
      expect(chi / dof).toBeLessThan(1);
      expect(s.info.surfaceArea).toBeCloseTo(A, 9);
    }
  });

  it('weights are unbiased: weighted sums match a dense-grid integral', () => {
    for (const f of ['sphere.obj', 'torus.obj']) {
      const m = load(f);
      const res = 64;
      const field = computeDistanceFieldCPU(m, { resolution: res, padding: 0.1 });
      const h = field.voxelSize, band = 2 * h;
      const c = [0.1 * field.bounds.max.x, 0, 0];
      const sc = 0.3 * (field.bounds.max.x - field.bounds.min.x);
      const fn = (x: number, y: number, z: number) =>
        Math.exp(-((x - c[0]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2) / (sc * sc)) * (1 + 0.5 * Math.sin(3 * x));
      let truth = 0;
      for (let z = 0; z < res; z++) for (let y = 0; y < res; y++) for (let x = 0; x < res; x++) {
        const d = field.data[(z * res + y) * res + x];
        const g = fn(field.bounds.min.x + (x + 0.5) * h, field.bounds.min.y + (y + 0.5) * h, field.bounds.min.z + (z + 0.5) * h) / (1 + Math.abs(d) / band);
        truth += g;
      }
      const s = hybridSampleSet(m, field, { seed: 11, surfaceCount: 20000, volumeCount: 20000, band });
      let est = 0;
      for (let i = 0; i < s.x.length; i++) est += s.weight[i] * fn(s.x[i], s.y[i], s.z[i]);
      expect(Math.abs(est / truth - 1)).toBeLessThan(0.05);
      const s0 = hybridSampleSet(m, field, { seed: 11, surfaceCount: 20000, volumeCount: 20000, band, jitter: 0 });
      let est0 = 0;
      for (let i = 0; i < s0.x.length; i++) est0 += s0.weight[i] * fn(s0.x[i], s0.y[i], s0.z[i]);
      expect(Math.abs(est0 / truth - 1)).toBeLessThan(0.1); // discrete layers: O(slab) bias
      // totals of the same scheme on the voxel grid
      const g = selectSamples(field, { band, stride: 1, maxNear: 1e9 });
      let tot = 0, tot2 = 0;
      for (let i = 0; i < g.x.length; i++) tot += g.weight[i];
      for (let i = 0; i < s.x.length; i++) tot2 += s.weight[i];
      expect(Math.abs(tot2 / tot - 1)).toBeLessThan(0.05);
    }
  });

  it('shell normals agree with the reference field normals', () => {
    const m = load('sphere.obj');
    const field = computeDistanceFieldCPU(m, { resolution: 32, padding: 0.1 }, {});
    const withN = computeDistanceFieldCPU(m, { resolution: 32, padding: 0.1, withNormals: true });
    expect(withN.normals).toBeDefined();
    const s = hybridSampleSet(m, field, { seed: 2, surfaceCount: 800, volumeCount: 216 });
    const { min } = field.bounds, vs = field.voxelSize;
    let bad = 0, checked = 0;
    for (let i = 0; i < s.x.length; i++) {
      if (s.kind[i] !== 0) continue;
      const ix = Math.floor((s.x[i] - min.x) / vs), iy = Math.floor((s.y[i] - min.y) / vs), iz = Math.floor((s.z[i] - min.z) / vs);
      const j = ((iz * 32 + iy) * 32 + ix) * 3;
      const d = s.nx[i] * withN.normals![j] + s.ny[i] * withN.normals![j + 1] + s.nz[i] * withN.normals![j + 2];
      checked++;
      if (d < 0.9) bad++; // voxel centre vs sample position differ by up to a voxel
    }
    expect(bad / checked).toBeLessThan(0.05);
  });

  it('output is consumable as a SampleSet', () => {
    const s: SampleSet = surfaceSampleSet(load('cube.obj'), { surfaceCount: 60 });
    expect(s.index.length).toBe(s.x.length);
    const sl = offsetSlabs([-3, -1, -0.25, 0.25, 1, 3]);
    expect(sl.thickness).toEqual([2, 1.375, 0.625, 0.625, 1.375, 2]);
    expect(sl.thickness.reduce((a, b) => a + b, 0)).toBeCloseTo(8, 12);
    expect(sl.radius).toBe(4);
  });
});

describe('residualClusters', () => {
  it('recovers two separated blobs with axes, extents and normals', () => {
    const rng = (() => { let a = 7; return () => { a = (a * 1664525 + 1013904223) >>> 0; return a / 4294967296; }; })();
    const n = 600;
    const x = new Float64Array(n), y = new Float64Array(n), z = new Float64Array(n), w = new Float64Array(n).fill(1);
    const nx = new Float64Array(n), ny = new Float64Array(n), nz = new Float64Array(n);
    const res = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      if (i < 200) { // flat elongated blob A at (0,0,0): long along x, thin along z
        x[i] = (rng() - 0.5) * 2; y[i] = (rng() - 0.5) * 0.4; z[i] = (rng() - 0.5) * 0.02; nz[i] = 1; res[i] = 1 + rng();
      } else if (i < 400) { // blob B at (5,5,5), isotropic
        x[i] = 5 + (rng() - 0.5) * 0.6; y[i] = 5 + (rng() - 0.5) * 0.6; z[i] = 5 + (rng() - 0.5) * 0.6; nx[i] = 1; res[i] = 0.8 + rng();
      } else { x[i] = rng() * 8 - 1; y[i] = rng() * 8 - 1; z[i] = rng() * 8 - 1; res[i] = 0.01 * rng(); }
    }
    const cl = residualClusters({ x, y, z, weight: w, nx, ny, nz }, res, { cellSize: 0.5, threshold: 0.5 });
    expect(cl.length).toBe(2);
    const [A, B] = cl[0].centroid[0] < 2 ? [cl[0], cl[1]] : [cl[1], cl[0]];
    expect(A.count).toBe(200); expect(B.count).toBe(200);
    expect(A.centroid[0]).toBeCloseTo(0, 1); expect(B.centroid[0]).toBeCloseTo(5, 1);
    expect(Math.abs(A.axes[0][0])).toBeGreaterThan(0.99);
    expect(Math.abs(A.axes[2][2])).toBeGreaterThan(0.99);
    expect(A.extents[0]).toBeGreaterThan(0.85); expect(A.extents[2]).toBeLessThan(0.02);
    expect(A.meanNormal![2]).toBeCloseTo(1, 6);
    expect(B.meanNormal![0]).toBeCloseTo(1, 6);
  });
});

describe.skipIf(!process.env.BENCH)('benchmark (BENCH=1)', () => {
  it.each(['suzanne.obj', 'teapot.obj', 'bunny.obj'])('50k hybrid samples: %s', (f) => {
    const m = load(f);
    const t0 = performance.now();
    const s = hybridSampleSet(m, undefined, { surfaceCount: 40000, volumeCount: 10000 });
    console.log(`${f}: ${m.triangleCount} tris, ${s.x.length} samples (${s.info.shellCount} shell) in ${(performance.now() - t0).toFixed(0)} ms`);
  });
});
