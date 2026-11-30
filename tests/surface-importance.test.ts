import { describe, it, expect } from 'vitest';
import * as fs from 'fs';
import * as path from 'path';
import { parseOBJ } from '../src/mesh/obj-loader';
import { computeBounds, type Mesh } from '../src/mesh/types';
import { computeDistanceFieldCPU } from '../src/sdf/cpu-distance-field';
import {
  hybridSampleSet, surfaceSampleSet, triangleAreas, triangleCurvature, triangleDensity, triangleResidual, FEATURE_CELL,
} from '../src/fit/surface-samples';
import { fitMesh, evaluateNode, voxelSizeOf } from '../src/fit';
import * as T from '../src/rpn/tree';

const load = (f: string) => parseOBJ(fs.readFileSync(path.join(__dirname, '..', 'public', 'meshes', f), 'utf-8'));

/** Axis-aligned cube [-1, 1]^3, each face an n x n grid of quads (two triangles each), outward winding. */
function subdividedBox(n: number): Mesh {
  const v: number[] = [], ix: number[] = [];
  for (let axis = 0; axis < 3; axis++) for (const s of [-1, 1]) {
    const u = (axis + 1) % 3, w = (axis + 2) % 3;
    const base = v.length / 3;
    for (let j = 0; j <= n; j++) for (let i = 0; i <= n; i++) {
      const p = [0, 0, 0];
      p[axis] = s; p[u] = -1 + (2 * i) / n; p[w] = -1 + (2 * j) / n;
      v.push(...p);
    }
    for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
      const a = base + j * (n + 1) + i, b = a + 1, c = a + n + 1, d = c + 1;
      // (u, w, axis) is right-handed, so u x w = +axis: CCW in (u, w) faces +axis
      if (s > 0) ix.push(a, b, d, a, d, c);
      else ix.push(a, d, b, a, c, d);
    }
  }
  const vertices = Float32Array.from(v);
  return { vertices, indices: Uint32Array.from(ix), triangleCount: ix.length / 3, bounds: computeBounds(vertices) };
}

/** Weighted sum of a smooth integrand over the shell samples. */
const shellIntegral = (s: ReturnType<typeof surfaceSampleSet>, f: (x: number, y: number, z: number) => number) => {
  let e = 0;
  for (let i = 0; i < s.x.length; i++) e += s.weight[i] * f(s.x[i], s.y[i], s.z[i]);
  return e;
};

describe('importance-sampled shells', () => {
  it('default options are the area-uniform set, bit for bit', () => {
    const m = load('torus.obj');
    const a = hybridSampleSet(m, undefined, { seed: 3, surfaceCount: 900, volumeCount: 343 });
    const b = hybridSampleSet(m, undefined, { seed: 3, surfaceCount: 900, volumeCount: 343, areaWeight: 1, curvatureWeight: 0, residualWeight: 0 });
    const c = hybridSampleSet(m, undefined, { seed: 3, surfaceCount: 900, volumeCount: 343, residualWeight: 1 }); // no residual given: off
    expect(Array.from(b.x)).toEqual(Array.from(a.x));
    expect(Array.from(b.weight)).toEqual(Array.from(a.weight));
    expect(Array.from(c.weight)).toEqual(Array.from(a.weight));
  });

  it('weights stay unbiased: weighted sums match the area-only estimator on a smooth mesh', () => {
    const m = load('torus.obj');
    const fn = (x: number, y: number, z: number) => 1 + 0.5 * Math.sin(2 * x) * Math.cos(y) + 0.3 * z * z;
    const T0 = m.triangleCount;
    // a deliberately lopsided residual feature: 20x on one half
    const cenX = (t: number) => (m.vertices[m.indices[t * 3] * 3] + m.vertices[m.indices[t * 3 + 1] * 3] + m.vertices[m.indices[t * 3 + 2] * 3]) / 3;
    const residual = Float64Array.from({ length: T0 }, (_, t) => (cenX(t) > 0 ? 20 : 1));
    const variants = [
      {}, { curvatureWeight: 2 }, { residualWeight: 1, residual }, { areaWeight: 0.2, curvatureWeight: 1, residualWeight: 1, residual },
    ];
    const means = variants.map((o) => {
      let e1 = 0, ef = 0;
      const seeds = [1, 2, 3, 4];
      for (const seed of seeds) {
        const s = surfaceSampleSet(m, { seed, surfaceCount: 12000, ...o });
        e1 += shellIntegral(s, () => 1) / seeds.length;
        ef += shellIntegral(s, fn) / seeds.length;
      }
      return { e1, ef };
    });
    for (const v of means.slice(1)) {
      expect(Math.abs(v.e1 / means[0].e1 - 1)).toBeLessThan(0.02);
      expect(Math.abs(v.ef / means[0].ef - 1)).toBeLessThan(0.02);
    }
  });

  it('hybrid totals with curvature sampling still match the grid weighting', () => {
    const m = load('torus.obj');
    const field = computeDistanceFieldCPU(m, { resolution: 32, padding: 0.1 });
    const a = hybridSampleSet(m, field, { seed: 7, surfaceCount: 12000, volumeCount: 8000 });
    const b = hybridSampleSet(m, field, { seed: 7, surfaceCount: 12000, volumeCount: 8000, curvatureWeight: 2 });
    const tot = (s: typeof a) => s.weight.reduce((p, q) => p + q, 0);
    expect(Math.abs(tot(b) / tot(a) - 1)).toBeLessThan(0.02);
  });

  it('curvature density: uniform on a sphere, concentrated at the edges of a box', () => {
    // sphere: kappa ~ (|k1| + |k2|) / 2 = 1 / R and nearly constant
    const sp = load('sphere.obj');
    const R = sp.bounds.max.x;
    const L = (2.4 * R * Math.sqrt(3)) / 32;
    const k = triangleCurvature(sp, FEATURE_CELL * L);
    const area = triangleAreas(sp);
    let mean = 0, A = 0;
    for (let t = 0; t < k.length; t++) { mean += area[t] * k[t]; A += area[t]; }
    mean /= A;
    expect(mean * R).toBeGreaterThan(0.8);
    expect(mean * R).toBeLessThan(1.2);
    const dens = triangleDensity(area, { curvatureWeight: 1, curvature: k })!;
    // (curvatureWeight 1 on top of areaWeight 1: 2 everywhere; the hash-cell quantisation adds ~15 % rms)
    let dev = 0;
    for (let t = 0; t < k.length; t++) dev += (area[t] * (dens[t] / 2 - 1) ** 2) / A;
    expect(Math.sqrt(dev)).toBeLessThan(0.2);

    // box (8 x 8 quads per face): samples per area near the 12 edges vs the face centres
    const box = subdividedBox(8);
    const near = (x: number, y: number, z: number) => [x, y, z].filter((c) => Math.abs(c) > 0.85).length >= 2;
    const centre = (x: number, y: number, z: number) => [x, y, z].filter((c) => Math.abs(c) < 0.5).length >= 2;
    const ratio = (o: object) => {
      const s = surfaceSampleSet(box, { seed: 2, surfaceCount: 20000, offsets: [-0.25, 0.25], ...o });
      let a = 0, c = 0;
      for (let i = 0; i < s.x.length; i++) {
        // project to the surface along the sample's normal direction is not needed: offsets are small
        if (near(s.x[i], s.y[i], s.z[i])) a++;
        else if (centre(s.x[i], s.y[i], s.z[i])) c++;
      }
      // areas: edge strips (width 0.15 on both faces of 12 edges, less corners) vs 6 centre squares of side 1
      return (a / (12 * 2 * 0.15 * 1.7)) / (c / 6);
    };
    const flat = ratio({}), curved = ratio({ curvatureWeight: 2 });
    expect(flat).toBeGreaterThan(0.6);
    expect(flat).toBeLessThan(1.4);
    expect(curved).toBeGreaterThan(3 * flat);
  });

  it('residual feature follows |model - ref| and steers the density', () => {
    const m = load('sphere.obj');
    const s = hybridSampleSet(m, undefined, { seed: 1, surfaceCount: 4000, volumeCount: 343 });
    // a sphere shifted along +x: the error is largest at the +-x caps, smallest around the x = 0 belt
    const R = m.bounds.max.x;
    const tree = T.translate(T.sphere(R), 0.3 * R, 0, 0);
    const L = s.info.lengthScale;
    const r = triangleResidual(m, s, evaluateNode(tree, s), FEATURE_CELL * L);
    const cx = (t: number) => (m.vertices[m.indices[t * 3] * 3] + m.vertices[m.indices[t * 3 + 1] * 3] + m.vertices[m.indices[t * 3 + 2] * 3]) / 3;
    let cap = 0, capN = 0, belt = 0, beltN = 0;
    for (let t = 0; t < r.length; t++) {
      if (Math.abs(cx(t)) > 0.8 * R) { cap += r[t]; capN++; } else if (Math.abs(cx(t)) < 0.2 * R) { belt += r[t]; beltN++; }
    }
    expect(cap / capN).toBeGreaterThan(2 * (belt / beltN));
    const w = hybridSampleSet(m, undefined, { seed: 1, surfaceCount: 4000, volumeCount: 343, residualWeight: 2, residual: r });
    const frac = (set: typeof s) => {
      let n = 0, c = 0;
      for (let i = 0; i < set.x.length; i++) if (set.kind[i] === 0) { n++; if (Math.abs(set.x[i]) > 0.8 * R) c++; }
      return c / n;
    };
    expect(frac(w)).toBeGreaterThan(1.3 * frac(s));
  });

  it('importanceBias 1 restores area-uniform weights per point', () => {
    const m = load('torus.obj');
    const a = surfaceSampleSet(m, { seed: 1, surfaceCount: 6000 });
    const b = surfaceSampleSet(m, { seed: 1, surfaceCount: 6000, curvatureWeight: 2, importanceBias: 1 });
    const ratio = (s: typeof a) => s.weight.reduce((p, q) => p + q, 0) / s.x.length;
    // same weight per point as area-only (up to the g(d) factor and clipping): the mean weight agrees
    expect(Math.abs(ratio(b) / ratio(a) - 1)).toBeLessThan(0.05);
  });

  it('fitMesh with curvature + residual sampling redraws and still fits a sphere', () => {
    const mesh = load('sphere.obj');
    const field = computeDistanceFieldCPU(mesh, { resolution: 16 });
    const vs = voxelSizeOf(field);
    const stages: string[] = [];
    const r = fitMesh(field, {
      mesh, maxPrimitives: 3, extendSmooth: 0, targetLoss: 0,
      sampling: { mode: 'hybrid', surfaceCount: 2000, volumeCount: 512, curvatureWeight: 1, residualWeight: 1, residualEvery: 1 },
      onProgress: (p) => { if (p.type === 'stage') stages.push(p.stage); },
    });
    expect(r.primitiveCount).toBeGreaterThanOrEqual(1);
    expect(Math.sqrt(r.fieldLoss.nearSurfaceMse) / vs).toBeLessThan(0.2);
    expect(stages).toContain('resample');
  });
});

describe('importance sampling defaults', () => {
  // RESEARCH.md 2026-11-29 "hybrid sampling as a large-budget default": re-measured at 32 / 64
  // after mirror ties; Chamfer drops but roughness and (teapot 64) components rise, so it stays off.
  it('curvature / residual sampling stays opt-in at every budget', async () => {
    const { resolveCleanDefaults, resolveLargeBudgetDefaults } = await import('../src/fit/greedy');
    for (const n of [8, 16, 24, 32, 48, 64, 128]) {
      for (const sampling of [{ mode: 'hybrid' as const }, 'surface' as const, undefined]) {
        const o = resolveLargeBudgetDefaults(resolveCleanDefaults({ maxPrimitives: n, sampling }));
        const s = typeof o.sampling === 'object' ? o.sampling : {};
        expect(s.curvatureWeight).toBeUndefined();
        expect(s.residualWeight).toBeUndefined();
        expect(s.importanceBias).toBeUndefined();
      }
    }
  });
});
