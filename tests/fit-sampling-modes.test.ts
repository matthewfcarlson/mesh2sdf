import { describe, it, expect } from 'vitest';
import * as fs from 'fs';
import * as path from 'path';
import { parseOBJ } from '../src/mesh/obj-loader';
import { computeDistanceFieldCPU } from '../src/sdf/cpu-distance-field';
import {
  evaluateFitDense, fitMesh, fitMeshFromMesh, hybridSampleSet, makePointSpace, normalizeSampling,
  pointAxisCandidates, pointPeaks, pointRegions, surfaceSampleSet, voxelSizeOf, evaluateNode,
} from '../src/fit';
import * as T from '../src/rpn/tree';

const load = (name: string) => parseOBJ(fs.readFileSync(path.join(__dirname, '..', 'public', 'meshes', `${name}.obj`), 'utf-8'));

describe('sampling option', () => {
  it('normalizeSampling turns a mode string into options', () => {
    expect(normalizeSampling('hybrid')).toEqual({ mode: 'hybrid' });
    expect(normalizeSampling({ seed: 3 })).toEqual({ seed: 3 });
    expect(normalizeSampling(undefined)).toBeUndefined();
  });

  it("'grid' (string or mode) is the default path, bit for bit", () => {
    const field = computeDistanceFieldCPU(load('torus'), { resolution: 16 });
    const a = fitMesh(field, { maxPrimitives: 2 });
    const b = fitMesh(field, { maxPrimitives: 2, sampling: 'grid' });
    const c = fitMesh(field, { maxPrimitives: 2, sampling: { mode: 'grid', seed: 1 } });
    expect(b.loss).toBe(a.loss);
    expect(c.loss).toBe(a.loss);
    expect(b.tree).toEqual(a.tree);
    expect(a.sampling).toBe('grid');
  });

  it('mesh modes need the mesh', () => {
    const field = computeDistanceFieldCPU(load('cube'), { resolution: 12 });
    expect(() => fitMesh(field, { sampling: 'hybrid' })).toThrow(/mesh/);
  });
});

describe('fitMesh on mesh-derived samples', () => {
  it.each([
    ['sphere', 'sphere', 'hybrid'], ['cube', 'box', 'hybrid'], ['torus', 'torus', 'hybrid'], ['cylinder', 'cylinder', 'hybrid'],
    ['sphere', 'sphere', 'surface'], ['cube', 'box', 'surface'],
  ] as const)('%s.obj -> one %s (%s)', (name, kind, mode) => {
    const mesh = load(name);
    const field = computeDistanceFieldCPU(mesh, { resolution: 24 });
    const vs = voxelSizeOf(field);
    const r = fitMesh(field, { mesh, sampling: mode });
    expect(r.sampling).toBe(mode);
    expect(r.primitiveCount).toBe(1);
    expect(r.history[0].kind.startsWith(kind)).toBe(true);
    // the grid-scored error (reported fieldLoss) stays at the faceting level
    expect(Math.sqrt(r.fieldLoss.nearSurfaceMse) / vs).toBeLessThan(0.1);
  });

  it('fitMeshFromMesh: suzanne with a few primitives, hybrid by default', () => {
    const mesh = load('suzanne');
    const r = fitMeshFromMesh(mesh, { maxPrimitives: 4, resolution: 24 });
    expect(r.sampling).toBe('hybrid');
    expect(r.primitiveCount).toBe(4);
    const d = evaluateFitDense(mesh, r.tree, { surfacePoints: 20000, gridResolution: 48, normalPoints: 2000 });
    // measured 0.45 vox32 chamfer (4 primitives)
    expect(d.chamfer / d.vox32).toBeLessThan(0.8);
  });
});

describe('point proposals', () => {
  const mesh = load('sphere');
  const field = computeDistanceFieldCPU(mesh, { resolution: 24 });
  const vs = voxelSizeOf(field), extent = field.bounds.max.x - field.bounds.min.x;
  const set = hybridSampleSet(mesh, field, { voxelSize: vs });
  const space = makePointSpace(set, { vs, band: 2 * vs, extent });
  // sphere.obj: unit sphere at the origin
  const R = Math.max(mesh.bounds.max.x, -mesh.bounds.min.x);

  it('spacing is about the volume-sample spacing', () => {
    expect(space.spacing).toBeGreaterThan(0.5 * vs);
    expect(space.spacing).toBeLessThan(3 * vs);
  });

  it('regions: an empty model proposes the sphere (RANSAC on the exact normals)', () => {
    const props = pointRegions(space, null, 'union');
    const fit = props.find((p) => p.kind === 'sphere:fit');
    expect(fit).toBeDefined();
    const n = fit!.node as { t: number[]; child: { r: number } };
    expect(Math.hypot(...n.t)).toBeLessThan(0.5 * vs);
    expect(Math.abs(n.child.r - R)).toBeLessThan(0.5 * vs);
  });

  it('axis candidates: deepest sample, sphere radius near R', () => {
    const props = pointAxisCandidates(space, null, 'union', ['sphere', 'box', 'cylinder']);
    const s = props.find((p) => p.kind === 'sphere')!.node as { child: { r: number } };
    expect(Math.abs(s.child.r - R)).toBeLessThan(1.5 * vs);
    const b = props.find((p) => p.kind === 'box')!.node as { child: { child: { h: number[] } } };
    expect(Math.abs(b.child.child.h[0] - R)).toBeLessThan(2 * vs);
  });

  it('peaks: a model missing a cap proposes material there; subtract finds excess', () => {
    const model = evaluateNode(T.subtract(T.sphere(R), T.translate(T.box(2, 2, 2), 0, R * 0.4 + 2, 0)), set);
    const u = pointPeaks(space, model, 'union');
    expect(u.length).toBeGreaterThan(0);
    // the seeds lie inside the mesh where the model is too shallow (model - ref > 0)
    const cut = T.subtract(T.sphere(R), T.translate(T.box(2, 2, 2), 0, R * 0.4 + 2, 0));
    for (const p of u.filter((q) => q.kind === 'sphere:peak')) {
      const t = (p.node as { t: number[] }).t;
      expect(Math.hypot(...t)).toBeLessThan(R);
      const m = evaluateNode(cut, { x: Float64Array.of(t[0]), y: Float64Array.of(t[1]), z: Float64Array.of(t[2]) })[0];
      expect(m + (R - Math.hypot(...t))).toBeGreaterThan(0.25 * vs);
    }
    const big = evaluateNode(T.sphere(R * 1.3), set);
    expect(pointPeaks(space, big, 'subtract').length).toBeGreaterThan(0);
    expect(pointRegions(space, big, 'subtract').length).toBeGreaterThan(0);
  });

  it('surface-only sets work too', () => {
    const s2 = surfaceSampleSet(mesh, { bounds: field.bounds, voxelSize: vs });
    const sp2 = makePointSpace(s2, { vs, band: 2 * vs, extent });
    expect(pointRegions(sp2, null, 'union').some((p) => p.kind === 'sphere:fit')).toBe(true);
  });
});

describe('evaluateFitDense', () => {
  const mesh = load('sphere');
  const R = Math.max(mesh.bounds.max.x, -mesh.bounds.min.x);
  it('exact sphere: tiny two-sided error; shifted sphere: error ~ shift', () => {
    const o = { surfacePoints: 20000, gridResolution: 64, normalPoints: 2000 };
    const a = evaluateFitDense(mesh, T.sphere(R), o);
    // sphere.obj faceting: ~0.05 vox32
    expect(a.chamfer / a.vox32).toBeLessThan(0.1);
    expect(a.normalAngleMeanDeg).toBeLessThan(5); // faceting
    const d = 0.1 * R;
    const b = evaluateFitDense(mesh, T.sphere(R + d), o);
    expect(b.meshToModel.mean).toBeCloseTo(d, 2);
    expect(b.modelToMesh.mean).toBeCloseTo(d, 2);
    expect(b.hausdorff).toBeGreaterThan(0.95 * d);
    expect(b.hausdorff).toBeLessThan(1.1 * d);
  });
});
