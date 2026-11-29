import { describe, it, expect } from 'vitest';
import { downsampleFactor, downsampleField } from '../src/fit/downsample';
import { formatProgram, formatProgramTree, listPrimitives } from '../src/fit/describe';
import {
  isWorkerRequest, isWorkerResponse, resolveFitSettings, DEFAULT_FIT_SETTINGS, describeProgressEvent,
} from '../src/fit/worker-protocol';
import { sphere, box, union, subtract, translate } from '../src/rpn/tree';
import { resolveLargeBudgetDefaults, SCALE_AUTO_BUDGET } from '../src/fit/greedy';

describe('downsample', () => {
  it('picks a dividing factor', () => {
    expect(downsampleFactor(32, 32)).toBe(1);
    expect(downsampleFactor(64, 32)).toBe(2);
    expect(downsampleFactor(128, 32)).toBe(4);
    expect(downsampleFactor(96, 32)).toBe(3);
    expect(downsampleFactor(100, 32)).toBe(4);
  });
  it('averages blocks and keeps layout', () => {
    const res = 4;
    const data = new Float32Array(res ** 3).map((_, i) => i % res); // x index
    const out = downsampleField(data, res, 2);
    expect(out.resolution).toBe(2);
    expect(Array.from(out.data)).toEqual(new Array(8).fill(0).map((_, i) => (i % 2 === 0 ? 0.5 : 2.5)));
  });
  it('rejects non-dividing factors', () => {
    expect(() => downsampleField(new Float32Array(27), 3, 2)).toThrow();
  });
});

describe('describe', () => {
  const tree = subtract(union(sphere(0.5), translate(box(1, 2, 3), 0.1, 0, 0)), sphere(0.25));
  it('formats a single-line expression', () => {
    expect(formatProgram(tree)).toBe(
      'SUBTRACT(UNION(sphere r=0.5, translate(0.1, 0, 0, box h=(1, 2, 3))), sphere r=0.25)'
    );
  });
  it('lists primitives with ops', () => {
    expect(listPrimitives(tree)).toEqual([
      'sphere r=0.5',
      'union box h=(1, 2, 3) at (0.1, 0, 0)',
      'subtract sphere r=0.25',
    ]);
  });
  it('formats an indented tree', () => {
    expect(formatProgramTree(union(sphere(1), sphere(2)))).toBe('UNION\n  sphere r=1\n  sphere r=2');
  });
});

describe('worker protocol', () => {
  it('resolves and clamps settings', () => {
    expect(resolveFitSettings()).toMatchObject(DEFAULT_FIT_SETTINGS);
    expect(resolveFitSettings({ maxPrimitives: 1000, maxFitResolution: 1, targetVoxels: NaN })).toMatchObject({
      maxPrimitives: 256, maxFitResolution: 8, targetVoxels: 0.1,
    });
    expect(resolveFitSettings({ maxPrimitives: 24 }).maxPrimitives).toBe(24);
    expect(resolveFitSettings({ symmetry: 'none' }).symmetry).toBe('none');
    expect(resolveFitSettings({ sampling: 'hybrid' }).sampling).toBe('hybrid');
    expect(resolveFitSettings({ sampling: 'bogus' as never }).sampling).toBe(DEFAULT_FIT_SETTINGS.sampling);
    expect(resolveFitSettings({ symmetry: 'w' as never }).symmetry).toBe('auto');
    expect(resolveFitSettings().backend).toBe('cpu');
    expect(resolveFitSettings({ backend: 'gpu' }).backend).toBe('gpu');
    expect(resolveFitSettings({ backend: 'x' as never }).backend).toBe('cpu');
    expect(resolveFitSettings().farFieldWeight).toBeUndefined();
    expect(resolveFitSettings({ farFieldWeight: 0.1 }).farFieldWeight).toBe(0.1);
    expect(resolveFitSettings({ farFieldWeight: 5 }).farFieldWeight).toBe(1);
    expect(resolveFitSettings({ farFieldWeight: 1e-9 }).farFieldWeight).toBe(1e-3);
    expect(resolveFitSettings({ farFieldWeight: 0 }).farFieldWeight).toBeUndefined();
    expect(resolveFitSettings({ farFieldWeight: NaN }).farFieldWeight).toBeUndefined();
  });
  it('describes extension and stage progress', () => {
    const vs = 0.1;
    expect(describeProgressEvent({ type: 'extend', primitives: 6, loss: 0.0004, added: 2, kind: 'union sphere:peak:pair' }, vs))
      .toBe('extend: added union sphere:peak:pair -> 6 primitives, RMS 0.200 vox');
    expect(describeProgressEvent({ type: 'extend', primitives: 6, loss: 0.0004, added: 0, kind: '' }, vs)).toMatch(/no further gain at 6/);
    expect(describeProgressEvent({ type: 'stage', stage: 'polish', message: 'final polish' }, vs)).toBe('final polish');
  });
  it('validates messages', () => {
    const bounds = { min: { x: 0, y: 0, z: 0 }, max: { x: 1, y: 1, z: 1 } };
    expect(isWorkerRequest({ type: 'fit', data: new Float32Array(8), resolution: 2, bounds, settings: {} })).toBe(true);
    expect(isWorkerRequest({ type: 'fit', data: new Float32Array(7), resolution: 2, bounds, settings: {} })).toBe(false);
    expect(isWorkerRequest(null)).toBe(false);
    const mesh = { vertices: new Float32Array(9), indices: Uint32Array.of(0, 1, 2) };
    expect(isWorkerRequest({ type: 'fit', data: new Float32Array(8), resolution: 2, bounds, settings: {}, mesh })).toBe(true);
    expect(isWorkerRequest({ type: 'fit', data: new Float32Array(8), resolution: 2, bounds, settings: {}, mesh: { vertices: [], indices: [] } })).toBe(false);
    expect(isWorkerResponse({ type: 'progress', message: 'x' })).toBe(true);
    expect(isWorkerResponse({ type: 'nope' })).toBe(false);
  });
});

describe('runFitRequest with mesh samples (CPU)', () => {
  it('fits on hybrid samples when the request carries the mesh, falls back to grid without it', async () => {
    const fs = await import('fs');
    const path = await import('path');
    const { parseOBJ } = await import('../src/mesh/obj-loader');
    const { computeDistanceFieldCPU } = await import('../src/sdf/cpu-distance-field');
    const { runFitRequest } = await import('../src/fit-gpu/run-fit-request');
    const m = parseOBJ(fs.readFileSync(path.join(__dirname, '..', 'public', 'meshes', 'cube.obj'), 'utf-8'));
    const f = computeDistanceFieldCPU(m, { resolution: 16 });
    const run = async (withMesh: boolean) => {
      const msgs: { type: string; sampling?: string; message?: string }[] = [];
      await runFitRequest({
        type: 'fit', data: f.data, resolution: 16, bounds: f.bounds, settings: { sampling: 'hybrid', maxPrimitives: 1 },
        mesh: withMesh ? { vertices: m.vertices.slice(), indices: m.indices.slice() } : undefined,
      }, (msg) => msgs.push(msg as never));
      return msgs;
    };
    const a = await run(true);
    expect(a.at(-1)).toMatchObject({ type: 'result', sampling: 'hybrid' });
    const b = await run(false);
    expect(b.at(-1)).toMatchObject({ type: 'result', sampling: 'grid' });
    expect(b.some((x) => x.type === 'progress' && /falls back/.test(x.message ?? ''))).toBe(true);
  });

  it('maps the far-field weight to grid farWeight / hybrid volumeWeight', async () => {
    const fs = await import('fs');
    const path = await import('path');
    const { parseOBJ } = await import('../src/mesh/obj-loader');
    const { computeDistanceFieldCPU } = await import('../src/sdf/cpu-distance-field');
    const { runFitRequest } = await import('../src/fit-gpu/run-fit-request');
    const { GRID_FAR_WEIGHT, HYBRID_VOLUME_WEIGHT } = await import('../src/fit/samples');
    const m = parseOBJ(fs.readFileSync(path.join(__dirname, '..', 'public', 'meshes', 'torus.obj'), 'utf-8'));
    const f = computeDistanceFieldCPU(m, { resolution: 16 });
    const run = async (sampling: 'grid' | 'hybrid', farFieldWeight?: number) => {
      let res: { farFieldWeight?: number; loss?: number } = {};
      await runFitRequest({
        type: 'fit', data: f.data, resolution: 16, bounds: f.bounds, settings: { sampling, farFieldWeight, maxPrimitives: 1 },
        mesh: sampling === 'hybrid' ? { vertices: m.vertices.slice(), indices: m.indices.slice() } : undefined,
      }, (msg) => { if (msg.type === 'result') res = msg; });
      return res;
    };
    expect((await run('grid')).farFieldWeight).toBe(GRID_FAR_WEIGHT);
    expect((await run('hybrid')).farFieldWeight).toBe(HYBRID_VOLUME_WEIGHT);
    expect((await run('hybrid', 0.3)).farFieldWeight).toBe(0.3);
    const g1 = await run('grid', 1), g01 = await run('grid', 0.1);
    expect(g1.farFieldWeight).toBe(1);
    expect(g01.farFieldWeight).toBe(0.1);
    // the weighted loss changes (the far samples count less)
    expect(g01.loss).not.toBe(g1.loss);
  });
});

describe('large-budget smooth-look defaults', () => {
  it('fills unset options above SCALE_AUTO_BUDGET', () => {
    const r = resolveLargeBudgetDefaults({ maxPrimitives: 100 });
    expect(r.primitives).toEqual(['sphere', 'cylinder', 'torus', 'plane', 'roundBox']);
    expect(r.extendSmooth).toBe(1);
    expect(r.smoothUnion).toEqual([1.5, 3]);
    expect(resolveLargeBudgetDefaults({ maxPrimitives: SCALE_AUTO_BUDGET + 1 }).extendSmooth).toBe(1);
  });
  it('keeps each option the caller set', () => {
    const r = resolveLargeBudgetDefaults({ maxPrimitives: 64, primitives: ['sphere', 'box'], extendSmooth: [0, 1], smoothUnion: false });
    expect(r.primitives).toEqual(['sphere', 'box']);
    expect(r.extendSmooth).toEqual([0, 1]);
    expect(r.smoothUnion).toBe(false);
    expect(resolveLargeBudgetDefaults({ maxPrimitives: 64, extendSmooth: 0 }).extendSmooth).toBe(0);
  });
  it('leaves budgets <= 24 and unset budgets untouched', () => {
    for (const o of [{}, { maxPrimitives: 4 }, { maxPrimitives: SCALE_AUTO_BUDGET }]) expect(resolveLargeBudgetDefaults(o)).toBe(o);
  });
  it('the worker settings pass unset kinds through (so the fitter default applies)', () => {
    expect(resolveFitSettings({ maxPrimitives: 100 }).primitives).toBeUndefined();
  });
});
