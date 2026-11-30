import { afterAll, describe, expect, it } from 'vitest';
import {
  FieldComparator, SdfEvaluator, computeLoss, encodeRPN, evaluateOnGrid, uploadReferenceTexture,
  sphere, box, cylinder, torus, plane, union, subtract, intersect, smoothUnion, smoothSubtract, translate, rotateAxisAngle, scale,
  roundBox, capsule, ellipsoid, roundCone, roundCylinder, type SdfNode,
} from '../../src/rpn';
import { INSTRUCTION_FLOATS } from '../../src/rpn/opcodes';
import { computeDistanceField, readDistanceFieldData } from '../../src/sdf/distance-field';
import { computeDistanceFieldCPU } from '../../src/sdf/cpu-distance-field';
import { probeRaymarchSdf } from '../../src/viz/raymarch-view';
import { evaluateWithOwner } from '../../src/viz/raymarch-cpu';
import { getNodeGPU, loadSampleMesh, nodeGpuSkipReason, withValidation } from './node-gpu';

const gpu = await getNodeGPU();
if (!gpu) console.warn(`[gpu tests] skipping rpn parity: ${nodeGpuSkipReason}`);
afterAll(() => gpu?.device.destroy());

const rot = rotateAxisAngle;
const S = smoothSubtract;
/** Right-nested chain of n leaves (value stack depth n) mixing every boolean. */
const chain = (n: number): SdfNode => {
  let t: SdfNode = translate(sphere(0.25), (0.1 * n) / 16, 0, 0);
  for (let i = 1; i < n; i++) {
    const leaf = translate(box(0.2 + 0.01 * i, 0.25, 0.3), 0.5 * Math.sin(i), 0.4 * Math.cos(i * 1.3), 0.1 * i - 0.7);
    t = [S(leaf, t, 0.15 + 0.02 * i), smoothUnion(leaf, t, 0.2), subtract(leaf, t), union(leaf, t)][i % 4];
  }
  return t;
};
const smoothChain16 = (): SdfNode => {
  let t: SdfNode = sphere(0.3);
  for (let i = 1; i < 16; i++) t = S(translate(sphere(0.3 + 0.02 * i), 0.1 * i - 0.8, 0.05 * i, 0), t, 0.12);
  return t;
};
const A = () => sphere(0.8), B = () => translate(sphere(0.5), 0.5, 0.2, 0);
const programs: Record<string, SdfNode> = {
  primitives_mix: union(union(sphere(0.5), box(0.3, 0.4, 0.2)), intersect(torus(0.6, 0.2), plane(0, 1, 0, 0.1))),
  smooth_subtract_basic: S(A(), B(), 0.3),
  smooth_subtract_k_tiny: S(A(), B(), 1e-4),
  smooth_subtract_k_zero: S(A(), B(), 0),
  smooth_subtract_k_big: S(box(0.7, 0.7, 0.7), translate(cylinder(0.3, 1), 0.2, 0, 0), 1.5),
  smooth_subtract_in_scale: scale(S(sphere(0.6), translate(box(0.3, 0.3, 0.3), 0.4, 0, 0), 0.25), 1.6),
  smooth_subtract_in_rot: rot(S(box(0.5, 0.4, 0.3), translate(torus(0.4, 0.15), 0.1, 0.1, 0), 0.2), 1, 2, 3, 0.8),
  nested_transforms: translate(scale(rot(S(translate(rot(S(torus(0.6, 0.2), sphere(0.4), 0.2), 0, 1, 1, 0.6), 0.1, 0, 0),
    translate(box(0.2, 0.2, 0.2), 0.3, 0.3, 0), 0.3), 0.3, 1, 0.2, 1.1), 0.7), 0.1, -0.2, 0.15),
  mixed_booleans: smoothUnion(S(union(sphere(0.5), translate(box(0.3, 0.3, 0.3), 0.5, 0, 0)), translate(sphere(0.3), 0.3, 0.3, 0), 0.25),
    subtract(translate(cylinder(0.2, 0.6), -0.5, 0, 0), S(sphere(0.3), plane(0, 1, 0, 0.1), 0.2)), 0.3),
  smooth_subtract_chain: S(S(S(sphere(0.9), translate(sphere(0.4), 0.5, 0, 0), 0.2), translate(sphere(0.4), -0.5, 0.2, 0), 0.3), box(0.2, 0.2, 0.9), 0.1),
  depth_12: chain(12), depth_15: chain(15), depth_16: chain(16),
  depth_16_smooth_subtract: smoothChain16(),
  extra_kinds: smoothUnion(subtract(rot(roundBox(0.5, 0.3, 0.4, 0.12), 1, 2, 0, 0.5), translate(capsule(0.15, 0.6), 0.2, 0, 0)),
    scale(translate(rot(ellipsoid(0.5, 0.25, 0.35), 0, 1, 1, 0.7), 0.4, 0.3, 0), 1.2), 0.2),
  sharp_kinds: smoothUnion(subtract(rot(roundCylinder(0.6, 0.12, 0.08), 1, 2, 0, 0.5), translate(roundCone(0.25, 0.08, 0.5), 0.2, 0, 0)),
    scale(translate(rot(roundCone(0.08, 0.3, 0.2), 0, 1, 1, 0.7), 0.4, 0.3, 0), 1.2), 0.2),
};
const bounds = { min: { x: -1.7, y: -1.5, z: -1.6 }, max: { x: 1.3, y: 1.5, z: 1.4 } };

describe.skipIf(!gpu)('sdf-eval.wgsl vs evaluateOnGrid', () => {
  it.each(Object.keys(programs))('%s', async (name) => {
    const res = 24;
    const enc = encodeRPN(programs[name]);
    const cpu = evaluateOnGrid(enc, bounds, res);
    const g = await withValidation(gpu!.device, () => new SdfEvaluator(gpu!.device).evaluate(enc, bounds, res));
    let max = 0;
    for (let i = 0; i < cpu.length; i++) {
      expect(Number.isFinite(g[i])).toBe(true);
      max = Math.max(max, Math.abs(cpu[i] - g[i]));
    }
    expect(max).toBeLessThan(2e-4);
  });

  it('invalid program (two values left on the stack) yields NaN everywhere; the CPU evaluator throws', async () => {
    const data = encodeRPN(union(sphere(0.5), sphere(0.4))).data.slice(0, 2 * INSTRUCTION_FLOATS); // drop the UNION
    expect(() => evaluateOnGrid(data, bounds, 4)).toThrow();
    const g = await new SdfEvaluator(gpu!.device).evaluate(data, bounds, 8);
    expect(g.every(Number.isNaN)).toBe(true);
  });
});

describe.skipIf(!gpu)('sdf-compare.wgsl vs computeLoss', () => {
  it('matches CPU loss for a perturbed program against a CPU reference field (r32float)', async () => {
    const res = 24;
    const mesh = loadSampleMesh('torus');
    const ref = computeDistanceFieldCPU(mesh, { resolution: res, padding: 0.1 });
    const enc = encodeRPN(S(union(torus(0.5, 0.2), translate(sphere(0.2), 0.3, 0, 0)), sphere(0.15), 0.1));
    const cpuField = evaluateOnGrid(enc, ref.bounds, res);
    const band = ref.voxelSize * 2;
    const cpu = computeLoss(ref.data, cpuField, band);
    const { device } = gpu!;
    const g = await withValidation(device, async () => {
      const tex = uploadReferenceTexture(device, ref.data, res);
      const ev = new SdfEvaluator(device);
      const buf = ev.evaluateToBuffer(enc, ref.bounds, res);
      const loss = await new FieldComparator(device).compare(tex, buf, res, band);
      buf.destroy();
      tex.destroy();
      return loss;
    });
    expect(g.nearSurfaceCount).toBe(cpu.nearSurfaceCount);
    expect(g.mse).toBeCloseTo(cpu.mse, 5);
    expect(g.maxError).toBeCloseTo(cpu.maxError, 3);
    expect(g.nearSurfaceMse).toBeCloseTo(cpu.nearSurfaceMse, 5);
    expect(g.nearSurfaceMaxError).toBeCloseTo(cpu.nearSurfaceMaxError, 3);
  });

  it('GPU-generated reference (r32float and rgba32float+normals) gives identical losses', async () => {
    const res = 24;
    const { device, ctx } = gpu!;
    const mesh = loadSampleMesh('suzanne');
    const enc = encodeRPN(sphere(0.9));
    await withValidation(device, async () => {
      const a = await computeDistanceField(ctx, mesh, { resolution: res, padding: 0.1, signMode: 'winding' });
      const b = await computeDistanceField(ctx, mesh, { resolution: res, padding: 0.1, signMode: 'winding', withNormals: true });
      const data = await readDistanceFieldData(ctx, a);
      const cpuLoss = computeLoss(data, evaluateOnGrid(enc, a.bounds, res), 2 * a.voxelSize);
      const ev = new SdfEvaluator(device), cmp = new FieldComparator(device);
      const buf = ev.evaluateToBuffer(enc, a.bounds, res);
      const la = await cmp.compare(a.texture, buf, res, 2 * a.voxelSize);
      const lb = await cmp.compare(b.texture, buf, res, 2 * a.voxelSize);
      expect(lb).toEqual(la);
      expect(la.mse).toBeCloseTo(cpuLoss.mse, 5);
      expect(la.nearSurfaceCount).toBe(cpuLoss.nearSurfaceCount);
      buf.destroy(); a.texture.destroy(); b.texture.destroy();
    });
  });
});

describe.skipIf(!gpu)('raymarch.wgsl sdf() parity (probeRaymarchSdf)', () => {
  it.each(['smooth_subtract_basic', 'nested_transforms', 'mixed_booleans', 'depth_16', 'extra_kinds', 'sharp_kinds'])('%s matches sdf-eval and the CPU owner mirror', async (name) => {
    const res = 14;
    const enc = encodeRPN(programs[name]);
    const vs = (bounds.max.x - bounds.min.x) / res;
    const pts = new Float32Array(res ** 3 * 3);
    for (let z = 0, i = 0; z < res; z++) for (let y = 0; y < res; y++) for (let x = 0; x < res; x++, i++) {
      pts[3 * i] = bounds.min.x + (x + 0.5) * vs;
      pts[3 * i + 1] = bounds.min.y + (y + 0.5) * vs;
      pts[3 * i + 2] = bounds.min.z + (z + 0.5) * vs;
    }
    const { device } = gpu!;
    const grid = await withValidation(device, () => new SdfEvaluator(device).evaluate(enc, bounds, res));
    const probe = await withValidation(device, () => probeRaymarchSdf(device, enc, pts));
    let dMax = 0, ownerMismatch = 0;
    for (let i = 0; i < grid.length; i++) {
      dMax = Math.max(dMax, Math.abs(grid[i] - probe[4 * i]));
      const cpu = evaluateWithOwner(enc, [pts[3 * i], pts[3 * i + 1], pts[3 * i + 2]]);
      if (cpu.owner !== probe[4 * i + 1]) ownerMismatch++;
    }
    expect(dMax).toBeLessThan(1e-4);
    // Owners can legitimately differ where two operands tie in f32
    expect(ownerMismatch).toBeLessThanOrEqual(Math.ceil(grid.length * 2e-3));
  });
});
