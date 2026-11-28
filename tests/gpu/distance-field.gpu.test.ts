import { afterAll, describe, expect, it } from 'vitest';
import { computeDistanceField, readDistanceFieldData, readDistanceFieldNormals } from '../../src/sdf/distance-field';
import { computeDistanceFieldCPU } from '../../src/sdf/cpu-distance-field';
import type { SignMode } from '../../src/sdf/winding-number';
import { getNodeGPU, loadSampleMesh, nodeGpuSkipReason, withValidation } from './node-gpu';

const gpu = await getNodeGPU();
if (!gpu) console.warn(`[gpu tests] skipping distance-field parity: ${nodeGpuSkipReason}`);
afterAll(() => gpu?.device.destroy());

interface Case { mesh: string; res: number; sign: SignMode }
const cases: Case[] = [
  ...['cube', 'sphere', 'torus'].flatMap((mesh) =>
    [16, 32].flatMap((res) => (['pseudonormal', 'winding'] as const).map((sign) => ({ mesh, res, sign })))),
  ...['suzanne', 'teapot'].flatMap((mesh) =>
    (['pseudonormal', 'winding'] as const).map((sign) => ({ mesh, res: 16, sign }))),
  { mesh: 'suzanne', res: 24, sign: 'winding' },
  { mesh: 'teapot', res: 24, sign: 'winding' },
];

describe.skipIf(!gpu)('GPU distance field vs CPU reference', () => {
  it.each(cases)('$mesh $res^3 $sign (+normals)', async ({ mesh: name, res, sign }) => {
    const { device, ctx } = gpu!;
    const mesh = loadSampleMesh(name);
    const cfg = { resolution: res, padding: 0.1, signMode: sign } as const;
    const cpu = computeDistanceFieldCPU(mesh, { ...cfg, withNormals: true }, { accel: 'brute' });
    const { plain, withN, normals, fmts } = await withValidation(device, async () => {
      const a = await computeDistanceField(ctx, mesh, cfg, { accel: 'brute' });
      const b = await computeDistanceField(ctx, mesh, { ...cfg, withNormals: true }, { accel: 'brute' });
      const out = {
        plain: await readDistanceFieldData(ctx, a),
        withN: await readDistanceFieldData(ctx, b),
        normals: await readDistanceFieldNormals(ctx, b),
        fmts: [a.texture.format, b.texture.format],
      };
      a.texture.destroy();
      b.texture.destroy();
      return out;
    });
    expect(fmts).toEqual(['r32float', 'rgba32float']);
    expect(plain.length).toBe(cpu.data.length);

    const vs = cpu.voxelSize;
    let maxErr = 0, signMismatch = 0, layoutDiff = 0, badNormals = 0, unit = 0;
    for (let i = 0; i < cpu.data.length; i++) {
      maxErr = Math.max(maxErr, Math.abs(cpu.data[i] - plain[i]));
      if (Math.sign(cpu.data[i]) !== Math.sign(plain[i]) && Math.abs(cpu.data[i]) > 1e-5 * vs) signMismatch++;
      layoutDiff = Math.max(layoutDiff, Math.abs(plain[i] - withN[i]));
      const c = cpu.normals!, g = normals;
      const dot = c[3 * i] * g[3 * i] + c[3 * i + 1] * g[3 * i + 1] + c[3 * i + 2] * g[3 * i + 2];
      // Voxels equidistant from two features (medial axis) have ambiguous normals,
      // so only a tiny fraction may disagree.
      if (dot < 0.999) badNormals++;
      unit = Math.max(unit, Math.abs(Math.hypot(g[3 * i], g[3 * i + 1], g[3 * i + 2]) - 1));
    }
    expect(maxErr / vs).toBeLessThan(1e-3);
    expect(signMismatch).toBe(0);
    expect(layoutDiff).toBe(0); // r32float vs rgba32float layouts agree exactly
    expect(unit).toBeLessThan(1e-4);
    expect(badNormals / cpu.data.length).toBeLessThan(0.02);
  });
});
