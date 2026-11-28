import { afterAll, describe, expect, it } from 'vitest';
import { computeDistanceField, readDistanceFieldData, readDistanceFieldNormals, type GpuFieldOptions } from '../../src/sdf/distance-field';
import { computeDistanceFieldCPU } from '../../src/sdf/cpu-distance-field';
import { getNodeGPU, loadSampleMesh, nodeGpuSkipReason, withValidation } from './node-gpu';

const gpu = await getNodeGPU();
if (!gpu) console.warn(`[gpu tests] skipping bvh parity: ${nodeGpuSkipReason}`);
afterAll(() => gpu?.device.destroy());

async function run(name: string, res: number, sign: 'pseudonormal' | 'winding', opts: GpuFieldOptions, withNormals = false) {
  const { ctx } = gpu!;
  const df = await computeDistanceField(ctx, loadSampleMesh(name), { resolution: res, padding: 0.1, signMode: sign, withNormals }, opts);
  const d = await readDistanceFieldData(ctx, df);
  const n = withNormals ? await readDistanceFieldNormals(ctx, df) : null;
  df.texture.destroy();
  return { d, n, accel: df.accel, vs: df.voxelSize };
}

describe.skipIf(!gpu)('GPU BVH vs brute force', () => {
  const cases = [
    { mesh: 'suzanne', res: 32, sign: 'pseudonormal' as const },
    { mesh: 'suzanne', res: 32, sign: 'winding' as const },
    { mesh: 'teapot', res: 32, sign: 'pseudonormal' as const },
    { mesh: 'teapot', res: 32, sign: 'winding' as const },
    { mesh: 'bunny', res: 32, sign: 'winding' as const },
  ];
  it.each(cases)('$mesh $res^3 $sign: bvh == brute (distance, sign, normals)', async ({ mesh, res, sign }) => {
    await withValidation(gpu!.device, async () => {
      const brute = await run(mesh, res, sign, { accel: 'brute' }, true);
      const bvh = await run(mesh, res, sign, { accel: 'bvh' }, true);
      expect(brute.accel).toBe('brute');
      expect(bvh.accel).toBe('bvh');
      let maxD = 0, signMismatch = 0, nrmBad = 0;
      for (let i = 0; i < brute.d.length; i++) {
        maxD = Math.max(maxD, Math.abs(Math.abs(brute.d[i]) - Math.abs(bvh.d[i])));
        if (Math.sign(brute.d[i]) !== Math.sign(bvh.d[i])) signMismatch++;
        const a = brute.n!, b = bvh.n!;
        if (a[3 * i] * b[3 * i] + a[3 * i + 1] * b[3 * i + 1] + a[3 * i + 2] * b[3 * i + 2] < 0.999) nrmBad++;
      }
      expect(maxD / brute.vs).toBeLessThan(1e-4);
      // The hierarchical dipole winding is an approximation: allow a handful of near-surface flips
      expect(signMismatch).toBeLessThanOrEqual(sign === 'winding' ? 5 : 0);
      expect(nrmBad).toBeLessThanOrEqual(Math.ceil(brute.d.length * 1e-3));
    });
  });

  it('auto picks the BVH for large meshes and matches the CPU BVH reference (suzanne 24^3 pseudonormal)', async () => {
    const mesh = loadSampleMesh('suzanne');
    const cpu = computeDistanceFieldCPU(mesh, { resolution: 24, padding: 0.1, signMode: 'pseudonormal' }, { accel: 'bvh' });
    const g = await run('suzanne', 24, 'pseudonormal', {});
    expect(g.accel).toBe('bvh');
    let maxD = 0;
    for (let i = 0; i < cpu.data.length; i++) maxD = Math.max(maxD, Math.abs(cpu.data[i] - g.d[i]));
    expect(maxD / cpu.voxelSize).toBeLessThan(1e-3);
  });

  it('exactWinding BVH matches brute winding signs (teapot 32^3)', async () => {
    const brute = await run('teapot', 32, 'winding', { accel: 'brute' });
    const exact = await run('teapot', 32, 'winding', { accel: 'bvh', exactWinding: true });
    let flips = 0;
    for (let i = 0; i < brute.d.length; i++) if (Math.sign(brute.d[i]) !== Math.sign(exact.d[i])) flips++;
    expect(flips).toBe(0);
  });
});
