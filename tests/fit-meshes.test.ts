import { describe, it, expect } from 'vitest';
import * as fs from 'fs';
import * as path from 'path';
import { parseOBJ } from '../src/mesh/obj-loader';
import { computeDistanceFieldCPU } from '../src/sdf/cpu-distance-field';
import { evaluateOnGrid, computeLoss } from '../src/rpn';
import { fitMesh, voxelSizeOf } from '../src/fit';

const RES = 24;

function fieldFor(name: string) {
  const mesh = parseOBJ(fs.readFileSync(path.join(__dirname, '..', 'public', 'meshes', name), 'utf-8'));
  return computeDistanceFieldCPU(mesh, { resolution: RES });
}

/*
 * Measured at 24^3 (weighted sample RMS / near-surface RMS / near-surface max, in voxels):
 *   sphere.obj    sphere       0.017 / 0.017 / 0.04
 *   cube.obj      box          0.000 / 0.000 / 0.00
 *   cylinder.obj  cylinder     0.013 / 0.013 / 0.04
 *   torus.obj     torus        0.025 / 0.024 / 0.05
 * The residual is mostly mesh faceting (the meshes are polygonal approximations).
 * Thresholds below leave ~4x headroom.
 */
const cases: [string, string, number][] = [
  ['sphere.obj', 'sphere', 0.1],
  ['cube.obj', 'box', 0.05],
  ['cylinder.obj', 'cylinder', 0.1],
  ['torus.obj', 'torus', 0.1],
];

describe('fitMesh on sample meshes', () => {
  for (const [file, kind, maxRmsVoxels] of cases) {
    it(`${file} -> one ${kind}`, () => {
      const field = fieldFor(file);
      const vs = voxelSizeOf(field);
      const fit = fitMesh(field);
      expect(fit.primitiveCount).toBe(1);
      expect(fit.history[0].kind.startsWith(kind)).toBe(true);
      expect(Math.sqrt(fit.loss) / vs).toBeLessThan(maxRmsVoxels);
      expect(Math.sqrt(fit.fieldLoss.nearSurfaceMse) / vs).toBeLessThan(maxRmsVoxels);
      expect(fit.fieldLoss.nearSurfaceMaxError / vs).toBeLessThan(0.25);
      // The encoded RPN program reproduces the reported field loss.
      const grid = evaluateOnGrid(fit.encoded, field.bounds, field.resolution);
      expect(computeLoss(field.data, grid, 2 * vs).nearSurfaceMse).toBeCloseTo(fit.fieldLoss.nearSurfaceMse, 8);
    });
  }

  it('cylinder.obj from spheres and boxes only needs several primitives', () => {
    // Measured: sphere + box + box, weighted RMS 0.56 voxels, near-surface max 2.5 voxels.
    const field = fieldFor('cylinder.obj');
    const vs = voxelSizeOf(field);
    const fit = fitMesh(field, { primitives: ['sphere', 'box'], maxPrimitives: 4 });
    expect(fit.primitiveCount).toBeGreaterThanOrEqual(2);
    expect(Math.sqrt(fit.loss) / vs).toBeLessThan(0.8);
    expect(fit.encoded.maxValueDepth).toBeLessThanOrEqual(2);
    // each accepted step improved the loss
    for (let i = 1; i < fit.history.length; i++) expect(fit.history[i].loss).toBeLessThan(fit.history[i - 1].loss);
  });
});
