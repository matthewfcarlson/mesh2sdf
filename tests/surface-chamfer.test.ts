import { describe, expect, it } from 'vitest';
import * as fs from 'node:fs';
import * as path from 'node:path';
import { parseOBJ } from '../src/mesh/obj-loader';
import { surfaceChamfer } from '../src/fit/surface-chamfer';
import { sphere, translate } from '../src/rpn';

describe('surfaceChamfer', () => {
  it('is small for a matching sphere mesh and grows when the model is shifted', () => {
    const mesh = parseOBJ(fs.readFileSync(path.resolve(__dirname, '../public/meshes/sphere.obj'), 'utf-8'));
    const r = (mesh.bounds.max.x - mesh.bounds.min.x) / 2;
    const vox = 0.05;
    const good = surfaceChamfer(mesh, sphere(r), vox);
    const off = surfaceChamfer(mesh, translate(sphere(r), 0.2 * r, 0, 0), vox);
    expect(good.chamfer).toBeLessThan(0.05 * r);
    expect(off.chamfer).toBeGreaterThan(good.chamfer + 0.03 * r);
    expect(off.chamferVox).toBeCloseTo(off.chamfer / vox, 9);
  });
});
