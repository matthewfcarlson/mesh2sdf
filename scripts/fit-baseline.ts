/**
 * CPU fitMesh regression fingerprint (used to check refactors are exact):
 *
 *   npx vite-node scripts/fit-baseline.ts
 */

import * as fs from 'node:fs';
import * as path from 'node:path';
import { parseOBJ } from '../src/mesh/obj-loader';
import { computeDistanceFieldCPU } from '../src/sdf/cpu-distance-field';
import { fitMesh, type FitOptions } from '../src/fit';

const cases: [string, number, FitOptions][] = [
  ['cube', 24, {}],
  ['torus', 24, {}],
  ['suzanne', 24, { maxPrimitives: 4 }],
  ['suzanne', 32, { maxPrimitives: 12 }],
  ['teapot', 24, { maxPrimitives: 6, searchRestarts: 2, polishClamp: [2, 1] }],
];
for (const [name, res, opts] of cases) {
  const mesh = parseOBJ(fs.readFileSync(path.resolve(__dirname, `../public/meshes/${name}.obj`), 'utf-8'));
  const field = computeDistanceFieldCPU(mesh, { resolution: res });
  const t0 = performance.now();
  const r = fitMesh(field, opts);
  console.log(`${name} ${res} ${JSON.stringify(opts)}: loss ${r.loss} prims ${r.primitiveCount} hist ${r.history.map((h) => h.kind).join(',')} ${((performance.now() - t0) / 1000).toFixed(1)}s`);
}
