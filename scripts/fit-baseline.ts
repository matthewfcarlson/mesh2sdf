/**
 * CPU fitMesh regression fingerprint (used to check refactors are exact):
 *
 *   npx vite-node scripts/fit-baseline.ts [-- --far 1]
 *
 * Grid fits default to farWeight GRID_FAR_WEIGHT (0.1) since the far-field
 * study (RESEARCH.md); `--far 1` reproduces the fingerprint of the fits made
 * before that default (the fingerprint lines in RESEARCH.md list both).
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
const fi = process.argv.indexOf('--far');
const far = fi >= 0 ? Number(process.argv[fi + 1]) : undefined;
for (const [name, res, opts0] of cases) {
  const opts: FitOptions = far === undefined ? opts0 : { ...opts0, sampling: { farWeight: far } };
  const mesh = parseOBJ(fs.readFileSync(path.resolve(__dirname, `../public/meshes/${name}.obj`), 'utf-8'));
  const field = computeDistanceFieldCPU(mesh, { resolution: res });
  const t0 = performance.now();
  const r = fitMesh(field, opts);
  console.log(`${name} ${res} ${JSON.stringify(opts)}: loss ${r.loss} prims ${r.primitiveCount} hist ${r.history.map((h) => h.kind).join(',')} ${((performance.now() - t0) / 1000).toFixed(1)}s`);
}
