/**
 * Init-ellipsoid thin diagnostic (RESEARCH.md 2026-11-30 "openness floor on the ellipsoid init"): for each
 * k-means init ellipsoid (ellipsoid-init.ts) print its smallest semi-axis (voxels), the reference openness
 * around it (primitiveOpenness, the thinPartOpenness test) and its centre.
 *   npx vite-node scripts/init-thin-diag.ts -- --mesh suzanne --res 32 --count 18 [--seed 1]
 */
import * as fs from 'node:fs';
import * as path from 'node:path';
import { parseOBJ } from '../src/mesh/obj-loader';
import { computeDistanceFieldCPU } from '../src/sdf/cpu-distance-field';
import { resolveMirror } from '../src/fit/greedy';
import { nodeSphere } from '../src/fit/chain-eval';
import { primitiveOpenness } from '../src/fit/local-thickness';
import { voxelSizeOf } from '../src/fit/samples';
import { ellipsoidNode, initEllipsoids } from '../src/fit/ellipsoid-init';

const arg = (n: string, d: string) => { const i = process.argv.indexOf(`--${n}`); return i >= 0 ? process.argv[i + 1] : d; };
const mesh = parseOBJ(fs.readFileSync(path.resolve(__dirname, `../public/meshes/${arg('mesh', 'suzanne')}.obj`), 'utf-8'));
const field = computeDistanceFieldCPU(mesh, { resolution: Number(arg('res', '32')) });
const vs = voxelSizeOf(field);
const mirror = resolveMirror(field, 'auto');
for (const count of arg('count', '18').split(',').map(Number)) {
  for (const seed of arg('seed', '1').split(',').map(Number)) {
    console.log(`== count ${count} seed ${seed}`);
    const es = initEllipsoids(field, { count, mirror, seed });
    for (const e of es) {
      const n = ellipsoidNode(e);
      const t = Math.min(...e.radii);
      console.log(`${e.pair ? 'pair  ' : 'single'} radii ${e.radii.map((r) => (r / vs).toFixed(2)).join(',')} open ${primitiveOpenness(field, n, nodeSphere(n), t).toFixed(2)} centre ${e.centre.map((x) => x.toFixed(2)).join(',')}`);
    }
  }
}
