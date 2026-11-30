/**
 * Thin-part diagnostic (RESEARCH.md 2026-11-29 "adaptive thickness floor"): for each leaf of a saved fit
 * (fit-smooth-look.ts JSON), print its primitiveThickness (voxels), the reference openness around it
 * (primitiveOpenness, the thinPartOpenness test), and the fraction of its voxels outside the reference.
 *   npx vite-node scripts/thin-diag.ts -- --mesh suzanne --res 48 --fit build/adapt/x/a-s1.json [--max 3]
 */
import * as fs from 'node:fs';
import * as path from 'node:path';
import { parseOBJ } from '../src/mesh/obj-loader';
import { computeDistanceFieldCPU } from '../src/sdf/cpu-distance-field';
import { primitiveThickness } from '../src/fit/greedy';
import { makeEvaluator, nodeSphere } from '../src/fit/chain-eval';
import { primitiveOpenness } from '../src/fit/local-thickness';
import { parameterize } from '../src/fit/params';
import { gridPoints, voxelSizeOf } from '../src/fit/samples';
import type { SdfNode } from '../src/rpn/tree';

const arg = (n: string, d: string) => { const i = process.argv.indexOf(`--${n}`); return i >= 0 ? process.argv[i + 1] : d; };
const mesh = parseOBJ(fs.readFileSync(path.resolve(__dirname, `../public/meshes/${arg('mesh', 'suzanne')}.obj`), 'utf-8'));
const field = computeDistanceFieldCPU(mesh, { resolution: Number(arg('res', '48')) });
const vs = voxelSizeOf(field);
const MAX = Number(arg('max', 'Infinity'));
const tree = JSON.parse(fs.readFileSync(arg('fit', ''), 'utf-8')).tree as SdfNode;
const leaves: { n: SdfNode; op: string }[] = [];
const walk = (n: SdfNode, op: string) => {
  if ('a' in n) { walk(n.a, op); walk(n.b, n.type.toLowerCase().includes('subtract') ? 'subtract' : 'union'); }
  else leaves.push({ n, op });
};
walk(tree, 'union');
const grid = gridPoints(field);
for (const { n, op } of leaves) {
  const t = primitiveThickness(n);
  if (t / vs > MAX) continue;
  const sp = nodeSphere(n);
  const { param, raw } = parameterize(n);
  const v = makeEvaluator(param, grid).forward(raw);
  let tot = 0, o5 = 0;
  for (let i = 0; i < v.length; i++) if (v[i] < 0) { tot++; if (field.data[i] > 0.5 * vs) o5++; }
  let k: SdfNode = n;
  while ('child' in k) k = k.child;
  console.log(`${op.padEnd(8)} ${k.type.padEnd(10)} thick ${(t / vs).toFixed(2)} open ${primitiveOpenness(field, n, sp, t).toFixed(2)} centre ${sp?.slice(0, 3).map((x) => x.toFixed(2)).join(',')} voxels ${tot} out>.5 ${(o5 / Math.max(1, tot)).toFixed(2)}`);
}
