/**
 * CPU vs GPU refine benchmark on suzanne at 32^3 and 64^3 (Node + Dawn):
 *
 *   npx vite-node scripts/bench-fit-gpu.ts [-- --res 32,64 --k 1,16,32 --iters 100]
 */

import * as fs from 'node:fs';
import * as path from 'node:path';
import { parseOBJ } from '../src/mesh/obj-loader';
import { computeDistanceFieldCPU } from '../src/sdf/cpu-distance-field';
import { runBenchmark, standardCases } from '../src/fit-gpu/benchmark';

const arg = (name: string, def: string) => {
  const i = process.argv.indexOf(`--${name}`);
  return i >= 0 ? process.argv[i + 1] : def;
};
const resList = arg('res', '32,64').split(',').map(Number);
const Ks = arg('k', '1,16,32').split(',').map(Number);
const iterations = Number(arg('iters', '100'));
const meshName = arg('mesh', 'suzanne');

const { create, globals } = await import('webgpu');
Object.assign(globalThis, globals);
const gpu = create([]);
const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
if (!adapter) throw new Error('no WebGPU adapter');
const device = await adapter.requestDevice();
const mesh = parseOBJ(fs.readFileSync(path.resolve(__dirname, `../public/meshes/${meshName}.obj`), 'utf-8'));
for (const res of resList) {
  const field = computeDistanceFieldCPU(mesh, { resolution: res, padding: 0.1 });
  console.log(`\n== ${meshName} ${res}^3, ${iterations} Adam iterations ==`);
  await runBenchmark(device, standardCases(field, Ks), { iterations, log: (s) => console.log(s) });
}
device.destroy();
void gpu;
