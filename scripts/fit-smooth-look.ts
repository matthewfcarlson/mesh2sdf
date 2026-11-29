/**
 * Smooth-look experiment: fit suzanne at a large budget with different primitive-kind sets and
 * blend settings, report dense metrics and render stills (Node + Dawn, no browser).
 *
 *   npx vite-node scripts/fit-smooth-look.ts [-- --variants a,b,c,d,e --seeds 1,2 --budget 100 --res 48 --out out/smooth]
 *
 * Variants: a default; b no box + capsule/ellipsoid/roundBox; c sphere/cylinder/torus/plane + roundBox only
 * (boxes only as rounded boxes); d = b + smooth-only extension and wider blends; e = c + the same smooth settings;
 * p / q = defaults with removal moves (FitOptions.prune) on / off.
 * Writes <out>/<variant>-s<seed>-{front,quarter,sheet}.png, <variant>-s<seed>.json, results.json and
 * (for the first seed) <out>/sheet-all.png (rows = variants, half resolution).
 */
import * as fs from 'node:fs';
import * as path from 'node:path';
import * as zlib from 'node:zlib';
import { parseOBJ } from '../src/mesh/obj-loader';
import { computeDistanceFieldCPU } from '../src/sdf/cpu-distance-field';
import { evaluateFitDense, type FitOptions } from '../src/fit';
import { fitMeshGpu, GpuRefiner } from '../src/fit-gpu';
import { buildSteps, encodeSteps } from '../src/rpn';
import { RaymarchView, type RaymarchStyle } from '../src/viz/raymarch-view';

const arg = (name: string, def: string) => {
  const i = process.argv.indexOf(`--${name}`);
  return i >= 0 ? process.argv[i + 1] : def;
};
const MESH = arg('mesh', 'suzanne');
const RES = Number(arg('res', '48'));
const BUDGET = Number(arg('budget', '100'));
const OUT = arg('out', 'out/smooth');
const VARIANTS = arg('variants', 'a,b,c,d,e').split(',');
const SEEDS = arg('seeds', '1,2').split(',').map(Number);
const W = 1024, H = 768;
fs.mkdirSync(OUT, { recursive: true });

const VARIANT_OPTS: Record<string, Partial<FitOptions>> = {
  a: {},
  b: { primitives: ['sphere', 'cylinder', 'torus', 'plane', 'capsule', 'ellipsoid', 'roundBox'] },
  c: { primitives: ['sphere', 'cylinder', 'torus', 'plane', 'roundBox'] },
  d: { primitives: ['sphere', 'cylinder', 'torus', 'plane', 'capsule', 'ellipsoid', 'roundBox'], extendSmooth: 1, smoothUnion: [1.5, 3] },
  e: { primitives: ['sphere', 'cylinder', 'torus', 'plane', 'roundBox'], extendSmooth: 1, smoothUnion: [1.5, 3] },
  f: { extendSmooth: 1, smoothUnion: [1.5, 3] },
  // removal moves on / off (RESEARCH.md 2026-11-29 removal moves)
  p: { prune: true },
  q: { prune: false },
};

function crc32(buf: Uint8Array): number {
  let c = ~0;
  for (let i = 0; i < buf.length; i++) { c ^= buf[i]; for (let k = 0; k < 8; k++) c = (c >>> 1) ^ (0xedb88320 & -(c & 1)); }
  return ~c >>> 0;
}
function writePng(file: string, rgba: Uint8Array, w: number, h: number): void {
  const raw = Buffer.alloc((w * 4 + 1) * h);
  for (let y = 0; y < h; y++) Buffer.from(rgba.buffer, rgba.byteOffset + y * w * 4, w * 4).copy(raw, y * (w * 4 + 1) + 1);
  const chunk = (type: string, data: Buffer) => {
    const len = Buffer.alloc(4); len.writeUInt32BE(data.length);
    const td = Buffer.concat([Buffer.from(type, 'ascii'), data]);
    const crc = Buffer.alloc(4); crc.writeUInt32BE(crc32(td));
    return Buffer.concat([len, td, crc]);
  };
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(w, 0); ihdr.writeUInt32BE(h, 4); ihdr[8] = 8; ihdr[9] = 6;
  fs.writeFileSync(file, Buffer.concat([Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), chunk('IHDR', ihdr), chunk('IDAT', zlib.deflateSync(raw)), chunk('IEND', Buffer.alloc(0))]));
}
const hstack = (a: Uint8Array, b: Uint8Array, w: number, h: number) => {
  const o = new Uint8Array(2 * w * h * 4);
  for (let y = 0; y < h; y++) { o.set(a.subarray(y * w * 4, (y + 1) * w * 4), y * 2 * w * 4); o.set(b.subarray(y * w * 4, (y + 1) * w * 4), y * 2 * w * 4 + w * 4); }
  return o;
};
const half = (a: Uint8Array, w: number, h: number) => {
  const o = new Uint8Array((w / 2) * (h / 2) * 4);
  for (let y = 0; y < h / 2; y++) for (let x = 0; x < w / 2; x++) for (let c = 0; c < 4; c++) {
    const i = (2 * y * w + 2 * x) * 4 + c;
    o[(y * (w / 2) + x) * 4 + c] = (a[i] + a[i + 4] + a[i + w * 4] + a[i + w * 4 + 4]) >> 2;
  }
  return o;
};

const { create, globals } = await import('webgpu');
Object.assign(globalThis, globals);
const gpu = create([]);
const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
if (!adapter) throw new Error('no WebGPU adapter');
const device = await adapter.requestDevice({
  requiredLimits: { maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize, maxBufferSize: adapter.limits.maxBufferSize },
});

const mesh = parseOBJ(fs.readFileSync(path.resolve(__dirname, `../public/meshes/${MESH}.obj`), 'utf-8'));
const field = computeDistanceFieldCPU(mesh, { resolution: RES });
const vs = (field.bounds.max.x - field.bounds.min.x) / field.resolution;
const STYLE: RaymarchStyle = { ghost: false, shadows: true, ambientOcclusion: true, ground: true, edges: false, colorByPrimitive: false, theme: 'dark' };
const results: Record<string, unknown>[] = [];
const sheets: { v: string; px: Uint8Array }[] = [];

for (const v of VARIANTS) for (const seed of SEEDS) {
  const t0 = performance.now();
  const r = await fitMeshGpu(new GpuRefiner(device), field, {
    maxPrimitives: BUDGET, sampling: { mode: 'hybrid', seed }, mesh, symmetry: 'auto', targetLoss: (0.1 * vs) ** 2, ...VARIANT_OPTS[v],
  });
  const secs = (performance.now() - t0) / 1000;
  const d = evaluateFitDense(mesh, r.tree, { gridResolution: 128, farFieldCells: 0 });
  const kinds: Record<string, number> = {};
  const walk = (n: any) => { if (n.a) { walk(n.a); walk(n.b); } else if (n.child) walk(n.child); else kinds[n.type] = (kinds[n.type] ?? 0) + 1; };
  walk(r.tree);
  const ops: Record<string, number> = {};
  const walkOps = (n: any) => { if (n.a) { ops[n.type] = (ops[n.type] ?? 0) + 1; walkOps(n.a); walkOps(n.b); } else if (n.child) walkOps(n.child); };
  walkOps(r.tree);
  const row = {
    variant: v, seed, primitives: r.primitiveCount, seconds: +secs.toFixed(1), chamferVox: +(d.chamfer / d.vox32).toFixed(3),
    hausdorffVox: +(d.hausdorff / d.vox32).toFixed(3), normalDeg: +d.normalAngleMeanDeg.toFixed(2), kinds, ops,
  };
  results.push(row);
  console.log(JSON.stringify(row));
  const tag = `${v}-s${seed}`;
  fs.writeFileSync(path.join(OUT, `${tag}.json`), JSON.stringify({ ...row, bounds: field.bounds, tree: r.tree }));

  const steps = buildSteps(r.tree);
  const programs = encodeSteps(steps);
  const view = new RaymarchView(device, { width: W, height: H });
  view.setStyle(STYLE);
  view.setProgram(programs[steps.length - 1], field.bounds);
  const shot: Uint8Array[] = [];
  for (const az of [0, 40]) {
    view.setCamera({ azimuth: az, elevation: 12, distance: 2.6 });
    view.render();
    shot.push(new Uint8Array(await view.readPixels()));
  }
  view.destroy();
  writePng(path.join(OUT, `${tag}-front.png`), shot[0], W, H);
  writePng(path.join(OUT, `${tag}-quarter.png`), shot[1], W, H);
  const sheet = hstack(shot[0], shot[1], W, H);
  writePng(path.join(OUT, `${tag}-sheet.png`), sheet, 2 * W, H);
  if (seed === SEEDS[0]) sheets.push({ v, px: half(sheet, 2 * W, H) });
  fs.writeFileSync(path.join(OUT, 'results.json'), JSON.stringify(results, null, 1));
}
if (sheets.length) {
  const w = W, h = H / 2;
  const all = new Uint8Array(w * h * 4 * sheets.length);
  sheets.forEach((s, i) => all.set(s.px, i * w * h * 4));
  writePng(path.join(OUT, 'sheet-all.png'), all, w, h * sheets.length);
}
device.destroy();
process.exit(0);
