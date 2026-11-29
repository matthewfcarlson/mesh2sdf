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
import { cameraBasis, frameBounds, rayDirection } from '../src/viz/raymarch-cpu';
import type { V3 } from '../src/rpn/math';
import type { Mesh } from '../src/mesh/types';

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
const REF = process.argv.includes('--ref');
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

/**
 * Reference render of the mesh itself (CPU ray / triangle, Lambert + ambient, flat grey on the
 * same dark gradient), with the camera framed like RaymarchView frames a program (mesh bounds).
 */
function renderMesh(m: Mesh, az: number): Uint8Array {
  const fr = frameBounds(m.bounds);
  const b = cameraBasis({ azimuth: az, elevation: 12, distance: 2.6 }, fr.target, fr.radius);
  const V = m.vertices, I = m.indices, nt = m.triangleCount;
  const out = new Uint8Array(W * H * 4);
  const L = (() => { const l: V3 = [0.5, 0.8, 0.6]; const n = Math.hypot(...l); return l.map((x) => x / n) as V3; })();
  for (let py = 0; py < H; py++) for (let px = 0; px < W; px++) {
    const nx = ((px + 0.5) / W) * 2 - 1, ny = 1 - ((py + 0.5) / H) * 2;
    const d = rayDirection(b, W / H, nx, ny);
    let best = Infinity, bn: V3 = [0, 0, 0];
    for (let t = 0; t < nt; t++) {
      const i0 = I[3 * t] * 3, i1 = I[3 * t + 1] * 3, i2 = I[3 * t + 2] * 3;
      const e1x = V[i1] - V[i0], e1y = V[i1 + 1] - V[i0 + 1], e1z = V[i1 + 2] - V[i0 + 2];
      const e2x = V[i2] - V[i0], e2y = V[i2 + 1] - V[i0 + 1], e2z = V[i2 + 2] - V[i0 + 2];
      const px_ = d[1] * e2z - d[2] * e2y, py_ = d[2] * e2x - d[0] * e2z, pz_ = d[0] * e2y - d[1] * e2x;
      const det = e1x * px_ + e1y * py_ + e1z * pz_;
      if (Math.abs(det) < 1e-12) continue;
      const inv = 1 / det;
      const tx = b.eye[0] - V[i0], ty = b.eye[1] - V[i0 + 1], tz = b.eye[2] - V[i0 + 2];
      const u = (tx * px_ + ty * py_ + tz * pz_) * inv;
      if (u < 0 || u > 1) continue;
      const qx = ty * e1z - tz * e1y, qy = tz * e1x - tx * e1z, qz = tx * e1y - ty * e1x;
      const v = (d[0] * qx + d[1] * qy + d[2] * qz) * inv;
      if (v < 0 || u + v > 1) continue;
      const tt = (e2x * qx + e2y * qy + e2z * qz) * inv;
      if (tt > 1e-6 && tt < best) { best = tt; bn = [e1y * e2z - e1z * e2y, e1z * e2x - e1x * e2z, e1x * e2y - e1y * e2x]; }
    }
    const o = (py * W + px) * 4;
    if (best < Infinity) {
      const l = Math.hypot(...bn) || 1;
      let c = Math.abs((bn[0] * L[0] + bn[1] * L[1] + bn[2] * L[2]) / l);
      c = 0.18 + 0.72 * c;
      out[o] = out[o + 1] = out[o + 2] = Math.round(255 * Math.min(1, c)); out[o + 3] = 255;
    } else {
      const g = py / H;
      out[o] = 40 - 20 * g; out[o + 1] = 44 - 20 * g; out[o + 2] = 56 - 22 * g; out[o + 3] = 255;
    }
  }
  return out;
}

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
if (REF) {
  const shot = [renderMesh(mesh, 0), renderMesh(mesh, 40)];
  const sheet = hstack(shot[0], shot[1], W, H);
  writePng(path.join(OUT, 'ref-sheet.png'), sheet, 2 * W, H);
  sheets.push({ v: 'ref', px: half(sheet, 2 * W, H) });
}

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
    // same framing as the mesh reference (target / radius of the mesh bounds), whatever the fit's extent
    const fr = frameBounds(mesh.bounds), vf = view.getFraming();
    view.setCamera({ azimuth: az, elevation: 12, distance: (2.6 * fr.radius) / vf.radius, target: fr.target });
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
