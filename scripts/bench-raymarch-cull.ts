/**
 * Frame time of the 3D view (RaymarchView, raymarch.wgsl, full shading) with
 * and without the culling grid, Node + Dawn, offscreen:
 *
 *   npx vite-node scripts/bench-raymarch-cull.ts [-- --n 24,64,128,300 --w 1024 --h 768 --reps 12 --out out/bench-cull.json --png out/cull-png]
 *
 * Modes per program (synthetic fit-like chains, tests/synthetic-programs.ts):
 *   raw      the plain interpreter over the raw RPN program (culling off, no flattening)
 *   flat     transforms folded into the leaves, whole program per step (no grid)
 *   culled   flat + culling grid (default 32^3) + far-cell bounds (the app default)
 *   grow     culled while a build-up animation changes the grow amount every
 *            frame (the grid is rebuilt on the GPU each frame)
 * plus the grid build alone. Frame time = wall time of `reps` frames submitted
 * back to back and awaited (onSubmittedWorkDone) / reps. Hit / owner agreement
 * of culled vs raw from the debug-hits output. --png writes raw and culled
 * frames as PNG for eyeballing.
 */

import * as fs from 'node:fs';
import * as path from 'node:path';
import * as zlib from 'node:zlib';
import { encodeRPN } from '../src/rpn';
import type { BoundingBox } from '../src/mesh/types';
import { RaymarchView, type RaymarchStyle } from '../src/viz/raymarch-view';
import { buildCullGrid, cellLeafCount, flattenProgram } from '../src/viz/raymarch-cull';
import { syntheticChain } from '../tests/synthetic-programs';

const arg = (name: string, def: string) => {
  const i = process.argv.indexOf(`--${name}`);
  return i >= 0 ? process.argv[i + 1] : def;
};
const ns = arg('n', '24,64,128,300').split(',').map(Number);
const W = Number(arg('w', '1024')), H = Number(arg('h', '768'));
const REPS = Number(arg('reps', '12'));
const OUT = arg('out', '');
const PNG = arg('png', '');
/**
 * Above this many primitives the raw interpreter is timed at half width and
 * height and scaled x4 (reported as an estimate): one full-size raw frame at
 * 300 primitives (1024x768) runs past the Metal GPU watchdog and loses the device.
 */
const RAW_SUBSAMPLE_ABOVE = Number(arg('raw-subsample-above', '200'));

const { create, globals } = await import('webgpu');
Object.assign(globalThis, globals);
const gpu = create([]);
const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
if (!adapter) throw new Error('no WebGPU adapter');
const device = await adapter.requestDevice({ requiredLimits: { maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize } });
const info = (adapter as unknown as { info?: { vendor?: string; architecture?: string; device?: string } }).info;
const adapterName = info ? `${info.vendor} / ${info.architecture} / ${info.device}` : 'unknown';
device.lost.then((l) => console.error(`[bench-cull] device lost: ${l.reason} ${l.message}`));
console.log(`[bench-cull] adapter ${adapterName}, ${W}x${H}, ${REPS} reps`);

const B: BoundingBox = { min: { x: -1.3, y: -1.3, z: -1.3 }, max: { x: 1.3, y: 1.3, z: 1.3 } };

function crc32(buf: Uint8Array): number {
  let c = ~0;
  for (let i = 0; i < buf.length; i++) {
    c ^= buf[i];
    for (let k = 0; k < 8; k++) c = (c >>> 1) ^ (0xedb88320 & -(c & 1));
  }
  return ~c >>> 0;
}
function writePng(file: string, rgba: Uint8Array, w: number, h: number): void {
  const raw = Buffer.alloc((w * 4 + 1) * h);
  for (let y = 0; y < h; y++) { raw[y * (w * 4 + 1)] = 0; Buffer.from(rgba.buffer, rgba.byteOffset + y * w * 4, w * 4).copy(raw, y * (w * 4 + 1) + 1); }
  const chunk = (type: string, data: Buffer) => {
    const len = Buffer.alloc(4); len.writeUInt32BE(data.length);
    const td = Buffer.concat([Buffer.from(type, 'ascii'), data]);
    const crc = Buffer.alloc(4); crc.writeUInt32BE(crc32(td));
    return Buffer.concat([len, td, crc]);
  };
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(w, 0); ihdr.writeUInt32BE(h, 4); ihdr[8] = 8; ihdr[9] = 6;
  fs.mkdirSync(path.dirname(file), { recursive: true });
  fs.writeFileSync(file, Buffer.concat([Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), chunk('IHDR', ihdr), chunk('IDAT', zlib.deflateSync(raw)), chunk('IEND', Buffer.alloc(0))]));
}

/**
 * Mean frame time. Fast frames are queued back to back; slow ones (> 50 ms,
 * the unculled interpreter at large N) are awaited one at a time so a deep
 * queue of long command buffers cannot trip the GPU watchdog.
 */
async function timeFrames(view: RaymarchView, perFrame?: (k: number) => void, label = ''): Promise<number> {
  if (label) console.log(`[bench-cull]   ${label}`);
  perFrame?.(-1);
  let t0 = performance.now();
  view.render(); // warm-up (pipeline, grid)
  await device.queue.onSubmittedWorkDone();
  const first = performance.now() - t0;
  const reps = first > 50 ? Math.min(REPS, 4) : REPS;
  t0 = performance.now();
  for (let k = 0; k < reps; k++) {
    perFrame?.(k);
    view.render();
    if (first > 50) await device.queue.onSubmittedWorkDone();
  }
  await device.queue.onSubmittedWorkDone();
  return (performance.now() - t0) / reps;
}

function hitAgreement(a: Uint8Array, b: Uint8Array) {
  let same = 0, both = 0, own = 0, hits = 0;
  for (let i = 0; i < a.length; i += 4) {
    const ha = a[i] > 127, hb = b[i] > 127;
    if (ha) hits++;
    if (ha === hb) same++;
    if (ha && hb) { both++; if (a[i + 1] === b[i + 1] && a[i + 2] === b[i + 2]) own++; }
  }
  return { hitFrac: hits / (a.length / 4), hitAgree: same / (a.length / 4), ownerAgree: both ? own / both : 1 };
}

const rows: Record<string, unknown>[] = [];
const view = new RaymarchView(device, { width: W, height: H });
view.setCamera({ azimuth: 35, elevation: 20 });
const RAW: Partial<RaymarchStyle> = { culling: false, flatProgram: false, debugHits: false };
const FLAT: Partial<RaymarchStyle> = { culling: false, flatProgram: true, debugHits: false };
const CULLED: Partial<RaymarchStyle> = { culling: true, flatProgram: true, farCells: true, debugHits: false };

for (const n of ns) {
  const enc = encodeRPN(syntheticChain(n, { seed: n }));
  view.setProgram(enc, B);
  view.setGrow(null); view.setHighlight(null);

  // culled first: the slow unculled modes come last for each program
  view.setStyle(CULLED); const culledMs = await timeFrames(view, undefined, `n=${n} culled`);
  if (PNG) writePng(path.join(PNG, `culled-${n}.png`), await view.readPixels(), W, H);
  const grid = view.getCullingGrid();
  const noFar = { ...CULLED, farCells: false };
  view.setStyle(noFar); const noFarMs = await timeFrames(view, undefined, `n=${n} culled, no far cells`);
  view.setStyle(CULLED);

  // grid build alone: 1x1 target so the frame is ~only the compute dispatch
  const tiny = new RaymarchView(device, { width: 1, height: 1 });
  tiny.setProgram(enc, B);
  const buildMs = await timeFrames(tiny, (k) => tiny.setGrow(0, 0.5 + 0.5 * (k / REPS)));
  tiny.destroy();

  // build-up animation: the newest primitive grows every frame, highlighted
  const growMs = await timeFrames(view, (k) => { view.setGrow(n - 1, (k + 1) / (REPS + 1)); view.setHighlight(n - 1); });
  view.setGrow(null); view.setHighlight(null);
  view.setStyle(FLAT); const flatMs = await timeFrames(view, undefined, `n=${n} flat`);
  const rawEstimated = n > RAW_SUBSAMPLE_ABOVE;
  let rawMs: number, rawGrowMs: number, rawHits: Uint8Array, culledHits: Uint8Array;
  if (rawEstimated) {
    view.setGrow(null); view.setHighlight(null);
    const half = new RaymarchView(device, { width: W / 2, height: H / 2 });
    half.setProgram(enc, B);
    half.setCamera(view.getCamera());
    half.setStyle(RAW);
    rawMs = 4 * await timeFrames(half, undefined, `n=${n} raw (half size, x4)`);
    rawGrowMs = 4 * await timeFrames(half, (k) => { half.setGrow(n - 1, (k + 1) / (REPS + 1)); half.setHighlight(n - 1); });
    half.setGrow(null); half.setHighlight(null);
    half.setStyle({ ...RAW, debugHits: true }); half.render(); rawHits = await half.readPixels();
    half.setStyle({ ...CULLED, debugHits: true }); half.render(); culledHits = await half.readPixels();
    half.destroy();
  } else {
    view.setStyle(RAW); rawMs = await timeFrames(view, undefined, `n=${n} raw`);
    if (PNG) writePng(path.join(PNG, `raw-${n}.png`), await view.readPixels(), W, H);
    rawGrowMs = await timeFrames(view, (k) => { view.setGrow(n - 1, (k + 1) / (REPS + 1)); view.setHighlight(n - 1); });
    view.setGrow(null); view.setHighlight(null);
    view.setStyle({ ...RAW, debugHits: true }); view.render(); rawHits = await view.readPixels();
    view.setStyle({ ...CULLED, debugHits: true }); view.render(); culledHits = await view.readPixels();
  }
  const agree = hitAgreement(rawHits, culledHits);

  // mean primitives kept per surface cell (CPU mirror of the GPU grid)
  let keptPerSurfaceCell = 0;
  if (grid) {
    const flat = flattenProgram(enc)!;
    const g = buildCullGrid(flat, grid);
    let cells = 0, kept = 0;
    for (let c = 0; c < grid.res ** 3; c++) {
      if (g.lo[c] > 0 || g.hi[c] < 0) continue;
      cells++; kept += cellLeafCount(g, c, flat);
    }
    keptPerSurfaceCell = cells ? kept / cells : 0;
  }

  const row = {
    n, w: W, h: H, gridRes: grid?.res ?? 0, rawEstimated,
    rawMs: +rawMs.toFixed(2), flatMs: +flatMs.toFixed(2), culledMs: +culledMs.toFixed(2), culledNoFarMs: +noFarMs.toFixed(2),
    keptPerSurfaceCell: +keptPerSurfaceCell.toFixed(1),
    speedup: +(rawMs / culledMs).toFixed(1), gridBuildMs: +buildMs.toFixed(2),
    growCulledMs: +growMs.toFixed(2), growRawMs: +rawGrowMs.toFixed(2),
    hitFrac: +agree.hitFrac.toFixed(4), hitAgree: +agree.hitAgree.toFixed(5), ownerAgree: +agree.ownerAgree.toFixed(5),
  };
  rows.push(row);
  console.log(`[bench-cull] ${JSON.stringify(row)}`);
}
view.destroy();

console.log('\n| prims | raw ms | flat ms | culled ms (no far) | speedup | kept/cell | grid build ms | anim raw ms | anim culled ms | hit agree | owner agree |');
console.log('| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |');
for (const r of rows as Array<Record<string, number>>) {
  console.log(`| ${r.n} | ${r.rawEstimated ? '~' : ''}${r.rawMs} | ${r.flatMs} | ${r.culledMs} (${r.culledNoFarMs}) | ${r.speedup}x | ${r.keptPerSurfaceCell} | ${r.gridBuildMs} | ${r.growRawMs} | ${r.growCulledMs} | ${r.hitAgree} | ${r.ownerAgree} |`);
}
if (OUT) {
  fs.mkdirSync(path.dirname(OUT), { recursive: true });
  fs.writeFileSync(OUT, JSON.stringify({ adapter: adapterName, w: W, h: H, reps: REPS, rows }, null, 2));
}
process.exit(0);
