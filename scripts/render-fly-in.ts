/**
 * Offscreen fly-in frames (Node + Dawn, no browser): plans a fly-in for
 * synthetic fit-like chains (tests/synthetic-programs.ts) exactly as the
 * animation panel does (suggestedTiming batching, spinning camera), renders
 * selected frames through makeFlyInApplier into an offscreen RaymarchView and
 * writes PNGs plus a JSON summary:
 *
 *   npx vite-node scripts/render-fly-in.ts [-- --n 24,300 --preset Rain --w 640 --h 360 --out out/fly-in]
 *
 * Checks recorded in the summary: frame 0 has no surface hit on screen (every
 * launch is off-screen), mid-flight frames do, the last frame is pixel-identical
 * to a plain render of the fitted program, and per-frame render time.
 */

import * as fs from 'node:fs';
import * as path from 'node:path';
import * as zlib from 'node:zlib';
import { buildSteps, encodeSteps } from '../src/rpn';
import type { BoundingBox } from '../src/mesh/types';
import { RaymarchView } from '../src/viz/raymarch-view';
import { planFlyIn } from '../src/anim/fly-in';
import { makeFlyInApplier } from '../src/ui/fit-view';
import { resolveAnimationSettings, suggestedTiming } from '../src/ui/animation-plan';
import { syntheticChain } from '../tests/synthetic-programs';

const arg = (name: string, def: string) => {
  const i = process.argv.indexOf(`--${name}`);
  return i >= 0 ? process.argv[i + 1] : def;
};
const ns = arg('n', '24,300').split(',').map(Number);
const W = Number(arg('w', '640')), H = Number(arg('h', '360'));
const PRESET = arg('preset', 'Rain');
const OUT = arg('out', 'out/fly-in');

const { create, globals } = await import('webgpu');
Object.assign(globalThis, globals);
const gpu = create([]);
const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
if (!adapter) throw new Error('no WebGPU adapter');
const device = await adapter.requestDevice({ requiredLimits: { maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize } });
device.lost.then((l) => console.error(`[fly-in] device lost: ${l.reason} ${l.message}`));
const info = (adapter as unknown as { info?: { vendor?: string; architecture?: string; device?: string } }).info;
console.log(`[fly-in] adapter ${info ? `${info.vendor} / ${info.architecture} / ${info.device}` : 'unknown'}, ${W}x${H}, preset ${PRESET}`);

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
const hitFraction = (px: Uint8Array) => { let h = 0; for (let i = 0; i < px.length; i += 4) if (px[i] > 127) h++; return h / (px.length / 4); };

const B: BoundingBox = { min: { x: -1.3, y: -1.3, z: -1.3 }, max: { x: 1.3, y: 1.3, z: 1.3 } };
const STYLE = { shadows: true, ambientOcclusion: true, ground: true, colorByPrimitive: true };
const summary: Record<string, unknown>[] = [];

for (const n of ns) {
  const tree = syntheticChain(n, { seed: n });
  const steps = buildSteps(tree);
  const programs = encodeSteps(steps);
  const settings = resolveAnimationSettings({ style: 'flyin', ...suggestedTiming(n), fps: 30, width: W, height: H });
  const view = new RaymarchView(device, { width: W, height: H });
  view.setStyle(STYLE);
  view.setCamera({ azimuth: 35, elevation: settings.elevation });
  view.setProgram(programs[programs.length - 1], B); // framing of the full fit, as in FitView
  const cam = view.getCamera();
  const plan = planFlyIn(settings, steps, { preset: PRESET, seed: 1 }, view.getFraming(),
    { azimuth: cam.azimuth, distance: cam.distance, fov: cam.fov }, B, W / H);
  const apply = makeFlyInApplier(view, steps, programs, plan, true);
  const tr = plan.trajectory;
  console.log(`[fly-in] n=${n}: ${plan.groupCount} groups of ${plan.batchSize}, ${plan.frameCount} frames (${plan.duration.toFixed(1)} s)`);

  // frames: start, a few mid-flight instants, shortly after the last launch, last
  const at = (t: number) => Math.min(plan.frameCount - 1, Math.max(0, Math.round(t * plan.fps)));
  const lastLaunch = tr.launchTime[n - 1];
  const picks = [...new Set([0, at(tr.arriveTime[0] * 0.5), at(lastLaunch * 0.3), at(lastLaunch * 0.6), at(lastLaunch + 0.3), at(tr.arriveTime[n - 1] + 0.1), plan.frameCount - 1])];
  const frames: Record<string, unknown>[] = [];
  for (const i of picks) {
    const t0 = performance.now();
    const f = apply(i);
    await device.queue.onSubmittedWorkDone();
    const ms = performance.now() - t0;
    const file = path.join(OUT, `fly-in-${n}-f${String(i).padStart(4, '0')}.png`);
    writePng(file, await view.readPixels(), W, H);
    view.setStyle({ ...STYLE, debugHits: true }); view.render();
    const hits = hitFraction(await view.readPixels());
    view.setStyle({ ...STYLE, debugHits: false });
    frames.push({ frame: i, t: +f.t.toFixed(3), visible: f.visible, final: f.final, hitFraction: +hits.toFixed(4), ms: +ms.toFixed(1), file });
    console.log(`[fly-in]   frame ${i} t=${f.t.toFixed(2)} launched ${f.visible} hits ${(hits * 100).toFixed(1)}% ${ms.toFixed(1)} ms -> ${file}`);
  }
  // timing of consecutive mid-flight frames (program upload + grid rebuild + render)
  const mid = at(lastLaunch * 0.6);
  const t1 = performance.now();
  for (let k = 0; k < 20; k++) apply(Math.min(plan.frameCount - 2, mid + k));
  await device.queue.onSubmittedWorkDone();
  const msPerFrame = (performance.now() - t1) / 20;

  // last frame vs a plain render of the fitted program at the same camera
  apply(plan.frameCount - 1);
  const lastPx = await view.readPixels();
  const ref = new RaymarchView(device, { width: W, height: H });
  ref.setStyle(STYLE);
  ref.setProgram(programs[programs.length - 1], B);
  ref.setCamera(plan.cameraAt(plan.simDuration));
  ref.render();
  const refPx = await ref.readPixels();
  let diff = 0;
  for (let i = 0; i < refPx.length; i++) if (refPx[i] !== lastPx[i]) diff++;
  ref.destroy();
  view.destroy();
  const firstHits = frames[0].hitFraction as number;
  const row = { n, groups: plan.groupCount, batch: plan.batchSize, frameCount: plan.frameCount, duration: plan.duration, msPerFrame: +msPerFrame.toFixed(2),
    rayBoundsHalfX: +((plan.rayBounds.max.x - plan.rayBounds.min.x) / 2).toFixed(2), frame0HitFraction: firstHits, lastFrameDifferingBytes: diff, frames };
  console.log(`[fly-in] n=${n}: ${msPerFrame.toFixed(2)} ms/frame mid-flight, frame-0 hits ${firstHits}, last frame vs fitted render: ${diff} differing bytes`);
  summary.push(row);
}
fs.mkdirSync(OUT, { recursive: true });
fs.writeFileSync(path.join(OUT, 'summary.json'), JSON.stringify({ W, H, preset: PRESET, summary }, null, 2));
device.destroy();
