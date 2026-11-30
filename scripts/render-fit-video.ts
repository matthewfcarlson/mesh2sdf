/**
 * Headless build-up videos of a real fit (Node + Dawn + ffmpeg, no browser).
 *
 *   npx vite-node scripts/render-fit-video.ts [-- --mesh suzanne --res 48 --budget 100 --styles grow,flyin
 *     --out out/videos --cache out/videos/suzanne-fit.json --w 1280 --h 720 --fps 30 --preset Rain --seed 1
 *     --elevation 16 --seconds 0.45 --hold 0.1 --final-hold 2 --crf 18 --check 0 --colors 1]
 *
 * 1. Fits the mesh on the GPU backend (fitMeshGpu, UI defaults: hybrid samples,
 *    default kinds, symmetry 'auto') at --res^3, or loads the cached tree from
 *    --cache (written after a fit, so both videos and later runs reuse it).
 *    The dense Chamfer / Hausdorff (src/fit/dense-eval.ts, 32^3 voxels) are
 *    recorded in the cache.
 * 2. Plans each animation as the animation panel does: 'grow' with
 *    planAnimation + makeFrameApplier, 'flyin' with planFlyIn + makeFlyInApplier
 *    (camera azimuth 35 like FitView, primitivesPerStep from suggestedTiming).
 *    SDF only: no reference ghost.
 * 3. Renders every frame offscreen at --w x --h and pipes raw RGBA into ffmpeg
 *    (H.264, yuv420p, --crf), writing <out>/<mesh>-<style>.mp4 plus a few
 *    check PNGs and summary.json. --check 1 only writes the check PNGs.
 */

import * as fs from 'node:fs';
import * as path from 'node:path';
import * as zlib from 'node:zlib';
import { spawn } from 'node:child_process';
import { parseOBJ } from '../src/mesh/obj-loader';
import { computeDistanceFieldCPU } from '../src/sdf/cpu-distance-field';
import { evaluateFitDense, type FitProgressEvent } from '../src/fit';
import { fitMeshGpu, GpuRefiner } from '../src/fit-gpu';
import { buildSteps, encodeSteps } from '../src/rpn';
import type { SdfNode } from '../src/rpn/tree';
import type { BoundingBox } from '../src/mesh/types';
import { RaymarchView, type RaymarchStyle } from '../src/viz/raymarch-view';
import { planFlyIn } from '../src/anim/fly-in';
import { makeFlyInApplier, makeFrameApplier } from '../src/ui/fit-view';
import { planAnimation, resolveAnimationSettings, suggestedTiming, type AnimationSettings } from '../src/ui/animation-plan';

const arg = (name: string, def: string) => {
  const i = process.argv.indexOf(`--${name}`);
  return i >= 0 ? process.argv[i + 1] : def;
};
const MESH = arg('mesh', 'suzanne');
const RES = Number(arg('res', '48'));
const BUDGET = Number(arg('budget', '100'));
const STYLES = arg('styles', 'grow,flyin').split(',');
const OUT = arg('out', 'out/videos');
const CACHE = arg('cache', path.join(OUT, `${MESH}-fit.json`));
const W = Number(arg('w', '1280')), H = Number(arg('h', '720'));
const FPS = Number(arg('fps', '30'));
const PRESET = arg('preset', 'Rain');
const SEED = Number(arg('seed', '1'));
const CRF = arg('crf', '18');
const CHECK = arg('check', '0') !== '0';
const FFMPEG = arg('ffmpeg', process.env.FFMPEG ?? 'ffmpeg');
/** Camera distance in scene radii (the view's default is 4; the on-page wheel zoom changes it the same way) */
const DISTANCE = Number(arg('distance', '3'));
/** Azimuth of the last frame (0 looks from +Z, suzanne's face side); the start azimuth is derived from it */
const END_AZIMUTH = Number(arg('end-azimuth', '350'));
/** Camera elevation, degrees (the animation panel default is 20; lower reads Suzanne's face better at the end) */
const ELEVATION = Number(arg('elevation', '16'));
fs.mkdirSync(OUT, { recursive: true });

const { create, globals } = await import('webgpu');
Object.assign(globalThis, globals);
const gpu = create([]);
const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
if (!adapter) throw new Error('no WebGPU adapter');
const device = await adapter.requestDevice({
  requiredLimits: { maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize, maxBufferSize: adapter.limits.maxBufferSize },
});
device.lost.then((l) => console.error(`[video] device lost: ${l.reason} ${l.message}`));
const info = (adapter as unknown as { info?: { vendor?: string; architecture?: string; device?: string } }).info;
console.log(`[video] adapter ${info ? `${info.vendor} / ${info.architecture} / ${info.device}` : 'unknown'}`);

// ---------------------------------------------------------------- fit (or cache)
const mesh = parseOBJ(fs.readFileSync(path.resolve(__dirname, `../public/meshes/${MESH}.obj`), 'utf-8'));
interface FitCache {
  mesh: string; res: number; budget: number; bounds: BoundingBox; tree: SdfNode;
  primitives: number; fitSeconds: number; chamferVox: number; hausdorffVox: number; normalDeg: number; lossVox: number;
}
let fit: FitCache;
if (fs.existsSync(CACHE)) {
  fit = JSON.parse(fs.readFileSync(CACHE, 'utf-8'));
  if (fit.mesh !== MESH || fit.res !== RES || fit.budget !== BUDGET) {
    throw new Error(`cache ${CACHE} is for ${fit.mesh} ${fit.res}^3 budget ${fit.budget}`);
  }
  console.log(`[video] fit from cache ${CACHE}: ${fit.primitives} primitives, Chamfer ${fit.chamferVox} vox`);
} else {
  const field = computeDistanceFieldCPU(mesh, { resolution: RES });
  const vs = (field.bounds.max.x - field.bounds.min.x) / field.resolution;
  const t0 = performance.now();
  const onProgress = (e: FitProgressEvent) => {
    if (e.type === 'stage') console.log(`[video] ${((performance.now() - t0) / 1000).toFixed(1)} s stage ${e.stage}`);
    if (e.type === 'extend' && e.primitives % 10 === 0) console.log(`[video] ${((performance.now() - t0) / 1000).toFixed(1)} s ${e.primitives} primitives`);
  };
  // UI defaults (resolveFitSettings / runFitRequest): hybrid samples, default kinds, symmetry 'auto', target 0.1 vox
  const r = await fitMeshGpu(new GpuRefiner(device), field, {
    maxPrimitives: BUDGET, sampling: { mode: 'hybrid', seed: SEED }, mesh, symmetry: 'auto', targetLoss: (0.1 * vs) ** 2, onProgress,
  });
  const fitSeconds = (performance.now() - t0) / 1000;
  const d = evaluateFitDense(mesh, r.tree, { gridResolution: 128, farFieldCells: 0 });
  const r4 = (v: number) => +v.toFixed(4);
  fit = {
    mesh: MESH, res: RES, budget: BUDGET, bounds: field.bounds, tree: r.tree, primitives: r.primitiveCount, fitSeconds: +fitSeconds.toFixed(1),
    chamferVox: r4(d.chamfer / d.vox32), hausdorffVox: r4(d.hausdorff / d.vox32), normalDeg: r4(d.normalAngleMeanDeg), lossVox: r4(Math.sqrt(r.loss) / vs),
  };
  fs.mkdirSync(path.dirname(CACHE), { recursive: true });
  fs.writeFileSync(CACHE, JSON.stringify(fit));
  console.log(`[video] fit ${fit.primitives} primitives in ${fit.fitSeconds} s, Chamfer ${fit.chamferVox} / Hausdorff ${fit.hausdorffVox} vox (32^3), normal ${fit.normalDeg} deg`);
}

// ---------------------------------------------------------------- rendering helpers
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
const hitFraction = (px: Uint8Array) => { let h = 0; for (let i = 0; i < px.length; i += 4) if (px[i] > 127) h++; return h / (px.length / 4); };

function startEncoder(file: string) {
  const ff = spawn(FFMPEG, [
    '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgba', '-s', `${W}x${H}`, '-r', String(FPS), '-i', '-',
    '-c:v', 'libx264', '-preset', 'slow', '-crf', CRF, '-pix_fmt', 'yuv420p', '-movflags', '+faststart', file,
  ], { stdio: ['pipe', 'inherit', 'inherit'] });
  const done = new Promise<void>((res, rej) => {
    ff.on('error', rej);
    ff.on('close', (code) => (code === 0 ? res() : rej(new Error(`ffmpeg exited ${code}`))));
  });
  return {
    write: (px: Uint8Array) => new Promise<void>((res) => { if (ff.stdin.write(px)) res(); else ff.stdin.once('drain', () => res()); }),
    end: async () => { ff.stdin.end(); await done; },
  };
}

// SDF only (no reference ghost), the page's default toggles otherwise
// --colors 0: one neutral material instead of per-primitive owner colours
const STYLE: RaymarchStyle = { ghost: false, shadows: true, ambientOcclusion: true, ground: true, edges: false, colorByPrimitive: arg('colors', '1') !== '0', theme: 'dark' };
const bounds = fit.bounds;
const steps = buildSteps(fit.tree);
const programs = encodeSteps(steps);
const n = steps.length;
const timing = suggestedTiming(n);
const summary: Record<string, unknown> = { fit: { ...fit, tree: undefined }, W, H, FPS, videos: [] as unknown[] };

for (const style of STYLES) {
  const settings: AnimationSettings = resolveAnimationSettings({
    style: style === 'flyin' ? 'flyin' : 'grow',
    ...timing,
    secondsPerPrimitive: Number(arg('seconds', String(Math.max(timing.secondsPerPrimitive, 0.45)))),
    holdSeconds: Number(arg('hold', String(Math.max(timing.holdSeconds, 0.1)))),
    finalHoldSeconds: Number(arg('final-hold', '2')),
    fps: FPS, width: W, height: H, elevation: ELEVATION,
  });
  const view = new RaymarchView(device, { width: W, height: H });
  view.setStyle(STYLE);
  view.setProgram(programs[n - 1], bounds); // framing of the full fit, as in FitView
  view.setCamera({ azimuth: 35, elevation: settings.elevation, distance: DISTANCE });
  const cam = view.getCamera();
  // start azimuth such that the last frame looks at the model from END_AZIMUTH
  const startAzimuth = (endTime: number) => (((END_AZIMUTH - settings.spinDegreesPerSecond * endTime) % 360) + 360) % 360;

  let frameCount: number, duration: number, describe: string;
  let apply: (i: number) => void;
  let checkFrames: number[];
  if (settings.style === 'flyin') {
    const flyIn = (azimuth: number) => planFlyIn(settings, steps, { preset: PRESET, seed: SEED }, view.getFraming(),
      { azimuth, distance: cam.distance, fov: cam.fov }, bounds, W / H);
    const plan = flyIn(startAzimuth(flyIn(cam.azimuth).simDuration));
    const a = makeFlyInApplier(view, steps, programs, plan, settings.highlightNewest);
    apply = (i) => { a(i); };
    frameCount = plan.frameCount; duration = plan.duration;
    describe = `${plan.groupCount} launch groups of ${plan.batchSize} (${PRESET})`;
    const tr = plan.trajectory;
    const at = (t: number) => Math.min(frameCount - 1, Math.max(0, Math.round(t * FPS)));
    checkFrames = [0, at(tr.arriveTime[0] * 0.5), at(tr.launchTime[n - 1] * 0.3), at(tr.launchTime[n - 1] * 0.6), at(tr.arriveTime[n - 1] + 0.1), frameCount - 1];
  } else {
    const p0 = planAnimation(settings, n);
    const plan = planAnimation(settings, n, startAzimuth((p0.frameCount - 1) / FPS));
    const a = makeFrameApplier(view, programs, settings.highlightNewest, plan.primitivesPerStep);
    apply = (i) => a(plan.sequencer.frameAt(i));
    frameCount = plan.frameCount; duration = plan.duration;
    describe = `${plan.stepCount} steps of ${plan.primitivesPerStep}, ${plan.framesPerStep} frames per step`;
    checkFrames = [0, Math.round(frameCount * 0.15), Math.round(frameCount * 0.4), Math.round(frameCount * 0.7), frameCount - 1];
  }
  checkFrames = [...new Set(checkFrames)].sort((x, y) => x - y);
  const base = `${MESH}-${style === 'flyin' ? 'flyin' : 'buildup'}`;
  console.log(`[video] ${base}: ${describe}, ${frameCount} frames, ${duration.toFixed(1)} s`);

  const checks: Record<string, unknown>[] = [];
  const check = async (i: number, px: Uint8Array) => {
    const file = path.join(OUT, `${base}-f${String(i).padStart(4, '0')}.png`);
    writePng(file, px, W, H);
    view.setStyle({ ...STYLE, debugHits: true }); view.render();
    const hits = hitFraction(await view.readPixels());
    view.setStyle({ ...STYLE, debugHits: false }); // setStyle merges: clear the flag explicitly
    checks.push({ frame: i, hitFraction: +hits.toFixed(4), file });
    console.log(`[video]   check frame ${i}: hits ${(hits * 100).toFixed(2)}% -> ${file}`);
  };

  const t0 = performance.now();
  if (CHECK) {
    for (const i of checkFrames) { apply(i); await check(i, await view.readPixels()); }
  } else {
    const file = path.join(OUT, `${base}.mp4`);
    const enc = startEncoder(file);
    const want = new Set(checkFrames);
    for (let i = 0; i < frameCount; i++) {
      apply(i);
      const px = await view.readPixels();
      await enc.write(px);
      if (want.has(i)) await check(i, px);
      if (i % 100 === 0) console.log(`[video]   frame ${i} / ${frameCount} (${((performance.now() - t0) / 1000).toFixed(1)} s)`);
    }
    await enc.end();
    const size = fs.statSync(file).size;
    console.log(`[video] ${file}: ${(size / 1e6).toFixed(2)} MB, ${frameCount} frames in ${((performance.now() - t0) / 1000).toFixed(1)} s`);
    (summary.videos as unknown[]).push({ style, file, frameCount, duration, describe, bytes: size, checks });
  }
  if (CHECK) (summary.videos as unknown[]).push({ style, frameCount, duration, describe, checks });
  view.destroy();
}
fs.writeFileSync(path.join(OUT, 'summary.json'), JSON.stringify(summary, null, 2));
device.destroy();
process.exit(0);
