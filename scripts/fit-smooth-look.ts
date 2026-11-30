/**
 * Fit-look comparison: fit a mesh with FitOptions variants, report dense metrics plus the
 * shape-quality measures (evaluateQuality) and render neutral-shaded stills (Node + Dawn, no browser).
 *
 *   npx vite-node scripts/fit-smooth-look.ts [-- --mesh suzanne --variants a,old,g1 --seeds 1,2 --budget 24
 *     --res 48 --out build/clean/x --ref --from DIR]
 *
 * Variants: a current defaults; old = { clean: false } (defaults before the clean recipe); b..f smooth-look
 * kind / blend sets; p / q prune on / off; c1 / c2 / cr1 / r1 / c1b / cr1b shell importance sampling (curvature /
 * residual / biased, defaults otherwise); s* / e* / f* / g* the clean-fit rounds (RESEARCH.md 2026-11-29
 * "clean fits"; g1 = the clean recipe, now the default for budgets 16..48); t0 / t1 / t2 mirror ties off / on / pairs only;
 * k1 / k2 / k3 + roundCone / roundCylinder / both; h* / rp* / n* / m* / bp* / kt* / kc* the roughness-polish and
 * thickness rounds (RESEARCH.md 2026-11-29 "roughness in the loss"; kc3 = the new clean default); m2o7* / m2t
 * the adaptive thickness floor (RESEARCH.md 2026-11-30 "adaptive thickness floor"); if2* the same floor on the
 * refined ellipsoid init (RESEARCH.md 2026-11-30 "openness floor on the ellipsoid init").
 * --ref adds a CPU ray-traced render of the mesh as the first sheet row (same camera); --from DIR
 * re-evaluates / re-renders saved fits (DIR/<variant>-s<seed>.json) instead of fitting.
 * Writes <out>/<variant>-s<seed>-{front,quarter,sheet}.png, <variant>-s<seed>.json, results.json and
 * (for the first seed) <out>/sheet-all.png (rows = [ref,] variants in order, half resolution).
 */
import * as fs from 'node:fs';
import * as path from 'node:path';
import * as zlib from 'node:zlib';
import { parseOBJ } from '../src/mesh/obj-loader';
import { computeDistanceFieldCPU } from '../src/sdf/cpu-distance-field';
import { evaluateFitDense, type FitOptions, type SampleOptions } from '../src/fit';
import { resolveMirror } from '../src/fit/greedy';
import { fitMeshGpu, GpuRefiner } from '../src/fit-gpu';
import { buildSteps, encodeSteps } from '../src/rpn';
import { RaymarchView, type RaymarchStyle } from '../src/viz/raymarch-view';
import { cameraBasis, frameBounds, rayDirection } from '../src/viz/raymarch-cpu';
import type { V3 } from '../src/rpn/math';
import type { Mesh } from '../src/mesh/types';
import { rayMesh } from '../src/fit/dense-eval';
import { buildBvh } from '../src/sdf/bvh';

const arg = (name: string, def: string) => {
  const i = process.argv.indexOf(`--${name}`);
  return i >= 0 ? process.argv[i + 1] : def;
};
const MESH = arg('mesh', 'suzanne');
const RES = Number(arg('res', '48'));
const BUDGET = Number(arg('budget', '100'));
const OUT = arg('out', 'build/clean/run');
const VARIANTS = arg('variants', 'a,b,c,d,e').split(',');
const SEEDS = arg('seeds', '1,2').split(',').map(Number);
const REF = process.argv.includes('--ref');
const FROM = arg('from', '');
const W = 1024, H = 768;
fs.mkdirSync(OUT, { recursive: true });

const SOFT: FitOptions['primitives'] = ['sphere', 'ellipsoid', 'capsule', 'roundBox'];
// organic kinds only (no boxes / plates), smooth-only extension with wide blends
const ORG: Partial<FitOptions> = { primitives: ['sphere', 'ellipsoid', 'capsule'], extendSmooth: 1, smoothUnion: [1.5, 3] };
// ellipsoid init capped at 18 primitives (k-means fragments thin parts such as the ears when asked for more)
const INIT18: Partial<FitOptions> = { ...ORG, init: 'ellipsoids', initPrimitives: Math.min(18, Math.round(0.75 * BUDGET)), replacePasses: 0 };
const VARIANT_OPTS: Record<string, Partial<FitOptions>> = {
  a: {},
  // defaults before the clean recipe (budgets 16..48 now default to it, RESEARCH.md 2026-11-29 clean fits)
  old: { clean: false },
  b: { primitives: ['sphere', 'cylinder', 'torus', 'plane', 'capsule', 'ellipsoid', 'roundBox'] },
  c: { primitives: ['sphere', 'cylinder', 'torus', 'plane', 'roundBox'] },
  d: { primitives: ['sphere', 'cylinder', 'torus', 'plane', 'capsule', 'ellipsoid', 'roundBox'], extendSmooth: 1, smoothUnion: [1.5, 3] },
  e: { primitives: ['sphere', 'cylinder', 'torus', 'plane', 'roundBox'], extendSmooth: 1, smoothUnion: [1.5, 3] },
  f: { extendSmooth: 1, smoothUnion: [1.5, 3] },
  // removal moves on / off (RESEARCH.md 2026-11-29 removal moves)
  p: { prune: true },
  q: { prune: false },
  // clean-look recipes (RESEARCH.md 2026-11-29 clean fits): organic kinds only, smooth blends
  s1: { primitives: SOFT, extendSmooth: 1, smoothUnion: [1.5, 3] },
  s2: { primitives: SOFT, extendSmooth: 1, smoothUnion: [1.5, 3], allowSubtract: false },
  e1: { primitives: SOFT, extendSmooth: 1, smoothUnion: [1.5, 3], init: 'ellipsoids' },
  e2: { primitives: SOFT, extendSmooth: 1, smoothUnion: [1.5, 3], init: 'ellipsoids', initPrimitives: Math.round(0.75 * BUDGET) },
  e3: { ...ORG, init: 'ellipsoids', initPrimitives: Math.round(0.75 * BUDGET), replacePasses: 0 },
  e4: { ...ORG, init: 'ellipsoids', replacePasses: 0 },
  e5: { ...ORG, init: 'ellipsoids', initPrimitives: Math.round(0.75 * BUDGET), replacePasses: 0, roughnessWeight: 0.1 },
  e6: { ...ORG, init: 'ellipsoids', initPrimitives: Math.round(0.75 * BUDGET), replacePasses: 0, minPrimitiveSize: 2 },
  e7: { ...ORG, init: 'ellipsoids', initPrimitives: Math.round(0.75 * BUDGET), replacePasses: 0, roughnessWeight: 0.3, minPrimitiveSize: 2 },
  f1: { ...INIT18, roughnessWeight: 0.3, minPrimitiveSize: 2 },
  f2: { ...INIT18, roughnessWeight: 0.3, minPrimitiveSize: 2, smoothUnion: [3, 6], extendSmooth: 2 },
  f3: { ...INIT18, roughnessWeight: 1, minPrimitiveSize: 2 },
  f4: { ...INIT18, roughnessWeight: 0.3, minPrimitiveSize: 3 },
  g1: { ...INIT18, roughnessWeight: 0.3, minPrimitiveSize: 2, mirrorPairsOnly: true },
  g2: { ...INIT18, roughnessWeight: 0.3, minPrimitiveSize: 2, mirrorPairsOnly: true, smoothUnion: [3, 6], extendSmooth: 2 },
  s5: { ...ORG, roughnessWeight: 0.1, minPrimitiveSize: 2 },
  s4: { primitives: SOFT, extendSmooth: 1, smoothUnion: [1.5, 3], conservativeWeight: 20 },
  // exactly tied mirrored pairs in every refine (RESEARCH.md 2026-11-29 tied mirror pairs)
  t0: { tieMirror: false },
  t1: { tieMirror: true },
  t2: { tieMirror: 'pairs' },
  // sharper kinds on top of the clean recipe's sphere / ellipsoid / capsule (RESEARCH.md 2026-11-29 round cone / disc)
  k1: { primitives: ['sphere', 'ellipsoid', 'capsule', 'roundCone'] },
  k2: { primitives: ['sphere', 'ellipsoid', 'capsule', 'roundCylinder'] },
  k3: { primitives: ['sphere', 'ellipsoid', 'capsule', 'roundCone', 'roundCylinder'] },
  // feature / smoothness round (RESEARCH.md 2026-11-29 "feature fits"): wider blends, no subtracts,
  // stronger roughness prior, fewer init clusters, larger minimum size
  h1: { smoothUnion: [3, 6], extendSmooth: 2 },
  h2: { allowSubtract: false },
  h3: { roughnessWeight: 1 },
  h4: { initPrimitives: 12 },
  h5: { minPrimitiveSize: 3 },
  h6: { smoothUnion: [3, 6], extendSmooth: 2, allowSubtract: false },
  // roughness inside the Adam loss (final CPU polish)
  rp1: { roughnessPolish: 0.3 },
  rp2: { roughnessPolish: 1 },
  rp3: { roughnessPolish: 3 },
  rp4: { roughnessPolish: 10 },
  rp5: { roughnessPolish: 0.5 },
  n1: { roughnessPolish: 0.3, primitives: ['sphere', 'ellipsoid'] },
  n2: { roughnessPolish: 0.3, primitives: ['sphere', 'ellipsoid'], allowSubtract: false },
  n3: { roughnessPolish: 0.3, roughnessWeight: 1, primitives: ['sphere', 'ellipsoid'] },
  n4: { roughnessPolish: 0.3, primitives: ['sphere', 'ellipsoid', 'capsule', 'torus'] },
  n5: { roughnessPolish: 0.3, primitives: ['sphere', 'ellipsoid', 'torus'] },
  n6: { roughnessPolish: 0.3, roughnessWeight: 1 },
  // minimum thickness of added primitives (voxels) on top of the roughness polish
  m2: { roughnessPolish: 0.3, minPrimitiveThickness: 2 },
  m3: { roughnessPolish: 0.3, minPrimitiveThickness: 2.5 },
  m4: { roughnessPolish: 0.3, minPrimitiveThickness: 3 },
  // roughness polish of the blend widths only
  bp1: { roughnessPolish: 0.3, roughnessPolishParams: 'blends' },
  bp2: { roughnessPolish: 1, roughnessPolishParams: 'blends' },
  bp3: { roughnessPolish: 3, roughnessPolishParams: 'blends' },
  // roughness polish keeping thin primitives' sizes (voxels), optionally with a minimum added thickness
  kt3: { roughnessPolish: 0.3, roughnessPolishKeepThin: 3 },
  kt3m: { roughnessPolish: 0.3, roughnessPolishKeepThin: 3, minPrimitiveThickness: 2.5 },
  kc: { roughnessPolish: 0.3, roughnessPolishKeepCuts: true },
  kc3: { roughnessPolish: 0.3, roughnessPolishKeepCuts: true, roughnessPolishKeepThin: 3 },
  kc3m: { roughnessPolish: 0.3, roughnessPolishKeepCuts: true, roughnessPolishKeepThin: 3, minPrimitiveThickness: 2.5 },
  kc3m2: { roughnessPolish: 0.3, roughnessPolishKeepCuts: true, roughnessPolishKeepThin: 3, minPrimitiveThickness: 2 },
  kt3m2: { roughnessPolish: 0.3, roughnessPolishKeepThin: 3, minPrimitiveThickness: 2 },
  // adaptive thickness floor (RESEARCH.md 2026-11-29 "adaptive thickness floor"): thin parts kept where the
  // reference is open (free-standing) around them
  m2o7: { minPrimitiveThickness: 2, thinPartOpenness: 0.7 },
  m2o75: { minPrimitiveThickness: 2, thinPartOpenness: 0.75 },
  m25o7: { minPrimitiveThickness: 2.5, thinPartOpenness: 0.7 },
  m3o7: { minPrimitiveThickness: 3, thinPartOpenness: 0.7 },
  // ... and thin candidates thickened to the floor instead of dropped
  m2t: { minPrimitiveThickness: 2, thickenThin: true },
  m2o7t: { minPrimitiveThickness: 2, thinPartOpenness: 0.7, thickenThin: true },
  m25o7t: { minPrimitiveThickness: 2.5, thinPartOpenness: 0.7, thickenThin: true },
  // openness-aware floor on the refined ellipsoid init (RESEARCH.md 2026-11-30 "openness floor on the ellipsoid init")
  if2: { initMinThickness: 2 },
  if25: { initMinThickness: 2.5 },
  if2t: { initMinThickness: 2, initThinMode: 'thicken' },
  if2r: { initMinThickness: 2, initThinMode: 'recluster' },
  if2m: { initMinThickness: 2, minPrimitiveThickness: 2, thinPartOpenness: 0.7 },
  if2g: { initMinThickness: 2, initThinGuard: true },
  if2gm: { initMinThickness: 2, initThinGuard: true, minPrimitiveThickness: 2, thinPartOpenness: 0.7 },
  // normal agreement in the polish (RESEARCH.md 2026-11-30 "normal-aware polish")
  np03: { normalPolish: 0.3 },
  np1: { normalPolish: 1 },
  np3: { normalPolish: 3 },
  np10: { normalPolish: 10 },
  np3r0: { normalPolish: 3, roughnessPolish: 0 },
  np3k0: { normalPolish: 3, roughnessPolishKeepThin: 0 },
  // feature pass (seeds where the normals are wrong) on top of np3
  fp4: { normalPolish: 3, featurePass: 4 },
  fp4r: { normalPolish: 3, featurePass: 4, featureReserve: 4 },
  fp4x: { normalPolish: 3, featurePass: 4, featureMaxRoughnessRise: -1 },
  fp4rx: { normalPolish: 3, featurePass: 4, featureReserve: 4, featureMaxRoughnessRise: -1 },
};
// Shell importance sampling on top of the current defaults (RESEARCH.md 2026-11-29 hybrid importance
// sampling): c* curvature, r* residual redraws, *b biased (importanceBias 1: area-uniform weights).
const VARIANT_SAMPLING: Record<string, Partial<SampleOptions>> = {
  c1: { curvatureWeight: 1 },
  c2: { curvatureWeight: 2 },
  cr1: { curvatureWeight: 1, residualWeight: 1 },
  r1: { residualWeight: 1 },
  c1b: { curvatureWeight: 1, importanceBias: 1 },
  cr1b: { curvatureWeight: 1, residualWeight: 1, importanceBias: 1 },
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
  const bvh = buildBvh(m);
  const out = new Uint8Array(W * H * 4);
  const L = (() => { const l: V3 = [0.5, 0.8, 0.6]; const n = Math.hypot(...l); return l.map((x) => x / n) as V3; })();
  for (let py = 0; py < H; py++) for (let px = 0; px < W; px++) {
    const nx = ((px + 0.5) / W) * 2 - 1, ny = 1 - ((py + 0.5) / H) * 2;
    const d = rayDirection(b, W / H, nx, ny);
    const hit = rayMesh(bvh, b.eye, d);
    const best = hit ? hit.t : Infinity, bn = hit ? hit.n : [0, 0, 0];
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
  // --from DIR: re-evaluate / re-render a saved fit (DIR/<variant>-s<seed>.json) instead of fitting
  const r: { tree: any; primitiveCount: number } = FROM
    ? (() => { const j = JSON.parse(fs.readFileSync(path.join(FROM, `${v}-s${seed}.json`), 'utf-8')); return { tree: j.tree, primitiveCount: j.primitives }; })()
    : await fitMeshGpu(new GpuRefiner(device), field, {
      maxPrimitives: BUDGET, sampling: { mode: 'hybrid', seed, ...VARIANT_SAMPLING[v] }, mesh, symmetry: 'auto', targetLoss: (0.1 * vs) ** 2,
      onProgress: (p: any) => { if (p.type === 'stage' && /roughness polish .*\(|init thickness floor|feature/.test(p.message)) console.log(`  ${v}-s${seed}: ${p.message}`); },
      ...VARIANT_OPTS[v],
    });
  const secs = (performance.now() - t0) / 1000;
  const tq = performance.now();
  const d = evaluateFitDense(mesh, r.tree, { gridResolution: 128, farFieldCells: 0, quality: { mirror: resolveMirror(field, 'auto') } });
  const q = d.quality!;
  const qsecs = (performance.now() - tq) / 1000;
  const kinds: Record<string, number> = {};
  const walk = (n: any) => { if (n.a) { walk(n.a); walk(n.b); } else if (n.child) walk(n.child); else kinds[n.type] = (kinds[n.type] ?? 0) + 1; };
  walk(r.tree);
  const ops: Record<string, number> = {};
  const walkOps = (n: any) => { if (n.a) { ops[n.type] = (ops[n.type] ?? 0) + 1; walkOps(n.a); walkOps(n.b); } else if (n.child) walkOps(n.child); };
  walkOps(r.tree);
  const row = {
    variant: v, seed, primitives: r.primitiveCount, seconds: +secs.toFixed(1), chamferVox: +(d.chamfer / d.vox32).toFixed(3),
    hausdorffVox: +(d.hausdorff / d.vox32).toFixed(3), normalDeg: +d.normalAngleMeanDeg.toFixed(2),
    // precision (fit surface -> mesh) and recall (mesh -> fit), vox32
    precisionVox: +(d.modelToMesh.mean / d.vox32).toFixed(3), recallVox: +(d.meshToModel.mean / d.vox32).toFixed(3),
    normalP90: +d.normalAngleP90Deg.toFixed(1),
    area: +q.areaRatio.toFixed(3), comps: q.components, compsSig: q.componentsSignificant,
    outVol: +q.outsideVolumeFrac.toFixed(4), missVol: +q.missingVolumeFrac.toFixed(4),
    curvErr: +q.curvatureErr.toFixed(3), roughFit: +q.roughnessFit.toFixed(3), roughRef: +q.roughnessRef.toFixed(3), roughEx: +q.roughnessExcess.toFixed(3),
    asym: +q.asymmetryVox.toFixed(3), asymRef: +q.asymmetryRefVox.toFixed(3), silErr: +q.silhouetteErr.toFixed(4), depthVox: +q.depthErrVox.toFixed(3), imgNormal: +q.imageNormalDeg.toFixed(2), qsecs: +qsecs.toFixed(1),
    kinds, ops,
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
