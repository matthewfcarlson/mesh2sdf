/**
 * Where do the shell samples go? Fraction of the (kept) shell samples whose
 * closest triangle lies in a feature region, against that region's share of
 * the surface area, for area-uniform and importance-sampled shells
 * (RESEARCH.md 2026-11-29 hybrid importance sampling), plus front / 40 degree
 * renders of the mesh coloured by the relative sample density per area
 * (log2 scale: blue 1/4x, grey 1x, red 4x).
 *
 *   npx vite-node scripts/sampling-regions.ts [-- --mesh suzanne --res 48 --curv 1,2 --fit build/sampling/x/a-s1.json --png build/sampling/density-suzanne.png]
 *
 * --fit FILE adds rows for residual sampling from the tree saved by
 * scripts/fit-smooth-look.ts (residual of that tree on an area-uniform set).
 * Regions (by triangle centroid): suzanne ear rims (|x - cx| > 0.8 half-width),
 * eyes (the two small mesh components), brow (within 8 % of the bbox diagonal
 * of the frontmost vertex), snout (front, below the eyes); teapot spout
 * (x > 2.2), handle (x < -2.2), lid knob (y > 2.9); bunny ears (y > 0.16).
 */
import * as fs from 'node:fs';
import * as path from 'node:path';
import * as zlib from 'node:zlib';
import { parseOBJ } from '../src/mesh/obj-loader';
import { computeDistanceFieldCPU } from '../src/sdf/cpu-distance-field';
import { FEATURE_CELL, hybridSampleSet, triangleAreas, triangleCurvature, triangleDensity, triangleResidual, type SurfaceSampleOptions } from '../src/fit/surface-samples';
import { evaluateNode } from '../src/fit/chain';
import { rayMesh } from '../src/fit/dense-eval';
import { buildBvh } from '../src/sdf/bvh';
import { cameraBasis, frameBounds, rayDirection } from '../src/viz/raymarch-cpu';

const arg = (name: string, def: string) => {
  const i = process.argv.indexOf(`--${name}`);
  return i >= 0 ? process.argv[i + 1] : def;
};
const MESH = arg('mesh', 'suzanne');
const RES = Number(arg('res', '48'));
const CURV = arg('curv', '1,2').split(',').filter(Boolean).map(Number);
const FIT = arg('fit', '');
const PNG = arg('png', '');

const mesh = parseOBJ(fs.readFileSync(path.resolve(__dirname, `../public/meshes/${MESH}.obj`), 'utf-8'));
const field = computeDistanceFieldCPU(mesh, { resolution: RES });
const T = mesh.triangleCount, ix = mesh.indices, v = mesh.vertices;
const cen = (t: number, a: number) => (v[ix[t * 3] * 3 + a] + v[ix[t * 3 + 1] * 3 + a] + v[ix[t * 3 + 2] * 3 + a]) / 3;
const b = mesh.bounds;
const diag = Math.hypot(b.max.x - b.min.x, b.max.y - b.min.y, b.max.z - b.min.z);
const fb = field.bounds;
/** Feature cell as in the fit: FEATURE_CELL shell length scales (padded-volume diagonal / 32). */
const cell = FEATURE_CELL * Math.hypot(fb.max.x - fb.min.x, fb.max.y - fb.min.y, fb.max.z - fb.min.z) / 32;

/** Connected components of triangles (shared vertex indices, no welding). */
function components(): Int32Array {
  const parent = Int32Array.from({ length: v.length / 3 }, (_, i) => i);
  const find = (x: number): number => (parent[x] === x ? x : (parent[x] = find(parent[x])));
  for (let t = 0; t < T; t++) {
    const a = find(ix[t * 3]);
    for (let e = 1; e < 3; e++) { const c = find(ix[t * 3 + e]); if (c !== a) parent[c] = a; }
  }
  return Int32Array.from({ length: T }, (_, t) => find(ix[t * 3]));
}

const regions: Record<string, (t: number) => boolean> = {};
if (MESH === 'suzanne') {
  const cx = (b.min.x + b.max.x) / 2, hx = (b.max.x - b.min.x) / 2;
  regions.earRims = (t) => Math.abs(cen(t, 0) - cx) > 0.8 * hx;
  const comp = components();
  const count = new Map<number, number>();
  for (const c of comp) count.set(c, (count.get(c) ?? 0) + 1);
  const big = [...count.entries()].sort((p, q) => q[1] - p[1])[0][0];
  regions.eyes = (t) => comp[t] !== big;
  let front = 0;
  for (let i = 0; i < v.length / 3; i++) if (v[i * 3 + 2] > v[front * 3 + 2]) front = i;
  regions.brow = (t) => Math.hypot(cen(t, 0) - v[front * 3], cen(t, 1) - v[front * 3 + 1], cen(t, 2) - v[front * 3 + 2]) < 0.08 * diag;
  regions.snout = (t) => comp[t] === big && cen(t, 1) < 1.2 && cen(t, 2) > 4.3;
} else if (MESH === 'teapot') {
  regions.spout = (t) => cen(t, 0) > 2.2;
  regions.handle = (t) => cen(t, 0) < -2.2;
  regions.knob = (t) => cen(t, 1) > 2.9;
} else if (MESH === 'bunny') {
  regions.ears = (t) => cen(t, 1) > 0.16;
}
const names = Object.keys(regions);
const areas = triangleAreas(mesh);
const A = areas.reduce((p, q) => p + q, 0);
const inR = names.map((n) => Uint8Array.from({ length: T }, (_, t) => (regions[n](t) ? 1 : 0)));
const areaShare = names.map((_, k) => { let s = 0; for (let t = 0; t < T; t++) if (inR[k][t]) s += areas[t]; return s / A; });
console.log(`${MESH}: ${T} triangles; area share ${names.map((n, k) => `${n} ${(100 * areaShare[k]).toFixed(1)}%`).join(', ')}`);
const kap = triangleCurvature(mesh, cell);
const ks = [...kap].sort((p, q) => p - q);
console.log(`curvature kappa (1/length): median ${ks[T >> 1].toPrecision(3)}, p90 ${ks[Math.floor(0.9 * T)].toPrecision(3)}, p99 ${ks[Math.floor(0.99 * T)].toPrecision(3)}, max ${ks[T - 1].toPrecision(3)}`);

const W = 512, H = 384;
const bvh = buildBvh(mesh);
/** Mesh render coloured by relative density per area (density / its area mean), Lambert shaded. */
function renderDensity(rel: Float64Array, az: number): Uint8Array {
  const fr = frameBounds(mesh.bounds);
  const cam = cameraBasis({ azimuth: az, elevation: 12, distance: 2.6 }, fr.target, fr.radius);
  const out = new Uint8Array(W * H * 4);
  const L = [0.5, 0.8, 0.6].map((x) => x / Math.hypot(0.5, 0.8, 0.6));
  for (let py = 0; py < H; py++) for (let px = 0; px < W; px++) {
    const d = rayDirection(cam, W / H, ((px + 0.5) / W) * 2 - 1, 1 - ((py + 0.5) / H) * 2);
    const hit = rayMesh(bvh, cam.eye, d);
    const o = (py * W + px) * 4;
    out[o + 3] = 255;
    if (!hit) { out[o] = 30; out[o + 1] = 32; out[o + 2] = 40; continue; }
    const shade = 0.35 + 0.65 * Math.abs(hit.n[0] * L[0] + hit.n[1] * L[1] + hit.n[2] * L[2]);
    const x = Math.max(-1, Math.min(1, Math.log2(rel[hit.tri]) / 2)); // -1 .. 1 for 1/4x .. 4x
    const c = x >= 0 ? [0.75 + 0.25 * x, 0.75 - 0.6 * x, 0.75 - 0.6 * x] : [0.75 + 0.6 * x, 0.75 + 0.6 * x, 0.75 - 0.25 * x];
    for (let k = 0; k < 3; k++) out[o + k] = Math.round(255 * Math.min(1, c[k] * shade));
  }
  return out;
}

function report(label: string, o: SurfaceSampleOptions) {
  const s = hybridSampleSet(mesh, field, { seed: 1, voxelSize: (fb.max.x - fb.min.x) / RES, bounds: fb, ...o });
  let n = 0, wAll = 0;
  const c = names.map(() => 0);
  for (let i = 0; i < s.kind.length; i++) {
    if (s.kind[i] !== 0) continue;
    n++; wAll += s.weight[i];
    names.forEach((_, k) => { if (inR[k][s.triangle[i]]) c[k]++; });
  }
  console.log(`| ${MESH} | ${label} | ${n} | ${names.map((nm, k) => `${nm} ${(100 * c[k] / n).toFixed(1)}% (${(c[k] / n / areaShare[k]).toFixed(2)}x)`).join(', ')} | ${wAll.toFixed(0)} |`);
  const m = triangleDensity(areas, { ...o, curvature: (o.curvatureWeight ?? 0) > 0 ? kap : undefined }) ?? new Float64Array(T).fill(1);
  let mean = 0;
  for (let t = 0; t < T; t++) mean += (areas[t] * m[t]) / A;
  return { label, rel: m.map((x) => x / mean) };
}
console.log('| mesh | sampling | shell samples | share of shell samples per region (x area share) | sum of shell weights |');
const maps = [report('area only', {})];
for (const w of CURV) maps.push(report(`curvature ${w}`, { curvatureWeight: w }));
if (FIT) {
  const tree = JSON.parse(fs.readFileSync(FIT, 'utf-8')).tree;
  const base = hybridSampleSet(mesh, field, { seed: 1, voxelSize: (fb.max.x - fb.min.x) / RES, bounds: fb });
  const res = triangleResidual(mesh, base, evaluateNode(tree, base), cell);
  for (const w of CURV) maps.push(report(`curvature ${w} + residual ${w}`, { curvatureWeight: w, residualWeight: w, residual: res }));
  maps.push(report('residual 1', { residualWeight: 1, residual: res }));
}

function writePng(file: string, rgba: Uint8Array, w: number, h: number): void {
  const crc32 = (buf: Uint8Array) => {
    let c = ~0;
    for (let i = 0; i < buf.length; i++) { c ^= buf[i]; for (let k = 0; k < 8; k++) c = (c >>> 1) ^ (0xedb88320 & -(c & 1)); }
    return ~c >>> 0;
  };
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
if (PNG) {
  // rows = sampling configs (in the order printed), columns = front / 40 degrees
  const rows = maps.map((mp) => [renderDensity(mp.rel, 0), renderDensity(mp.rel, 40)]);
  const all = new Uint8Array(2 * W * H * rows.length * 4);
  rows.forEach((r, ri) => {
    for (let y = 0; y < H; y++) for (let c = 0; c < 2; c++) all.set(r[c].subarray(y * W * 4, (y + 1) * W * 4), ((ri * H + y) * 2 * W + c * W) * 4);
  });
  fs.mkdirSync(path.dirname(PNG), { recursive: true });
  writePng(PNG, all, 2 * W, H * rows.length);
  console.log(`wrote ${PNG} (rows: ${maps.map((m) => m.label).join(' / ')})`);
}
