/**
 * Residual map of a saved fit (RESEARCH.md 2026-11-29 "feature fits"): ray-traces the mesh (CPU, BVH)
 * and colours each hit by the fit's signed distance there, in vox32 units: blue = the fit is missing
 * material (f > 0 at the mesh surface), red = the fit bulges out (f < 0); white = within 0.1 vox.
 * Also prints the mean |f| per coarse screen region (front view, 4 x 4 tiles over the mesh bounds).
 *
 *   npx vite-node scripts/fit-residual-map.ts -- --mesh suzanne --fit build/feat/x/a-s1.json --out build/feat/x/a-s1-res.png
 */
import * as fs from 'node:fs';
import * as path from 'node:path';
import * as zlib from 'node:zlib';
import { parseOBJ } from '../src/mesh/obj-loader';
import { rayMesh } from '../src/fit/dense-eval';
import { buildBvh } from '../src/sdf/bvh';
import { cameraBasis, frameBounds, rayDirection } from '../src/viz/raymarch-cpu';
import { evaluateNode } from '../src/fit/chain';

const arg = (name: string, def: string) => {
  const i = process.argv.indexOf(`--${name}`);
  return i >= 0 ? process.argv[i + 1] : def;
};
const MESH = arg('mesh', 'suzanne');
const FIT = arg('fit', '');
const OUT = arg('out', 'build/feat/res.png');
const SCALE = Number(arg('scale', '1.5'));
// --normal: colour by the angle between the fit's gradient and the mesh face normal (white < 15 deg, red at 60+)
const NORMAL = process.argv.includes('--normal');
const W = 512, H = 384;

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

const mesh = parseOBJ(fs.readFileSync(path.resolve(__dirname, `../public/meshes/${MESH}.obj`), 'utf-8'));
const fit = JSON.parse(fs.readFileSync(FIT, 'utf-8'));
const b = mesh.bounds;
const vox32 = Math.max(b.max.x - b.min.x, b.max.y - b.min.y, b.max.z - b.min.z) / 32;
const bvh = buildBvh(mesh);
const fr = frameBounds(mesh.bounds);
const out = new Uint8Array(2 * W * H * 4);
for (const [vi, az] of [0, 40].entries()) {
  const cam = cameraBasis({ azimuth: az, elevation: 12, distance: 2.6 }, fr.target, fr.radius);
  const hits: { px: number; py: number; shade: number; n: number[] }[] = [];
  const pts = { x: [] as number[], y: [] as number[], z: [] as number[] };
  for (let py = 0; py < H; py++) for (let px = 0; px < W; px++) {
    const d = rayDirection(cam, W / H, ((px + 0.5) / W) * 2 - 1, 1 - ((py + 0.5) / H) * 2);
    const hit = rayMesh(bvh, cam.eye, d);
    const o = (py * 2 * W + vi * W + px) * 4;
    if (!hit) { out[o] = 30; out[o + 1] = 34; out[o + 2] = 44; out[o + 3] = 255; continue; }
    const l = Math.hypot(...hit.n) || 1;
    // (face normal oriented toward the camera)
    const sgn = hit.n[0] * d[0] + hit.n[1] * d[1] + hit.n[2] * d[2] > 0 ? -1 / l : 1 / l;
    hits.push({ px, py, shade: 0.55 + 0.45 * Math.abs((hit.n[0] * 0.5 + hit.n[1] * 0.8 + hit.n[2] * 0.6) / (l * 1.118)), n: hit.n.map((v: number) => v * sgn) });
    pts.x.push(cam.eye[0] + hit.t * d[0]); pts.y.push(cam.eye[1] + hit.t * d[1]); pts.z.push(cam.eye[2] + hit.t * d[2]);
  }
  const P = { x: Float64Array.from(pts.x), y: Float64Array.from(pts.y), z: Float64Array.from(pts.z) };
  const f = evaluateNode(fit.tree, P);
  // fit gradient by central differences (step 0.25 vox32)
  const hs = 0.25 * vox32;
  const sh = (ax: 'x' | 'y' | 'z', s: number) => evaluateNode(fit.tree, { ...P, [ax]: P[ax].map((v) => v + s) });
  const G = NORMAL ? (['x', 'y', 'z'] as const).map((ax) => { const a = sh(ax, hs), b2 = sh(ax, -hs); return a.map((v, i) => v - b2[i]); }) : null;
  const angles: number[] = [];
  const tiles = new Float64Array(16), cnt = new Float64Array(16);
  hits.forEach((h, i) => {
    let r = f[i] / vox32;
    let c: number[];
    if (G) {
      const g = [G[0][i], G[1][i], G[2][i]], gl = Math.hypot(...g) || 1;
      const ang = (Math.acos(Math.max(-1, Math.min(1, (g[0] * h.n[0] + g[1] * h.n[1] + g[2] * h.n[2]) / gl))) * 180) / Math.PI;
      angles.push(ang);
      r = ang;
      const t = Math.max(0, Math.min(1, (ang - 15) / 45));
      c = [1, 1 - t, 1 - t];
    } else {
      const t = Math.max(-1, Math.min(1, r / SCALE));
      c = Math.abs(r) < 0.1 ? [1, 1, 1] : t > 0 ? [1 - t, 1 - 0.6 * t, 1] : [1, 1 + t, 1 + t];
    }
    const o = (h.py * 2 * W + vi * W + h.px) * 4;
    for (let k = 0; k < 3; k++) out[o + k] = Math.round(255 * c[k] * h.shade);
    out[o + 3] = 255;
    const ti = Math.min(3, Math.floor((4 * h.py) / H)) * 4 + Math.min(3, Math.floor((4 * h.px) / W));
    tiles[ti] += Math.abs(r); cnt[ti]++;
  });
  if (vi === 0) {
    if (G) { const a = [...angles].sort((x, y) => x - y); console.log(`front normal angle mean ${(a.reduce((x, y) => x + y, 0) / a.length).toFixed(1)} p90 ${a[Math.floor(0.9 * a.length)].toFixed(1)} deg`); }
    console.log(`front mean ${G ? 'normal angle (deg)' : '|f| (vox32)'} per tile (rows top to bottom):`);
    for (let r = 0; r < 4; r++) console.log(Array.from({ length: 4 }, (_, c) => (cnt[r * 4 + c] ? (tiles[r * 4 + c] / cnt[r * 4 + c]).toFixed(2) : '  - ')).join(' '));
  }
}
writePng(OUT, out, 2 * W, H);
console.log(`wrote ${OUT}`);
