/**
 * Raymarch safety of fitted trees (CPU mirror of raymarch.wgsl's march()):
 * renders each saved tree (scripts/fit-sampling-bench.ts --trees) from
 * several viewpoints and compares, per pixel,
 *
 *   - against the mesh itself (exact ray / triangle hits through a BVH):
 *     holes (mesh hit, model miss), spurious (model hit, mesh miss), depth
 *     error at common hits — the fit's geometric error as seen on screen;
 *   - against a robust trace of the same model (steps capped at `cap` vox,
 *     sign-change detection): tracer misses (robust hit, sphere trace miss
 *     within maxSteps), skips (sphere trace hit > 1 vox behind the robust
 *     hit) — errors caused by sphere tracing itself (overestimated steps or
 *     the step budget), not by the fit;
 *
 * for step factors (the shader uses 0.9) and maxSteps (the view uses 160).
 * Also the Lipschitz check: fraction of volume points where the model's
 * finite-difference |grad| > 1.01 (sphere tracing assumes |grad| <= 1).
 *
 *   npx vite-node scripts/raymarch-safety.ts -- --trees DIR --match 'suzanne-24-grid-' \
 *     [--px 96] [--robustPx 48] [--factors 1,0.9,0.8] [--steps 64,96,160,256,512]
 *
 * Prints one JSON line per tree and step factor.
 */

import * as fs from 'node:fs';
import * as path from 'node:path';
import { parseOBJ } from '../src/mesh/obj-loader';
import type { Mesh } from '../src/mesh/types';
import { buildBvh, type Bvh } from '../src/sdf/bvh';
import { computeVolumeBounds } from '../src/sdf/distance-field';
import { encodeRPN } from '../src/rpn/encode';
import type { SdfNode } from '../src/rpn/tree';
import type { V3 } from '../src/rpn/math';
import { cameraBasis, evaluateWithOwner, frameBounds, rayBox, rayDirection, DEFAULT_CAMERA } from '../src/viz/raymarch-cpu';

const arg = (name: string, def: string) => {
  const i = process.argv.indexOf(`--${name}`);
  return i >= 0 ? process.argv[i + 1] : def;
};
const dir = arg('trees', '');
const match = new RegExp(arg('match', '.'));
const PX = Number(arg('px', '96'));
const RPX = Number(arg('robustPx', '48'));
const factors = arg('factors', '1,0.9,0.8').split(',').map(Number);
const stepsList = arg('steps', '64,96,160,256,512').split(',').map(Number);
const MAXS = Math.max(...stepsList);
const CAP = Number(arg('cap', '0.5'));
const VIEWS: [number, number][] = [[35, 22], [0, 0], [90, 0], [180, 0], [270, 0], [0, 80], [-60, -30], [145, 40]];

/** Exact first ray / triangle hit through the BVH (Moller-Trumbore), or Infinity. */
function rayMesh(bvh: Bvh, mesh: Mesh, ro: V3, rd: V3, tmax: number): number {
  const v = mesh.vertices, ix = mesh.indices, B = bvh.bounds;
  const inv = [1 / rd[0], 1 / rd[1], 1 / rd[2]];
  let best = tmax;
  const stack = [0];
  while (stack.length) {
    const n = stack.pop()!;
    let t0 = 0, t1 = best;
    for (let k = 0; k < 3; k++) {
      let a = (B[n * 6 + k] - ro[k]) * inv[k], b = (B[n * 6 + 3 + k] - ro[k]) * inv[k];
      if (a > b) [a, b] = [b, a];
      if (a > t0) t0 = a;
      if (b < t1) t1 = b;
    }
    if (!(t0 <= t1)) continue;
    const c = bvh.count[n];
    if (c > 0) {
      for (let i = bvh.start[n]; i < bvh.start[n] + c; i++) {
        const t = bvh.order[i];
        const p = ix[t * 3] * 3, q = ix[t * 3 + 1] * 3, r = ix[t * 3 + 2] * 3;
        const e1 = [v[q] - v[p], v[q + 1] - v[p + 1], v[q + 2] - v[p + 2]];
        const e2 = [v[r] - v[p], v[r + 1] - v[p + 1], v[r + 2] - v[p + 2]];
        const h = [rd[1] * e2[2] - rd[2] * e2[1], rd[2] * e2[0] - rd[0] * e2[2], rd[0] * e2[1] - rd[1] * e2[0]];
        const det = e1[0] * h[0] + e1[1] * h[1] + e1[2] * h[2];
        if (Math.abs(det) < 1e-14) continue;
        const f = 1 / det;
        const s = [ro[0] - v[p], ro[1] - v[p + 1], ro[2] - v[p + 2]];
        const u = f * (s[0] * h[0] + s[1] * h[1] + s[2] * h[2]);
        if (u < 0 || u > 1) continue;
        const qq = [s[1] * e1[2] - s[2] * e1[1], s[2] * e1[0] - s[0] * e1[2], s[0] * e1[1] - s[1] * e1[0]];
        const w = f * (rd[0] * qq[0] + rd[1] * qq[1] + rd[2] * qq[2]);
        if (w < 0 || u + w > 1) continue;
        const tt = f * (e2[0] * qq[0] + e2[1] * qq[1] + e2[2] * qq[2]);
        if (tt > 1e-9 && tt < best) best = tt;
      }
    } else {
      stack.push(bvh.right[n], n + 1);
    }
  }
  return best < tmax ? best : Infinity;
}

type Prog = ReturnType<typeof encodeRPN>;
const sdf = (prog: Prog, p: V3) => evaluateWithOwner(prog, p).d;

/** Sphere trace as in raymarch.wgsl; returns hit t and the step count (Infinity / MAXS+1 on a miss). */
function sphereTrace(prog: Prog, ro: V3, rd: V3, range: [number, number], px: number, radius: number, factor: number): { t: number; steps: number } {
  let t = range[0];
  if (!(range[0] < range[1])) return { t: Infinity, steps: 0 };
  for (let i = 0; i < MAXS; i++) {
    const d = sdf(prog, [ro[0] + rd[0] * t, ro[1] + rd[1] * t, ro[2] + rd[2] * t]);
    if (!(Math.abs(d) < 1e30)) return { t: Infinity, steps: i + 1 };
    const eps = Math.max(px * t * 0.5, radius * 1e-4);
    if (d < eps) return { t, steps: i + 1 };
    t += d * factor;
    if (t > range[1]) return { t: Infinity, steps: i + 1 };
  }
  return { t: Infinity, steps: MAXS + 1 };
}

/** Robust model hit: steps capped at `cap`, first point with d < eps (or a sign change, bisected). */
function robustTrace(prog: Prog, ro: V3, rd: V3, range: [number, number], px: number, radius: number, cap: number): number {
  let t = range[0];
  if (!(range[0] < range[1])) return Infinity;
  let prevT = t;
  for (let i = 0; i < 100000 && t <= range[1]; i++) {
    const d = sdf(prog, [ro[0] + rd[0] * t, ro[1] + rd[1] * t, ro[2] + rd[2] * t]);
    const eps = Math.max(px * t * 0.5, radius * 1e-4);
    if (d < eps) {
      if (d < 0 && i > 0) {
        let a = prevT, b = t;
        for (let k = 0; k < 30; k++) {
          const m = (a + b) / 2;
          if (sdf(prog, [ro[0] + rd[0] * m, ro[1] + rd[1] * m, ro[2] + rd[2] * m]) < 0) b = m; else a = m;
        }
        return b;
      }
      return t;
    }
    prevT = t;
    t += Math.min(Math.max(d, 0) * 0.9, cap);
  }
  return Infinity;
}

const files = fs.readdirSync(dir).filter((f) => f.endsWith('.json') && match.test(f)).sort();
const meshCache = new Map<string, { mesh: Mesh; bvh: Bvh; ref: Map<number, Float64Array> }>();
const r4 = (x: number) => +x.toFixed(4);
for (const f of files) {
  const name = f.split('-')[0];
  if (!meshCache.has(name)) {
    const mesh = parseOBJ(fs.readFileSync(path.resolve(__dirname, `../public/meshes/${name}.obj`), 'utf-8'));
    meshCache.set(name, { mesh, bvh: buildBvh(mesh), ref: new Map() });
  }
  const { mesh, bvh, ref } = meshCache.get(name)!;
  const vol = computeVolumeBounds(mesh.bounds, { resolution: 32, padding: 0.1 });
  const bounds = vol.bounds, vox = vol.voxelSize;
  const { target, radius } = frameBounds(mesh.bounds);
  const tree: SdfNode = JSON.parse(fs.readFileSync(path.join(dir, f), 'utf-8'));
  const prog = encodeRPN(tree);

  const meshHits = (res: number): Float64Array => {
    if (ref.has(res)) return ref.get(res)!;
    const out = new Float64Array(VIEWS.length * res * res);
    VIEWS.forEach(([az, el], vi) => {
      const b = cameraBasis({ ...DEFAULT_CAMERA, azimuth: az, elevation: el }, target, radius);
      for (let y = 0; y < res; y++) for (let x = 0; x < res; x++) {
        const rd = rayDirection(b, 1, ((x + 0.5) / res) * 2 - 1, 1 - ((y + 0.5) / res) * 2);
        const rg = rayBox(b.eye, rd, bounds);
        out[(vi * res + y) * res + x] = rg[0] < rg[1] ? rayMesh(bvh, mesh, b.eye, rd, rg[1]) : Infinity;
        if (out[(vi * res + y) * res + x] < rg[0]) out[(vi * res + y) * res + x] = Infinity;
      }
    });
    ref.set(res, out);
    return out;
  };
  const mh = meshHits(PX), mhR = meshHits(RPX);

  // robust model trace at RPX
  const robust = new Float64Array(VIEWS.length * RPX * RPX);
  VIEWS.forEach(([az, el], vi) => {
    const b = cameraBasis({ ...DEFAULT_CAMERA, azimuth: az, elevation: el }, target, radius);
    const pxs = (2 * b.fovScale) / RPX;
    for (let y = 0; y < RPX; y++) for (let x = 0; x < RPX; x++) {
      const rd = rayDirection(b, 1, ((x + 0.5) / RPX) * 2 - 1, 1 - ((y + 0.5) / RPX) * 2);
      robust[(vi * RPX + y) * RPX + x] = robustTrace(prog, b.eye, rd, rayBox(b.eye, rd, bounds), pxs, radius, CAP * vox);
    }
  });

  // Lipschitz check at jittered volume points
  let lipBad = 0, lipMax = 0;
  const LN = 4000, h = 1e-3 * vox;
  let seed = 12345;
  const rnd = () => ((seed = (seed * 1103515245 + 12345) >>> 0) / 4294967296);
  for (let i = 0; i < LN; i++) {
    const p: V3 = [0, 1, 2].map((k) => {
      const lo = [bounds.min.x, bounds.min.y, bounds.min.z][k], hi = [bounds.max.x, bounds.max.y, bounds.max.z][k];
      return lo + rnd() * (hi - lo);
    }) as V3;
    const g = [0, 1, 2].map((k) => {
      const a: V3 = [...p] as V3, c: V3 = [...p] as V3;
      a[k] += h; c[k] -= h;
      return (sdf(prog, a) - sdf(prog, c)) / (2 * h);
    });
    const l = Math.hypot(...g);
    if (l > 1.01) lipBad++;
    lipMax = Math.max(lipMax, l);
  }

  for (const factor of factors) {
    const hitT = new Float64Array(VIEWS.length * PX * PX), steps = new Int32Array(VIEWS.length * PX * PX);
    const hitR = new Float64Array(VIEWS.length * RPX * RPX), stepsR = new Int32Array(VIEWS.length * RPX * RPX);
    for (const [res, T, S] of [[PX, hitT, steps], [RPX, hitR, stepsR]] as const) {
      VIEWS.forEach(([az, el], vi) => {
        const b = cameraBasis({ ...DEFAULT_CAMERA, azimuth: az, elevation: el }, target, radius);
        const pxs = (2 * b.fovScale) / res;
        for (let y = 0; y < res; y++) for (let x = 0; x < res; x++) {
          const rd = rayDirection(b, 1, ((x + 0.5) / res) * 2 - 1, 1 - ((y + 0.5) / res) * 2);
          const s = sphereTrace(prog, b.eye, rd, rayBox(b.eye, rd, bounds), pxs, radius, factor);
          T[(vi * res + y) * res + x] = s.t; S[(vi * res + y) * res + x] = s.steps;
        }
      });
    }
    const bySteps: Record<string, unknown> = {};
    for (const ms of stepsList) {
      // vs mesh
      let meshHit = 0, holes = 0, spurious = 0, both = 0, dsum = 0, dbig = 0, stepSum = 0, inBox = 0, exhausted = 0;
      for (let i = 0; i < hitT.length; i++) {
        const hit = hitT[i] < Infinity && steps[i] <= ms, m = mh[i] < Infinity;
        if (steps[i] > 0) { inBox++; stepSum += Math.min(steps[i], ms); if (steps[i] > ms) exhausted++; }
        if (m) meshHit++;
        if (m && !hit) holes++;
        if (!m && hit) spurious++;
        if (m && hit) { both++; const e = Math.abs(hitT[i] - mh[i]) / vox; dsum += e; if (e > 1) dbig++; }
      }
      // vs robust trace of the same model
      let robHit = 0, tMiss = 0, tSkip = 0, tSpur = 0, robHoles = 0, meshHitR = 0;
      for (let i = 0; i < hitR.length; i++) {
        const hit = hitR[i] < Infinity && stepsR[i] <= ms, r = robust[i] < Infinity;
        if (r) robHit++;
        if (r && !hit) tMiss++;
        if (!r && hit) tSpur++;
        if (r && hit && hitR[i] - robust[i] > vox) tSkip++;
        if (mhR[i] < Infinity) { meshHitR++; if (!r) robHoles++; }
      }
      bySteps[ms] = {
        holes: r4(holes / meshHit), spurious: r4(spurious / meshHit), depthErrVox: r4(dsum / (both || 1)), depthBig: r4(dbig / (both || 1)),
        meanSteps: +(stepSum / (inBox || 1)).toFixed(1), exhausted: r4(exhausted / (inBox || 1)),
        tracerMiss: r4(tMiss / (robHit || 1)), tracerSkip: r4(tSkip / (robHit || 1)), tracerSpurious: tSpur, robustHoles: r4(robHoles / (meshHitR || 1)),
      };
    }
    console.log(JSON.stringify({ tree: f.replace(/\.json$/, ''), factor, lipBad: r4(lipBad / LN), lipMax: r4(lipMax), steps: bySteps }));
  }
}
process.exit(0);
