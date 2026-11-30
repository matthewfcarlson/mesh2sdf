/**
 * Roughness of a fitted tree on a small probe of near-surface sample points
 * (RESEARCH.md 2026-11-29 "clean fits"), used as an add-on to the selection
 * score of the greedy extension (FitOptions.roughnessWeight):
 *
 *   curvature k(p)   Laplacian of the tree's distance at p (6 central second
 *                    differences, step `h`), times the voxel size (so in 1/vox)
 *   roughness        mean over the probe of |k(p) - mean k of its K nearest
 *                    probe neighbours|: local curvature variation, high for
 *                    lumps, creases, slivers and box edges, ~0 for smooth
 *                    patches (also curved ones)
 *
 * Forward evaluations only (7 per probe point), so it needs no backward pass.
 */

import type { SdfNode } from '../rpn/tree';
import { makeEvaluator, type Evaluator } from './chain-eval';
import { parameterize, type Parameterization } from './params';
import type { PointSet } from './program';
import { makeRng, type SampleSet } from './samples';

export interface RoughnessProbe {
  /** 7 n points: the probe points, then +x, -x, +y, -y, +z, -z shifted copies */
  points: PointSet;
  n: number;
  /** K nearest probe neighbours of each probe point */
  neighbours: Int32Array;
  K: number;
  /** Finite-difference step (world) and the voxel size (curvature unit) */
  h: number;
  vs: number;
}

export interface RoughnessProbeOptions {
  /** Probe points (default 384) */
  count?: number;
  /** Only samples with |ref| <= this many voxels (default 0.5) */
  bandVox?: number;
  /** Finite-difference step, voxels (default 1) */
  stepVox?: number;
  /** Neighbours of the local mean (default 8) */
  neighbours?: number;
  seed?: number;
}

/** Probe of near-surface samples of `samples` (random subset, seeded). */
export function makeRoughnessProbe(samples: SampleSet, vs: number, options: RoughnessProbeOptions = {}): RoughnessProbe {
  const band = (options.bandVox ?? 0.5) * vs;
  const near: number[] = [];
  for (let i = 0; i < samples.ref.length; i++) if (Math.abs(samples.ref[i]) <= band) near.push(i);
  const rng = makeRng(options.seed ?? 3);
  for (let i = near.length - 1; i > 0; i--) { const j = Math.floor(rng() * (i + 1)); [near[i], near[j]] = [near[j], near[i]]; }
  const pick = near.slice(0, Math.max(0, options.count ?? 384));
  const n = pick.length, h = (options.stepVox ?? 1) * vs;
  const points = { x: new Float64Array(7 * n), y: new Float64Array(7 * n), z: new Float64Array(7 * n) };
  pick.forEach((s, i) => {
    for (let k = 0; k < 7; k++) {
      const a = k === 0 ? -1 : (k - 1) >> 1, d = k === 0 ? 0 : k % 2 ? h : -h;
      points.x[k * n + i] = samples.x[s] + (a === 0 ? d : 0);
      points.y[k * n + i] = samples.y[s] + (a === 1 ? d : 0);
      points.z[k * n + i] = samples.z[s] + (a === 2 ? d : 0);
    }
  });
  const K = Math.max(1, Math.min(options.neighbours ?? 8, n - 1));
  const neighbours = new Int32Array(n * K).fill(-1);
  const bd = new Float64Array(K);
  for (let i = 0; i < n; i++) {
    bd.fill(Infinity);
    for (let j = 0; j < n; j++) {
      if (j === i) continue;
      const d = (points.x[i] - points.x[j]) ** 2 + (points.y[i] - points.y[j]) ** 2 + (points.z[i] - points.z[j]) ** 2;
      if (d >= bd[K - 1]) continue;
      let m = K - 1;
      while (m > 0 && bd[m - 1] > d) { bd[m] = bd[m - 1]; neighbours[i * K + m] = neighbours[i * K + m - 1]; m--; }
      bd[m] = d; neighbours[i * K + m] = j;
    }
  }
  return { points, n, neighbours, K, h, vs };
}

/** Curvature (Laplacian x vs) of `tree` at the probe points. */
export function probeCurvature(tree: SdfNode, probe: RoughnessProbe): Float64Array {
  const { param, raw } = parameterize(tree);
  const v = makeEvaluator(param, probe.points).forward(raw);
  const n = probe.n, k = new Float64Array(n), s = probe.vs / (probe.h * probe.h);
  for (let i = 0; i < n; i++) {
    let l = -6 * v[i];
    for (let j = 1; j < 7; j++) l += v[j * n + i];
    k[i] = l * s;
  }
  return k;
}

/** Mean local curvature variation of `tree` on the probe (see the file comment); 0 for an empty probe. */
export function treeRoughness(tree: SdfNode, probe: RoughnessProbe): number {
  if (!probe.n) return 0;
  const k = probeCurvature(tree, probe);
  let tot = 0;
  for (let i = 0; i < probe.n; i++) {
    let s = 0, c = 0;
    for (let j = 0; j < probe.K; j++) { const o = probe.neighbours[i * probe.K + j]; if (o >= 0) { s += k[o]; c++; } }
    tot += Math.abs(k[i] - (c ? s / c : k[i]));
  }
  return tot / probe.n;
}

/**
 * Roughness as a differentiable loss term (FitOptions.roughnessPolish):
 * weight * mean_i rho(k_i - mean k of i's neighbours) on a probe, with the
 * smooth absolute value rho(x) = sqrt(x^2 + eps^2) - eps (eps `ROUGH_EPS`,
 * curvature units 1/vox). k is linear in the 7 n probe values, so the
 * gradient is one vjp of the evaluator with per-point seeds.
 */
export const ROUGH_EPS = 0.05;

export class RoughnessObjective {
  private ev: Evaluator;
  private seed: Float64Array;
  private tmp: Float64Array;
  private dk: Float64Array;

  /** `weight` multiplies the mean roughness (distance^2 units: pass w * vs^2). */
  constructor(param: Parameterization, private probe: RoughnessProbe, private weight: number) {
    this.ev = makeEvaluator(param, probe.points);
    this.seed = new Float64Array(7 * probe.n);
    this.tmp = new Float64Array(param.size);
    this.dk = new Float64Array(probe.n);
  }

  /** weight * smoothed roughness at raw; adds its gradient into `grad` when given. */
  lossAndGrad(raw: ArrayLike<number>, grad?: Float64Array): number {
    const { n, K, neighbours } = this.probe;
    if (!n) return 0;
    const v = this.ev.forward(raw);
    const s = this.probe.vs / (this.probe.h * this.probe.h);
    const k = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      let l = -6 * v[i];
      for (let j = 1; j < 7; j++) l += v[j * n + i];
      k[i] = l * s;
    }
    const dk = this.dk.fill(0);
    let tot = 0;
    for (let i = 0; i < n; i++) {
      let sum = 0, c = 0;
      for (let j = 0; j < K; j++) { const o = neighbours[i * K + j]; if (o >= 0) { sum += k[o]; c++; } }
      if (!c) continue;
      const r = k[i] - sum / c;
      const q = Math.sqrt(r * r + ROUGH_EPS * ROUGH_EPS);
      tot += q - ROUGH_EPS;
      if (!grad) continue;
      const d = r / q / n;
      dk[i] += d;
      for (let j = 0; j < K; j++) { const o = neighbours[i * K + j]; if (o >= 0) dk[o] -= d / c; }
    }
    if (grad) {
      const sd = this.seed;
      for (let i = 0; i < n; i++) {
        const g = this.weight * s * dk[i];
        sd[i] = -6 * g;
        for (let j = 1; j < 7; j++) sd[j * n + i] = g;
      }
      this.ev.vjp(raw, sd, this.tmp);
      for (let j = 0; j < grad.length; j++) grad[j] += this.tmp[j];
    }
    return (this.weight * tot) / n;
  }
}

/**
 * Inside components (6-connected, values < 0) of a lattice of R^3 values in
 * x-fastest order, counting only those with at least `minFraction` of the
 * inside count (the significant-component rule of evaluateQuality).
 */
export function insideComponents(values: ArrayLike<number>, R: number, minFraction = 0.002): number {
  const NN = R * R * R;
  const label = new Int32Array(NN).fill(-1);
  const queue = new Int32Array(NN);
  const sizes: number[] = [];
  let total = 0;
  for (let s0 = 0; s0 < NN; s0++) {
    if (!(values[s0] < 0) || label[s0] >= 0) continue;
    let head = 0, tail = 0;
    queue[tail++] = s0; label[s0] = sizes.length;
    while (head < tail) {
      const o = queue[head++];
      const i = o % R, j = Math.floor(o / R) % R, k = Math.floor(o / (R * R));
      const nbs = [i > 0 ? o - 1 : -1, i < R - 1 ? o + 1 : -1, j > 0 ? o - R : -1, j < R - 1 ? o + R : -1, k > 0 ? o - R * R : -1, k < R - 1 ? o + R * R : -1];
      for (const q of nbs) if (q >= 0 && values[q] < 0 && label[q] < 0) { label[q] = sizes.length; queue[tail++] = q; }
    }
    sizes.push(tail);
    total += tail;
  }
  return sizes.filter((s) => s >= minFraction * total).length;
}

/** Quantile `q` of |model - ref| over the samples with |ref| <= band. */
export function nearSurfaceErrorQuantile(model: ArrayLike<number>, samples: SampleSet, band: number, q = 0.99): number {
  const e: number[] = [];
  for (let i = 0; i < samples.ref.length; i++) if (Math.abs(samples.ref[i]) <= band) e.push(Math.abs(model[i] - samples.ref[i]));
  if (!e.length) return 0;
  e.sort((a, b) => a - b);
  return e[Math.min(e.length - 1, Math.floor(q * e.length))];
}
