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
import { makeEvaluator } from './chain-eval';
import { parameterize } from './params';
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
