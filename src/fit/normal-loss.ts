/**
 * Normal-aware loss terms over near-surface samples (RESEARCH.md, option B).
 *
 *   normal   Ln = sum_i w_i (1 - dot(n_ref_i, g_i / |g_i|)) / sum_i w_i
 *   eikonal  Le = sum_i w_i (|g_i| - 1)^2 / sum_i w_i
 *
 * g_i is the candidate's spatial gradient at sample i from finite differences
 * with step h. The shifted point sets (p +/- h e_k, and p itself) each get
 * their own BatchEvaluator, and the parameter gradient is the exact
 * derivative of this discretized loss: dL/dg is chained through the
 * difference stencil into per-point seeds and pulled back with
 * BatchEvaluator.vjp.
 *
 * Creases: where the candidate has a crease within h of a sample (a box edge,
 * a union seam, or the inner medial planes of a box, which on symmetric grids
 * pass exactly through voxel centres where the reference normal is one of
 * several equally valid face normals) the central difference averages the two
 * sides and matches neither. With `creaseRobust` (default) each sample uses
 * the best of the central stencil and the 8 per-axis forward/backward
 * combinations, i.e. it asks whether *some* one-sided gradient of the
 * candidate matches the reference. Away from creases all stencils agree up to
 * O(h * curvature), so this only changes the loss near creases. Like min/max
 * in the SDF itself, the selection is differentiable almost everywhere.
 */

import { BatchEvaluator, type CompiledProgram, type PointSet } from './program';
import { gridPoints, makeRng, referenceNormals, voxelSizeOf, type ReferenceField, type SampleSet } from './samples';

export interface NormalTermOptions {
  /** Multiplier of Ln in the objective (distance^2 units, like the distance loss) */
  weight: number;
  /** Multiplier of Le in the objective (distance^2 units); default 0 */
  eikonalWeight?: number;
  /** Only samples with |ref| <= band contribute */
  band: number;
  /** Finite-difference step (distance units) */
  h: number;
  /** Best-of-stencils selection near candidate creases (see above); default true */
  creaseRobust?: boolean;
  /** Random subset of at most this many near-surface samples; default all */
  maxSamples?: number;
  seed?: number;
}

/** Below this gradient length the direction is undefined. */
const MIN_GRAD = 1e-9;

/** Sample normals from `normals` (3 per voxel) by sample voxel index, in place. */
export function attachNormals(samples: SampleSet, normals: Float32Array): SampleSet {
  const n = samples.index.length;
  samples.nx = new Float64Array(n); samples.ny = new Float64Array(n); samples.nz = new Float64Array(n);
  for (let k = 0; k < n; k++) {
    const o = samples.index[k] * 3;
    samples.nx[k] = normals[o]; samples.ny[k] = normals[o + 1]; samples.nz[k] = normals[o + 2];
  }
  return samples;
}

/** Shifted copies of a point set: order +x, -x, +y, -y, +z, -z. */
function shiftedPoints(p: PointSet, h: number): PointSet[] {
  const out: PointSet[] = [];
  for (let axis = 0; axis < 3; axis++)
    for (const s of [h, -h]) {
      const q = { x: Float64Array.from(p.x), y: Float64Array.from(p.y), z: Float64Array.from(p.z) };
      const c = axis === 0 ? q.x : axis === 1 ? q.y : q.z;
      for (let i = 0; i < c.length; i++) c[i] += s;
      out.push(q);
    }
  return out;
}

/**
 * Per-axis stencils as weights on (f(p + h e), f(p - h e), f(p)), times 1/h:
 * central, forward, backward.
 */
const STENCILS: [number, number, number][] = [[0.5, -0.5, 0], [1, 0, -1], [0, -1, 1]];
/** Stencil index per axis: all central, or any one-sided combination. */
const COMBOS: [number, number, number][] = [[0, 0, 0]];
for (let a = 1; a < 3; a++) for (let b = 1; b < 3; b++) for (let c = 1; c < 3; c++) COMBOS.push([a, b, c]);

export class NormalObjective {
  /** Number of contributing samples */
  readonly n: number;
  /** +x, -x, +y, -y, +z, -z, then (creaseRobust) the unshifted points */
  private evs: BatchEvaluator[];
  private nx: Float64Array;
  private ny: Float64Array;
  private nz: Float64Array;
  private w: Float64Array;
  private seeds: Float64Array[];
  private tmp: Float64Array;
  private combos: [number, number, number][];

  constructor(prog: CompiledProgram, samples: SampleSet, private opts: NormalTermOptions) {
    if (!samples.nx || !samples.ny || !samples.nz) throw new Error('NormalObjective: samples have no reference normals');
    let keep: number[] = [];
    for (let i = 0; i < samples.ref.length; i++) {
      const l = Math.hypot(samples.nx[i], samples.ny[i], samples.nz[i]);
      if (Math.abs(samples.ref[i]) <= opts.band && l > 0.5) keep.push(i);
    }
    const max = opts.maxSamples ?? Infinity;
    if (keep.length > max) {
      const rng = makeRng(opts.seed ?? 11);
      for (let i = keep.length - 1; i > 0; i--) {
        const j = Math.floor(rng() * (i + 1));
        [keep[i], keep[j]] = [keep[j], keep[i]];
      }
      keep = keep.slice(0, max).sort((a, b) => a - b);
    }
    const n = (this.n = keep.length);
    const pick = (a: Float64Array) => Float64Array.from(keep, (i) => a[i]);
    const pts = { x: pick(samples.x), y: pick(samples.y), z: pick(samples.z) };
    this.nx = pick(samples.nx); this.ny = pick(samples.ny); this.nz = pick(samples.nz);
    const w = pick(samples.weight);
    let ws = 0;
    for (let i = 0; i < n; i++) ws += w[i];
    if (ws > 0) for (let i = 0; i < n; i++) w[i] /= ws;
    this.w = w;
    const robust = opts.creaseRobust ?? true;
    this.combos = robust ? COMBOS : [COMBOS[0]];
    this.evs = [...shiftedPoints(pts, opts.h), ...(robust ? [pts] : [])].map((p) => new BatchEvaluator(prog, p));
    this.seeds = this.evs.map(() => new Float64Array(n));
    this.tmp = new Float64Array(prog.param.size);
  }

  /** Unweighted terms { normal: Ln, eikonal: Le } at raw parameters (stencils chosen with the options' weights). */
  terms(raw: ArrayLike<number>): { normal: number; eikonal: number } {
    return this.run(raw, undefined);
  }

  /**
   * weight * Ln + eikonalWeight * Le (options' weights) and, if `grad` is
   * given, its gradient w.r.t. raw parameters *added* into grad.
   */
  lossAndGrad(raw: ArrayLike<number>, grad?: Float64Array): number {
    const { normal, eikonal } = this.run(raw, grad);
    return this.opts.weight * normal + (this.opts.eikonalWeight ?? 0) * eikonal;
  }

  private run(raw: ArrayLike<number>, grad: Float64Array | undefined) {
    const N = this.n;
    if (N === 0) return { normal: 0, eikonal: 0 };
    const wn = this.opts.weight, we = this.opts.eikonalWeight ?? 0;
    const f = this.evs.map((e) => e.forward(raw));
    const f0 = f[6];
    const invh = 1 / this.opts.h;
    const { nx, ny, nz, w, seeds, combos } = this;
    // A sign-safe cost for choosing the stencil even when both weights are 0
    const cn = wn > 0 || we > 0 ? wn : 1;
    let Ln = 0, Le = 0;
    const g = [0, 0, 0];
    for (let i = 0; i < N; i++) {
      let best = Infinity, bc = combos[0], bL = 0, bCos = 0, bx = 0, by = 0, bz = 0;
      for (const cmb of combos) {
        for (let a = 0; a < 3; a++) {
          const s = STENCILS[cmb[a]];
          g[a] = (s[0] * f[2 * a][i] + s[1] * f[2 * a + 1][i] + (s[2] ? s[2] * f0[i] : 0)) * invh;
        }
        const L = Math.sqrt(g[0] * g[0] + g[1] * g[1] + g[2] * g[2]);
        const c = L > MIN_GRAD ? (nx[i] * g[0] + ny[i] * g[1] + nz[i] * g[2]) / L : 0;
        const cost = cn * (1 - c) + we * (L - 1) * (L - 1);
        if (cost < best) {
          best = cost; bc = cmb; bL = L; bCos = c; bx = g[0]; by = g[1]; bz = g[2];
        }
      }
      Ln += w[i] * (1 - bCos);
      Le += w[i] * (bL - 1) * (bL - 1);
      if (!grad) continue;
      let dg0 = 0, dg1 = 0, dg2 = 0;
      if (bL > MIN_GRAD) {
        // d(1 - n.u)/dg = -(n - (n.u) u) / |g| ;  d(|g| - 1)^2/dg = 2 (|g| - 1) u
        const ux = bx / bL, uy = by / bL, uz = bz / bL;
        const a = (-wn * w[i]) / bL, b = 2 * we * w[i] * (bL - 1);
        dg0 = a * (nx[i] - bCos * ux) + b * ux;
        dg1 = a * (ny[i] - bCos * uy) + b * uy;
        dg2 = a * (nz[i] - bCos * uz) + b * uz;
      }
      if (f0) seeds[6][i] = 0;
      const dg = [dg0, dg1, dg2];
      for (let a = 0; a < 3; a++) {
        const s = STENCILS[bc[a]], d = dg[a] * invh;
        seeds[2 * a][i] = s[0] * d;
        seeds[2 * a + 1][i] = s[1] * d;
        if (f0) seeds[6][i] += s[2] * d;
      }
    }
    if (grad) {
      for (let k = 0; k < this.evs.length; k++) {
        // forward() above left every evaluator's state at `raw`
        this.evs[k].vjp(raw, seeds[k], this.tmp);
        for (let j = 0; j < grad.length; j++) grad[j] += this.tmp[j];
      }
    }
    return { normal: Ln, eikonal: Le };
  }
}

export interface NormalErrorStats {
  /** Near-surface voxels compared */
  count: number;
  /** Mean of 1 - dot(n_ref, n_cand) */
  mean1mCos: number;
  meanAngleDeg: number;
  p95AngleDeg: number;
  maxAngleDeg: number;
}

/**
 * Angle between the reference normals and a candidate's gradient at every
 * voxel with |ref| <= band (default 1 voxel). The candidate gradient is
 * taken by differences with a tiny step (1e-3 voxel), i.e. essentially
 * analytic. Where the candidate has a crease within that step (e.g. a voxel
 * centre exactly on a box's inner diagonal, common on symmetric grids) the
 * gradient is set-valued; each axis then may use its forward or backward
 * difference (or the central one), and the best-matching combination counts.
 * `evaluate` maps a point set to candidate distances (e.g. a BatchEvaluator).
 */
export function normalErrorOnField(
  field: ReferenceField,
  evaluate: (p: PointSet) => ArrayLike<number>,
  band = voxelSizeOf(field)
): NormalErrorStats {
  const vs = voxelSizeOf(field), h = 1e-3 * vs;
  const normals = referenceNormals(field);
  const all = gridPoints(field);
  const keep: number[] = [];
  for (let i = 0; i < field.data.length; i++) if (Math.abs(field.data[i]) <= band) keep.push(i);
  const pts = {
    x: Float64Array.from(keep, (i) => all.x[i]),
    y: Float64Array.from(keep, (i) => all.y[i]),
    z: Float64Array.from(keep, (i) => all.z[i]),
  };
  const f0 = Float64Array.from(evaluate(pts));
  const f = shiftedPoints(pts, h).map((p) => Float64Array.from(evaluate(p)));
  const angles: number[] = [];
  let s1 = 0;
  const opts: number[][] = [[], [], []];
  keep.forEach((v, i) => {
    for (let a = 0; a < 3; a++) {
      const fp = f[2 * a][i], fm = f[2 * a + 1][i];
      opts[a] = [(fp - fm) / 2, fp - f0[i], f0[i] - fm];
    }
    const n0 = normals[v * 3], n1 = normals[v * 3 + 1], n2 = normals[v * 3 + 2];
    let best = -1;
    for (let a = 0; a < 3; a++)
      for (let b = 0; b < 3; b++)
        for (let c = 0; c < 3; c++) {
          // the central difference is only combined with central ones
          if ((a === 0 || b === 0 || c === 0) && a + b + c !== 0) continue;
          const gx = opts[0][a], gy = opts[1][b], gz = opts[2][c];
          const L = Math.hypot(gx, gy, gz);
          if (L > 0) best = Math.max(best, (n0 * gx + n1 * gy + n2 * gz) / L);
        }
    const cc = Math.max(-1, Math.min(1, best));
    s1 += 1 - cc;
    angles.push((Math.acos(cc) * 180) / Math.PI);
  });
  const n = angles.length;
  angles.sort((a, b) => a - b);
  return {
    count: n,
    mean1mCos: n ? s1 / n : 0,
    meanAngleDeg: n ? angles.reduce((a, b) => a + b, 0) / n : 0,
    p95AngleDeg: n ? angles[Math.min(n - 1, Math.floor(0.95 * n))] : 0,
    maxAngleDeg: n ? angles[n - 1] : 0,
  };
}
