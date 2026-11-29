/**
 * Left-deep UNION / SUBTRACT chains and "frozen rest" fitting of one link.
 *
 * fitMesh builds trees of the form op_n(... op_2(p_1, p_2) ..., p_n) with
 * op_k in {union, subtract}. With every link but k frozen, the chain's value
 * at a point is a clamp of the free primitive's distance c:
 *
 *   final = clamp(s * c, lo, hi) = min(max(s * c, lo), hi)
 *
 * s = -1 if link k is subtracted, else +1. The prefix gives the first bound
 * (union: hi = P; subtract: lo = P) and every later link narrows both
 * (union s_j: min with s_j; subtract s_j: max with -s_j), because
 * compositions of min/max with constants are clamps. So a candidate can be
 * fitted against the frozen rest at the cost of evaluating one primitive,
 * not the whole tree, which is what makes deep searches and per-primitive
 * coordinate-descent passes cheap.
 */

import { makeEvaluator } from './chain-eval';
import { subtract, union, type SdfNode } from '../rpn/tree';
import { adam, stepScaleFor } from './optimize';
import { decode, normalizeRaw, parameterize, type Parameterization } from './params';
import { BatchEvaluator, compileProgram, residualLoss, type LossAsymmetry, type PointSet } from './program';
import type { SampleSet } from './samples';

export interface ChainLink {
  /** How the link joins the chain so far (ignored for the first link) */
  op: 'union' | 'subtract';
  node: SdfNode;
}

/** Split a left-deep union/subtract tree into links (null if it is not one). */
export function treeToChain(tree: SdfNode): ChainLink[] | null {
  const out: ChainLink[] = [];
  let n = tree;
  while (n.type === 'union' || n.type === 'subtract') {
    if (['union', 'subtract', 'intersect', 'smoothUnion', 'smoothSubtract'].includes(n.b.type)) return null;
    out.push({ op: n.type, node: n.b });
    n = n.a;
  }
  if (n.type === 'intersect' || n.type === 'smoothUnion' || n.type === 'smoothSubtract') return null;
  out.push({ op: 'union', node: n });
  return out.reverse();
}

export function chainToTree(chain: ChainLink[]): SdfNode {
  let t = chain[0].node;
  for (let k = 1; k < chain.length; k++) t = chain[k].op === 'union' ? union(t, chain[k].node) : subtract(t, chain[k].node);
  return t;
}

/** Distances of one node on a point set (fresh array). */
export function evaluateNode(node: SdfNode, points: PointSet): Float64Array {
  const { param, raw } = parameterize(node);
  return Float64Array.from(makeEvaluator(param, points).forward(raw));
}

export interface FrozenBounds {
  sign: 1 | -1;
  lo: Float64Array;
  hi: Float64Array;
}

/**
 * Clamp bounds for link `k` of a chain whose links have values `vals` on the
 * points (vals[k] is not read). k may equal vals.length (a link appended at
 * the end with operation `op`).
 */
export function frozenBounds(chain: { op: 'union' | 'subtract' }[], vals: Float64Array[], k: number, op = chain[k]?.op ?? 'union'): FrozenBounds {
  const n = vals[0]?.length ?? 0;
  const lo = new Float64Array(n).fill(-Infinity), hi = new Float64Array(n).fill(Infinity);
  let sign: 1 | -1 = 1;
  if (k > 0) {
    // prefix value P
    const P = Float64Array.from(vals[0]);
    for (let j = 1; j < k; j++) {
      const v = vals[j];
      if (chain[j].op === 'union') for (let i = 0; i < n; i++) P[i] = P[i] < v[i] ? P[i] : v[i];
      else for (let i = 0; i < n; i++) P[i] = P[i] > -v[i] ? P[i] : -v[i];
    }
    if (op === 'union') hi.set(P);
    else { lo.set(P); sign = -1; }
  }
  for (let j = k + 1; j < vals.length; j++) {
    const v = vals[j];
    if (chain[j].op === 'union') for (let i = 0; i < n; i++) { if (v[i] < lo[i]) lo[i] = v[i]; if (v[i] < hi[i]) hi[i] = v[i]; }
    else for (let i = 0; i < n; i++) { const t = -v[i]; if (t > lo[i]) lo[i] = t; if (t > hi[i]) hi[i] = t; }
  }
  return { sign, lo, hi };
}

/** Bounds for a node joined by `op` onto a frozen tree with values `base` (null: the node alone). */
export function appendBounds(base: Float64Array | null, op: 'union' | 'subtract', n: number): FrozenBounds {
  const lo = new Float64Array(n).fill(-Infinity), hi = new Float64Array(n).fill(Infinity);
  if (!base) return { sign: 1, lo, hi };
  if (op === 'union') return { sign: 1, lo, hi: Float64Array.from(base) };
  return { sign: -1, lo: Float64Array.from(base), hi };
}

export interface FrozenFitOptions {
  iterations?: number;
  lr?: number;
  lengthScale?: number;
  asymmetry?: LossAsymmetry;
  patience?: number;
  tolerance?: number;
  /** Stop early when this returns true (iteration, current loss) */
  abort?: (iteration: number, loss: number) => boolean;
}

export interface FrozenFitResult {
  node: SdfNode;
  param: Parameterization;
  raw: Float64Array;
  loss: number;
}

/** Objective of a node's parameters with the rest of the chain frozen as `bounds`. */
export function frozenObjective(param: Parameterization, samples: SampleSet, bounds: FrozenBounds, asymmetry?: LossAsymmetry) {
  const ev = new BatchEvaluator(compileProgram(param), samples);
  const n = ev.n;
  const d = new Float64Array(n), seed = new Float64Array(n), pass = new Uint8Array(n);
  const { sign, lo, hi } = bounds;
  const evalD = (x: ArrayLike<number>) => {
    const c = ev.forward(x);
    for (let i = 0; i < n; i++) {
      const v = sign * c[i];
      if (v < lo[i]) { d[i] = lo[i]; pass[i] = 0; } else if (v > hi[i]) { d[i] = hi[i]; pass[i] = 0; } else { d[i] = v; pass[i] = 1; }
    }
  };
  const f = (x: Float64Array, g?: Float64Array): number => {
    evalD(x);
    if (!g) return residualLoss(d, samples.ref, samples.weight, asymmetry);
    const L = residualLoss(d, samples.ref, samples.weight, asymmetry, seed);
    for (let i = 0; i < n; i++) seed[i] = pass[i] ? seed[i] * sign : 0;
    ev.vjp(x, seed, g);
    return L;
  };
  return { f, values: d };
}

/** Fit one node's parameters with the rest of the chain frozen. */
export function fitFrozen(node: SdfNode, samples: SampleSet, bounds: FrozenBounds, options: FrozenFitOptions = {}): FrozenFitResult {
  const { param, raw } = parameterize(node);
  const { f } = frozenObjective(param, samples, bounds, options.asymmetry);
  const stepScale = stepScaleFor(param, options.lengthScale ?? 1);
  const res = adam((x, g) => f(x, g), normalizeRaw(param, raw), {
    iterations: options.iterations ?? 60, lr: options.lr ?? 0.02, stepScale,
    project: (x) => void normalizeRaw(param, x), patience: options.patience, tolerance: options.tolerance,
    abort: options.abort,
  });
  return { node: decode(param, res.x), param, raw: res.x, loss: res.loss };
}

/**
 * Fit a node appended to a frozen tree with values `base` on the samples:
 * final = op(base, node) for op UNION / SUBTRACT, smooth with blend width
 * k > 0 (SMOOTH_UNION / SMOOTH_SUBTRACT, src/rpn/math.ts). With `reflect`
 * (the samples' reflections, see symmetry.ts withReflections) the node and
 * its mirror image act together as min(node(p), node(Mp)) (a mirrored pair
 * with tied parameters; for smooth ops this approximates two consecutive
 * links, exact when the two halves do not overlap within k).
 */
export function fitAppended(
  node: SdfNode, samples: SampleSet, base: Float64Array | null, op: 'union' | 'subtract', k: number,
  options: FrozenFitOptions = {}, reflect?: PointSet
): FrozenFitResult {
  const { param, raw } = parameterize(node);
  const f = appendedObjective(param, samples, base, op, k, options.asymmetry, reflect);
  const stepScale = stepScaleFor(param, options.lengthScale ?? 1);
  const res = adam(f, normalizeRaw(param, raw), {
    iterations: options.iterations ?? 60, lr: options.lr ?? 0.02, stepScale,
    project: (x) => void normalizeRaw(param, x), patience: options.patience, tolerance: options.tolerance,
    abort: options.abort,
  });
  return { node: decode(param, res.x), param, raw: res.x, loss: res.loss };
}

/** Objective (loss, gradient into g) of fitAppended. */
export function appendedObjective(
  param: Parameterization, samples: SampleSet, base: Float64Array | null, op: 'union' | 'subtract', k: number,
  asymmetry?: LossAsymmetry, reflect?: PointSet
): (x: Float64Array, g: Float64Array) => number {
  const n = samples.x.length;
  const pts = reflect ?? samples;
  const ev = new BatchEvaluator(compileProgram(param), pts);
  const d = new Float64Array(n), dd = new Float64Array(n), seed = new Float64Array(n), seedAll = new Float64Array(pts.x.length);
  const pick = new Int32Array(n);
  const f = (x: Float64Array, g: Float64Array): number => {
    const c = ev.forward(x);
    for (let i = 0; i < n; i++) {
      const j = reflect && c[n + i] < c[i] ? n + i : i;
      pick[i] = j;
      const b = c[j];
      if (!base) { d[i] = b; dd[i] = 1; continue; }
      const a = base[i];
      if (op === 'union') {
        if (k > 0) {
          const h = Math.max(k - Math.abs(a - b), 0) / k;
          d[i] = Math.min(a, b) - (h * h * k) / 4;
          dd[i] = b < a ? 1 - h / 2 : h / 2;
        } else { d[i] = b < a ? b : a; dd[i] = b < a ? 1 : 0; }
      } else if (k > 0) {
        const h = Math.max(k - Math.abs(a + b), 0) / k;
        d[i] = Math.max(a, -b) + (h * h * k) / 4;
        dd[i] = -(b < -a ? 1 - h / 2 : h / 2);
      } else { d[i] = -b > a ? -b : a; dd[i] = -b > a ? -1 : 0; }
    }
    const L = residualLoss(d, samples.ref, samples.weight, asymmetry, seed);
    seedAll.fill(0);
    for (let i = 0; i < n; i++) seedAll[pick[i]] = seed[i] * dd[i];
    ev.vjp(x, seedAll, g);
    return L;
  };
  return f;
}
