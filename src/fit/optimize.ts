/** Adam parameter refinement for a parameterized SDF tree. */

import { makeEvaluator } from './chain-eval';
import type { SdfNode } from '../rpn/tree';
import { decode, normalizeRaw, parameterize, type Parameterization } from './params';
import { compileProgram, finiteDifferenceGrad, type LossAsymmetry } from './program';
import { makeRng, type SampleSet } from './samples';
import { NormalObjective, type NormalTermOptions } from './normal-loss';
import { RoughnessObjective, type RoughnessProbe } from './roughness';
import { expandTieMask, projectTieGrad, projectTies, type ParamTies } from './mirror-ties';

export interface AdamOptions {
  iterations?: number;
  /** Base step; 'length' params step lr * lengthScale */
  lr?: number;
  /** Final lr as a fraction of lr (cosine decay); default 0.05 */
  lrFinalFraction?: number;
  beta1?: number;
  beta2?: number;
  eps?: number;
  /** Only parameters with mask[i] true are updated */
  mask?: ArrayLike<boolean>;
  /** Per-parameter step multipliers */
  stepScale?: ArrayLike<number>;
  /** Stop when the best loss has not improved by `tolerance` (relative) for `patience` iterations */
  patience?: number;
  tolerance?: number;
  /** Called after each step (e.g. to renormalize quaternions) */
  project?: (x: Float64Array) => void;
  /** Stop early when this returns true (iteration, loss at that iteration) */
  abort?: (iteration: number, loss: number) => boolean;
  /**
   * Mirror ties (mirror-ties.ts): the start, every gradient and every step
   * are projected onto the tied (mirror-symmetric) parameters, before
   * `project`; a masked-in parameter makes its partner trainable too.
   */
  ties?: ParamTies | null;
}

export interface AdamResult {
  x: Float64Array;
  loss: number;
  iterations: number;
  history: number[];
}

/** Minimize f with Adam. `f(x, grad)` returns the loss and writes the gradient into grad. */
export function adam(
  f: (x: Float64Array, grad: Float64Array) => number,
  x0: ArrayLike<number>,
  options: AdamOptions = {}
): AdamResult {
  const iters = options.iterations ?? 200;
  const lr0 = options.lr ?? 0.02;
  const lrEnd = lr0 * (options.lrFinalFraction ?? 0.05);
  const b1 = options.beta1 ?? 0.9, b2 = options.beta2 ?? 0.999, eps = options.eps ?? 1e-12;
  const patience = options.patience ?? Infinity, tol = options.tolerance ?? 1e-4;
  const n = x0.length;
  const x = Float64Array.from(x0);
  const ties = options.ties ?? null;
  const mask = ties && options.mask ? expandTieMask(ties, options.mask) : options.mask;
  if (ties) { projectTies(ties, x); options.project?.(x); }
  const g = new Float64Array(n), m = new Float64Array(n), v = new Float64Array(n);
  let best = Infinity, bestX = Float64Array.from(x), sinceBest = 0, it = 0;
  const history: number[] = [];
  for (; it < iters; it++) {
    const L = f(x, g);
    if (ties) projectTieGrad(ties, g);
    history.push(L);
    if (L < best * (1 - tol)) sinceBest = 0;
    else sinceBest++;
    if (L < best) {
      best = L;
      bestX.set(x);
    }
    if (sinceBest > patience || !(L > 0) || options.abort?.(it, L)) break;
    const lr = lrEnd + 0.5 * (lr0 - lrEnd) * (1 + Math.cos((Math.PI * it) / iters));
    const c1 = 1 - b1 ** (it + 1), c2 = 1 - b2 ** (it + 1);
    for (let i = 0; i < n; i++) {
      if (mask && !mask[i]) continue;
      m[i] = b1 * m[i] + (1 - b1) * g[i];
      v[i] = b2 * v[i] + (1 - b2) * g[i] * g[i];
      const step = (lr * (m[i] / c1)) / (Math.sqrt(v[i] / c2) + eps);
      x[i] -= step * (options.stepScale ? options.stepScale[i] : 1);
    }
    if (ties) projectTies(ties, x);
    options.project?.(x);
  }
  const Lf = f(x, g);
  if (Lf < best) {
    best = Lf;
    bestX = Float64Array.from(x);
  }
  return { x: bestX, loss: best, iterations: it, history };
}

export interface RefineOptions extends Omit<AdamOptions, 'stepScale' | 'project'> {
  /** World length used to scale translation steps; default 1 */
  lengthScale?: number;
  /** Extra jittered restarts from the best point (keep the best) */
  restarts?: number;
  /** Jitter magnitude (fraction of lengthScale for lengths, log/unit units otherwise); default 0.05 */
  jitter?: number;
  /** 'analytic' (reverse mode, default) or 'fd' (central finite differences) */
  gradient?: 'analytic' | 'fd';
  /** One-sided emphasis of the residual (see BatchEvaluator.lossAndGrad) */
  asymmetry?: LossAsymmetry;
  /** Optional normal / eikonal term (samples must carry reference normals) */
  normalTerm?: NormalTermOptions;
  /** Optional roughness term (roughness.ts RoughnessObjective): weight (distance^2 units) x smoothed probe roughness */
  roughnessTerm?: { probe: RoughnessProbe; weight: number };
  seed?: number;
}

export interface RefineResult {
  tree: SdfNode;
  param: Parameterization;
  raw: Float64Array;
  /** Objective at `raw` (distance loss plus the normal term, if any) */
  loss: number;
  /** Distance part of `loss` (equal to it without a normal term) */
  distanceLoss: number;
  /** Loss at every Adam iteration of every run, concatenated */
  history: number[];
}

/** Per-parameter step multipliers from the spec units. */
export function stepScaleFor(param: Parameterization, lengthScale: number): Float64Array {
  const s = new Float64Array(param.size);
  for (const sp of param.specs) for (let j = 0; j < sp.size; j++) s[sp.index + j] = sp.units === 'length' ? lengthScale : 1;
  return s;
}

/**
 * Weighted-MSE objective of a parameterization on a sample set, plus the
 * optional normal / eikonal term. `distanceLoss` is the MSE part alone.
 */
export function makeObjective(
  param: Parameterization,
  samples: SampleSet,
  gradient: 'analytic' | 'fd' = 'analytic',
  asymmetry?: LossAsymmetry,
  normalTerm?: NormalTermOptions,
  roughnessTerm?: RefineOptions['roughnessTerm']
) {
  const prog = compileProgram(param);
  const ev = makeEvaluator(param, samples);
  const useNormals = !!normalTerm && (normalTerm.weight > 0 || (normalTerm.eikonalWeight ?? 0) > 0);
  const normal0 = useNormals ? new NormalObjective(prog, samples, normalTerm!) : null;
  const rough = roughnessTerm && roughnessTerm.weight > 0 ? new RoughnessObjective(param, roughnessTerm.probe, roughnessTerm.weight) : null;
  // extra (non-distance) terms behind one interface
  const normal = normal0 || rough ? {
    lossAndGrad: (x: Float64Array, g?: Float64Array) => (normal0 ? normal0.lossAndGrad(x, g) : 0) + (rough ? rough.lossAndGrad(x, g) : 0),
  } : null;
  const distanceLoss = (x: Float64Array) => ev.lossAndGrad(x, samples.ref, samples.weight, undefined, asymmetry);
  const loss = (x: Float64Array) => distanceLoss(x) + (normal ? normal.lossAndGrad(x) : 0);
  const f = (x: Float64Array, g: Float64Array) => {
    if (gradient === 'fd') {
      finiteDifferenceGrad(loss, x, 1e-5, g);
      return loss(x);
    }
    const L = ev.lossAndGrad(x, samples.ref, samples.weight, g, asymmetry);
    return normal ? L + normal.lossAndGrad(x, g) : L;
  };
  return { evaluator: ev, normal: normal0, extra: normal, loss, distanceLoss, f };
}

/** Refine all continuous parameters of `tree` (or a parameterization + raw start) against samples. */
export function refine(
  start: SdfNode | { param: Parameterization; raw: ArrayLike<number> },
  samples: SampleSet,
  options: RefineOptions = {}
): RefineResult {
  const { param, raw } = 'type' in start ? parameterize(start) : { param: start.param, raw: Float64Array.from(start.raw) };
  const lengthScale = options.lengthScale ?? 1;
  const stepScale = stepScaleFor(param, lengthScale);
  const { f, extra: normal, distanceLoss } = makeObjective(param, samples, options.gradient, options.asymmetry, options.normalTerm, options.roughnessTerm);
  const project = (x: Float64Array) => void normalizeRaw(param, x);
  const rng = makeRng(options.seed ?? 7);
  const gauss = () => Math.sqrt(-2 * Math.log(rng() + 1e-300)) * Math.cos(2 * Math.PI * rng());

  let best = adam(f, normalizeRaw(param, Float64Array.from(raw)), { ...options, stepScale, project });
  const history = [...best.history];
  const jitter = options.jitter ?? 0.05;
  for (let r = 0; r < (options.restarts ?? 0); r++) {
    const x = Float64Array.from(best.x);
    for (let i = 0; i < x.length; i++) {
      if (options.mask && !options.mask[i]) continue;
      x[i] += gauss() * jitter * stepScale[i];
    }
    const run = adam(f, normalizeRaw(param, x), { ...options, stepScale, project });
    history.push(...run.history);
    if (run.loss < best.loss) best = run;
  }
  return {
    tree: decode(param, best.x), param, raw: best.x, loss: best.loss,
    distanceLoss: normal ? distanceLoss(best.x) : best.loss, history,
  };
}
