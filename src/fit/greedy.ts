/**
 * Greedy structure proposal: grow a left-deep CSG tree one primitive at a time.
 *
 *   loop:
 *     evaluate the current model on the full grid
 *     U = voxels inside the mesh but outside the model  (missing material)
 *     E = voxels outside the mesh but inside the model  (excess material)
 *     seed a candidate set at the voxel of U maximizing min(-ref, model)
 *       (centre of the largest sphere that is inside the mesh and clear of the
 *       model) -> sphere / box / 3-axis cylinders / 3-axis tori, joined by UNION;
 *     likewise from E -> joined by SUBTRACT
 *     fit each candidate with earlier primitives frozen (chain.ts: only the
 *       new primitive is evaluated) and a one-sided loss (UNION: material
 *       outside the mesh costs `conservativeWeight` x more; SUBTRACT: cutting
 *       into the mesh does), so partial solutions stay "inscribed" and leave
 *       room for later primitives; hopeless fits are abandoned early
 *     refine every parameter of the best `expandWidth` candidates with the
 *       symmetric loss, from the conservative tree and from the parent's
 *       refined tree (`refineStart`); accept if the loss drops by the
 *       budget-scaled fraction (`acceptance`)
 *     keep the best `beamWidth` partial solutions (beam search), grow them
 *       from their conservative trees, return the best full refine
 *
 *   then, on the best tree (full sample set; the search uses sparser
 *   `searchSampling`, optionally restarted with other seeds):
 *     replace pass: re-fit each primitive against the frozen rest, from
 *       itself and from fresh proposals on what the rest gets wrong
 *     smooth refinement: UNION -> SMOOTH_UNION, SUBTRACT -> SMOOTH_SUBTRACT
 *       with a fitted blend width k, kept if better
 *     polish with jittered restarts (and optionally a decaying distance clamp)
 *
 * Trees are left-deep (op(op(p1, p2), p3) ...), so the value stack never
 * exceeds 2 and the transform stack never exceeds 2 (translate + rotate).
 */

import type { FieldLoss } from '../rpn/loss';
import { computeLoss } from '../rpn/loss';
import { encodeRPN, type EncodedRPN } from '../rpn/encode';
import {
  box, cylinder, rotate, smoothSubtract, smoothUnion, sphere, subtract, torus, translate, union, type SdfNode,
} from '../rpn/tree';
import { appendBounds, chainToTree, evaluateNode, fitFrozen, frozenBounds, treeToChain } from './chain';
import { parameterize } from './params';
import { BatchEvaluator, compileProgram } from './program';
import { makeObjective, refine, type RefineResult } from './optimize';
import { attachNormals, normalErrorOnField, type NormalErrorStats, type NormalTermOptions } from './normal-loss';
import { ALL_GENERATORS, proposeFromRegions, type ProposalGenerator } from './proposals';
import { gridPoints, referenceNormals, selectSamples, voxelCenter, voxelSizeOf, type ReferenceField, type SampleOptions, type SampleSet } from './samples';

export type PrimitiveKind = 'sphere' | 'box' | 'cylinder' | 'torus' | 'plane';

/** Progress events reported by fitMesh's `onProgress` callback. */
export type FitProgressEvent =
  | {
      /** Starting to grow partial solutions with `depth - 1` primitives into `depth` */
      type: 'depth';
      depth: number;
      /** Partial solutions being expanded */
      states: number;
      /** Best weighted loss so far (Infinity before the first primitive) */
      bestLoss: number;
    }
  | {
      /** A candidate was given a full refine; `accepted` if it beat the parent by minImprovement */
      type: 'candidate';
      depth: number;
      op: 'union' | 'subtract';
      kind: string;
      candidateLoss: number;
      loss: number;
      accepted: boolean;
      /** Candidates proposed at this expansion */
      proposed: number;
    }
  | { type: 'done'; loss: number; primitives: number };

export interface FitOptions {
  /** Max primitives in the final tree; default 4 */
  maxPrimitives?: number;
  /** Primitive kinds to propose; default all ('plane' is used only by the planeCut generator) */
  primitives?: PrimitiveKind[];
  /** Allow SUBTRACT candidates; default true */
  allowSubtract?: boolean;
  /** Accept a new primitive only if the loss drops by more than this fraction; default 0.1 */
  minImprovement?: number;
  /** Stop once the weighted loss is below this (distance^2); default (0.1 voxel)^2 */
  targetLoss?: number;
  /** Iterations for the per-candidate quick refine; default 60 */
  candidateIterations?: number;
  /** Iterations for the all-parameter refine after each accepted primitive; default 150 */
  refineIterations?: number;
  /** Residual multiplier on the "wrong" side while fitting a candidate (conservative growth); default 8 */
  conservativeWeight?: number;
  /** Partial solutions kept per depth; 1 = pure greedy; default 3 */
  beamWidth?: number;
  /** Candidates (best by conservative loss) given a full refine per partial solution; default all at the first level, then 8 with `generators`, else all */
  expandWidth?: number;
  /** Jittered restarts for the final polish; default 2 */
  restarts?: number;
  /** Base Adam learning rate; default 0.02 */
  lr?: number;
  sampling?: SampleOptions;
  /**
   * Weight of the near-surface normal term mean(1 - dot(n_ref, n_cand))
   * (RESEARCH.md option B), relative to the distance MSE in voxel^2 units:
   * 1 means a 90 degree normal error costs as much as a 1-voxel distance
   * error. Uses field.normals (computeDistanceFieldCPU withNormals), else
   * central differences of field.data. Default 0 (off).
   */
  normalWeight?: number;
  /** Weight of the eikonal term mean((|grad| - 1)^2), same units; default 0 */
  eikonalWeight?: number;
  /** Half-width of the band where the normal term applies; default the sampling band */
  normalBand?: number;
  /** Central-difference step for the candidate gradient (voxels); default 0.1 */
  normalStep?: number;
  /** Random subset size of near-surface samples for the normal term; default 1500 */
  normalMaxSamples?: number;
  /** Also apply the normal term in the per-candidate conservative fits; default false */
  normalInCandidates?: boolean;
  /**
   * Extra structure-proposal generators (src/fit/proposals.ts, RESEARCH.md
   * option C), run alongside the axis-aligned deepest-voxel seeds. They use
   * field.normals (else central differences). Default ALL_GENERATORS; [] gives
   * the original axis-aligned-only search.
   */
  generators?: ProposalGenerator[];
  /** Largest uncovered components the generators look at per step; default 3 */
  maxComponents?: number;
  /**
   * Acceptance rule for a new primitive. 'relative': the loss must drop by
   * more than `minImprovement` of the parent's. 'budget' (default): the
   * required fraction shrinks with the remaining primitive budget,
   * minImprovement * (maxPrimitives - primitives + 1) / maxPrimitives, so
   * later primitives (which fix smaller errors) can still be accepted.
   */
  acceptance?: 'relative' | 'budget';
  /**
   * Replace passes after the search (see replacePass): each primitive is
   * re-fitted, or swapped for a fresh proposal, against the frozen rest.
   * Default 1; 0 disables. Skipped with a normal term.
   */
  replacePasses?: number;
  /**
   * Smooth refinement after the search: starting blend widths (voxels) to
   * try for SMOOTH_UNION in place of UNION (and SMOOTH_SUBTRACT for
   * SUBTRACT, see smoothSubtract), refined with all parameters; kept if
   * better. true = [0.5, 1.5] (default); false disables.
   */
  smoothUnion?: boolean | number[];
  /** Also turn SUBTRACT into SMOOTH_SUBTRACT in the smooth refinement; default true */
  smoothSubtract?: boolean;
  /** Decaying distance clamps (voxels) for a last polish, e.g. [4, 2, 1]; default off */
  polishClamp?: number[];
  /** Relative loss increase allowed when keeping the clamped polish; default 0 */
  polishClampTolerance?: number;
  /** Candidate fits whose loss after 20 iterations exceeds this multiple of the keep-th best are dropped; 0 disables; default 2 */
  earlyReject?: number;
  /** Extra weight on samples where a candidate is on the wrong side of the surface (candidate fits only); default 1 (off) */
  occupancyWeight?: number;
  /**
   * Start of each candidate's full refine: 'grow' the conservative tree plus
   * the candidate; 'parent' the parent's refined tree plus the candidate
   * re-fitted against it; 'both' (default) refines both and keeps the better.
   */
  refineStart?: 'grow' | 'parent' | 'both';
  /**
   * Sampling overrides for the structure search only; the replace pass,
   * smoothing and polish use `sampling`. Default at resolution >= 24:
   * { stride: round(resolution / 8), maxNear: 2000 } (sparser, ~2.5x fewer
   * samples at 32^3); pass {} to search on the full sample set.
   */
  searchSampling?: SampleOptions;
  /** Independent structure searches with differently seeded search samples; the best is kept. Default 1 */
  searchRestarts?: number;
  /** Called synchronously as the search progresses */
  onProgress?: (event: FitProgressEvent) => void;
}

export interface FitStep {
  primitives: number;
  op: 'union' | 'subtract';
  kind: string;
  /** Weighted sample loss after the quick refine of the chosen candidate */
  candidateLoss: number;
  /** Weighted sample loss after the full refine */
  loss: number;
  accepted: boolean;
}

export interface FitResult {
  tree: SdfNode;
  encoded: EncodedRPN;
  /** Weighted (near-surface emphasized) sample distance loss, distance^2 */
  loss: number;
  /** Optimized objective: `loss` plus the weighted normal / eikonal terms */
  objective: number;
  /** Near-surface (|ref| <= 1 voxel) normal agreement of the result */
  normalError: NormalErrorStats;
  /** Full-grid comparison with band = sampling band (default 2 voxels) */
  fieldLoss: FieldLoss;
  primitiveCount: number;
  history: FitStep[];
}

const SQRT1_2 = Math.SQRT1_2;
/** Rotations taking the primitive's local Y axis to world X, Y, Z. */
/** Iteration at which hopeless candidate fits are abandoned. */
const EARLY_REJECT_ITERATION = 20;

const AXIS_QUATS: [number, number, number, number][] = [
  [0, 0, -SQRT1_2, SQRT1_2],
  [0, 0, 0, 1],
  [SQRT1_2, 0, 0, SQRT1_2],
];

interface Candidate {
  op: 'union' | 'subtract';
  kind: string;
  node: SdfNode;
  /** Tree the candidate is joined to (null for the first primitive) */
  base?: SdfNode | null;
  /** From the region generators (proposals.ts) rather than the axis-aligned seeds */
  generated?: boolean;
}

function axisStep(field: ReferenceField, i: number, axis: number, dir: number): number {
  const r = field.resolution;
  const c = [i % r, Math.floor(i / r) % r, Math.floor(i / (r * r))];
  c[axis] += dir;
  if (c[axis] < 0 || c[axis] >= r) return -1;
  return (c[2] * r + c[1]) * r + c[0];
}

/** Steps from voxel i along +/- axis while `inside` holds. */
function march(field: ReferenceField, i: number, axis: number, inside: (j: number) => boolean): [number, number] {
  const out: [number, number] = [0, 0];
  [1, -1].forEach((dir, k) => {
    let j = i;
    for (;;) {
      const nj = axisStep(field, j, axis, dir);
      if (nj < 0 || !inside(nj)) break;
      j = nj;
      out[k]++;
    }
  });
  return out;
}

function proposeCandidates(
  field: ReferenceField,
  model: Float64Array | null,
  op: 'union' | 'subtract',
  kinds: PrimitiveKind[]
): Candidate[] {
  const ref = field.data, vs = voxelSizeOf(field), tol = 0.5 * vs;
  // region predicate and depth score
  const inRegion = (j: number) =>
    op === 'union' ? ref[j] < -tol && (!model || model[j] > tol) : ref[j] > tol && !!model && model[j] < -tol;
  const score = (j: number) =>
    op === 'union' ? Math.min(-ref[j], model ? model[j] : Infinity) : Math.min(ref[j], -model![j]);
  let seed = -1, best = 0, count = 0;
  const cen = [0, 0, 0];
  for (let j = 0; j < ref.length; j++) {
    if (!inRegion(j)) continue;
    count++;
    const p = voxelCenter(field, j);
    cen[0] += p[0]; cen[1] += p[1]; cen[2] += p[2];
    const s = score(j);
    if (s > best) {
      best = s;
      seed = j;
    }
  }
  // Need a region at least a couple of voxels thick to be worth a primitive.
  if (seed < 0 || best < vs || count < 8) return [];
  cen[0] /= count; cen[1] /= count; cen[2] /= count;
  const c = voxelCenter(field, seed);
  const rho = best;
  const ext = [0, 1, 2].map((a) => march(field, seed, a, inRegion));
  // half extent and centre shift per axis (+0.5 voxel: the boundary lies between voxels)
  const half = ext.map(([p, m]) => ((p + m + 1) * vs) / 2);
  const shift = ext.map(([p, m]) => ((p - m) * vs) / 2);
  const cs: [number, number, number] = [c[0] + shift[0], c[1] + shift[1], c[2] + shift[2]];
  const out: Candidate[] = [];
  const add = (kind: string, node: SdfNode) => out.push({ op, kind, node });
  if (kinds.includes('sphere')) add('sphere', translate(sphere(rho), ...c));
  if (kinds.includes('box')) add('box', translate(rotate(box(half[0], half[1], half[2]), 0, 0, 0, 1), ...cs));
  for (let a = 0; a < 3; a++) {
    const q = AXIS_QUATS[a];
    if (kinds.includes('cylinder')) {
      const t: [number, number, number] = [...c];
      t[a] = cs[a];
      add(`cylinder${'xyz'[a]}`, translate(rotate(cylinder(rho, half[a]), ...q), ...t));
    }
  }
  if (kinds.includes('torus')) {
    // A torus is plausible when the region's centroid is not itself in the region (a hole).
    const r = field.resolution;
    const vi = (k: number) =>
      Math.min(r - 1, Math.max(0, Math.floor((cen[k] - [field.bounds.min.x, field.bounds.min.y, field.bounds.min.z][k]) / vs)));
    const ci = (vi(2) * r + vi(1)) * r + vi(0);
    if (!inRegion(ci)) {
      for (let a = 0; a < 3; a++) {
        let sum = 0;
        for (let j = 0; j < ref.length; j++) {
          if (!inRegion(j)) continue;
          const p = voxelCenter(field, j);
          let d2 = 0;
          for (let k = 0; k < 3; k++) if (k !== a) d2 += (p[k] - cen[k]) ** 2;
          sum += Math.sqrt(d2);
        }
        const major = sum / count;
        if (major > rho) add(`torus${'xyz'[a]}`, translate(rotate(torus(major, rho), ...AXIS_QUATS[a]), cen[0], cen[1], cen[2]));
      }
    }
  }
  return out;
}

function countPrimitives(n: SdfNode): number {
  switch (n.type) {
    case 'union': case 'intersect': case 'subtract': case 'smoothUnion': case 'smoothSubtract': return countPrimitives(n.a) + countPrimitives(n.b);
    case 'translate': case 'rotate': case 'scale': return countPrimitives(n.child);
    default: return 1;
  }
}

/** Number of hard UNION / SUBTRACT nodes. */
function countOps(n: SdfNode, type: 'union' | 'subtract'): number {
  switch (n.type) {
    case 'union': case 'intersect': case 'subtract': case 'smoothUnion': case 'smoothSubtract':
      return (n.type === type ? 1 : 0) + countOps(n.a, type) + countOps(n.b, type);
    case 'translate': case 'rotate': case 'scale': return countOps(n.child, type);
    default: return 0;
  }
}

/** Replace every UNION by SMOOTH_UNION with blend width ku, and (ks > 0) every SUBTRACT by SMOOTH_SUBTRACT with ks. */
function toSmooth(n: SdfNode, ku: number, ks: number): SdfNode {
  switch (n.type) {
    case 'union': return ku > 0 ? smoothUnion(toSmooth(n.a, ku, ks), toSmooth(n.b, ku, ks), ku) : { ...n, a: toSmooth(n.a, ku, ks), b: toSmooth(n.b, ku, ks) };
    case 'subtract': return ks > 0 ? smoothSubtract(toSmooth(n.a, ku, ks), toSmooth(n.b, ku, ks), ks) : { ...n, a: toSmooth(n.a, ku, ks), b: toSmooth(n.b, ku, ks) };
    case 'intersect': case 'smoothUnion': case 'smoothSubtract': return { ...n, a: toSmooth(n.a, ku, ks), b: toSmooth(n.b, ku, ks) };
    case 'translate': case 'rotate': case 'scale': return { ...n, child: toSmooth(n.child, ku, ks) };
    default: return n;
  }
}

/** Evaluate a tree on every voxel of the field. */
export function evaluateTreeOnField(tree: SdfNode, field: ReferenceField, points = gridPoints(field)): Float64Array {
  const { param, raw } = parameterize(tree);
  return Float64Array.from(new BatchEvaluator(compileProgram(param), points).forward(raw));
}

/**
 * Fit a primitive CSG tree to a reference distance field.
 * Returns the tree, its RPN encoding, the losses and the step history.
 */
export function fitMesh(field: ReferenceField, options: FitOptions = {}): FitResult {
  const vs = voxelSizeOf(field);
  const extent = field.bounds.max.x - field.bounds.min.x;
  const maxPrims = options.maxPrimitives ?? 4;
  const kinds = options.primitives ?? ['sphere', 'box', 'cylinder', 'torus', 'plane'];
  const generators = options.generators ?? ALL_GENERATORS;
  const refNormals = generators.length ? referenceNormals(field) : null;
  const emit = options.onProgress ?? (() => {});
  const minImp = options.minImprovement ?? 0.1;
  const target = options.targetLoss ?? (0.1 * vs) ** 2;
  const lr = options.lr ?? 0.02;
  const band = options.sampling?.band ?? 2 * vs;
  const samples: SampleSet = selectSamples(field, { ...options.sampling, band });
  // Search samples: optionally sparser (searchSampling), the rest uses `samples`.
  const searchSampling: SampleOptions | undefined = options.searchSampling
    ?? (field.resolution >= 24 ? { stride: Math.max(2, Math.round(field.resolution / 8)), maxNear: 2000 } : undefined);
  let ss: SampleSet = searchSampling ? selectSamples(field, { ...options.sampling, ...searchSampling, band }) : samples;
  const points = gridPoints(field);
  const nw = options.normalWeight ?? 0, ew = options.eikonalWeight ?? 0;
  let normalTerm: NormalTermOptions | undefined;
  if (nw > 0 || ew > 0) {
    if (!samples.nx) attachNormals(samples, referenceNormals(field));
    if (!ss.nx) attachNormals(ss, referenceNormals(field));
    normalTerm = {
      weight: nw * vs * vs, eikonalWeight: ew * vs * vs,
      band: options.normalBand ?? band, h: (options.normalStep ?? 0.1) * vs,
      maxSamples: options.normalMaxSamples ?? 1500,
    };
  }
  const common = { lengthScale: extent, lr, normalTerm };
  const candCommon = options.normalInCandidates ? common : { lengthScale: extent, lr };
  const earlyReject = options.earlyReject ?? 2;
  const refineStart = options.refineStart ?? 'both';
  const lossShape = (options.occupancyWeight ?? 1) !== 1 ? { signMismatch: options.occupancyWeight } : {};
  const requiredDrop = (prims: number) =>
    options.acceptance !== 'relative' ? (minImp * (maxPrims - prims + 1)) / maxPrims : minImp;

  // `res` is the all-parameter (symmetric loss) refine used for ranking and
  // output; `grow` is the conservative tree that later primitives build on.
  interface State { res: RefineResult; grow: SdfNode; prims: number; history: FitStep[] }
  const beam = Math.max(1, options.beamWidth ?? 3);
  const asym = options.conservativeWeight ?? 8;
  const expandWidth = Math.max(1, options.expandWidth ?? (generators.length ? 8 : Infinity));
  let states: State[] = [];
  const finished: State[] = [];
  /** Best `n` states, skipping near-duplicates (loss within 0.5% of a kept state with the same primitive kinds). */
  const distinctStates = (sorted: State[], n: number): State[] => {
    const out: State[] = [];
    const sig = (s: State) => s.history.map((h) => h.op + h.kind.split(':')[0].replace(/[xyz]$/, '')).sort().join();
    for (const s of sorted) {
      if (out.length >= n) break;
      if (!out.some((o) => sig(o) === sig(s) && Math.abs(o.res.loss - s.res.loss) <= 0.005 * o.res.loss)) out.push(s);
    }
    return out;
  };

  // Small near-surface probe set for spotting duplicate proposals.
  const probe = (() => {
    const near: number[] = [];
    for (let k = 0; k < ss.ref.length; k++) if (Math.abs(ss.ref[k]) <= band) near.push(k);
    const step = Math.max(1, Math.floor(near.length / 256));
    const pick = near.filter((_, i) => i % step === 0);
    return { x: Float64Array.from(pick, (k) => ss.x[k]), y: Float64Array.from(pick, (k) => ss.y[k]), z: Float64Array.from(pick, (k) => ss.z[k]) };
  })();
  const probeValues = (n: SdfNode) => {
    const { param, raw } = parameterize(n);
    return new BatchEvaluator(compileProgram(param), probe).forward(raw);
  };
  /** Drop generator proposals that (on the probe points) duplicate an earlier candidate with the same op and base. */
  const dedupe = (cands: Candidate[]): Candidate[] => {
    const kept: { c: Candidate; v: ArrayLike<number> }[] = [];
    const tolSq = (0.25 * vs) ** 2 * probe.x.length;
    for (const c of cands) {
      const v = probeValues(c.node);
      const dup = c.generated && kept.some((k) => {
        if (k.c.op !== c.op || k.c.base !== c.base) return false;
        let e = 0;
        for (let i = 0; i < v.length && e <= tolSq; i++) e += (v[i] - k.v[i]) ** 2;
        return e <= tolSq;
      });
      if (!dup) kept.push({ c, v });
    }
    return kept.map((k) => k.c);
  };

  /**
   * Conservatively fit every candidate on top of a state, full-refine the best
   * `expandWidth` of them. The axis-aligned seeds grow the conservative tree;
   * the region generators look at what the full refine (`res`) still gets
   * wrong, so they also find concavities to subtract, and build on it.
   */
  const expand = (state: State | null): State[] => {
    const prims = (state?.prims ?? 0) + 1;
    const grow = state?.grow ?? null;
    const full = state?.res.tree ?? null;
    const model = grow ? evaluateTreeOnField(grow, field, points) : null;
    const subtractOk = !!grow && options.allowSubtract !== false;
    const regionOpts = { generators, kinds, maxComponents: options.maxComponents };
    const withBase = (base: SdfNode | null, generated: boolean) => (c: { op: 'union' | 'subtract'; kind: string; node: SdfNode }): Candidate =>
      ({ ...c, base, generated });
    const cands: Candidate[] = [
      ...proposeCandidates(field, model, 'union', kinds).map(withBase(grow, false)),
      ...(subtractOk ? proposeCandidates(field, model, 'subtract', kinds) : []).map(withBase(grow, false)),
    ];
    if (refNormals) {
      // what the conservative tree leaves uncovered (built on it) ...
      cands.push(...proposeFromRegions(field, refNormals, model, 'union', regionOpts).map(withBase(grow, true)));
      if (subtractOk) cands.push(...proposeFromRegions(field, refNormals, model, 'subtract', regionOpts).map(withBase(grow, true)));
      // ... and what the full refine still gets wrong (built on that)
      if (full) {
        const fullModel = evaluateTreeOnField(full, field, points);
        cands.push(...proposeFromRegions(field, refNormals, fullModel, 'union', regionOpts).map(withBase(full, true)));
        if (subtractOk) cands.push(...proposeFromRegions(field, refNormals, fullModel, 'subtract', regionOpts).map(withBase(full, true)));
      }
    }
    const unique = refNormals ? dedupe(cands) : cands;
    // Values of each base tree on the search samples (the frozen part of a candidate fit).
    const baseVals = new Map<SdfNode, Float64Array>();
    const valsOf = (b: SdfNode) => {
      let v = baseVals.get(b);
      if (!v) baseVals.set(b, (v = evaluateNode(b, ss)));
      return v;
    };
    // Early rejection: only the best `keep` quick fits get a full refine, so a
    // candidate far behind the current keep-th best after a few iterations is dropped.
    const keep = state ? Math.min(expandWidth, unique.length) : unique.length;
    const finals: number[] = [];
    const abort = earlyReject > 0 ? (it: number, L: number) => {
      if (it !== EARLY_REJECT_ITERATION || finals.length < keep) return false;
      return L > earlyReject * finals[keep - 1];
    } : undefined;
    const quick = unique.map((cand) => {
      const base = cand.base;
      // UNION: penalize claiming material outside the mesh; SUBTRACT: penalize cutting into it.
      const asymmetry = cand.op === 'union' ? { negative: asym, ...lossShape } : { positive: asym, ...lossShape };
      const iterations = options.candidateIterations ?? 60;
      let res: RefineResult;
      if (options.normalInCandidates && normalTerm) {
        const tree = base ? (cand.op === 'union' ? union(base, cand.node) : subtract(base, cand.node)) : cand.node;
        const { param, raw } = parameterize(tree);
        const candSize = parameterize(cand.node).param.size;
        // Parameters are laid out in pre-order, so the new primitive's block is last.
        const mask = Array.from({ length: param.size }, (_, i) => i >= param.size - candSize);
        res = refine({ param, raw }, ss, { ...candCommon, iterations, mask, asymmetry, patience: 15, tolerance: 1e-3 });
      } else {
        // Frozen base: only the new primitive is evaluated per iteration (chain.ts).
        const bounds = appendBounds(base ? valsOf(base) : null, cand.op, ss.ref.length);
        const r = fitFrozen(cand.node, ss, bounds, { iterations, lr, lengthScale: extent, asymmetry, patience: 15, tolerance: 1e-3, abort });
        const tree = base ? (cand.op === 'union' ? union(base, r.node) : subtract(base, r.node)) : r.node;
        const { param, raw } = parameterize(tree);
        res = { tree, param, raw, loss: r.loss, distanceLoss: r.loss, history: [] };
      }
      finals.push(res.loss);
      finals.sort((a, b) => a - b);
      return { cand, res };
    });
    quick.sort((a, b) => a.res.loss - b.res.loss);
    const children: State[] = [];
    // The first level has a single parent, so every first primitive gets a full refine.
    for (const { cand, res } of state ? quick.slice(0, expandWidth) : quick) {
      const iters = options.refineIterations ?? 150;
      const fullOpts = { ...common, iterations: iters, patience: 30, tolerance: 1e-4 };
      const starts: { param: RefineResult['param']; raw: Float64Array }[] = [];
      if (!state || refineStart !== 'parent') starts.push({ param: res.param, raw: res.raw });
      if (state && refineStart !== 'grow') {
        // Also start from the parent's refined tree plus the candidate, re-fitted
        // against it (frozen, symmetric loss): never much worse than the parent.
        const node = cand.base ? (res.tree as { b: SdfNode }).b : res.tree;
        const r = fitFrozen(node, ss, appendBounds(valsOf(state.res.tree), cand.op, ss.ref.length), {
          iterations: options.candidateIterations ?? 60, lr, lengthScale: extent, patience: 15, tolerance: 1e-3,
        });
        starts.push(parameterize(cand.op === 'union' ? union(state.res.tree, r.node) : subtract(state.res.tree, r.node)));
      }
      let full: RefineResult | null = null;
      for (const st of starts) {
        const r = refine(st, ss, fullOpts);
        if (!full || r.loss < full.loss) full = r;
      }
      if (!full) continue;
      const accepted = !state || full.loss < state.res.loss * (1 - requiredDrop(prims));
      const step: FitStep = { primitives: prims, op: cand.op, kind: cand.kind, candidateLoss: res.loss, loss: full.loss, accepted };
      emit({ type: 'candidate', depth: prims, op: cand.op, kind: cand.kind, candidateLoss: res.loss, loss: full.loss, accepted, proposed: unique.length });
      if (accepted) children.push({ res: full, grow: res.tree, prims, history: [...(state?.history ?? []), step] });
    }
    return children;
  };

  /**
   * One or more passes over the primitives of a left-deep chain: for each
   * link, propose replacements from what the rest of the chain gets wrong
   * (plus the link itself, re-fitted: a coordinate-descent step), fit each
   * against the frozen rest with the symmetric loss, and keep the best if it
   * beats the current loss. Ends with an all-parameter refine if anything changed.
   */
  const replacePass = (cur: RefineResult, npass: number): RefineResult => {
    const chain = treeToChain(cur.tree);
    if (!chain || chain.length < 2) return cur;
    let loss = cur.loss, changed = false;
    const iterations = options.candidateIterations ?? 60;
    for (let pass = 0; pass < npass; pass++) {
      let passChanged = false;
      for (let k = 0; k < chain.length; k++) {
        const vals = chain.map((l) => evaluateNode(l.node, samples));
        // The rest of the chain (leading SUBTRACTs have nothing to cut from).
        const rest = chain.filter((_, j) => j !== k);
        while (rest.length && rest[0].op === 'subtract') rest.shift();
        const model = rest.length ? evaluateTreeOnField(chainToTree(rest), field, points) : null;
        const regionOpts = { generators, kinds, maxComponents: options.maxComponents };
        const ops: ('union' | 'subtract')[] = k === 0 || !model || options.allowSubtract === false ? ['union'] : ['union', 'subtract'];
        const cands: { op: 'union' | 'subtract'; node: SdfNode }[] = [{ op: chain[k].op, node: chain[k].node }];
        for (const op of ops) {
          cands.push(...proposeCandidates(field, model, op, kinds));
          if (refNormals) cands.push(...proposeFromRegions(field, refNormals, model, op, regionOpts));
        }
        let best: { op: 'union' | 'subtract'; node: SdfNode; loss: number } | null = null;
        for (const c of cands) {
          if (k === 0 && c.op === 'subtract') continue;
          const bounds = frozenBounds(chain, vals, k, c.op);
          const abort = best ? (it: number, L: number) => it === EARLY_REJECT_ITERATION && L > 1.5 * best!.loss : undefined;
          const r = fitFrozen(c.node, samples, bounds, { iterations, lr, lengthScale: extent, patience: 15, tolerance: 1e-3, abort });
          if (!best || r.loss < best.loss) best = { op: c.op, node: r.node, loss: r.loss };
        }
        if (best && best.loss < loss * (1 - 1e-3)) {
          chain[k] = { op: k === 0 ? 'union' : best.op, node: best.node };
          loss = best.loss;
          passChanged = changed = true;
        }
      }
      if (!passChanged) break;
    }
    if (!changed) return cur;
    const r = refine(chainToTree(chain), samples, { ...common, iterations: options.refineIterations ?? 150, patience: 30, tolerance: 1e-4 });
    return r.loss < cur.loss ? r : cur;
  };

  /** Beam search over left-deep trees (see the file comment). */
  const search = (): { res: RefineResult; history: FitStep[] } => {
    // Every single-primitive start is kept (the best first primitive by its own
    // loss is often not the best foundation, e.g. one cylinder spanning two
    // spheres); deeper levels keep the best `beam` partial solutions.
    emit({ type: 'depth', depth: 1, states: 1, bestLoss: Infinity });
    states = expand(null);
    const reached = () => [...finished, ...states].some((s) => s.res.distanceLoss <= target);
    while (states.length) {
      if (reached()) {
        // A solution with this many primitives is good enough: don't grow larger ones.
        finished.push(...states);
        break;
      }
      const next: State[] = [];
      const growable = states.filter((s) => s.prims < maxPrims);
      if (growable.length) emit({ type: 'depth', depth: growable[0].prims + 1, states: growable.length, bestLoss: Math.min(...states.map((s) => s.res.loss)) });
      for (const s of states) {
        const kids = s.prims < maxPrims ? expand(s) : [];
        if (kids.length) next.push(...kids);
        else finished.push(s);
      }
      next.sort((a, b) => a.res.loss - b.res.loss);
      states = refNormals ? distinctStates(next, beam) : next.slice(0, beam);
    }
    // Fewest primitives among solutions within target, else the lowest loss.
    finished.sort((a, b) => {
      const ga = a.res.distanceLoss <= target, gb = b.res.distanceLoss <= target;
      if (ga !== gb) return ga ? -1 : 1;
      return ga ? a.prims - b.prims || a.res.loss - b.res.loss : a.res.loss - b.res.loss;
    });
    if (!finished[0]) throw new Error('fitMesh: reference field has no interior voxels to fit');
    return { res: finished[0].res, history: finished[0].history };
  };

  let current: RefineResult, history: FitStep[];
  // Independent searches on differently seeded search samples (the greedy
  // path is sensitive to them); the best after a full-sample refine wins.
  const restarts = Math.max(1, options.searchRestarts ?? 1);
  let best: { res: RefineResult; history: FitStep[] } | null = null;
  for (let r = 0; r < restarts; r++) {
    if (r > 0) {
      const seed = (searchSampling?.seed ?? options.sampling?.seed ?? 1) + 7919 * r;
      ss = selectSamples(field, { ...options.sampling, ...searchSampling, band, seed });
      if (normalTerm) attachNormals(ss, referenceNormals(field));
      states = [];
      finished.length = 0;
    }
    const out = search();
    if (ss !== samples) out.res = refine({ param: out.res.param, raw: out.res.raw }, samples, { ...common, iterations: options.refineIterations ?? 150, patience: 30, tolerance: 1e-4 });
    if (!best || out.res.loss < best.res.loss) best = out;
  }
  ({ res: current, history } = best!);

  // Replace moves: re-fit each primitive against the rest of the tree frozen,
  // starting from fresh proposals on what the rest gets wrong (and from itself).
  const passes = options.replacePasses ?? 1;
  if (passes > 0 && !normalTerm) current = replacePass(current, passes);

  // Smooth-union refinement: every UNION becomes SMOOTH_UNION(k); k is a
  // (log) parameter refined with the rest, tried from a few starting widths.
  const smoothKs = options.smoothUnion === false ? [] : options.smoothUnion === true || options.smoothUnion === undefined ? [0.5, 1.5] : options.smoothUnion;
  const smoothSub = options.smoothSubtract ?? true;
  const hasU = countOps(current.tree, 'union') > 0, hasS = smoothSub && countOps(current.tree, 'subtract') > 0;
  if (smoothKs.length && (hasU || hasS)) {
    let best = current;
    for (const kv of smoothKs) {
      const tree = toSmooth(current.tree, hasU ? kv * vs : 0, hasS ? kv * vs : 0);
      const r = refine(tree, samples, { ...common, iterations: options.refineIterations ?? 150, patience: 30, tolerance: 1e-4 });
      if (r.loss < best.loss) best = r;
    }
    current = best;
  }

  // Final polish of all parameters with jittered restarts.
  const polished = refine({ param: current.param, raw: current.raw }, samples, {
    ...common, iterations: options.refineIterations ?? 150, lr: lr * 0.5,
    restarts: options.restarts ?? 2, jitter: 0.02, patience: 30, tolerance: 1e-4,
  });
  if (polished.loss < current.loss) current = polished;

  // Optional decaying distance clamp: refine against min(max(d, -c), c) for a
  // shrinking c, focusing the last iterations on the surface; kept only if
  // the (unclamped) loss does not get worse.
  if (options.polishClamp?.length) {
    let x: RefineResult = current;
    for (const c of options.polishClamp) {
      x = refine({ param: x.param, raw: x.raw }, samples, {
        ...common, iterations: options.refineIterations ?? 150, lr: lr * 0.5, patience: 30, tolerance: 1e-4,
        asymmetry: { clamp: c * vs },
      });
    }
    const { distanceLoss } = makeObjective(x.param, samples);
    const L = distanceLoss(x.raw);
    if (L <= current.distanceLoss * (1 + (options.polishClampTolerance ?? 0))) current = { ...x, loss: L, distanceLoss: L };
  }

  emit({ type: 'done', loss: current.distanceLoss, primitives: countPrimitives(current.tree) });
  const grid = Float32Array.from(evaluateTreeOnField(current.tree, field, points));
  const { param: fp, raw: fr } = parameterize(current.tree);
  const fprog = compileProgram(fp);
  return {
    tree: current.tree,
    encoded: encodeRPN(current.tree),
    loss: current.distanceLoss,
    objective: current.loss,
    normalError: normalErrorOnField(field, (p) => new BatchEvaluator(fprog, p).forward(fr)),
    fieldLoss: computeLoss(field.data, grid, band),
    primitiveCount: countPrimitives(current.tree),
    history,
  };
}
