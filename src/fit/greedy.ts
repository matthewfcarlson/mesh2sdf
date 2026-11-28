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
 *     fit each candidate with earlier primitives frozen and a one-sided loss
 *       (UNION: material outside the mesh costs `conservativeWeight` x more;
 *       SUBTRACT: cutting into the mesh does), so partial solutions stay
 *       "inscribed" and leave room for later primitives
 *     refine every parameter of the best `beamWidth` candidates with the
 *       symmetric loss; accept if it drops by > minImprovement
 *     keep the best `beamWidth` partial solutions (beam search), grow them
 *       from their conservative trees, return the best full refine
 *
 * Trees are left-deep (op(op(p1, p2), p3) ...), so the value stack never
 * exceeds 2 and the transform stack never exceeds 2 (translate + rotate).
 */

import type { FieldLoss } from '../rpn/loss';
import { computeLoss } from '../rpn/loss';
import { encodeRPN, type EncodedRPN } from '../rpn/encode';
import {
  box, cylinder, rotate, sphere, subtract, torus, translate, union, type SdfNode,
} from '../rpn/tree';
import { parameterize } from './params';
import { BatchEvaluator, compileProgram } from './program';
import { refine, type RefineResult } from './optimize';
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
    case 'union': case 'intersect': case 'subtract': case 'smoothUnion': return countPrimitives(n.a) + countPrimitives(n.b);
    case 'translate': case 'rotate': case 'scale': return countPrimitives(n.child);
    default: return 1;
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
  const points = gridPoints(field);
  const nw = options.normalWeight ?? 0, ew = options.eikonalWeight ?? 0;
  let normalTerm: NormalTermOptions | undefined;
  if (nw > 0 || ew > 0) {
    if (!samples.nx) attachNormals(samples, referenceNormals(field));
    normalTerm = {
      weight: nw * vs * vs, eikonalWeight: ew * vs * vs,
      band: options.normalBand ?? band, h: (options.normalStep ?? 0.1) * vs,
      maxSamples: options.normalMaxSamples ?? 1500,
    };
  }
  const common = { lengthScale: extent, lr, normalTerm };
  const candCommon = options.normalInCandidates ? common : { lengthScale: extent, lr };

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
    for (let k = 0; k < samples.ref.length; k++) if (Math.abs(samples.ref[k]) <= band) near.push(k);
    const step = Math.max(1, Math.floor(near.length / 256));
    const pick = near.filter((_, i) => i % step === 0);
    return { x: Float64Array.from(pick, (k) => samples.x[k]), y: Float64Array.from(pick, (k) => samples.y[k]), z: Float64Array.from(pick, (k) => samples.z[k]) };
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
    const quick = unique.map((cand) => {
      const base = cand.base;
      const tree = base ? (cand.op === 'union' ? union(base, cand.node) : subtract(base, cand.node)) : cand.node;
      const { param, raw } = parameterize(tree);
      const candSize = parameterize(cand.node).param.size;
      // Parameters are laid out in pre-order, so the new primitive's block is last.
      const mask = Array.from({ length: param.size }, (_, i) => i >= param.size - candSize);
      // UNION: penalize claiming material outside the mesh; SUBTRACT: penalize cutting into it.
      const asymmetry = cand.op === 'union' ? { negative: asym } : { positive: asym };
      const res = refine({ param, raw }, samples, {
        ...candCommon, iterations: options.candidateIterations ?? 60, mask, asymmetry, patience: 15, tolerance: 1e-3,
      });
      return { cand, res };
    });
    quick.sort((a, b) => a.res.loss - b.res.loss);
    const children: State[] = [];
    // The first level has a single parent, so every first primitive gets a full refine.
    for (const { cand, res } of state ? quick.slice(0, expandWidth) : quick) {
      const full = refine({ param: res.param, raw: res.raw }, samples, {
        ...common, iterations: options.refineIterations ?? 150, patience: 30, tolerance: 1e-4,
      });
      const accepted = !state || full.loss < state.res.loss * (1 - minImp);
      const step: FitStep = { primitives: prims, op: cand.op, kind: cand.kind, candidateLoss: res.loss, loss: full.loss, accepted };
      emit({ type: 'candidate', depth: prims, op: cand.op, kind: cand.kind, candidateLoss: res.loss, loss: full.loss, accepted, proposed: unique.length });
      if (accepted) children.push({ res: full, grow: res.tree, prims, history: [...(state?.history ?? []), step] });
    }
    return children;
  };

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
  let current: RefineResult | null = finished[0]?.res ?? null;
  const history = finished[0]?.history ?? [];

  if (!current) throw new Error('fitMesh: reference field has no interior voxels to fit');

  // Final polish of all parameters with jittered restarts.
  const polished = refine({ param: current.param, raw: current.raw }, samples, {
    ...common, iterations: options.refineIterations ?? 150, lr: lr * 0.5,
    restarts: options.restarts ?? 2, jitter: 0.02, patience: 30, tolerance: 1e-4,
  });
  if (polished.loss < current.loss) current = polished;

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
