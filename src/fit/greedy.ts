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
 *   the search grows `searchPrimitives` (all of a budget up to 8, else 3);
 *   then, on the best tree (full sample set; the search uses sparser
 *   `searchSampling`, optionally restarted with other seeds):
 *     greedy extension up to maxPrimitives (`extendGain`): proposals from
 *       residual peaks (proposeFromPeaks) and regions, also as mirrored
 *       pairs when the field has a mirror plane (symmetry.ts), fitted against
 *       the frozen tree; run as a hard chain and in smooth mode
 *       (`extendSmooth`), the better finished tree is kept
 *     replace pass: re-fit each primitive against the frozen rest, from
 *       itself and from fresh proposals on what the rest gets wrong
 *     smooth refinement: UNION -> SMOOTH_UNION, SUBTRACT -> SMOOTH_SUBTRACT
 *       with a fitted blend width k, kept if better
 *     polish with jittered restarts (and optionally a decaying distance clamp)
 *
 * Trees are left-deep (op(op(p1, p2), p3) ...), so the value stack never
 * exceeds 2 and the transform stack never exceeds 2 (translate + rotate).
 */

import { makeEvaluator, nodeSphere, pointsNear, sphereGap } from './chain-eval';
import { primitiveOpenness, thinClosedLinks } from './local-thickness';
import type { FieldLoss } from '../rpn/loss';
import { computeLoss } from '../rpn/loss';
import { encodeRPN, type EncodedRPN } from '../rpn/encode';
import {
  box, cylinder, rotate, smoothSubtract, smoothUnion, sphere, subtract, torus, translate, union, type SdfNode,
} from '../rpn/tree';
import { appendBounds, chainToTree, evaluateNode, fitAppended, fitFrozen, frozenBounds, treeToChain, type ChainLink, type FrozenBounds } from './chain';
import { decode, parameterize, type Parameterization } from './params';
import { annealStructure, linkParamRanges, linksToTree, treeToLinks, type AnnealOptions, type AnnealProgress, type Link } from './anneal';
import { parallel, runFitCpu, runJobs, type FitGen, type FitJob, type GpuJobOuterSpec, type JobOptions } from './jobs';
import { BatchEvaluator, compileProgram } from './program';
import { downsampleField } from './downsample';
import { makeObjective, refine, type RefineResult } from './optimize';
import { attachNormals, normalErrorOnField, type NormalErrorStats, type NormalTermOptions } from './normal-loss';
import { ALL_GENERATORS, proposeFromPeaks, proposeFromRegions, type ProposalGenerator } from './proposals';
import { mirrorTies, tiedLinkPartners, type ParamTies } from './mirror-ties';
import { detectSymmetry, fitFrozenMirrored, mirroredSamples, mirrorNode, offsetFromPlane, withReflections, type MirrorPlane } from './symmetry';
import { GRID_FAR_WEIGHT, gridPoints, HYBRID_VOLUME_WEIGHT, normalizeSampling, referenceNormals, selectSamples, voxelCenter, voxelSizeOf, type ReferenceField, type SampleMode, type SampleOptions, type SampleSet } from './samples';
import type { Mesh } from '../mesh/types';
import { buildBvh, type Bvh } from '../sdf/bvh';
import { computeDistanceFieldCPU } from '../sdf/cpu-distance-field';
import { hybridSampleSet, surfaceSampleSet, SURFACE_SAMPLES_BVH_MIN_TRIANGLES, FEATURE_CELL, triangleCurvature, triangleResidual, type SurfaceSampleSet } from './surface-samples';
import { makePointSpace, pointAxisCandidates, pointPeaks, pointRegions } from './point-proposals';
import type { PeakOptions, Proposal, ProposalOptions } from './proposals';
import { linkMask, mirrorGroups, removalCosts, removalNeighbours, type Removal, type RemovalCost } from './prune';
import { ellipsoidInitTree } from './ellipsoid-init';
import { featurePass } from './feature-pass';
import { insideComponents, makeRoughnessProbe, nearSurfaceErrorQuantile, treeRoughness } from './roughness';
import { DEFAULT_KINDS, generatorKinds, hasExtraKinds, PEAK_KINDS, withKindVariants, type PrimitiveKind } from './kinds';

export type { PrimitiveKind } from './kinds';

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
  | {
      /** Greedy extension step (after the beam search) */
      type: 'extend';
      primitives: number;
      loss: number;
      /** Primitives added by this step (2 for a mirrored pair, 0 if it stopped) */
      added: number;
      kind: string;
    }
  | {
      /** A phase of the fit started (extension, replace pass, smoothing, polish) */
      type: 'stage';
      stage: 'resample' | 'extend' | 'replace' | 'smooth' | 'polish' | 'anneal';
      message: string;
    }
  | {
      /** Primitives removed from the chain by a prune / swap step (FitOptions.prune) */
      type: 'prune';
      primitives: number;
      loss: number;
      removed: number;
      kind: string;
    }
  | ({
      /** One iteration of the annealing stage (see anneal.ts) */
      type: 'anneal';
    } & AnnealProgress)
  | { type: 'done'; loss: number; primitives: number };

export interface FitOptions {
  /** Max primitives in the final tree; default 4 */
  maxPrimitives?: number;
  /**
   * Primitive kinds to propose; default DEFAULT_KINDS (sphere, box, cylinder,
   * torus, plane; 'plane' is used only by the planeCut generator). The extra
   * kinds 'roundBox', 'ellipsoid' (seeded from box proposals) and 'capsule'
   * (from cylinder proposals) are opt-in, see kinds.ts.
   */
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
  /**
   * Sample selection. `mode` (or a bare mode string) picks the source:
   * 'grid' (default) voxel centres of the field; 'surface' / 'hybrid'
   * mesh-derived samples with exact distances (needs `mesh`, see
   * SampleMode). With a mesh mode the structure proposals also run on the
   * samples (point-proposals.ts); the field is still used for the volume
   * bounds, the voxel length scale, mirror-symmetry detection and the
   * reported fieldLoss / normalError. Far-field weights: grid `farWeight`
   * defaults to GRID_FAR_WEIGHT (0.1; `{ farWeight: 1 }` reproduces the
   * fits made before that default), hybrid `volumeWeight` to
   * HYBRID_VOLUME_WEIGHT (0.1). The reported `loss` uses these weights.
   */
  sampling?: SampleOptions | SampleMode;
  /** The mesh the field was computed from (required by sampling mode 'surface' / 'hybrid') */
  mesh?: Mesh;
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
  /**
   * Primitives grown by the beam search; the rest of the budget is filled by
   * the greedy extension (see `extendGain`). Default maxPrimitives up to 8,
   * else 3: with a large budget a short search plus the extension does
   * better than a deep beam search (suzanne, 24 primitives: weighted RMS
   * 0.26 -> 0.22 voxel).
   */
  searchPrimitives?: number;
  /**
   * Greedy extension after the search, while the budget lasts: each step
   * proposes primitives (and mirrored pairs) from what the current tree gets
   * wrong, fits them against the frozen tree at the end of the chain or
   * before its first SUBTRACT, full-refines the best `extendWidth`, and
   * accepts the best gain per primitive if the loss drops by more than this
   * fraction. Default 0.003; 0 disables the extension.
   */
  extendGain?: number;
  /**
   * Extension modes, each run from the search result (the best finished
   * tree is kept): 0 = hard chain with insertions (smoothed afterwards);
   * k > 0 = smooth mode, where the tree is smoothed first (see
   * `smoothUnion`) and candidates are appended as SMOOTH_UNION /
   * SMOOTH_SUBTRACT with blend width k voxels (refined later).
   * Default [0, 1] (both; doubles the extension time).
   */
  extendSmooth?: number | number[];
  /** Candidates per extension step given a full refine; default 3 */
  extendWidth?: number;
  /**
   * Multiplier on a mirrored pair's gain per primitive when ranking extension
   * candidates: pairs keep symmetric parts symmetric; default 1.3
   */
  pairBias?: number;
  /**
   * Mirror symmetry used by the extension: 'auto' (default) detects a plane
   * (symmetry.ts) and proposes off-plane primitives also as mirrored pairs
   * with tied parameters; 'none' disables; 'x' / 'y' / 'z' forces a plane
   * through the volume centre.
   */
  symmetry?: 'auto' | 'none' | 'x' | 'y' | 'z';
  /**
   * Start from this left-deep UNION / SUBTRACT tree instead of running the
   * beam search (refined, then extended up to maxPrimitives).
   */
  initialTree?: SdfNode;
  /**
   * Start of the fit when no `initialTree` is given: 'search' (default) the
   * greedy beam search; 'ellipsoids' a union of k-means ellipsoids of the
   * inside voxels, mirrored when the field has a mirror plane
   * (ellipsoid-init.ts), refined and then extended like an initialTree.
   */
  init?: 'search' | 'ellipsoids';
  /** Primitives of the 'ellipsoids' init (the extension fills the rest of the budget); default maxPrimitives */
  initPrimitives?: number;
  /**
   * Weight of the roughness add-on to the extension's selection / acceptance
   * score: score = loss + roughnessWeight * voxel^2 * roughness, roughness
   * the mean local curvature variation (1/voxel) on a probe of near-surface
   * samples (roughness.ts). Forward evaluations only; the Adam loss is
   * unchanged. Default 0 (off).
   */
  roughnessWeight?: number;
  /**
   * Roughness inside the Adam loss, as a final CPU polish of all parameters
   * (RESEARCH.md 2026-11-29 "feature fits"): objective = distance loss +
   * roughnessPolish * voxel^2 * smoothed roughness on a near-surface probe
   * (roughness.ts RoughnessObjective, `roughnessPolishProbe` points), mirror
   * ties kept. Runs on the CPU also under the GPU backend. Default 0 (off).
   */
  roughnessPolish?: number;
  /** Probe points of roughnessPolish; default 1024 */
  roughnessPolishProbe?: number;
  /** Adam iterations of roughnessPolish; default 150 */
  roughnessPolishIterations?: number;
  /**
   * Parameters roughnessPolish may move: 'all', or 'blends' (only the
   * smooth-union widths k: joins get rounder, shapes cannot shrink away).
   * Default 'all'.
   */
  roughnessPolishParams?: 'all' | 'blends';
  /**
   * roughnessPolish keeps the sizes of primitives thinner than this many
   * voxels (primitiveThickness) fixed, so it cannot thin out or cut off thin
   * parts (a teapot handle); they may still move and blend. Default 0 (off).
   */
  roughnessPolishKeepThin?: number;
  /** roughnessPolish keeps the blend widths of smooth cuts (SMOOTH_SUBTRACT k) fixed: a wider cut blend removes material. Default false. */
  roughnessPolishKeepCuts?: boolean;
  /**
   * Normal agreement inside the polish (RESEARCH.md 2026-11-30 "normal-aware
   * polish"): adds normalPolish * voxel^2 * mean(1 - n_ref . n_fit) over
   * near-surface samples (normal-loss.ts NormalObjective) to the roughness
   * polish's objective, with the same guards and masks. The distance loss is
   * blind to orientation errors (soft eyes, brow ridges). Runs the polish even
   * when roughnessPolish is 0. Default 0 (off).
   */
  normalPolish?: number;
  /** Finite-difference step of normalPolish's fit gradient (voxels); default 0.5 */
  normalPolishStep?: number;
  /**
   * Feature pass after the polish (feature-pass.ts): seeds up to this many
   * primitives where the fit's normals disagree with the reference, accepted
   * on normal-loss gain. Needs room under maxPrimitives (see featureReserve).
   * Default 0 (off).
   */
  featurePass?: number;
  /** Allowed relative roughness rise of a feature (negative: no roughness test); default 0.05 */
  featureMaxRoughnessRise?: number;
  /** Primitives the extension leaves free for the feature pass; default 0 */
  featureReserve?: number;
  /** Normal weight of the feature pass's refines (x voxel^2); default normalPolish or 3 */
  featureNormalWeight?: number;
  /**
   * Smallest primitive the extension may add: candidates whose bounding
   * radius is below this many voxels are dropped. Default 0 (off).
   */
  minPrimitiveSize?: number;
  /**
   * Thinnest primitive the extension may add: candidates whose smallest
   * half-extent (primitiveThickness: ellipsoid min semi-axis, capsule radius,
   * ...) is below this many voxels are dropped (thin bars / horns).
   * Default 0 (off).
   */
  minPrimitiveThickness?: number;
  /**
   * Adaptive minPrimitiveThickness: when > 0, a candidate thinner than the
   * floor is still kept where the reference shape is a free-standing thin
   * part, i.e. its openness (primitiveOpenness, local-thickness.ts: median
   * over the candidate's core of the outside fraction of the reference in a
   * ball of radius 2 x thickness + 1 voxel) is at least this. A teapot handle,
   * spout or ear measures ~0.8-0.85, a bar or horn on a body (suzanne's brow)
   * ~0.55-0.65. Default 0 (fixed floor).
   */
  thinPartOpenness?: number;
  /**
   * Candidates below the thickness floor (minPrimitiveThickness, after
   * thinPartOpenness) are thickened to the floor (thickenTo: their thin
   * half-extents raised) and kept for the refine instead of being dropped, so
   * the extension still covers the region (dropping them can end the
   * extension early). Default false.
   */
  thickenThin?: boolean;
  /**
   * Openness-aware thickness floor on the ellipsoid init (init: 'ellipsoids',
   * voxels; RESEARCH.md 2026-11-30 "openness floor on the ellipsoid init").
   * The k-means ellipsoids are thick when built, but the first refine thins
   * some of them into ridges on the body (suzanne's brow nubs at 32^3). After
   * that refine, links thinner than this whose openness (primitiveOpenness)
   * is below `initThinOpenness` are handled by `initThinMode` and the init is
   * refined again (up to 3 rounds; a mirrored partner goes with its link).
   * Default 0 (off).
   */
  initMinThickness?: number;
  /** Openness at or above which a thin init link is a free-standing thin part and kept (initMinThickness); default 0.7 */
  initThinOpenness?: number;
  /**
   * What initMinThickness does with a thin, low-openness init link: 'drop'
   * removes it (default); 'thicken' raises its thin half-extents to the floor
   * (thickenTo) and drops it if a later round finds it thin again;
   * 'recluster' rebuilds the k-means init with that many fewer primitives
   * (later rounds drop).
   */
  initThinMode?: 'drop' | 'thicken' | 'recluster';
  /**
   * initMinThickness keeps the init unchanged when a round would increase the
   * significant inside components on the field grid or grow the p99
   * near-surface error by more than 15 % + 0.1 voxel (the roughness polish
   * guards). Default false.
   */
  initThinGuard?: boolean;
  /**
   * Clean recipe (resolveCleanDefaults): default on for budgets 16..48, so
   * smaller budgets keep the old path; true forces it at any budget, false
   * disables it. Fills only options left undefined.
   */
  clean?: boolean;
  /**
   * With a mirror plane: the extension adds off-plane primitives only as
   * mirrored pairs (no unpaired singles away from the plane), so the fit stays
   * symmetric. Default false.
   */
  mirrorPairsOnly?: boolean;
  /**
   * With a mirror plane: tie mirrored link pairs (and on-plane links to
   * themselves) exactly in every all-parameter and local refine, so one set
   * of parameters is optimised and the partner is its reflection
   * (mirror-ties.ts). Pairs are detected from the current values (within
   * 1.5 voxels) and snapped at the start of each refine. 'pairs': only
   * mirrored pairs (on-plane links refine freely). Default false.
   */
  tieMirror?: boolean | 'pairs';
  /** History reported for `initialTree` */
  initialHistory?: FitStep[];
  /**
   * Coarse-to-fine: on fields of resolution >= 32 (even), first fit this
   * fraction of the primitive budget on the 2x box-downsampled field, then
   * refine that tree on the full field and extend it there. Default 0 (off).
   */
  coarseToFine?: number;
  /** Called synchronously as the search progresses */
  onProgress?: (event: FitProgressEvent) => void;
  /**
   * 'cpu' (default): fitMesh. 'gpu': batched WebGPU refines, async; call
   * fitMeshGpu(device, field, options) from src/fit-gpu (fitMesh throws).
   */
  backend?: 'cpu' | 'gpu';
  /**
   * Opt-in annealing over the tree structure after the greedy result (see
   * anneal.ts): add / delete / merge / swap op / change kind / reorder /
   * jitter / mirror-split moves with short refines, Metropolis acceptance on
   * loss / voxel^2 + lambda * primitives. Default off.
   */
  anneal?: AnnealOptions;
  /**
   * Large-budget mode of the greedy extension (see ScaleOptions). Default
   * on when maxPrimitives > SCALE_AUTO_BUDGET (24), so smaller budgets keep
   * the exact old path; true / an object forces it, false disables it.
   * The same budgets also default `primitives`, `extendSmooth` and `smoothUnion`
   * to the smooth-look set when unset (resolveLargeBudgetDefaults); budgets
   * 16..48 get the clean recipe first (resolveCleanDefaults), which sets them.
   */
  scale?: boolean | ScaleOptions;
  /**
   * Removal moves in the large-budget extension (see PruneOptions). Only
   * applies with `scale`; default on when maxPrimitives > SCALE_AUTO_BUDGET
   * (and so off for every budget that keeps the old path). false disables.
   */
  prune?: boolean | PruneOptions;
}

/**
 * Removal moves of the large-budget extension (RESEARCH.md 2026-11-29
 * "removal moves"). The extension only appends, so later unions can fill what
 * earlier subtracts carved and joint refines leave earlier primitives without
 * effect. Every `every` added primitives, and whenever the budget is full, the
 * links (mirrored pairs as one group, see mirrorGroups) are ranked by their
 * exact marginal loss (removalCosts: culled chain evaluation on the points the
 * link touches); removals whose cost per primitive is at most `tolerance` of
 * the loss are taken directly, the cheapest `candidates` above that get a
 * local refine of their neighbours first. At a full budget with nothing dead,
 * up to `swaps` times the cheapest group is removed when its refined cost is
 * below the recent add gain per primitive and the freed slot is refilled by
 * the next add; the swap is kept only if the loss ends below the start. The
 * extension returns its lowest-loss state; links whose removal is free
 * (cost <= 1e-6) are dropped at the end.
 */
export interface PruneOptions {
  /** Relative loss increase allowed per removed primitive; default the local mode's extendGain (an add must gain more) */
  tolerance?: number;
  /** Removal candidates given a local refine per step; default 4 */
  candidates?: number;
  /** Prune every this many added primitives (and at a full budget); default 8 */
  every?: number;
  /** Removed primitives over the whole extension (swaps included); default round(maxPrimitives / 2) */
  maxRemovals?: number;
  /** Swap attempts at a full budget; default 4 */
  swaps?: number;
}

/** Budgets above this use the large-budget extension (FitOptions.scale) by default. */
export const SCALE_AUTO_BUDGET = 24;

/** Large-budget defaults ("smooth look", RESEARCH.md 2026-11-29): rounded boxes in place of hard boxes, smooth-only extension, wider blends. */
export const LARGE_BUDGET_KINDS: PrimitiveKind[] = ['sphere', 'cylinder', 'torus', 'plane', 'roundBox'];
export const LARGE_BUDGET_EXTEND_SMOOTH = 1;
export const LARGE_BUDGET_SMOOTH_UNION = [1.5, 3];

/**
 * For maxPrimitives > SCALE_AUTO_BUDGET, fills `primitives`, `extendSmooth` and
 * `smoothUnion` with the large-budget defaults, each only when the caller left it
 * undefined; budgets <= 24 return the options unchanged (same object).
 */
export function resolveLargeBudgetDefaults(options: FitOptions): FitOptions {
  if ((options.maxPrimitives ?? 4) <= SCALE_AUTO_BUDGET) return options;
  if (options.primitives !== undefined && options.extendSmooth !== undefined && options.smoothUnion !== undefined) return options;
  return {
    ...options,
    primitives: options.primitives ?? LARGE_BUDGET_KINDS,
    extendSmooth: options.extendSmooth ?? LARGE_BUDGET_EXTEND_SMOOTH,
    smoothUnion: options.smoothUnion ?? LARGE_BUDGET_SMOOTH_UNION,
  };
}

/** roughnessPolish guard: the polished fit's p99 near-surface error may be at most this times the unpolished one (+ 0.1 voxel) */
export const ROUGH_POLISH_P99_SLACK = 1.15;
/** Smallest grid of the polish's component guard when the normal term is on (see roughnessPolishOf) */
export const POLISH_GUARD_MIN_RES = 64;
/** Budgets that default to the clean recipe (resolveCleanDefaults), inclusive. */
export const CLEAN_MIN_BUDGET = 16;
export const CLEAN_MAX_BUDGET = 48;
/** Clean recipe (RESEARCH.md 2026-11-29 "clean fits"): organic kinds, ellipsoid init, roughness / size / symmetry priors. */
export const CLEAN_KINDS: PrimitiveKind[] = ['sphere', 'ellipsoid', 'capsule'];
/**
 * From this budget the clean recipe ties on-plane links too (tieMirror true);
 * below it only mirrored pairs ('pairs'): at 16 the fully tied fit lost an
 * ear on one seed (RESEARCH.md 2026-11-29 tied mirror pairs).
 */
export const CLEAN_TIE_ALL_BUDGET = 24;
/** roughnessPolish weight of the clean recipe (RESEARCH.md 2026-11-29 "feature fits") */
export const CLEAN_ROUGHNESS_POLISH = 0.3;
/** Most primitives of the clean recipe's ellipsoid init (more k-means clusters fragment thin parts) */
export const CLEAN_INIT_MAX = 18;

/**
 * Fills the clean-recipe defaults when `clean` is true, or left undefined
 * with CLEAN_MIN_BUDGET <= maxPrimitives <= CLEAN_MAX_BUDGET: primitives
 * CLEAN_KINDS, init 'ellipsoids' with min(18, round(0.75 maxPrimitives))
 * primitives, smooth-only extension (extendSmooth 1, smoothUnion [1.5, 3]),
 * replacePasses 0, roughnessWeight 0.3, minPrimitiveSize 2, mirrorPairsOnly, and
 * tieMirror (true from CLEAN_TIE_ALL_BUDGET, 'pairs' below it), and the
 * roughness polish (roughnessPolish CLEAN_ROUGHNESS_POLISH, keeping the sizes of
 * primitives thinner than 3 voxels and the smooth-cut widths).
 * Each option only when the caller left it undefined. Other budgets (and
 * clean: false) return the same options object.
 */
export function resolveCleanDefaults(options: FitOptions): FitOptions {
  const n = options.maxPrimitives ?? 4;
  if (options.clean === false || (options.clean === undefined && (n < CLEAN_MIN_BUDGET || n > CLEAN_MAX_BUDGET))) return options;
  return {
    ...options,
    primitives: options.primitives ?? CLEAN_KINDS,
    init: options.init ?? 'ellipsoids',
    initPrimitives: options.initPrimitives ?? Math.min(CLEAN_INIT_MAX, Math.round(0.75 * n)),
    extendSmooth: options.extendSmooth ?? 1,
    smoothUnion: options.smoothUnion ?? [1.5, 3],
    replacePasses: options.replacePasses ?? 0,
    roughnessWeight: options.roughnessWeight ?? 0.3,
    minPrimitiveSize: options.minPrimitiveSize ?? 2,
    mirrorPairsOnly: options.mirrorPairsOnly ?? true,
    tieMirror: options.tieMirror ?? (n >= CLEAN_TIE_ALL_BUDGET ? true : 'pairs'),
    roughnessPolish: options.roughnessPolish ?? CLEAN_ROUGHNESS_POLISH,
    roughnessPolishKeepThin: options.roughnessPolishKeepThin ?? 3,
    roughnessPolishKeepCuts: options.roughnessPolishKeepCuts ?? true,
  };
}

/**
 * Large-budget extension: per-primitive cost about O(1) instead of an
 * all-parameter refine of the whole tree per accepted primitive.
 * - Local joint refinement: an accepted candidate is refined together with
 *   its `neighbours` nearest links (bounding-sphere gap), every other
 *   parameter masked, on the samples it can affect (pointsNear: within
 *   |model| + `margin` voxels of a free link's bounding sphere). The result
 *   is re-scored exactly on the full sample set (f64, ChainEvaluator).
 * - Batched accepts: up to `batch` spatially separated candidates (sphere
 *   gap > margin, disjoint free sets) are refined in one batch and accepted
 *   together if their merge beats the best single one.
 * - A global all-parameter refine (`polishIterations`) every `polishEvery`
 *   added primitives; the usual smoothing / polish stages at the end.
 * - extendGain (of the local mode) defaults to min(0.003, 0.0064 /
 *   maxPrimitives) (small residuals still count), replacePasses to 0 (each link would need a full
 *   proposal pass).
 * - When no region passes, the next-ranked fits are tried (3 rounds), then
 *   one global refine and fresh proposals, before the extension stops.
 */
export interface ScaleOptions {
  /** Existing links refined with each new primitive; default 12 */
  neighbours?: number;
  /** Adam iterations of the local refine; default 200 */
  localIterations?: number;
  /** Slack of the local sample region, voxels; default 4 */
  margin?: number;
  /** Separated candidates accepted per round; default max(1, round(maxPrimitives / 32)) */
  batch?: number;
  /** Global refine every this many added primitives (0: never); default 16 */
  polishEvery?: number;
  /** Iterations of that global refine; default 60 */
  polishIterations?: number;
  /** Proposal seeds per op (residual peaks); default max(24, 3 * batch) */
  seeds?: number;
  /**
   * The local mode starts at this many primitives (or when the global-refine
   * extension finds nothing earlier); default SCALE_AUTO_BUDGET (24), so a
   * large budget first builds what a budget-24 fit would
   */
  from?: number;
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
  /** Samples in the fit's full sample set (grid voxels or mesh samples) */
  sampleCount?: number;
  /** Sample source used ('grid' / 'surface' / 'hybrid') */
  sampling?: SampleMode;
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

/** Primitive type under a node's transforms. */
function primitiveKindOf(n: SdfNode): string {
  return n.type === 'translate' || n.type === 'rotate' || n.type === 'scale' ? primitiveKindOf(n.child) : n.type;
}

/** Mask of the smooth-union blend widths (k) of a parameterization. */
function blendMask(param: Parameterization): boolean[] {
  const m = new Array<boolean>(param.size).fill(false);
  for (const sp of param.specs) if (/\.smoothUnion\.k$/.test(sp.name)) for (let j = 0; j < sp.size; j++) m[sp.index + j] = true;
  return m;
}

/** Mask with the size parameters of primitives thinner than `minThick` (world) set false, everything else true. */
function thinSizeMask(param: Parameterization, minThick: number, keepCuts = false): boolean[] {
  const m = new Array<boolean>(param.size).fill(true);
  if (keepCuts) for (const sp of param.specs) if (/\.smoothSubtract\.k$/.test(sp.name)) for (let j = 0; j < sp.size; j++) m[sp.index + j] = false;
  const thin = new Set<number>();
  let id = 0;
  const walk = (n: SdfNode) => {
    const me = id++;
    if (n.type !== 'translate' && n.type !== 'rotate' && n.type !== 'scale' && !('a' in n) && primitiveThickness(n) < minThick) thin.add(me);
    if ('a' in n) { walk(n.a); walk(n.b); } else if ('child' in n) walk(n.child);
  };
  walk(param.template);
  for (const sp of param.specs) {
    const id0 = Number(/^n(\d+)\./.exec(sp.name)?.[1]);
    if (thin.has(id0)) for (let j = 0; j < sp.size; j++) m[sp.index + j] = false;
  }
  return m;
}

/** Smallest half-extent of a primitive (through translate / rotate / scale); Infinity for planes and operators. */
export function primitiveThickness(n: SdfNode): number {
  switch (n.type) {
    case 'translate': case 'rotate': return primitiveThickness(n.child);
    case 'scale': return n.s * primitiveThickness(n.child);
    case 'sphere': case 'capsule': return n.r;
    case 'ellipsoid': return Math.min(...n.r);
    case 'cylinder': return Math.min(n.r, n.halfHeight);
    case 'box': return Math.min(...n.h);
    case 'roundBox': return Math.min(...n.h) + n.r;
    case 'torus': return n.minor;
    case 'roundCone': return Math.min(n.r1, n.r2);
    case 'roundCylinder': return Math.min(n.r, n.halfHeight) + n.rr;
    default: return Infinity;
  }
}

/** The primitive with every half-extent below `t` raised to `t` (the inverse of primitiveThickness; through translate / rotate / scale). */
export function thickenTo(n: SdfNode, t: number): SdfNode {
  const mx = (v: number, rest = 0) => Math.max(v, t - rest);
  switch (n.type) {
    case 'translate': case 'rotate': return { ...n, child: thickenTo(n.child, t) };
    case 'scale': return { ...n, child: thickenTo(n.child, t / n.s) };
    case 'sphere': case 'capsule': return { ...n, r: mx(n.r) };
    case 'ellipsoid': return { ...n, r: [mx(n.r[0]), mx(n.r[1]), mx(n.r[2])] };
    case 'cylinder': return { ...n, r: mx(n.r), halfHeight: mx(n.halfHeight) };
    case 'box': return { ...n, h: [mx(n.h[0]), mx(n.h[1]), mx(n.h[2])] };
    case 'roundBox': return { ...n, h: [mx(n.h[0], n.r), mx(n.h[1], n.r), mx(n.h[2], n.r)] };
    case 'torus': return { ...n, minor: mx(n.minor) };
    case 'roundCone': return { ...n, r1: mx(n.r1), r2: mx(n.r2) };
    case 'roundCylinder': return { ...n, r: mx(n.r, n.rr), halfHeight: mx(n.halfHeight, n.rr) };
    default: return n;
  }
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
  return Float64Array.from(makeEvaluator(param, points).forward(raw));
}

/**
 * Fit a primitive CSG tree to a reference distance field (CPU backend).
 * Returns the tree, its RPN encoding, the losses and the step history.
 * For `backend: 'gpu'` use fitMeshGpu (src/fit-gpu/fit-mesh.ts), which is async.
 */
export function fitMesh(field: ReferenceField, options: FitOptions = {}): FitResult {
  if (options.backend === 'gpu') throw new Error("fitMesh: backend 'gpu' is async; use fitMeshGpu(device, field, options)");
  return runFitCpu(fitMeshCore(field, options, CPU_BACKEND));
}

/** Default sampling mode of fitMeshFromMesh. */
export const MESH_FIT_DEFAULT_SAMPLING: SampleMode = 'hybrid';

/**
 * fitMesh straight from a mesh: computes a `resolution`^3 (default 32) CPU
 * field for the volume bounds, voxel scale, symmetry detection and the
 * reported field losses (or uses `field`), and fits on mesh-derived samples
 * (default sampling mode MESH_FIT_DEFAULT_SAMPLING).
 */
export function fitMeshFromMesh(mesh: Mesh, options: FitOptions & { resolution?: number; field?: ReferenceField } = {}): FitResult {
  const { resolution, field: given, ...rest } = options;
  const field = given ?? computeDistanceFieldCPU(mesh, { resolution: resolution ?? 32 });
  return fitMesh(field, { sampling: MESH_FIT_DEFAULT_SAMPLING, ...rest, mesh });
}

/** How the core batches its work (see jobs.ts). */
export interface FitBackendInfo {
  /** Merge independent sub-searches (beam states, extension modes) into one batch per round */
  lockstep: boolean;
  /** Jobs run on the GPU: mirrored pairs use reflected sample sets, losses are re-scored in f64 at the end */
  gpu: boolean;
}

export const CPU_BACKEND: FitBackendInfo = { lockstep: false, gpu: false };

/** Mirror plane used by the extension for `options.symmetry` (null: none). */
export function resolveMirror(field: ReferenceField, symmetry: FitOptions['symmetry'] = 'auto'): MirrorPlane | null {
  if (symmetry === 'none') return null;
  if (symmetry === 'auto') return detectSymmetry(field);
  const axis = ({ x: 0, y: 1, z: 2 } as const)[symmetry];
  const b = field.bounds;
  return { axis, center: ([b.min.x + b.max.x, b.min.y + b.max.y, b.min.z + b.max.z][axis]) / 2 };
}

/** Clamp bounds as a GPU outer spec. */
const clampOuter = (b: FrozenBounds): GpuJobOuterSpec => ({ mode: 'clamp', sign: b.sign, lo: b.lo, hi: b.hi });

/** Memoize a lazily computed value. */
function lazy<T>(f: () => T): () => T {
  let v: T | undefined, done = false;
  return () => {
    if (!done) { v = f(); done = true; }
    return v as T;
  };
}

/**
 * The fit as a generator of job batches (see jobs.ts): drive it with
 * runFitCpu (fitMesh) or the GPU driver (fitMeshGpu).
 */
export function* fitMeshCore(field: ReferenceField, options00: FitOptions, backend: FitBackendInfo): FitGen<FitResult> {
  const options0 = resolveLargeBudgetDefaults(resolveCleanDefaults(options00));
  const sopts = normalizeSampling(options0.sampling);
  type Normalized = Omit<FitOptions, 'sampling'> & { sampling?: SampleOptions };
  const options: Normalized = typeof options0.sampling === 'string' ? { ...options0, sampling: sopts } : options0 as Normalized;
  const mode: SampleMode = sopts?.mode ?? 'grid';
  const meshMode = mode !== 'grid';
  if (meshMode && !options.mesh) throw new Error(`fitMesh: sampling mode '${mode}' needs options.mesh`);
  const c2f = meshMode ? 0 : options.coarseToFine ?? 0;
  if (c2f > 0 && !options.initialTree && field.resolution >= 32 && field.resolution % 2 === 0 && (options.maxPrimitives ?? 4) > 1) {
    const ds = downsampleField(field.data, field.resolution, 2);
    const coarse = yield* fitMeshCore({ data: ds.data, resolution: ds.resolution, bounds: field.bounds }, {
      ...options, coarseToFine: 0, sampling: { ...options.sampling, band: undefined },
      maxPrimitives: Math.max(1, Math.round(c2f * (options.maxPrimitives ?? 4))),
      smoothUnion: false, replacePasses: 0, restarts: 0,
    }, backend);
    return yield* fitMeshCore(field, { ...options, coarseToFine: 0, initialTree: coarse.tree, initialHistory: coarse.history }, backend);
  }
  const vs = voxelSizeOf(field);
  const extent = field.bounds.max.x - field.bounds.min.x;
  const maxPrims = options.maxPrimitives ?? 4;
  const searchPrims = Math.max(1, Math.min(maxPrims, options.searchPrimitives ?? (maxPrims > 8 ? 3 : maxPrims)));
  const kinds = options.primitives ?? DEFAULT_KINDS;
  const generators = options.generators ?? ALL_GENERATORS;
  const refNormals = generators.length && !meshMode ? referenceNormals(field) : null;
  const emit = options.onProgress ?? (() => {});
  const minImp = options.minImprovement ?? 0.1;
  const target = options.targetLoss ?? (0.1 * vs) ** 2;
  const lr = options.lr ?? 0.02;
  const band = options.sampling?.band ?? 2 * vs;
  // Mesh-derived samples (surface / hybrid) share one BVH.
  let bvh: Bvh | undefined;
  // Importance sampling of the shells (surface-samples.ts): per-triangle
  // curvature (once per fit) and the current tree's residual (redrawn).
  const residualW = meshMode ? sopts?.residualWeight ?? 0 : 0;
  let triCurvature: Float64Array | undefined;
  let triResidual: Float64Array | undefined;
  /** Feature filter cell: FEATURE_CELL shell length scales (default padded-volume diagonal / 32, as in surface-samples.ts). */
  const curvatureCell = (o: SampleOptions) => {
    const b = field.bounds;
    return FEATURE_CELL * (o.lengthScale ?? Math.hypot(b.max.x - b.min.x, b.max.y - b.min.y, b.max.z - b.min.z) / 32);
  };
  const meshSet = (o: SampleOptions): SurfaceSampleSet => {
    const mesh = options.mesh!;
    if (!bvh && mesh.triangleCount >= SURFACE_SAMPLES_BVH_MIN_TRIANGLES) bvh = buildBvh(mesh);
    if ((o.curvatureWeight ?? 0) > 0 && !triCurvature) triCurvature = triangleCurvature(mesh, curvatureCell(o));
    const so = {
      seed: o.seed, surfaceCount: o.surfaceCount, volumeCount: o.volumeCount, offsets: o.offsets, lengthScale: o.lengthScale,
      band: o.band, bounds: field.bounds, voxelSize: vs, bvh,
      areaWeight: o.areaWeight, curvatureWeight: o.curvatureWeight, residualWeight: o.residualWeight, featureClamp: o.featureClamp,
      importanceBias: o.importanceBias, curvature: triCurvature, residual: triResidual,
    };
    const set = mode === 'hybrid' ? hybridSampleSet(mesh, field, so) : surfaceSampleSet(mesh, so);
    const vw = mode === 'hybrid' ? o.volumeWeight ?? HYBRID_VOLUME_WEIGHT : 1;
    if (vw !== 1) for (let i = 0; i < set.weight.length; i++) if (set.kind[i] === 1) set.weight[i] *= vw;
    return set;
  };
  const makeSet = (o: SampleOptions): SampleSet =>
    (meshMode ? meshSet(o) : selectSamples(field, { ...o, farWeight: o.farWeight ?? GRID_FAR_WEIGHT }));
  let samples: SampleSet = makeSet({ ...options.sampling, band });
  // Search samples: optionally sparser (searchSampling), the rest uses `samples`.
  const searchSampling: SampleOptions | undefined = options.searchSampling
    ?? (meshMode
      ? { surfaceCount: Math.round((sopts?.surfaceCount ?? 8192) / 4), volumeCount: Math.round((sopts?.volumeCount ?? 4096) / 8) }
      : field.resolution >= 24 ? { stride: Math.max(2, Math.round(field.resolution / 8)), maxNear: 2000 } : undefined);
  let ss: SampleSet = searchSampling ? makeSet({ ...options.sampling, ...searchSampling, band }) : samples;
  const points = gridPoints(field);

  // Structure proposals: on the grid (voxel residuals of the field) or, with
  // mesh samples, on the full sample set (point-proposals.ts).
  interface Proposer {
    model(tree: SdfNode): Float64Array;
    axis(model: Float64Array | null, op: 'union' | 'subtract', kinds: PrimitiveKind[]): Proposal[];
    regions: ((model: Float64Array | null, op: 'union' | 'subtract', o: ProposalOptions) => Proposal[]) | null;
    peaks(model: Float64Array, op: 'union' | 'subtract', o: PeakOptions): Proposal[];
  }
  const makeBaseProposer = (): Proposer => {
    if (!meshMode) {
      return {
        model: (t) => evaluateTreeOnField(t, field, points),
        axis: (m, op, k) => proposeCandidates(field, m, op, k),
        regions: refNormals ? (m, op, o) => proposeFromRegions(field, refNormals, m, op, o) : null,
        peaks: (m, op, o) => proposeFromPeaks(field, m, op, o),
      };
    }
    const set = samples;
    const space = makePointSpace(set, { vs, band, extent, volumeWeight: mode === 'hybrid' ? sopts?.volumeWeight ?? HYBRID_VOLUME_WEIGHT : 1 });
    return {
      model: (t) => evaluateNode(t, set),
      axis: (m, op, k) => pointAxisCandidates(space, m, op, k),
      regions: generators.length ? (m, op, o) => pointRegions(space, m, op, o) : null,
      peaks: (m, op, o) => pointPeaks(space, m, op, o),
    };
  };
  // Extra kinds (kinds.ts): generate their base kinds, then add the variants.
  const makeProposer = (): Proposer => {
    const baseProposer = makeBaseProposer();
    return !hasExtraKinds(kinds) ? baseProposer : {
      model: baseProposer.model,
      axis: (m, op, k) => withKindVariants(baseProposer.axis(m, op, generatorKinds(k)), k),
      regions: baseProposer.regions && ((m, op, o) => withKindVariants(baseProposer.regions!(m, op, { ...o, kinds: generatorKinds(o.kinds ?? kinds) }), o.kinds ?? kinds)),
      peaks: (m, op, o) => withKindVariants(baseProposer.peaks(m, op, { ...o, kinds: generatorKinds(o.kinds ?? kinds) }), o.kinds ?? kinds),
    };
  };
  let proposer: Proposer = makeProposer();
  const samples0 = samples;
  let redraws = 0;
  /**
   * Residual-driven redraw (sampling.residualWeight > 0, mesh modes): the
   * shells of the full and the search set are drawn again with density
   * raised where `tree` is far from the reference (triangleResidual of its
   * |model - ref| on the current full set). The proposals follow the new set;
   * callers must re-score their losses on it.
   */
  const redraw = (tree: SdfNode): boolean => {
    if (!(residualW > 0) || !meshMode) return false;
    const cur = samples as SurfaceSampleSet;
    triResidual = triangleResidual(options.mesh!, cur, evaluateNode(tree, cur), curvatureCell(options.sampling ?? {}));
    redraws++;
    const seed = (options.sampling?.seed ?? 1) + 104729 * redraws;
    samples = makeSet({ ...options.sampling, band, seed });
    ss = searchSampling ? makeSet({ ...options.sampling, ...searchSampling, band, seed: (searchSampling.seed ?? options.sampling?.seed ?? 1) + 104729 * redraws }) : samples;
    proposer = makeProposer();
    emit({ type: 'stage', stage: 'resample', message: `residual resampling #${redraws} (${samples.x.length} samples)` });
    return true;
  };
  const nw = options.normalWeight ?? 0, ew = options.eikonalWeight ?? 0;
  let normalTerm: NormalTermOptions | undefined;
  if (nw > 0 || ew > 0) {
    if (backend.gpu) throw new Error('fitMeshCore: the normal / eikonal term is CPU only');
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
    options.acceptance !== 'relative' ? (minImp * (searchPrims - prims + 1)) / searchPrims : minImp;
  const refineIters = options.refineIterations ?? 150;
  const candIters = options.candidateIterations ?? 60;
  /** Job options of an all-parameter refine (`iterations` refineIterations). */
  const fullJobOpts = (extra: Partial<JobOptions> = {}): JobOptions =>
    ({ iterations: refineIters, lr, lengthScale: extent, patience: 30, tolerance: 1e-4, ...extra });
  // Mirror plane for paired proposals in the extension and for tied refines.
  const mirror: MirrorPlane | null = resolveMirror(field, options.symmetry ?? 'auto');
  const tieOn = !!mirror && !!options.tieMirror;
  /** Mirror ties of a refine start (null when off or nothing pairs up). */
  const tiesOf = (start: SdfNode | { param: RefineResult['param']; raw: ArrayLike<number> }): ParamTies | null => {
    if (!tieOn) return null;
    const { param, raw } = 'type' in start ? parameterize(start) : start;
    return mirrorTies(param, raw, mirror!, { tol: 1.5 * vs, selfs: options.tieMirror !== 'pairs' });
  };
  /** Mirror partner link of each link of a chain under the ties (null when off). */
  const linkPartners = (links: Link[]): Int32Array | null => {
    if (!tieOn) return null;
    const t = tiesOf(linksToTree(links));
    return t ? tiedLinkPartners(t, links.length) : null;
  };
  /** An all-parameter refine job (CPU: refine(start, set, {...common, ...cpuExtra})). */
  const fullJob = (
    start: SdfNode | { param: RefineResult['param']; raw: Float64Array }, set: SampleSet, extra: Partial<JobOptions> & { normalTerm?: NormalTermOptions } = {}
  ): FitJob => {
    const tree = 'type' in start ? start : decode(start.param, start.raw);
    const { normalTerm: nt, ...jobExtra0 } = extra;
    const ties = jobExtra0.ties !== undefined ? jobExtra0.ties : tiesOf(start);
    const jobExtra = ties ? { ...jobExtra0, ties } : jobExtra0;
    return {
      kind: 'full', tree, start: 'type' in start ? undefined : start, samples: set, opts: fullJobOpts(jobExtra),
      cpu: () => {
        const r = refine(start, set, { ...common, ...(nt !== undefined ? { normalTerm: nt } : {}), iterations: refineIters, patience: 30, tolerance: 1e-4, ...jobExtra });
        return { loss: r.loss, nodes: [r.tree], res: r };
      },
    };
  };
  function* refineOne(start: Parameters<typeof fullJob>[0], set: SampleSet, extra: Parameters<typeof fullJob>[2] = {}): FitGen<RefineResult> {
    const [r] = yield* runJobs([fullJob(start, set, extra)]);
    return r.res!;
  }

  // `res` is the all-parameter (symmetric loss) refine used for ranking and
  // output; `grow` is the conservative tree that later primitives build on.
  interface State { res: RefineResult; grow: SdfNode; prims: number; history: FitStep[] }
  // Roughness add-on of the extension's selection score (0 when roughnessWeight is off).
  const roughW = options.roughnessWeight ?? 0;
  // (from area-uniform samples: an importance-sampled set would crowd the probe onto curved features)
  const importance = meshMode && ((sopts?.curvatureWeight ?? 0) > 0 || residualW > 0);
  const roughProbe = roughW > 0
    ? makeRoughnessProbe(importance ? makeSet({ ...options.sampling, band, curvatureWeight: 0, residualWeight: 0 }) : samples, vs)
    : null;
  const roughPen = (t: SdfNode) => (roughProbe ? roughW * vs * vs * treeRoughness(t, roughProbe) : 0);
  const minSize = (options.minPrimitiveSize ?? 0) * vs;
  const minThick = (options.minPrimitiveThickness ?? 0) * vs;
  const openMin = options.thinPartOpenness ?? 0;
  /** Below the thickness floor: thinner than minThick, unless (thinPartOpenness) the shape is a free-standing thin part there. */
  const tooThin = (nd: SdfNode): boolean => {
    const t = primitiveThickness(nd);
    if (t >= minThick) return false;
    return !(openMin > 0 && primitiveOpenness(field, nd, nodeSphere(nd), t) >= openMin);
  };
  /** Links (primitive with its transforms) of a tree that are below the thickness floor (tooThin). */
  const thinCount = (t: SdfNode): number => {
    if ('a' in t) return thinCount(t.a) + thinCount(t.b);
    return tooThin(t) ? 1 : 0;
  };
  /** thickenThin: the refine turned a thickened candidate (or another link) thin again, i.e. more links below the floor than before. */
  const thinGrew = (before: SdfNode, after: SdfNode): boolean => !!options.thickenThin && minThick > 0 && thinCount(after) > thinCount(before);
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
  function* expand(state: State | null): FitGen<State[]> {
    const prims = (state?.prims ?? 0) + 1;
    const grow = state?.grow ?? null;
    const full = state?.res.tree ?? null;
    const model = grow ? proposer.model(grow) : null;
    const subtractOk = !!grow && options.allowSubtract !== false;
    const regionOpts = { generators, kinds, maxComponents: options.maxComponents };
    const withBase = (base: SdfNode | null, generated: boolean) => (c: { op: 'union' | 'subtract'; kind: string; node: SdfNode }): Candidate =>
      ({ ...c, base, generated });
    const cands: Candidate[] = [
      ...proposer.axis(model, 'union', kinds).map(withBase(grow, false)),
      ...(subtractOk ? proposer.axis(model, 'subtract', kinds) : []).map(withBase(grow, false)),
    ];
    const regions = proposer.regions;
    if (regions) {
      // what the conservative tree leaves uncovered (built on it) ...
      cands.push(...regions(model, 'union', regionOpts).map(withBase(grow, true)));
      if (subtractOk) cands.push(...regions(model, 'subtract', regionOpts).map(withBase(grow, true)));
      // ... and what the full refine still gets wrong (built on that)
      if (full) {
        const fullModel = proposer.model(full);
        cands.push(...regions(fullModel, 'union', regionOpts).map(withBase(full, true)));
        if (subtractOk) cands.push(...regions(fullModel, 'subtract', regionOpts).map(withBase(full, true)));
      }
    }
    const unique = regions ? dedupe(cands) : cands;
    // Values of each base tree on the search samples (the frozen part of a candidate fit).
    const baseVals = new Map<SdfNode, Float64Array>();
    const valsOf = (b: SdfNode) => {
      let v = baseVals.get(b);
      if (!v) baseVals.set(b, (v = evaluateNode(b, ss)));
      return v;
    };
    // GPU outer specs per (base, op), shared by the jobs on the same base.
    const outers = new Map<string, () => GpuJobOuterSpec>();
    const baseIds = new Map<SdfNode, number>();
    const outerOf = (b: SdfNode, op: 'union' | 'subtract') => {
      if (!baseIds.has(b)) baseIds.set(b, baseIds.size);
      const key = `${baseIds.get(b)}${op}`;
      let o = outers.get(key);
      if (!o) outers.set(key, (o = lazy(() => clampOuter(appendBounds(valsOf(b), op, ss.ref.length)))));
      return o;
    };
    // Early rejection: only the best `keep` quick fits get a full refine, so a
    // candidate far behind the current keep-th best after a few iterations is dropped.
    const keep = state ? Math.min(expandWidth, unique.length) : unique.length;
    const iterations = candIters;
    const quickJobs: FitJob[] = unique.map((cand) => {
      const base = cand.base;
      // UNION: penalize claiming material outside the mesh; SUBTRACT: penalize cutting into it.
      const asymmetry = cand.op === 'union' ? { negative: asym, ...lossShape } : { positive: asym, ...lossShape };
      const opts: JobOptions = { iterations, lr, lengthScale: extent, asymmetry, patience: 15, tolerance: 1e-3 };
      if (options.normalInCandidates && normalTerm) {
        const tree = base ? (cand.op === 'union' ? union(base, cand.node) : subtract(base, cand.node)) : cand.node;
        return {
          kind: 'full', tree, samples: ss, opts,
          cpu: () => {
            const { param, raw } = parameterize(tree);
            const candSize = parameterize(cand.node).param.size;
            // Parameters are laid out in pre-order, so the new primitive's block is last.
            const mask = Array.from({ length: param.size }, (_, i) => i >= param.size - candSize);
            const res = refine({ param, raw }, ss, { ...candCommon, iterations, mask, asymmetry, patience: 15, tolerance: 1e-3 });
            return { loss: res.loss, nodes: [cand.node], res };
          },
        };
      }
      return {
        kind: 'frozen', tree: cand.node, samples: ss, opts,
        outer: base ? outerOf(base, cand.op) : undefined,
        cpu: (abort) => {
          // Frozen base: only the new primitive is evaluated per iteration (chain.ts).
          const bounds = appendBounds(base ? valsOf(base) : null, cand.op, ss.ref.length);
          const r = fitFrozen(cand.node, ss, bounds, { iterations, lr, lengthScale: extent, asymmetry, patience: 15, tolerance: 1e-3, abort });
          return { loss: r.loss, nodes: [r.node] };
        },
      };
    });
    const quickRes = yield* runJobs(quickJobs, earlyReject > 0 ? { type: 'keep', at: EARLY_REJECT_ITERATION, keep, factor: earlyReject } : undefined);
    const quick = unique.map((cand, i) => {
      const r = quickRes[i];
      let res: RefineResult;
      if (r.res) res = r.res;
      else {
        const node = r.nodes[0];
        const tree = cand.base ? (cand.op === 'union' ? union(cand.base, node) : subtract(cand.base, node)) : node;
        const { param, raw } = parameterize(tree);
        res = { tree, param, raw, loss: r.loss, distanceLoss: r.loss, history: [] };
      }
      return { cand, res };
    });
    quick.sort((a, b) => a.res.loss - b.res.loss);
    // The first level has a single parent, so every first primitive gets a full refine.
    const selected = state ? quick.slice(0, expandWidth) : quick;
    // Second start: the parent's refined tree plus the candidate, re-fitted
    // against it (frozen, symmetric loss): never much worse than the parent.
    const parentStart = !!state && refineStart !== 'grow';
    const parentJobs: FitJob[] = parentStart ? selected.map(({ cand, res }) => {
      const node = cand.base ? (res.tree as { b: SdfNode }).b : res.tree;
      const opts: JobOptions = { iterations: candIters, lr, lengthScale: extent, patience: 15, tolerance: 1e-3 };
      return {
        kind: 'frozen', tree: node, samples: ss, opts, outer: outerOf(state!.res.tree, cand.op),
        cpu: () => {
          const r = fitFrozen(node, ss, appendBounds(valsOf(state!.res.tree), cand.op, ss.ref.length), {
            iterations: candIters, lr, lengthScale: extent, patience: 15, tolerance: 1e-3,
          });
          return { loss: r.loss, nodes: [r.node] };
        },
      };
    }) : [];
    const parentRes = yield* runJobs(parentJobs);
    const startsOf = selected.map(({ cand, res }, i) => {
      const starts: { param: RefineResult['param']; raw: Float64Array }[] = [];
      if (!state || refineStart !== 'parent') starts.push({ param: res.param, raw: res.raw });
      if (parentStart) {
        const node = parentRes[i].nodes[0];
        starts.push(parameterize(cand.op === 'union' ? union(state!.res.tree, node) : subtract(state!.res.tree, node)));
      }
      return starts;
    });
    const fullRes = yield* runJobs(startsOf.flat().map((st) => fullJob(st, ss)));
    const children: State[] = [];
    let fi = 0;
    selected.forEach(({ cand, res }, i) => {
      let fullR: RefineResult | null = null;
      for (let s = 0; s < startsOf[i].length; s++) {
        const r = fullRes[fi++].res!;
        if (!fullR || r.loss < fullR.loss) fullR = r;
      }
      if (!fullR) return;
      const accepted = !state || fullR.loss < state.res.loss * (1 - requiredDrop(prims));
      const step: FitStep = { primitives: prims, op: cand.op, kind: cand.kind, candidateLoss: res.loss, loss: fullR.loss, accepted };
      emit({ type: 'candidate', depth: prims, op: cand.op, kind: cand.kind, candidateLoss: res.loss, loss: fullR.loss, accepted, proposed: unique.length });
      if (accepted) children.push({ res: fullR, grow: res.tree, prims, history: [...(state?.history ?? []), step] });
    });
    return children;
  }

  /**
   * One or more passes over the primitives of a left-deep chain: for each
   * link, propose replacements from what the rest of the chain gets wrong
   * (plus the link itself, re-fitted: a coordinate-descent step), fit each
   * against the frozen rest with the symmetric loss, and keep the best if it
   * beats the current loss. Ends with an all-parameter refine if anything changed.
   */
  function* replacePass(cur: RefineResult, npass: number): FitGen<RefineResult> {
    const chain = treeToChain(cur.tree);
    if (!chain || chain.length < 2) return cur;
    let loss = cur.loss, changed = false;
    const iterations = candIters;
    for (let pass = 0; pass < npass; pass++) {
      let passChanged = false;
      for (let k = 0; k < chain.length; k++) {
        const vals = chain.map((l) => evaluateNode(l.node, samples));
        // The rest of the chain (leading SUBTRACTs have nothing to cut from).
        const rest = chain.filter((_, j) => j !== k);
        while (rest.length && rest[0].op === 'subtract') rest.shift();
        const model = rest.length ? proposer.model(chainToTree(rest)) : null;
        const regionOpts = { generators, kinds, maxComponents: options.maxComponents };
        const ops: ('union' | 'subtract')[] = k === 0 || !model || options.allowSubtract === false ? ['union'] : ['union', 'subtract'];
        const cands: { op: 'union' | 'subtract'; node: SdfNode }[] = [{ op: chain[k].op, node: chain[k].node }];
        for (const op of ops) {
          cands.push(...proposer.axis(model, op, kinds));
          if (proposer.regions) cands.push(...proposer.regions(model, op, regionOpts));
        }
        const boundsOf = { union: lazy(() => frozenBounds(chain, vals, k, 'union')), subtract: lazy(() => frozenBounds(chain, vals, k, 'subtract')) };
        const outerOf = { union: lazy(() => clampOuter(boundsOf.union())), subtract: lazy(() => clampOuter(boundsOf.subtract())) };
        const used = cands.filter((c) => !(k === 0 && c.op === 'subtract'));
        const jobs: FitJob[] = used.map((c) => ({
          kind: 'frozen', tree: c.node, samples, opts: { iterations, lr, lengthScale: extent, patience: 15, tolerance: 1e-3 },
          outer: outerOf[c.op],
          cpu: (abort) => {
            const r = fitFrozen(c.node, samples, frozenBounds(chain, vals, k, c.op), { iterations, lr, lengthScale: extent, patience: 15, tolerance: 1e-3, abort });
            return { loss: r.loss, nodes: [r.node] };
          },
        }));
        const res = yield* runJobs(jobs, { type: 'best', at: EARLY_REJECT_ITERATION, factor: 1.5 });
        let best: { op: 'union' | 'subtract'; node: SdfNode; loss: number } | null = null;
        used.forEach((c, i) => {
          if (!best || res[i].loss < best.loss) best = { op: c.op, node: res[i].nodes[0], loss: res[i].loss };
        });
        const b = best as { op: 'union' | 'subtract'; node: SdfNode; loss: number } | null;
        if (b && b.loss < loss * (1 - 1e-3)) {
          chain[k] = { op: k === 0 ? 'union' : b.op, node: b.node };
          loss = b.loss;
          passChanged = changed = true;
        }
      }
      if (!passChanged) break;
    }
    if (!changed) return cur;
    const r = yield* refineOne(chainToTree(chain), samples);
    return r.loss < cur.loss ? r : cur;
  }

  // Smooth-union refinement: every UNION becomes SMOOTH_UNION(k) (and
  // SUBTRACT SMOOTH_SUBTRACT); k is a (log) parameter refined with the rest,
  // tried from a few starting widths; kept if better.
  const smoothKs = options.smoothUnion === false ? [] : options.smoothUnion === true || options.smoothUnion === undefined ? [0.5, 1.5] : options.smoothUnion;
  const smoothSub = options.smoothSubtract ?? true;
  function* smoothRefine(cur: RefineResult): FitGen<RefineResult> {
    const hasU = countOps(cur.tree, 'union') > 0, hasS = smoothSub && countOps(cur.tree, 'subtract') > 0;
    if (!smoothKs.length || !(hasU || hasS)) return cur;
    let best = cur;
    const res = yield* runJobs(smoothKs.map((kv) => fullJob(toSmooth(cur.tree, hasU ? kv * vs : 0, hasS ? kv * vs : 0), samples)));
    for (const r of res) if (r.res!.loss < best.loss) best = r.res!;
    return best;
  }

  // Large-budget mode (ScaleOptions)
  const scaleOn = options.scale === undefined ? maxPrims > SCALE_AUTO_BUDGET : options.scale !== false;
  const so: ScaleOptions = typeof options.scale === 'object' ? options.scale : {};
  const scale = scaleOn ? {
    neighbours: so.neighbours ?? 12, localIters: so.localIterations ?? 200, margin: (so.margin ?? 4) * vs,
    batch: Math.max(1, so.batch ?? Math.round(maxPrims / 32)), polishEvery: so.polishEvery ?? 16,
    polishIters: so.polishIterations ?? 60, from: so.from ?? SCALE_AUTO_BUDGET,
  } : null;
  const seedsPerOp = scale ? so.seeds ?? Math.max(24, 3 * scale.batch) : undefined;
  /** Exact (f64) distance loss of a tree on the full samples, as a RefineResult. */
  const scoreTree = (tree: SdfNode): RefineResult => {
    const { param, raw } = parameterize(tree);
    const L = makeObjective(param, samples).distanceLoss(raw);
    return { tree, param, raw, loss: L, distanceLoss: L, history: [] };
  };
  /** Subset of a sample set by index. */
  const subsetOf = (set: SampleSet, idx: number[]): SampleSet => {
    const pick = <A extends Float64Array | Uint32Array>(a: A): A => {
      const o = new (a.constructor as new (n: number) => A)(idx.length);
      for (let t = 0; t < idx.length; t++) o[t] = a[idx[t]];
      return o;
    };
    return { x: pick(set.x), y: pick(set.y), z: pick(set.z), ref: pick(set.ref), weight: pick(set.weight), index: pick(set.index) };
  };

  type ScaleFit = { op: 'union' | 'subtract'; kind: string; nodes: SdfNode[]; at: number; loss: number; gain: number };
  type Sphere = ReturnType<typeof nodeSphere>;
  /**
   * Large-budget accept step (ScaleOptions): local joint refines of the best
   * frozen fits in up to `batch` separated regions, exact re-scoring, and a
   * merged accept. Returns null when nothing passes the extendGain test.
   */
  function* scaleAccept(cur: RefineResult, fits0: ScaleFit[], chainLen: number, k0: number, room: number, tried: Set<ScaleFit>): FitGen<{ res: RefineResult; fits: ScaleFit[] } | null> {
    const sc = scale!;
    const links = treeToLinks(cur.tree);
    const fits = fits0.filter((f) => !tried.has(f));
    if (!links || !fits.length) return null;
    const width = Math.max(1, options.extendWidth ?? 3);
    const curSph = links.map((l) => nodeSphere(l.node));
    const model = Float64Array.from(makeEvaluator(cur.param, samples).forward(cur.raw));
    const curPartners = linkPartners(links);
    const minGap = (a: Sphere[], b: Sphere) => Math.min(...a.map((x) => sphereGap(x, b)));
    // Regions: separated groups of candidates (the best fit first, then alternatives that overlap it).
    interface Region { fits: ScaleFit[]; sph: Sphere[]; neigh: number[] }
    const regions: Region[] = [];
    let used = 0;
    for (const f of fits.slice(0, 6 * sc.batch + 3 * width)) {
      tried.add(f);
      if (f.nodes.length > room) continue;
      const sph = f.nodes.map(nodeSphere);
      const near = regions.find((r) => r.sph.some((a) => sph.some((b) => sphereGap(a, b) <= sc.margin)));
      if (near) {
        if (near.fits.length < width) near.fits.push(f);
        continue;
      }
      if (regions.length >= sc.batch || used + f.nodes.length > room) continue;
      // nearest existing links not claimed by an earlier region
      const claimed = new Set(regions.flatMap((r) => r.neigh));
      const near0 = links.map((_, i) => i).filter((i) => !claimed.has(i))
        .sort((a, b) => minGap(sph, curSph[a]) - minGap(sph, curSph[b])).slice(0, sc.neighbours);
      // tied refines: a neighbour's mirror partner moves with it, so it is a neighbour too
      const neigh = curPartners ? [...new Set(near0.flatMap((i) => (curPartners[i] >= 0 && !claimed.has(curPartners[i]) ? [i, curPartners[i]] : [i])))] : near0;
      regions.push({ fits: [f], sph, neigh });
      used += f.nodes.length;
    }
    // Tree with a fit inserted: hard chains at f.at, smooth trees appended with blend width k0.
    const insert = (f: ScaleFit): { l2: Link[]; at: number } => {
      const nl: Link[] = f.nodes.map((node) => ({ op: f.op, k: k0, node }));
      const at = chainLen >= 0 ? f.at : links.length;
      return { l2: [...links.slice(0, at), ...nl, ...links.slice(at)], at };
    };
    const jobs: FitJob[] = [];
    const meta: { r: number; f: ScaleFit; at: number }[] = [];
    regions.forEach((reg, ri) => {
      for (const f of reg.fits) {
        const { l2, at } = insert(f);
        const nn = f.nodes.length;
        const free = new Set([...Array.from({ length: nn }, (_, i) => at + i), ...reg.neigh.map((i) => (i < at ? i : i + nn))]);
        const ranges = linkParamRanges(l2);
        const tree = linksToTree(l2);
        const size = ranges.length ? ranges[ranges.length - 1][1] : 0;
        const mask = new Array<boolean>(size).fill(false);
        // smooth k of link i (i >= 1, k > 0): pre-order puts the outermost op's k first
        let kAt = 0;
        const kIndex = new Array<number>(l2.length).fill(-1);
        for (let i = l2.length - 1; i >= 1; i--) if (l2[i].k > 0) kIndex[i] = kAt++;
        for (const i of free) {
          for (let p = ranges[i][0]; p < ranges[i][1]; p++) mask[p] = true;
          if (kIndex[i] >= 0) mask[kIndex[i]] = true;
        }
        const idx = pointsNear(samples, model, [...f.nodes.map(nodeSphere), ...reg.neigh.map((i) => curSph[i])], sc.margin);
        if (!idx.length) continue;
        jobs.push(fullJob(tree, subsetOf(samples, idx), { mask, iterations: sc.localIters }));
        meta.push({ r: ri, f, at });
      }
    });
    const res = yield* runJobs(jobs);
    // Exact re-score; best passing alternative per region.
    const best: ({ res: RefineResult; f: ScaleFit; at: number; gain: number } | null)[] = regions.map(() => null);
    const curScore = cur.loss + roughPen(cur.tree);
    res.forEach((r, k) => {
      const { r: ri, f, at } = meta[k];
      const scd = scoreTree(r.res!.tree);
      const nn = f.nodes.length;
      const score = scd.loss + roughPen(scd.tree);
      const gain = (curScore - score) / nn;
      if (score < curScore * (1 - extendGain * nn) && (!best[ri] || gain > best[ri]!.gain) && !thinGrew(cur.tree, scd.tree)) best[ri] = { res: scd, f, at, gain };
    });
    const ok = best.map((b, ri) => ({ b, ri })).filter((x) => x.b) as { b: NonNullable<(typeof best)[number]>; ri: number }[];
    if (!ok.length) return null;
    ok.sort((a, b) => b.b.gain - a.b.gain);
    const single = ok[0].b;
    const asFit = (b: typeof single): ScaleFit => ({ ...b.f, nodes: treeToLinks(b.res.tree)!.slice(b.at, b.at + b.f.nodes.length).map((l) => l.node) });
    if (ok.length === 1) return { res: single.res, fits: [asFit(single)] };
    // Merge: refined neighbours replace their links, new links go in at their positions.
    const repl = new Map<number, Link>();
    const ins = new Map<number, Link[]>();
    let added = 0;
    const merged0: typeof ok = [];
    for (const { b, ri } of ok) {
      const nl = treeToLinks(b.res.tree)!, nn = b.f.nodes.length;
      if (added + nn > room) continue; // a region's best may be a pair: stay within the budget
      merged0.push({ b, ri });
      for (const i of regions[ri].neigh) repl.set(i, nl[i < b.at ? i : i + nn]);
      ins.set(b.at, [...(ins.get(b.at) ?? []), ...nl.slice(b.at, b.at + nn)]);
      added += nn;
    }
    const merged: Link[] = [];
    for (let i = 0; i <= links.length; i++) {
      merged.push(...(ins.get(i) ?? []));
      if (i < links.length) merged.push(repl.get(i) ?? links[i]);
    }
    const m = scoreTree(linksToTree(merged));
    const mScore = m.loss + roughPen(m.tree);
    if (mScore < single.res.loss + roughPen(single.res.tree) && mScore < curScore * (1 - extendGain * added)) {
      return { res: m, fits: merged0.map(({ b }) => ({ ...b.f, nodes: b.f.nodes })) };
    }
    return { res: single.res, fits: [asFit(single)] };
  }

  // Removal moves (PruneOptions): large-budget mode only.
  const pruneOpt = options.prune ?? (maxPrims > SCALE_AUTO_BUDGET);
  const po: PruneOptions = typeof pruneOpt === 'object' ? pruneOpt : {};
  const prune = scale && pruneOpt !== false ? {
    every: Math.max(1, po.every ?? 8), candidates: Math.max(0, po.candidates ?? 4),
    maxRemovals: po.maxRemovals ?? Math.round(maxPrims / 2), swaps: po.swaps ?? 4, tolerance: po.tolerance,
  } : null;
  type Removed = { op: 'union' | 'subtract'; kind: string; count: number };
  /**
   * Remove links of `cur` while each removal costs at most `tol` (relative,
   * per primitive), at most `maxRemove` primitives (`once`: one group).
   * Exact marginal costs first (no refine); then the cheapest `candidates`
   * (cost up to 8 tol) with a local refine of their neighbours.
   */
  function* pruneRound(cur: RefineResult, tol: number, maxRemove: number, once = false): FitGen<{ res: RefineResult; removed: Removed[] }> {
    const sc = scale!, pr = prune!;
    let res = cur, left = maxRemove;
    const removed: Removed[] = [];
    const take = (links: Link[], r: Removal, next: RefineResult) => {
      res = next;
      left -= r.removed.length;
      const op = links[r.removed[0]].op;
      removed.push({ op, kind: r.removed.map((i) => primitiveKindOf(links[i].node)).join('+'), count: r.removed.length });
    };
    while (left > 0 && !(once && removed.length)) {
      const links = treeToLinks(res.tree);
      if (!links || links.length < 2) break;
      const groups = mirrorGroups(links, mirror, 1.5 * vs).filter((g) => g.length <= left);
      const { costs, model } = removalCosts(res, links, groups, samples);
      const per = (c: RemovalCost) => c.delta / c.removal.removed.length;
      const ok = costs.filter((c) => c.removal.removed.length <= left).sort((a, b) => per(a) - per(b));
      if (!ok.length) break;
      if (per(ok[0]) <= tol * res.loss) {
        const next = scoreTree(linksToTree(ok[0].removal.links));
        if ((next.loss - res.loss) / ok[0].removal.removed.length <= tol * res.loss) {
          take(links, ok[0].removal, next);
          continue;
        }
      }
      const top = ok.filter((c) => per(c) <= 8 * tol * res.loss).slice(0, pr.candidates);
      if (!top.length) break;
      const jobs: FitJob[] = [];
      const meta: RemovalCost[] = [];
      for (const c of top) {
        const neigh0 = removalNeighbours(links, c.removal, sc.neighbours);
        const rp = linkPartners(c.removal.links);
        const neigh = rp ? [...new Set(neigh0.flatMap((i) => (rp[i] >= 0 ? [i, rp[i]] : [i])))] : neigh0;
        const sph = [...c.removal.removed.map((i) => nodeSphere(links[i].node)), ...neigh.map((i) => nodeSphere(c.removal.links[i].node))];
        const idx = pointsNear(samples, model, sph, sc.margin);
        if (!idx.length || !neigh.length) continue;
        jobs.push(fullJob(linksToTree(c.removal.links), subsetOf(samples, idx), { mask: linkMask(c.removal.links, neigh), iterations: sc.localIters }));
        meta.push(c);
      }
      const out = yield* runJobs(jobs);
      let best: { c: RemovalCost; res: RefineResult; cost: number } | null = null;
      out.forEach((r, k) => {
        const s = scoreTree(r.res!.tree);
        const cost = (s.loss - res.loss) / meta[k].removal.removed.length;
        if (!best || cost < best.cost) best = { c: meta[k], res: s, cost };
      });
      const b = best as { c: RemovalCost; res: RefineResult; cost: number } | null;
      if (!b || b.cost > tol * res.loss) break;
      take(links, b.c.removal, b.res);
    }
    return { res, removed };
  }

  /**
   * Greedy extension of a left-deep chain up to maxPrims (see `extendGain`).
   * Candidates are fitted against the frozen chain on the search samples,
   * ranked by loss drop per primitive, and the best `extendWidth` get an
   * all-parameter refine on the full samples. Off-plane proposals are also
   * tried as mirrored pairs (fitFrozenMirrored) when a mirror plane is known.
   */
  function* extendGreedy(start: RefineResult, hist: FitStep[], limit = maxPrims, smoothK = 0, redrawEvery = 0): FitGen<{ res: RefineResult; history: FitStep[] }> {
    const k0 = smoothK * vs;
    // Smooth mode: smooth the start, then append smooth links (no chain needed).
    let cur = k0 > 0 ? yield* smoothRefine(start) : start;
    let history = [...hist];
    const iterations = candIters;
    const width = Math.max(1, options.extendWidth ?? 3);
    const pairBias = options.pairBias ?? 1.3;
    const regionOpts = { generators, kinds, maxComponents: Math.max(6, options.maxComponents ?? 3), minComponentSize: 4 };
    const peakKinds = kinds.filter((k) => PEAK_KINDS.includes(k));
    // GPU: mirrored pairs run untied on the search samples plus their reflections (see mirroredJob)
    let ssM = mirror && backend.gpu ? mirroredSamples(ss, mirror) : null;
    let lastRedraw = countPrimitives(cur.tree);
    let sincePolish = 0;
    // Large budgets: the small-budget extension (global refine per accept) up
    // to scale.from primitives or its first failure, then the local mode.
    let local = false;
    // Removal moves (prune, local mode only): budget left for removals and
    // swaps, the pending swap (state before its removal), the lowest-loss
    // state, and the relative gain per primitive of recent accepts.
    let removalsLeft = prune?.maxRemovals ?? 0, swapsLeft = prune?.swaps ?? 0, sincePrune = 0;
    let swap: { res: RefineResult; history: FitStep[]; n: number } | null = null;
    let bestSeen: { res: RefineResult; history: FitStep[] } | null = null;
    const addGains: number[] = [];
    const pruneTol = prune?.tolerance ?? extendGain;
    function* applyPrune(tol: number, max: number, once: boolean): FitGen<boolean> {
      const n0 = countPrimitives(cur.tree);
      const r = yield* pruneRound(cur, tol, max, once);
      if (!r.removed.length) return false;
      cur = r.res;
      let at = n0;
      for (const x of r.removed) {
        at -= x.count;
        history.push({ primitives: at, op: x.op, kind: `remove:${x.kind}`, candidateLoss: cur.loss, loss: cur.loss, accepted: true });
        emit({ type: 'prune', primitives: at, loss: cur.distanceLoss, removed: x.count, kind: `${x.op} ${x.kind}` });
      }
      removalsLeft -= n0 - countPrimitives(cur.tree);
      return true;
    }
    const revertSwap = () => {
      cur = swap!.res;
      history = swap!.history;
      swap = null;
      swapsLeft = 0;
    };
    for (;;) {
      let n = countPrimitives(cur.tree);
      // A swap is settled once its slot is refilled: kept only if the loss went down.
      if (swap && n >= swap.n) {
        if (cur.loss < swap.res.loss) swap = null;
        else {
          revertSwap();
          n = countPrimitives(cur.tree);
        }
      }
      // Residual redraw every `redrawEvery` added primitives (not inside a swap):
      // the losses held here are re-scored on the new samples.
      if (redrawEvery > 0 && !swap && n < limit && n - lastRedraw >= redrawEvery && redraw(cur.tree)) {
        lastRedraw = n;
        ssM = mirror && backend.gpu ? mirroredSamples(ss, mirror) : null;
        if (local) cur = scoreTree(cur.tree);
        else {
          const r = yield* refineOne({ param: cur.param, raw: cur.raw }, samples);
          const sc = scoreTree(cur.tree);
          cur = r.loss < sc.loss ? r : sc;
        }
        if (bestSeen) bestSeen = { res: scoreTree(bestSeen.res.tree), history: bestSeen.history };
      }
      if (prune && scale && !local && n >= scale.from) {
        // (with prune the switch comes first, so a start at the full budget is pruned)
        local = true;
        cur = scoreTree(cur.tree);
      }
      if (local && prune && !swap && (!bestSeen || cur.loss < bestSeen.res.loss)) bestSeen = { res: cur, history: [...history] };
      if (cur.distanceLoss <= target) break;
      if (n >= limit) {
        // Full budget: free the slots of dead links, else try one swap.
        if (!(local && prune && removalsLeft > 0)) break;
        if (yield* applyPrune(pruneTol, removalsLeft, false)) {
          sincePrune = 0;
          continue;
        }
        const recent = addGains.slice(-8).sort((a, b) => a - b);
        const gain = recent.length ? recent[Math.floor(recent.length / 2)] : 0;
        if (swapsLeft > 0 && gain > pruneTol) {
          const ck = { res: cur, history: [...history], n };
          swapsLeft--;
          if (yield* applyPrune(gain, Math.min(2, removalsLeft), true)) {
            swap = ck;
            continue;
          }
        }
        break;
      }
      // Hard chains take insertions anywhere (frozen clamp bounds); other trees appends only.
      const chain = k0 > 0 ? null : treeToChain(cur.tree);
      if (scale && !local && n >= scale.from) {
        local = true;
        cur = scoreTree(cur.tree); // exact f64 losses for the acceptance tests
      }
      const baseVals = chain ? null : evaluateNode(cur.tree, ss);
      const reflected = mirror ? withReflections(ss, mirror) : undefined;
      const model = proposer.model(cur.tree);
      const ops: ('union' | 'subtract')[] = options.allowSubtract === false ? ['union'] : ['union', 'subtract'];
      const props: { op: 'union' | 'subtract'; kind: string; node: SdfNode }[] = [];
      const half = mirror ? { axis: mirror.axis, center: mirror.center } : undefined;
      for (const op of ops) {
        props.push(...proposer.axis(model, op, kinds));
        if (proposer.regions) props.push(...proposer.regions(model, op, regionOpts));
        props.push(...proposer.peaks(model, op, { kinds: peakKinds, halfSpace: half, maxSeeds: local ? seedsPerOp : undefined }));
      }
      // Frozen values of each link on the search samples, and insertion points:
      // the end, and (UNION only) before the first SUBTRACT so cavities stay cut.
      const vals = chain ? chain.map((l) => evaluateNode(l.node, ss)) : [];
      const firstSub = chain ? chain.findIndex((l, k) => k > 0 && l.op === 'subtract') : -1;
      const baseLoss = makeObjective(parameterize(cur.tree).param, ss).distanceLoss(parameterize(cur.tree).raw);
      const boundsAt = (k: number, op: 'union' | 'subtract', v: Float64Array[] = vals) => {
        if (!chain) throw new Error('unreachable');
        const c2 = [...chain.slice(0, k), { op, node: chain[0].node }, ...chain.slice(k)];
        const v2 = [...v.slice(0, k), v[0], ...v.slice(k)];
        return frozenBounds(c2, v2, k, op);
      };
      type Fit = { op: 'union' | 'subtract'; kind: string; nodes: SdfNode[]; at: number; loss: number; gain: number };
      const fits: Fit[] = [];
      const room = limit - n;
      const boundsCache = new Map<string, ReturnType<typeof boundsAt>>();
      const bnd = (k: number, op: 'union' | 'subtract') => {
        const key = `${k}${op}`;
        let b = boundsCache.get(key);
        if (!b) boundsCache.set(key, (b = boundsAt(k, op)));
        return b;
      };
      // GPU-only data: outer specs on ss and on the mirrored set ssM, and the base loss on ssM.
      const outerCache = new Map<string, () => GpuJobOuterSpec>();
      const cachedOuter = (key: string, f: () => GpuJobOuterSpec) => {
        let o = outerCache.get(key);
        if (!o) outerCache.set(key, (o = lazy(f)));
        return o;
      };
      const valsM = lazy(() => chain!.map((l) => evaluateNode(l.node, ssM!)));
      const baseValsM = lazy(() => evaluateNode(cur.tree, ssM!));
      const baseLossM = ssM ? makeObjective(parameterize(cur.tree).param, ssM).distanceLoss(parameterize(cur.tree).raw) : baseLoss;
      const appendOuter = (op: 'union' | 'subtract', base: Float64Array): GpuJobOuterSpec => k0 > 0
        ? { mode: op === 'union' ? 'smoothUnion' : 'smoothSubtract', base, k: k0 }
        : clampOuter(appendBounds(base, op, base.length));
      const gpuOuter = (k: number, op: 'union' | 'subtract', pair: boolean) => cachedOuter(`${k}${op}${pair}`, () => {
        if (!chain) return appendOuter(op, pair ? baseValsM() : baseVals!);
        return clampOuter(pair ? boundsAt(k, op, valsM()) : bnd(k, op));
      });
      const jobs: FitJob[] = [];
      const meta: { p: (typeof props)[number]; k: number; v: 'single' | 'pair' }[] = [];
      for (const p of props) {
        if (p.node.type === 'plane' && mirror) continue; // a plane's mirror is another cut; keep cuts to the search
        const at = [chain ? chain.length : -1];
        if (p.op === 'union' && firstSub > 0) at.push(firstSub);
        const off = mirror ? Math.abs(offsetFromPlane(p.node, mirror)) : 0;
        const variants: ('single' | 'pair')[] = ['single'];
        if (mirror && room >= 2 && off > vs && Number.isFinite(off)) {
          if (options.mirrorPairsOnly) variants[0] = 'pair';
          else variants.push('pair');
        } else if (options.mirrorPairsOnly && mirror && off > vs) continue;
        for (const k of at) {
          for (const v of variants) {
            const pair = v === 'pair';
            const opts: JobOptions = { iterations, lr, lengthScale: extent, patience: 15, tolerance: 1e-3 };
            jobs.push({
              kind: 'frozen', tree: pair ? union(p.node, mirrorNode(p.node, mirror!)) : p.node,
              samples: pair && ssM ? ssM : ss, opts, outer: gpuOuter(k, p.op, pair),
              nprim: pair ? 2 : 1, bias: pair ? pairBias : 1, gpuBase: pair ? baseLossM : baseLoss,
              cpu: (abort) => {
                const fo = { ...opts, abort };
                const r = !chain
                  ? fitAppended(p.node, ss, baseVals, p.op, k0, fo, pair ? reflected : undefined)
                  : pair
                    ? fitFrozenMirrored(p.node, ss, bnd(k, p.op), mirror!, fo)
                    : fitFrozen(p.node, ss, bnd(k, p.op), fo);
                return { loss: r.loss, nodes: pair ? [r.node, mirrorNode(r.node, mirror!)] : [r.node] };
              },
            });
            meta.push({ p, k, v });
          }
        }
      }
      // abandon fits that cannot beat half of the best gain per primitive so far
      const quick = yield* runJobs(jobs, { type: 'gain', at: EARLY_REJECT_ITERATION, base: baseLoss, fraction: 0.5 });
      quick.forEach((r, i) => {
        const { p, k, v } = meta[i];
        const pair = v === 'pair';
        const base = backend.gpu && pair ? baseLossM : baseLoss;
        const gain = ((base - r.loss) / (pair ? 2 : 1)) * (pair ? pairBias : 1);
        if (gain > 0) fits.push({ op: p.op, kind: `${p.kind}${pair ? ':pair' : ''}`, nodes: r.nodes, at: k, loss: r.loss, gain });
      });
      if (minSize > 0) {
        for (let i = fits.length - 1; i >= 0; i--) {
          if (fits[i].nodes.some((nd) => { const sp = nodeSphere(nd); return !!sp && sp[3] < minSize; })) fits.splice(i, 1);
        }
      }
      if (minThick > 0) {
        for (let i = fits.length - 1; i >= 0; i--) {
          if (!fits[i].nodes.some((nd) => tooThin(nd))) continue;
          if (options.thickenThin) fits[i] = { ...fits[i], kind: `${fits[i].kind}:thick`, nodes: fits[i].nodes.map((nd) => thickenTo(nd, minThick)) };
          else fits.splice(i, 1);
        }
      }
      fits.sort((a, b) => b.gain - a.gain);
      if (local && scale) {
        // Nothing passes: try the next-ranked fits (up to 3 rounds), then one
        // global refine and fresh proposals before giving up.
        const tried = new Set<ScaleFit>();
        let step: { res: RefineResult; fits: ScaleFit[] } | null = null;
        for (let round = 0; round < 3 && !step && tried.size < fits.length; round++) {
          step = yield* scaleAccept(cur, fits, chain ? chain.length : -1, k0, limit - n, tried);
        }
        if (!step) {
          if (scale.polishEvery > 0 && sincePolish > 0) {
            sincePolish = 0;
            const r = yield* refineOne({ param: cur.param, raw: cur.raw }, samples, { iterations: scale.polishIters });
            const sc = scoreTree(r.tree);
            if (sc.loss < cur.loss) {
              cur = sc;
              continue;
            }
          }
          if (swap) {
            // the freed slot could not be refilled
            revertSwap();
            continue;
          }
          emit({ type: 'extend', primitives: n, loss: cur.distanceLoss, added: 0, kind: '' });
          break;
        }
        const prevLoss = cur.loss;
        cur = step.res;
        let at = n;
        for (const f of step.fits) {
          for (let i = 0; i < f.nodes.length; i++) {
            history.push({ primitives: ++at, op: f.op, kind: f.kind, candidateLoss: f.loss, loss: cur.loss, accepted: true });
          }
          emit({ type: 'extend', primitives: at, loss: cur.distanceLoss, added: f.nodes.length, kind: `${f.op} ${f.kind}` });
        }
        sincePolish += at - n;
        if (prevLoss > 0) addGains.push((prevLoss - cur.loss) / (prevLoss * (at - n)));
        if (scale.polishEvery > 0 && sincePolish >= scale.polishEvery && countPrimitives(cur.tree) < limit) {
          sincePolish = 0;
          const r = yield* refineOne({ param: cur.param, raw: cur.raw }, samples, { iterations: scale.polishIters });
          const sc = scoreTree(r.tree);
          if (sc.loss < cur.loss) cur = sc;
        }
        sincePrune += at - n;
        if (prune && !swap && removalsLeft > 0 && sincePrune >= prune.every && countPrimitives(cur.tree) < limit) {
          sincePrune = 0;
          yield* applyPrune(pruneTol, removalsLeft, false);
        }
        continue;
      }
      let pick: { res: RefineResult; fit: Fit; gain: number } | null = null;
      const treeOf = (f: Fit) => {
        const links = f.nodes.map((node) => ({ op: f.op, node }));
        return chain
          ? chainToTree([...chain.slice(0, f.at), ...links, ...chain.slice(f.at)])
          : f.nodes.reduce((t, node) => f.op === 'union'
            ? (k0 > 0 ? smoothUnion(t, node, k0) : union(t, node))
            : (k0 > 0 ? smoothSubtract(t, node, k0) : subtract(t, node)), cur.tree);
      };
      // Refine the best `width` by frozen gain; if none passes, try the next ones (up to 3 rounds).
      const limitFi = Math.min(fits.length, 3 * width);
      const curScore = cur.loss + roughPen(cur.tree);
      for (let r0 = 0; r0 < limitFi && !pick; r0 += width) {
        const round = fits.slice(r0, Math.min(limitFi, r0 + width));
        const res = yield* runJobs(round.map((f) => fullJob(treeOf(f), samples)));
        round.forEach((f, i) => {
          const r = res[i].res!;
          const score = r.loss + roughPen(r.tree);
          const gain = (curScore - score) / f.nodes.length;
          if (score < curScore * (1 - globalGain * f.nodes.length) && (!pick || gain > pick.gain) && !thinGrew(cur.tree, r.tree)) pick = { res: r, fit: f, gain };
        });
      }
      const pk = pick as { res: RefineResult; fit: Fit; gain: number } | null;
      if (!pk && scale) {
        // global phase exhausted: continue in the local mode
        local = true;
        cur = scoreTree(cur.tree);
        continue;
      }
      if (!pk) {
        emit({ type: 'extend', primitives: n, loss: cur.distanceLoss, added: 0, kind: '' });
        break;
      }
      cur = pk.res;
      const added = pk.fit.nodes.length;
      for (let i = 0; i < added; i++) {
        history.push({ primitives: n + i + 1, op: pk.fit.op, kind: pk.fit.kind, candidateLoss: pk.fit.loss, loss: cur.loss, accepted: true });
      }
      emit({ type: 'extend', primitives: n + added, loss: cur.distanceLoss, added, kind: `${pk.fit.op} ${pk.fit.kind}` });
    }
    if (prune && local) {
      // The lowest-loss state wins (removals not recovered by later adds are
      // undone), then links whose removal is free are dropped.
      if (swap) revertSwap();
      if (bestSeen && bestSeen.res.loss < cur.loss) ({ res: cur, history } = bestSeen);
      yield* applyPrune(1e-6, Infinity, false);
    }
    return { res: cur, history };
  }

  /** Beam search over left-deep trees (see the file comment). */
  function* search(): FitGen<{ res: RefineResult; history: FitStep[] }> {
    // Every single-primitive start is kept (the best first primitive by its own
    // loss is often not the best foundation, e.g. one cylinder spanning two
    // spheres); deeper levels keep the best `beam` partial solutions.
    emit({ type: 'depth', depth: 1, states: 1, bestLoss: Infinity });
    states = yield* expand(null);
    const reached = () => [...finished, ...states].some((s) => s.res.distanceLoss <= target);
    while (states.length) {
      if (reached()) {
        // A solution with this many primitives is good enough: don't grow larger ones.
        finished.push(...states);
        break;
      }
      const next: State[] = [];
      const growable = states.filter((s) => s.prims < searchPrims);
      if (growable.length) emit({ type: 'depth', depth: growable[0].prims + 1, states: growable.length, bestLoss: Math.min(...states.map((s) => s.res.loss)) });
      const kidsAll = yield* parallel(states.map((s) => (s.prims < searchPrims ? expand(s) : (function* (): FitGen<State[]> { return []; })())), backend.lockstep);
      states.forEach((s, i) => {
        const kids = kidsAll[i];
        if (kids.length) next.push(...kids);
        else finished.push(s);
      });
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
  }

  let current: RefineResult, history: FitStep[];
  // Independent searches on differently seeded search samples (the greedy
  // path is sensitive to them); the best after a full-sample refine wins.
  const restarts = Math.max(1, options.searchRestarts ?? 1);
  // Greedy extension: fill the rest of the budget (see `extendGain`).
  const extendGain = options.extendGain ?? (scale ? Math.min(0.003, 0.0064 / maxPrims) : 0.003);
  /** Threshold of the global-refine extension (the whole extension up to SCALE_AUTO_BUDGET; the first phase above) */
  const globalGain = options.extendGain ?? 0.003;
  const extendModes = options.extendSmooth === undefined ? [0, 1] : [options.extendSmooth].flat();
  const passes = options.replacePasses ?? (scale ? 0 : 1);
  let best: { res: RefineResult; history: FitStep[] } | null = null;
  // Start tree: the caller's, or the k-means ellipsoid init (ellipsoid-init.ts), else the beam search.
  let initTree = options.initialTree ?? null, initHistory = options.initialHistory ?? [];
  const initSteps = (n: number): FitStep[] =>
    Array.from({ length: n }, (_, i) => ({ primitives: i + 1, op: 'union' as const, kind: 'ellipsoid:init', candidateLoss: 0, loss: 0, accepted: true }));
  const initCount = Math.max(1, Math.min(maxPrims, Math.round(options.initPrimitives ?? maxPrims)));
  if (!initTree && options.init === 'ellipsoids') {
    initTree = ellipsoidInitTree(field, { count: initCount, mirror, seed: sopts?.seed ?? 1 });
    initHistory = initSteps(initTree ? countPrimitives(initTree) : 0);
  }
  // Openness-aware thickness floor on the refined ellipsoid init (FitOptions.initMinThickness).
  const initFloor = options.init === 'ellipsoids' ? (options.initMinThickness ?? 0) * vs : 0;
  const initOpenMin = options.initThinOpenness ?? 0.7;
  const initThinMode = options.initThinMode ?? 'drop';
  const initThinLinks = (chain: ChainLink[]): number[] =>
    thinClosedLinks(field, chain.map((l) => l.node), initFloor, initOpenMin, mirror, primitiveThickness);
  function* initThinFloor(start: { res: RefineResult; history: FitStep[] }): FitGen<{ res: RefineResult; history: FitStep[] }> {
    let out = start;
    for (let round = 0; round < 3; round++) {
      const chain = treeToChain(out.res.tree);
      if (!chain) break;
      const thin = initThinLinks(chain);
      if (!thin.length || thin.length >= chain.length) break;
      let tree: SdfNode | null;
      let how: string;
      if (round === 0 && initThinMode === 'recluster') {
        tree = ellipsoidInitTree(field, { count: Math.max(1, countPrimitives(out.res.tree) - thin.length), mirror, seed: sopts?.seed ?? 1 });
        how = 're-clustered';
      } else if (round === 0 && initThinMode === 'thicken') {
        tree = chainToTree(chain.map((l, i) => (thin.includes(i) ? { ...l, node: thickenTo(l.node, initFloor) } : l)));
        how = 'thickened';
      } else {
        const kept = chain.filter((_, i) => !thin.includes(i));
        kept[0] = { ...kept[0], op: 'union' };
        tree = chainToTree(kept);
        how = 'dropped';
      }
      if (!tree) break;
      const res = yield* refineOne(tree, samples);
      // initThinGuard: as the roughness polish guards, the change must not split the shape
      // (inside components on the field grid) nor open large local errors (p99 near-surface error).
      if (options.initThinGuard) {
        const compsOf = (t: SdfNode) => insideComponents(evaluateTreeOnField(t, field, points), field.resolution);
        const p99 = (t: SdfNode) => nearSurfaceErrorQuantile(evaluateNode(t, samples), samples, band);
        const c0 = compsOf(out.res.tree), c1 = compsOf(res.tree), e0 = p99(out.res.tree), e1 = p99(res.tree);
        if (c1 > c0 || e1 > e0 * ROUGH_POLISH_P99_SLACK + 0.1 * vs) {
          emit({ type: 'stage', stage: 'extend', message: `init thickness floor: ${thin.length} thin init primitive(s) kept (guard: components ${c0} -> ${c1}, p99 error ${(e0 / vs).toFixed(2)} -> ${(e1 / vs).toFixed(2)} vox)` });
          break;
        }
      }
      emit({ type: 'stage', stage: 'extend', message: `init thickness floor: ${thin.length} thin init primitive(s) ${how}` });
      out = { res, history: initSteps(countPrimitives(tree)) };
    }
    return out;
  }
  // With residual redraws each restart starts from the initial samples, and
  // the restarts' results are compared on that common set.
  let bestSet = samples, bestCmp = Infinity;
  for (let r = 0; r < restarts; r++) {
    if (r > 0) {
      if (samples !== samples0) {
        samples = samples0;
        triResidual = undefined;
        proposer = makeProposer();
      }
      const seed = (searchSampling?.seed ?? options.sampling?.seed ?? 1) + 7919 * r;
      ss = makeSet({ ...options.sampling, ...searchSampling, band, seed });
      if (normalTerm && !ss.nx) attachNormals(ss, referenceNormals(field));
      states = [];
      finished.length = 0;
    }
    let out: { res: RefineResult; history: FitStep[] };
    if (initTree) {
      out = { res: yield* refineOne(initTree, samples), history: initHistory };
      if (initFloor > 0 && !options.initialTree) out = yield* initThinFloor(out);
    } else {
      out = yield* search();
      if (ss !== samples) out.res = yield* refineOne({ param: out.res.param, raw: out.res.raw }, samples);
    }
    // Extend in each mode (hard chain / smooth appends), then replace pass
    // and smoothing; the best finished tree wins.
    const extLimit = Math.max(1, maxPrims - Math.max(0, options.featureReserve ?? 0));
    const modes = extendGain > 0 && countPrimitives(out.res.tree) < extLimit ? extendModes : [null];
    // Residual importance sampling: redraw from the start tree's residual, refit
    // it on the new samples; with a single extension mode also every residualEvery adds.
    if (modes[0] !== null && redraw(out.res.tree)) {
      out.res = yield* refineOne({ param: out.res.param, raw: out.res.raw }, samples);
    }
    const redrawEvery = residualW > 0 && modes.length === 1 ? Math.max(0, sopts?.residualEvery ?? 8) : 0;
    const runMode = function* (k: number | null): FitGen<{ res: RefineResult; history: FitStep[] }> {
      if (k !== null) {
        emit({
          type: 'stage', stage: 'extend',
          message: `extending ${countPrimitives(out.res.tree)} -> ${extLimit} primitives (${k > 0 ? `smooth, k ${k} vox` : 'hard chain'}` +
            `${mirror ? `, mirror ${'xyz'[mirror.axis]} = ${mirror.center.toPrecision(3)}` : ''})`,
        });
      }
      const o = k === null ? { ...out } : yield* extendGreedy(out.res, out.history, extLimit, k, redrawEvery);
      // Replace moves: re-fit each primitive against the rest of the tree frozen,
      // starting from fresh proposals on what the rest gets wrong (and from itself).
      if (passes > 0 && !normalTerm && treeToChain(o.res.tree)) {
        emit({ type: 'stage', stage: 'replace', message: `replace pass over ${countPrimitives(o.res.tree)} primitives` });
        o.res = yield* replacePass(o.res, passes);
      }
      emit({ type: 'stage', stage: 'smooth', message: 'smooth blend refinement' });
      o.res = yield* smoothRefine(o.res);
      return o;
    };
    const outs = yield* parallel(modes.map(runMode), backend.lockstep);
    for (const o of outs) {
      const cmp = residualW > 0 && restarts > 1 ? makeObjective(o.res.param, samples0).distanceLoss(o.res.raw) : o.res.loss;
      if (!best || cmp < bestCmp) { best = o; bestCmp = cmp; bestSet = samples; }
    }
  }
  ({ res: current, history } = best!);
  if (samples !== bestSet) {
    samples = bestSet;
    proposer = makeProposer();
  }

  // Final polish of all parameters with jittered restarts.
  emit({ type: 'stage', stage: 'polish', message: `final polish (${countPrimitives(current.tree)} primitives)` });
  const polished = yield* refineOne({ param: current.param, raw: current.raw }, samples, {
    lr: lr * 0.5, restarts: options.restarts ?? 2, jitter: 0.02,
  });
  if (polished.loss < current.loss) current = polished;

  // Roughness in the loss (CPU polish, see FitOptions.roughnessPolish), with
  // the optional normal term (normalPolish).
  const rp = options.roughnessPolish ?? 0;
  const np = options.normalPolish ?? 0;
  // The component guard runs on the field grid, or with the normal term (which
  // sharpens junctions such as a bunny's ear base) on a grid of at least
  // POLISH_GUARD_MIN_RES, where thin attachments the field grid misses show.
  const R = np > 0 || (options.featurePass ?? 0) > 0 ? Math.max(field.resolution, POLISH_GUARD_MIN_RES) : field.resolution;
  const guardPoints = R === field.resolution ? points : gridPoints({ bounds: field.bounds, resolution: R, data: new Float32Array(R * R * R) });
  const compsOf = (t: SdfNode) => insideComponents(evaluateNode(t, guardPoints), R);
  const p99 = (t: SdfNode) => nearSurfaceErrorQuantile(evaluateNode(t, samples), samples, band);
  const roughProbeOf = lazy(() => makeRoughnessProbe(importance ? makeSet({ ...options.sampling, band, curvatureWeight: 0, residualWeight: 0 }) : samples, vs, { count: options.roughnessPolishProbe ?? 1024, seed: 5 }));
  const normalTermOf = (w: number): NormalTermOptions => {
    if (!samples.nx) attachNormals(samples, referenceNormals(field));
    return { weight: w * vs * vs, band, h: (options.normalPolishStep ?? 0.5) * vs, maxSamples: options.normalMaxSamples ?? 1500, seed: 11 };
  };
  const roughnessPolishOf = (cur: RefineResult, label: string): RefineResult => {
    emit({ type: 'stage', stage: 'polish', message: `${label} (weight ${rp}${np > 0 ? `, normal ${np}` : ''})` });
    const polishNormal = np > 0 ? normalTermOf(np) : undefined;
    const ties = tiesOf({ param: cur.param, raw: cur.raw });
    // (the template carries the current values: thinSizeMask reads thickness from it)
    const polishParam = parameterize(cur.tree).param;
    const polishMask = options.roughnessPolishParams === 'blends' ? blendMask(polishParam)
      : thinSizeMask(polishParam, (options.roughnessPolishKeepThin ?? 0) * vs, !!options.roughnessPolishKeepCuts);
    const r = refine({ param: cur.param, raw: cur.raw }, samples, {
      ...common, normalTerm: polishNormal, lr: lr * 0.5, iterations: options.roughnessPolishIterations ?? 150, patience: 30, tolerance: 1e-4,
      ...(rp > 0 ? { roughnessTerm: { probe: roughProbeOf(), weight: rp * vs * vs } } : {}), ...(ties ? { ties } : {}),
      mask: polishMask,
    });
    const L = makeObjective(r.param, samples).distanceLoss(r.raw);
    // Guards: the polish must not split the shape (significant inside
    // components on the field grid) nor open large local errors (p99 of the
    // near-surface error), the two ways a roughness prior removes thin parts.
    const c0 = compsOf(cur.tree), c1 = compsOf(r.tree);
    const e0 = p99(cur.tree), e1 = p99(r.tree);
    const ok = c1 <= c0 && e1 <= e0 * ROUGH_POLISH_P99_SLACK + 0.1 * vs;
    emit({ type: 'stage', stage: 'polish', message: `${label} ${ok ? 'kept' : 'rejected'} (components ${c0} -> ${c1}, p99 error ${(e0 / vs).toFixed(2)} -> ${(e1 / vs).toFixed(2)} vox)` });
    return ok ? { ...r, loss: L, distanceLoss: L } : cur;
  };
  if (rp > 0 || np > 0) current = roughnessPolishOf(current, 'roughness polish');

  // Feature pass (feature-pass.ts): seed primitives where the normals are wrong,
  // then polish again (same masks and guards).
  const fpN = Math.min(options.featurePass ?? 0, maxPrims - countPrimitives(current.tree));
  if (fpN > 0) {
    const fw = options.featureNormalWeight ?? (np > 0 ? np : 3);
    const fp = featurePass(current, samples, {
      voxel: vs, mirror, room: fpN,
      normalTerm: normalTermOf(fw),
      refine: { lengthScale: extent, lr: lr * 0.5, iterations: 120, patience: 30, tolerance: 1e-4, ...(rp > 0 ? { roughnessTerm: { probe: roughProbeOf(), weight: rp * vs * vs } } : {}) },
      tiesOf: (t) => tiesOf(t),
      ...(options.featureMaxRoughnessRise !== undefined && options.featureMaxRoughnessRise < 0 ? {} : {
        roughness: (t: SdfNode) => treeRoughness(t, roughProbeOf()), maxRoughnessRise: options.featureMaxRoughnessRise ?? 0.05,
      }),
      guard: (a, b) => compsOf(b) <= compsOf(a) && p99(b) <= p99(a) * ROUGH_POLISH_P99_SLACK + 0.1 * vs,
      log: (m) => emit({ type: 'stage', stage: 'polish', message: m }),
    });
    if (fp.added.length) {
      const L = makeObjective(fp.res.param, samples).distanceLoss(fp.res.raw);
      current = { ...fp.res, loss: L, distanceLoss: L };
      emit({ type: 'stage', stage: 'polish', message: `feature pass added ${fp.added.join(', ')}` });
      if (rp > 0 || np > 0) current = roughnessPolishOf(current, 'feature polish');
    }
  }

  // Optional decaying distance clamp: refine against min(max(d, -c), c) for a
  // shrinking c, focusing the last iterations on the surface; kept only if
  // the (unclamped) loss does not get worse.
  if (options.polishClamp?.length) {
    let x: RefineResult = current;
    for (const c of options.polishClamp) {
      x = yield* refineOne({ param: x.param, raw: x.raw }, samples, { lr: lr * 0.5, asymmetry: { clamp: c * vs } });
    }
    const { distanceLoss } = makeObjective(x.param, samples);
    const L = distanceLoss(x.raw);
    if (L <= current.distanceLoss * (1 + (options.polishClampTolerance ?? 0))) current = { ...x, loss: L, distanceLoss: L };
  }

  if (options.anneal) {
    const a0 = options.anneal;
    emit({ type: 'stage', stage: 'anneal', message: `annealing structure (${a0.chains ?? 4} chains x ${a0.proposals ?? 6} neighbours, lambda ${a0.lambda ?? 2e-4})` });
    const a = yield* annealStructure(current, {
      field, samples, kinds, mirror, maxPrimitives: maxPrims, allowSubtract: options.allowSubtract !== false, lr, extent,
      evaluateOnGrid: (t) => proposer.model(t),
      proposePeaks: (m, op, o) => proposer.peaks(m, op, o),
      onProgress: (p) => emit({ type: 'anneal', ...p }),
    }, a0);
    if (a.changed) {
      current = a.res;
      const links = treeToLinks(current.tree) ?? [];
      history = links.map((l, i) => ({
        primitives: i + 1, op: l.op, kind: `${primitiveKindOf(l.node)}:anneal`, candidateLoss: current.loss, loss: current.loss, accepted: true,
      }));
    }
  }

  // GPU losses are f32 sums: re-score the winner in f64 on the CPU.
  if (backend.gpu) {
    const L = makeObjective(current.param, samples).distanceLoss(current.raw);
    current = { ...current, loss: L, distanceLoss: L };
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
    sampleCount: samples.x.length,
    sampling: mode,
  };
}
