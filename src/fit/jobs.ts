/**
 * Backend-neutral refine jobs for fitMesh.
 *
 * The greedy search (greedy.ts) is written as a generator that yields
 * batches of independent jobs and receives their results. The CPU driver
 * (runFitCpu) runs each job in order through its `cpu` closure: exactly the
 * code fitMesh always ran, so the CPU result does not depend on this split.
 * The GPU driver (src/fit-gpu/fit-mesh.ts) runs a whole batch in one
 * GpuRefiner.refineBatch from the job's GPU description: `tree` (the
 * program), `samples` and, for frozen-rest fits, `outer` (the frozen part of
 * the tree as per-sample clamp bounds or a smooth-blend base).
 *
 * Early rejection is described by a policy, not a closure, so each backend
 * can apply it in its own way: the CPU compares each job against the jobs
 * that finished before it (sequential), the GPU compares every job's loss
 * at the rejection iteration against the others' at the same iteration.
 */

import type { SdfNode } from '../rpn/tree';
import type { LossAsymmetry } from './program';
import type { Parameterization } from './params';
import type { RefineResult } from './optimize';
import type { SampleSet } from './samples';
import type { ParamTies } from './mirror-ties';

/**
 * Frozen rest of the model around a 'frozen' job's program, per sample
 * (same shape as GpuJobOuter in src/fit-gpu/refiner.ts): clamp bounds of a
 * chain link (chain.ts frozenBounds / appendBounds), or the base of a
 * smooth append (fitAppended).
 */
export type GpuJobOuterSpec =
  | { mode: 'clamp'; sign: 1 | -1; lo: ArrayLike<number>; hi: ArrayLike<number> }
  | { mode: 'smoothUnion' | 'smoothSubtract'; base: ArrayLike<number>; k: number };

export interface JobOptions {
  iterations: number;
  lr: number;
  lengthScale: number;
  patience?: number;
  tolerance?: number;
  asymmetry?: LossAsymmetry;
  /** Jittered restarts from the best point (refine() semantics; the GPU runs them as one parallel batch) */
  restarts?: number;
  jitter?: number;
  seed?: number;
  /** 'full' jobs: only parameters with mask[i] true are updated */
  mask?: ArrayLike<boolean>;
  /** 'full' jobs: mirror ties (mirror-ties.ts), parameters kept exactly mirror-symmetric */
  ties?: ParamTies | null;
}

export interface JobResult {
  loss: number;
  /**
   * 'frozen' jobs: the fitted free nodes (one, or a mirrored pair).
   * 'full' jobs: [res.tree].
   */
  nodes: SdfNode[];
  /** 'full' jobs: the refine result */
  res?: RefineResult;
}

export interface FitJob {
  /**
   * 'full': refine every parameter of `tree`. 'frozen': `tree` is only the
   * free part (a primitive, or union(P, P') for a mirrored pair) and `outer`
   * gives the frozen rest of the model on `samples`.
   */
  kind: 'full' | 'frozen';
  tree: SdfNode;
  /** 'full' jobs: exact start (parameterization + raw) when the job does not start from `tree`'s values */
  start?: { param: Parameterization; raw: ArrayLike<number> };
  /** Sample set the GPU job runs on (mirrored pairs: the samples plus their reflections) */
  samples: SampleSet;
  outer?: () => GpuJobOuterSpec | undefined;
  opts: JobOptions;
  /** CPU implementation; `abort` is the policy's per-iteration test */
  cpu: (abort?: (iteration: number, loss: number) => boolean) => JobResult;
  /** Weight of the job in a 'gain' policy (primitives added) and its rank multiplier */
  nprim?: number;
  bias?: number;
  /** 'gain' policy: loss of the current model on this job's GPU sample set */
  gpuBase?: number;
}

/** How a batch drops hopeless jobs at iteration `at`. */
export type RejectPolicy =
  /** loss > factor * (keep-th best): CPU against finished jobs' final losses, GPU against the batch at `at` */
  | { type: 'keep'; at: number; keep: number; factor: number }
  /** gain per primitive (base - L) / nprim below `fraction` of the best (bias-weighted) gain so far */
  | { type: 'gain'; at: number; base: number; fraction: number }
  /** loss > factor * best loss so far */
  | { type: 'best'; at: number; factor: number };

export interface JobGroup {
  jobs: FitJob[];
  reject?: RejectPolicy;
}

/** A batch request: groups are independent (own rejection policy each). */
export type BatchRequest = JobGroup[];
export type BatchReply = JobResult[][];

export type FitGen<T> = Generator<BatchRequest, T, BatchReply>;

/** Yield one group and return its results. */
export function* runJobs(jobs: FitJob[], reject?: RejectPolicy): FitGen<JobResult[]> {
  if (!jobs.length) return [];
  const [r] = yield [{ jobs, reject }];
  return r;
}

/**
 * Run several sub-searches. Sequential (one after the other, as plain
 * yield*) unless `lockstep`, where every generator's pending request is
 * merged into one batch per round (the GPU backend: one dispatch for all).
 */
export function* parallel<T>(gens: FitGen<T>[], lockstep: boolean): FitGen<T[]> {
  const out: T[] = new Array(gens.length);
  if (!lockstep) {
    for (let i = 0; i < gens.length; i++) out[i] = yield* gens[i];
    return out;
  }
  const pending: (BatchRequest | null)[] = gens.map((g, i) => {
    const r = g.next(undefined as unknown as BatchReply);
    if (r.done) { out[i] = r.value; return null; }
    return r.value;
  });
  while (pending.some((p) => p)) {
    const merged: BatchRequest = [];
    const spans: [number, number][] = [];
    pending.forEach((p, i) => {
      spans[i] = [merged.length, p ? p.length : 0];
      if (p) merged.push(...p);
    });
    const reply = yield merged;
    pending.forEach((p, i) => {
      if (!p) return;
      const [s, n] = spans[i];
      const r = gens[i].next(reply.slice(s, s + n));
      if (r.done) { out[i] = r.value; pending[i] = null; } else pending[i] = r.value;
    });
  }
  return out;
}

/** CPU execution of one group: jobs in order, rejection against the jobs finished before. */
export function runGroupCpu(group: JobGroup): JobResult[] {
  const p = group.reject;
  const finals: number[] = [];
  let bestGain = 0, bestLoss = Infinity;
  return group.jobs.map((job) => {
    let abort: ((it: number, L: number) => boolean) | undefined;
    if (p?.type === 'keep') {
      abort = (it, L) => it === p.at && finals.length >= p.keep && L > p.factor * finals[p.keep - 1];
    } else if (p?.type === 'gain') {
      const n = job.nprim ?? 1;
      abort = (it, L) => it === p.at && (p.base - L) / n < p.fraction * bestGain;
    } else if (p?.type === 'best') {
      abort = (it, L) => Number.isFinite(bestLoss) && it === p.at && L > p.factor * bestLoss;
    }
    const r = job.cpu(abort);
    if (p?.type === 'keep') {
      finals.push(r.loss);
      finals.sort((a, b) => a - b);
    } else if (p?.type === 'gain') {
      const g = ((p.base - r.loss) / (job.nprim ?? 1)) * (job.bias ?? 1);
      if (g > bestGain) bestGain = g;
    } else if (p?.type === 'best') {
      if (r.loss < bestLoss) bestLoss = r.loss;
    }
    return r;
  });
}

/**
 * GPU-side rejection decision at iteration `p.at` from every job's loss at
 * that iteration (NaN = unknown, never rejected).
 */
export function decideRejectBatch(p: RejectPolicy, jobs: FitJob[], losses: ArrayLike<number>): boolean[] {
  const L = Array.from(losses);
  const known = L.filter((v) => Number.isFinite(v));
  if (p.type === 'keep') {
    if (known.length <= p.keep) return L.map(() => false);
    const kth = [...known].sort((a, b) => a - b)[p.keep - 1];
    return L.map((v) => Number.isFinite(v) && v > p.factor * kth);
  }
  if (p.type === 'best') {
    const best = Math.min(...known);
    return L.map((v) => Number.isFinite(v) && v > p.factor * best);
  }
  const base = (k: number) => jobs[k].gpuBase ?? p.base;
  let bestGain = 0;
  L.forEach((v, k) => {
    if (!Number.isFinite(v)) return;
    const g = ((base(k) - v) / (jobs[k].nprim ?? 1)) * (jobs[k].bias ?? 1);
    if (g > bestGain) bestGain = g;
  });
  return L.map((v, k) => Number.isFinite(v) && (base(k) - v) / (jobs[k].nprim ?? 1) < p.fraction * bestGain);
}

/** Drive a fit generator on the CPU (synchronously). */
export function runFitCpu<T>(gen: FitGen<T>): T {
  let r = gen.next(undefined as unknown as BatchReply);
  while (!r.done) r = gen.next(r.value.map(runGroupCpu));
  return r.value;
}
