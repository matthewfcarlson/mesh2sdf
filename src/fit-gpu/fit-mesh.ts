/**
 * fitMesh on the GPU: drives the same search generator as the CPU fitMesh
 * (src/fit/greedy.ts fitMeshCore) but runs every yielded batch of refine
 * jobs (src/fit/jobs.ts) as one GpuRefiner.refineBatch:
 *
 *   - candidate quick fits of a depth (all beam states at once, lockstep),
 *     with cross-job early rejection at iteration 20 (batchAbort)
 *   - the selected candidates' full refines (both starts)
 *   - extension quick fits (singles and mirrored pairs) and the refine rounds,
 *     both extension modes (hard chain / smooth) in lockstep
 *   - replace-pass candidates of a link, smooth-blend variants, and the
 *     final polish restarts (one parallel batch from the polished point)
 *
 * Frozen-rest fits evaluate only the free primitive (or the pair) on the GPU
 * with the frozen part of the tree as per-sample clamp bounds or a smooth
 * base (GpuJobOuter). Mirrored pairs are fitted untied on the search samples
 * plus their reflections, starting from an exactly mirrored pair: the loss is
 * invariant under swapping the halves through the mirror, so Adam keeps them
 * mirrored (up to f32 rounding), which matches the CPU's tied fit.
 *
 * Not on the GPU: the normal / eikonal term (normalWeight / eikonalWeight >
 * 0) falls back to the CPU fitMesh (result.backend = 'cpu'); finite
 * difference gradients are a CPU refine() option only. The winner's loss is
 * re-scored on the CPU in f64.
 */

import { decode, parameterize, type Parameterization } from '../fit/params';
import { stepScaleFor, type RefineResult } from '../fit/optimize';
import { makeRng, type ReferenceField, type SampleSet } from '../fit/samples';
import { fitMesh, fitMeshCore, type FitOptions, type FitResult } from '../fit/greedy';
import { decideRejectBatch, type BatchReply, type BatchRequest, type FitGen, type FitJob, type JobResult } from '../fit/jobs';
import type { SdfNode } from '../rpn/tree';
import { GpuRefiner, type GpuJob, type GpuSamples } from './refiner';

export interface GpuFitOptions extends FitOptions {
  /** Cancels the fit between batches (rejects with an AbortError) */
  signal?: AbortSignal;
  /** Called after every GPU batch (jobs, ms) */
  onBatch?: (jobs: number, ms: number) => void;
}

export interface GpuFitResult extends FitResult {
  /** Backend that actually ran (the normal term falls back to the CPU) */
  backend: 'cpu' | 'gpu';
  /** GPU batches and jobs run */
  batches: number;
  jobs: number;
}

const now = () => (typeof performance !== 'undefined' ? performance.now() : Date.now());

/**
 * Sample sets uploaded once and shared by batches. When a batch needs a set
 * that is not resident, only the sets of that batch are uploaded (local
 * refines bring a new subset per job, which must not pile up).
 */
class SampleRegistry {
  private sets: SampleSet[] = [];
  private gpu: GpuSamples | null = null;
  constructor(private refiner: GpuRefiner) {}
  /** Make every set of a batch resident (call before index()). */
  require(needed: SampleSet[]) {
    if (needed.every((s) => this.sets.includes(s))) return;
    this.gpu?.destroy();
    this.gpu = null;
    this.sets = [...new Set(needed)];
  }
  index(s: SampleSet): number {
    let i = this.sets.indexOf(s);
    if (i < 0) {
      i = this.sets.push(s) - 1;
      this.gpu?.destroy();
      this.gpu = null;
    }
    return i;
  }
  buffers(): GpuSamples {
    this.gpu ??= this.refiner.uploadSamples(this.sets);
    return this.gpu;
  }
  destroy() {
    this.gpu?.destroy();
    this.gpu = null;
  }
}

const gauss = (rng: () => number) => Math.sqrt(-2 * Math.log(rng() + 1e-300)) * Math.cos(2 * Math.PI * rng());

/** Fitted free nodes of a frozen job's decoded program (a mirrored pair is union(P, P')). */
function freeNodes(job: FitJob, tree: SdfNode): SdfNode[] {
  return job.tree.type === 'union' && tree.type === 'union' ? [tree.a, tree.b] : [tree];
}

/** Run one batch request (all groups in one refineBatch, plus one batch of restarts if any). */
async function runBatchGpu(refiner: GpuRefiner, reg: SampleRegistry, req: BatchRequest): Promise<{ reply: BatchReply; jobs: number }> {
  const flat: { job: FitJob; group: number }[] = [];
  req.forEach((g, gi) => g.jobs.forEach((job) => flat.push({ job, group: gi })));
  if (!flat.length) return { reply: req.map(() => []), jobs: 0 };
  reg.require(flat.map(({ job }) => job.samples));
  const items = flat.map(({ job }) => {
    const pr = job.kind === 'full' && job.start ? { param: job.start.param, raw: Float64Array.from(job.start.raw) } : parameterize(job.tree);
    return { ...pr, samples: reg.index(job.samples), outer: job.kind === 'frozen' ? job.outer?.() : undefined };
  });
  const gs = reg.buffers();
  const toGpu = (k: number, raw: ArrayLike<number>): GpuJob => {
    const o = flat[k].job.opts;
    return {
      param: items[k].param, raw, samples: items[k].samples, outer: items[k].outer,
      options: { iterations: o.iterations, lr: o.lr, lengthScale: o.lengthScale, patience: o.patience, tolerance: o.tolerance, asymmetry: o.asymmetry, mask: o.mask, ties: o.ties },
    };
  };
  const ats = [...new Set(req.filter((g) => g.reject).map((g) => g.reject!.at))];
  if (ats.length > 1) throw new Error('runBatchGpu: groups with different rejection iterations in one batch');
  const maxIters = Math.max(...flat.map((f) => f.job.opts.iterations));
  const batchAbort = ats.length ? {
    iteration: ats[0],
    decide: (losses: Float64Array) => {
      const stop = new Array<boolean>(flat.length).fill(false);
      req.forEach((g, gi) => {
        if (!g.reject) return;
        const idx = flat.map((f, k) => (f.group === gi ? k : -1)).filter((k) => k >= 0);
        const d = decideRejectBatch(g.reject, g.jobs, idx.map((k) => losses[k]));
        idx.forEach((k, j) => { stop[k] = d[j]; });
      });
      return stop;
    },
  } : undefined;
  // Long refines stop as soon as every job hit its patience limit.
  const checkEvery = maxIters > 80 ? 30 : 0;
  let res = await refiner.refineBatch(items.map((it, k) => toGpu(k, it.raw)), gs, { checkEvery, batchAbort });
  let count = flat.length;
  // Jittered restarts (refine() semantics, but all from the first run's best, in one batch).
  const rs = flat.map((f) => f.job.opts.restarts ?? 0);
  if (rs.some((r) => r > 0)) {
    const extra: { k: number; job: GpuJob }[] = [];
    flat.forEach((f, k) => {
      if (!rs[k]) return;
      const rng = makeRng(f.job.opts.seed ?? 7);
      const stepScale = stepScaleFor(items[k].param, f.job.opts.lengthScale);
      const jitter = f.job.opts.jitter ?? 0.05;
      for (let r = 0; r < rs[k]; r++) {
        const x = Float64Array.from(res[k].raw);
        for (let i = 0; i < x.length; i++) if (!f.job.opts.mask || f.job.opts.mask[i]) x[i] += gauss(rng) * jitter * stepScale[i];
        // (ties: the refiner projects the jittered start)
        extra.push({ k, job: toGpu(k, x) });
      }
    });
    const run = await refiner.refineBatch(extra.map((e) => e.job), gs, { checkEvery });
    count += extra.length;
    res = [...res];
    extra.forEach((e, j) => { if (run[j].loss < res[e.k].loss) res[e.k] = run[j]; });
  }
  const results: JobResult[] = flat.map(({ job }, k) => {
    const param: Parameterization = items[k].param;
    const raw = res[k].raw;
    const loss = Number.isFinite(res[k].loss) && res[k].loss < 1e37 ? res[k].loss : Infinity;
    const tree = decode(param, raw);
    if (job.kind === 'full') {
      const r: RefineResult = { tree, param, raw, loss, distanceLoss: loss, history: res[k].history };
      return { loss, nodes: [tree], res: r };
    }
    return { loss, nodes: freeNodes(job, tree) };
  });
  const reply: BatchReply = req.map(() => []);
  flat.forEach((f, k) => reply[f.group].push(results[k]));
  return { reply, jobs: count };
}

/** Drive a fit generator with GPU batches. */
export async function runFitGpu<T>(
  refiner: GpuRefiner, gen: FitGen<T>, opts: { signal?: AbortSignal; onBatch?: (jobs: number, ms: number) => void } = {}
): Promise<{ value: T; batches: number; jobs: number }> {
  const reg = new SampleRegistry(refiner);
  let batches = 0, jobs = 0;
  try {
    let r = gen.next(undefined as unknown as BatchReply);
    while (!r.done) {
      if (opts.signal?.aborted) throw abortError();
      const t0 = now();
      const out = await runBatchGpu(refiner, reg, r.value);
      batches++;
      jobs += out.jobs;
      opts.onBatch?.(out.jobs, now() - t0);
      if (opts.signal?.aborted) throw abortError();
      r = gen.next(out.reply);
    }
    return { value: r.value, batches, jobs };
  } finally {
    reg.destroy();
  }
}

function abortError(): Error {
  const e = new Error('fit cancelled');
  e.name = 'AbortError';
  return e;
}

/**
 * fitMesh with `backend: 'gpu'` (see the file comment). Accepts a device or
 * an existing GpuRefiner (keeps its compiled pipelines across fits).
 */
export async function fitMeshGpu(device: GPUDevice | GpuRefiner, field: ReferenceField, options: GpuFitOptions = {}): Promise<GpuFitResult> {
  const { signal, onBatch, ...fitOptions } = options;
  if ((options.normalWeight ?? 0) > 0 || (options.eikonalWeight ?? 0) > 0) {
    const r = fitMesh(field, { ...fitOptions, backend: 'cpu' });
    return { ...r, backend: 'cpu', batches: 0, jobs: 0 };
  }
  const refiner = device instanceof GpuRefiner ? device : new GpuRefiner(device);
  const out = await runFitGpu(refiner, fitMeshCore(field, { ...fitOptions, backend: 'gpu' }, { lockstep: true, gpu: true }), { signal, onBatch });
  return { ...out.value, backend: 'gpu', batches: out.batches, jobs: out.jobs };
}
