/**
 * Batched GPU parameter refinement (WebGPU port of BatchEvaluator +
 * adam/refine from src/fit).
 *
 * A batch is a list of jobs, each an independent problem: its own program
 * (template), raw start vector, sample set and options (mask, asymmetry,
 * lr, iterations, ...). All jobs advance together: one iteration is two
 * dispatches (fit-eval.wgsl grad_main over (workgroups, jobs), then
 * fit-adam.wgsl adam_main over jobs). Every iteration of a refine is encoded
 * up front, so nothing is read back until the end (or every `checkEvery`
 * iterations when early abort / all-done checks are wanted). Jobs that hit
 * their patience / iteration limit set a done flag on the GPU and turn into
 * no-ops for the remaining dispatches.
 */

import evalShaderSrc from '../shaders/fit-eval.wgsl?raw';
import adamShaderSrc from '../shaders/fit-adam.wgsl?raw';
import adamLargeShaderSrc from '../shaders/fit-adam-large.wgsl?raw';
import { compileProgram, type CompiledProgram, type LossAsymmetry } from '../fit/program';
import { decode, normalizeRaw, parameterize, type Parameterization } from '../fit/params';
import { stepScaleFor, type RefineOptions, type RefineResult } from '../fit/optimize';
import { makeRng, type SampleSet } from '../fit/samples';
import { projectTies, type ParamTies } from '../fit/mirror-ties';
import type { SdfNode } from '../rpn/tree';
import {
  ADAM_SMALL_MAX_PARAMS, CHAIN_MAX_LINKS, CHAIN_MIN_LINKS, FLT_BIG, GPU_WG, INSTRUCTION_WORDS, JOB_WORDS, JSTATE_WORDS, OUTER_MODE, PSTATE_WORDS,
  chainLayout, packChainProgram, packInstructions, packJob, packJobState, packParamInfo, packParamState, packSamples,
  samplesPerThread, sizeClassFor, specializeAdamShader, specializeEvalShader, unpackJobState,
  type ChainLayout, type JobSettings, type SizeClass,
} from './pack';

type SampleData = Pick<SampleSet, 'x' | 'y' | 'z' | 'ref' | 'weight'>;

/** Sample sets resident on the GPU (concatenated); jobs pick one by index. */
export interface GpuSamples {
  posRef: GPUBuffer;
  weight: GPUBuffer;
  sets: { offset: number; count: number; invW: number }[];
  destroy(): void;
}

/** Per-job optimisation options (same names and defaults as RefineOptions / AdamOptions). */
export interface GpuJobOptions {
  iterations?: number;
  lr?: number;
  lrFinalFraction?: number;
  beta1?: number;
  beta2?: number;
  eps?: number;
  patience?: number;
  tolerance?: number;
  mask?: ArrayLike<boolean>;
  lengthScale?: number;
  asymmetry?: LossAsymmetry;
  /** Mirror ties (src/fit/mirror-ties.ts): start, gradients and steps projected onto the tied parameters */
  ties?: ParamTies | null;
}

/**
 * Frozen rest of a tree around the job's (free) program, per sample of the
 * job's set (src/fit/chain.ts): 'clamp' gives min(max(sign * c, lo), hi)
 * (a link of a left-deep UNION / SUBTRACT chain with the other links
 * frozen, see frozenBounds / appendBounds); 'smoothUnion' / 'smoothSubtract'
 * give SMOOTH_UNION(base, c, k) / SMOOTH_SUBTRACT(base, c, k) (fitAppended).
 * Arrays shared by several jobs (same object) are uploaded once.
 */
export type GpuJobOuter =
  | { mode: 'clamp'; sign: 1 | -1; lo: ArrayLike<number>; hi: ArrayLike<number> }
  | { mode: 'smoothUnion' | 'smoothSubtract'; base: ArrayLike<number>; k: number };

export interface GpuJob {
  param: Parameterization;
  raw: ArrayLike<number>;
  /** Index into the uploaded sample sets; default 0 */
  samples?: number;
  /** Overrides of the batch options for this job */
  options?: GpuJobOptions;
  /** Frozen rest of the tree (default none: the program is the whole model) */
  outer?: GpuJobOuter;
}

export interface GpuBatchOptions extends GpuJobOptions {
  /**
   * Read back job states every this many iterations: stop encoding once all
   * jobs are done and run `abort`. 0 (default without abort) = no
   * intermediate readback.
   */
  checkEvery?: number;
  /**
   * Early abort, checked at each checkpoint for every iteration run since the
   * last one (job index, iteration, loss at it). Unlike the CPU callback the
   * job may already have run up to `checkEvery - 1` further iterations, which
   * can only lower its best loss.
   */
  abort?: (job: number, iteration: number, loss: number) => boolean;
  /**
   * Cross-job early rejection: once every job has run `iteration`, `decide`
   * gets each job's loss at that iteration (its best loss if it stopped
   * earlier, NaN if it never got there) and returns the jobs to stop.
   */
  batchAbort?: { iteration: number; decide: (losses: Float64Array) => boolean[] };
  /** Approximate thread count per dispatch used to pick samples per thread; default 65536 */
  targetThreads?: number;
  /**
   * Left-deep chain programs with at least this many links run in chain mode
   * (fit-eval.wgsl: per-link tape, bounding-sphere culling, streaming
   * backward); default CHAIN_MIN_LINKS; Infinity disables.
   */
  chainMinLinks?: number;
}

export interface GpuJobResult {
  /** Best raw vector (normalised) */
  raw: Float64Array;
  /** Loss at `raw` (f32 accumulation) */
  loss: number;
  iterations: number;
  history: number[];
}

const DEFAULTS = {
  iterations: 200, lr: 0.02, lrFinalFraction: 0.05, beta1: 0.9, beta2: 0.999, eps: 1e-12,
  patience: Infinity, tolerance: 1e-4, lengthScale: 1,
};

interface Pipelines {
  grad: GPUComputePipeline;
  forward: GPUComputePipeline;
  adam: GPUComputePipeline;
  reduce: GPUComputePipeline;
}

interface Batch {
  progs: CompiledProgram[];
  pipes: Pipelines;
  jobCount: number;
  maxWg: number;
  maxSamples: number;
  code: GPUBuffer;
  jobs: GPUBuffer;
  pstate: GPUBuffer;
  pinfo: GPUBuffer;
  jstate: GPUBuffer;
  partials: GPUBuffer;
  gradOut: GPUBuffer;
  hist: GPUBuffer;
  outer: GPUBuffer;
  paramOff: number[];
  histOff: number[];
  iters: number[];
  totalParams: number;
  totalHist: number;
  destroy(): void;
}

const STORAGE = () => GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;

export class GpuRefiner {
  private pipelines = new Map<string, Pipelines>();

  constructor(readonly device: GPUDevice) {}

  private buffer(data: ArrayBuffer | ArrayBufferView, usage = STORAGE()): GPUBuffer {
    const size = Math.max(16, (data.byteLength + 15) & ~15);
    const limit = this.device.limits.maxStorageBufferBindingSize;
    if (size > limit) throw new Error(`GpuRefiner: buffer of ${size} bytes exceeds maxStorageBufferBindingSize ${limit}; split the batch`);
    const b = this.device.createBuffer({ size, usage, mappedAtCreation: true });
    const src = ArrayBuffer.isView(data) ? new Uint8Array(data.buffer, data.byteOffset, data.byteLength) : new Uint8Array(data);
    new Uint8Array(b.getMappedRange()).set(src);
    b.unmap();
    return b;
  }

  private empty(bytes: number): GPUBuffer {
    return this.buffer(new ArrayBuffer(Math.max(16, bytes)));
  }

  private async read(src: GPUBuffer, bytes: number): Promise<ArrayBuffer> {
    const size = (Math.max(4, bytes) + 3) & ~3;
    const staging = this.device.createBuffer({ size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(src, 0, staging, 0, size);
    this.device.queue.submit([enc.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const out = staging.getMappedRange().slice(0);
    staging.unmap();
    staging.destroy();
    return out;
  }

  private getPipelines(c: SizeClass): Pipelines {
    const key = `${c.slots}/${c.frames}/${c.params}/${c.links}/${c.adamParams}`;
    let p = this.pipelines.get(key);
    if (p) return p;
    const evalModule = this.device.createShaderModule({ code: specializeEvalShader(evalShaderSrc, c), label: `fit-eval ${key}` });
    const adamSrc = c.adamParams > ADAM_SMALL_MAX_PARAMS ? adamLargeShaderSrc : adamShaderSrc;
    const adamModule = this.device.createShaderModule({ code: specializeAdamShader(adamSrc, c), label: `fit-adam ${key}` });
    p = {
      grad: this.device.createComputePipeline({ layout: 'auto', compute: { module: evalModule, entryPoint: 'grad_main' } }),
      forward: this.device.createComputePipeline({ layout: 'auto', compute: { module: evalModule, entryPoint: 'forward_main' } }),
      adam: this.device.createComputePipeline({ layout: 'auto', compute: { module: adamModule, entryPoint: 'adam_main', constants: { MODE: 1 } } }),
      reduce: this.device.createComputePipeline({ layout: 'auto', compute: { module: adamModule, entryPoint: 'adam_main', constants: { MODE: 0 } } }),
    };
    this.pipelines.set(key, p);
    return p;
  }

  /** Upload one or more sample sets (jobs refer to them by index). */
  uploadSamples(sets: SampleData | SampleData[]): GpuSamples {
    const list = Array.isArray(sets) ? sets : [sets];
    const packed = list.map(packSamples);
    const total = packed.reduce((s, p) => s + p.count, 0);
    const posRef = new Float32Array(total * 4), weight = new Float32Array(total);
    const meta: GpuSamples['sets'] = [];
    let off = 0;
    for (const p of packed) {
      posRef.set(p.posRef, off * 4);
      weight.set(p.weight, off);
      meta.push({ offset: off, count: p.count, invW: p.invW });
      off += p.count;
    }
    const a = this.buffer(posRef), b = this.buffer(weight);
    return { posRef: a, weight: b, sets: meta, destroy: () => { a.destroy(); b.destroy(); } };
  }

  private prepare(jobs: GpuJob[], samples: GpuSamples, opts: GpuBatchOptions, normalize: boolean): Batch {
    if (!jobs.length) throw new Error('GpuRefiner: empty batch');
    const progs = jobs.map((j) => compileProgram(j.param));
    const minLinks = opts.chainMinLinks ?? CHAIN_MIN_LINKS;
    const chainCache = new Map<Parameterization, ChainLayout | null>();
    const chains = jobs.map((j) => {
      if (!Number.isFinite(minLinks)) return null;
      if (!chainCache.has(j.param)) {
        const ch = chainLayout(j.param);
        chainCache.set(j.param, ch && ch.links.length >= minLinks && ch.links.length <= CHAIN_MAX_LINKS ? ch : null);
      }
      return chainCache.get(j.param)!;
    });
    const cls = sizeClassFor(progs, chains);
    const pipes = this.getPipelines(cls);
    const J = jobs.length;
    const maxSamples = Math.max(...jobs.map((j) => samples.sets[j.samples ?? 0].count));
    const spt = samplesPerThread(maxSamples, J, opts.targetThreads);

    const codeLenOf = (k: number) => {
      const ch = chains[k];
      return ch ? ch.links.length + ch.links.reduce((a, l) => a + l.prog.code.length, 0) : progs[k].code.length;
    };
    const codeWords = progs.reduce((s, _p, k) => s + codeLenOf(k) * INSTRUCTION_WORDS, 0);
    const totalParams = progs.reduce((s, p) => s + p.param.size, 0);
    const code = new Uint32Array(Math.max(8, codeWords));
    const jobBuf = new ArrayBuffer(J * JOB_WORDS * 4);
    const pstate = new Float32Array(Math.max(1, totalParams) * PSTATE_WORDS);
    const pinfo = new Uint32Array(Math.max(1, totalParams));
    const jstate = new ArrayBuffer(J * JSTATE_WORDS * 4);
    const paramOff: number[] = [], histOff: number[] = [], iters: number[] = [];
    // frozen-outer data: one vec2 block per distinct (array, array) pair
    const outerBlocks: { a: ArrayLike<number>; b: ArrayLike<number> | null; off: number; count: number }[] = [];
    let outerLen = 0;
    const outerOffset = (a: ArrayLike<number>, b: ArrayLike<number> | null, count: number) => {
      const hit = outerBlocks.find((o) => o.a === a && o.b === b && o.count === count);
      if (hit) return hit.off;
      if (a.length < count || (b && b.length < count)) throw new Error('GpuRefiner: outer arrays shorter than the sample set');
      outerBlocks.push({ a, b, off: outerLen, count });
      outerLen += count;
      return outerLen - count;
    };
    let codeOff = 0, pOff = 0, partialOff = 0, outOff = 0, hOff = 0, maxWg = 1;
    jobs.forEach((job, k) => {
      const prog = progs[k];
      const o = { ...DEFAULTS, ...stripUndefined(opts), ...stripUndefined(job.options ?? {}) };
      const set = samples.sets[job.samples ?? 0];
      if (!set) throw new Error(`GpuRefiner: job ${k} refers to missing sample set ${job.samples}`);
      const raw = Float64Array.from(job.raw);
      if (raw.length !== prog.param.size) throw new Error(`GpuRefiner: job ${k} raw length ${raw.length} != ${prog.param.size}`);
      const ties = job.options?.ties ?? null;
      if (normalize) {
        if (ties) projectTies(ties, raw);
        normalizeRaw(prog.param, raw);
      }
      const ch = chains[k];
      code.set(ch ? packChainProgram(ch, codeOff) : packInstructions(prog), codeOff * INSTRUCTION_WORDS);
      pstate.set(packParamState(prog.param, raw, stepScaleFor(prog.param, o.lengthScale), ties), pOff * PSTATE_WORDS);
      pinfo.set(packParamInfo(prog.param, o.mask, ties), pOff);
      const wgCount = Math.max(1, Math.ceil(set.count / (GPU_WG * spt)));
      maxWg = Math.max(maxWg, wgCount);
      const settings: JobSettings = {
        iterations: o.iterations, lr: o.lr, lrFinalFraction: o.lrFinalFraction, beta1: o.beta1, beta2: o.beta2,
        eps: o.eps, patience: o.patience, tolerance: o.tolerance, asymmetry: o.asymmetry,
      };
      const ou = job.outer;
      const outerFields = !ou ? {} : ou.mode === 'clamp'
        ? { outerMode: OUTER_MODE.clamp, outerOff: outerOffset(ou.lo, ou.hi, set.count), outerSign: ou.sign }
        : { outerMode: OUTER_MODE[ou.mode], outerOff: outerOffset(ou.base, null, set.count), outerK: ou.k };
      packJob({
        codeOff, codeLen: ch ? ch.links.length : prog.code.length, paramOff: pOff, paramCount: prog.param.size, root: ch ? 0 : prog.root,
        slotCount: ch ? ch.maxSlots : prog.slotCount, frameCount: ch ? ch.maxFrames : prog.frameCount, partialOff, wgCount, spt,
        sampleOff: set.offset, sampleCount: set.count, outOff, histOff: hOff, invW: set.invW, ...outerFields,
        chainCount: ch ? ch.links.length : 0,
      }, settings, jobBuf, k * JOB_WORDS * 4);
      packJobState(jstate, k * JSTATE_WORDS * 4);
      paramOff.push(pOff); histOff.push(hOff); iters.push(o.iterations);
      codeOff += codeLenOf(k);
      pOff += prog.param.size;
      partialOff += wgCount * (prog.param.size + 1);
      outOff += set.count;
      hOff += Math.max(1, o.iterations);
    });
    const outerData = new Float32Array(Math.max(1, outerLen) * 2);
    const big = (v: number) => (v > FLT_BIG ? FLT_BIG : v < -FLT_BIG ? -FLT_BIG : v);
    for (const o of outerBlocks) {
      for (let i = 0; i < o.count; i++) {
        outerData[(o.off + i) * 2] = big(o.a[i]);
        outerData[(o.off + i) * 2 + 1] = o.b ? big(o.b[i]) : 0;
      }
    }
    const buffers = {
      outer: this.buffer(outerData),
      code: this.buffer(code),
      jobs: this.buffer(jobBuf),
      pstate: this.buffer(pstate),
      pinfo: this.buffer(pinfo),
      jstate: this.buffer(jstate),
      partials: this.empty(partialOff * 4),
      gradOut: this.empty(Math.max(1, totalParams) * 4),
      hist: this.empty(hOff * 4),
    };
    return {
      progs, pipes, jobCount: J, maxWg, maxSamples, ...buffers, paramOff, histOff, iters, totalParams, totalHist: hOff,
      destroy: () => Object.values(buffers).forEach((b) => b.destroy()),
    };
  }

  private gradBindGroup(b: Batch, s: GpuSamples): GPUBindGroup {
    return this.device.createBindGroup({
      layout: b.pipes.grad.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: s.posRef } },
        { binding: 1, resource: { buffer: s.weight } },
        { binding: 2, resource: { buffer: b.code } },
        { binding: 3, resource: { buffer: b.jobs } },
        { binding: 4, resource: { buffer: b.pstate } },
        { binding: 5, resource: { buffer: b.jstate } },
        { binding: 6, resource: { buffer: b.partials } },
        { binding: 8, resource: { buffer: b.outer } },
      ],
    });
  }

  private adamBindGroup(b: Batch, pipe: GPUComputePipeline): GPUBindGroup {
    return this.device.createBindGroup({
      layout: pipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: b.jobs } },
        { binding: 1, resource: { buffer: b.partials } },
        { binding: 2, resource: { buffer: b.pstate } },
        { binding: 3, resource: { buffer: b.pinfo } },
        { binding: 4, resource: { buffer: b.jstate } },
        { binding: 5, resource: { buffer: b.gradOut } },
        { binding: 6, resource: { buffer: b.hist } },
      ],
    });
  }

  /** Distances of every job at every sample of its set (forward pass only). */
  async evaluate(jobs: GpuJob[], samples: GpuSamples, opts: GpuBatchOptions = {}): Promise<Float32Array[]> {
    const b = this.prepare(jobs, samples, opts, false);
    const counts = jobs.map((j) => samples.sets[j.samples ?? 0].count);
    const total = counts.reduce((s, c) => s + c, 0);
    const dist = this.empty(total * 4);
    try {
      const bg = this.device.createBindGroup({
        layout: b.pipes.forward.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: samples.posRef } },
          { binding: 2, resource: { buffer: b.code } },
          { binding: 3, resource: { buffer: b.jobs } },
          { binding: 4, resource: { buffer: b.pstate } },
          { binding: 7, resource: { buffer: dist } },
          { binding: 8, resource: { buffer: b.outer } },
        ],
      });
      const enc = this.device.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(b.pipes.forward);
      pass.setBindGroup(0, bg);
      pass.dispatchWorkgroups(Math.ceil(b.maxSamples / GPU_WG), b.jobCount);
      pass.end();
      this.device.queue.submit([enc.finish()]);
      const all = new Float32Array(await this.read(dist, total * 4));
      let off = 0;
      return counts.map((c) => {
        const r = all.slice(off, off + c);
        off += c;
        return r;
      });
    } finally {
      dist.destroy();
      b.destroy();
    }
  }

  /**
   * Weighted loss and its gradient w.r.t. the raw vector of every job (same
   * definition as BatchEvaluator.lossAndGrad with the job's asymmetry).
   */
  async lossAndGrad(jobs: GpuJob[], samples: GpuSamples, opts: GpuBatchOptions = {}): Promise<{ loss: number; grad: Float32Array }[]> {
    const b = this.prepare(jobs, samples, opts, false);
    try {
      const enc = this.device.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(b.pipes.grad);
      pass.setBindGroup(0, this.gradBindGroup(b, samples));
      pass.dispatchWorkgroups(b.maxWg, b.jobCount);
      pass.setPipeline(b.pipes.reduce);
      pass.setBindGroup(0, this.adamBindGroup(b, b.pipes.reduce));
      pass.dispatchWorkgroups(b.jobCount);
      pass.end();
      this.device.queue.submit([enc.finish()]);
      const [js, gr] = await Promise.all([this.read(b.jstate, b.jobCount * JSTATE_WORDS * 4), this.read(b.gradOut, b.totalParams * 4)]);
      const g = new Float32Array(gr);
      return jobs.map((_, k) => ({
        loss: unpackJobState(js, k).last,
        grad: g.slice(b.paramOff[k], b.paramOff[k] + b.progs[k].param.size),
      }));
    } finally {
      b.destroy();
    }
  }

  /** Run Adam on every job of the batch (see adam() in src/fit/optimize.ts for the semantics). */
  async refineBatch(jobs: GpuJob[], samples: GpuSamples, options: GpuBatchOptions = {}): Promise<GpuJobResult[]> {
    const b = this.prepare(jobs, samples, options, true);
    try {
      const gradBG = this.gradBindGroup(b, samples);
      const adamBG = this.adamBindGroup(b, b.pipes.adam);
      // iteration `iters` is the final evaluation (adam's trailing f(x))
      const total = Math.max(...b.iters) + 1;
      const every = options.checkEvery ?? (options.abort ? 20 : 0);
      const chunk = every > 0 ? every : total;
      const checked = new Array<number>(b.jobCount).fill(0);
      const jsBytes = b.jobCount * JSTATE_WORDS * 4;
      // iteration index `it` is evaluated by the (it + 1)-th dispatch pair
      const ba = options.batchAbort && options.batchAbort.iteration < total - 1 ? options.batchAbort : undefined;
      let baPending = !!ba;
      for (let done = 0; done < total;) {
        let n = Math.min(chunk, total - done);
        if (baPending && done < ba!.iteration + 1) n = Math.min(n, ba!.iteration + 1 - done);
        const enc = this.device.createCommandEncoder();
        const pass = enc.beginComputePass();
        for (let k = 0; k < n; k++) {
          pass.setPipeline(b.pipes.grad);
          pass.setBindGroup(0, gradBG);
          pass.dispatchWorkgroups(b.maxWg, b.jobCount);
          pass.setPipeline(b.pipes.adam);
          pass.setBindGroup(0, adamBG);
          pass.dispatchWorkgroups(b.jobCount);
        }
        pass.end();
        this.device.queue.submit([enc.finish()]);
        done += n;
        const baNow = baPending && done >= ba!.iteration + 1;
        if (done >= total || (every <= 0 && !baNow)) continue;
        const js = await this.read(b.jstate, jsBytes);
        const states = Array.from({ length: b.jobCount }, (_, k) => unpackJobState(js, k));
        if (baNow) {
          baPending = false;
          const hist = new Float32Array(await this.read(b.hist, b.totalHist * 4));
          const it = ba!.iteration;
          const losses = Float64Array.from(states, (s, k) =>
            it < b.iters[k] && s.it > it ? hist[b.histOff[k] + it] : s.done || s.it <= it ? (s.best < FLT_BIG ? s.best : NaN) : NaN);
          const stop = ba!.decide(losses);
          states.forEach((s, k) => {
            if (s.done || !stop[k]) return;
            const u = new Uint32Array(js, k * JSTATE_WORDS * 4, JSTATE_WORDS);
            u[2] = 1;
            u[3] = s.it;
            s.done = true;
            this.device.queue.writeBuffer(b.jstate, k * JSTATE_WORDS * 4, js, k * JSTATE_WORDS * 4, JSTATE_WORDS * 4);
          });
        }
        if (options.abort) {
          const hist = new Float32Array(await this.read(b.hist, b.totalHist * 4));
          states.forEach((s, k) => {
            if (s.done) return;
            for (let it = checked[k]; it < Math.min(s.it, b.iters[k]); it++) {
              if (options.abort!(k, it, hist[b.histOff[k] + it])) {
                const u = new Uint32Array(js, k * JSTATE_WORDS * 4, JSTATE_WORDS);
                u[2] = 1;
                u[3] = s.it;
                s.done = true;
                this.device.queue.writeBuffer(b.jstate, k * JSTATE_WORDS * 4, js, k * JSTATE_WORDS * 4, JSTATE_WORDS * 4);
                break;
              }
            }
            checked[k] = s.it;
          });
        }
        if (states.every((s) => s.done)) break;
      }
      const [js, ps, hs] = await Promise.all([
        this.read(b.jstate, jsBytes),
        this.read(b.pstate, b.totalParams * PSTATE_WORDS * 4),
        this.read(b.hist, b.totalHist * 4),
      ]);
      const pst = new Float32Array(ps), hist = new Float32Array(hs);
      return jobs.map((_, k) => {
        const s = unpackJobState(js, k);
        const P = b.progs[k].param.size, o = b.paramOff[k];
        const raw = new Float64Array(P);
        for (let i = 0; i < P; i++) raw[i] = pst[(o + i) * PSTATE_WORDS + 4];
        const iterations = s.done ? s.iterations : b.iters[k];
        return {
          raw, loss: s.best, iterations,
          history: Array.from(hist.subarray(b.histOff[k], b.histOff[k] + Math.min(iterations, b.iters[k]))),
        };
      });
    } finally {
      b.destroy();
    }
  }
}

function stripUndefined<T extends object>(o: T): Partial<T> {
  const out: Partial<T> = {};
  for (const k in o) if (o[k] !== undefined) out[k] = o[k];
  return out;
}

export type GpuRefineStart = SdfNode | { param: Parameterization; raw: ArrayLike<number> };

export interface GpuRefineOptions extends Omit<RefineOptions, 'gradient' | 'normalTerm' | 'abort'>, Omit<GpuBatchOptions, keyof GpuJobOptions> {}

/**
 * GPU counterpart of refine() for a batch of starts sharing one sample set:
 * same options (except `gradient`, `normalTerm` and the CPU `abort`; use the
 * batch `abort`), including jittered restarts from each job's best point
 * (same per-job RNG stream as refine with the same seed). Returns
 * RefineResult-compatible records (loss from f32 accumulation).
 */
export async function refineOnGpu(
  refiner: GpuRefiner,
  starts: GpuRefineStart[],
  samples: SampleSet | GpuSamples,
  options: GpuRefineOptions & { perJob?: GpuJobOptions[] } = {}
): Promise<(RefineResult & { iterations: number })[]> {
  if ((options as RefineOptions).normalTerm) throw new Error('refineOnGpu: normalTerm is not supported on the GPU');
  const own = !('posRef' in samples);
  const gs = own ? refiner.uploadSamples(samples as SampleSet) : (samples as GpuSamples);
  try {
    const items = starts.map((s) => ('type' in s ? parameterize(s) : { param: s.param, raw: Float64Array.from(s.raw) }));
    const jobOpts = (k: number): GpuJobOptions => ({ ...options, ...(options.perJob?.[k] ?? {}) });
    let best = await refiner.refineBatch(
      items.map((it, k) => ({ param: it.param, raw: it.raw, options: jobOpts(k) })), gs, options);
    const history = best.map((r) => [...r.history]);
    const restarts = options.restarts ?? 0;
    if (restarts > 0) {
      const rngs = items.map(() => makeRng(options.seed ?? 7));
      const gauss = (rng: () => number) => Math.sqrt(-2 * Math.log(rng() + 1e-300)) * Math.cos(2 * Math.PI * rng());
      const jitter = options.jitter ?? 0.05;
      for (let r = 0; r < restarts; r++) {
        const jobs: GpuJob[] = items.map((it, k) => {
          const o = jobOpts(k);
          const stepScale = stepScaleFor(it.param, o.lengthScale ?? 1);
          const x = Float64Array.from(best[k].raw);
          for (let i = 0; i < x.length; i++) {
            if (o.mask && !o.mask[i]) continue;
            x[i] += gauss(rngs[k]) * jitter * stepScale[i];
          }
          return { param: it.param, raw: x, options: o };
        });
        const run = await refiner.refineBatch(jobs, gs, options);
        best = best.map((b, k) => {
          history[k].push(...run[k].history);
          return run[k].loss < b.loss ? run[k] : b;
        });
      }
    }
    return items.map((it, k) => ({
      tree: decode(it.param, best[k].raw), param: it.param, raw: best[k].raw,
      loss: best[k].loss, distanceLoss: best[k].loss, history: history[k], iterations: best[k].iterations,
    }));
  } finally {
    if (own) gs.destroy();
  }
}
