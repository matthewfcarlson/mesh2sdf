/**
 * Pure (GPU-free) packing for the batched GPU refiner: instruction lists,
 * job table, per-parameter info / state, sample buffers and size classes.
 * Layouts mirror the structs in src/shaders/fit-eval.wgsl and fit-adam.wgsl.
 */

import { compileProgram, type CompiledProgram } from '../fit/program';
import type { LossAsymmetry } from '../fit/program';
import { children, nodeLayout, rawToNatural, type Parameterization } from '../fit/params';
import type { PointSet } from '../fit/program';
import { Op } from '../rpn/opcodes';
import type { SdfNode } from '../rpn/tree';
import { expandTieMask, type ParamTies } from '../fit/mirror-ties';

/** u32 words per instruction (2 x vec4u: op, p, frame, childFrame | out, a, b, scopeOp). */
export const INSTRUCTION_WORDS = 8;
/** 4-byte words per Job struct. */
export const JOB_WORDS = 32;
/** f32 words per PState (x, nat, m, v, best, step, pad, pad). */
export const PSTATE_WORDS = 8;
/** 4-byte words per JState (it, sinceBest, done, iterations, best, last, pad, pad). */
export const JSTATE_WORDS = 8;
/** Threads per workgroup in both shaders. */
export const GPU_WG = 64;
/** Stand-in for +Infinity in f32 uniforms/storage (clamp off, initial best). */
export const FLT_BIG = 3.0e38;
export const U32_MAX = 0xffffffff;

/** Word offsets inside the Job struct. */
export const JOB = {
  codeOff: 0, codeLen: 1, paramOff: 2, paramCount: 3,
  root: 4, slotCount: 5, frameCount: 6, partialOff: 7,
  wgCount: 8, spt: 9, sampleOff: 10, sampleCount: 11,
  outOff: 12, histOff: 13, iters: 14, patience: 15,
  neg: 16, pos: 17, clampV: 18, signMis: 19,
  invW: 20, lr0: 21, lrEnd: 22, b1: 23,
  b2: 24, eps: 25, tol: 26, outerMode: 27,
  outerOff: 28, outerSign: 29, outerK: 30, chainCount: 31,
} as const;

/**
 * Frozen-outer modes (see GpuJobOuter): the job's program is the free part
 * only and its value c is combined per sample with precomputed frozen data:
 * 0 none; 1 clamp: min(max(sign * c, lo), hi); 2 smooth union with a frozen
 * base: smin(base, c, k); 3 smooth subtract: smax(base, -c, k).
 */
export const OUTER_MODE = { none: 0, clamp: 1, smoothUnion: 2, smoothSubtract: 3 } as const;

export const KIND_CODE = { free: 0, log: 1, quat: 2, normal: 3 } as const;

/** Instruction list of a compiled program as u32 words (unused indices -> 0). */
export function packInstructions(prog: CompiledProgram): Uint32Array {
  const out = new Uint32Array(prog.code.length * INSTRUCTION_WORDS);
  const u = (v: number) => (v < 0 ? 0 : v);
  prog.code.forEach((I, k) => {
    out.set([I.op, u(I.p), u(I.frame), u(I.childFrame), u(I.out), u(I.a), u(I.b), I.scopeOp], k * INSTRUCTION_WORDS);
  });
  return out;
}

/** Largest parameter count per job whose mirror-tie partner index fits the info word (21 bits). */
export const TIE_MAX_PARAMS = 1 << 21;

/**
 * Per-parameter info word: bits 0-1 kind, 2-4 group size, 5-7 offset within
 * the group, bit 8 = trainable (mask), bit 9 = mirror-tied (mirror-ties.ts),
 * bit 10 = tie sign negative, bits 11-31 = tie partner (index in the job).
 * The tie offset is PState word 7.
 */
export function packParamInfo(param: Parameterization, mask?: ArrayLike<boolean>, ties?: ParamTies | null): Uint32Array {
  const out = new Uint32Array(param.size);
  const m0 = ties && mask ? expandTieMask(ties, mask) : mask;
  if (ties && param.size > TIE_MAX_PARAMS) throw new Error('packParamInfo: too many parameters for mirror ties');
  for (const s of param.specs) {
    for (let j = 0; j < s.size; j++) {
      const i = s.index + j;
      const m = !m0 || m0[i] ? 1 : 0;
      let w = KIND_CODE[s.kind] | (s.size << 2) | (j << 5) | (m << 8);
      if (ties && (ties.partner[i] !== i || ties.sign[i] !== 1)) w |= (1 << 9) | ((ties.sign[i] < 0 ? 1 : 0) << 10) | (ties.partner[i] << 11);
      out[i] = w >>> 0;
    }
  }
  return out;
}

export function unpackParamInfo(word: number): { kind: number; size: number; offset: number; mask: boolean; tied: boolean; tieNeg: boolean; partner: number } {
  return {
    kind: word & 3, size: (word >> 2) & 7, offset: (word >> 5) & 7, mask: ((word >> 8) & 1) === 1,
    tied: ((word >> 9) & 1) === 1, tieNeg: ((word >> 10) & 1) === 1, partner: word >>> 11,
  };
}

/** Initial PState block of one job: x, nat = rawToNatural(x), m = v = 0, best = x, step, tie offset. */
export function packParamState(param: Parameterization, raw: ArrayLike<number>, stepScale: ArrayLike<number>, ties?: ParamTies | null): Float32Array {
  const nat = rawToNatural(param, raw);
  const out = new Float32Array(param.size * PSTATE_WORDS);
  for (let i = 0; i < param.size; i++) {
    const o = i * PSTATE_WORDS;
    out[o] = raw[i];
    out[o + 1] = nat[i];
    out[o + 4] = raw[i];
    out[o + 5] = stepScale[i];
    if (ties) out[o + 7] = ties.offset[i];
  }
  return out;
}

/** Sample set as GPU arrays: vec4 (x, y, z, ref) per sample, weights, and 1 / sum(weights) (f64). */
export interface PackedSamples {
  posRef: Float32Array;
  weight: Float32Array;
  count: number;
  invW: number;
}

export function packSamples(s: PointSet & { ref: ArrayLike<number>; weight: ArrayLike<number> }): PackedSamples {
  const n = s.x.length;
  const posRef = new Float32Array(n * 4);
  const weight = new Float32Array(n);
  let wsum = 0;
  for (let i = 0; i < n; i++) {
    posRef[i * 4] = s.x[i]; posRef[i * 4 + 1] = s.y[i]; posRef[i * 4 + 2] = s.z[i]; posRef[i * 4 + 3] = s.ref[i];
    weight[i] = s.weight[i];
    wsum += s.weight[i];
  }
  return { posRef, weight, count: n, invW: wsum > 0 ? 1 / wsum : 0 };
}

const pow2 = (n: number, min: number) => {
  let v = min;
  while (v < n) v *= 2;
  return v;
};

/** Private/workgroup array sizes for a batch (power-of-two classes so pipelines are reused). */
export interface SizeClass {
  slots: number;
  frames: number;
  /** Per-thread gradient array (non-chain programs: the parameter count; chain jobs need CHAIN_LINK_PARAMS) */
  params: number;
  /** Chain links per job (workgroup bounding-sphere array; multiple of 32) */
  links: number;
  /** Parameters per job in the Adam pass (power of two; above ADAM_SMALL_MAX_PARAMS the group-per-thread kernel runs) */
  adamParams: number;
}

/** Largest per-job parameter count of fit-adam.wgsl (3 workgroup arrays of MAX_JP floats); fit-adam-large.wgsl above. */
export const ADAM_SMALL_MAX_PARAMS = 1024;

/**
 * Size class of a batch: non-chain programs size the private tape by the
 * whole program, chain jobs only by their largest link.
 */
export function sizeClassFor(progs: CompiledProgram[], chains: (ChainLayout | null)[] = []): SizeClass {
  let s = 1, f = 1, p = 1, l = 1, ap = 1;
  progs.forEach((pr, k) => {
    ap = Math.max(ap, pr.param.size);
    const ch = chains[k];
    if (ch) {
      s = Math.max(s, ch.maxSlots);
      f = Math.max(f, ch.maxFrames);
      p = Math.max(p, CHAIN_LINK_PARAMS);
      l = Math.max(l, ch.links.length);
      return;
    }
    s = Math.max(s, pr.slotCount);
    f = Math.max(f, pr.frameCount);
    p = Math.max(p, pr.param.size);
  });
  return { slots: pow2(s, 8), frames: pow2(f, 4), params: pow2(p, 8), links: pow2(l, 32), adamParams: pow2(ap, 8) };
}

/** Substitute the size-class constants into the shader sources. */
export function specializeEvalShader(src: string, c: SizeClass): string {
  return src
    .replace(/const MAX_SLOTS: u32 = \d+u;/, `const MAX_SLOTS: u32 = ${c.slots}u;`)
    .replace(/const MAX_FRAMES: u32 = \d+u;/, `const MAX_FRAMES: u32 = ${c.frames}u;`)
    .replace(/const MAX_P: u32 = \d+u;/, `const MAX_P: u32 = ${c.params}u;`)
    .replace(/const MAX_LINKS: u32 = \d+u;/, `const MAX_LINKS: u32 = ${c.links}u;`);
}

/** fit-adam.wgsl: MAX_JP = the class's parameter count (fit-adam-large.wgsl has no size constant). */
export function specializeAdamShader(src: string, c: SizeClass): string {
  return src.replace(/const MAX_JP: u32 = \d+u;/, `const MAX_JP: u32 = ${c.adamParams}u;`);
}

/** Longest chain the GPU chain mode takes (workgroup bounding-sphere array, 4 KB). */
export const CHAIN_MAX_LINKS = 256;
/** Private gradient entries per link in chain mode (link parameters + the op's k must fit, see LRS in fit-eval.wgsl). */
export const CHAIN_LINK_PARAMS = 16;
/** Default: programs with at least this many chain links use chain mode (above SCALE_AUTO_BUDGET, so budgets <= 24 keep the interpreter path exactly; parity in tests/gpu/fit-chain.gpu.test.ts). */
export const CHAIN_MIN_LINKS = 25;

export interface ChainLinkLayout {
  /** The link's own program (local slots / frames / parameter indices from 0) */
  prog: CompiledProgram;
  /** First raw parameter of the link in the job's vector, and the count */
  pStart: number;
  pCount: number;
  /** Opcode joining the link to the chain so far (0 for the first link) */
  op: number;
  /** Raw index of the op's blend width k (smooth ops), else -1 */
  kIndex: number;
}

export interface ChainLayout {
  links: ChainLinkLayout[];
  maxSlots: number;
  maxFrames: number;
}

const BINARY_OPS: Record<string, number> = {
  union: Op.UNION, intersect: Op.INTERSECT, subtract: Op.SUBTRACT, smoothUnion: Op.SMOOTH_UNION, smoothSubtract: Op.SMOOTH_SUBTRACT,
};

/** Raw parameters of a subtree (pre-order layout, see params.ts). */
function subtreeSize(n: SdfNode): number {
  let s = nodeLayout(n).reduce((a, e) => a + e.size, 0);
  for (const c of children(n)) s += subtreeSize(c);
  return s;
}

/**
 * Left-deep chain layout of a parameterization for the GPU chain mode, or
 * null if the tree is not a left-deep chain of single links (every right
 * child free of binary ops) or a link has more than CHAIN_LINK_PARAMS - 1
 * parameters.
 */
export function chainLayout(param: Parameterization): ChainLayout | null {
  const spine: SdfNode[] = [];
  let n = param.template;
  while (n.type in BINARY_OPS) {
    const b = (n as { b: SdfNode }).b;
    if (b.type in BINARY_OPS) return null;
    spine.push(n);
    n = (n as { a: SdfNode }).a;
  }
  // pre-order: the spine's own parameters (smooth k) top-down, then link 0, then the right children bottom-up
  let off = 0;
  const kOf = new Map<SdfNode, number>();
  for (const op of spine) {
    const own = nodeLayout(op).reduce((a, e) => a + e.size, 0);
    kOf.set(op, own ? off : -1);
    off += own;
  }
  const nodes: { node: SdfNode; op: number; kIndex: number }[] = [{ node: n, op: 0, kIndex: -1 }];
  for (let i = spine.length - 1; i >= 0; i--) {
    const op = spine[i] as { type: string; b: SdfNode };
    nodes.push({ node: op.b, op: BINARY_OPS[op.type], kIndex: kOf.get(spine[i])! });
  }
  const links: ChainLinkLayout[] = [];
  let maxSlots = 1, maxFrames = 1;
  for (const { node, op, kIndex } of nodes) {
    const pCount = subtreeSize(node);
    if (pCount + 1 > CHAIN_LINK_PARAMS) return null;
    const prog = compileProgram({ template: node, size: pCount, specs: [] });
    maxSlots = Math.max(maxSlots, prog.slotCount);
    maxFrames = Math.max(maxFrames, prog.frameCount);
    links.push({ prog, pStart: off, pCount, op, kIndex });
    off += pCount;
  }
  if (off !== param.size) throw new Error(`chainLayout: parameter count ${off} != ${param.size}`);
  return { links, maxSlots, maxFrames };
}

/**
 * Chain-mode code of one job: the link table (2 vec4u per link, see
 * fit-eval.wgsl) followed by each link's instructions. `base` is the job's
 * first instruction index in the batch code buffer (link code offsets are
 * absolute).
 */
export function packChainProgram(ch: ChainLayout, base: number): Uint32Array {
  const n = ch.links.length;
  const codeLen = ch.links.reduce((s, l) => s + l.prog.code.length, 0);
  const out = new Uint32Array((n + codeLen) * INSTRUCTION_WORDS);
  let at = base + n;
  ch.links.forEach((l, j) => {
    const flags = l.op | (l.prog.slotCount << 8) | (l.prog.frameCount << 16);
    out.set([at, l.prog.code.length, l.prog.root, l.pStart, l.pCount, flags, l.kIndex < 0 ? U32_MAX : l.kIndex, 0], j * INSTRUCTION_WORDS);
    out.set(packInstructions(l.prog), (at - base) * INSTRUCTION_WORDS);
    at += l.prog.code.length;
  });
  return out;
}

/** Samples per thread so that the batch launches about `targetThreads` threads (power of two, 1..64). */
export function samplesPerThread(sampleCount: number, jobCount: number, targetThreads = 65536): number {
  const want = Math.ceil((sampleCount * jobCount) / targetThreads);
  return Math.min(64, pow2(Math.max(1, want), 1));
}

/** Per-job optimisation and loss settings (natural units, defaults as in adam()/refine()). */
export interface JobSettings {
  iterations: number;
  lr: number;
  lrFinalFraction: number;
  beta1: number;
  beta2: number;
  eps: number;
  patience: number;
  tolerance: number;
  asymmetry?: LossAsymmetry;
}

export interface JobLayout {
  codeOff: number;
  codeLen: number;
  paramOff: number;
  paramCount: number;
  root: number;
  slotCount: number;
  frameCount: number;
  partialOff: number;
  wgCount: number;
  spt: number;
  sampleOff: number;
  sampleCount: number;
  outOff: number;
  histOff: number;
  invW: number;
  /** Frozen-outer mode (OUTER_MODE), offset (vec2 units) into the outer buffer, sign and smooth k */
  outerMode?: number;
  outerOff?: number;
  outerSign?: number;
  outerK?: number;
  /** Chain mode: number of links (code starts with the link table), 0 = interpreter mode */
  chainCount?: number;
}

/** One Job struct. */
export function packJob(l: JobLayout, s: JobSettings, out = new ArrayBuffer(JOB_WORDS * 4), byteOffset = 0): ArrayBuffer {
  const u = new Uint32Array(out, byteOffset, JOB_WORDS);
  const f = new Float32Array(out, byteOffset, JOB_WORDS);
  u[JOB.codeOff] = l.codeOff; u[JOB.codeLen] = l.codeLen; u[JOB.paramOff] = l.paramOff; u[JOB.paramCount] = l.paramCount;
  u[JOB.root] = l.root; u[JOB.slotCount] = l.slotCount; u[JOB.frameCount] = l.frameCount; u[JOB.partialOff] = l.partialOff;
  u[JOB.wgCount] = l.wgCount; u[JOB.spt] = l.spt; u[JOB.sampleOff] = l.sampleOff; u[JOB.sampleCount] = l.sampleCount;
  u[JOB.outOff] = l.outOff; u[JOB.histOff] = l.histOff; u[JOB.iters] = s.iterations;
  u[JOB.patience] = Number.isFinite(s.patience) ? Math.max(0, Math.min(U32_MAX - 1, Math.floor(s.patience))) : U32_MAX;
  const a = s.asymmetry;
  const clamp = a?.clamp ?? Infinity;
  f[JOB.neg] = a?.negative ?? 1; f[JOB.pos] = a?.positive ?? 1;
  f[JOB.clampV] = Number.isFinite(clamp) ? clamp : FLT_BIG;
  f[JOB.signMis] = a?.signMismatch ?? 1;
  f[JOB.invW] = l.invW;
  f[JOB.lr0] = s.lr; f[JOB.lrEnd] = s.lr * s.lrFinalFraction;
  f[JOB.b1] = s.beta1; f[JOB.b2] = s.beta2; f[JOB.eps] = s.eps; f[JOB.tol] = s.tolerance;
  u[JOB.outerMode] = l.outerMode ?? 0; u[JOB.outerOff] = l.outerOff ?? 0;
  f[JOB.outerSign] = l.outerSign ?? 1; f[JOB.outerK] = l.outerK ?? 1;
  u[JOB.chainCount] = l.chainCount ?? 0;
  return out;
}

/** Initial JState of a job (best = +big). */
export function packJobState(out = new ArrayBuffer(JSTATE_WORDS * 4), byteOffset = 0): ArrayBuffer {
  new Uint32Array(out, byteOffset, JSTATE_WORDS).fill(0);
  new Float32Array(out, byteOffset, JSTATE_WORDS)[4] = FLT_BIG;
  return out;
}

export interface DecodedJobState {
  it: number;
  sinceBest: number;
  done: boolean;
  iterations: number;
  best: number;
  last: number;
}

export function unpackJobState(buf: ArrayBuffer, job: number): DecodedJobState {
  const u = new Uint32Array(buf, job * JSTATE_WORDS * 4, JSTATE_WORDS);
  const f = new Float32Array(buf, job * JSTATE_WORDS * 4, JSTATE_WORDS);
  return { it: u[0], sinceBest: u[1], done: u[2] !== 0, iterations: u[3], best: f[4], last: f[5] };
}
