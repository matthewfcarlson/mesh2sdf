/**
 * Simulated annealing / hill climbing over the discrete structure of a
 * left-deep CSG chain, run after the greedy result (fitMesh `anneal`).
 *
 * State: links (op UNION / SUBTRACT, hard or smooth with blend width k, and
 * a primitive node). Energy (MDL-style):
 *
 *   E = weighted loss / voxel^2 + lambda * primitive count
 *
 * Every iteration each of K chains (temperatures T0 * ratio^c, geometric
 * cooling, reheats when the best-ever energy stalls) proposes M neighbours by
 * a random move: add a residual-peak proposal (also as a mirrored pair),
 * delete, merge two nearby primitives, swap an op (union <-> subtract, hard
 * <-> smooth), change a primitive's kind, reorder two links, jitter one
 * primitive, or split a primitive into a mirrored pair. New / changed
 * primitives are pre-fitted with the rest frozen (masked refine), then every
 * neighbour gets a short all-parameter refine: two job batches per
 * iteration for all K * M neighbours (one GPU dispatch each). Each chain
 * takes its best neighbour with Metropolis acceptance exp(-dE / T); chains
 * swap states (replica exchange). The best-ever state is polished and
 * returned. Deterministic for a seed (and iteration budget).
 */

import { encodeRPN } from '../rpn/encode';
import {
  box, capsule, cylinder, ellipsoid, rotate, roundBox, roundCone, roundCylinder, smoothSubtract, smoothUnion, sphere, subtract, torus, translate, union, type SdfNode,
} from '../rpn/tree';
import { decode, nodeLayout, parameterize, children } from './params';
import { refine, stepScaleFor, type RefineResult } from './optimize';
import { proposeFromPeaks, type PeakOptions } from './proposals';
import { PEAK_KINDS } from './kinds';
import { mirrorNode, offsetFromPlane, type MirrorPlane } from './symmetry';
import { makeRng, voxelSizeOf, type ReferenceField, type SampleSet } from './samples';
import { runJobs, type FitGen, type FitJob, type JobOptions } from './jobs';

export type AnnealMove = 'add' | 'delete' | 'merge' | 'swapOp' | 'kind' | 'reorder' | 'jitter' | 'split';
export const ALL_MOVES: AnnealMove[] = ['add', 'delete', 'merge', 'swapOp', 'kind', 'reorder', 'jitter', 'split'];

export interface AnnealOptions {
  /** Outer iterations; default 30 */
  iterations?: number;
  /** Stop after this much wall time (ms, checked between batches); default none */
  timeBudgetMs?: number;
  /** Parallel chains (replica exchange); default 4 */
  chains?: number;
  /** Neighbours proposed per chain per iteration; default 6 */
  proposals?: number;
  /** Adam iterations of each neighbour's all-parameter refine; default 40 */
  refineIterations?: number;
  /** Learning rate of the neighbour refines as a fraction of the fit's lr (converged parameters need small steps); default 0.25 */
  refineLr?: number;
  /** Adam iterations of the masked pre-fit of new primitives; default 30 */
  prefitIterations?: number;
  /** MDL weight per primitive, in voxel^2 (loss units); default 2e-4 */
  lambda?: number;
  /** Temperature of the coldest chain as a fraction of the start energy; default 0.01 */
  t0?: number;
  /** Temperature ratio between neighbouring chains; default 3 */
  ratio?: number;
  /** Geometric cooling factor per iteration; default 0.93 */
  cooling?: number;
  /** Reheat (temperature back to t0) after this many iterations without a best-ever gain; default 6 */
  reheatAfter?: number;
  /** Replica-exchange swap attempts every this many iterations; default 2 */
  swapEvery?: number;
  /** RNG seed; default 1 */
  seed?: number;
  /** Moves to use; default all */
  moves?: AnnealMove[];
  /** Iterations of the final all-parameter polish of the best state; default 150 */
  polishIterations?: number;
}

export interface Link {
  op: 'union' | 'subtract';
  /** Smooth blend width (0: hard op) */
  k: number;
  node: SdfNode;
}

export interface AnnealProgress {
  iteration: number;
  /** Energy of each chain's current state, coldest first */
  energies: number[];
  bestEnergy: number;
  bestPrimitives: number;
  /** Temperature of the coldest chain */
  temperature: number;
  accepted: number;
  proposed: number;
  /** Per move: neighbours proposed, taken by a chain, and taken while lowering the best-ever energy */
  moves: Partial<Record<AnnealMove, { proposed: number; accepted: number; improved: number }>>;
}

export interface AnnealContext {
  field: ReferenceField;
  samples: SampleSet;
  kinds: string[];
  mirror: MirrorPlane | null;
  maxPrimitives: number;
  allowSubtract: boolean;
  lr: number;
  extent: number;
  /** Values of a tree on every voxel (for the residual-peak proposals) */
  evaluateOnGrid: (tree: SdfNode) => Float64Array;
  /** Residual-peak proposals from evaluateOnGrid's values (default proposeFromPeaks on `field`) */
  proposePeaks?: (model: Float64Array, op: 'union' | 'subtract', o: PeakOptions) => { op: 'union' | 'subtract'; kind: string; node: SdfNode }[];
  onProgress?: (p: AnnealProgress) => void;
  /** Wall clock (ms) */
  now?: () => number;
}

export interface AnnealResult {
  res: RefineResult;
  energy: number;
  /** Energy of the start state */
  startEnergy: number;
  iterations: number;
  accepted: number;
  proposed: number;
  /** True if the best state differs from the start */
  changed: boolean;
  moves: AnnealProgress['moves'];
}

const BINARY = new Set(['union', 'subtract', 'smoothUnion', 'smoothSubtract', 'intersect']);

/** Links of a left-deep UNION / SUBTRACT / SMOOTH_* chain, or null. */
export function treeToLinks(tree: SdfNode): Link[] | null {
  const out: Link[] = [];
  let n = tree;
  while (n.type === 'union' || n.type === 'subtract' || n.type === 'smoothUnion' || n.type === 'smoothSubtract') {
    if (BINARY.has(n.b.type)) return null;
    const op = n.type === 'union' || n.type === 'smoothUnion' ? 'union' : 'subtract';
    out.push({ op, k: n.type === 'smoothUnion' || n.type === 'smoothSubtract' ? n.k : 0, node: n.b });
    n = n.a;
  }
  if (BINARY.has(n.type)) return null;
  out.push({ op: 'union', k: 0, node: n });
  return out.reverse();
}

export function linksToTree(links: Link[]): SdfNode {
  let t = links[0].node;
  for (let i = 1; i < links.length; i++) {
    const l = links[i];
    t = l.op === 'union'
      ? (l.k > 0 ? smoothUnion(t, l.node, l.k) : union(t, l.node))
      : (l.k > 0 ? smoothSubtract(t, l.node, l.k) : subtract(t, l.node));
  }
  return t;
}

const paramCount = (n: SdfNode): number =>
  nodeLayout(n).reduce((s, e) => s + e.size, 0) + children(n).reduce((s, c) => s + paramCount(c), 0);

/**
 * Raw-parameter index range [start, end) of each link's node in
 * parameterize(linksToTree(links)): pre-order puts every op's k first
 * (outermost first), then the links' nodes in chain order.
 */
export function linkParamRanges(links: Link[]): [number, number][] {
  let off = links.slice(1).filter((l) => l.k > 0).length;
  return links.map((l) => {
    const s = off;
    off += paramCount(l.node);
    return [s, off];
  });
}

/** A chain is valid if it is non-empty, within the budget, encodable, and does not start by subtracting. */
export function validLinks(links: Link[], maxPrimitives: number): boolean {
  if (!links.length || links.length > maxPrimitives) return false;
  try {
    const enc = encodeRPN(linksToTree(links));
    return enc.maxValueDepth <= 16 && enc.maxXformDepth <= 16;
  } catch {
    return false;
  }
}

type Rng = () => number;
const pick = <T>(rng: Rng, a: T[]): T => a[Math.floor(rng() * a.length) % a.length];
const gauss = (rng: Rng) => Math.sqrt(-2 * Math.log(rng() + 1e-300)) * Math.cos(2 * Math.PI * rng());

/** translate(rotate(prim)) parts of a node, or null. */
function splitTR(n: SdfNode): { t: [number, number, number]; q: [number, number, number, number]; prim: SdfNode } | null {
  if (n.type !== 'translate' || n.child.type !== 'rotate') return null;
  return { t: n.t, q: n.child.q, prim: n.child.child };
}

/** Rough size (radius) of a primitive. */
function primSize(p: SdfNode): number {
  switch (p.type) {
    case 'sphere': return p.r;
    case 'box': return (p.h[0] + p.h[1] + p.h[2]) / 3;
    case 'cylinder': return (p.r + p.halfHeight) / 2;
    case 'torus': return p.major + p.minor;
    case 'roundBox': return (p.h[0] + p.h[1] + p.h[2]) / 3 + p.r;
    case 'capsule': return (p.r + p.halfHeight + p.r) / 2;
    case 'ellipsoid': return (p.r[0] + p.r[1] + p.r[2]) / 3;
    case 'roundCone': return (p.r1 + p.r2 + 2 * p.halfHeight) / 3;
    case 'roundCylinder': return (p.r + p.halfHeight) / 2 + p.rr;
    default: return 0;
  }
}

function primOfKind(kind: string, s: number, like?: SdfNode): SdfNode {
  switch (kind) {
    case 'sphere': return sphere(s);
    case 'box': return like?.type === 'cylinder' ? box(like.r, like.halfHeight, like.r) : box(s, s, s);
    case 'cylinder': return like?.type === 'box' ? cylinder((like.h[0] + like.h[2]) / 2, like.h[1]) : cylinder(s, s);
    case 'roundBox': return like?.type === 'box' ? roundBox(0.75 * like.h[0], 0.75 * like.h[1], 0.75 * like.h[2], 0.25 * Math.min(...like.h)) : roundBox(0.75 * s, 0.75 * s, 0.75 * s, 0.25 * s);
    case 'capsule': return like?.type === 'cylinder' ? capsule(like.r, Math.max(like.halfHeight - like.r, 0.25 * like.r)) : capsule(0.5 * s, 0.5 * s);
    case 'ellipsoid': return like?.type === 'box' ? ellipsoid(...like.h) : ellipsoid(s, s, s);
    case 'roundCone': return like?.type === 'cylinder' ? roundCone(like.r, 0.6 * like.r, Math.max(like.halfHeight - like.r, 0.25 * like.r)) : roundCone(0.5 * s, 0.3 * s, 0.5 * s);
    case 'roundCylinder': return like?.type === 'cylinder'
      ? roundCylinder(0.75 * like.r, Math.max(like.halfHeight - 0.25 * like.r, 0.1 * like.r), 0.25 * like.r) : roundCylinder(0.75 * s, 0.2 * s, 0.25 * s);
    default: return torus(0.7 * s, 0.3 * s);
  }
}

/** Translation of a node (null if it has none). */
const posOf = (n: SdfNode): [number, number, number] | null => (n.type === 'translate' ? n.t : null);

export interface Neighbour {
  move: AnnealMove;
  links: Link[];
  /** Links whose primitive is new or changed: pre-fitted with the rest frozen */
  prefit: number[];
}

export interface MoveContext {
  field: ReferenceField;
  kinds: string[];
  mirror: MirrorPlane | null;
  maxPrimitives: number;
  allowSubtract: boolean;
  extent: number;
  /** Residual-peak proposals of the current state (computed once per state, lazily) */
  peaks: () => { op: 'union' | 'subtract'; kind: string; node: SdfNode }[];
}

/**
 * One random neighbour of `links` by `move` (null if the move does not
 * apply). The result always satisfies validLinks.
 */
export function proposeMove(links: Link[], move: AnnealMove, ctx: MoveContext, rng: Rng): Neighbour | null {
  const n = links.length, vs = voxelSizeOf(ctx.field);
  const cp = () => links.map((l) => ({ ...l }));
  const kDefault = (() => {
    const ks = links.filter((l) => l.k > 0).map((l) => l.k).sort((a, b) => a - b);
    return ks.length ? ks[Math.floor(ks.length / 2)] : 0;
  })();
  let out: Neighbour | null = null;
  switch (move) {
    case 'add': {
      const props = ctx.peaks().filter((p) => ctx.allowSubtract || p.op === 'union');
      if (!props.length) return null;
      const p = pick(rng, props);
      const L = cp();
      // at the full budget, make room: drop a random link (not the first)
      if (n >= ctx.maxPrimitives) {
        if (n < 2) return null;
        L.splice(1 + Math.floor(rng() * (n - 1)), 1);
      }
      const m = L.length;
      const pairOk = !!ctx.mirror && m + 2 <= ctx.maxPrimitives && Math.abs(offsetFromPlane(p.node, ctx.mirror)) > vs
        && Number.isFinite(offsetFromPlane(p.node, ctx.mirror));
      const nodes = pairOk && rng() < 0.5 ? [p.node, mirrorNode(p.node, ctx.mirror!)] : [p.node];
      // at the end, or (UNION) before the first SUBTRACT so cavities stay cut
      const firstSub = L.findIndex((l, i) => i > 0 && l.op === 'subtract');
      const at = p.op === 'union' && firstSub > 0 && rng() < 0.5 ? firstSub : m;
      L.splice(at, 0, ...nodes.map((node) => ({ op: p.op, k: kDefault, node })));
      out = { move, links: L, prefit: nodes.map((_, i) => at + i) };
      break;
    }
    case 'delete': {
      if (n < 2) return null;
      const i = Math.floor(rng() * n);
      if (i === 0 && links[1].op !== 'union') return null;
      const L = cp();
      L.splice(i, 1);
      if (i === 0) L[0] = { ...L[0], k: 0 };
      out = { move, links: L, prefit: [] };
      break;
    }
    case 'merge': {
      if (n < 2) return null;
      const i = Math.floor(rng() * n);
      const pi = posOf(links[i].node), tri = splitTR(links[i].node);
      if (!pi || !tri) return null;
      // nearest other link with the same op
      let j = -1, dj = Infinity;
      links.forEach((l, k) => {
        const pk = posOf(l.node);
        if (k === i || !pk || l.op !== links[i].op) return;
        const d = Math.hypot(pk[0] - pi[0], pk[1] - pi[1], pk[2] - pi[2]);
        if (d < dj) { dj = d; j = k; }
      });
      if (j < 0) return null;
      const pj = posOf(links[j].node)!;
      const mid: [number, number, number] = [(pi[0] + pj[0]) / 2, (pi[1] + pj[1]) / 2, (pi[2] + pj[2]) / 2];
      const grow = (p: SdfNode): SdfNode => {
        const g = dj / 2;
        switch (p.type) {
          case 'sphere': return sphere(p.r + g);
          case 'box': return box(p.h[0] + g, p.h[1] + g, p.h[2] + g);
          case 'cylinder': return cylinder(p.r + g / 2, p.halfHeight + g);
          case 'torus': return torus(p.major + g / 2, p.minor);
          case 'roundBox': return roundBox(p.h[0] + g, p.h[1] + g, p.h[2] + g, p.r);
          case 'capsule': return capsule(p.r + g / 2, p.halfHeight + g);
          case 'ellipsoid': return ellipsoid(p.r[0] + g, p.r[1] + g, p.r[2] + g);
          case 'roundCone': return roundCone(p.r1 + g / 2, p.r2 + g / 2, p.halfHeight + g);
          case 'roundCylinder': return roundCylinder(p.r + g / 2, p.halfHeight + g, p.rr);
          default: return p;
        }
      };
      const merged = translate(rotate(grow(tri.prim), ...tri.q), ...mid);
      if (j === 0 && links[1].op !== 'union') return null;
      const L = cp();
      L[i] = { ...L[i], node: merged };
      L.splice(j, 1);
      L[0] = { ...L[0], k: 0 };
      out = { move, links: L, prefit: [j < i ? i - 1 : i] };
      break;
    }
    case 'swapOp': {
      if (n < 2) return null;
      const i = 1 + Math.floor(rng() * (n - 1));
      const L = cp();
      const l = L[i];
      if (rng() < 0.5 && ctx.allowSubtract) L[i] = { ...l, op: l.op === 'union' ? 'subtract' : 'union' };
      else L[i] = { ...l, k: l.k > 0 ? 0 : kDefault > 0 ? kDefault : vs };
      out = { move, links: L, prefit: [] };
      break;
    }
    case 'kind': {
      const i = Math.floor(rng() * n);
      const tr = splitTR(links[i].node);
      if (!tr) return null;
      const others = ctx.kinds.filter((k) => k !== 'plane' && k !== tr.prim.type);
      if (!others.length) return null;
      const prim = primOfKind(pick(rng, others), Math.max(primSize(tr.prim), 0.5 * vs), tr.prim);
      const L = cp();
      L[i] = { ...L[i], node: translate(rotate(prim, ...tr.q), ...tr.t) };
      out = { move, links: L, prefit: [i] };
      break;
    }
    case 'reorder': {
      if (n < 3) return null;
      const i = Math.floor(rng() * n);
      const j = Math.floor(rng() * n);
      if (i === j) return null;
      const [a, b] = i < j ? [i, j] : [j, i];
      if (links[a].op === links[b].op && links[a].k === links[b].k && !links.slice(a, b + 1).some((l) => l.op === 'subtract')) return null;
      if (a === 0 && links[b].op !== 'union') return null;
      const L = cp();
      [L[a], L[b]] = [L[b], L[a]];
      if (a === 0) {
        // the first link's op is unused; the old first becomes a hard/smooth UNION at b
        L[b] = { ...L[b], op: 'union', k: L[0].k };
        L[0] = { ...L[0], k: 0 };
      }
      out = { move, links: L, prefit: [] };
      break;
    }
    case 'jitter': {
      const i = Math.floor(rng() * n);
      const { param, raw } = parameterize(links[i].node);
      const step = stepScaleFor(param, ctx.extent);
      const x = Float64Array.from(raw);
      for (let k = 0; k < x.length; k++) x[k] += gauss(rng) * 0.03 * step[k];
      const L = cp();
      L[i] = { ...L[i], node: decode(param, x) };
      out = { move, links: L, prefit: [] };
      break;
    }
    case 'split': {
      if (!ctx.mirror || n >= ctx.maxPrimitives) return null;
      const m = ctx.mirror;
      const i = Math.floor(rng() * n);
      const node = links[i].node;
      const off = offsetFromPlane(node, m);
      if (!Number.isFinite(off)) return null;
      const L = cp();
      if (Math.abs(off) > vs) {
        // add the missing mirror partner (if none is already there)
        const mn = mirrorNode(node, m), mp = posOf(mn)!;
        if (links.some((l) => { const p = posOf(l.node); return p && Math.hypot(p[0] - mp[0], p[1] - mp[1], p[2] - mp[2]) < vs; })) return null;
        L.splice(i + 1, 0, { ...links[i], node: mn });
        out = { move, links: L, prefit: [i, i + 1] };
      } else {
        // an on-plane primitive -> two smaller mirrored copies on either side
        const tr = splitTR(node);
        if (!tr) return null;
        const s = Math.max(primSize(tr.prim), vs);
        const t = [...tr.t] as [number, number, number];
        t[m.axis] = m.center + s / 2;
        const shrink = (p: SdfNode): SdfNode => p.type === 'sphere' ? sphere(p.r * 0.7) : p.type === 'box' ? box(p.h[0] * 0.7, p.h[1] * 0.7, p.h[2] * 0.7)
          : p.type === 'cylinder' ? cylinder(p.r * 0.7, p.halfHeight * 0.7) : p.type === 'torus' ? torus(p.major * 0.7, p.minor * 0.7)
            : p.type === 'roundBox' ? roundBox(p.h[0] * 0.7, p.h[1] * 0.7, p.h[2] * 0.7, p.r * 0.7)
              : p.type === 'capsule' ? capsule(p.r * 0.7, p.halfHeight * 0.7) : p.type === 'ellipsoid' ? ellipsoid(p.r[0] * 0.7, p.r[1] * 0.7, p.r[2] * 0.7)
                : p.type === 'roundCone' ? roundCone(p.r1 * 0.7, p.r2 * 0.7, p.halfHeight * 0.7)
                  : p.type === 'roundCylinder' ? roundCylinder(p.r * 0.7, p.halfHeight * 0.7, p.rr * 0.7) : p;
        const half = translate(rotate(shrink(tr.prim), ...tr.q), ...t);
        L.splice(i, 1, { ...links[i], node: half }, { op: i === 0 ? 'union' : links[i].op, k: i === 0 ? kDefault : links[i].k, node: mirrorNode(half, m) });
        out = { move, links: L, prefit: [i, i + 1] };
      }
      break;
    }
  }
  return out && validLinks(out.links, ctx.maxPrimitives) ? out : null;
}

interface ChainState {
  links: Link[];
  res: RefineResult;
  energy: number;
  peaks?: { op: 'union' | 'subtract'; kind: string; node: SdfNode }[];
}

/** Anneal a fitted tree (see the file comment). Returns the start unchanged if it is not a left-deep chain. */
export function* annealStructure(start: RefineResult, ctx: AnnealContext, opts: AnnealOptions = {}): FitGen<AnnealResult> {
  const vs = voxelSizeOf(ctx.field);
  const now = ctx.now ?? (() => (typeof performance !== 'undefined' ? performance.now() : Date.now()));
  const t0Clock = now();
  const lambda = opts.lambda ?? 2e-4;
  const energyOf = (loss: number, prims: number) => loss / (vs * vs) + lambda * prims;
  const links0 = treeToLinks(start.tree);
  const startEnergy = energyOf(start.distanceLoss, links0?.length ?? 0);
  if (!links0) return { res: start, energy: startEnergy, startEnergy, iterations: 0, accepted: 0, proposed: 0, changed: false, moves: {} };
  const rng = makeRng(opts.seed ?? 1);
  const K = Math.max(1, opts.chains ?? 4), M = Math.max(1, opts.proposals ?? 6);
  const iters = opts.iterations ?? 30;
  const moves = opts.moves ?? ALL_MOVES;
  const T0 = (opts.t0 ?? 0.01) * startEnergy;
  const ratio = opts.ratio ?? 3, cooling = opts.cooling ?? 0.93;
  const reheatAfter = opts.reheatAfter ?? 6, swapEvery = opts.swapEvery ?? 2;
  const refineIters = opts.refineIterations ?? 40, prefitIters = opts.prefitIterations ?? 30;
  const kinds = ctx.kinds.filter((k) => k !== 'plane');
  const peakKinds = kinds.filter((k) => (PEAK_KINDS as string[]).includes(k));
  const half = ctx.mirror ? { axis: ctx.mirror.axis, center: ctx.mirror.center } : undefined;

  const chains: ChainState[] = Array.from({ length: K }, () => ({ links: links0, res: start, energy: startEnergy }));
  let best: ChainState = chains[0];
  let sinceBest = 0, scale = 1, accepted = 0, proposed = 0, it = 0;
  const stats: AnnealProgress['moves'] = {};
  const stat = (m: AnnealMove) => (stats[m] ??= { proposed: 0, accepted: 0, improved: 0 });
  const peaksOf = (s: ChainState) => {
    if (!s.peaks) {
      const model = ctx.evaluateOnGrid(s.res.tree);
      const ops: ('union' | 'subtract')[] = ctx.allowSubtract ? ['union', 'subtract'] : ['union'];
      const peaks = ctx.proposePeaks ?? ((m: Float64Array, op: 'union' | 'subtract', o: PeakOptions) => proposeFromPeaks(ctx.field, m, op, o));
      s.peaks = ops.flatMap((op) => peaks(model, op, { kinds: peakKinds, halfSpace: half }));
    }
    return s.peaks;
  };
  const job = (links: Link[], iterations: number, mask?: boolean[], lrScale = 1, patience = 15): FitJob => {
    const tree = linksToTree(links);
    const o: JobOptions = { iterations, lr: ctx.lr * lrScale, lengthScale: ctx.extent, patience, tolerance: 1e-4, mask };
    return {
      kind: 'full', tree, samples: ctx.samples, opts: o,
      cpu: () => {
        // CPU fallback (same semantics as the GPU job)
        const r = refineCpu(tree, ctx.samples, o);
        return { loss: r.loss, nodes: [r.tree], res: r };
      },
    };
  };

  for (; it < iters; it++) {
    if (opts.timeBudgetMs !== undefined && now() - t0Clock > opts.timeBudgetMs) break;
    const temps = chains.map((_, c) => T0 * scale * ratio ** c);
    // propose M neighbours per chain
    const neigh: { c: number; nb: Neighbour }[] = [];
    chains.forEach((s, c) => {
      const mctx: MoveContext = {
        field: ctx.field, kinds, mirror: ctx.mirror, maxPrimitives: ctx.maxPrimitives,
        allowSubtract: ctx.allowSubtract, extent: ctx.extent, peaks: () => peaksOf(s),
      };
      for (let m = 0, tries = 0; m < M && tries < 8 * M; tries++) {
        const nb = proposeMove(s.links, pick(rng, moves), mctx, rng);
        if (nb) { neigh.push({ c, nb }); m++; }
      }
    });
    if (!neigh.length) break;
    proposed += neigh.length;
    for (const x of neigh) stat(x.nb.move).proposed++;
    // pre-fit new / changed primitives with the rest frozen
    const pre = neigh.map((x, i) => ({ x, i })).filter(({ x }) => x.nb.prefit.length);
    const preRes = yield* runJobs(pre.map(({ x }) => {
      const ranges = linkParamRanges(x.nb.links);
      const size = ranges.length ? ranges[ranges.length - 1][1] : 0;
      const mask = new Array<boolean>(size).fill(false);
      for (const li of x.nb.prefit) for (let k = ranges[li][0]; k < ranges[li][1]; k++) mask[k] = true;
      return job(x.nb.links, prefitIters, mask);
    }));
    pre.forEach(({ x }, j) => {
      const t = preRes[j].res!.tree;
      const l2 = treeToLinks(t);
      if (l2 && l2.length === x.nb.links.length) x.nb.links = l2;
    });
    // short all-parameter refine of every neighbour
    const full = yield* runJobs(neigh.map(({ nb }) => job(nb.links, refineIters, undefined, opts.refineLr ?? 0.25)));
    // per chain: best neighbour, Metropolis
    for (let c = 0; c < K; c++) {
      let bi = -1, be = Infinity;
      neigh.forEach((x, i) => {
        if (x.c !== c) return;
        const r = full[i].res!;
        const e = energyOf(r.distanceLoss, x.nb.links.length);
        if (e < be) { be = e; bi = i; }
      });
      if (bi < 0) continue;
      const cur = chains[c];
      const dE = be - cur.energy;
      if (dE < 0 || rng() < Math.exp(-dE / Math.max(temps[c], 1e-30))) {
        const r = full[bi].res!;
        const l2 = treeToLinks(r.tree) ?? neigh[bi].nb.links;
        chains[c] = { links: l2, res: r, energy: be };
        accepted++;
        stat(neigh[bi].nb.move).accepted++;
        if (be < best.energy * (1 - 1e-4)) stat(neigh[bi].nb.move).improved++;
      }
    }
    const prevBest = best.energy;
    for (const s of chains) if (s.energy < best.energy) best = s;
    if (best.energy < prevBest * (1 - 1e-4)) { sinceBest = 0; scale *= cooling; } else if (++sinceBest >= reheatAfter) {
      // reheat; the coldest chain restarts from the best state
      scale = 1;
      sinceBest = 0;
      chains[0] = best;
    } else scale *= cooling;
    // replica exchange between neighbouring temperatures
    if (K > 1 && (it + 1) % swapEvery === 0) {
      for (let c = (it / swapEvery) % 2 === 0 ? 0 : 1; c + 1 < K; c += 2) {
        const a = chains[c], b = chains[c + 1];
        const p = Math.exp((a.energy - b.energy) * (1 / temps[c] - 1 / temps[c + 1]));
        if (rng() < Math.min(1, p)) { chains[c] = b; chains[c + 1] = a; }
      }
    }
    ctx.onProgress?.({
      iteration: it + 1, energies: chains.map((s) => s.energy), bestEnergy: best.energy, bestPrimitives: best.links.length,
      temperature: temps[0], accepted, proposed, moves: stats,
    });
  }
  if (best.res === start) return { res: start, energy: startEnergy, startEnergy, iterations: it, accepted, proposed, changed: false, moves: stats };
  // polish the best state; keep it only if it still beats the start
  const [pol] = yield* runJobs([job(best.links, opts.polishIterations ?? 150, undefined, 0.5, 30)]);
  const pr = pol.res!.loss < best.res.loss ? pol.res! : best.res;
  const e = energyOf(pr.distanceLoss, best.links.length);
  if (e >= startEnergy) return { res: start, energy: startEnergy, startEnergy, iterations: it, accepted, proposed, changed: false, moves: stats };
  return { res: pr, energy: e, startEnergy, iterations: it, accepted, proposed, changed: true, moves: stats };
}

/** CPU fallback of an anneal refine job (same options as the GPU job). */
function refineCpu(tree: SdfNode, samples: SampleSet, o: JobOptions): RefineResult {
  return refine(tree, samples, { iterations: o.iterations, lr: o.lr, lengthScale: o.lengthScale, patience: o.patience, tolerance: o.tolerance, mask: o.mask });
}
