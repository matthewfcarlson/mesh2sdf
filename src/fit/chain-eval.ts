/**
 * Culling evaluator for long left-deep chains (the CPU counterpart of the GPU
 * chain mode in src/shaders/fit-eval.wgsl).
 *
 * fitMesh trees are left-deep chains op_n(... op_1(L_0, L_1) ..., L_n) of
 * links L_j (one primitive under its transforms) joined by UNION,
 * INTERSECT, SUBTRACT, SMOOTH_UNION or SMOOTH_SUBTRACT. An exact primitive
 * SDF is >= |p - c| - r for its bounding sphere (c, r), so at a point where
 * that bound already exceeds P + k (the running chain value plus the blend
 * width; for subtraction k - P) the link cannot change P and has zero
 * gradient there. ChainEvaluator evaluates each link only on the points it
 * can affect (gathered, one shared BatchEvaluator per link shape), so a
 * forward / backward pass costs one cheap sphere test per (link, point) plus
 * the primitives that matter, instead of every primitive at every point.
 *
 * The result is bit-identical to BatchEvaluator (same formulas, same
 * tie-breaking, same summation order; skipped links contribute exactly
 * nothing), which tests/fit-chain-eval.test.ts checks.
 */

import { Op } from '../rpn/opcodes';
import * as T from '../rpn/tree';
import type { SdfNode } from '../rpn/tree';
import { children, nodeLayout, parameterize, rawToNatural, type Parameterization } from './params';
import { BatchEvaluator, compileProgram, residualLoss, type LossAsymmetry, type PointSet } from './program';
import { makeRng } from './samples';

/** Chains with at least this many links use ChainEvaluator in makeEvaluator. */
export const CHAIN_EVAL_MIN_LINKS = 12;

const BINARY: Record<string, number> = {
  union: Op.UNION, intersect: Op.INTERSECT, subtract: Op.SUBTRACT, smoothUnion: Op.SMOOTH_UNION, smoothSubtract: Op.SMOOTH_SUBTRACT,
};

export interface ChainLinkInfo {
  /** Link subtree (of the parameterization's template) */
  node: SdfNode;
  /** Opcode joining the link to the chain so far (0 for the first link) */
  op: number;
  /** Raw index of the op's blend width k (smooth ops), else -1 */
  kIndex: number;
  /** First raw parameter of the link and the count */
  pStart: number;
  pCount: number;
}

const ownSize = (n: SdfNode) => nodeLayout(n).reduce((a, e) => a + e.size, 0);
function subtreeSize(n: SdfNode): number {
  let s = ownSize(n);
  for (const c of children(n)) s += subtreeSize(c);
  return s;
}

/**
 * Links of a left-deep chain in chain order with their parameter blocks
 * (pre-order layout of params.ts), or null if some right child contains a
 * binary op (not a chain of single links).
 */
export function chainStructure(template: SdfNode): ChainLinkInfo[] | null {
  const spine: SdfNode[] = [];
  let n = template;
  while (n.type in BINARY) {
    const b = (n as { b: SdfNode }).b;
    if (b.type in BINARY) return null;
    spine.push(n);
    n = (n as { a: SdfNode }).a;
  }
  let off = 0;
  const kIdx: number[] = spine.map((op) => {
    const own = ownSize(op);
    const k = own ? off : -1;
    off += own;
    return k;
  });
  const out: ChainLinkInfo[] = [];
  const push = (node: SdfNode, op: number, kIndex: number) => {
    const pCount = subtreeSize(node);
    out.push({ node, op, kIndex, pStart: off, pCount });
    off += pCount;
  };
  push(n, 0, -1);
  for (let i = spine.length - 1; i >= 0; i--) push((spine[i] as { b: SdfNode }).b, BINARY[spine[i].type], kIdx[i]);
  return out;
}

/**
 * World bounding sphere [cx, cy, cz, r] of a single-primitive link from its
 * natural parameter values (link-local pre-order layout), or null when the
 * link is unbounded (a plane, several primitives). An ellipsoid's value is
 * not an exact distance and can fall below |p - c| - r far away, so it is
 * unbounded for culling; `geometric` gives its enclosing sphere instead (for
 * the large-budget heuristics, which re-score exactly).
 */
export function linkSphere(node: SdfNode, nat: ArrayLike<number>, geometric = false): [number, number, number, number] | null {
  let i = 0, prims = 0;
  let res: [number, number, number, number] | null = null;
  const walk = (n: SdfNode, o: [number, number, number], q: [number, number, number, number], s: number) => {
    switch (n.type) {
      case 'translate': {
        const t = [nat[i], nat[i + 1], nat[i + 2]];
        i += 3;
        const [ux, uy, uz, w] = q;
        // rotate t by q: t + 2w(u x t) + 2u x (u x t)
        const cx = uy * t[2] - uz * t[1], cy = uz * t[0] - ux * t[2], cz = ux * t[1] - uy * t[0];
        const rx = t[0] + 2 * (w * cx + (uy * cz - uz * cy)), ry = t[1] + 2 * (w * cy + (uz * cx - ux * cz)), rz = t[2] + 2 * (w * cz + (ux * cy - uy * cx));
        walk(n.child, [o[0] + s * rx, o[1] + s * ry, o[2] + s * rz], q, s);
        return;
      }
      case 'rotate': {
        const b = [nat[i], nat[i + 1], nat[i + 2], nat[i + 3]];
        i += 4;
        const [ax, ay, az, aw] = q;
        walk(n.child, o, [
          aw * b[0] + b[3] * ax + (ay * b[2] - az * b[1]),
          aw * b[1] + b[3] * ay + (az * b[0] - ax * b[2]),
          aw * b[2] + b[3] * az + (ax * b[1] - ay * b[0]),
          aw * b[3] - (ax * b[0] + ay * b[1] + az * b[2]),
        ], s);
        return;
      }
      case 'scale': {
        const f = nat[i++];
        walk(n.child, o, q, s * f);
        return;
      }
      case 'sphere': prims++; res = [...o, s * nat[i]]; i += 1; return;
      case 'box': prims++; res = [...o, s * Math.hypot(nat[i], nat[i + 1], nat[i + 2])]; i += 3; return;
      case 'cylinder': prims++; res = [...o, s * Math.hypot(nat[i], nat[i + 1])]; i += 2; return;
      case 'torus': prims++; res = [...o, s * (nat[i] + nat[i + 1])]; i += 2; return;
      case 'roundBox': prims++; res = [...o, s * (Math.hypot(nat[i], nat[i + 1], nat[i + 2]) + nat[i + 3])]; i += 4; return;
      case 'capsule': prims++; res = [...o, s * (nat[i] + nat[i + 1])]; i += 2; return;
      case 'roundCone': prims++; res = [...o, s * (nat[i + 2] + Math.max(nat[i], nat[i + 1]))]; i += 3; return;
      case 'roundCylinder': prims++; res = [...o, s * (Math.hypot(nat[i], nat[i + 1]) + nat[i + 2])]; i += 3; return;
      case 'ellipsoid':
        if (geometric) { prims++; res = [...o, s * Math.max(nat[i], nat[i + 1], nat[i + 2])]; } else prims += 2;
        i += 3;
        return;
      default: prims += 2; return;
    }
  };
  walk(node, [0, 0, 0], [0, 0, 0, 1], 1);
  return prims === 1 ? res : null;
}

/** Shape signature of a link (links with the same one share an evaluator). */
function shapeKey(n: SdfNode): string {
  const c = children(n);
  return c.length ? `${n.type}(${c.map(shapeKey).join(',')})` : n.type;
}

interface LinkRec {
  info: ChainLinkInfo;
  param: Parameterization;
  ev: BatchEvaluator;
  /** Active points of the last forward (ascending), their count, and per point dP/dP_prev, dP/dv, dP/dk */
  idx: Int32Array;
  m: number;
  a: Float64Array;
  b: Float64Array;
  kd: Float64Array;
}

export interface Evaluator {
  readonly n: number;
  forward(raw: ArrayLike<number>): Float64Array;
  lossAndGrad(raw: ArrayLike<number>, ref: ArrayLike<number>, weight: ArrayLike<number>, grad?: Float64Array, asymmetry?: LossAsymmetry): number;
  vjp(raw: ArrayLike<number>, seed: ArrayLike<number>, grad: Float64Array): Float64Array;
}

export class ChainEvaluator implements Evaluator {
  readonly n: number;
  private links: LinkRec[];
  private gx: Float64Array;
  private gy: Float64Array;
  private gz: Float64Array;
  private P: Float64Array;
  private adjP: Float64Array;
  private seedL: Float64Array;
  private ew: Float64Array;
  /** Points evaluated per link in the last forward (diagnostics) */
  lastActive = 0;

  constructor(readonly param: Parameterization, readonly points: PointSet, structure = chainStructure(param.template)) {
    if (!structure) throw new Error('ChainEvaluator: not a left-deep chain');
    const N = (this.n = points.x.length);
    this.gx = new Float64Array(N); this.gy = new Float64Array(N); this.gz = new Float64Array(N);
    const gathered = { x: this.gx, y: this.gy, z: this.gz };
    const evs = new Map<string, BatchEvaluator>();
    this.links = structure.map((info) => {
      const lp = parameterize(info.node).param;
      const key = shapeKey(info.node);
      let ev = evs.get(key);
      if (!ev) evs.set(key, (ev = new BatchEvaluator(compileProgram(lp), gathered)));
      return { info, param: lp, ev, idx: new Int32Array(0), m: 0, a: new Float64Array(0), b: new Float64Array(0), kd: new Float64Array(0) };
    });
    this.P = new Float64Array(N);
    this.adjP = new Float64Array(N);
    this.seedL = new Float64Array(N);
    this.ew = new Float64Array(N);
  }

  private gather(idx: Int32Array | null, m: number) {
    const { x, y, z } = this.points;
    if (!idx) {
      this.gx.set(x); this.gy.set(y); this.gz.set(z);
      return;
    }
    for (let t = 0; t < m; t++) {
      const i = idx[t];
      this.gx[t] = x[i]; this.gy[t] = y[i]; this.gz[t] = z[i];
    }
  }

  forward(raw: ArrayLike<number>): Float64Array {
    const N = this.n, P = this.P, { x, y, z } = this.points;
    const L0 = this.links[0];
    this.gather(null, N);
    P.set(L0.ev.forward(sub(raw, L0.info), N));
    let active = N;
    for (let j = 1; j < this.links.length; j++) {
      const L = this.links[j];
      const op = L.info.op;
      const k = L.info.kIndex >= 0 ? Math.exp(raw[L.info.kIndex]) : 0;
      const sph = linkSphere(L.info.node, rawToNatural(L.param, sub(raw, L.info)));
      if (L.idx.length < N) { L.idx = new Int32Array(N); L.a = new Float64Array(N); L.b = new Float64Array(N); L.kd = new Float64Array(N); }
      const idx = L.idx;
      let m = 0;
      const cullU = op === Op.UNION || op === Op.SMOOTH_UNION, cullS = op === Op.SUBTRACT || op === Op.SMOOTH_SUBTRACT;
      if (sph && (cullU || cullS)) {
        const [cx, cy, cz, r] = sph;
        const eps = 1e-9 * (1 + Math.abs(cx) + Math.abs(cy) + Math.abs(cz) + r);
        for (let i = 0; i < N; i++) {
          const dx = x[i] - cx, dy = y[i] - cy, dz = z[i] - cz;
          const lb = Math.sqrt(dx * dx + dy * dy + dz * dz) - r;
          const thr = cullU ? P[i] + k : k - P[i];
          if (!(lb > thr + eps * (1 + Math.abs(thr)))) idx[m++] = i;
        }
      } else {
        for (let i = 0; i < N; i++) idx[i] = i;
        m = N;
      }
      L.m = m;
      active += m;
      if (!m) continue;
      this.gather(idx, m);
      const v = L.ev.forward(sub(raw, L.info), m);
      const A = L.a, B = L.b, KD = L.kd;
      for (let t = 0; t < m; t++) {
        const i = idx[t], a = P[i], bv = v[t];
        switch (op) {
          case Op.UNION:
            if (a < bv) { A[t] = 1; B[t] = 0; } else { P[i] = bv; A[t] = 0; B[t] = 1; }
            KD[t] = 0;
            break;
          case Op.INTERSECT:
            if (a > bv) { A[t] = 1; B[t] = 0; } else { P[i] = bv; A[t] = 0; B[t] = 1; }
            KD[t] = 0;
            break;
          case Op.SUBTRACT:
            if (a > -bv) { A[t] = 1; B[t] = 0; } else { P[i] = -bv; A[t] = 0; B[t] = -1; }
            KD[t] = 0;
            break;
          case Op.SMOOTH_UNION: {
            const mn = a < bv ? a : bv;
            const h0 = Math.max(k - Math.abs(a - bv), 0) / k;
            P[i] = mn - (h0 * h0 * k) / 4;
            const delta = a - bv, ad = Math.abs(delta), aMin = a < bv;
            if (ad >= k) { A[t] = aMin ? 1 : 0; B[t] = aMin ? 0 : 1; KD[t] = 0; } else {
              const h = 1 - ad / k, s = Math.sign(delta);
              A[t] = (aMin ? 1 : 0) + (h * s) / 2;
              B[t] = (aMin ? 0 : 1) - (h * s) / 2;
              KD[t] = -(h * ad) / (2 * k) - (h * h) / 4;
            }
            break;
          }
          default: { // SMOOTH_SUBTRACT
            const mx = a > -bv ? a : -bv;
            const h0 = Math.max(k - Math.abs(a + bv), 0) / k;
            P[i] = mx + (h0 * h0 * k) / 4;
            const sum = a + bv, ad = Math.abs(sum), aMax = a > -bv;
            if (ad >= k) { A[t] = aMax ? 1 : 0; B[t] = aMax ? 0 : -1; KD[t] = 0; } else {
              const h = 1 - ad / k, s = Math.sign(sum);
              A[t] = (aMax ? 1 : 0) - (h * s) / 2;
              B[t] = (aMax ? 0 : -1) - (h * s) / 2;
              KD[t] = (h * ad) / (2 * k) + (h * h) / 4;
            }
          }
        }
      }
    }
    this.lastActive = active;
    return P;
  }

  /**
   * Points where link j was evaluated (not culled) in the last forward: the
   * only points where removing the link can change the chain's value. All
   * points for the first link (and before any forward).
   */
  activeIndices(j: number): Int32Array {
    const L = this.links[j];
    if (j === 0 || L.idx.length < this.n) return Int32Array.from({ length: this.n }, (_, i) => i);
    return L.idx.slice(0, L.m);
  }

  lossAndGrad(raw: ArrayLike<number>, ref: ArrayLike<number>, weight: ArrayLike<number>, grad?: Float64Array, asymmetry?: LossAsymmetry): number {
    const d = this.forward(raw);
    if (!grad) return residualLoss(d, ref, weight, asymmetry);
    const L = residualLoss(d, ref, weight, asymmetry, this.ew);
    this.vjp(raw, this.ew, grad);
    return L;
  }

  /** sum_i seed_i d(d_i)/d(raw) into grad; must follow forward(raw). */
  vjp(raw: ArrayLike<number>, seed: ArrayLike<number>, grad: Float64Array): Float64Array {
    grad.fill(0);
    const N = this.n, adj = this.adjP, sl = this.seedL;
    for (let i = 0; i < N; i++) adj[i] = seed[i];
    for (let j = this.links.length - 1; j >= 0; j--) {
      const L = this.links[j];
      if (j === 0) {
        this.gather(null, N);
        this.linkGrad(L, raw, adj, N, grad);
        break;
      }
      const m = L.m;
      if (!m) continue;
      const idx = L.idx, A = L.a, B = L.b, KD = L.kd;
      let gk = 0, any = false;
      for (let t = 0; t < m; t++) {
        const i = idx[t], o = adj[i];
        sl[t] = o * B[t];
        if (sl[t] !== 0) any = true;
        if (o !== 0) gk += o * KD[t];
        adj[i] = o * A[t];
      }
      if (L.info.kIndex >= 0) grad[L.info.kIndex] = gk * Math.exp(raw[L.info.kIndex]);
      if (!any) continue;
      this.gather(idx, m);
      this.linkGrad(L, raw, sl, m, grad);
    }
    return grad;
  }

  private linkGrad(L: LinkRec, raw: ArrayLike<number>, seed: Float64Array, m: number, grad: Float64Array) {
    const r = sub(raw, L.info);
    L.ev.forward(r, m);
    const g = new Float64Array(L.info.pCount);
    L.ev.vjp(r, seed, g, m);
    grad.set(g, L.info.pStart);
  }
}

function sub(raw: ArrayLike<number>, info: ChainLinkInfo): ArrayLike<number> {
  return raw instanceof Float64Array || raw instanceof Float32Array
    ? raw.subarray(info.pStart, info.pStart + info.pCount)
    : Array.prototype.slice.call(raw, info.pStart, info.pStart + info.pCount);
}

/**
 * BatchEvaluator, or ChainEvaluator for left-deep chains of at least
 * `minLinks` links (identical results, see the file comment).
 */
export function makeEvaluator(param: Parameterization, points: PointSet, minLinks = CHAIN_EVAL_MIN_LINKS): Evaluator {
  if (Number.isFinite(minLinks)) {
    const st = chainStructure(param.template);
    if (st && st.length >= minLinks) return new ChainEvaluator(param, points, st);
  }
  return new BatchEvaluator(compileProgram(param), points);
}

export interface RandomChainOptions {
  seed?: number;
  /** Fraction of SUBTRACT links; default 0.2 */
  subtract?: number;
  /** Fraction of smooth ops (SMOOTH_UNION / SMOOTH_SUBTRACT); default 0 */
  smooth?: number;
  /** Fraction of INTERSECT links; default 0 */
  intersect?: number;
  /** Primitive centres in [-extent, extent]^3; default 0.9 */
  extent?: number;
  /** Also draw roundBox / capsule / ellipsoid links; default false */
  extraKinds?: boolean;
  /** Also draw roundCone / roundCylinder links (with extraKinds); default false */
  sharpKinds?: boolean;
}

/** A random left-deep chain of n translated / rotated primitives (tests and benchmarks). */
export function randomChain(n: number, o: RandomChainOptions = {}): SdfNode {
  const rng = makeRng(o.seed ?? 1);
  const ext = o.extent ?? 0.9;
  const u = (a: number, b: number) => a + (b - a) * rng();
  const link = (): SdfNode => {
    const kind = Math.floor(rng() * (o.extraKinds ? (o.sharpKinds ? 9 : 7) : 4));
    const s = u(0.6, 1.4) * (0.5 / Math.cbrt(n));
    const prim = kind === 0 ? T.sphere(s) : kind === 1 ? T.box(s * u(0.4, 1.2), s * u(0.4, 1.2), s * u(0.4, 1.2))
      : kind === 2 ? T.cylinder(s * u(0.3, 0.8), s * u(0.5, 1.5)) : kind === 3 ? T.torus(s, s * u(0.2, 0.4))
        : kind === 4 ? T.roundBox(s * u(0.3, 0.9), s * u(0.3, 0.9), s * u(0.3, 0.9), s * u(0.1, 0.3))
          : kind === 5 ? T.capsule(s * u(0.3, 0.7), s * u(0.3, 1.2)) : kind === 6 ? T.ellipsoid(s * u(0.4, 1.2), s * u(0.4, 1.2), s * u(0.4, 1.2))
            : kind === 7 ? T.roundCone(s * u(0.3, 0.8), s * u(0.1, 0.5), s * u(0.3, 1.2)) : T.roundCylinder(s * u(0.4, 1), s * u(0.05, 0.3), s * u(0.05, 0.2));
    const rot = rng() < 0.8 ? T.rotate(prim, u(-1, 1), u(-1, 1), u(-1, 1), u(-1, 1)) : prim;
    return T.translate(rot, u(-ext, ext), u(-ext, ext), u(-ext, ext));
  };
  let t = link();
  for (let j = 1; j < n; j++) {
    const r = rng(), sm = rng() < (o.smooth ?? 0), kk = u(0.02, 0.1);
    const l = link();
    if (r < (o.intersect ?? 0)) t = T.intersect(t, l);
    else if (r < (o.intersect ?? 0) + (o.subtract ?? 0.2)) t = sm ? T.smoothSubtract(t, l, kk) : T.subtract(t, l);
    else t = sm ? T.smoothUnion(t, l, kk) : T.union(t, l);
  }
  return t;
}

/** Enclosing sphere of a concrete single-primitive node (see linkSphere, geometric), or null. */
export function nodeSphere(node: SdfNode): [number, number, number, number] | null {
  const { param, raw } = parameterize(node);
  return linkSphere(node, rawToNatural(param, raw), true);
}

/** Gap between two spheres (negative when they overlap); Infinity-safe for null (unbounded: -Infinity). */
export function sphereGap(a: [number, number, number, number] | null, b: [number, number, number, number] | null): number {
  if (!a || !b) return -Infinity;
  return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) - a[3] - b[3];
}

/**
 * Indices of the points where some link with bounding sphere in `spheres`
 * could matter: its lower bound |p - c| - r is within |model(p)| + margin
 * (the culling rule of ChainEvaluator with slack for the links moving by up
 * to about margin / 2). Unbounded spheres (null) select every point.
 */
export function pointsNear(points: PointSet, model: ArrayLike<number>, spheres: ([number, number, number, number] | null)[], margin: number): number[] {
  if (spheres.some((s) => !s)) return Array.from({ length: points.x.length }, (_, i) => i);
  const out: number[] = [];
  const { x, y, z } = points;
  for (let i = 0; i < x.length; i++) {
    const thr = Math.abs(model[i]) + margin;
    for (const s of spheres as [number, number, number, number][]) {
      const dx = x[i] - s[0], dy = y[i] - s[1], dz = z[i] - s[2];
      if (Math.sqrt(dx * dx + dy * dy + dz * dz) - s[3] <= thr) { out.push(i); break; }
    }
  }
  return out;
}
