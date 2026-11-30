/**
 * SDF program -> straight-line shader code (WGSL or GLSL ES 3.00).
 *
 * Instead of interpreting the RPN program per pixel and per step (sdf-eval.wgsl,
 * raymarch.wgsl), the tree is compiled into a fixed `map(p)` function:
 *
 *   fn map(p: vec3f) -> f32                       distance (same numbers as sdf_d())
 *   fn map_owner(p: vec3f) -> MapResult           distance + owner / owner2 / w (raymarch.wgsl sdf() rules)
 *   fn map_prim(p: vec3f, i: u32) -> f32          world distance of primitive i alone (the 'highlight' hd), 1e9 if none
 *
 * PIPELINE
 *   1. lowerTree: transforms are folded at compile time. Every leaf gets a rigid
 *      world frame q = R (p - c) (R = rotation matrix precomputed from the
 *      composed quaternions, c = the leaf's local origin in world space) and its
 *      parameters are multiplied by the accumulated uniform scale S. For the
 *      exact primitives used here S * f(p_local; P) == f(S p_local; S P), so the
 *      per-scope "multiply the child distance by s" of the interpreter becomes
 *      parameter scaling; smooth-op blend widths are likewise multiplied by S.
 *   2. plan: left-deep chains op(op(op(x0, x1), x2), x3)... are flattened into
 *      [x0, (op1, x1), (op2, x2), ...] and grouped into clusters (clusterSize
 *      operands) and chunks (chunkSize leaves, one sub-function each, which keeps
 *      shader-compiler time roughly linear in the primitive count). Operand
 *      subtrees with more than chunkSize leaves become their own function.
 *   3. emit: per backend (Dialect), in 'inline' mode (all numbers are literals)
 *      or 'buffer' mode (structure only; every number is read from an
 *      array<vec4f> so parameters can be animated / edited without recompiling;
 *      see ParamLayout and packParams).
 *
 * CULLING (exact, not approximate)
 *   Each subtree X gets a world bounding sphere (c, r) such that the COMPUTED
 *   value satisfies f_X(p) >= |p - c| - r everywhere ("lower bound" lb):
 *     leaf (bounded)  exact SDF of a set inside the sphere: outside it is the
 *                     distance to the set >= |p-c|-r; inside, the boundary is
 *                     crossed within r-|p-c| along the ray from c, so
 *                     f = -dist(p, boundary) >= |p-c|-r. Grow-in (scale g <= 1
 *                     about the local origin = c) keeps the shape inside.
 *     plane           unbounded (r = inf, never culled)
 *     ellipsoid       unbounded too: its estimate is not an exact distance and
 *                     falls below |p-c|-r far from the shape (src/rpn/opcodes.ts)
 *     union           min(fa, fb) >= min(lb_a, lb_b) >= lb of the enclosing sphere
 *     smoothUnion     smin = min - h^2 k/4 >= min - k/4: enclosing sphere, r + k/4
 *     intersect       max(fa, fb) >= fa: a's sphere (b's would also hold for the full
 *                     tree, but not for prefixes that hide b; see PREFIX VISIBILITY)
 *     subtract (both) max(fa, -fb) (+ h^2 k/4 >= 0) >= fa: a's sphere
 *   Combining an operand b into the running value d is a no-op when:
 *     union           b >= d                       -> skip if lb_b >= d
 *     smoothUnion(k)  b >= d + k (h = 0)           -> skip if lb_b >= d + k
 *     subtract        -b <= d                      -> skip if lb_b >= -d
 *     smoothSubtr.(k) b >= -d + k (h = 0)          -> skip if lb_b >= -d + k
 *     intersect       never skipped (would need an upper bound)
 *   "No-op" includes the owner / owner2 / w bookkeeping of map_owner (the loser
 *   never wins, and h = 0 means no fillet blend), so culled output equals the
 *   uncut evaluation up to f32 rounding. A cluster (or chunk) of consecutive
 *   operands is skipped when its enclosing sphere proves every member a no-op
 *   for the same d (d does not change while members are skipped): union-only
 *   groups test lb < d + kmax, subtract-only lb < kmax - d, mixed lb < |d| + kmax.
 *   kmax (and a tiny rounding margin) is folded into the stored radius.
 *   Subtractions are therefore only evaluated near a surface they could cut.
 *
 * PREFIX VISIBILITY (optional `visible` expression): operands whose first leaf
 * ordinal is >= visible are skipped, which reproduces prefixTree(tree, visible)
 * (src/rpn/prefix.ts) exactly, so build-up animations need no recompile.
 */

import type { SdfNode } from './tree';
import { primCapsule, primEllipsoid, primRoundBox, primRoundCone, primRoundCylinder, rotateInv, type V3 } from './math';

export class CodegenError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'CodegenError';
  }
}

export type ShaderLanguage = 'wgsl' | 'glsl';
export type ParamMode = 'inline' | 'buffer';
export type LeafKind = 'sphere' | 'box' | 'cylinder' | 'torus' | 'plane' | 'roundBox' | 'capsule' | 'ellipsoid' | 'roundCone' | 'roundCylinder';
export type BoolOp = 'union' | 'intersect' | 'subtract' | 'smoothUnion' | 'smoothSubtract';

export interface CodegenOptions {
  language?: ShaderLanguage;
  /** 'inline' literals (default) or 'buffer' (array<vec4f> parameters, see ParamLayout) */
  params?: ParamMode;
  /** Name of the parameter array in buffer mode (default 'm2s_params') */
  paramsName?: string;
  /**
   * Emit the parameter declaration in buffer mode: WGSL
   * `@group(g) @binding(b) var<storage, read> NAME: array<vec4f>;`, GLSL
   * `uniform vec4 NAME[N];`. Default false (the host declares it).
   */
  declareParams?: { group: number; binding: number } | boolean;
  /**
   * Grow-in hook: host expressions for the grown primitive ordinal (i32) and
   * its scale (f32, clamped to [1e-3, 1]). Omit / false for no grow support.
   */
  grow?: { prim: string; amount: string } | false;
  /** Host expression (u32) for the visible primitive count (prefix rendering). */
  visible?: string | false;
  /** Bounding-sphere culling (default true) */
  cull?: boolean;
  /** Operands per culling cluster (default 4) */
  clusterSize?: number;
  /** Leaves per sub-function (default 24) */
  chunkSize?: number;
  /** Emit map_owner and map_prim (default true) */
  owner?: boolean;
  /** Emit map_prim (default = owner) */
  prim?: boolean;
  /** Function name prefix (default 'map') */
  name?: string;
  /**
   * Table-driven map_owner / map_prim (default: true in buffer mode, false in
   * inline mode). They run once per pixel (hit-point owner, x-ray) rather than
   * per step, so instead of straight-line code they loop over the per-leaf
   * table entries of the parameter array (a left-deep chain of leaves;
   * other shapes keep straight-line map_owner). This keeps shader size and
   * pipeline-creation time dominated by map() alone. Requires the parameter
   * array to be bound, also in inline mode (`params` is then returned too).
   */
  tables?: boolean;
}

export interface ParamLayout {
  /** Total vec4 slots */
  vec4Count: number;
  /**
   * Per leaf (ordinal order) LEAF_VEC4 = 5 vec4s from leafOffset + 5 * i:
   * 3 rows [R_i.xyz, c_i], scaled params, and the table entry
   * [joining op code (0 = first leaf), world k, kind code, cull radius incl. k].
   */
  leafOffset: number;
  /** vec4 offset of the smooth-op k values (4 per vec4) and their count */
  kOffset: number;
  kCount: number;
  /** vec4 offset of the culling spheres [c.xyz, r_eff] and their count */
  boundOffset: number;
  boundCount: number;
}

export interface CompiledSdf {
  language: ShaderLanguage;
  mode: ParamMode;
  /** Generated functions (and helpers / MapResult struct) */
  source: string;
  /** Number of primitives (owner ordinals are 0..ownerCount-1) */
  ownerCount: number;
  paramLayout: ParamLayout;
  /** Packed parameters (buffer mode or tables; null otherwise) */
  params: Float32Array | null;
  /**
   * Cache key: in buffer mode it depends only on the program structure and
   * options (parameter edits keep the key); in inline mode on the full source.
   */
  key: string;
  /** Names of the emitted entry functions */
  entry: { map: string; owner: string | null; prim: string | null };
  stats: { leaves: number; functions: number; cullTests: number; lines: number };
  /** Compiled plan (used by the CPU mirror evaluatePlan) */
  plan: Plan;
}

// ------------------------------------------------------------------ IR

type M3 = number[]; // row-major 3x3

export interface IRLeaf {
  t: 'leaf';
  index: number;
  kind: LeafKind;
  /** World -> local rigid frame: q = R (p - c) */
  R: M3;
  c: V3;
  /** Scale-multiplied parameters (plane: unit normal xyz, S * offset) */
  prm: [number, number, number, number];
  /** Bounding radius about c (Infinity for planes and ellipsoids) */
  radius: number;
}
export interface IROp {
  t: 'op';
  op: BoolOp;
  /** Blend width in world units (smooth ops) */
  k: number;
  a: IR;
  b: IR;
}
export type IR = IRLeaf | IROp;

const ID3: M3 = [1, 0, 0, 0, 1, 0, 0, 0, 1];
const mul3 = (a: M3, b: M3): M3 => {
  const o = new Array(9).fill(0);
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) for (let k = 0; k < 3; k++) o[3 * i + j] += a[3 * i + k] * b[3 * k + j];
  return o;
};
const mulv = (a: M3, v: V3): V3 => [
  a[0] * v[0] + a[1] * v[1] + a[2] * v[2],
  a[3] * v[0] + a[4] * v[1] + a[5] * v[2],
  a[6] * v[0] + a[7] * v[1] + a[8] * v[2],
];
/** Row-major matrix of rotateInv(., q) (world -> child space). */
export function quatInverseMatrix(q: [number, number, number, number]): M3 {
  const cols = [rotateInv([1, 0, 0], q), rotateInv([0, 1, 0], q), rotateInv([0, 0, 1], q)];
  return [cols[0][0], cols[1][0], cols[2][0], cols[0][1], cols[1][1], cols[2][1], cols[0][2], cols[1][2], cols[2][2]];
}

const finite = (x: number, what: string): number => {
  if (!Number.isFinite(x)) throw new CodegenError(`non-finite ${what}: ${x}`);
  return x;
};

/**
 * Fold transforms into per-leaf world frames. Frame state: p_local = M p + m
 * (M = product of inverse rotations / scales), S = accumulated scale.
 */
export function lowerTree(root: SdfNode): { ir: IR; leaves: IRLeaf[] } {
  const leaves: IRLeaf[] = [];
  const walk = (n: SdfNode, M: M3, m: V3, S: number): IR => {
    switch (n.type) {
      case 'translate': {
        const t = n.t.map((v) => finite(v, 'translation')) as V3;
        return walk(n.child, M, [m[0] - t[0], m[1] - t[1], m[2] - t[2]], S);
      }
      case 'rotate': {
        n.q.forEach((v) => finite(v, 'quaternion'));
        const Q = quatInverseMatrix(n.q);
        return walk(n.child, mul3(Q, M), mulv(Q, m), S);
      }
      case 'scale': {
        const s = finite(n.s, 'scale');
        if (!(s > 0)) throw new CodegenError(`scale must be positive (got ${s})`);
        return walk(n.child, M.map((v) => v / s), [m[0] / s, m[1] / s, m[2] / s], S * s);
      }
      case 'union': case 'intersect': case 'subtract': case 'smoothUnion': case 'smoothSubtract': {
        const a = walk(n.a, M, m, S);
        const b = walk(n.b, M, m, S);
        const k = 'k' in n ? finite(n.k, 'blend width') * S : 0;
        return { t: 'op', op: n.type, k, a, b };
      }
      default: {
        // Rigid frame: Q = S (M p + m) = R p + S m with R = S M orthonormal; c = -R^T S m
        const R = M.map((v) => v * S);
        const sm: V3 = [S * m[0], S * m[1], S * m[2]];
        const c: V3 = [
          -(R[0] * sm[0] + R[3] * sm[1] + R[6] * sm[2]),
          -(R[1] * sm[0] + R[4] * sm[1] + R[7] * sm[2]),
          -(R[2] * sm[0] + R[5] * sm[1] + R[8] * sm[2]),
        ];
        let kind: LeafKind, prm: [number, number, number, number], radius: number;
        switch (n.type) {
          case 'sphere': kind = 'sphere'; prm = [S * n.r, 0, 0, 0]; radius = Math.abs(prm[0]); break;
          case 'box': kind = 'box'; prm = [S * n.h[0], S * n.h[1], S * n.h[2], 0]; radius = Math.hypot(prm[0], prm[1], prm[2]); break;
          case 'cylinder': kind = 'cylinder'; prm = [S * n.r, S * n.halfHeight, 0, 0]; radius = Math.hypot(prm[0], prm[1]); break;
          case 'torus': kind = 'torus'; prm = [S * n.major, S * n.minor, 0, 0]; radius = Math.abs(prm[0]) + Math.abs(prm[1]); break;
          case 'plane': kind = 'plane'; prm = [n.n[0], n.n[1], n.n[2], S * n.offset]; radius = Infinity; break;
          case 'roundBox': kind = 'roundBox'; prm = [S * n.h[0], S * n.h[1], S * n.h[2], S * n.r]; radius = Math.hypot(prm[0], prm[1], prm[2]) + Math.abs(prm[3]); break;
          case 'capsule': kind = 'capsule'; prm = [S * n.r, S * n.halfHeight, 0, 0]; radius = Math.abs(prm[0]) + Math.abs(prm[1]); break;
          case 'ellipsoid': kind = 'ellipsoid'; prm = [S * n.r[0], S * n.r[1], S * n.r[2], 0]; radius = Infinity; break;
          case 'roundCone': kind = 'roundCone'; prm = [S * n.r1, S * n.r2, S * n.halfHeight, 0]; radius = Math.abs(prm[2]) + Math.max(Math.abs(prm[0]), Math.abs(prm[1])); break;
          case 'roundCylinder': kind = 'roundCylinder'; prm = [S * n.r, S * n.halfHeight, S * n.rr, 0]; radius = Math.hypot(prm[0], prm[1]) + Math.abs(prm[2]); break;
          default: throw new CodegenError(`unknown node type ${(n as { type: string }).type}`);
        }
        prm.forEach((v) => finite(v, `${kind} parameter`));
        R.forEach((v) => finite(v, 'rotation'));
        c.forEach((v) => finite(v, 'translation'));
        // snap rounding dust (e.g. -2.8e-17 from composed rotations) to exact zeros / ones
        for (let j = 0; j < 9; j++) {
          if (Math.abs(R[j]) < 1e-12) R[j] = 0;
          else if (Math.abs(Math.abs(R[j]) - 1) < 1e-12) R[j] = Math.sign(R[j]);
        }
        for (let j = 0; j < 3; j++) if (Math.abs(c[j]) < 1e-12) c[j] = 0;
        const leaf: IRLeaf = { t: 'leaf', index: leaves.length, kind, R, c, prm, radius };
        leaves.push(leaf);
        return leaf;
      }
    }
  };
  const ir = walk(root, ID3, [0, 0, 0], 1);
  return { ir, leaves };
}

// ------------------------------------------------------------------ bounds

export interface Sphere { c: V3; r: number }
const UNBOUNDED: Sphere = { c: [0, 0, 0], r: Infinity };
const dist3 = (a: V3, b: V3) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);

export function encloseSpheres(a: Sphere, b: Sphere): Sphere {
  if (!Number.isFinite(a.r) || !Number.isFinite(b.r)) return UNBOUNDED;
  const d = dist3(a.c, b.c);
  if (d + b.r <= a.r) return a;
  if (d + a.r <= b.r) return b;
  const r = (d + a.r + b.r) / 2;
  const t = d > 0 ? (r - a.r) / d : 0;
  const c: V3 = [a.c[0] + (b.c[0] - a.c[0]) * t, a.c[1] + (b.c[1] - a.c[1]) * t, a.c[2] + (b.c[2] - a.c[2]) * t];
  // guard rounding: make sure both are contained
  return { c, r: Math.max(r, dist3(c, a.c) + a.r, dist3(c, b.c) + b.r) };
}

/** Lower-bound sphere of a subtree's computed value (rules in the file header). */
export function boundOf(n: IR): Sphere {
  if (n.t === 'leaf') return Number.isFinite(n.radius) ? { c: n.c, r: n.radius } : UNBOUNDED;
  const a = boundOf(n.a);
  // intersect / subtract / smoothSubtract: a's sphere (for intersect b's would sometimes be
  // tighter, but a's stays valid for every prefix that hides b, see PREFIX VISIBILITY)
  if (n.op !== 'union' && n.op !== 'smoothUnion') return a;
  const e = encloseSpheres(a, boundOf(n.b));
  return n.op === 'union' ? e : { c: e.c, r: e.r + Math.max(n.k, 0) / 4 };
}

// ------------------------------------------------------------------ plan

export type TestKind = 'u' | 's' | 'm';
export interface PTest {
  slot: number;
  c: V3;
  /** Radius with kmax and the rounding margin folded in */
  r: number;
  kind: TestKind;
}
export interface PItem { op: BoolOp; k: number; kSlot: number; operand: PValue; test: PTest | null }
export interface PCluster { first: number; test: PTest | null; items: PItem[] }
export interface PChunk { first: number; fnId: number | null; test: PTest | null; clusters: PCluster[] }
export interface PLeaf { t: 'leaf'; leaf: IRLeaf; first: number; count: number; bound: Sphere }
export interface PChain { t: 'chain'; base: PValue; chunks: PChunk[]; fnId: number | null; first: number; count: number; bound: Sphere }
export type PValue = PLeaf | PChain;
export interface Plan {
  root: PValue;
  leaves: IRLeaf[];
  tests: PTest[];
  kCount: number;
  fnCount: number;
  chunkSize: number;
  clusterSize: number;
  cull: boolean;
}

const isSmooth = (op: BoolOp) => op === 'smoothUnion' || op === 'smoothSubtract';
const testKindOf = (ops: BoolOp[]): TestKind => {
  const u = ops.every((o) => o === 'union' || o === 'smoothUnion');
  const s = ops.every((o) => o === 'subtract' || o === 'smoothSubtract');
  return u ? 'u' : s ? 's' : 'm';
};

export function buildPlan(ir: IR, leaves: IRLeaf[], opts: { cull?: boolean; clusterSize?: number; chunkSize?: number } = {}): Plan {
  const cull = opts.cull !== false;
  const clusterSize = Math.max(1, Math.floor(opts.clusterSize ?? 4));
  const chunkSize = Math.max(2, Math.floor(opts.chunkSize ?? 24));
  const tests: PTest[] = [];
  let kCount = 0, fnCount = 0;

  const makeTest = (items: { op: BoolOp; k: number; bound: Sphere }[]): PTest | null => {
    if (!cull || !items.length) return null;
    if (items.some((i) => i.op === 'intersect' || !Number.isFinite(i.bound.r))) return null;
    let s = items[0].bound;
    for (let j = 1; j < items.length; j++) s = encloseSpheres(s, items[j].bound);
    const kmax = Math.max(0, ...items.map((i) => (isSmooth(i.op) ? i.k : 0)));
    const margin = 1e-5 * (s.r + Math.hypot(...s.c) + kmax) + 1e-7;
    const t: PTest = { slot: tests.length, c: s.c, r: s.r + kmax + margin, kind: testKindOf(items.map((i) => i.op)) };
    tests.push(t);
    return t;
  };

  const plan = (n: IR, fnRoot: boolean): PValue => {
    if (n.t === 'leaf') return { t: 'leaf', leaf: n, first: n.index, count: 1, bound: boundOf(n) };
    const ops: IROp[] = [];
    let x: IR = n;
    while (x.t === 'op') { ops.push(x); x = x.a; }
    ops.reverse();
    const base = plan(x, false);
    const total = countLeaves(n);
    const extract = !fnRoot && total > chunkSize;
    const fnId = extract ? fnCount++ : null;
    // operands (planned in order, so tests / k slots are allocated in program order)
    const raw = ops.map((o) => {
      const operand = plan(o.b, false);
      const kSlot = isSmooth(o.op) ? kCount++ : -1;
      return { op: o.op, k: o.k, kSlot, operand };
    });
    // chunks by leaf count
    const groups: typeof raw[] = [];
    if (total > chunkSize) {
      let cur: typeof raw = [], leavesIn = base.count;
      for (const it of raw) {
        cur.push(it);
        leavesIn += it.operand.count;
        if (leavesIn >= chunkSize) { groups.push(cur); cur = []; leavesIn = 0; }
      }
      if (cur.length) groups.push(cur);
    } else if (raw.length) groups.push(raw);
    const chunks: PChunk[] = groups.map((g) => {
      const isFn = total > chunkSize;
      const chunkTest = isFn ? makeTest(g.map((i) => ({ ...i, bound: i.operand.bound }))) : null;
      const clusters: PCluster[] = [];
      let cur: typeof raw = [];
      const flush = () => {
        if (!cur.length) return;
        const multi = cur.length > 1;
        const ctest = multi ? makeTest(cur.map((i) => ({ ...i, bound: i.operand.bound }))) : null;
        const items: PItem[] = cur.map((i) => {
          // per-operand test unless it costs as much as the operand (a lone sphere)
          const cheap = i.operand.t === 'leaf' && i.operand.leaf.kind === 'sphere';
          const test = cheap ? null : makeTest([{ ...i, bound: i.operand.bound }]);
          return { ...i, test };
        });
        clusters.push({ first: cur[0].operand.first, test: ctest, items });
        cur = [];
      };
      for (const it of g) {
        if (it.op === 'intersect') { flush(); cur.push(it); flush(); continue; }
        cur.push(it);
        if (cur.length >= clusterSize) flush();
      }
      flush();
      return { first: g[0].operand.first, fnId: isFn ? fnCount++ : null, test: chunkTest, clusters };
    });
    return { t: 'chain', base, chunks, fnId, first: base.first, count: total, bound: boundOf(n) };
  };
  const root = plan(ir, true);
  return { root, leaves, tests, kCount, fnCount, chunkSize, clusterSize, cull };
}

export function countLeaves(n: IR): number {
  return n.t === 'leaf' ? 1 : countLeaves(n.a) + countLeaves(n.b);
}

// ------------------------------------------------------------------ parameters

export const LEAF_VEC4 = 5;
const OP_CODE: Record<BoolOp, number> = { union: 0x10, intersect: 0x11, subtract: 0x12, smoothUnion: 0x13, smoothSubtract: 0x14 };
const KIND_CODE: Record<LeafKind, number> = { sphere: 1, box: 2, cylinder: 3, torus: 4, plane: 5, roundBox: 6, capsule: 7, ellipsoid: 8, roundCone: 9, roundCylinder: 10 };
/** Cull radius stored for unbounded leaves (never culled). */
const NO_CULL_RADIUS = 1e30;

/** Joining op of every leaf of a left-deep chain of leaves (null if the root is not one). */
function leafChainOps(plan: Plan): { op: BoolOp; k: number }[] | null {
  const r = plan.root;
  if (r.t === 'leaf') return [];
  if (r.base.t !== 'leaf' || r.base.leaf.index !== 0) return null;
  const out: { op: BoolOp; k: number }[] = [];
  for (const ch of r.chunks) for (const cl of ch.clusters) for (const it of cl.items) {
    if (it.operand.t !== 'leaf' || it.operand.leaf.index !== out.length + 1) return null;
    out.push({ op: it.op, k: it.k });
  }
  return out;
}

export function layoutOf(plan: Plan): ParamLayout {
  const leafOffset = 0;
  const kOffset = plan.leaves.length * LEAF_VEC4;
  const kVec = Math.ceil(plan.kCount / 4);
  const boundOffset = kOffset + kVec;
  return {
    vec4Count: Math.max(1, boundOffset + plan.tests.length),
    leafOffset, kOffset, kCount: plan.kCount, boundOffset, boundCount: plan.tests.length,
  };
}

function packPlan(plan: Plan): Float32Array {
  const L = layoutOf(plan);
  const out = new Float32Array(L.vec4Count * 4);
  for (const leaf of plan.leaves) {
    const o = (L.leafOffset + leaf.index * LEAF_VEC4) * 4;
    for (let i = 0; i < 3; i++) {
      out[o + 4 * i] = leaf.R[3 * i]; out[o + 4 * i + 1] = leaf.R[3 * i + 1]; out[o + 4 * i + 2] = leaf.R[3 * i + 2];
      out[o + 4 * i + 3] = leaf.c[i];
    }
    out.set(leaf.prm, o + 12);
    out[o + 18] = KIND_CODE[leaf.kind];
    out[o + 19] = Number.isFinite(leaf.radius) ? leaf.radius * (1 + 1e-5) + 1e-5 * Math.hypot(...leaf.c) + 1e-7 : NO_CULL_RADIUS;
  }
  const chainOps = leafChainOps(plan);
  if (chainOps) chainOps.forEach((c, j) => {
    const o = (L.leafOffset + (j + 1) * LEAF_VEC4) * 4;
    out[o + 16] = OP_CODE[c.op];
    out[o + 17] = c.k;
    if (isSmooth(c.op) && out[o + 19] !== NO_CULL_RADIUS) out[o + 19] += Math.max(c.k, 0) * (1 + 1e-5);
    if (c.op === 'intersect') out[o + 19] = NO_CULL_RADIUS;
  });
  const visit = (v: PValue) => {
    if (v.t === 'leaf') return;
    visit(v.base);
    for (const ch of v.chunks) for (const cl of ch.clusters) for (const it of cl.items) {
      if (it.kSlot >= 0) out[L.kOffset * 4 + it.kSlot] = it.k;
      visit(it.operand);
    }
  };
  visit(plan.root);
  for (const t of plan.tests) {
    const o = (L.boundOffset + t.slot) * 4;
    out[o] = t.c[0]; out[o + 1] = t.c[1]; out[o + 2] = t.c[2]; out[o + 3] = t.r;
  }
  return out;
}

// ------------------------------------------------------------------ literals / hashing

/**
 * Shortest decimal literal that round-trips to the same f32, always with a
 * '.' or exponent (valid as an f32 in WGSL and as a float in GLSL); negative
 * values are parenthesized. Throws on NaN / infinity.
 */
export function formatFloat(x: number): string {
  if (!Number.isFinite(x)) throw new CodegenError(`cannot emit non-finite literal ${x}`);
  let f = Math.fround(x);
  if (!Number.isFinite(f)) throw new CodegenError(`literal ${x} overflows f32`);
  if (Math.abs(f) < 1e-30) f = 0;
  if (f === 0) return '0.0';
  let s = '';
  for (let p = 1; p <= 9; p++) {
    s = f.toPrecision(p);
    if (Math.fround(Number(s)) === f) break;
  }
  if (s.includes('e')) s = s.replace('e+', 'e');
  else if (!s.includes('.')) s += '.0';
  return f < 0 ? `(${s})` : s;
}

/** 64-bit FNV-1a as 16 hex chars (two 32-bit lanes). */
export function hashString(s: string): string {
  let h1 = 0x811c9dc5, h2 = 0x01000193 ^ 0x5bd1e995;
  for (let i = 0; i < s.length; i++) {
    const c = s.charCodeAt(i);
    h1 = Math.imul(h1 ^ c, 0x01000193) >>> 0;
    h2 = Math.imul(h2 ^ c, 0x01000193 + 2 * 0x10000) >>> 0;
  }
  return h1.toString(16).padStart(8, '0') + h2.toString(16).padStart(8, '0');
}

/** Structure-only signature of a tree (leaf kinds, ops, shape; no numbers). */
export function structureSignature(n: SdfNode): string {
  switch (n.type) {
    case 'translate': case 'rotate': case 'scale': return structureSignature(n.child);
    case 'union': return `U(${structureSignature(n.a)},${structureSignature(n.b)})`;
    case 'intersect': return `I(${structureSignature(n.a)},${structureSignature(n.b)})`;
    case 'subtract': return `S(${structureSignature(n.a)},${structureSignature(n.b)})`;
    case 'smoothUnion': return `SU(${structureSignature(n.a)},${structureSignature(n.b)})`;
    case 'smoothSubtract': return `SS(${structureSignature(n.a)},${structureSignature(n.b)})`;
    case 'roundBox': return 'rb';
    case 'capsule': return 'ca';
    case 'ellipsoid': return 'el';
    case 'roundCone': return 'rc';
    case 'roundCylinder': return 'ry';
    default: return n.type[0] + (n.type === 'cylinder' ? 'y' : '');
  }
}

// ------------------------------------------------------------------ dialects

interface Dialect {
  lang: ShaderLanguage;
  F: string; V2: string; V3: string; V4: string; U: string;
  fn(name: string, params: [string, string][], ret: string): string;
  let(name: string, ty: string, e: string): string;
  var(name: string, ty: string, e: string): string;
  m3(R: M3): string;
  uint(n: number): string;
  struct: string[];
}

const WGSL: Dialect = {
  lang: 'wgsl', F: 'f32', V2: 'vec2f', V3: 'vec3f', V4: 'vec4f', U: 'u32',
  fn: (name, params, ret) => `fn ${name}(${params.map(([n, t]) => `${n}: ${t}`).join(', ')}) -> ${ret} {`,
  let: (n, _t, e) => `let ${n} = ${e};`,
  var: (n, t, e) => `var ${n}: ${t} = ${e};`,
  // WGSL / GLSL matrices are column-major: columns are the rows of R transposed
  m3: (R) => `mat3x3f(${[0, 3, 6, 1, 4, 7, 2, 5, 8].map((i) => formatFloat(R[i])).join(', ')})`,
  uint: (n) => `${n}u`,
  struct: ['struct MapResult {', '    d: f32,', '    owner: u32,', '    owner2: u32,', '    w: f32,', '}'],
};
const GLSL: Dialect = {
  lang: 'glsl', F: 'float', V2: 'vec2', V3: 'vec3', V4: 'vec4', U: 'uint',
  fn: (name, params, ret) => `${ret} ${name}(${params.map(([n, t]) => `${t} ${n}`).join(', ')}) {`,
  let: (n, t, e) => `${t} ${n} = ${e};`,
  var: (n, t, e) => `${t} ${n} = ${e};`,
  m3: (R) => `mat3(${[0, 3, 6, 1, 4, 7, 2, 5, 8].map((i) => formatFloat(R[i])).join(', ')})`,
  uint: (n) => `${n}u`,
  struct: ['struct MapResult {', '    float d;', '    uint owner;', '    uint owner2;', '    float w;', '};'],
};

function helperSource(D: Dialect, o: { owner: boolean; grow: CodegenOptions['grow']; buffer: boolean; boundTests: boolean; tables: boolean; P: string; kinds: Set<LeafKind> }): string[] {
  const { F, V2, V3, V4 } = D;
  const L: string[] = [];
  const fn = (name: string, params: [string, string][], ret: string, body: string[]) => {
    L.push(D.fn(name, params, ret), ...body.map((b) => '    ' + b), '}');
  };
  if (o.owner) L.push(...D.struct);
  fn('m2s_smin', [['a', F], ['b', F], ['k', F]], F, [
    'if (!(k > 0.0)) { return min(a, b); }',
    D.let('h', F, 'max(k - abs(a - b), 0.0) / k'),
    'return min(a, b) - h * h * k * 0.25;',
  ]);
  fn('m2s_box', [['q', V3], ['h', V3]], F, [
    D.let('b', V3, 'abs(q) - h'),
    `return length(max(b, ${V3}(0.0))) + min(max(b.x, max(b.y, b.z)), 0.0);`,
  ]);
  fn('m2s_cyl', [['q', V3], ['r', F], ['hh', F]], F, [
    D.let('d', V2, `${V2}(length(q.xz) - r, abs(q.y) - hh)`),
    `return min(max(d.x, d.y), 0.0) + length(max(d, ${V2}(0.0)));`,
  ]);
  fn('m2s_torus', [['q', V3], ['R', F], ['r', F]], F, [
    `return length(${V2}(length(q.xz) - R, q.y)) - r;`,
  ]);
  // helpers of the newer leaf kinds only when used (keeps older shaders byte-identical)
  if (o.kinds.has('capsule')) {
    fn('m2s_capsule', [['q', V3], ['r', F], ['hh', F]], F, [
      `return length(${V3}(q.x, max(abs(q.y) - hh, 0.0), q.z)) - r;`,
    ]);
  }
  if (o.kinds.has('ellipsoid')) {
    // k0 (k0 - 1) / k1 clamped to >= -min(r) (src/rpn/math.ts primEllipsoid)
    fn('m2s_ellipsoid', [['q', V3], ['r', V3]], F, [
      D.let('u', V3, 'q / r'),
      D.let('k0', F, 'length(u)'),
      D.let('k1', F, 'length(u / r)'),
      D.let('m', F, '-min(r.x, min(r.y, r.z))'),
      'if (!(k1 > 0.0)) { return m; }',
      'return max(k0 * (k0 - 1.0) / k1, m);',
    ]);
  }
  if (o.kinds.has('roundCone')) {
    // src/rpn/math.ts primRoundCone (exact; one sphere when it contains the other)
    fn('m2s_rcone', [['q', V3], ['r1', F], ['r2', F], ['hh', F]], F, [
      D.let('h', F, '2.0 * hh'),
      D.let('x', F, 'length(q.xz)'),
      D.let('y', F, 'q.y + hh'),
      D.let('b', F, '(r1 - r2) / h'),
      `if (!(abs(b) < 1.0)) { return min(length(${V2}(x, y)) - r1, length(${V2}(x, y - h)) - r2); }`,
      D.let('a', F, 'sqrt(1.0 - b * b)'),
      D.let('k', F, 'a * y - b * x'),
      `if (k < 0.0) { return length(${V2}(x, y)) - r1; }`,
      `if (k > a * h) { return length(${V2}(x, y - h)) - r2; }`,
      'return a * x + b * y - r1;',
    ]);
  }
  if (o.buffer || o.tables) {
    fn('m2s_xf', [['p', V3], ['a', V4], ['b', V4], ['c', V4]], V3, [
      D.let('d', V3, `p - ${V3}(a.w, b.w, c.w)`),
      `return ${V3}(dot(a.xyz, d), dot(b.xyz, d), dot(c.xyz, d));`,
    ]);
    if (o.boundTests && o.buffer) fn('m2s_lb', [['p', V3], ['s', V4]], F, ['return length(p - s.xyz) - s.w;']);
  }
  if (o.grow) {
    fn('m2s_grow', [['i', D.lang === 'wgsl' ? 'i32' : 'int']], F, [
      `if (i == ${o.grow.prim}) { return clamp(${o.grow.amount}, 1e-3, 1.0); }`,
      'return 1.0;',
    ]);
  }
  if (o.tables) {
    // Leaf i from the table (kind switch); see ParamLayout.leafOffset
    const P = o.P, U = D.U, toU = (e: string) => (D.lang === 'wgsl' ? `u32(${e})` : `uint(${e})`);
    const cases: [number, string][] = [
      [1, 'return length(q) - k.x * g;'],
      [2, 'return m2s_box(q, k.xyz * g);'],
      [3, 'return m2s_cyl(q, k.x * g, k.y * g);'],
      [4, 'return m2s_torus(q, k.x * g, k.y * g);'],
    ];
    if (o.kinds.has('roundBox')) cases.push([6, 'return m2s_box(q, k.xyz * g) - k.w * g;']);
    if (o.kinds.has('capsule')) cases.push([7, 'return m2s_capsule(q, k.x * g, k.y * g);']);
    if (o.kinds.has('ellipsoid')) cases.push([8, 'return m2s_ellipsoid(q, k.xyz * g);']);
    if (o.kinds.has('roundCone')) cases.push([9, 'return m2s_rcone(q, k.x * g, k.y * g, k.z * g);']);
    if (o.kinds.has('roundCylinder')) cases.push([10, 'return m2s_cyl(q, k.x * g, k.y * g) - k.z * g;']);
    const sw = D.lang === 'wgsl'
      ? [`switch (${toU(`${P}[o + 4u].z`)}) {`, ...cases.map(([c, r]) => `    case ${c}u: { ${r} }`), '    default: { return dot(q, k.xyz) - k.w * g; }', '}']
      : [`switch (${toU(`${P}[o + 4u].z`)}) {`, ...cases.map(([c, r]) => `    case ${c}u: ${r}`), '    default: return dot(q, k.xyz) - k.w * g;', '}', 'return 1e9;'];
    fn('m2s_leaf_at', [['p', V3], ['i', U]], F, [
      D.let('o', U, `i * ${LEAF_VEC4}u`),
      D.let('q', V3, `m2s_xf(p, ${P}[o], ${P}[o + 1u], ${P}[o + 2u])`),
      D.let('k', V4, `${P}[o + 3u]`),
      D.let('g', F, o.grow ? `m2s_grow(${D.lang === 'wgsl' ? 'i32(i)' : 'int(i)'})` : '1.0'),
      ...sw,
    ]);
  }
  if (o.owner) {
    const R = 'MapResult';
    fn('m2s_ou', [['a', R], ['b', R]], R, ['if (b.d < a.d) { return b; }', 'return a;']);
    fn('m2s_oi', [['a', R], ['b', R]], R, ['if (b.d > a.d) { return b; }', 'return a;']);
    fn('m2s_os', [['a', R], ['b', R]], R, [`if (-b.d > a.d) { return ${R}(-b.d, b.owner, b.owner2, b.w); }`, 'return a;']);
    fn('m2s_blend', [['win', R], ['lose', R], ['d', F], ['k', F], ['gap', F]], R, [
      D.var('r', R, `${R}(d, win.owner, win.owner2, win.w)`),
      'if (k > 0.0) {',
      '    ' + D.let('h', F, 'max(k - gap, 0.0) / k'),
      '    if (h > 0.0) { r.owner2 = lose.owner; r.w = 0.5 * smoothstep(0.5, 1.0, h); }',
      '}',
      'return r;',
    ]);
    fn('m2s_osu', [['a', R], ['b', R], ['k', F]], R, [
      D.let('d', F, 'm2s_smin(a.d, b.d, k)'),
      'if (b.d < a.d) { return m2s_blend(b, a, d, k, abs(a.d - b.d)); }',
      'return m2s_blend(a, b, d, k, abs(a.d - b.d));',
    ]);
    fn('m2s_oss', [['a', R], ['b', R], ['k', F]], R, [
      D.let('d', F, '-m2s_smin(-a.d, b.d, k)'),
      'if (-b.d > a.d) { return m2s_blend(b, a, d, k, abs(a.d + b.d)); }',
      'return m2s_blend(a, b, d, k, abs(a.d + b.d));',
    ]);
  }
  return L;
}

// ------------------------------------------------------------------ emitter

type Mode = 'd' | 'o';

/** Compile an SDF tree to shader source. */
export function compileSdf(tree: SdfNode, options: CodegenOptions = {}): CompiledSdf {
  const language = options.language ?? 'wgsl';
  const D = language === 'wgsl' ? WGSL : GLSL;
  const mode: ParamMode = options.params ?? 'inline';
  const buffer = mode === 'buffer';
  const P = options.paramsName ?? 'm2s_params';
  const owner = options.owner !== false;
  const withPrim = options.prim ?? owner;
  const tables = options.tables ?? buffer;
  const grow = options.grow || false;
  const vis = options.visible || null;
  const NAME = options.name ?? 'map';
  const { ir, leaves } = lowerTree(tree);
  const plan = buildPlan(ir, leaves, options);
  const layout = layoutOf(plan);
  const { F, V3 } = D;
  const T = (m: Mode) => (m === 'd' ? F : 'MapResult');
  const fnName = (m: Mode, kind: 's' | 'c', id: number) => `${NAME}${m === 'o' ? '_owner' : ''}_${kind}${id}`;
  const slot = (i: number) => `${P}[${i}]`;
  const fns: string[] = [];
  let tmp = 0;

  const kExpr = (it: PItem) => (buffer ? `${slot(layout.kOffset + (it.kSlot >> 2))}.${'xyzw'[it.kSlot & 3]}` : formatFloat(it.k));
  const lbExpr = (t: PTest) => (buffer
    ? `m2s_lb(p, ${slot(layout.boundOffset + t.slot)})`
    : `length(p - ${V3}(${t.c.map(formatFloat).join(', ')})) - ${formatFloat(t.r)}`);
  const thr = (t: PTest, acc: string) => (t.kind === 'u' ? acc : t.kind === 's' ? `-${acc}` : `abs(${acc})`);
  const visCond = (first: number) => (vis ? `${D.uint(first)} < ${vis}` : null);
  const cond = (parts: (string | null)[]) => parts.filter(Boolean).join(' && ');

  const emitLeafValue = (leaf: IRLeaf, out: string[], ind: string): string => {
    const i = leaf.index;
    const q = `q${i}`;
    let pt: string;
    if (buffer) {
      const o = layout.leafOffset + i * LEAF_VEC4;
      pt = `m2s_xf(p, ${slot(o)}, ${slot(o + 1)}, ${slot(o + 2)})`;
    } else {
      const ident = leaf.R.every((v, j) => Math.abs(v - ID3[j]) < 1e-12);
      const zero = leaf.c.every((v) => v === 0);
      const cv = `${V3}(${leaf.c.map(formatFloat).join(', ')})`;
      pt = ident ? (zero ? 'p' : `p - ${cv}`) : `${D.m3(leaf.R)} * ${zero ? 'p' : `(p - ${cv})`}`;
    }
    out.push(ind + D.let(q, V3, pt));
    const g = grow ? `g${i}` : null;
    if (g) out.push(ind + D.let(g, F, `m2s_grow(${i})`));
    const pr = buffer ? `${slot(layout.leafOffset + i * LEAF_VEC4 + 3)}` : null;
    const sc = (e: string) => (g ? `${e} * ${g}` : e);
    const num = (j: number) => (pr ? `${pr}.${'xyzw'[j]}` : formatFloat(leaf.prm[j]));
    let e: string;
    switch (leaf.kind) {
      case 'sphere': e = `length(${q}) - ${sc(num(0))}`; break;
      case 'box': e = `m2s_box(${q}, ${sc(pr ? `${pr}.xyz` : `${V3}(${num(0)}, ${num(1)}, ${num(2)})`)})`; break;
      case 'cylinder': e = `m2s_cyl(${q}, ${sc(num(0))}, ${sc(num(1))})`; break;
      case 'torus': e = `m2s_torus(${q}, ${sc(num(0))}, ${sc(num(1))})`; break;
      case 'plane': e = `dot(${q}, ${pr ? `${pr}.xyz` : `${V3}(${num(0)}, ${num(1)}, ${num(2)})`}) - ${sc(num(3))}`; break;
      case 'roundBox': e = `m2s_box(${q}, ${sc(pr ? `${pr}.xyz` : `${V3}(${num(0)}, ${num(1)}, ${num(2)})`)}) - ${sc(num(3))}`; break;
      case 'capsule': e = `m2s_capsule(${q}, ${sc(num(0))}, ${sc(num(1))})`; break;
      case 'ellipsoid': e = `m2s_ellipsoid(${q}, ${sc(pr ? `${pr}.xyz` : `${V3}(${num(0)}, ${num(1)}, ${num(2)})`)})`; break;
      case 'roundCone': e = `m2s_rcone(${q}, ${sc(num(0))}, ${sc(num(1))}, ${sc(num(2))})`; break;
      case 'roundCylinder': e = `m2s_cyl(${q}, ${sc(num(0))}, ${sc(num(1))}) - ${sc(num(2))}`; break;
    }
    const d = `d${i}`;
    out.push(ind + D.let(d, F, e));
    return d;
  };

  const emitValue = (v: PValue, m: Mode, out: string[], ind: string): string => {
    if (v.t === 'leaf') {
      const d = emitLeafValue(v.leaf, out, ind);
      if (m === 'd') return d;
      const r = `r${v.leaf.index}`;
      out.push(ind + D.let(r, 'MapResult', `MapResult(${d}, ${D.uint(v.leaf.index)}, ${D.uint(v.leaf.index)}, 0.0)`));
      return r;
    }
    if (v.fnId !== null) {
      ensureChainFn(v, m);
      const t = `t${tmp++}`;
      out.push(ind + D.let(t, T(m), `${fnName(m, 's', v.fnId)}(p)`));
      return t;
    }
    return emitChain(v, m, out, ind);
  };

  const combine = (it: PItem, m: Mode, acc: string, b: string): string => {
    if (m === 'd') {
      switch (it.op) {
        case 'union': return `min(${acc}, ${b})`;
        case 'intersect': return `max(${acc}, ${b})`;
        case 'subtract': return `max(${acc}, -${b})`;
        case 'smoothUnion': return !buffer && !(it.k > 0) ? `min(${acc}, ${b})` : `m2s_smin(${acc}, ${b}, ${kExpr(it)})`;
        case 'smoothSubtract': return !buffer && !(it.k > 0) ? `max(${acc}, -${b})` : `-m2s_smin(-${acc}, ${b}, ${kExpr(it)})`;
      }
    }
    switch (it.op) {
      case 'union': return `m2s_ou(${acc}, ${b})`;
      case 'intersect': return `m2s_oi(${acc}, ${b})`;
      case 'subtract': return `m2s_os(${acc}, ${b})`;
      case 'smoothUnion': return !buffer && !(it.k > 0) ? `m2s_ou(${acc}, ${b})` : `m2s_osu(${acc}, ${b}, ${kExpr(it)})`;
      case 'smoothSubtract': return !buffer && !(it.k > 0) ? `m2s_os(${acc}, ${b})` : `m2s_oss(${acc}, ${b}, ${kExpr(it)})`;
    }
  };

  const emitClusters = (ch: PChunk, m: Mode, acc: string, out: string[], ind: string) => {
    const accD = m === 'd' ? acc : `${acc}.d`;
    for (const cl of ch.clusters) {
      const cc = cond([cl.items.length > 1 ? visCond(cl.first) : null, cl.test ? `${lbExpr(cl.test)} < ${thr(cl.test, accD)}` : null]);
      let ind2 = ind;
      if (cc) { out.push(`${ind}if (${cc}) {`); ind2 = ind + '    '; }
      for (const it of cl.items) {
        const ic = cond([visCond(it.operand.first), it.test ? `${lbExpr(it.test)} < ${thr(it.test, accD)}` : null]);
        out.push(ic ? `${ind2}if (${ic}) {` : `${ind2}{`);
        const b = emitValue(it.operand, m, out, ind2 + '    ');
        out.push(`${ind2}    ${acc} = ${combine(it, m, acc, b)};`);
        out.push(`${ind2}}`);
      }
      if (cc) out.push(`${ind}}`);
    }
  };

  const emitChain = (v: PChain, m: Mode, out: string[], ind: string): string => {
    const base = emitValue(v.base, m, out, ind);
    const acc = `a${tmp++}`;
    out.push(ind + D.var(acc, T(m), base));
    for (const ch of v.chunks) {
      if (ch.fnId !== null) {
        ensureChunkFn(ch, m);
        out.push(`${ind}${acc} = ${fnName(m, 'c', ch.fnId)}(p, ${acc});`);
      } else emitClusters(ch, m, acc, out, ind);
    }
    return acc;
  };

  const done = new Set<string>();
  const ensureChunkFn = (ch: PChunk, m: Mode) => {
    const name = fnName(m, 'c', ch.fnId!);
    if (done.has(name)) return;
    done.add(name);
    const body: string[] = [];
    const accIn = m === 'd' ? 'acc_in' : 'acc_in.d';
    const early = cond([vis ? `${D.uint(ch.first)} >= ${vis}` : null]);
    if (early) body.push(`    if (${early}) { return acc_in; }`);
    if (ch.test) body.push(`    if (${lbExpr(ch.test)} >= ${thr(ch.test, accIn)}) { return acc_in; }`);
    body.push('    ' + D.var('acc', T(m), 'acc_in'));
    emitClusters(ch, m, 'acc', body, '    ');
    body.push('    return acc;');
    fns.push([D.fn(name, [['p', V3], ['acc_in', T(m)]], T(m)), ...body, '}'].join('\n'));
  };
  const ensureChainFn = (v: PChain, m: Mode) => {
    const name = fnName(m, 's', v.fnId!);
    if (done.has(name)) return;
    done.add(name);
    const body: string[] = [];
    const r = emitChain(v, m, body, '    ');
    fns.push([D.fn(name, [['p', V3]], T(m)), ...body, `    return ${r};`, '}'].join('\n'));
  };
  const emitEntry = (m: Mode, name: string) => {
    const body: string[] = [];
    const r = emitValue(plan.root, m, body, '    ');
    fns.push([D.fn(name, [['p', V3]], T(m)), ...body, `    return ${r};`, '}'].join('\n'));
  };

  emitEntry('d', NAME);
  const chainOps = tables ? leafChainOps(plan) : null;
  if (owner && chainOps && chainOps.length) {
    // table-driven owner pass over a left-deep chain of leaves (exact culling per leaf)
    const n = leaves.length, U = D.U, toU = (e: string) => (D.lang === 'wgsl' ? `u32(${e})` : `uint(${e})`);
    const cs = (c: number, e: string) => (D.lang === 'wgsl' ? `        case ${c}u: { ${e} }` : `        case ${c}u: ${e} break;`);
    const body = [
      '    ' + D.var('acc', 'MapResult', `MapResult(m2s_leaf_at(p, 0u), 0u, 0u, 0.0)`),
      '    ' + D.let('n', U, vis ? `min(${D.uint(n)}, ${vis})` : D.uint(n)),
      D.lang === 'wgsl' ? '    for (var i = 1u; i < n; i++) {' : '    for (uint i = 1u; i < n; i++) {',
      '        ' + D.let('o', U, `i * ${LEAF_VEC4}u`),
      '        ' + D.let('m', D.V4, `${P}[o + 4u]`),
      '        ' + D.let('op', U, toU('m.x')),
      `        ${D.let('lb', F, `length(p - ${V3}(${P}[o].w, ${P}[o + 1u].w, ${P}[o + 2u].w)) - m.w`)}`,
      `        if (op != 17u && lb >= ${D.lang === 'wgsl' ? 'select(acc.d, -acc.d, op == 18u || op == 20u)' : '((op == 18u || op == 20u) ? -acc.d : acc.d)'}) { continue; }`,
      '        ' + D.let('b', 'MapResult', 'MapResult(m2s_leaf_at(p, i), i, i, 0.0)'),
      '        switch (op) {',
      cs(16, 'acc = m2s_ou(acc, b);'),
      cs(17, 'acc = m2s_oi(acc, b);'),
      cs(18, 'acc = m2s_os(acc, b);'),
      cs(19, 'acc = m2s_osu(acc, b, m.y);'),
      D.lang === 'wgsl' ? '        default: { acc = m2s_oss(acc, b, m.y); }' : '        default: acc = m2s_oss(acc, b, m.y); break;',
      '        }',
      '    }',
      '    return acc;',
    ];
    fns.push([D.fn(`${NAME}_owner`, [['p', V3]], 'MapResult'), ...body, '}'].join('\n'));
  } else if (owner) emitEntry('o', `${NAME}_owner`);
  if (withPrim && tables) {
    const body = [`    if (i >= ${D.uint(leaves.length)}${vis ? ` || i >= ${vis}` : ''}) { return 1e9; }`, '    return m2s_leaf_at(p, i);'];
    fns.push([D.fn(`${NAME}_prim`, [['p', V3], ['i', D.U]], F), ...body, '}'].join('\n'));
  } else if (withPrim) {
    // map_prim: one primitive alone (switch, split into chunkSize pieces)
    const emitCases = (from: number, to: number, ind: string, out: string[]) => {
      out.push(`${ind}switch (i) {`);
      for (let j = from; j < to; j++) {
        out.push(`${ind}    case ${D.uint(j)}: {`);
        const d = emitLeafValue(leaves[j], out, ind + '        ');
        out.push(`${ind}        return ${d};`, `${ind}    }`);
      }
      out.push(`${ind}    default: { return 1e9; }`, `${ind}}`);
    };
    const name = `${NAME}_prim`;
    const body: string[] = [];
    if (vis) body.push(`    if (i >= ${vis}) { return 1e9; }`);
    const n = leaves.length, cs = plan.chunkSize;
    if (n > cs) {
      for (let s = 0, c = 0; s < n; s += cs, c++) {
        const sub: string[] = [];
        emitCases(s, Math.min(n, s + cs), '    ', sub);
        if (D.lang === 'glsl') sub.push('    return 1e9;');
        fns.push([D.fn(`${name}_c${c}`, [['p', V3], ['i', D.U]], F), ...sub, '}'].join('\n'));
        body.push(`    if (i < ${D.uint(Math.min(n, s + cs))}) { return ${name}_c${c}(p, i); }`);
      }
      body.push('    return 1e9;');
    } else {
      emitCases(0, n, '    ', body);
      if (D.lang === 'glsl') body.push('    return 1e9;');
    }
    fns.push([D.fn(name, [['p', V3], ['i', D.U]], F), ...body, '}'].join('\n'));
  }

  const boundTests = plan.tests.length > 0;
  const header: string[] = [
    `// Generated by mesh2sdf codegen: ${leaves.length} primitives, ${plan.tests.length} cull tests, ${mode} parameters.`,
  ];
  if ((buffer || tables) && options.declareParams) {
    const dp = options.declareParams === true ? { group: 0, binding: 0 } : options.declareParams;
    header.push(D.lang === 'wgsl'
      ? `@group(${dp.group}) @binding(${dp.binding}) var<storage, read> ${P}: array<vec4f>;`
      : `uniform vec4 ${P}[${layout.vec4Count}];`);
  }
  const helpers = helperSource(D, { owner, grow, buffer, boundTests, tables, P, kinds: new Set(leaves.map((l) => l.kind)) });
  const source = [...header, ...helpers, '', fns.join('\n\n'), ''].join('\n');
  const optKey = JSON.stringify({ language, mode, P, owner, withPrim, grow, vis, NAME, tables, cull: plan.cull, cs: plan.chunkSize, cl: plan.clusterSize, dp: options.declareParams ?? false });
  const key = buffer ? hashString(optKey + '|' + structureSignature(tree)) : hashString(source);
  return {
    language, mode, source, ownerCount: leaves.length, paramLayout: layout,
    params: buffer || tables ? packPlan(plan) : null,
    key,
    entry: { map: NAME, owner: owner ? `${NAME}_owner` : null, prim: withPrim ? `${NAME}_prim` : null },
    stats: { leaves: leaves.length, functions: fns.length, cullTests: plan.tests.length, lines: source.split('\n').length },
    plan,
  };
}

export function compileToWGSL(tree: SdfNode, opts: Omit<CodegenOptions, 'language'> = {}): CompiledSdf {
  return compileSdf(tree, { ...opts, language: 'wgsl' });
}
export function compileToGLSL(tree: SdfNode, opts: Omit<CodegenOptions, 'language'> = {}): CompiledSdf {
  return compileSdf(tree, { ...opts, language: 'glsl' });
}

/**
 * Parameters of `tree` for a buffer-mode program compiled from a tree with the
 * same structure (throws if the structure differs). Upload with writeBuffer;
 * no recompile is needed.
 */
export function packParams(tree: SdfNode, compiled: CompiledSdf): Float32Array {
  const { ir, leaves } = lowerTree(tree);
  const plan = buildPlan(ir, leaves, { cull: compiled.plan.cull, clusterSize: compiled.plan.clusterSize, chunkSize: compiled.plan.chunkSize });
  const a = layoutOf(plan), b = compiled.paramLayout;
  if (leaves.length !== compiled.ownerCount || a.vec4Count !== b.vec4Count || a.kCount !== b.kCount || a.boundCount !== b.boundCount) {
    throw new CodegenError('packParams: tree structure differs from the compiled program');
  }
  return packPlan(plan);
}

// ------------------------------------------------------------------ CPU mirror

export interface PlanSample { d: number; owner: number; owner2: number; w: number }
export interface PlanEvalOptions {
  growPrimitive?: number;
  growAmount?: number;
  /** Visible primitive count (prefix), default all */
  visible?: number;
  /** Disable culling (evaluate every operand) */
  noCull?: boolean;
  /** Incremented per operand / cluster / chunk skipped by culling */
  stats?: { culled: number; leafEvals: number };
}

const smin = (a: number, b: number, k: number) => {
  if (!(k > 0)) return Math.min(a, b);
  const h = Math.max(k - Math.abs(a - b), 0) / k;
  return Math.min(a, b) - h * h * k * 0.25;
};
const smoothstep = (e0: number, e1: number, x: number) => {
  const t = Math.min(1, Math.max(0, (x - e0) / (e1 - e0)));
  return t * t * (3 - 2 * t);
};

/** World distance of one leaf (with grow), mirroring the generated leaf code. */
export function evaluateLeaf(leaf: IRLeaf, p: V3, g = 1): number {
  const d: V3 = [p[0] - leaf.c[0], p[1] - leaf.c[1], p[2] - leaf.c[2]];
  const q = mulv(leaf.R, d);
  const [a, b, c, e] = leaf.prm;
  switch (leaf.kind) {
    case 'sphere': return Math.hypot(q[0], q[1], q[2]) - a * g;
    case 'box': {
      const x = Math.abs(q[0]) - a * g, y = Math.abs(q[1]) - b * g, z = Math.abs(q[2]) - c * g;
      return Math.hypot(Math.max(x, 0), Math.max(y, 0), Math.max(z, 0)) + Math.min(Math.max(x, y, z), 0);
    }
    case 'cylinder': {
      const dx = Math.hypot(q[0], q[2]) - a * g, dy = Math.abs(q[1]) - b * g;
      return Math.min(Math.max(dx, dy), 0) + Math.hypot(Math.max(dx, 0), Math.max(dy, 0));
    }
    case 'torus': return Math.hypot(Math.hypot(q[0], q[2]) - a * g, q[1]) - b * g;
    case 'plane': return q[0] * a + q[1] * b + q[2] * c - e * g;
    case 'roundBox': return primRoundBox(q, [a * g, b * g, c * g], e * g);
    case 'capsule': return primCapsule(q, a * g, b * g);
    case 'ellipsoid': return primEllipsoid(q, [a * g, b * g, c * g]);
    case 'roundCone': return primRoundCone(q, a * g, b * g, c * g);
    case 'roundCylinder': return primRoundCylinder(q, a * g, b * g, c * g);
  }
}

/** Float64 evaluation of a compiled plan including its culling (tests the culling logic in Node). */
export function evaluatePlan(plan: Plan, p: V3, opts: PlanEvalOptions = {}): PlanSample {
  const gp = opts.growPrimitive ?? -1;
  const ga = Math.min(1, Math.max(opts.growAmount ?? 1, 1e-3));
  const visible = opts.visible ?? Infinity;
  const cull = !opts.noCull;
  const st = opts.stats;
  const lb = (t: PTest) => dist3(p, t.c) - t.r;
  const thr = (t: PTest, d: number) => (t.kind === 'u' ? d : t.kind === 's' ? -d : Math.abs(d));
  const pass = (t: PTest | null, d: number) => {
    if (!t || !cull) return true;
    const ok = lb(t) < thr(t, d);
    if (!ok && st) st.culled++;
    return ok;
  };
  const value = (v: PValue): PlanSample => {
    if (v.t === 'leaf') {
      if (st) st.leafEvals++;
      const d = evaluateLeaf(v.leaf, p, v.leaf.index === gp ? ga : 1);
      return { d, owner: v.leaf.index, owner2: v.leaf.index, w: 0 };
    }
    let acc = value(v.base);
    for (const ch of v.chunks) {
      if (ch.fnId !== null && ch.first >= visible) continue;
      if (ch.fnId !== null && !pass(ch.test, acc.d)) continue;
      for (const cl of ch.clusters) {
        if (cl.items.length > 1 && cl.first >= visible) continue;
        if (!pass(cl.test, acc.d)) continue;
        for (const it of cl.items) {
          if (it.operand.first >= visible) continue;
          if (!pass(it.test, acc.d)) continue;
          acc = combineSample(it.op, it.k, acc, value(it.operand));
        }
      }
    }
    return acc;
  };
  return value(plan.root);
}

/** Owner rules of raymarch.wgsl sdf() (see src/viz/raymarch-cpu.ts). */
export function combineSample(op: BoolOp, k: number, a: PlanSample, b: PlanSample): PlanSample {
  const blend = (win: PlanSample, lose: PlanSample, d: number, gap: number): PlanSample => {
    const r = { d, owner: win.owner, owner2: win.owner2, w: win.w };
    if (k > 0) {
      const h = Math.max(k - gap, 0) / k;
      if (h > 0) { r.owner2 = lose.owner; r.w = 0.5 * smoothstep(0.5, 1, h); }
    }
    return r;
  };
  switch (op) {
    case 'union': return b.d < a.d ? b : a;
    case 'intersect': return b.d > a.d ? b : a;
    case 'subtract': return -b.d > a.d ? { ...b, d: -b.d } : a;
    case 'smoothUnion': {
      const d = smin(a.d, b.d, k);
      return b.d < a.d ? blend(b, a, d, Math.abs(a.d - b.d)) : blend(a, b, d, Math.abs(a.d - b.d));
    }
    case 'smoothSubtract': {
      const d = -smin(-a.d, b.d, k);
      return -b.d > a.d ? blend(b, a, d, Math.abs(a.d + b.d)) : blend(a, b, d, Math.abs(a.d + b.d));
    }
  }
}
