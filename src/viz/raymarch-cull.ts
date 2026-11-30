/**
 * Spatial culling for the RPN sphere tracer (raymarch.wgsl / raymarch-grid.wgsl).
 *
 * A uniform res^3 grid of cubic cells covers the ray clip box (plus a margin).
 * For every cell the builder runs an *interval* version of the interpreter
 * over the cell and records:
 *   - a bitmask over the program's instructions (`words` u32 per cell): the
 *     sub-program that must be interpreted for points inside the cell, and
 *   - [lo, hi]: bounds of the program's value over the cell.
 * The shader then interprets only the instructions whose bit is set (same
 * order, same arithmetic) and, for distance-only queries, returns `lo`
 * directly in cells with lo >= farThreshold.
 *
 * INTERVALS. Every leaf SDF here (sphere, box, cylinder, torus, rounded box,
 * capsule, round cone, rounded cylinder, unit plane; programs with an ellipsoid, whose estimate is not
 * 1-Lipschitz, are not flattened and take the fallback) is 1-Lipschitz in its local frame, so with c = cell centre and
 * r = half-diagonal of the cell, for every p in the cell
 *     f_leaf(p) in [f_leaf(c) - r / S, f_leaf(c) + r / S]
 * where S is the product of enclosing SCALE factors (local coordinates are
 * world / S; translate and rotate are isometries). The grow-in scaling
 * gs * f(p / gs) is still 1-Lipschitz. Binary ops are monotone in each operand
 * (min, max, -x and the polynomial smooth min, whose partial derivatives are
 * in [0, 1]), so intervals propagate as
 *     union        [min(al, bl), min(ah, bh)]
 *     intersect    [max(al, bl), max(ah, bh)]
 *     subtract     [max(al, -bh), max(ah, -bl)]
 *     smoothUnion  [smin(al, bl, k), smin(ah, bh, k)]
 *     smoothSub    [-smin(-al, bh, k), -smin(-ah, bl, k)]
 * and POP_XFORM multiplies the interval by its (positive) scale factor.
 * By induction the interval of every stack value contains its exact value
 * at every point of the cell.
 *
 * PRUNING (exact, not approximate). At a binary op, if one operand provably
 * wins everywhere in the cell, the other operand's instructions and the op
 * itself are dropped. With margin m >= 0 (absorbs float32 rounding):
 *     union / smoothUnion(k):     drop b if bl >= ah + k + m; drop a if al >= bh + k + m
 *     intersect:                  drop b if al >= bh + m;     drop a if bl >= ah + m
 *     subtract / smoothSub(k):    drop b if al >= -bl + k + m (a minus b == a); never drop a
 * (k = 0 for the plain ops.) For smooth ops |a - b| >= k makes the
 * polynomial blend term exactly zero, so smin == min bit for bit; the owner
 * rules in raymarch.wgsl pick the same operand (strict comparisons agree
 * with the pruning direction), and the fillet colour blend weight is zero
 * too. Hence, for every point in a cell, interpreting the kept instructions
 * gives the same distance, owner, secondary owner and blend as the full
 * program. Dropping a contiguous postfix range (a subtree, including any
 * transform scopes wrapping it) plus its op keeps the program well formed,
 * since the surviving operand is left in the op's stack slot. `subtract`
 * cannot drop `a` (the result would need a negation instruction).
 *
 * FAR CELLS. Distance-only queries (march, normals, shadows, AO, ground
 * contact) in a cell with lo >= farThreshold return lo instead of the exact
 * value: lo <= f there, so sphere tracing stays conservative, and every
 * consumer that sees such a value saturates (raymarch-view picks
 * farThreshold = 0.5 scene radii: soft-shadow step clamp 0.25 R, shadow term
 * 10 d / t >= 1 for t <= 5 R, contact shading fades out at 0.35 R, AO probes
 * are within 0.2 R of the surface so never land in far cells). Owner
 * lookups always use the exact masked program.
 *
 * FALLBACK. Programs containing an opcode the builder does not know (or a
 * malformed program) give every cell the full mask and lo = -inf, which
 * degrades to plain interpretation. Points outside the grid are interpreted
 * with the full program.
 *
 * This module is the float64 CPU mirror of raymarch-grid.wgsl (used by tests
 * and to document the algorithm); RaymarchView builds the grid on the GPU
 * every time the program or grow state changes (one compute dispatch).
 */

import type { BoundingBox } from '../mesh/types';
import type { EncodedRPN } from '../rpn/encode';
import { INSTRUCTION_FLOATS, LAST_LEAF_OP, MAX_STACK_DEPTH, Op } from '../rpn/opcodes';
import { evaluateLeafOp } from '../rpn/evaluate';
import { rotateInv, smoothMin, smoothSubtract, type V3 } from '../rpn/math';

export const NO_LEAF = 0xffffffff;

function codeOf(program: EncodedRPN | Float32Array): { code: Float32Array; n: number } {
  return program instanceof Float32Array
    ? { code: program, n: Math.floor(program.length / INSTRUCTION_FLOATS) }
    : { code: program.data, n: program.count };
}

/** Instructions before END (the part the interpreters run). */
export function programLength(program: EncodedRPN | Float32Array): number {
  const { code, n } = codeOf(program);
  for (let i = 0; i < n; i++) if (code[i * INSTRUCTION_FLOATS] === Op.END) return i;
  return n;
}

/** Leaf ordinal of every instruction (NO_LEAF for non-leaves), for `length` instructions. */
export function leafOrdinals(program: EncodedRPN | Float32Array, length = programLength(program)): Uint32Array {
  const { code } = codeOf(program);
  const out = new Uint32Array(length).fill(NO_LEAF);
  let leaf = 0;
  for (let i = 0; i < length; i++) {
    const op = code[i * INSTRUCTION_FLOATS];
    if (op >= Op.SPHERE && op <= LAST_LEAF_OP) out[i] = leaf++;
  }
  return out;
}

export interface GridLayout {
  /** Grid corner (world) */
  min: V3;
  /** Cubic cell edge length */
  cell: number;
  /** Cells per axis */
  res: number;
}

/**
 * Cubic grid around `bounds` (centred on it, edge = largest extent + 2 margin).
 * `margin` lets probes slightly outside the clip box (AO, shadows) stay on the grid.
 */
export function gridLayout(bounds: BoundingBox, res: number, margin = 0): GridLayout {
  const ext = Math.max(bounds.max.x - bounds.min.x, bounds.max.y - bounds.min.y, bounds.max.z - bounds.min.z) + 2 * margin;
  const c: V3 = [(bounds.min.x + bounds.max.x) / 2, (bounds.min.y + bounds.max.y) / 2, (bounds.min.z + bounds.max.z) / 2];
  const size = ext > 0 ? ext : 1;
  return { min: [c[0] - size / 2, c[1] - size / 2, c[2] - size / 2], cell: size / res, res };
}

export interface GrowState {
  /** First / last primitive ordinal drawn scaled about its local origin */
  first: number;
  last: number;
  amount: number;
}

/**
 * FLATTENED PROGRAMS. Transform scopes are folded into the leaves: every leaf
 * carries its composed world -> local affine map (p_local = A p + t) and the
 * product S of its enclosing SCALE factors, and every value is kept in world
 * units (leaf value = S * f_leaf(p_local)); binary ops get their smooth
 * width converted to world units (k * S at the op). min, max, negation and
 * the polynomial smooth min are positively homogeneous
 * (smin(S a, S b, S k) = S smin(a, b, k)), so the result equals the
 * bracketed program's (POP_XFORM's multiply is distributed onto the leaves),
 * owners included (comparisons are scale invariant). The flat program is a
 * plain postfix stream of leaves and binary ops: no transform stack.
 *
 * Record layout, FLAT_FLOATS = 20 floats (5 vec4) per instruction:
 *   v0 [op, p0, p1, p2]      binary ops: [op, k_world, 0, 0]
 *   v1 [p3, S, ordinal, 0]
 *   v2..v4 rows of [A | t]   (p_local.x = dot(v2.xyz, p) + v2.w, ...)
 */
export const FLAT_FLOATS = 20;

export interface FlatProgram {
  data: Float32Array;
  count: number;
  /** Primitive count */
  leaves: number;
}

type Affine = { A: number[]; t: V3; S: number };

/** Flatten a valid program of known opcodes; null when that is not possible (unknown opcode, malformed). */
export function flattenProgram(program: EncodedRPN | Float32Array): FlatProgram | null {
  const { code } = codeOf(program);
  const length = programLength(program);
  const out: number[] = [];
  const stack: Affine[] = [];
  let cur: Affine = { A: [1, 0, 0, 0, 1, 0, 0, 0, 1], t: [0, 0, 0], S: 1 };
  let depth = 0, leaf = 0;
  for (let i = 0; i < length; i++) {
    const o = i * INSTRUCTION_FLOATS;
    const op = code[o];
    const a = code[o + 1], b = code[o + 2], c = code[o + 3], d = code[o + 4];
    // the ellipsoid estimate is not 1-Lipschitz: no cell intervals (fallback)
    if (op === Op.ELLIPSOID) return null;
    if (op >= Op.SPHERE && op <= LAST_LEAF_OP) {
      if (++depth > MAX_STACK_DEPTH) return null;
      const { A, t, S } = cur;
      out.push(op, a, b, c, d, S, leaf++, 0,
        A[0], A[1], A[2], t[0], A[3], A[4], A[5], t[1], A[6], A[7], A[8], t[2]);
    } else if (op >= Op.UNION && op <= Op.SMOOTH_SUBTRACT) {
      if (depth < 2) return null;
      depth--;
      const smooth = op === Op.SMOOTH_UNION || op === Op.SMOOTH_SUBTRACT;
      out.push(op, smooth ? a * cur.S : 0, 0, 0, 0, 0, NO_LEAF, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    } else if (op === Op.TRANSLATE || op === Op.ROTATE || op === Op.SCALE) {
      if (stack.length >= MAX_STACK_DEPTH) return null;
      stack.push(cur);
      const { A, t, S } = cur;
      if (op === Op.TRANSLATE) {
        cur = { A, t: [t[0] - a, t[1] - b, t[2] - c], S };
      } else if (op === Op.ROTATE) {
        const q: [number, number, number, number] = [a, b, c, d];
        const cols = [0, 1, 2].map((j) => rotateInv([A[j], A[3 + j], A[6 + j]], q));
        cur = { A: [cols[0][0], cols[1][0], cols[2][0], cols[0][1], cols[1][1], cols[2][1], cols[0][2], cols[1][2], cols[2][2]], t: rotateInv(t, q), S };
      } else {
        if (!(a > 0)) return null;
        cur = { A: A.map((x) => x / a), t: [t[0] / a, t[1] / a, t[2] / a], S: S * a };
      }
    } else if (op === Op.POP_XFORM) {
      if (!stack.length || depth < 1) return null;
      cur = stack.pop()!;
    } else {
      return null;
    }
  }
  if (depth !== 1 || stack.length) return null;
  return { data: Float32Array.from(out), count: out.length / FLAT_FLOATS, leaves: leaf };
}

/** Leaf distance (world units) of flat instruction i at p, with the grow-in scale. */
function flatLeaf(f: Float32Array, i: number, p: V3, grow?: GrowState | null): number {
  const o = i * FLAT_FLOATS;
  const op = f[o];
  const q: V3 = [
    f[o + 8] * p[0] + f[o + 9] * p[1] + f[o + 10] * p[2] + f[o + 11],
    f[o + 12] * p[0] + f[o + 13] * p[1] + f[o + 14] * p[2] + f[o + 15],
    f[o + 16] * p[0] + f[o + 17] * p[1] + f[o + 18] * p[2] + f[o + 19],
  ];
  const ord = f[o + 6];
  const gs = grow && ord >= grow.first && ord <= grow.last ? Math.max(grow.amount, 1e-3) : 1;
  const lp: V3 = gs === 1 ? q : [q[0] / gs, q[1] / gs, q[2] / gs];
  const a = f[o + 1], b = f[o + 2], c = f[o + 3], d = f[o + 4];
  const v = evaluateLeafOp(op, lp, a, b, c, d);
  return v * gs * f[o + 5];
}

export interface CullGrid {
  layout: GridLayout;
  /** Flat instructions covered */
  length: number;
  /** u32 mask words per cell = ceil(length / 32) */
  words: number;
  /** res^3 * words bits; cell index = x + res * (y + res * z) */
  masks: Uint32Array;
  /** Per cell value bounds (-Infinity / Infinity for fallback cells) */
  lo: Float64Array;
  hi: Float64Array;
}

export function cullMargin(layout: GridLayout): number {
  return layout.cell * 1e-3 + layout.cell * layout.res * 1e-6;
}

/**
 * Interval pass for one cell over a flat program (see the module comment).
 * Clears the bits of dropped instructions in `mask` (which starts full) and
 * returns the root interval, or null if the program is malformed.
 */
export function cullCell(
  flat: FlatProgram, centre: V3, halfDiagonal: number, mask: Uint32Array, maskOffset: number, margin: number, grow?: GrowState | null
): [number, number] | null {
  const f = flat.data;
  const clearRange = (from: number, to: number) => {
    for (let i = from; i <= to; i++) mask[maskOffset + (i >>> 5)] &= ~(1 << (i & 31));
  };
  const lo: number[] = [], hi: number[] = [], st: number[] = [];
  for (let i = 0; i < flat.count; i++) {
    const o = i * FLAT_FLOATS;
    const op = f[o];
    if (op >= Op.SPHERE && op <= LAST_LEAF_OP) {
      if (lo.length >= MAX_STACK_DEPTH) return null;
      const v = flatLeaf(f, i, centre, grow);
      lo.push(v - halfDiagonal); hi.push(v + halfDiagonal); st.push(i);
    } else if (op >= Op.UNION && op <= Op.SMOOTH_SUBTRACT) {
      if (lo.length < 2) return null;
      const bl = lo.pop()!, bh = hi.pop()!, bs = st.pop()!;
      const top = lo.length - 1;
      const al = lo[top], ah = hi[top], as = st[top];
      const kk = f[o + 1];
      const k = (op === Op.SMOOTH_UNION || op === Op.SMOOTH_SUBTRACT) && kk > 0 ? kk : 0;
      const m = margin;
      let dropA = false, dropB = false;
      if (op === Op.UNION || op === Op.SMOOTH_UNION) {
        if (bl >= ah + k + m) dropB = true; else if (al >= bh + k + m) dropA = true;
      } else if (op === Op.INTERSECT) {
        if (al >= bh + m) dropB = true; else if (bl >= ah + m) dropA = true;
      } else if (al >= -bl + k + m) dropB = true; // subtract / smooth subtract
      if (dropB) {
        clearRange(bs, i);
      } else if (dropA) {
        clearRange(as, bs - 1); clearRange(i, i);
        lo[top] = bl; hi[top] = bh; // the entry still spans from `as`
      } else {
        switch (op) {
          case Op.UNION: lo[top] = Math.min(al, bl); hi[top] = Math.min(ah, bh); break;
          case Op.INTERSECT: lo[top] = Math.max(al, bl); hi[top] = Math.max(ah, bh); break;
          case Op.SUBTRACT: lo[top] = Math.max(al, -bh); hi[top] = Math.max(ah, -bl); break;
          case Op.SMOOTH_UNION: lo[top] = smoothMin(al, bl, kk); hi[top] = smoothMin(ah, bh, kk); break;
          default: lo[top] = smoothSubtract(al, bh, kk); hi[top] = smoothSubtract(ah, bl, kk); break;
        }
      }
    } else {
      return null;
    }
  }
  if (lo.length !== 1) return null;
  return [lo[0], hi[0]];
}

/** Build the whole grid on the CPU (float64 mirror of raymarch-grid.wgsl). */
export function buildCullGrid(flat: FlatProgram, layout: GridLayout, grow?: GrowState | null): CullGrid {
  const length = flat.count;
  const words = Math.max(1, Math.ceil(length / 32));
  const cells = layout.res ** 3;
  const masks = new Uint32Array(cells * words);
  const lo = new Float64Array(cells), hi = new Float64Array(cells);
  const full = new Uint32Array(words);
  for (let i = 0; i < length; i++) full[i >>> 5] |= 1 << (i & 31);
  const half = (layout.cell * Math.sqrt(3)) / 2;
  const margin = cullMargin(layout);
  const { res } = layout;
  for (let z = 0, ci = 0; z < res; z++) for (let y = 0; y < res; y++) for (let x = 0; x < res; x++, ci++) {
    masks.set(full, ci * words);
    const c: V3 = [layout.min[0] + (x + 0.5) * layout.cell, layout.min[1] + (y + 0.5) * layout.cell, layout.min[2] + (z + 0.5) * layout.cell];
    const r = cullCell(flat, c, half, masks, ci * words, margin, grow);
    if (r) { lo[ci] = r[0]; hi[ci] = r[1]; }
    else { masks.set(full, ci * words); lo[ci] = -Infinity; hi[ci] = Infinity; }
  }
  return { layout, length, words, masks, lo, hi };
}

/** Cell index of a point, or -1 outside the grid. */
export function cellIndex(layout: GridLayout, p: V3): number {
  const { res } = layout;
  const ix = Math.floor((p[0] - layout.min[0]) / layout.cell);
  const iy = Math.floor((p[1] - layout.min[1]) / layout.cell);
  const iz = Math.floor((p[2] - layout.min[2]) / layout.cell);
  if (ix < 0 || iy < 0 || iz < 0 || ix >= res || iy >= res || iz >= res) return -1;
  return ix + res * (iy + res * iz);
}

/** Number of kept primitives in a cell. */
export function cellLeafCount(grid: CullGrid, cell: number, flat: FlatProgram): number {
  let c = 0;
  for (let i = 0; i < grid.length; i++) {
    if (!(grid.masks[cell * grid.words + (i >>> 5)] & (1 << (i & 31)))) continue;
    const op = flat.data[i * FLAT_FLOATS];
    if (op >= Op.SPHERE && op <= LAST_LEAF_OP) c++;
  }
  return c;
}

export interface CulledSample {
  d: number;
  owner: number;
  /** Value came from the far-cell bound instead of the program */
  far: boolean;
}

/**
 * Evaluate a flat program at `point` (mirror of the shader's flat
 * interpreter; owner rules as in evaluateWithOwner). With a grid, only the
 * instructions kept for the point's cell run, and with `farThreshold` far
 * cells return their lower bound.
 */
export function evaluateFlat(
  flat: FlatProgram, point: V3, opts: { grid?: CullGrid; farThreshold?: number; grow?: GrowState | null } = {}
): CulledSample {
  const f = flat.data;
  const grid = opts.grid;
  const ci = grid ? cellIndex(grid.layout, point) : -1;
  if (grid && ci >= 0 && opts.farThreshold !== undefined && grid.lo[ci] >= opts.farThreshold) return { d: grid.lo[ci], owner: -1, far: true };
  const vs: number[] = [], os: number[] = [];
  for (let i = 0; i < flat.count; i++) {
    if (grid && ci >= 0 && !(grid.masks[ci * grid.words + (i >>> 5)] & (1 << (i & 31)))) continue;
    const o = i * FLAT_FLOATS;
    const op = f[o];
    if (op >= Op.SPHERE && op <= LAST_LEAF_OP) {
      vs.push(flatLeaf(f, i, point, opts.grow)); os.push(f[o + 6]);
    } else {
      const y = vs.pop()!, x = vs.pop()!, oy = os.pop()!, ox = os.pop()!;
      const k = f[o + 1];
      let v: number, w: number;
      switch (op) {
        case Op.UNION: v = Math.min(x, y); w = y < x ? oy : ox; break;
        case Op.INTERSECT: v = Math.max(x, y); w = y > x ? oy : ox; break;
        case Op.SUBTRACT: v = Math.max(x, -y); w = -y > x ? oy : ox; break;
        case Op.SMOOTH_UNION: v = smoothMin(x, y, k); w = y < x ? oy : ox; break;
        default: v = smoothSubtract(x, y, k); w = -y > x ? oy : ox; break;
      }
      vs.push(v); os.push(w);
    }
  }
  return { d: vs[0], owner: os[0], far: false };
}

/**
 * Stand-alone program for primitives first..last (inclusive): each leaf with
 * its enclosing transform scopes, joined by UNION. Used for the highlight
 * x-ray (distance to the highlighted primitives alone). Returns the packed
 * instructions and the original leaf ordinal of each instruction.
 */
export function extractPrimitives(program: EncodedRPN | Float32Array, first: number, last: number): { code: Float32Array; ordinals: Uint32Array } {
  const { code } = codeOf(program);
  const length = programLength(program);
  const out: number[] = [];
  const ords: number[] = [];
  const scopes: number[] = [];
  let leaf = 0, emitted = 0;
  const copy = (i: number, ord: number) => {
    for (let k = 0; k < INSTRUCTION_FLOATS; k++) out.push(code[i * INSTRUCTION_FLOATS + k]);
    ords.push(ord);
  };
  const emitOp = (op: number) => {
    out.push(op); for (let k = 1; k < INSTRUCTION_FLOATS; k++) out.push(0);
    ords.push(NO_LEAF);
  };
  for (let i = 0; i < length; i++) {
    const op = code[i * INSTRUCTION_FLOATS];
    if (op === Op.TRANSLATE || op === Op.ROTATE || op === Op.SCALE) scopes.push(i);
    else if (op === Op.POP_XFORM) scopes.pop();
    else if (op >= Op.SPHERE && op <= LAST_LEAF_OP) {
      if (leaf >= first && leaf <= last) {
        for (const s of scopes) copy(s, NO_LEAF);
        copy(i, leaf);
        for (let k = 0; k < scopes.length; k++) emitOp(Op.POP_XFORM);
        if (emitted > 0) emitOp(Op.UNION);
        emitted++;
      }
      leaf++;
    }
  }
  return { code: Float32Array.from(out), ordinals: Uint32Array.from(ords) };
}
