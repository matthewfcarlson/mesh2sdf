/**
 * Exact mirror ties for refines (FitOptions.tieMirror).
 *
 * A mirror plane x_a = c maps a model's parameters to another parameter
 * vector by an affine involution M x = S x + o (symmetry.ts mirrorNode, one
 * parameter at a time): for a mirrored pair of chain links (P, P') it swaps
 * their blocks, with
 *   translation  t'_a = 2c - t_a, other components copied
 *   rotation     q' = s e_a q e_k (Hamilton product, e_a / e_k the unit
 *                pure quaternions of the plane axis and a local axis k the
 *                primitive is symmetric under; s = +-1 picks the cover)
 *   size / k     copied (log parameters, blend widths of the pair's ops)
 * and an on-plane link maps to itself (t_a -> 2c - t_a, q -> s e_a q e_k).
 * S is a signed permutation, symmetric and involutive, so P = (I + M) / 2 is
 * the orthogonal projection onto the mirror-symmetric parameters {x = M x}.
 * The refine projects the start, every gradient (g -> (g + S g) / 2) and
 * every step onto that subspace. With per-coordinate Adam this is exactly
 * Adam on the shared parameters (tied coordinates see gradients equal up to
 * sign, so their moments and steps match), so one set is optimised and the
 * partner is derived by reflection; the projection after each step only
 * removes rounding drift.
 *
 * Pairs are found from the current values: same op and node structure,
 * translation within `tol` of the reflection, log parameters within a
 * ratio, and a flip k / sign s with |<q', q_partner>| close to 1. Snapping
 * (the projection of the start) averages each pair.
 */

import type { SdfNode } from '../rpn/tree';
import { treeToLinks, type Link } from './anneal';
import { decode, nodeLayout, children, type Parameterization } from './params';
import type { MirrorPlane } from './symmetry';

export interface ParamTies {
  /** Partner index of each raw parameter (itself if untied) */
  partner: Int32Array;
  /** Sign of the partner coordinate in M (+-1) */
  sign: Float64Array;
  /** Offset of M (2c on mirrored translation components) */
  offset: Float64Array;
  /** Mirrored link pairs and self-symmetric (on-plane) links tied */
  pairs: [number, number][];
  selfs: number[];
}

export interface TieOptions {
  /** Translation tolerance (world units) for a pair / an on-plane link */
  tol: number;
  /** Max |log| ratio of size parameters; default 0.4 */
  logTol?: number;
  /** Min |<q', q>| of the rotations; default 0.95 */
  minQuatDot?: number;
  /** Also tie on-plane links to themselves; default true */
  selfs?: boolean;
}

type Quat = [number, number, number, number];

/** Hamilton product, [x, y, z, w] layout. */
function qmul(a: Quat, b: Quat): Quat {
  const [ax, ay, az, aw] = a, [bx, by, bz, bw] = b;
  return [
    aw * bx + bw * ax + ay * bz - az * by,
    aw * by + bw * ay + az * bx - ax * bz,
    aw * bz + bw * az + ax * by - ay * bx,
    aw * bw - ax * bx - ay * by - az * bz,
  ];
}

const unitQ = (axis: number): Quat => { const q: Quat = [0, 0, 0, 0]; q[axis] = 1; return q; };

/** q -> e_a q e_k as a signed permutation: out[m] = sign[m] * q[perm[m]]. */
export function quatMirrorMap(axis: number, flip: number): { perm: number[]; sign: number[] } {
  const perm: number[] = [], sign: number[] = [];
  const cols = [0, 1, 2, 3].map((j) => { const e: Quat = [0, 0, 0, 0]; e[j] = 1; return qmul(qmul(unitQ(axis), e), unitQ(flip)); });
  for (let m = 0; m < 4; m++) {
    const j = cols.findIndex((c) => Math.abs(c[m]) > 0.5);
    perm.push(j);
    sign.push(Math.sign(cols[j][m]));
  }
  return { perm, sign };
}

/** Local axes (0 x, 1 y, 2 z) under whose flip a primitive is invariant (null: never tied). */
export function primitiveFlips(type: SdfNode['type']): number[] | null {
  switch (type) {
    case 'sphere': case 'box': case 'roundBox': case 'ellipsoid':
    case 'cylinder': case 'capsule': case 'torus': case 'roundCylinder':
      return [0, 1, 2];
    case 'roundCone':
      // axis along local Y, not symmetric under y -> -y
      return [0, 2];
    default:
      return null;
  }
}

interface LinkParts {
  /** First raw index of the translation, -1 none */
  t: number;
  /** First raw index of the quaternion, -1 none */
  q: number;
  /** Raw indices of the primitive's own (log / free) parameters */
  p: number[];
  prim: SdfNode['type'];
  flips: number[];
  /** Structure signature */
  sig: string;
}

const paramCount = (n: SdfNode): number =>
  nodeLayout(n).reduce((s, e) => s + e.size, 0) + children(n).reduce((s, c) => s + paramCount(c), 0);

/** translate(rotate?(prim)) with a symmetric primitive, its raw indices from `start`; null otherwise. */
function linkParts(n: SdfNode, start: number): LinkParts | null {
  if (n.type !== 'translate') return null;
  let i = start + 3, q = -1, c = n.child;
  if (c.type === 'rotate') { q = i; i += 4; c = c.child; }
  const flips = primitiveFlips(c.type);
  if (!flips || children(c).length) return null;
  const p: number[] = [];
  for (const e of nodeLayout(c)) {
    if (e.kind !== 'log' && e.kind !== 'free') return null;
    for (let j = 0; j < e.size; j++) p.push(i++);
  }
  return { t: start, q, p, prim: c.type, flips, sig: `${q >= 0 ? 'R' : ''}${c.type}` };
}

/** Blend-width index of each link in parameterize(linksToTree(links)) (-1: none). */
function kIndices(links: Link[]): number[] {
  let kAt = 0;
  const out = new Array<number>(links.length).fill(-1);
  for (let i = links.length - 1; i >= 1; i--) if (links[i].k > 0) out[i] = kAt++;
  return out;
}

/**
 * Mirror ties of a left-deep chain parameterisation at `raw` (null: not a
 * chain, or nothing to tie).
 */
export function mirrorTies(param: Parameterization, raw: ArrayLike<number>, plane: MirrorPlane, options: TieOptions): ParamTies | null {
  const tree = decode(param, raw);
  const links = treeToLinks(tree);
  if (!links || !links.length) return null;
  const { axis: a, center: c } = plane;
  const logTol = options.logTol ?? 0.4, minDot = options.minQuatDot ?? 0.95, tol = options.tol;
  const kIdx = kIndices(links);
  // raw starts of each link node (k's first, then the links in chain order)
  let off = kIdx.filter((k) => k >= 0).length;
  const parts = links.map((l) => {
    const s = off;
    off += paramCount(l.node);
    return linkParts(l.node, s);
  });
  if (off !== param.size) return null;
  const qMaps = [0, 1, 2].map((k) => quatMirrorMap(a, k));
  const qAt = (i: number): Quat => [raw[i], raw[i + 1], raw[i + 2], raw[i + 3]];
  /** Best (flip, sign) mapping link i's rotation onto link j's (null when none is close). */
  const rotMatch = (pi: LinkParts, pj: LinkParts): { flip: number; s: number; err: number } | null => {
    if (pi.q < 0) return pi.flips.includes(a) ? { flip: -1, s: 1, err: 0 } : null;
    const qi = qAt(pi.q), qj = qAt(pj.q);
    const li = Math.hypot(...qi) || 1, lj = Math.hypot(...qj) || 1;
    let best: { flip: number; s: number; err: number } | null = null;
    for (const k of pi.flips) {
      const { perm, sign } = qMaps[k];
      let d = 0;
      for (let m = 0; m < 4; m++) d += sign[m] * qi[perm[m]] * qj[m];
      d /= li * lj;
      if (Math.abs(d) >= minDot && (!best || 1 - Math.abs(d) < best.err)) best = { flip: k, s: Math.sign(d) || 1, err: 1 - Math.abs(d) };
    }
    return best;
  };
  const partner = Int32Array.from({ length: param.size }, (_, i) => i);
  const sign = new Float64Array(param.size).fill(1);
  const offset = new Float64Array(param.size);
  const set = (i: number, j: number, s: number, o: number) => { partner[i] = j; sign[i] = s; offset[i] = o; };

  // candidate pairs by translation error
  const cands: { i: number; j: number; err: number; rot: { flip: number; s: number } }[] = [];
  for (let i = 0; i < links.length; i++) {
    const pi = parts[i];
    if (!pi) continue;
    for (let j = i + 1; j < links.length; j++) {
      const pj = parts[j];
      if (!pj || pj.sig !== pi.sig || links[j].op !== links[i].op || pj.p.length !== pi.p.length) continue;
      let e = 0;
      for (let b = 0; b < 3; b++) {
        const m = b === a ? 2 * c - raw[pi.t + b] : raw[pi.t + b];
        e += (m - raw[pj.t + b]) ** 2;
      }
      e = Math.sqrt(e);
      if (e > tol) continue;
      // both on the plane: pairing them is not meaningful
      if (Math.abs(raw[pi.t + a] - c) <= 0.25 * tol && Math.abs(raw[pj.t + a] - c) <= 0.25 * tol) continue;
      if (pi.p.some((ix, m) => Math.abs(raw[ix] - raw[pj.p[m]]) > logTol)) continue;
      const rot = rotMatch(pi, pj);
      if (!rot) continue;
      cands.push({ i, j, err: e / tol + rot.err, rot });
    }
  }
  cands.sort((x, y) => x.err - y.err);
  const used = new Array<boolean>(links.length).fill(false);
  const pairs: [number, number][] = [], selfs: number[] = [];
  const tieRot = (pi: LinkParts, pj: LinkParts, rot: { flip: number; s: number }) => {
    if (pi.q < 0 || rot.flip < 0) return;
    const { perm, sign: sg } = qMaps[rot.flip];
    // q_j[m] = s sg[m] q_i[perm[m]] and (S symmetric) q_i[perm[m]] = s sg[m] q_j[m]
    for (let m = 0; m < 4; m++) {
      set(pj.q + m, pi.q + perm[m], rot.s * sg[m], 0);
      set(pi.q + perm[m], pj.q + m, rot.s * sg[m], 0);
    }
  };
  for (const cd of cands) {
    if (used[cd.i] || used[cd.j]) continue;
    used[cd.i] = used[cd.j] = true;
    const pi = parts[cd.i]!, pj = parts[cd.j]!;
    for (let b = 0; b < 3; b++) {
      const s = b === a ? -1 : 1, o = b === a ? 2 * c : 0;
      set(pi.t + b, pj.t + b, s, o);
      set(pj.t + b, pi.t + b, s, o);
    }
    tieRot(pi, pj, cd.rot);
    pi.p.forEach((ix, m) => { set(ix, pj.p[m], 1, 0); set(pj.p[m], ix, 1, 0); });
    const ki = kIdx[cd.i], kj = kIdx[cd.j];
    if (ki >= 0 && kj >= 0) { set(ki, kj, 1, 0); set(kj, ki, 1, 0); }
    pairs.push([cd.i, cd.j]);
  }
  // on-plane links: tied to themselves
  for (let i = 0; i < links.length && options.selfs !== false; i++) {
    const pi = parts[i];
    if (used[i] || !pi || Math.abs(raw[pi.t + a] - c) > 0.5 * tol) continue;
    const rot = rotMatch(pi, pi);
    if (!rot) continue;
    set(pi.t + a, pi.t + a, -1, 2 * c);
    tieRot(pi, pi, rot);
    selfs.push(i);
  }
  if (!pairs.length && !selfs.length) return null;
  return { partner, sign, offset, pairs, selfs };
}

/** x -> (x + M x) / 2 in place. */
export function projectTies(t: ParamTies, x: Float64Array): Float64Array {
  const y = Float64Array.from(x);
  for (let i = 0; i < x.length; i++) {
    const j = t.partner[i];
    if (j !== i || t.sign[i] !== 1) x[i] = 0.5 * (y[i] + t.sign[i] * y[j] + t.offset[i]);
  }
  return x;
}

/** g -> (g + S g) / 2 in place (the gradient of the loss restricted to the tied subspace). */
export function projectTieGrad(t: ParamTies, g: Float64Array): Float64Array {
  const y = Float64Array.from(g);
  for (let i = 0; i < g.length; i++) {
    const j = t.partner[i];
    if (j !== i || t.sign[i] !== 1) g[i] = 0.5 * (y[i] + t.sign[i] * y[j]);
  }
  return g;
}

/** A mask with every tied partner of a trainable parameter trainable too. */
export function expandTieMask(t: ParamTies, mask: ArrayLike<boolean>): boolean[] {
  const out = Array.from(mask, (m) => !!m);
  for (let i = 0; i < out.length; i++) if (mask[i]) out[t.partner[i]] = true;
  return out;
}

/** Links (chain indices) paired by the ties: partner link of each link (-1: none, itself: on-plane). */
export function tiedLinkPartners(t: ParamTies, links: number): Int32Array {
  const out = new Int32Array(links).fill(-1);
  for (const [i, j] of t.pairs) { out[i] = j; out[j] = i; }
  for (const i of t.selfs) out[i] = i;
  return out;
}
