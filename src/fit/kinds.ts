/**
 * Primitive kinds the fitter may propose, and the newer kinds' seeding.
 *
 * The original kinds (sphere, box, cylinder, torus, plane) come straight from
 * the proposal generators (greedy.ts proposeCandidates, proposals.ts,
 * point-proposals.ts). The extra kinds are derived from those proposals,
 * which already estimate position, orientation and extents:
 *   roundBox   from every box proposal: same outer extents, edges rounded by
 *              ROUND_FRACTION of the smallest half extent
 *   ellipsoid  from every box proposal: radii = the box half extents (the
 *              inscribed ellipsoid; candidate fits grow it)
 *   capsule    from every cylinder proposal: same radius and total length
 *   roundCone  from every cylinder proposal: a capsule of the same length
 *              tapered to CONE_TAPER of the radius at its +Y end (the
 *              refine picks the taper and its direction)
 *   roundCylinder from every cylinder proposal: same outer radius and half
 *              height, edges rounded by ROUND_FRACTION of the smaller
 * so a kind list with extra kinds gets each such proposal in its original
 * form (if that kind is enabled too) followed by its variants. Without extra
 * kinds the proposals are passed through unchanged (bit-identical fits).
 */

import { capsule, ellipsoid, roundBox, roundCone, roundCylinder, type SdfNode } from '../rpn/tree';

export type PrimitiveKind = 'sphere' | 'box' | 'cylinder' | 'torus' | 'plane' | 'roundBox' | 'capsule' | 'ellipsoid' | 'roundCone' | 'roundCylinder';

/** Default kinds of FitOptions.primitives. */
export const DEFAULT_KINDS: PrimitiveKind[] = ['sphere', 'box', 'cylinder', 'torus', 'plane'];
/** Kinds seeded from other kinds' proposals. */
export const EXTRA_KINDS: PrimitiveKind[] = ['roundBox', 'capsule', 'ellipsoid', 'roundCone', 'roundCylinder'];
/** Kinds the residual-peak proposer handles (besides the extra kinds derived from them). */
export const PEAK_KINDS: PrimitiveKind[] = ['sphere', 'box', 'cylinder', ...EXTRA_KINDS];

/** Rounding radius of a seeded roundBox, as a fraction of the box's smallest half extent. */
export const ROUND_FRACTION = 0.25;
/** End radius ratio of a seeded roundCone. */
export const CONE_TAPER = 0.6;

export const hasExtraKinds = (kinds: readonly string[]): boolean => kinds.some((k) => (EXTRA_KINDS as string[]).includes(k));

/** Kinds the generators must produce so that `kinds` can be derived (adds box / cylinder for the extra kinds). */
export function generatorKinds<K extends string>(kinds: readonly K[]): K[] {
  const out = new Set<string>(kinds);
  if (out.has('roundBox') || out.has('ellipsoid')) out.add('box');
  if (out.has('capsule') || out.has('roundCone') || out.has('roundCylinder')) out.add('cylinder');
  return [...out] as K[];
}

/** Replace the primitive under a node's transforms (null: no variant). */
function mapLeaf(n: SdfNode, f: (leaf: SdfNode) => SdfNode | null): SdfNode | null {
  if (n.type === 'translate' || n.type === 'rotate' || n.type === 'scale') {
    const c = mapLeaf(n.child, f);
    return c ? { ...n, child: c } as SdfNode : null;
  }
  return f(n);
}

/** Variants (kind name prefix, node) of one proposal for the enabled extra kinds. */
function variants(node: SdfNode, kinds: Set<string>): { prefix: string; node: SdfNode }[] {
  const out: { prefix: string; node: SdfNode }[] = [];
  const add = (prefix: string, f: (leaf: SdfNode) => SdfNode | null) => {
    if (!kinds.has(prefix)) return;
    const v = mapLeaf(node, f);
    if (v) out.push({ prefix, node: v });
  };
  add('roundBox', (l) => {
    if (l.type !== 'box') return null;
    const r = ROUND_FRACTION * Math.min(...l.h);
    return roundBox(l.h[0] - r, l.h[1] - r, l.h[2] - r, r);
  });
  add('ellipsoid', (l) => (l.type === 'box' ? ellipsoid(l.h[0], l.h[1], l.h[2]) : null));
  add('capsule', (l) => (l.type === 'cylinder' ? capsule(l.r, Math.max(l.halfHeight - l.r, 0.25 * l.r)) : null));
  add('roundCone', (l) => (l.type === 'cylinder' ? roundCone(l.r, CONE_TAPER * l.r, Math.max(l.halfHeight - l.r, 0.25 * l.r)) : null));
  add('roundCylinder', (l) => {
    if (l.type !== 'cylinder') return null;
    const rr = ROUND_FRACTION * Math.min(l.r, l.halfHeight);
    return roundCylinder(l.r - rr, l.halfHeight - rr, rr);
  });
  return out;
}

/**
 * Proposals for `kinds` from proposals made for generatorKinds(kinds): each
 * proposal is kept if its own kind is enabled and followed by its extra-kind
 * variants ('box:peak' -> 'roundBox:peak', 'ellipsoid:peak'; 'cylinderx' ->
 * 'capsulex'). Identity when `kinds` has no extra kind.
 */
export function withKindVariants<P extends { kind: string; node: SdfNode }>(props: P[], kinds: readonly string[]): P[] {
  if (!hasExtraKinds(kinds)) return props;
  const set = new Set<string>(kinds);
  const out: P[] = [];
  for (const p of props) {
    const own = DEFAULT_KINDS.find((k) => p.kind.startsWith(k)) ?? p.kind;
    if (set.has(own)) out.push(p);
    for (const v of variants(p.node, set)) out.push({ ...p, kind: v.prefix + p.kind.slice(own.length), node: v.node });
  }
  return out;
}
