/**
 * Build sequence of an SDF tree: the shape after adding 1, 2, ... N primitives.
 *
 * Primitives are the leaves (sphere/box/cylinder/torus/plane), numbered in
 * left-to-right (in-order, == post-order for leaves) order. Step k's tree is the
 * "prefix" of the full tree containing only the first k leaves:
 *   - binary node, k <= leaves(a): prefix(a, k) (the node and its b side vanish)
 *   - binary node, k >  leaves(a): op(a, prefix(b, k - leaves(a)))
 *   - transform node: same transform around prefix(child, k)
 * For the usual left-deep chain op(op(op(p0,p1),p2),p3) this gives exactly
 * p0, op(p0,p1), op(op(p0,p1),p2), ... For non-left-deep trees each step is
 * still a valid tree (subtree-closed: a partially added right subtree is itself
 * a prefix tree combined with the full left side using the original operator),
 * and step N equals the original tree. A leaf's `op` is the operator that first
 * joins it to the shape ('base' for the very first leaf).
 */

import type { SdfNode } from './tree';
import { encodeRPN, type EncodedRPN } from './encode';
import { listPrimitives } from '../fit/describe';

export type BuildOp = 'base' | 'union' | 'subtract' | 'smoothUnion' | 'smoothSubtract' | 'intersect';
type LeafKind = 'sphere' | 'box' | 'cylinder' | 'torus' | 'plane' | 'roundBox' | 'capsule' | 'ellipsoid' | 'roundCone' | 'roundCylinder';

export interface PrimitiveSummary {
  kind: LeafKind;
  params: Record<string, number | number[]>;
  /** Enclosing transforms, outermost first. */
  transforms: { type: 'translate' | 'rotate' | 'scale'; value: number | number[] }[];
}

export interface BuildStep {
  /** Tree containing the first (primitiveIndex + 1) primitives. */
  tree: SdfNode;
  primitiveIndex: number;
  op: BuildOp;
  /** Human readable, e.g. "subtract box h=(1, 1, 1) at (0, 0, 1)". */
  label: string;
  primitive: PrimitiveSummary;
  /** Smooth blend width for smooth ops. */
  k?: number;
}

const isBinary = (n: SdfNode): n is Extract<SdfNode, { a: SdfNode; b: SdfNode }> => 'a' in n;

export function countPrimitives(n: SdfNode): number {
  if (isBinary(n)) return countPrimitives(n.a) + countPrimitives(n.b);
  if ('child' in n) return countPrimitives(n.child);
  return 1;
}

/** Tree restricted to its first k leaves (1 <= k <= countPrimitives). */
export function prefixTree(n: SdfNode, k: number): SdfNode {
  if (isBinary(n)) {
    const la = countPrimitives(n.a);
    if (k <= la) return prefixTree(n.a, k);
    return { ...n, b: prefixTree(n.b, k - la) } as SdfNode;
  }
  if ('child' in n) return { ...n, child: prefixTree(n.child, k) } as SdfNode;
  return n;
}

interface LeafInfo { op: BuildOp; k?: number; summary: PrimitiveSummary }

function collectLeaves(root: SdfNode): LeafInfo[] {
  const out: LeafInfo[] = [];
  const walk = (n: SdfNode, xf: PrimitiveSummary['transforms'], op: BuildOp, k: number | undefined) => {
    if (isBinary(n)) {
      walk(n.a, xf, op, k);
      walk(n.b, xf, n.type, 'k' in n ? n.k : undefined);
    } else if ('child' in n) {
      const t = n.type === 'translate' ? n.t : n.type === 'rotate' ? n.q : n.s;
      walk(n.child, [...xf, { type: n.type, value: Array.isArray(t) ? [...t] : t }], op, k);
    } else {
      const { type, ...rest } = n as Record<string, unknown> & { type: LeafKind };
      const params: Record<string, number | number[]> = {};
      for (const [key, v] of Object.entries(rest)) params[key] = Array.isArray(v) ? [...v] : (v as number);
      out.push({ op, k, summary: { kind: type, params, transforms: xf } });
    }
  };
  walk(root, [], 'base', undefined);
  // Only the first leaf of a right subtree carries its parent's operator; later leaves of
  // that subtree were combined by their own (deeper) operators, which walk() already set.
  return out;
}

export function buildSteps(root: SdfNode): BuildStep[] {
  const leaves = collectLeaves(root);
  const labels = listPrimitives(root);
  return leaves.map((l, i) => {
    const step: BuildStep = {
      tree: prefixTree(root, i + 1),
      primitiveIndex: i,
      op: i === 0 ? 'base' : l.op,
      label: labels[i] ?? l.summary.kind,
      primitive: l.summary,
    };
    if (l.k !== undefined && i > 0) step.k = l.k;
    return step;
  });
}

export function encodeSteps(steps: BuildStep[], maxDepth?: number): EncodedRPN[] {
  return steps.map((s) => encodeRPN(s.tree, maxDepth));
}
