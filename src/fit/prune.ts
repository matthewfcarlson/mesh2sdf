/**
 * Removal moves for left-deep chains (FitOptions.prune, RESEARCH.md
 * 2026-11-29 "prune"): the greedy extension only appends primitives, so a
 * later UNION can fill what an earlier SUBTRACT carved, and joint refines can
 * make earlier primitives redundant. These helpers take links out of a chain
 * (re-linking it), group mirrored pairs so they are removed together, and
 * rank removals by their exact marginal loss using the culling evaluator.
 */

import type { Link } from './anneal';
import { linkParamRanges, linksToTree } from './anneal';
import { ChainEvaluator, makeEvaluator, nodeSphere, sphereGap } from './chain-eval';
import { parameterize } from './params';
import type { RefineResult } from './optimize';
import type { MirrorPlane } from './symmetry';
import type { SampleSet } from './samples';
import type { SdfNode } from '../rpn/tree';

export interface Removal {
  /** The chain without the removed links */
  links: Link[];
  /** Indices (into the original links) that were removed, ascending */
  removed: number[];
  /** Original index of each remaining link */
  kept: number[];
}

/**
 * Remove the links at `drop` from a chain and re-link it: the first remaining
 * link becomes the base (op UNION, no blend width; a smooth union with nothing
 * before it is the link itself), and leading SUBTRACTs, which have nothing to
 * cut, are dropped too (subtracting from empty space leaves empty space).
 * Returns null when nothing is left.
 */
export function removeLinks(links: Link[], drop: Iterable<number>): Removal | null {
  const d = new Set(drop);
  const kept: number[] = [];
  for (let i = 0; i < links.length; i++) if (!d.has(i)) kept.push(i);
  while (kept.length && links[kept[0]].op === 'subtract') d.add(kept.shift()!);
  if (!kept.length) return null;
  const out = kept.map((i) => links[i]);
  out[0] = { ...out[0], op: 'union', k: 0 };
  return { links: out, kept, removed: [...d].filter((i) => i >= 0 && i < links.length).sort((a, b) => a - b) };
}

/** Primitive type under a node's transforms. */
function primType(n: SdfNode): string {
  return n.type === 'translate' || n.type === 'rotate' || n.type === 'scale' ? primType(n.child) : n.type;
}

/**
 * Groups of links that must be removed together: mirrored pairs (same op and
 * primitive type, bounding spheres mirror images across `plane` within
 * `tol` plus 20 % of the radius) and single links. Every index appears in
 * exactly one group; groups are in order of their first index.
 */
export function mirrorGroups(links: Link[], plane: MirrorPlane | null, tol: number): number[][] {
  const sph = links.map((l) => nodeSphere(l.node));
  const used = new Array<boolean>(links.length).fill(false);
  const groups: number[][] = [];
  for (let i = 0; i < links.length; i++) {
    if (used[i]) continue;
    used[i] = true;
    const s = sph[i];
    let best = -1, bd = Infinity;
    if (plane && s && Math.abs(s[plane.axis] - plane.center) > tol) {
      const m = [s[0], s[1], s[2]];
      m[plane.axis] = 2 * plane.center - m[plane.axis];
      const kind = primType(links[i].node);
      for (let j = i + 1; j < links.length; j++) {
        const t = sph[j];
        if (used[j] || !t || links[j].op !== links[i].op || primType(links[j].node) !== kind) continue;
        const slack = tol + 0.2 * Math.max(s[3], t[3]);
        const dc = Math.hypot(t[0] - m[0], t[1] - m[1], t[2] - m[2]);
        if (dc <= slack && Math.abs(t[3] - s[3]) <= slack && dc < bd) { bd = dc; best = j; }
      }
    }
    if (best >= 0) {
      used[best] = true;
      groups.push([i, best]);
    } else groups.push([i]);
  }
  return groups;
}

export interface RemovalCost {
  group: number[];
  removal: Removal;
  /** Exact change of the weighted loss when the links are removed (no refine) */
  delta: number;
}

/**
 * Exact loss change of removing each group from the chain `cur` (a left-deep
 * chain, `links` = treeToLinks(cur.tree)) on `samples`. A link only changes
 * the chain's value where the culling evaluator did not skip it, so each
 * removal is re-evaluated on that point subset alone (the other points keep
 * their value): about one chain evaluation on a small subset per group.
 */
export function removalCosts(cur: RefineResult, links: Link[], groups: number[][], samples: SampleSet): { costs: RemovalCost[]; model: Float64Array } {
  const ev = new ChainEvaluator(cur.param, samples);
  const model = Float64Array.from(ev.forward(cur.raw));
  const { ref, weight } = samples;
  let wsum = 0;
  for (let i = 0; i < weight.length; i++) wsum += weight[i];
  const costs: RemovalCost[] = [];
  for (const group of groups) {
    const removal = removeLinks(links, group);
    if (!removal) continue;
    const mark = new Uint8Array(model.length);
    for (const j of removal.removed) for (const i of ev.activeIndices(j)) mark[i] = 1;
    const idx: number[] = [];
    for (let i = 0; i < mark.length; i++) if (mark[i]) idx.push(i);
    let delta = 0;
    if (idx.length) {
      const pts = { x: Float64Array.from(idx, (i) => samples.x[i]), y: Float64Array.from(idx, (i) => samples.y[i]), z: Float64Array.from(idx, (i) => samples.z[i]) };
      const { param, raw } = parameterize(linksToTree(removal.links));
      const v = makeEvaluator(param, pts).forward(raw);
      for (let t = 0; t < idx.length; t++) {
        const i = idx[t], e1 = v[t] - ref[i], e0 = model[i] - ref[i];
        delta += weight[i] * (e1 * e1 - e0 * e0);
      }
      delta /= wsum || 1;
    }
    costs.push({ group, removal, delta });
  }
  return { costs, model };
}

/**
 * Raw-parameter mask of parameterize(linksToTree(links)) freeing the links in
 * `free` (their primitive parameters and, for smooth ops, their blend width).
 */
export function linkMask(links: Link[], free: Iterable<number>): boolean[] {
  const ranges = linkParamRanges(links);
  const size = ranges.length ? ranges[ranges.length - 1][1] : 0;
  const mask = new Array<boolean>(size).fill(false);
  // pre-order puts the outermost op's k first
  let kAt = 0;
  const kIndex = new Array<number>(links.length).fill(-1);
  for (let i = links.length - 1; i >= 1; i--) if (links[i].k > 0) kIndex[i] = kAt++;
  for (const i of free) {
    for (let p = ranges[i][0]; p < ranges[i][1]; p++) mask[p] = true;
    if (kIndex[i] >= 0) mask[kIndex[i]] = true;
  }
  return mask;
}

/**
 * Indices (into removal.links) of the `n` remaining links nearest to the
 * removed ones (bounding-sphere gap), the links a removal's local refine frees.
 */
export function removalNeighbours(links: Link[], removal: Removal, n: number): number[] {
  const gone = removal.removed.map((i) => nodeSphere(links[i].node));
  const gap = (s: ReturnType<typeof nodeSphere>) => Math.min(...gone.map((g) => sphereGap(g, s)));
  return removal.links.map((l, i) => ({ i, g: gap(nodeSphere(l.node)) }))
    .sort((a, b) => a.g - b.g).slice(0, n).map((x) => x.i);
}
