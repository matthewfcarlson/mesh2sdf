/**
 * Feature pass (RESEARCH.md 2026-11-30 "normal-aware polish and feature pass").
 *
 * The distance loss is blind to small features whose surface lies within a
 * fraction of a voxel of the fit (suzanne's eye rings, brow, mouth) but whose
 * normals are wrong. This pass finds where the fit's normals disagree with the
 * reference on the near-surface samples, clusters those places (one side of
 * the mirror plane), seeds a few larger primitives there (a torus along the
 * mean normal, an ellipsoid bump, an ellipsoid cut; mirrored pairs off the
 * plane), refines the whole tree with distance + normal (+ roughness) terms,
 * and keeps a candidate only when the normal loss drops by `minGain` while the
 * distance loss rises by at most `maxDistanceCost` and the caller's guard
 * (components / p99 error) passes.
 */

import { ellipsoid, rotate, translate, type SdfNode } from '../rpn/tree';
import { linkParamRanges, linksToTree, treeToLinks, type Link } from './anneal';
import { evaluateNode } from './chain';
import { makeObjective, refine, type RefineOptions, type RefineResult } from './optimize';
import { orientedTorus, quatFromFrame, symmetricEigen3, type V3 } from './proposals';
import { parameterize } from './params';
import { mirrorNode, type MirrorPlane } from './symmetry';
import type { SampleSet } from './samples';
import type { NormalTermOptions } from './normal-loss';
import type { ParamTies } from './mirror-ties';

export interface FeatureCluster {
  /** Surface centroid */
  centre: V3;
  /** Mean reference normal (unit) */
  normal: V3;
  /** Surface points (projected samples) */
  points: V3[];
  /** Sum of (1 - cos) over the cluster's samples */
  score: number;
}

export interface FeatureClusterOptions {
  voxel: number;
  /** Samples with |ref| <= band (distance units) are used; default 0.5 voxel */
  band?: number;
  /** Normal-angle threshold (degrees); default 35 */
  angle?: number;
  /** Linkage distance (voxels); default 1.5 */
  link?: number;
  /** Fewest samples per cluster; default 8 */
  minPoints?: number;
  mirror?: MirrorPlane | null;
  /** Finite-difference step (voxels); default 0.5 */
  h?: number;
}

/** Angle (degrees) between the tree's gradient and the reference normal at each sample (NaN where unused). */
export function sampleNormalAngles(tree: SdfNode, s: SampleSet, h: number, band: number): Float64Array {
  const n = s.x.length;
  const out = new Float64Array(n).fill(NaN);
  if (!s.nx || !s.ny || !s.nz) return out;
  const idx: number[] = [];
  for (let i = 0; i < n; i++) if (Math.abs(s.ref[i]) <= band) idx.push(i);
  const P = { x: Float64Array.from(idx, (i) => s.x[i]), y: Float64Array.from(idx, (i) => s.y[i]), z: Float64Array.from(idx, (i) => s.z[i]) };
  const shift = (ax: 'x' | 'y' | 'z', d: number) => evaluateNode(tree, { ...P, [ax]: P[ax].map((v) => v + d) });
  const g = (['x', 'y', 'z'] as const).map((ax) => { const a = shift(ax, h), b = shift(ax, -h); return a.map((v, k) => v - b[k]); });
  idx.forEach((i, k) => {
    const gx = g[0][k], gy = g[1][k], gz = g[2][k], l = Math.hypot(gx, gy, gz);
    if (!(l > 0)) return;
    const c = (gx * s.nx![i] + gy * s.ny![i] + gz * s.nz![i]) / l;
    out[i] = (Math.acos(Math.max(-1, Math.min(1, c))) * 180) / Math.PI;
  });
  return out;
}

/** Clusters of samples whose fit normal is off by more than `angle`, on the kept side of the mirror plane, best first. */
export function featureClusters(tree: SdfNode, s: SampleSet, o: FeatureClusterOptions): FeatureCluster[] {
  const vs = o.voxel, band = o.band ?? 0.5 * vs, thr = o.angle ?? 35, link = (o.link ?? 1.5) * vs;
  const ang = sampleNormalAngles(tree, s, (o.h ?? 0.5) * vs, band);
  const pts: V3[] = [], nrm: V3[] = [], cost: number[] = [];
  for (let i = 0; i < ang.length; i++) {
    if (!(ang[i] > thr)) continue;
    const n: V3 = [s.nx![i], s.ny![i], s.nz![i]];
    const q: V3 = [s.x[i] - s.ref[i] * n[0], s.y[i] - s.ref[i] * n[1], s.z[i] - s.ref[i] * n[2]];
    if (o.mirror && q[o.mirror.axis] < o.mirror.center - 0.5 * vs) continue;
    pts.push(q); nrm.push(n); cost.push(1 - Math.cos((ang[i] * Math.PI) / 180));
  }
  // union-find single linkage
  const parent = pts.map((_, i) => i);
  const find = (i: number): number => { while (parent[i] !== i) { parent[i] = parent[parent[i]]; i = parent[i]; } return i; };
  for (let i = 0; i < pts.length; i++) for (let j = i + 1; j < pts.length; j++) {
    const d = Math.hypot(pts[i][0] - pts[j][0], pts[i][1] - pts[j][1], pts[i][2] - pts[j][2]);
    if (d < link) parent[find(i)] = find(j);
  }
  const groups = new Map<number, number[]>();
  pts.forEach((_, i) => { const r = find(i); (groups.get(r) ?? groups.set(r, []).get(r)!).push(i); });
  const out: FeatureCluster[] = [];
  for (const g of groups.values()) {
    if (g.length < (o.minPoints ?? 8)) continue;
    const c: V3 = [0, 0, 0], n: V3 = [0, 0, 0];
    let score = 0;
    for (const i of g) for (let k = 0; k < 3; k++) { c[k] += pts[i][k] / g.length; n[k] += nrm[i][k]; }
    for (const i of g) score += cost[i];
    const nl = Math.hypot(...n) || 1;
    out.push({ centre: c, normal: n.map((v) => v / nl) as V3, points: g.map((i) => pts[i]), score });
  }
  return out.sort((a, b) => b.score - a.score);
}

/** Candidate primitives for a feature cluster: a torus ring, an ellipsoid bump and an ellipsoid cut. */
export function featureCandidates(cl: FeatureCluster, vs: number, minRadius: number): { op: 'union' | 'subtract'; kind: string; node: SdfNode }[] {
  const { centre: c, normal: a, points } = cl;
  const cov = new Float64Array(9);
  for (const p of points) {
    const d = [p[0] - c[0], p[1] - c[1], p[2] - c[2]];
    for (let r = 0; r < 3; r++) for (let q = 0; q < 3; q++) cov[r * 3 + q] += (d[r] * d[q]) / points.length;
  }
  const { values, vectors } = symmetricEigen3(cov);
  const rad = values.map((v) => Math.max(minRadius, 1.5 * Math.sqrt(Math.max(0, v))));
  // radial spread around the mean normal for the torus
  const radial = points.map((p) => {
    const d = [p[0] - c[0], p[1] - c[1], p[2] - c[2]];
    const t = d[0] * a[0] + d[1] * a[1] + d[2] * a[2];
    return Math.hypot(d[0] - t * a[0], d[1] - t * a[1], d[2] - t * a[2]);
  }).sort((x, y) => x - y);
  const major = Math.max(minRadius, radial[Math.floor(radial.length / 2)]);
  const minor = Math.max(0.6 * vs, 0.5 * minRadius);
  const thin = Math.max(minRadius, Math.min(rad[2], 0.5 * Math.min(rad[0], rad[1])));
  const ell = (sign: number) => translate(
    rotate(ellipsoid(rad[0], rad[1], thin), ...quatFromFrame(vectors[0], vectors[1])),
    c[0] + sign * a[0] * 0.5 * thin, c[1] + sign * a[1] * 0.5 * thin, c[2] + sign * a[2] * 0.5 * thin,
  );
  const out: { op: 'union' | 'subtract'; kind: string; node: SdfNode }[] = [];
  if (major > minor) out.push({ op: 'union', kind: 'torus:feature', node: orientedTorus([c[0] - a[0] * 0.5 * minor, c[1] - a[1] * 0.5 * minor, c[2] - a[2] * 0.5 * minor], a, major, minor) });
  out.push({ op: 'union', kind: 'ellipsoid:feature', node: ell(-1) });
  out.push({ op: 'subtract', kind: 'ellipsoid:feature-cut', node: ell(1) });
  return out;
}

export interface FeaturePassOptions {
  voxel: number;
  mirror: MirrorPlane | null;
  /** Most primitives the pass may add */
  room: number;
  /** Most rounds (one accepted feature per round); default 2 */
  rounds?: number;
  /** Clusters tried per round; default 3 */
  clusters?: number;
  /** Normal term of the refine and of the acceptance test */
  normalTerm: NormalTermOptions;
  /** Other refine options (lengthScale, lr, roughnessTerm, ...) */
  refine: RefineOptions;
  /** Mirror ties of a tree (null when off) */
  tiesOf: (tree: SdfNode) => ParamTies | null;
  /** Extra acceptance test (components, p99 error) */
  guard: (before: SdfNode, after: SdfNode) => boolean;
  /** Required relative drop of the normal loss; default 0.03 */
  minGain?: number;
  /** Allowed relative rise of the distance loss; default 0.03 */
  maxDistanceCost?: number;
  /** Smallest radius of a seeded primitive (distance units); default 1.5 voxel */
  minRadius?: number;
  /** Blend width of the seeded links (distance units); default 1 voxel */
  k?: number;
  angle?: number;
  /** Fewest samples per cluster; default 8 */
  minPoints?: number;
  /** Roughness of a tree (roughness.ts treeRoughness); a candidate may raise it by at most `maxRoughnessRise` */
  roughness?: (tree: SdfNode) => number;
  /** Allowed relative rise of `roughness`; default 0.05 */
  maxRoughnessRise?: number;
  log?: (msg: string) => void;
}

/** Feature pass on a refined left-deep chain; returns the input when nothing is accepted. */
export function featurePass(start: RefineResult, samples: SampleSet, o: FeaturePassOptions): { res: RefineResult; added: string[] } {
  const vs = o.voxel;
  const links0 = treeToLinks(start.tree);
  if (!links0) return { res: start, added: [] };
  const score = (tree: SdfNode) => {
    const { param, raw } = parameterize(tree);
    const obj = makeObjective(param, samples, 'analytic', undefined, { ...o.normalTerm, weight: 1 });
    return { d: obj.distanceLoss(raw), n: obj.normal!.terms(raw).normal };
  };
  let cur = start, s0 = score(cur.tree);
  let rough0 = o.roughness ? o.roughness(cur.tree) : 0;
  let room = o.room;
  const added: string[] = [];
  for (let round = 0; round < (o.rounds ?? 2) && room > 0; round++) {
    const clusters = featureClusters(cur.tree, samples, { voxel: vs, mirror: o.mirror, angle: o.angle, minPoints: o.minPoints }).slice(0, o.clusters ?? 3);
    let best: { res: RefineResult; s: { d: number; n: number }; kind: string; used: number; rough: number } | null = null;
    for (const cl of clusters) {
      const off = o.mirror ? Math.abs(cl.centre[o.mirror.axis] - o.mirror.center) : 0;
      const pair = !!o.mirror && off > vs;
      const used = pair ? 2 : 1;
      if (used > room) continue;
      for (const cand of featureCandidates(cl, vs, o.minRadius ?? 1.5 * vs)) {
        const links: Link[] = [...treeToLinks(cur.tree)!, { op: cand.op, k: o.k ?? vs, node: cand.node }];
        if (pair) links.push({ op: cand.op, k: o.k ?? vs, node: mirrorNode(cand.node, o.mirror!) });
        const tree = linksToTree(links);
        const ties = o.tiesOf(tree);
        // only the seeded links (and their blend widths) move: the rest of the fit stays as polished
        const ranges = linkParamRanges(links);
        const mask = new Array<boolean>(ranges[ranges.length - 1][1]).fill(false);
        for (let j = 0; j < used; j++) {
          mask[j] = true; // k of the j-th outermost link
          const [a, b] = ranges[links.length - 1 - j];
          for (let i = a; i < b; i++) mask[i] = true;
        }
        const r = refine(tree, samples, { ...o.refine, normalTerm: o.normalTerm, mask, ...(ties ? { ties } : {}) });
        const s = score(r.tree);
        const rough = o.roughness ? o.roughness(r.tree) : 0;
        const ok = s.n < s0.n * (1 - (o.minGain ?? 0.03)) && s.d <= s0.d * (1 + (o.maxDistanceCost ?? 0.03)) &&
          (!o.roughness || rough <= rough0 * (1 + (o.maxRoughnessRise ?? 0.05)));
        o.log?.(`feature ${cand.kind}${pair ? ':pair' : ''} at (${cl.centre.map((v) => v.toFixed(2)).join(', ')}), ${cl.points.length} pts: normal ${s0.n.toFixed(4)} -> ${s.n.toFixed(4)}, distance ${(s.d / s0.d - 1) * 100 > 0 ? '+' : ''}${((s.d / s0.d - 1) * 100).toFixed(1)}%${o.roughness ? `, roughness ${rough0.toFixed(3)} -> ${rough.toFixed(3)}` : ''}${ok ? '' : ' (rejected)'}`);
        if (!ok) continue;
        if (!best || s.n + s.d / (vs * vs) < best.s.n + best.s.d / (vs * vs)) best = { res: r, s, kind: cand.kind + (pair ? ':pair' : ''), used, rough };
      }
    }
    if (!best || !o.guard(cur.tree, best.res.tree)) {
      if (best) o.log?.(`feature ${best.kind} rejected by the guard`);
      break;
    }
    cur = best.res; s0 = best.s; room -= best.used; rough0 = best.rough;
    added.push(best.kind);
  }
  return { res: cur, added };
}
