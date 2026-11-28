/**
 * Point-based structure proposals: the greedy search's proposal generators
 * (greedy.ts proposeCandidates, proposals.ts proposeFromRegions /
 * proposeFromPeaks) driven by a sample set instead of a dense voxel grid.
 * Used by fitMesh with `sampling: { mode: 'surface' | 'hybrid' }`, where the
 * samples come from the mesh (surface-samples.ts) and carry exact distances
 * and normals.
 *
 * Grid notion -> point equivalent:
 *   voxel region (inside the mesh, outside the model, ...)  -> samples passing
 *     the same predicate on (ref, model at the sample)
 *   voxel count / centroid / PCA        -> volume-weighted sums with the
 *     sample measure mu_i = weight_i * (1 + |ref_i| / band) (the volume, in
 *     voxels, each sample stands for: the weights estimate the voxel sum)
 *   6-connected components               -> connectedPoints (samples closer
 *     than 1.5 spacings linked; residualClusters' hash cells fragment the
 *     sparse interior unless made coarse)
 *   26-neighbourhood residual maxima     -> maxima over the samples within
 *     max(sqrt(3) voxel, spacing)
 *   march along an axis from a seed      -> walk the samples of a tube of
 *     radius `spacing` around the axis line, in order, until the first
 *     sample outside the region (or a gap of 3 spacings)
 *   oriented surface samples             -> region samples with |ref| <=
 *     SURFACE_BAND voxels projected along their exact normal
 *
 * `spacing` is the 90th percentile nearest-neighbour distance of the set's
 * volume samples (all samples for surface-only sets), i.e. the coarsest
 * sample spacing inside a region; proposals are seeds for
 * the continuous refines, so their resolution only has to be good enough to
 * land in the right basin.
 */

import { box, cylinder, rotate, sphere, torus, translate, type SdfNode } from '../rpn/tree';
import {
  ALL_GENERATORS, orientedCylinder, proposeForComponent, SURFACE_BAND,
  type ComponentContext, type PeakOptions, type Proposal, type ProposalOptions, type SurfaceSamples, type V3,
} from './proposals';
import { makeRng, type SampleSet } from './samples';

const SQRT1_2 = Math.SQRT1_2;
/** Rotations taking the primitive's local Y axis to world X, Y, Z (as greedy.ts). */
const AXIS_QUATS: [number, number, number, number][] = [
  [0, 0, -SQRT1_2, SQRT1_2],
  [0, 0, 0, 1],
  [SQRT1_2, 0, 0, SQRT1_2],
];

/** A sample set prepared for point proposals. */
export interface PointSpace {
  set: SampleSet;
  n: number;
  /** Tolerance length scale (the fit's nominal voxel) */
  vs: number;
  /** Coarsest typical sample spacing (90th percentile nearest-neighbour distance) */
  spacing: number;
  /** Volume edge (proposals' size bound) */
  extent: number;
  /** Volume (in voxels) each sample stands for */
  measure: Float64Array;
  /** Indices of the samples within `r` of a point (spatial hash, cell edge `spacing`) */
  near(p: V3, r: number): number[];
}

const dist = (a: V3, b: V3) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);

export function makePointSpace(
  set: SampleSet, opts: { vs: number; band: number; extent: number; spacing?: number; volumeWeight?: number }
): PointSpace {
  const n = set.x.length;
  const measure = new Float64Array(n);
  const kindOf = (set as { kind?: Uint8Array }).kind;
  const vw = opts.volumeWeight ?? 1;
  for (let i = 0; i < n; i++) {
    measure[i] = (set.weight[i] * (1 + Math.abs(set.ref[i]) / opts.band)) / (kindOf && kindOf[i] === 1 ? vw : 1);
  }
  // Spatial hashes keyed by cell edge (one per query radius, built lazily).
  let lo = [Infinity, Infinity, Infinity];
  for (let i = 0; i < n; i++) lo = [Math.min(lo[0], set.x[i]), Math.min(lo[1], set.y[i]), Math.min(lo[2], set.z[i])];
  const K = 1 << 16;
  const hashes = new Map<number, Map<number, number[]>>();
  const build = (cell: number) => {
    let cells = hashes.get(cell);
    if (!cells) {
      cells = new Map();
      for (let i = 0; i < n; i++) {
        const k = ((Math.floor((set.z[i] - lo[2]) / cell) + 1) * K + Math.floor((set.y[i] - lo[1]) / cell) + 1) * K + Math.floor((set.x[i] - lo[0]) / cell) + 1;
        const l = cells.get(k);
        if (l) l.push(i); else cells.set(k, [i]);
      }
      hashes.set(cell, cells);
    }
    return cells;
  };
  const query = (p: V3, r: number, cell: number) => {
    const cells = build(cell);
    const out: number[] = [];
    const cx = Math.floor((p[0] - lo[0]) / cell) + 1, cy = Math.floor((p[1] - lo[1]) / cell) + 1, cz = Math.floor((p[2] - lo[2]) / cell) + 1;
    const m = Math.ceil(r / cell);
    for (let dz = -m; dz <= m; dz++)
      for (let dy = -m; dy <= m; dy++)
        for (let dx = -m; dx <= m; dx++) {
          const l = cells.get(((cz + dz) * K + cy + dy) * K + cx + dx);
          if (!l) continue;
          for (const i of l) if (Math.hypot(set.x[i] - p[0], set.y[i] - p[1], set.z[i] - p[2]) <= r) out.push(i);
        }
    return out;
  };
  // cell edges: powers of two times vs, at least the radius (27 cells per query)
  const cellFor = (r: number) => opts.vs * 2 ** Math.max(-2, Math.ceil(Math.log2(r / opts.vs)));
  let spacing = opts.spacing ?? 0;
  if (!spacing) {
    // 90th percentile nearest-neighbour distance over a deterministic subset
    // (of the volume samples when the set has them: the sparsest part)
    const kind = kindOf;
    const pool = kind && kind.some((k) => k === 1) ? Array.from({ length: n }, (_, i) => i).filter((i) => kind[i] === 1) : null;
    const rng = makeRng(5);
    const d: number[] = [];
    for (let t = 0; t < Math.min(pool ? pool.length : n, 600); t++) {
      const i = pool ? pool[Math.floor(rng() * pool.length)] : Math.floor(rng() * n);
      const p: V3 = [set.x[i], set.y[i], set.z[i]];
      let best = Infinity;
      for (let r = opts.vs; r <= opts.extent && best === Infinity; r *= 2) {
        for (const j of query(p, r, cellFor(r))) if (j !== i) best = Math.min(best, dist(p, [set.x[j], set.y[j], set.z[j]]));
      }
      if (Number.isFinite(best)) d.push(best);
    }
    d.sort((a, b) => a - b);
    spacing = Math.max(0.5 * opts.vs, d.length ? d[Math.floor(0.9 * (d.length - 1))] : opts.vs);
  }
  return { set, n, vs: opts.vs, spacing, extent: opts.extent, measure, near: (p, r) => query(p, r, cellFor(r)) };
}

const pos = (s: PointSpace, i: number): V3 => [s.set.x[i], s.set.y[i], s.set.z[i]];

/**
 * Extent of the region along +axis / -axis from point p (distance to the last
 * region sample before the first non-region sample in a tube around the line).
 */
function axisRun(s: PointSpace, p: V3, axis: number, inRegion: (j: number) => boolean, cand: number[]): [number, number] {
  const r = s.spacing;
  const tube: { t: number; inside: boolean }[] = [];
  for (const j of cand) {
    const q = pos(s, j);
    let d2 = 0;
    for (let k = 0; k < 3; k++) if (k !== axis) d2 += (q[k] - p[k]) ** 2;
    if (d2 <= r * r) tube.push({ t: q[axis] - p[axis], inside: inRegion(j) });
  }
  const out: [number, number] = [0, 0];
  [1, -1].forEach((dir, k) => {
    const side = tube.filter((e) => e.t * dir > 0).map((e) => ({ t: e.t * dir, inside: e.inside })).sort((a, b) => a.t - b.t);
    let last = 0;
    for (const e of side) {
      if (!e.inside || e.t - last > 3 * r) break;
      last = e.t;
    }
    out[k] = last;
  });
  return out;
}

/** All indices 0..n-1 (for tube scans). */
const allIdx = (s: PointSpace) => Array.from({ length: s.n }, (_, i) => i);

/**
 * Point version of greedy.ts proposeCandidates: axis-aligned sphere / box /
 * cylinders / tori at the deepest sample of the region.
 */
export function pointAxisCandidates(
  s: PointSpace, model: ArrayLike<number> | null, op: 'union' | 'subtract', kinds: string[]
): Proposal[] {
  const ref = s.set.ref, vs = s.vs, tol = 0.5 * vs;
  const inRegion = (j: number) =>
    op === 'union' ? ref[j] < -tol && (!model || model[j] > tol) : ref[j] > tol && !!model && model[j] < -tol;
  const score = (j: number) =>
    op === 'union' ? Math.min(-ref[j], model ? model[j] : Infinity) : Math.min(ref[j], -model![j]);
  let seed = -1, best = 0, vol = 0;
  const cen: V3 = [0, 0, 0];
  const region: number[] = [];
  for (let j = 0; j < s.n; j++) {
    if (!inRegion(j)) continue;
    region.push(j);
    const m = s.measure[j];
    vol += m;
    cen[0] += m * s.set.x[j]; cen[1] += m * s.set.y[j]; cen[2] += m * s.set.z[j];
    const sc = score(j);
    if (sc > best) { best = sc; seed = j; }
  }
  if (seed < 0 || best < vs || vol < 8) return [];
  cen[0] /= vol; cen[1] /= vol; cen[2] /= vol;
  const c = pos(s, seed);
  const rho = best;
  const all = allIdx(s);
  const ext = [0, 1, 2].map((a) => axisRun(s, c, a, inRegion, all));
  const half = ext.map(([p, m]) => (p + m + s.spacing) / 2);
  const shift = ext.map(([p, m]) => (p - m) / 2);
  const cs: V3 = [c[0] + shift[0], c[1] + shift[1], c[2] + shift[2]];
  const out: Proposal[] = [];
  const add = (kind: string, node: SdfNode) => out.push({ op, kind, node });
  if (kinds.includes('sphere')) add('sphere', translate(sphere(rho), ...c));
  if (kinds.includes('box')) add('box', translate(rotate(box(half[0], half[1], half[2]), 0, 0, 0, 1), ...cs));
  for (let a = 0; a < 3; a++) {
    if (kinds.includes('cylinder')) {
      const t: V3 = [...c];
      t[a] = cs[a];
      add(`cylinder${'xyz'[a]}`, translate(rotate(cylinder(rho, half[a]), ...AXIS_QUATS[a]), ...t));
    }
  }
  if (kinds.includes('torus')) {
    // a hole: the samples nearest the region centroid are not in the region
    const nb = s.near(cen, s.spacing);
    let nearest = -1, nd = Infinity;
    for (const j of nb) { const d = dist(cen, pos(s, j)); if (d < nd) { nd = d; nearest = j; } }
    if (nearest < 0 || !inRegion(nearest)) {
      for (let a = 0; a < 3; a++) {
        let sum = 0;
        for (const j of region) {
          const p = pos(s, j);
          let d2 = 0;
          for (let k = 0; k < 3; k++) if (k !== a) d2 += (p[k] - cen[k]) ** 2;
          sum += s.measure[j] * Math.sqrt(d2);
        }
        const major = sum / vol;
        if (major > rho) add(`torus${'xyz'[a]}`, translate(rotate(torus(major, rho), ...AXIS_QUATS[a]), ...cen));
      }
    }
  }
  return out;
}

/**
 * Connected components of a subset of the samples, linking samples closer
 * than r (union-find over the spatial hash). A radius graph rather than
 * residualClusters' 26-connected hash cells: with jittered volume samples
 * one per cell, neighbours can land two hash cells apart and the interior
 * fragments unless the cells are made coarse.
 */
export function connectedPoints(s: PointSpace, subset: number[], r: number): number[][] {
  const local = new Map<number, number>();
  subset.forEach((j, k) => local.set(j, k));
  const parent = subset.map((_, k) => k);
  const find = (k: number): number => {
    while (parent[k] !== k) { parent[k] = parent[parent[k]]; k = parent[k]; }
    return k;
  };
  subset.forEach((j, k) => {
    for (const i of s.near(pos(s, j), r)) {
      const m = local.get(i);
      if (m === undefined || m === k) continue;
      const a = find(k), b = find(m);
      if (a !== b) parent[Math.max(a, b)] = Math.min(a, b);
    }
  });
  const groups = new Map<number, number[]>();
  subset.forEach((j, k) => {
    const g = find(k);
    const l = groups.get(g);
    if (l) l.push(j); else groups.set(g, [j]);
  });
  return [...groups.values()];
}

/** Point version of proposeFromRegions (components: connectedPoints). */
export function pointRegions(
  s: PointSpace, model: ArrayLike<number> | null, op: 'union' | 'subtract', options: ProposalOptions = {}
): Proposal[] {
  const gens = new Set(options.generators ?? ALL_GENERATORS);
  const kinds = new Set(options.kinds ?? ['sphere', 'box', 'cylinder', 'torus', 'plane']);
  const ref = s.set.ref, vs = s.vs, tol = 0.5 * vs;
  if (op === 'subtract' && !model) return [];
  const { nx, ny, nz } = s.set;
  if (!nx || !ny || !nz) throw new Error('pointRegions: the sample set needs normals');
  const inRegion = (j: number) =>
    op === 'union' ? ref[j] < -tol && (!model || model[j] > tol) : ref[j] > tol && model![j] < -tol;
  const score = (j: number) => (op === 'union' ? Math.min(-ref[j], model ? model[j] : Infinity) : Math.min(ref[j], -model![j]));
  const region: number[] = [];
  let globalSeed = -1, globalBest = 0;
  for (let j = 0; j < s.n; j++) {
    if (!inRegion(j)) continue;
    region.push(j);
    if (score(j) > globalBest) { globalBest = score(j); globalSeed = j; }
  }
  if (!region.length) return [];
  const comps = connectedPoints(s, region, 1.5 * s.spacing)
    .map((members) => {
      let vol = 0;
      for (const j of members) vol += s.measure[j];
      return { members, vol };
    })
    .filter((c) => c.vol >= (options.minComponentSize ?? 8))
    .sort((a, b) => b.vol - a.vol)
    .slice(0, options.maxComponents ?? 3);
  const sgn = op === 'union' ? 1 : -1;
  const rng = makeRng(options.seed ?? 11);
  const out: Proposal[] = [];
  const push = (kind: string, node: SdfNode) => {
    if (kinds.has(kind.split(':')[0])) out.push({ op, kind, node });
  };
  const ctx: ComponentContext = {
    op, gens, kinds, vs, extent: s.extent, rng, ringGap: Math.max(1.5 * vs, 1.5 * s.spacing),
    ransacIterations: options.ransacIterations, push,
  };
  for (const { members } of comps) {
    let depth = 0, deepest = members[0];
    for (const j of members) if (score(j) > depth) { depth = score(j); deepest = j; }
    const surf: SurfaceSamples = { p: [], n: [] };
    for (const j of members) {
      if (Math.abs(ref[j]) > SURFACE_BAND * vs) continue;
      const nv: V3 = [nx[j], ny[j], nz[j]];
      const l = Math.hypot(nv[0], nv[1], nv[2]);
      if (!(l > 0.5)) continue;
      surf.p.push([s.set.x[j] - nv[0] * ref[j], s.set.y[j] - nv[1] * ref[j], s.set.z[j] - nv[2] * ref[j]]);
      surf.n.push([(sgn * nv[0]) / l, (sgn * nv[1]) / l, (sgn * nv[2]) / l]);
    }
    proposeForComponent({
      pts: members.map((j) => pos(s, j)), wts: members.map((j) => s.measure[j]),
      deepest: pos(s, deepest), depth, hasGlobalSeed: members.includes(globalSeed), surf,
    }, ctx);
  }
  return out;
}

/** Point version of proposeFromPeaks (local maxima of the residual score over the samples). */
export function pointPeaks(s: PointSpace, model: ArrayLike<number>, op: 'union' | 'subtract', options: PeakOptions = {}): Proposal[] {
  const kinds = new Set(options.kinds ?? ['sphere', 'box', 'cylinder']);
  const ref = s.set.ref, vs = s.vs;
  const minScore = (options.minScoreVoxels ?? 0.5) * vs;
  const score = new Float64Array(s.n);
  for (let j = 0; j < s.n; j++) {
    const v = op === 'union' ? Math.min(-ref[j], model[j] - ref[j]) : Math.min(ref[j], ref[j] - model[j]);
    score[j] = v > 0 ? v : 0;
  }
  const rN = Math.max(Math.sqrt(3) * vs, s.spacing);
  const seeds: number[] = [];
  for (let j = 0; j < s.n; j++) {
    const sc = score[j];
    if (sc < minScore) continue;
    let isMax = true;
    for (const k of s.near(pos(s, j), rN)) {
      if (k !== j && (score[k] > sc || (score[k] === sc && k < j))) { isMax = false; break; }
    }
    if (isMax) seeds.push(j);
  }
  seeds.sort((a, b) => score[b] - score[a]);
  const hs = options.halfSpace;
  const kept: { c: V3; rad: number }[] = [];
  for (const j of seeds) {
    if (kept.length >= (options.maxSeeds ?? 6)) break;
    const c = pos(s, j);
    if (hs && c[hs.axis] < hs.center - 0.5 * vs) continue;
    const rad = Math.abs(ref[j]);
    if (kept.some((k) => dist(k.c, c) < Math.max(k.rad, rad, 1.5 * vs))) continue;
    kept.push({ c, rad });
  }
  const out: Proposal[] = [];
  const inRegion = (j: number) => score[j] > 0.25 * vs;
  const all = allIdx(s);
  for (const { c, rad } of kept) {
    if (kinds.has('sphere')) out.push({ op, kind: 'sphere:peak', node: translate(sphere(Math.max(0.5 * vs, rad)), ...c) });
    const ext = [0, 1, 2].map((a) => axisRun(s, c, a, inRegion, all));
    const half = ext.map(([p, m]) => Math.max(0.5 * vs, (p + m + s.spacing) / 2));
    const cs = c.map((v, a) => v + (ext[a][0] - ext[a][1]) / 2) as V3;
    if (kinds.has('box')) out.push({ op, kind: 'box:peak', node: translate(rotate(box(half[0], half[1], half[2]), 0, 0, 0, 1), ...cs) });
    if (kinds.has('cylinder')) {
      const a = half.indexOf(Math.max(...half));
      const axis: V3 = [0, 0, 0];
      axis[a] = 1;
      const radius = Math.max(0.5 * vs, Math.min(...half.filter((_, k) => k !== a)));
      const t = [...c] as V3;
      t[a] = cs[a];
      out.push({ op, kind: 'cylinder:peak', node: orientedCylinder(t, axis, radius, half[a]) });
      const sIdx = half.indexOf(Math.min(...half));
      if (sIdx !== a) {
        const dAxis: V3 = [0, 0, 0];
        dAxis[sIdx] = 1;
        const others = half.filter((_, k) => k !== sIdx);
        const td = [...c] as V3;
        td[sIdx] = cs[sIdx];
        out.push({ op, kind: 'cylinder:peak-disk', node: orientedCylinder(td, dAxis, (others[0] + others[1]) / 2, half[sIdx]) });
      }
    }
  }
  return out;
}
