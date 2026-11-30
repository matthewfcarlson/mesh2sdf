/**
 * Parameter vector <-> SdfNode tree mapping.
 *
 * The optimizer works on an unconstrained "raw" vector. Each tree node owns a
 * contiguous block of raw entries, assigned in pre-order (node before its
 * children). Raw entries map to "natural" values (the ones stored in the tree)
 * by their kind:
 *
 *   free    value = raw                      (translation, plane offset)
 *   log     value = exp(raw)                 (radii, half extents, scale, smooth k: > 0)
 *   quat    q = raw / |raw|  (4 entries)     (rotation, always unit)
 *   normal  n = raw / |raw|  (3 entries)     (plane normal, always unit)
 *
 * `units` tells the optimizer how to scale the step size: 'length' entries
 * move in world units (scaled by the field extent), 'scalar' entries are
 * already relative (log space or unit vectors).
 */

import type { SdfNode } from '../rpn/tree';

export type ParamKind = 'free' | 'log' | 'quat' | 'normal';

export interface ParamSpec {
  /** Human-readable name, e.g. "n2.translate.t" */
  name: string;
  kind: ParamKind;
  /** First raw index */
  index: number;
  /** Number of raw entries (1 for free/log, 4 quat, 3 normal) */
  size: number;
  units: 'length' | 'scalar';
}

export interface Parameterization {
  /** Tree whose structure (not values) the parameter vector describes */
  template: SdfNode;
  /** Raw vector length */
  size: number;
  specs: ParamSpec[];
}

interface LayoutEntry {
  field: string;
  kind: ParamKind;
  size: number;
  units: 'length' | 'scalar';
}

/** Per-node parameter layout (shared by parameterize, decode and compile). */
export function nodeLayout(n: SdfNode): LayoutEntry[] {
  switch (n.type) {
    case 'sphere': return [{ field: 'r', kind: 'log', size: 1, units: 'scalar' }];
    case 'box': return [0, 1, 2].map((i) => ({ field: `h${i}`, kind: 'log' as const, size: 1, units: 'scalar' as const }));
    case 'cylinder': return [
      { field: 'r', kind: 'log', size: 1, units: 'scalar' },
      { field: 'halfHeight', kind: 'log', size: 1, units: 'scalar' },
    ];
    case 'torus': return [
      { field: 'major', kind: 'log', size: 1, units: 'scalar' },
      { field: 'minor', kind: 'log', size: 1, units: 'scalar' },
    ];
    case 'plane': return [
      { field: 'n', kind: 'normal', size: 3, units: 'scalar' },
      { field: 'offset', kind: 'free', size: 1, units: 'length' },
    ];
    case 'roundBox': return ['h0', 'h1', 'h2', 'r'].map((field) => ({ field, kind: 'log' as const, size: 1, units: 'scalar' as const }));
    case 'capsule': return [
      { field: 'r', kind: 'log', size: 1, units: 'scalar' },
      { field: 'halfHeight', kind: 'log', size: 1, units: 'scalar' },
    ];
    case 'ellipsoid': return [0, 1, 2].map((i) => ({ field: `r${i}`, kind: 'log' as const, size: 1, units: 'scalar' as const }));
    case 'roundCone': return ['r1', 'r2', 'halfHeight'].map((field) => ({ field, kind: 'log' as const, size: 1, units: 'scalar' as const }));
    case 'roundCylinder': return ['r', 'halfHeight', 'rr'].map((field) => ({ field, kind: 'log' as const, size: 1, units: 'scalar' as const }));
    case 'union': case 'intersect': case 'subtract': return [];
    case 'smoothUnion': case 'smoothSubtract': return [{ field: 'k', kind: 'log', size: 1, units: 'scalar' }];
    case 'translate': return [0, 1, 2].map((i) => ({ field: `t${i}`, kind: 'free' as const, size: 1, units: 'length' as const }));
    case 'rotate': return [{ field: 'q', kind: 'quat', size: 4, units: 'scalar' }];
    case 'scale': return [{ field: 's', kind: 'log', size: 1, units: 'scalar' }];
  }
}

/** Natural parameter values of a node, flattened in layout order. */
function nodeValues(n: SdfNode): number[] {
  switch (n.type) {
    case 'sphere': return [n.r];
    case 'box': return [...n.h];
    case 'cylinder': return [n.r, n.halfHeight];
    case 'torus': return [n.major, n.minor];
    case 'plane': return [...n.n, n.offset];
    case 'roundBox': return [...n.h, n.r];
    case 'capsule': return [n.r, n.halfHeight];
    case 'ellipsoid': return [...n.r];
    case 'roundCone': return [n.r1, n.r2, n.halfHeight];
    case 'roundCylinder': return [n.r, n.halfHeight, n.rr];
    case 'union': case 'intersect': case 'subtract': return [];
    case 'smoothUnion': case 'smoothSubtract': return [n.k];
    case 'translate': return [...n.t];
    case 'rotate': return [...n.q];
    case 'scale': return [n.s];
  }
}

export function children(n: SdfNode): SdfNode[] {
  switch (n.type) {
    case 'union': case 'intersect': case 'subtract': case 'smoothUnion': case 'smoothSubtract': return [n.a, n.b];
    case 'translate': case 'rotate': case 'scale': return [n.child];
    default: return [];
  }
}

const MIN_POSITIVE = 1e-6;

/** Build the parameterization of `tree` and its raw vector. */
export function parameterize(tree: SdfNode): { param: Parameterization; raw: Float64Array } {
  const specs: ParamSpec[] = [];
  const raw: number[] = [];
  let nodeId = 0;
  const walk = (n: SdfNode) => {
    const id = nodeId++;
    const vals = nodeValues(n);
    let k = 0;
    for (const e of nodeLayout(n)) {
      specs.push({ name: `n${id}.${n.type}.${e.field}`, kind: e.kind, index: raw.length, size: e.size, units: e.units });
      const v = vals.slice(k, k + e.size);
      k += e.size;
      if (e.kind === 'log') raw.push(Math.log(Math.max(v[0], MIN_POSITIVE)));
      else raw.push(...v);
    }
    children(n).forEach(walk);
  };
  walk(tree);
  return { param: { template: tree, size: raw.length, specs }, raw: Float64Array.from(raw) };
}

/** Map a raw vector to natural values (same layout). */
export function rawToNatural(param: Parameterization, raw: ArrayLike<number>, out: Float64Array = new Float64Array(param.size)): Float64Array {
  for (const s of param.specs) {
    const i = s.index;
    if (s.kind === 'free') out[i] = raw[i];
    else if (s.kind === 'log') out[i] = Math.exp(raw[i]);
    else {
      let l = 0;
      for (let j = 0; j < s.size; j++) l += raw[i + j] * raw[i + j];
      l = Math.sqrt(l);
      for (let j = 0; j < s.size; j++) out[i + j] = l > 0 ? raw[i + j] / l : j === s.size - 1 ? 1 : 0;
    }
  }
  return out;
}

/**
 * Chain dL/d(natural) into dL/d(raw), in place-safe (gNat and out may alias).
 * `nat` must be rawToNatural(raw).
 */
export function naturalGradToRaw(
  param: Parameterization,
  raw: ArrayLike<number>,
  nat: ArrayLike<number>,
  gNat: ArrayLike<number>,
  out: Float64Array = new Float64Array(param.size)
): Float64Array {
  for (const s of param.specs) {
    const i = s.index;
    if (s.kind === 'free') out[i] = gNat[i];
    else if (s.kind === 'log') out[i] = gNat[i] * nat[i];
    else {
      // d(u/|u|)/du = (I - n n^T) / |u|
      let l = 0, dot = 0;
      for (let j = 0; j < s.size; j++) {
        l += raw[i + j] * raw[i + j];
        dot += nat[i + j] * gNat[i + j];
      }
      l = Math.sqrt(l) || 1;
      for (let j = 0; j < s.size; j++) out[i + j] = (gNat[i + j] - nat[i + j] * dot) / l;
    }
  }
  return out;
}

/** Renormalize quaternion/normal blocks of a raw vector in place (keeps step sizes meaningful). */
export function normalizeRaw(param: Parameterization, raw: Float64Array): Float64Array {
  for (const s of param.specs) {
    if (s.kind !== 'quat' && s.kind !== 'normal') continue;
    let l = 0;
    for (let j = 0; j < s.size; j++) l += raw[s.index + j] ** 2;
    l = Math.sqrt(l);
    if (l > 0) for (let j = 0; j < s.size; j++) raw[s.index + j] /= l;
    else raw[s.index + s.size - 1] = 1;
  }
  return raw;
}

/** Rebuild a concrete tree from a raw vector. */
export function decode(param: Parameterization, raw: ArrayLike<number>): SdfNode {
  const nat = rawToNatural(param, raw);
  let k = 0;
  const take = (count: number) => {
    const v = Array.from(nat.subarray(k, k + count));
    k += count;
    return v;
  };
  const walk = (n: SdfNode): SdfNode => {
    const count = nodeLayout(n).reduce((s, e) => s + e.size, 0);
    const v = take(count);
    switch (n.type) {
      case 'sphere': return { type: 'sphere', r: v[0] };
      case 'box': return { type: 'box', h: [v[0], v[1], v[2]] };
      case 'cylinder': return { type: 'cylinder', r: v[0], halfHeight: v[1] };
      case 'torus': return { type: 'torus', major: v[0], minor: v[1] };
      case 'plane': return { type: 'plane', n: [v[0], v[1], v[2]], offset: v[3] };
      case 'roundBox': return { type: 'roundBox', h: [v[0], v[1], v[2]], r: v[3] };
      case 'capsule': return { type: 'capsule', r: v[0], halfHeight: v[1] };
      case 'ellipsoid': return { type: 'ellipsoid', r: [v[0], v[1], v[2]] };
      case 'roundCone': return { type: 'roundCone', r1: v[0], r2: v[1], halfHeight: v[2] };
      case 'roundCylinder': return { type: 'roundCylinder', r: v[0], halfHeight: v[1], rr: v[2] };
      case 'union': case 'intersect': case 'subtract': {
        const a = walk(n.a);
        return { type: n.type, a, b: walk(n.b) };
      }
      case 'smoothUnion': case 'smoothSubtract': {
        const a = walk(n.a);
        return { type: n.type, a, b: walk(n.b), k: v[0] };
      }
      case 'translate': return { type: 'translate', t: [v[0], v[1], v[2]], child: walk(n.child) };
      case 'rotate': return { type: 'rotate', q: [v[0], v[1], v[2], v[3]], child: walk(n.child) };
      case 'scale': return { type: 'scale', s: v[0], child: walk(n.child) };
    }
  };
  return walk(param.template);
}
