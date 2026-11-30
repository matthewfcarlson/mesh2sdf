/** Random SDF programs shared by the codegen tests (Node and Dawn). */

import {
  box, capsule, cylinder, ellipsoid, intersect, plane, rotate, roundBox, roundCone, roundCylinder, scale, smoothSubtract, smoothUnion, sphere, subtract,
  torus, translate, union, type SdfNode,
} from '../src/rpn';

/** Deterministic PRNG (mulberry32). */
export function rng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const pick = <T>(r: () => number, xs: readonly T[]): T => xs[Math.floor(r() * xs.length)];
const range = (r: () => number, lo: number, hi: number) => lo + (hi - lo) * r();

/** `extra`: draw from the newer kinds too (roundBox, capsule, ellipsoid); default off (keeps the old streams). */
export function randomLeaf(r: () => number, allowPlane = true, extra = false, sharp = false): SdfNode {
  const base = allowPlane ? ['sphere', 'box', 'cylinder', 'torus', 'plane'] : ['sphere', 'box', 'cylinder', 'torus'];
  const kind = pick(r, extra ? [...base, 'roundBox', 'capsule', 'ellipsoid', ...(sharp ? ['roundCone', 'roundCylinder'] : [])] : base);
  switch (kind) {
    case 'roundCone': return roundCone(range(r, 0.03, 0.3), range(r, 0.03, 0.3), range(r, 0.05, 0.4));
    case 'roundCylinder': return roundCylinder(range(r, 0.05, 0.35), range(r, 0.01, 0.2), range(r, 0.01, 0.1));
    case 'roundBox': return roundBox(range(r, 0.03, 0.3), range(r, 0.03, 0.3), range(r, 0.03, 0.3), range(r, 0.02, 0.15));
    case 'capsule': return capsule(range(r, 0.05, 0.3), range(r, 0.05, 0.4));
    case 'ellipsoid': return ellipsoid(range(r, 0.05, 0.5), range(r, 0.05, 0.5), range(r, 0.05, 0.5));
    case 'sphere': return sphere(range(r, 0.1, 0.5));
    case 'box': return box(range(r, 0.05, 0.4), range(r, 0.05, 0.4), range(r, 0.05, 0.4));
    case 'cylinder': return cylinder(range(r, 0.05, 0.3), range(r, 0.1, 0.5));
    case 'torus': return torus(range(r, 0.2, 0.45), range(r, 0.03, 0.15));
    default: return plane(range(r, -1, 1), range(r, -1, 1) + 0.01, range(r, -1, 1), range(r, -0.3, 0.3));
  }
}

export function randomXform(r: () => number, child: SdfNode, depth: number): SdfNode {
  let n = child;
  for (let i = 0; i < depth; i++) {
    const t = r();
    if (t < 0.45) n = translate(n, range(r, -0.6, 0.6), range(r, -0.6, 0.6), range(r, -0.6, 0.6));
    else if (t < 0.85) n = rotate(n, range(r, -1, 1), range(r, -1, 1), range(r, -1, 1), range(r, -1, 1) + 0.05);
    else n = scale(n, range(r, 0.6, 1.5));
  }
  return n;
}

function op(r: () => number, a: SdfNode, b: SdfNode, ops: readonly string[]): SdfNode {
  switch (pick(r, ops)) {
    case 'union': return union(a, b);
    case 'intersect': return intersect(a, b);
    case 'subtract': return subtract(a, b);
    case 'smoothUnion': return smoothUnion(a, b, pick(r, [0, range(r, 0.02, 0.3)]));
    default: return smoothSubtract(a, b, pick(r, [0, range(r, 0.02, 0.3)]));
  }
}

const ALL_OPS = ['union', 'intersect', 'subtract', 'smoothUnion', 'smoothSubtract'] as const;

/**
 * Random tree (all opcodes, nested transforms, any shape). Value-stack depth
 * stays <= 1 + maxDepth, so the interpreter can evaluate it.
 */
export function randomTree(r: () => number, maxDepth = 4, extra = false, sharp = false): SdfNode {
  const build = (depth: number): SdfNode => {
    if (depth >= maxDepth || r() < 0.25) return randomXform(r, randomLeaf(r, true, extra, sharp), Math.floor(r() * 3));
    const n = op(r, build(depth + 1), build(depth + 1), ALL_OPS);
    return r() < 0.4 ? randomXform(r, n, 1 + Math.floor(r() * 2)) : n;
  };
  return build(0);
}

/**
 * Left-deep chain of n primitives (the fitter's shape): translate(rotate(leaf))
 * operands, mostly unions with some subtractions / smooth ops, the odd
 * intersect with a large box and occasional nested scale scopes.
 */
export function randomChain(r: () => number, n: number, spread = 1.2, extra = false, sharp = false): SdfNode {
  const operand = () => {
    let leaf = randomLeaf(r, false, extra, sharp);
    if (r() < 0.15) leaf = scale(leaf, range(r, 0.7, 1.4));
    const t = translate(rotate(leaf, range(r, -1, 1), range(r, -1, 1), range(r, -1, 1), range(r, -1, 1) + 0.05),
      range(r, -spread, spread), range(r, -spread, spread), range(r, -spread, spread));
    return t;
  };
  let t: SdfNode = operand();
  for (let i = 1; i < n; i++) {
    const x = r();
    if (x < 0.01) t = intersect(t, box(2 * spread, 2 * spread, 2 * spread));
    else if (x < 0.55) t = union(t, operand());
    else if (x < 0.75) t = smoothUnion(t, operand(), range(r, 0.02, 0.2));
    else if (x < 0.9) t = subtract(t, operand());
    else t = smoothSubtract(t, operand(), range(r, 0.02, 0.15));
  }
  return t;
}

/** Uniform random points in a cube [-h, h]^3 (flat xyz). */
export function randomPoints(r: () => number, n: number, h: number): Float32Array {
  const out = new Float32Array(n * 3);
  for (let i = 0; i < out.length; i++) out[i] = range(r, -h, h);
  return out;
}
