/**
 * Deterministic synthetic "fit-like" SDF programs for scaling tests and
 * benchmarks: left-deep chains of N primitives scattered over a blobby
 * surface (like a greedy fit of a mesh), mixing spheres, boxes, cylinders,
 * tori and capsule-like smooth unions, joined by union / subtract / smooth
 * ops, each wrapped in translate + rotate (and sometimes scale).
 */

import {
  box, cylinder, rotateAxisAngle, scale, smoothSubtract, smoothUnion, sphere, subtract, torus, translate, union,
  type SdfNode,
} from '../src/rpn/tree';

/** Small deterministic PRNG (mulberry32). */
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

export interface SyntheticOptions {
  seed?: number;
  /** Fraction of subtract links (default 0.15) */
  subtractFraction?: number;
  /** Fraction of smooth links (default 0.3) */
  smoothFraction?: number;
  /** Include tori (default true) */
  tori?: boolean;
  /** Fraction of capsule-like nested smooth unions as the b side (default 0.08; makes the tree not purely left-deep) */
  capsuleFraction?: number;
}

/**
 * Left-deep chain of `n` primitives inside roughly [-1, 1]^3: a few large
 * primitives first, then progressively smaller ones on the surface of an
 * ellipsoid-ish blob (sizes shrink like a greedy fit's).
 */
export function syntheticChain(n: number, opts: SyntheticOptions = {}): SdfNode {
  const r = rng(opts.seed ?? 1);
  const subF = opts.subtractFraction ?? 0.15, smF = opts.smoothFraction ?? 0.3, capF = opts.capsuleFraction ?? 0.08;
  const leaf = (size: number): SdfNode => {
    const k = Math.floor(r() * (opts.tori === false ? 3 : 4));
    if (k === 0) return sphere(size);
    if (k === 1) return box(size * (0.5 + r()), size * (0.5 + r()), size * (0.5 + r()));
    if (k === 2) return cylinder(size * (0.4 + 0.6 * r()), size * (0.5 + r()));
    return torus(size, size * (0.2 + 0.2 * r()));
  };
  const place = (node: SdfNode, i: number): SdfNode => {
    // point on a squashed blob, pushed slightly inward for small primitives
    const u = r() * 2 - 1, phi = r() * Math.PI * 2, s = Math.sqrt(1 - u * u);
    const rad = i < 3 ? 0.15 * r() : 0.55 + 0.25 * Math.sin(3 * phi) * s;
    let t = rotateAxisAngle(node, r() - 0.5, r() - 0.5, r() - 0.5 || 0.1, r() * Math.PI);
    if (r() < 0.1) t = scale(t, 0.7 + 0.6 * r());
    return translate(t, rad * s * Math.cos(phi), 0.7 * rad * u, 0.8 * rad * s * Math.sin(phi));
  };
  const sizeOf = (i: number) => (i < 3 ? 0.45 + 0.15 * r() : Math.max(0.04, 0.35 * Math.pow(i + 1, -0.35)) * (0.6 + 0.8 * r()));
  let tree = place(leaf(sizeOf(0)), 0);
  for (let i = 1, count = 1; count < n; i++) {
    const size = sizeOf(i);
    const capsule = r() < capF && i > 3 && count + 2 <= n;
    count += capsule ? 2 : 1;
    const b = place(capsule
      ? smoothUnion(translate(sphere(size * 0.5), 0, -size, 0), translate(sphere(size * 0.5), 0, size, 0), size * 0.3)
      : leaf(size), i);
    const x = r();
    const sub = i > 2 && x < subF;
    const smooth = r() < smF;
    const k = size * 0.3;
    tree = sub ? (smooth ? smoothSubtract(tree, b, k) : subtract(tree, b)) : (smooth ? smoothUnion(tree, b, k) : union(tree, b));
  }
  return tree;
}

/** Number of leaves of a synthetic chain built with capsules (2 leaves each). */
export function leafCount(t: SdfNode): number {
  if ('a' in t) return leafCount(t.a) + leafCount(t.b);
  if ('child' in t) return leafCount(t.child);
  return 1;
}

/**
 * Replicate a (fitted) tree into a larger left-deep chain: copies of its
 * links, each copy shifted / rotated slightly, until `n` primitives.
 */
export function replicateTree(tree: SdfNode, n: number, seed = 7, jitter = 0.05): SdfNode {
  const links: { op: SdfNode['type']; node: SdfNode; k?: number }[] = [];
  let t = tree;
  while (t.type === 'union' || t.type === 'subtract' || t.type === 'smoothUnion' || t.type === 'smoothSubtract' || t.type === 'intersect') {
    links.push({ op: t.type, node: t.b, k: 'k' in t ? t.k : undefined });
    t = t.a;
  }
  links.push({ op: 'union', node: t });
  links.reverse();
  const r = rng(seed);
  let out: SdfNode | null = null;
  let count = 0;
  for (let rep = 0; count < n; rep++) {
    for (const l of links) {
      if (count >= n) break;
      const node = rep === 0 ? l.node
        : translate(rotateAxisAngle(l.node, r() - 0.5, r() - 0.5, r() - 0.5 || 0.1, jitter * (r() - 0.5)), jitter * (r() - 0.5), jitter * (r() - 0.5), jitter * (r() - 0.5));
      const c = leafCount(node);
      if (!out) { out = node; count += c; continue; }
      const op = out && l.op === 'subtract' && rep > 0 ? 'union' : l.op;
      if (op === 'subtract') out = subtract(out, node);
      else if (op === 'smoothUnion') out = smoothUnion(out, node, l.k ?? 0.05);
      else if (op === 'smoothSubtract') out = smoothSubtract(out, node, l.k ?? 0.05);
      else out = union(out, node);
      count += c;
    }
  }
  return out!;
}
