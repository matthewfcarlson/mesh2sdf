/**
 * Shared problem set for the GPU refiner parity checks (no Node/GPU imports,
 * so it can also be bundled into a browser page).
 */

import * as T from '../../src/rpn/tree';
import type { SdfNode } from '../../src/rpn/tree';
import { makeRng, type SampleSet } from '../../src/fit/samples';
import { BatchEvaluator, compileProgram, type LossAsymmetry } from '../../src/fit/program';
import { parameterize } from '../../src/fit/params';

const rotA = (c: SdfNode, ax: [number, number, number], a: number) => T.rotateAxisAngle(c, ...ax, a);
const at = (c: SdfNode, x: number, y: number, z: number) => T.translate(c, x, y, z);

/** One program per opcode family, plus nested scopes. */
export const OPCODE_CASES: Record<string, SdfNode> = {
  sphere: T.sphere(0.6),
  box_rot: rotA(at(T.box(0.5, 0.3, 0.4), 0.1, -0.1, 0.2), [1, 2, 3], 0.7),
  cylinder: at(rotA(T.cylinder(0.3, 0.6), [1, 0, 0.3], 0.5), 0.1, 0.0, -0.1),
  torus: rotA(T.torus(0.6, 0.2), [0, 1, 1], 0.9),
  plane: T.intersect(T.sphere(0.9), T.plane(0.3, 1, 0.2, 0.1)),
  union: T.union(at(T.sphere(0.4), 0.3, 0, 0), at(T.box(0.3, 0.3, 0.3), -0.3, 0.1, 0)),
  intersect: T.intersect(T.box(0.6, 0.6, 0.6), T.sphere(0.75)),
  subtract: T.subtract(T.box(0.6, 0.5, 0.4), at(T.cylinder(0.25, 0.8), 0.1, 0, 0)),
  smooth_union: T.smoothUnion(at(T.sphere(0.4), 0.35, 0, 0), at(T.sphere(0.4), -0.35, 0, 0), 0.3),
  smooth_subtract: T.smoothSubtract(T.sphere(0.7), at(T.sphere(0.4), 0.5, 0.2, 0), 0.25),
  scale: T.scale(rotA(at(T.box(0.4, 0.3, 0.2), 0.1, 0.1, 0), [0, 0, 1], 0.4), 1.4),
  nested: at(T.scale(rotA(T.smoothSubtract(at(rotA(T.torus(0.6, 0.2), [0, 1, 1], 0.6), 0.1, 0, 0),
    at(T.box(0.2, 0.2, 0.2), 0.3, 0.3, 0), 0.3), [0.3, 1, 0.2], 1.1), 0.9), 0.1, -0.2, 0.15),
  round_box: at(rotA(T.roundBox(0.4, 0.25, 0.3, 0.12), [1, 2, 0.5], 0.6), 0.05, -0.1, 0.1),
  capsule: at(rotA(T.capsule(0.25, 0.4), [1, 0, 0.4], 0.7), -0.1, 0.05, 0),
  ellipsoid: at(rotA(T.ellipsoid(0.6, 0.3, 0.4), [0.2, 1, 0.5], 0.8), 0.05, 0.1, -0.05),
  extra_mixed: T.smoothUnion(T.subtract(T.roundBox(0.5, 0.3, 0.4, 0.1), at(T.capsule(0.15, 0.5), 0.2, 0, 0)),
    T.scale(at(T.ellipsoid(0.3, 0.2, 0.25), 0.5, 0.2, 0), 1.2), 0.2),
  round_cone: at(rotA(T.roundCone(0.3, 0.12, 0.35), [1, 0, 0.4], 0.7), -0.1, 0.05, 0),
  round_cone_degenerate: at(rotA(T.roundCone(0.15, 0.5, 0.1), [0.3, 1, 0], 0.4), 0.05, 0, 0.1),
  round_cylinder: at(rotA(T.roundCylinder(0.5, 0.08, 0.06), [0.2, 1, 0.5], 0.8), 0.05, 0.1, -0.05),
  sharp_mixed: T.smoothUnion(T.subtract(T.roundCylinder(0.6, 0.15, 0.08), at(T.roundCone(0.2, 0.08, 0.4), 0.2, 0, 0)),
    T.scale(at(T.roundCone(0.1, 0.25, 0.2), 0.5, 0.2, 0), 1.2), 0.2),
  mixed: T.smoothUnion(
    T.smoothSubtract(T.union(T.sphere(0.5), at(T.box(0.3, 0.3, 0.3), 0.5, 0, 0)), at(T.sphere(0.3), 0.3, 0.3, 0), 0.25),
    T.subtract(at(T.cylinder(0.2, 0.6), -0.5, 0, 0), T.intersect(T.sphere(0.3), T.plane(0, 1, 0, 0.1))), 0.3),
};

export const ASYMMETRIES: Record<string, LossAsymmetry | undefined> = {
  plain: undefined,
  asym: { negative: 3, positive: 0.5 },
  clamp_sign: { clamp: 0.3, signMismatch: 4, positive: 2 },
};

/** Random points in [-1.2, 1.2]^3 with a reference (sphere of radius 0.65 + wobble) and positive weights, f32-exact. */
export function syntheticSamples(n: number, seed = 3): SampleSet {
  const rng = makeRng(seed);
  const f = (a: number) => Math.fround(a);
  const s: SampleSet = {
    x: new Float64Array(n), y: new Float64Array(n), z: new Float64Array(n),
    ref: new Float64Array(n), weight: new Float64Array(n), index: new Uint32Array(n),
  };
  for (let i = 0; i < n; i++) {
    const x = (rng() * 2 - 1) * 1.2, y = (rng() * 2 - 1) * 1.2, z = (rng() * 2 - 1) * 1.2;
    s.x[i] = f(x); s.y[i] = f(y); s.z[i] = f(z);
    s.ref[i] = f(Math.hypot(x, y, z) - 0.65 + 0.08 * Math.sin(3 * x) * Math.cos(2 * y));
    s.weight[i] = f(0.2 + rng());
    s.index[i] = i;
  }
  return s;
}

/** Sample set whose reference is a known tree (exact fitting target), near-surface weighted. */
export function samplesOfTree(tree: SdfNode, n: number, seed = 5): SampleSet {
  const s = syntheticSamples(n, seed);
  const { param, raw } = parameterize(tree);
  const d = new BatchEvaluator(compileProgram(param), s).forward(raw);
  for (let i = 0; i < n; i++) {
    s.ref[i] = Math.fround(d[i]);
    s.weight[i] = Math.fround(1 / (1 + 4 * Math.abs(s.ref[i])));
  }
  return s;
}

/** Gaussian perturbation of a raw vector (deterministic). */
export function perturb(raw: ArrayLike<number>, sigma: number, seed: number): Float64Array {
  const rng = makeRng(seed);
  const out = Float64Array.from(raw);
  for (let i = 0; i < out.length; i++) {
    const g = Math.sqrt(-2 * Math.log(rng() + 1e-300)) * Math.cos(2 * Math.PI * rng());
    out[i] += g * sigma;
  }
  return out;
}

/** max_i |a_i - b_i| / max(max_i |b_i|, floor) */
export function relErr(a: ArrayLike<number>, b: ArrayLike<number>, floor = 1e-8): number {
  let m = 0, s = floor;
  for (let i = 0; i < b.length; i++) {
    m = Math.max(m, Math.abs(a[i] - b[i]));
    s = Math.max(s, Math.abs(b[i]));
  }
  return m / s;
}
