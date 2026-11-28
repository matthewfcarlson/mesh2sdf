/**
 * Mirror symmetry of a reference field and mirrored primitive pairs.
 *
 * detectSymmetry compares the field with its reflection across planes
 * normal to x, y and z near the volume centre (the volume is centred on the
 * mesh bounds, so a mirror-symmetric mesh has its plane there, up to the
 * voxel grid). A plane is accepted when the near-surface RMS difference
 * between the field and its reflection is a small fraction of a voxel.
 *
 * Mirrored copies need no new opcode. A primitive P = translate(rotate(prim))
 * reflected across the plane x_a = c is another translate(rotate(prim)) with
 *
 *   t' = t with t_a -> 2c - t_a,   R' = L R D,
 *
 * L = diag with -1 on axis a (the reflection) and D = diag(-1, 1, 1), a
 * reflection of the primitive's local frame. Sphere, box, cylinder and torus
 * (axis along local Y) are invariant under D, so R' (det +1) gives the
 * mirror image. A pair is two consecutive links with the same op in the
 * left-deep chain: op(op(T, P), P').
 *
 * fitFrozenMirrored fits P and P' with tied parameters against the frozen
 * rest of a chain: the pair's value at p is min(P(p), P(Mp)), so one
 * primitive is evaluated on the points and their reflections.
 */

import { rotate, translate, type SdfNode } from '../rpn/tree';
import { adam, stepScaleFor } from './optimize';
import { decode, normalizeRaw, parameterize } from './params';
import { BatchEvaluator, compileProgram, residualLoss } from './program';
import type { FrozenBounds, FrozenFitOptions, FrozenFitResult } from './chain';
import { quatFromFrame, type V3 } from './proposals';
import { voxelSizeOf, type ReferenceField, type SampleSet } from './samples';
import type { PointSet } from './program';

export interface MirrorPlane {
  /** 0 = x, 1 = y, 2 = z: the plane's normal axis */
  axis: 0 | 1 | 2;
  /** World coordinate of the plane along `axis` */
  center: number;
}

export interface SymmetryScore extends MirrorPlane {
  /** Near-surface RMS of field - reflected field, in voxels */
  rmsVoxels: number;
}

export interface SymmetryOptions {
  /** Accept a plane whose near-surface RMS mismatch is below this many voxels; default 0.25 */
  maxRmsVoxels?: number;
  /** Half-width of the band (voxels) where the mismatch is measured; default 2 */
  bandVoxels?: number;
  /** Axes to test; default all three */
  axes?: (0 | 1 | 2)[];
}

/** Mismatch of the field with its reflection (index i -> res - 1 - i + shift along `axis`). */
function mirrorMismatch(field: ReferenceField, axis: 0 | 1 | 2, shift: number, band: number): number {
  const r = field.resolution, d = field.data;
  let s = 0, n = 0;
  for (let z = 0; z < r; z++)
    for (let y = 0; y < r; y++)
      for (let x = 0; x < r; x++) {
        const i = (z * r + y) * r + x;
        const c = [x, y, z];
        c[axis] = r - 1 - c[axis] + shift;
        if (c[axis] < 0 || c[axis] >= r) continue;
        const j = (c[2] * r + c[1]) * r + c[0];
        if (Math.min(Math.abs(d[i]), Math.abs(d[j])) > band) continue;
        s += (d[i] - d[j]) ** 2;
        n++;
      }
  return n ? Math.sqrt(s / n) : Infinity;
}

/** Mismatch for every axis and small plane offsets (in half-voxel steps around the centre), best first. */
export function symmetryScores(field: ReferenceField, options: SymmetryOptions = {}): SymmetryScore[] {
  const vs = voxelSizeOf(field), band = (options.bandVoxels ?? 2) * vs;
  const min = [field.bounds.min.x, field.bounds.min.y, field.bounds.min.z];
  const out: SymmetryScore[] = [];
  for (const axis of options.axes ?? [0, 1, 2] as const) {
    for (let shift = -2; shift <= 2; shift++) {
      const rms = mirrorMismatch(field, axis, shift, band) / vs;
      out.push({ axis, center: min[axis] + ((field.resolution + shift) * vs) / 2, rmsVoxels: rms });
    }
  }
  return out.sort((a, b) => a.rmsVoxels - b.rmsVoxels);
}

/** The best mirror plane of the field, or null if none is within `maxRmsVoxels`. */
export function detectSymmetry(field: ReferenceField, options: SymmetryOptions = {}): SymmetryScore | null {
  const best = symmetryScores(field, options)[0];
  return best && best.rmsVoxels <= (options.maxRmsVoxels ?? 0.25) ? best : null;
}

// ---------- reflecting trees ----------

function quatToMatrix(q: [number, number, number, number]): number[][] {
  const [x, y, z, w] = q;
  return [
    [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
    [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
    [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
  ];
}

/** Reflection through the plane x_axis = 0 of a subtree (see the file comment). */
function mirrorLinear(n: SdfNode, axis: number): SdfNode {
  switch (n.type) {
    case 'rotate': {
      const R = quatToMatrix(n.q);
      const col = (k: number): V3 => [R[0][k], R[1][k], R[2][k]];
      const L = (v: V3): V3 => v.map((c, i) => (i === axis ? -c : c)) as V3;
      const c0 = L(col(0)), c1 = L(col(1));
      // R' = L R D with D = diag(-1, 1, 1): columns -L r0, L r1, L r2
      const q = quatFromFrame([-c0[0], -c0[1], -c0[2]], c1);
      return rotate(n.child, ...q);
    }
    case 'translate': {
      const t = [...n.t] as [number, number, number];
      t[axis] = -t[axis];
      return translate(mirrorLinear(n.child, axis), ...t);
    }
    case 'scale': return { ...n, child: mirrorLinear(n.child, axis) };
    case 'plane': {
      const nn = [...n.n] as [number, number, number];
      nn[axis] = -nn[axis];
      return { ...n, n: nn };
    }
    case 'union': case 'intersect': case 'subtract': case 'smoothUnion': case 'smoothSubtract':
      return { ...n, a: mirrorLinear(n.a, axis), b: mirrorLinear(n.b, axis) };
    default:
      // sphere, box, cylinder (axis Y), torus (axis Y): symmetric under each world-axis flip
      return n;
  }
}

/** Mirror image of a tree across `plane`. */
export function mirrorNode(n: SdfNode, plane: MirrorPlane): SdfNode {
  const { axis, center: c } = plane;
  if (n.type === 'translate') {
    const t = [...n.t] as [number, number, number];
    t[axis] = 2 * c - t[axis];
    return translate(mirrorLinear(n.child, axis), ...t);
  }
  if (n.type === 'plane') {
    const m = mirrorLinear(n, axis) as Extract<SdfNode, { type: 'plane' }>;
    // dot(n, Mp) - off = dot(Ln, p) + 2 c n_a - off
    return { ...m, offset: n.offset - 2 * c * n.n[axis] };
  }
  if (c === 0) return mirrorLinear(n, axis);
  const t: [number, number, number] = [0, 0, 0];
  t[axis] = 2 * c;
  return translate(mirrorLinear(n, axis), ...t);
}

/** Signed distance of a primitive's translation from the plane (Infinity if the node has no translation). */
export function offsetFromPlane(n: SdfNode, plane: MirrorPlane): number {
  return n.type === 'translate' ? n.t[plane.axis] - plane.center : Infinity;
}

/** Points followed by their reflections across the plane (2n points). */
export function withReflections(points: PointSet, plane: MirrorPlane): PointSet {
  const n = points.x.length;
  const out = { x: new Float64Array(2 * n), y: new Float64Array(2 * n), z: new Float64Array(2 * n) };
  out.x.set(points.x); out.y.set(points.y); out.z.set(points.z);
  out.x.set(points.x, n); out.y.set(points.y, n); out.z.set(points.z, n);
  const a = (['x', 'y', 'z'] as const)[plane.axis];
  for (let i = 0; i < n; i++) out[a][n + i] = 2 * plane.center - points[a][i];
  return out;
}

/**
 * Fit a primitive and its mirror image (tied parameters) against a frozen
 * chain: the pair acts as one link with value min(P(p), P(Mp)).
 * Returns the fitted P; the pair is [node, mirrorNode(node, plane)].
 */
export function fitFrozenMirrored(
  node: SdfNode, samples: SampleSet, bounds: FrozenBounds, plane: MirrorPlane, options: FrozenFitOptions = {}
): FrozenFitResult {
  const { param, raw } = parameterize(node);
  const ev = new BatchEvaluator(compileProgram(param), withReflections(samples, plane));
  const n = samples.x.length;
  const d = new Float64Array(n), seed = new Float64Array(n), seed2 = new Float64Array(2 * n);
  const pick = new Int32Array(n);
  const { sign, lo, hi } = bounds;
  const f = (x: Float64Array, g: Float64Array): number => {
    const c = ev.forward(x);
    for (let i = 0; i < n; i++) {
      const k = c[i] <= c[n + i] ? i : n + i;
      const v = sign * c[k];
      if (v < lo[i]) { d[i] = lo[i]; pick[i] = -1; } else if (v > hi[i]) { d[i] = hi[i]; pick[i] = -1; } else { d[i] = v; pick[i] = k; }
    }
    const L = residualLoss(d, samples.ref, samples.weight, options.asymmetry, seed);
    seed2.fill(0);
    for (let i = 0; i < n; i++) if (pick[i] >= 0) seed2[pick[i]] = seed[i] * sign;
    ev.vjp(x, seed2, g);
    return L;
  };
  const stepScale = stepScaleFor(param, options.lengthScale ?? 1);
  const res = adam(f, normalizeRaw(param, raw), {
    iterations: options.iterations ?? 60, lr: options.lr ?? 0.02, stepScale,
    project: (x) => void normalizeRaw(param, x), patience: options.patience, tolerance: options.tolerance,
    abort: options.abort,
  });
  return { node: decode(param, res.x), param, raw: res.x, loss: res.loss };
}

/** A sample set followed by its reflection (same reference values and weights): for a mirror-symmetric field. */
export function mirroredSamples(samples: SampleSet, plane: MirrorPlane): SampleSet {
  const pts = withReflections(samples, plane);
  const dup = <T extends Float64Array | Uint32Array>(a: T): T => {
    const o = new (a.constructor as { new(n: number): T })(2 * a.length);
    o.set(a); o.set(a, a.length);
    return o;
  };
  const out: SampleSet = { ...pts, ref: dup(samples.ref), weight: dup(samples.weight), index: dup(samples.index) };
  if (samples.nx && samples.ny && samples.nz) {
    const a = plane.axis;
    out.nx = dup(samples.nx); out.ny = dup(samples.ny); out.nz = dup(samples.nz);
    const flip = [out.nx, out.ny, out.nz][a];
    for (let i = samples.x.length; i < flip.length; i++) flip[i] = -flip[i];
  }
  return out;
}
