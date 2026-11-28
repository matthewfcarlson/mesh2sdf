/**
 * CPU side of the RPN sphere tracer (raymarch-view.ts / raymarch.wgsl):
 * owner-tracking evaluation (the mirror of the shader's `sdf()`), camera
 * math, auto-framing and picking. Pure, Node-testable.
 */

import type { BoundingBox } from '../mesh/types';
import type { EncodedRPN } from '../rpn/encode';
import { INSTRUCTION_FLOATS, MAX_STACK_DEPTH, Op } from '../rpn/opcodes';
import {
  primBox, primCylinder, primPlane, primSphere, primTorus, rotateInv, smoothMin, smoothSubtract, type V3,
} from '../rpn/math';

/**
 * Categorical palette for primitives (sRGB, 0..1), indexed by primitive
 * ordinal (order of primitive opcodes in the program) modulo its length.
 */
export const PRIMITIVE_PALETTE: readonly [number, number, number][] = [
  [0.306, 0.475, 0.655], // blue
  [0.949, 0.557, 0.169], // orange
  [0.882, 0.341, 0.349], // red
  [0.463, 0.718, 0.698], // teal
  [0.349, 0.631, 0.310], // green
  [0.929, 0.788, 0.282], // yellow
  [0.690, 0.478, 0.631], // purple
  [1.000, 0.616, 0.655], // pink
  [0.612, 0.459, 0.373], // brown
  [0.337, 0.706, 0.914], // sky
  [0.800, 0.475, 0.655], // magenta
  [0.580, 0.400, 0.741], // violet
];

/** Palette colour of primitive `i` as a CSS colour string. */
export function primitiveColorCss(i: number): string {
  const c = PRIMITIVE_PALETTE[((i % PRIMITIVE_PALETTE.length) + PRIMITIVE_PALETTE.length) % PRIMITIVE_PALETTE.length];
  return `rgb(${c.map((v) => Math.round(v * 255)).join(', ')})`;
}

function codeOf(program: EncodedRPN | Float32Array): { code: Float32Array; n: number } {
  return program instanceof Float32Array
    ? { code: program, n: Math.floor(program.length / INSTRUCTION_FLOATS) }
    : { code: program.data, n: program.count };
}

/** Number of primitive (leaf) instructions before END. */
export function countProgramPrimitives(program: EncodedRPN | Float32Array): number {
  const { code, n } = codeOf(program);
  let c = 0;
  for (let i = 0; i < n; i++) {
    const op = code[i * INSTRUCTION_FLOATS];
    if (op === Op.END) break;
    if (op >= Op.SPHERE && op <= Op.PLANE) c++;
  }
  return c;
}

export interface OwnerSample {
  /** Signed distance (NaN for an invalid program, like sdf-eval.wgsl) */
  d: number;
  /** Ordinal of the primitive that determines `d`; -1 if invalid */
  owner: number;
  /** World distance to the `highlight` primitive alone (1e9 if none) */
  hd: number;
}

export interface OwnerEvalOptions {
  highlight?: number;
  /** Primitive ordinal drawn scaled by `growAmount` about its local origin */
  growPrimitive?: number;
  growAmount?: number;
}

/**
 * Evaluate a program at a point, tracking the owner primitive of each stack
 * value. Same numbers as evaluateRPN for valid programs (in float64); see
 * raymarch.wgsl for the owner rules.
 */
export function evaluateWithOwner(program: EncodedRPN | Float32Array, point: V3, opts: OwnerEvalOptions = {}): OwnerSample {
  const { code, n } = codeOf(program);
  const hl = opts.highlight ?? -1, gp = opts.growPrimitive ?? -1, ga = Math.max(opts.growAmount ?? 1, 1e-3);
  const vs: number[] = [], os: number[] = [];
  const xp: V3[] = [], xf: number[] = [];
  let p: V3 = [point[0], point[1], point[2]];
  let scaleAcc = 1, leaf = 0, hd = 1e9;
  const bad: OwnerSample = { d: NaN, owner: -1, hd };
  for (let i = 0; i < n; i++) {
    const o = i * INSTRUCTION_FLOATS;
    const op = code[o];
    const a = code[o + 1], b = code[o + 2], c = code[o + 3], d = code[o + 4];
    if (op === Op.END) break;
    if (op >= Op.SPHERE && op <= Op.PLANE) {
      if (vs.length >= MAX_STACK_DEPTH) return { ...bad, hd };
      const gs = leaf === gp ? ga : 1;
      const lp: V3 = gs === 1 ? p : [p[0] / gs, p[1] / gs, p[2] / gs];
      let v: number;
      if (op === Op.SPHERE) v = primSphere(lp, a);
      else if (op === Op.BOX) v = primBox(lp, [a, b, c]);
      else if (op === Op.CYLINDER) v = primCylinder(lp, a, b);
      else if (op === Op.TORUS) v = primTorus(lp, a, b);
      else v = primPlane(lp, [a, b, c], d);
      v *= gs;
      if (leaf === hl) hd = v * scaleAcc;
      vs.push(v); os.push(leaf++);
    } else if (op >= Op.UNION && op <= Op.SMOOTH_SUBTRACT) {
      if (vs.length < 2) return { ...bad, hd };
      const y = vs.pop()!, x = vs.pop()!, oy = os.pop()!, ox = os.pop()!;
      let v: number, w: number;
      switch (op) {
        case Op.UNION: v = Math.min(x, y); w = y < x ? oy : ox; break;
        case Op.INTERSECT: v = Math.max(x, y); w = y > x ? oy : ox; break;
        case Op.SUBTRACT: v = Math.max(x, -y); w = -y > x ? oy : ox; break;
        case Op.SMOOTH_UNION: v = smoothMin(x, y, a); w = y < x ? oy : ox; break;
        default: v = smoothSubtract(x, y, a); w = -y > x ? oy : ox; break;
      }
      vs.push(v); os.push(w);
    } else if (op === Op.TRANSLATE || op === Op.ROTATE || op === Op.SCALE) {
      if (xp.length >= MAX_STACK_DEPTH) return { ...bad, hd };
      xp.push(p);
      if (op === Op.TRANSLATE) { xf.push(1); p = [p[0] - a, p[1] - b, p[2] - c]; }
      else if (op === Op.ROTATE) { xf.push(1); p = rotateInv(p, [a, b, c, d]); }
      else { xf.push(a); p = [p[0] / a, p[1] / a, p[2] / a]; scaleAcc *= a; }
    } else if (op === Op.POP_XFORM) {
      if (!xp.length || !vs.length) return { ...bad, hd };
      p = xp.pop()!;
      const f = xf.pop()!;
      vs[vs.length - 1] *= f;
      scaleAcc /= f;
    } else {
      return { ...bad, hd };
    }
  }
  if (vs.length !== 1 || xp.length !== 0) return { ...bad, hd };
  return { d: vs[0], owner: os[0], hd };
}

/** Orbit camera. Angles in degrees; `distance` is in units of the scene radius. */
export interface OrbitCamera {
  /** Rotation about +Y, 0 = looking from +Z toward the target */
  azimuth: number;
  /** Angle above the XZ plane, clamped to (-89, 89) */
  elevation: number;
  /** Eye distance / scene radius */
  distance: number;
  /** Vertical field of view, degrees (default 35) */
  fov?: number;
  /** Look-at point; default the auto-framed scene centre */
  target?: V3;
}

export const DEFAULT_CAMERA: Required<Omit<OrbitCamera, 'target'>> = {
  azimuth: 35,
  elevation: 22,
  distance: 4,
  fov: 35,
};

export interface CameraBasis {
  eye: V3;
  right: V3;
  up: V3;
  forward: V3;
  /** tan(fov / 2) */
  fovScale: number;
}

const DEG = Math.PI / 180;
const norm = (v: V3): V3 => {
  const l = Math.hypot(v[0], v[1], v[2]) || 1;
  return [v[0] / l, v[1] / l, v[2] / l];
};
const cross = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];

export function clampElevation(e: number): number {
  return Math.max(-89, Math.min(89, e));
}

/** Direction from the target toward the eye for (azimuth, elevation) in degrees. */
export function orbitDirection(azimuth: number, elevation: number): V3 {
  const az = azimuth * DEG, el = clampElevation(elevation) * DEG;
  return [Math.sin(az) * Math.cos(el), Math.sin(el), Math.cos(az) * Math.cos(el)];
}

export function cameraBasis(cam: OrbitCamera, target: V3, radius: number): CameraBasis {
  const dir = orbitDirection(cam.azimuth, cam.elevation);
  const dist = cam.distance * radius;
  const eye: V3 = [target[0] + dir[0] * dist, target[1] + dir[1] * dist, target[2] + dir[2] * dist];
  const forward: V3 = [-dir[0], -dir[1], -dir[2]];
  const right = norm(cross(forward, [0, 1, 0]));
  const up = cross(right, forward);
  return { eye, right, up, forward, fovScale: Math.tan(((cam.fov ?? DEFAULT_CAMERA.fov) * DEG) / 2) };
}

/** Ray direction through normalized device coords (x, y in [-1, 1], y up). */
export function rayDirection(b: CameraBasis, aspect: number, ndcX: number, ndcY: number): V3 {
  const s = b.fovScale;
  return norm([
    b.forward[0] + ndcX * aspect * s * b.right[0] + ndcY * s * b.up[0],
    b.forward[1] + ndcX * aspect * s * b.right[1] + ndcY * s * b.up[1],
    b.forward[2] + ndcX * aspect * s * b.right[2] + ndcY * s * b.up[2],
  ]);
}

/**
 * Tight bounds of the region where the program is negative, sampled on a
 * res^3 grid of `bounds` (expanded by one cell, clamped to `bounds`).
 * Null if no sample is inside (empty or invalid program).
 */
export function estimateSurfaceBounds(program: EncodedRPN | Float32Array, bounds: BoundingBox, res = 20): BoundingBox | null {
  const min: V3 = [Infinity, Infinity, Infinity], max: V3 = [-Infinity, -Infinity, -Infinity];
  const lo: V3 = [bounds.min.x, bounds.min.y, bounds.min.z];
  const hi: V3 = [bounds.max.x, bounds.max.y, bounds.max.z];
  const step: V3 = [(hi[0] - lo[0]) / res, (hi[1] - lo[1]) / res, (hi[2] - lo[2]) / res];
  for (let z = 0; z < res; z++) for (let y = 0; y < res; y++) for (let x = 0; x < res; x++) {
    const p: V3 = [lo[0] + (x + 0.5) * step[0], lo[1] + (y + 0.5) * step[1], lo[2] + (z + 0.5) * step[2]];
    const d = evaluateWithOwner(program, p).d;
    if (!(d <= 0)) continue;
    for (let k = 0; k < 3; k++) {
      min[k] = Math.min(min[k], p[k] - step[k]);
      max[k] = Math.max(max[k], p[k] + step[k]);
    }
  }
  if (!(min[0] <= max[0])) return null;
  return {
    min: { x: Math.max(min[0], lo[0]), y: Math.max(min[1], lo[1]), z: Math.max(min[2], lo[2]) },
    max: { x: Math.min(max[0], hi[0]), y: Math.min(max[1], hi[1]), z: Math.min(max[2], hi[2]) },
  };
}

/** Scene framing: target = centre of the tight bounds, radius = half diagonal. */
export function frameBounds(b: BoundingBox): { target: V3; radius: number } {
  const target: V3 = [(b.min.x + b.max.x) / 2, (b.min.y + b.max.y) / 2, (b.min.z + b.max.z) / 2];
  const radius = Math.hypot(b.max.x - b.min.x, b.max.y - b.min.y, b.max.z - b.min.z) / 2;
  return { target, radius: radius > 0 ? radius : 1 };
}

/** Ray / AABB slab test: [tNear, tFar] (tNear >= 0), empty when tNear >= tFar. */
export function rayBox(ro: V3, rd: V3, b: BoundingBox): [number, number] {
  const lo = [b.min.x, b.min.y, b.min.z], hi = [b.max.x, b.max.y, b.max.z];
  let t0 = 0, t1 = Infinity;
  for (let k = 0; k < 3; k++) {
    const inv = 1 / rd[k];
    let a = (lo[k] - ro[k]) * inv, c = (hi[k] - ro[k]) * inv;
    if (a > c) [a, c] = [c, a];
    if (Number.isNaN(a)) a = -Infinity;
    if (Number.isNaN(c)) c = Infinity;
    t0 = Math.max(t0, a);
    t1 = Math.min(t1, c);
  }
  return [t0, t1];
}

/**
 * CPU sphere trace of one ray against the program inside `bounds`.
 * Returns the hit distance and owner primitive, or null on a miss.
 */
export function traceRay(
  program: EncodedRPN | Float32Array, bounds: BoundingBox, ro: V3, rd: V3, maxSteps = 256
): { t: number; owner: number; point: V3 } | null {
  const [t0, t1] = rayBox(ro, rd, bounds);
  if (!(t0 < t1)) return null;
  const size = Math.hypot(bounds.max.x - bounds.min.x, bounds.max.y - bounds.min.y, bounds.max.z - bounds.min.z);
  const eps = size * 1e-4;
  let t = t0;
  for (let i = 0; i < maxSteps && t <= t1; i++) {
    const p: V3 = [ro[0] + rd[0] * t, ro[1] + rd[1] * t, ro[2] + rd[2] * t];
    const s = evaluateWithOwner(program, p);
    if (!Number.isFinite(s.d)) return null;
    if (s.d < eps) return { t, owner: s.owner, point: p };
    t += s.d * 0.9;
  }
  return null;
}
