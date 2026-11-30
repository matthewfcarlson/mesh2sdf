/**
 * Batched evaluator with reverse-mode (adjoint) gradients for a parameterized
 * SDF tree.
 *
 * The tree is compiled into the same linear, bracketed instruction order as
 * the RPN format (src/rpn/opcodes.ts): primitives and binary ops in postfix,
 * transforms as OPEN ... children ... CLOSE scopes. Each instruction refers to
 * raw-vector parameter indices instead of baked constants, so the same list
 * can later be uploaded to the GPU next to a parameter buffer.
 *
 * Forward: one pass over the instructions, each looping over all sample
 * points (structure-of-arrays, cache friendly). Value slots hold per-node
 * distances, frames hold per-scope transformed points.
 * Backward: the reverse pass propagates dLoss/dDistance through min/max
 * selections, smooth-min blends, primitive formulas and transforms, giving the
 * exact gradient (almost everywhere) at about 2x the cost of a forward pass,
 * independent of the parameter count.
 */

import { Op } from '../rpn/opcodes';
import type { SdfNode } from '../rpn/tree';
import { children, nodeLayout, naturalGradToRaw, rawToNatural, type Parameterization } from './params';

export interface Instruction {
  op: number;
  /** First raw parameter index of the node */
  p: number;
  /** Frame the instruction reads points from (OPEN: the parent frame) */
  frame: number;
  /** OPEN: frame created for the child scope; CLOSE: the child's scope frame */
  childFrame: number;
  /** Output value slot (primitives, binary ops, CLOSE) */
  out: number;
  /** Input slots (binary ops: a, b; CLOSE: child in a) */
  a: number;
  b: number;
  /** CLOSE: the scope's opcode (TRANSLATE/ROTATE/SCALE) */
  scopeOp: number;
}

export interface CompiledProgram {
  param: Parameterization;
  code: Instruction[];
  slotCount: number;
  frameCount: number;
  root: number;
}

// Opcodes as module constants (hot loops; avoids repeated namespace property reads).
const OP_BOX = Op.BOX;
const OP_CAPSULE = Op.CAPSULE;
const OP_ELLIPSOID = Op.ELLIPSOID;
const OP_ROUND_BOX = Op.ROUND_BOX;
const OP_ROUND_CONE = Op.ROUND_CONE;
const OP_ROUND_CYLINDER = Op.ROUND_CYLINDER;
const OP_CYLINDER = Op.CYLINDER;
const OP_INTERSECT = Op.INTERSECT;
const OP_PLANE = Op.PLANE;
const OP_POP_XFORM = Op.POP_XFORM;
const OP_ROTATE = Op.ROTATE;
const OP_SCALE = Op.SCALE;
const OP_SMOOTH_UNION = Op.SMOOTH_UNION;
const OP_SMOOTH_SUBTRACT = Op.SMOOTH_SUBTRACT;
const OP_SPHERE = Op.SPHERE;
const OP_SUBTRACT = Op.SUBTRACT;
const OP_TORUS = Op.TORUS;
const OP_TRANSLATE = Op.TRANSLATE;
const OP_UNION = Op.UNION;

export function compileProgram(param: Parameterization): CompiledProgram {
  const code: Instruction[] = [];
  let slots = 0, frames = 1, pIndex = 0;
  const ins = (o: Partial<Instruction> & { op: number }): Instruction => ({
    p: -1, frame: 0, childFrame: -1, out: -1, a: -1, b: -1, scopeOp: 0, ...o,
  });
  const walk = (n: SdfNode, frame: number): number => {
    const p = pIndex;
    pIndex += nodeLayout(n).reduce((s, e) => s + e.size, 0);
    const prim = (op: number) => {
      const out = slots++;
      code.push(ins({ op, p, frame, out }));
      return out;
    };
    switch (n.type) {
      case 'sphere': return prim(OP_SPHERE);
      case 'box': return prim(OP_BOX);
      case 'cylinder': return prim(OP_CYLINDER);
      case 'torus': return prim(OP_TORUS);
      case 'plane': return prim(OP_PLANE);
      case 'roundBox': return prim(OP_ROUND_BOX);
      case 'capsule': return prim(OP_CAPSULE);
      case 'ellipsoid': return prim(OP_ELLIPSOID);
      case 'roundCone': return prim(OP_ROUND_CONE);
      case 'roundCylinder': return prim(OP_ROUND_CYLINDER);
      case 'union': case 'intersect': case 'subtract': case 'smoothUnion': case 'smoothSubtract': {
        const [ca, cb] = children(n);
        const a = walk(ca, frame);
        const b = walk(cb, frame);
        const op = n.type === 'union' ? OP_UNION : n.type === 'intersect' ? OP_INTERSECT
          : n.type === 'subtract' ? OP_SUBTRACT : n.type === 'smoothUnion' ? OP_SMOOTH_UNION : OP_SMOOTH_SUBTRACT;
        const out = slots++;
        code.push(ins({ op, p, frame, a, b, out }));
        return out;
      }
      case 'translate': case 'rotate': case 'scale': {
        const scopeOp = n.type === 'translate' ? OP_TRANSLATE : n.type === 'rotate' ? OP_ROTATE : OP_SCALE;
        const childFrame = frames++;
        code.push(ins({ op: scopeOp, p, frame, childFrame }));
        const a = walk(n.child, childFrame);
        const out = slots++;
        code.push(ins({ op: OP_POP_XFORM, p, frame, childFrame, a, out, scopeOp }));
        return out;
      }
    }
  };
  const root = walk(param.template, 0);
  return { param, code, slotCount: slots, frameCount: frames, root };
}

const RC_SCRATCH = new Float64Array(6);

/**
 * Round cone (src/rpn/math.ts primRoundCone) at local point (x0, y0, z0):
 * returns the distance and, with `out`, writes d/d(r1, r2, hh) and d/dp.
 * With q = (rho, y), rho = |p.xz|, y = y0 + hh, h = 2 hh, b = (r1 - r2) / h,
 * a = sqrt(1 - b^2): sphere 1 (|q| - r1), sphere 2 (|q - (0, h)| - r2) or the
 * cone a rho + b y - r1, whose derivative in b is y - (b / a) rho.
 */
export function roundConeGrad(x0: number, y0: number, z0: number, r1: number, r2: number, hh: number, out: Float64Array | null): number {
  const h = 2 * hh, rho = Math.sqrt(x0 * x0 + z0 * z0), y = y0 + hh;
  const b = (r1 - r2) / h;
  let branch: 1 | 2 | 3;
  let a = 0;
  if (!(Math.abs(b) < 1)) {
    branch = Math.sqrt(rho * rho + y * y) - r1 <= Math.sqrt(rho * rho + (y - h) * (y - h)) - r2 ? 1 : 2;
  } else {
    a = Math.sqrt(1 - b * b);
    const k = -b * rho + a * y;
    branch = k < 0 ? 1 : k > a * h ? 2 : 3;
  }
  if (branch === 3) {
    const d = a * rho + b * y - r1;
    if (out) {
      const D = y - (b / a) * rho;
      out[0] = D / h - 1; out[1] = -D / h; out[2] = (-2 * b / h) * D + b;
      if (rho > 0) { out[3] = (a * x0) / rho; out[5] = (a * z0) / rho; } else { out[3] = 0; out[5] = 0; }
      out[4] = b;
    }
    return d;
  }
  const yy = branch === 1 ? y : y - h;
  const L = Math.sqrt(rho * rho + yy * yy);
  if (out) {
    out[0] = branch === 1 ? -1 : 0; out[1] = branch === 2 ? -1 : 0;
    if (L > 0) {
      out[2] = (branch === 1 ? yy : -yy) / L;
      out[3] = x0 / L; out[4] = yy / L; out[5] = z0 / L;
    } else out[2] = out[3] = out[4] = out[5] = 0;
  }
  return L - (branch === 1 ? r1 : r2);
}

/**
 * Shape of the per-sample distance loss (residual = model - reference).
 * `negative` / `positive` multiply the squared residual where the model is
 * below / above the reference. The rest is additive and off by default.
 */
export interface LossAsymmetry {
  negative?: number;
  positive?: number;
  /**
   * Clamp model and reference to [-clamp, clamp] before differencing
   * (DeepSDF-style): errors far from the surface stop counting once both
   * sides are beyond the clamp. Default Infinity (off).
   */
  clamp?: number;
  /**
   * Extra multiplier where model and reference disagree in sign (the voxel is
   * on the wrong side of the surface): an occupancy term. Default 1 (off).
   */
  signMismatch?: number;
}

/**
 * Weighted squared-error loss of distances `d` against `ref` (see
 * LossAsymmetry), sum_i w_i a_i (d_i - ref_i)^2 / sum_i w_i. If `seed` is
 * given, dL/dd_i is written into it.
 */
export function residualLoss(
  d: ArrayLike<number>,
  ref: ArrayLike<number>,
  weight: ArrayLike<number>,
  asymmetry?: LossAsymmetry,
  seed?: Float64Array
): number {
  const N = d.length;
  const neg = asymmetry?.negative ?? 1, pos = asymmetry?.positive ?? 1;
  const c = asymmetry?.clamp ?? Infinity, sm = asymmetry?.signMismatch ?? 1;
  let wsum = 0;
  for (let i = 0; i < N; i++) wsum += weight[i];
  const inv = wsum > 0 ? 1 / wsum : 0;
  let L = 0;
  if (c === Infinity && sm === 1) {
    for (let i = 0; i < N; i++) {
      const e = d[i] - ref[i];
      const ew = weight[i] * (e < 0 ? neg : pos);
      L += ew * e * e;
      if (seed) seed[i] = 2 * ew * e * inv;
    }
    return L * inv;
  }
  for (let i = 0; i < N; i++) {
    let di = d[i], pass = 1;
    if (di > c) { di = c; pass = 0; } else if (di < -c) { di = -c; pass = 0; }
    const r = ref[i] > c ? c : ref[i] < -c ? -c : ref[i];
    const e = di - r;
    let ew = weight[i] * (e < 0 ? neg : pos);
    if (d[i] * ref[i] < 0) ew *= sm;
    L += ew * e * e;
    if (seed) seed[i] = 2 * ew * e * inv * pass;
  }
  return L * inv;
}

export interface PointSet {
  x: Float64Array;
  y: Float64Array;
  z: Float64Array;
}

/**
 * Evaluator bound to a fixed set of points. Reuses its work buffers across
 * calls, so create one per (program, point set) and call it many times.
 */
export class BatchEvaluator {
  readonly n: number;
  private fx: Float64Array[];
  private fy: Float64Array[];
  private fz: Float64Array[];
  private gx: Float64Array[];
  private gy: Float64Array[];
  private gz: Float64Array[];
  private vals: Float64Array[];
  private adj: Float64Array[];
  private nat: Float64Array;
  private gNat: Float64Array;
  private ew: Float64Array;

  constructor(readonly prog: CompiledProgram, points: PointSet) {
    const n = (this.n = points.x.length);
    const F = prog.frameCount, S = prog.slotCount;
    const alloc = (k: number) => Array.from({ length: k }, () => new Float64Array(n));
    this.fx = [points.x, ...alloc(F - 1)];
    this.fy = [points.y, ...alloc(F - 1)];
    this.fz = [points.z, ...alloc(F - 1)];
    this.gx = alloc(F);
    this.gy = alloc(F);
    this.gz = alloc(F);
    this.vals = alloc(S);
    this.adj = alloc(S);
    this.nat = new Float64Array(prog.param.size);
    this.gNat = new Float64Array(prog.param.size);
    this.ew = new Float64Array(n);
  }

  /**
   * Distances at all points for raw parameters (returned array is reused).
   * `count` < n evaluates only the first `count` points (callers that write
   * gathered points into the arrays they constructed the evaluator with).
   */
  forward(raw: ArrayLike<number>, count = this.n): Float64Array {
    const nat = rawToNatural(this.prog.param, raw, this.nat);
    const N = count;
    const { fx, fy, fz, vals } = this;
    for (const I of this.prog.code) {
      const p = I.p;
      switch (I.op) {
        case OP_SPHERE: {
          const X = fx[I.frame], Y = fy[I.frame], Z = fz[I.frame], o = vals[I.out], r = nat[p];
          for (let i = 0; i < N; i++) o[i] = Math.sqrt(X[i] * X[i] + Y[i] * Y[i] + Z[i] * Z[i]) - r;
          break;
        }
        case OP_BOX: {
          const X = fx[I.frame], Y = fy[I.frame], Z = fz[I.frame], o = vals[I.out];
          const hx = nat[p], hy = nat[p + 1], hz = nat[p + 2];
          for (let i = 0; i < N; i++) {
            const qx = Math.abs(X[i]) - hx, qy = Math.abs(Y[i]) - hy, qz = Math.abs(Z[i]) - hz;
            const mx = qx > 0 ? qx : 0, my = qy > 0 ? qy : 0, mz = qz > 0 ? qz : 0;
            const inner = Math.max(qx, qy, qz);
            o[i] = Math.sqrt(mx * mx + my * my + mz * mz) + (inner < 0 ? inner : 0);
          }
          break;
        }
        case OP_ROUND_BOX: {
          const X = fx[I.frame], Y = fy[I.frame], Z = fz[I.frame], o = vals[I.out];
          const hx = nat[p], hy = nat[p + 1], hz = nat[p + 2], rr = nat[p + 3];
          for (let i = 0; i < N; i++) {
            const qx = Math.abs(X[i]) - hx, qy = Math.abs(Y[i]) - hy, qz = Math.abs(Z[i]) - hz;
            const mx = qx > 0 ? qx : 0, my = qy > 0 ? qy : 0, mz = qz > 0 ? qz : 0;
            const inner = Math.max(qx, qy, qz);
            o[i] = Math.sqrt(mx * mx + my * my + mz * mz) + (inner < 0 ? inner : 0) - rr;
          }
          break;
        }
        case OP_CAPSULE: {
          const X = fx[I.frame], Y = fy[I.frame], Z = fz[I.frame], o = vals[I.out];
          const r = nat[p], hh = nat[p + 1];
          for (let i = 0; i < N; i++) {
            const dy = Math.abs(Y[i]) - hh, my = dy > 0 ? dy : 0;
            o[i] = Math.sqrt(X[i] * X[i] + my * my + Z[i] * Z[i]) - r;
          }
          break;
        }
        case OP_ELLIPSOID: {
          const X = fx[I.frame], Y = fy[I.frame], Z = fz[I.frame], o = vals[I.out];
          const rx = nat[p], ry = nat[p + 1], rz = nat[p + 2];
          const m = -Math.min(rx, ry, rz);
          for (let i = 0; i < N; i++) {
            const ux = X[i] / rx, uy = Y[i] / ry, uz = Z[i] / rz;
            const vx = ux / rx, vy = uy / ry, vz = uz / rz;
            const k0 = Math.sqrt(ux * ux + uy * uy + uz * uz), k1 = Math.sqrt(vx * vx + vy * vy + vz * vz);
            if (!(k1 > 0)) { o[i] = m; continue; }
            const d = (k0 * (k0 - 1)) / k1;
            o[i] = d > m ? d : m;
          }
          break;
        }
        case OP_CYLINDER: case OP_ROUND_CYLINDER: {
          const X = fx[I.frame], Y = fy[I.frame], Z = fz[I.frame], o = vals[I.out];
          const r = nat[p], hh = nat[p + 1], rr = I.op === OP_ROUND_CYLINDER ? nat[p + 2] : 0;
          for (let i = 0; i < N; i++) {
            const dx = Math.sqrt(X[i] * X[i] + Z[i] * Z[i]) - r, dy = Math.abs(Y[i]) - hh;
            const mx = dx > 0 ? dx : 0, my = dy > 0 ? dy : 0;
            const inner = dx > dy ? dx : dy;
            o[i] = (inner < 0 ? inner : 0) + Math.sqrt(mx * mx + my * my) - rr;
          }
          break;
        }
        case OP_ROUND_CONE: {
          const X = fx[I.frame], Y = fy[I.frame], Z = fz[I.frame], o = vals[I.out];
          const r1 = nat[p], r2 = nat[p + 1], hh = nat[p + 2];
          for (let i = 0; i < N; i++) o[i] = roundConeGrad(X[i], Y[i], Z[i], r1, r2, hh, null);
          break;
        }
        case OP_TORUS: {
          const X = fx[I.frame], Y = fy[I.frame], Z = fz[I.frame], o = vals[I.out];
          const R = nat[p], r = nat[p + 1];
          for (let i = 0; i < N; i++) {
            const a = Math.sqrt(X[i] * X[i] + Z[i] * Z[i]) - R;
            o[i] = Math.sqrt(a * a + Y[i] * Y[i]) - r;
          }
          break;
        }
        case OP_PLANE: {
          const X = fx[I.frame], Y = fy[I.frame], Z = fz[I.frame], o = vals[I.out];
          const nx = nat[p], ny = nat[p + 1], nz = nat[p + 2], off = nat[p + 3];
          for (let i = 0; i < N; i++) o[i] = X[i] * nx + Y[i] * ny + Z[i] * nz - off;
          break;
        }
        case OP_SMOOTH_SUBTRACT: {
          const A = vals[I.a], B = vals[I.b], o = vals[I.out];
          const k = nat[p];
          for (let i = 0; i < N; i++) {
            const m = A[i] > -B[i] ? A[i] : -B[i];
            const h = Math.max(k - Math.abs(A[i] + B[i]), 0) / k;
            o[i] = m + (h * h * k) / 4;
          }
          break;
        }
        case OP_UNION: case OP_INTERSECT: case OP_SUBTRACT: case OP_SMOOTH_UNION: {
          const A = vals[I.a], B = vals[I.b], o = vals[I.out];
          if (I.op === OP_UNION) for (let i = 0; i < N; i++) o[i] = A[i] < B[i] ? A[i] : B[i];
          else if (I.op === OP_INTERSECT) for (let i = 0; i < N; i++) o[i] = A[i] > B[i] ? A[i] : B[i];
          else if (I.op === OP_SUBTRACT) for (let i = 0; i < N; i++) o[i] = A[i] > -B[i] ? A[i] : -B[i];
          else {
            const k = nat[p];
            for (let i = 0; i < N; i++) {
              const m = A[i] < B[i] ? A[i] : B[i];
              const h = Math.max(k - Math.abs(A[i] - B[i]), 0) / k;
              o[i] = m - (h * h * k) / 4;
            }
          }
          break;
        }
        case OP_TRANSLATE: {
          const X = fx[I.frame], Y = fy[I.frame], Z = fz[I.frame];
          const CX = fx[I.childFrame], CY = fy[I.childFrame], CZ = fz[I.childFrame];
          const tx = nat[p], ty = nat[p + 1], tz = nat[p + 2];
          for (let i = 0; i < N; i++) {
            CX[i] = X[i] - tx; CY[i] = Y[i] - ty; CZ[i] = Z[i] - tz;
          }
          break;
        }
        case OP_ROTATE: {
          const X = fx[I.frame], Y = fy[I.frame], Z = fz[I.frame];
          const CX = fx[I.childFrame], CY = fy[I.childFrame], CZ = fz[I.childFrame];
          // inverse rotation p' = R^T p, same formula as rpn/math.ts rotateInv
          const cx = -nat[p], cy = -nat[p + 1], cz = -nat[p + 2], w = nat[p + 3];
          for (let i = 0; i < N; i++) {
            const px = X[i], py = Y[i], pz = Z[i];
            const tx = 2 * (cy * pz - cz * py), ty = 2 * (cz * px - cx * pz), tz = 2 * (cx * py - cy * px);
            CX[i] = px + w * tx + (cy * tz - cz * ty);
            CY[i] = py + w * ty + (cz * tx - cx * tz);
            CZ[i] = pz + w * tz + (cx * ty - cy * tx);
          }
          break;
        }
        case OP_SCALE: {
          const X = fx[I.frame], Y = fy[I.frame], Z = fz[I.frame];
          const CX = fx[I.childFrame], CY = fy[I.childFrame], CZ = fz[I.childFrame];
          const inv = 1 / nat[p];
          for (let i = 0; i < N; i++) {
            CX[i] = X[i] * inv; CY[i] = Y[i] * inv; CZ[i] = Z[i] * inv;
          }
          break;
        }
        case OP_POP_XFORM: {
          const A = vals[I.a], o = vals[I.out];
          const f = I.scopeOp === OP_SCALE ? nat[p] : 1;
          for (let i = 0; i < N; i++) o[i] = A[i] * f;
          break;
        }
      }
    }
    return vals[this.prog.root];
  }

  /**
   * Weighted squared-error loss  L = sum_i w_i a_i (d_i - ref_i)^2 / sum_i w_i
   * and, if `grad` is given, dL/draw written into it. a_i is
   * asymmetry.negative where the model is below the reference (claims
   * material the reference lacks) and asymmetry.positive otherwise (both 1 by default).
   */
  lossAndGrad(
    raw: ArrayLike<number>,
    ref: ArrayLike<number>,
    weight: ArrayLike<number>,
    grad?: Float64Array,
    asymmetry?: LossAsymmetry
  ): number {
    const d = this.forward(raw);
    if (!grad) return residualLoss(d, ref, weight, asymmetry);
    const L = residualLoss(d, ref, weight, asymmetry, this.ew);
    this.vjp(raw, this.ew, grad);
    return L;
  }

  /**
   * Vector-Jacobian product: writes sum_i seed_i * d(d_i)/d(raw) into `grad`.
   * Must directly follow forward(raw) with the same `raw` (it reuses that
   * pass's values).
   */
  vjp(raw: ArrayLike<number>, seed: ArrayLike<number>, grad: Float64Array, count = this.n): Float64Array {
    const n = count;
    for (const a of this.adj) a.fill(0, 0, n);
    for (let f = 1; f < this.prog.frameCount; f++) {
      this.gx[f].fill(0, 0, n); this.gy[f].fill(0, 0, n); this.gz[f].fill(0, 0, n);
    }
    const root = this.adj[this.prog.root];
    for (let i = 0; i < n; i++) root[i] = seed[i];
    this.backward(n);
    return naturalGradToRaw(this.prog.param, raw, this.nat, this.gNat, grad);
  }

  /** Reverse pass; requires forward() and seeded adjoint of the root slot. */
  private backward(count: number): void {
    const N = count;
    const { fx, fy, fz, gx, gy, gz, vals, adj } = this;
    const nat = this.nat;
    const g = this.gNat.fill(0);
    const code = this.prog.code;
    for (let c = code.length - 1; c >= 0; c--) {
      const I = code[c];
      const p = I.p, f = I.frame;
      // Primitives: point gradient only needed inside a transform scope.
      const wantP = f !== 0;
      const GX = gx[f], GY = gy[f], GZ = gz[f];
      switch (I.op) {
        case OP_SPHERE: {
          const X = fx[f], Y = fy[f], Z = fz[f], A = adj[I.out];
          let gr = 0;
          for (let i = 0; i < N; i++) {
            const a = A[i];
            if (a === 0) continue;
            gr -= a;
            if (wantP) {
              const L = Math.sqrt(X[i] * X[i] + Y[i] * Y[i] + Z[i] * Z[i]);
              if (L > 0) {
                const s = a / L;
                GX[i] += s * X[i]; GY[i] += s * Y[i]; GZ[i] += s * Z[i];
              }
            }
          }
          g[p] += gr;
          break;
        }
        case OP_BOX: case OP_ROUND_BOX: {
          const X = fx[f], Y = fy[f], Z = fz[f], A = adj[I.out];
          const hx = nat[p], hy = nat[p + 1], hz = nat[p + 2];
          let g0 = 0, g1 = 0, g2 = 0, g3 = 0;
          for (let i = 0; i < N; i++) {
            const a = A[i];
            if (a === 0) continue;
            const qx = Math.abs(X[i]) - hx, qy = Math.abs(Y[i]) - hy, qz = Math.abs(Z[i]) - hz;
            const mx = qx > 0 ? qx : 0, my = qy > 0 ? qy : 0, mz = qz > 0 ? qz : 0;
            const L = Math.sqrt(mx * mx + my * my + mz * mz);
            let dx = 0, dy = 0, dz = 0;
            if (L > 0) {
              dx = mx / L; dy = my / L; dz = mz / L;
            } else {
              // inside: max(qx,qy,qz) selects one face
              if (qx >= qy && qx >= qz) dx = 1;
              else if (qy >= qz) dy = 1;
              else dz = 1;
            }
            g0 -= a * dx; g1 -= a * dy; g2 -= a * dz; g3 -= a;
            if (wantP) {
              GX[i] += a * dx * Math.sign(X[i]);
              GY[i] += a * dy * Math.sign(Y[i]);
              GZ[i] += a * dz * Math.sign(Z[i]);
            }
          }
          g[p] += g0; g[p + 1] += g1; g[p + 2] += g2;
          if (I.op === OP_ROUND_BOX) g[p + 3] += g3;
          break;
        }
        case OP_CAPSULE: {
          const X = fx[f], Y = fy[f], Z = fz[f], A = adj[I.out];
          const hh = nat[p + 1];
          let gr = 0, gh = 0;
          for (let i = 0; i < N; i++) {
            const a = A[i];
            if (a === 0) continue;
            gr -= a;
            const dy = Math.abs(Y[i]) - hh, my = dy > 0 ? dy : 0;
            const L = Math.sqrt(X[i] * X[i] + my * my + Z[i] * Z[i]);
            if (!(L > 0)) continue;
            const s = a / L;
            gh -= s * my;
            if (wantP) {
              GX[i] += s * X[i]; GY[i] += s * my * Math.sign(Y[i]); GZ[i] += s * Z[i];
            }
          }
          g[p] += gr; g[p + 1] += gh;
          break;
        }
        case OP_ELLIPSOID: {
          // d = k0 (k0 - 1) / k1 (k0 = |u|, u = p / r; k1 = |v|, v = u / r), clamped to >= -min(r)
          const X = fx[f], Y = fy[f], Z = fz[f], A = adj[I.out];
          const rx = nat[p], ry = nat[p + 1], rz = nat[p + 2];
          const m = -Math.min(rx, ry, rz);
          const am = rx <= ry && rx <= rz ? 0 : ry <= rz ? 1 : 2;
          let g0 = 0, g1 = 0, g2 = 0;
          for (let i = 0; i < N; i++) {
            const a = A[i];
            if (a === 0) continue;
            const ux = X[i] / rx, uy = Y[i] / ry, uz = Z[i] / rz;
            const vx = ux / rx, vy = uy / ry, vz = uz / rz;
            const k0 = Math.sqrt(ux * ux + uy * uy + uz * uz), k1 = Math.sqrt(vx * vx + vy * vy + vz * vz);
            const d = k1 > 0 ? (k0 * (k0 - 1)) / k1 : m;
            if (!(k1 > 0) || !(d > m)) {
              if (am === 0) g0 -= a; else if (am === 1) g1 -= a; else g2 -= a;
              continue;
            }
            // dd/dk0 / k0 and dd/dk1 / k1 (k0 > 0 whenever k1 > 0)
            const a0 = (a * (2 * k0 - 1)) / (k1 * k0), a1 = (-a * d) / (k1 * k1);
            g0 -= (a0 * ux * ux + 2 * a1 * vx * vx) / rx;
            g1 -= (a0 * uy * uy + 2 * a1 * vy * vy) / ry;
            g2 -= (a0 * uz * uz + 2 * a1 * vz * vz) / rz;
            if (wantP) {
              GX[i] += (a0 * ux + a1 * vx / rx) / rx;
              GY[i] += (a0 * uy + a1 * vy / ry) / ry;
              GZ[i] += (a0 * uz + a1 * vz / rz) / rz;
            }
          }
          g[p] += g0; g[p + 1] += g1; g[p + 2] += g2;
          break;
        }
        case OP_ROUND_CONE: {
          const X = fx[f], Y = fy[f], Z = fz[f], A = adj[I.out];
          const r1 = nat[p], r2 = nat[p + 1], hh = nat[p + 2];
          const G = RC_SCRATCH;
          let g0 = 0, g1 = 0, g2 = 0;
          for (let i = 0; i < N; i++) {
            const a = A[i];
            if (a === 0) continue;
            roundConeGrad(X[i], Y[i], Z[i], r1, r2, hh, G);
            g0 += a * G[0]; g1 += a * G[1]; g2 += a * G[2];
            if (wantP) { GX[i] += a * G[3]; GY[i] += a * G[4]; GZ[i] += a * G[5]; }
          }
          g[p] += g0; g[p + 1] += g1; g[p + 2] += g2;
          break;
        }
        case OP_CYLINDER: case OP_ROUND_CYLINDER: {
          const X = fx[f], Y = fy[f], Z = fz[f], A = adj[I.out];
          const r = nat[p], hh = nat[p + 1];
          if (I.op === OP_ROUND_CYLINDER) {
            let s = 0;
            for (let i = 0; i < N; i++) s += A[i];
            g[p + 2] -= s;
          }
          let gr = 0, gh = 0;
          for (let i = 0; i < N; i++) {
            const a = A[i];
            if (a === 0) continue;
            const rho = Math.sqrt(X[i] * X[i] + Z[i] * Z[i]);
            const dx = rho - r, dy = Math.abs(Y[i]) - hh;
            const mx = dx > 0 ? dx : 0, my = dy > 0 ? dy : 0;
            const L = Math.sqrt(mx * mx + my * my);
            let ex = 0, ey = 0;
            if (L > 0) {
              ex = mx / L; ey = my / L;
            } else if (dx >= dy) ex = 1;
            else ey = 1;
            gr -= a * ex; gh -= a * ey;
            if (wantP) {
              if (rho > 0) {
                const s = (a * ex) / rho;
                GX[i] += s * X[i]; GZ[i] += s * Z[i];
              }
              GY[i] += a * ey * Math.sign(Y[i]);
            }
          }
          g[p] += gr; g[p + 1] += gh;
          break;
        }
        case OP_TORUS: {
          const X = fx[f], Y = fy[f], Z = fz[f], A = adj[I.out];
          const R = nat[p];
          let gR = 0, gr = 0;
          for (let i = 0; i < N; i++) {
            const a = A[i];
            if (a === 0) continue;
            const rho = Math.sqrt(X[i] * X[i] + Z[i] * Z[i]);
            const u = rho - R, v = Y[i];
            const L = Math.sqrt(u * u + v * v);
            gr -= a;
            if (L > 0) {
              gR -= (a * u) / L;
              if (wantP) {
                if (rho > 0) {
                  const s = (a * u) / (L * rho);
                  GX[i] += s * X[i]; GZ[i] += s * Z[i];
                }
                GY[i] += (a * v) / L;
              }
            }
          }
          g[p] += gR; g[p + 1] += gr;
          break;
        }
        case OP_PLANE: {
          const X = fx[f], Y = fy[f], Z = fz[f], A = adj[I.out];
          const nx = nat[p], ny = nat[p + 1], nz = nat[p + 2];
          let g0 = 0, g1 = 0, g2 = 0, go = 0;
          for (let i = 0; i < N; i++) {
            const a = A[i];
            if (a === 0) continue;
            g0 += a * X[i]; g1 += a * Y[i]; g2 += a * Z[i]; go -= a;
            if (wantP) {
              GX[i] += a * nx; GY[i] += a * ny; GZ[i] += a * nz;
            }
          }
          g[p] += g0; g[p + 1] += g1; g[p + 2] += g2; g[p + 3] += go;
          break;
        }
        case OP_UNION: case OP_INTERSECT: case OP_SUBTRACT: {
          const A = vals[I.a], B = vals[I.b], O = adj[I.out], AA = adj[I.a], AB = adj[I.b];
          if (I.op === OP_UNION) {
            for (let i = 0; i < N; i++) {
              const o = O[i];
              if (o === 0) continue;
              if (A[i] < B[i]) AA[i] += o; else AB[i] += o;
            }
          } else if (I.op === OP_INTERSECT) {
            for (let i = 0; i < N; i++) {
              const o = O[i];
              if (o === 0) continue;
              if (A[i] > B[i]) AA[i] += o; else AB[i] += o;
            }
          } else {
            for (let i = 0; i < N; i++) {
              const o = O[i];
              if (o === 0) continue;
              if (A[i] > -B[i]) AA[i] += o; else AB[i] -= o;
            }
          }
          break;
        }
        case OP_SMOOTH_UNION: {
          const A = vals[I.a], B = vals[I.b], O = adj[I.out], AA = adj[I.a], AB = adj[I.b];
          const k = nat[p];
          let gk = 0;
          for (let i = 0; i < N; i++) {
            const o = O[i];
            if (o === 0) continue;
            const delta = A[i] - B[i], ad = Math.abs(delta);
            const aMin = A[i] < B[i];
            if (ad >= k) {
              if (aMin) AA[i] += o; else AB[i] += o;
              continue;
            }
            const h = 1 - ad / k, s = Math.sign(delta);
            AA[i] += o * ((aMin ? 1 : 0) + (h * s) / 2);
            AB[i] += o * ((aMin ? 0 : 1) - (h * s) / 2);
            gk += o * (-(h * ad) / (2 * k) - (h * h) / 4);
          }
          g[p] += gk;
          break;
        }
        case OP_SMOOTH_SUBTRACT: {
          // f = max(a, -b) + h^2 k / 4, h = 1 - |a + b| / k inside the blend
          const A = vals[I.a], B = vals[I.b], O = adj[I.out], AA = adj[I.a], AB = adj[I.b];
          const k = nat[p];
          let gk = 0;
          for (let i = 0; i < N; i++) {
            const o = O[i];
            if (o === 0) continue;
            const sum = A[i] + B[i], ad = Math.abs(sum);
            const aMax = A[i] > -B[i];
            if (ad >= k) {
              if (aMax) AA[i] += o; else AB[i] -= o;
              continue;
            }
            const h = 1 - ad / k, s = Math.sign(sum);
            AA[i] += o * ((aMax ? 1 : 0) - (h * s) / 2);
            AB[i] += o * ((aMax ? 0 : -1) - (h * s) / 2);
            gk += o * ((h * ad) / (2 * k) + (h * h) / 4);
          }
          g[p] += gk;
          break;
        }
        case OP_POP_XFORM: {
          const O = adj[I.out], AC = adj[I.a];
          if (I.scopeOp === OP_SCALE) {
            const s = nat[p], V = vals[I.a];
            let gs = 0;
            for (let i = 0; i < N; i++) {
              AC[i] += O[i] * s;
              gs += O[i] * V[i];
            }
            g[p] += gs;
          } else {
            for (let i = 0; i < N; i++) AC[i] += O[i];
          }
          break;
        }
        case OP_TRANSLATE: case OP_ROTATE: case OP_SCALE: {
          // Child scope's point adjoint is complete: push it into params and the parent frame.
          const cf = I.childFrame;
          const CX = gx[cf], CY = gy[cf], CZ = gz[cf];
          if (I.op === OP_TRANSLATE) {
            let t0 = 0, t1 = 0, t2 = 0;
            for (let i = 0; i < N; i++) {
              t0 -= CX[i]; t1 -= CY[i]; t2 -= CZ[i];
              if (wantP) {
                GX[i] += CX[i]; GY[i] += CY[i]; GZ[i] += CZ[i];
              }
            }
            g[p] += t0; g[p + 1] += t1; g[p + 2] += t2;
          } else if (I.op === OP_SCALE) {
            const s = nat[p], inv = 1 / s;
            const PX = fx[cf], PY = fy[cf], PZ = fz[cf];
            let gs = 0;
            for (let i = 0; i < N; i++) {
              gs -= (CX[i] * PX[i] + CY[i] * PY[i] + CZ[i] * PZ[i]) * inv;
              if (wantP) {
                GX[i] += CX[i] * inv; GY[i] += CY[i] * inv; GZ[i] += CZ[i] * inv;
              }
            }
            g[p] += gs;
          } else {
            // p' = v - 2w(u x v) + 2 u x (u x v), with v = parent point, q = (u, w) unit.
            const ux = nat[p], uy = nat[p + 1], uz = nat[p + 2], w = nat[p + 3];
            const X = fx[f], Y = fy[f], Z = fz[f];
            let gux = 0, guy = 0, guz = 0, gw = 0;
            for (let i = 0; i < N; i++) {
              const ax = CX[i], ay = CY[i], az = CZ[i];
              if (ax === 0 && ay === 0 && az === 0) continue;
              const vx = X[i], vy = Y[i], vz = Z[i];
              // c = u x v
              const cx = uy * vz - uz * vy, cy = uz * vx - ux * vz, cz = ux * vy - uy * vx;
              gw -= 2 * (ax * cx + ay * cy + az * cz);
              // v x g
              const vgx = vy * az - vz * ay, vgy = vz * ax - vx * az, vgz = vx * ay - vy * ax;
              // (u x v) x g
              const cgx = cy * az - cz * ay, cgy = cz * ax - cx * az, cgz = cx * ay - cy * ax;
              // g x u, then v x (g x u)
              const gux_ = ay * uz - az * uy, guy_ = az * ux - ax * uz, guz_ = ax * uy - ay * ux;
              const vgux = vy * guz_ - vz * guy_, vguy = vz * gux_ - vx * guz_, vguz = vx * guy_ - vy * gux_;
              gux += -2 * w * vgx + 2 * cgx + 2 * vgux;
              guy += -2 * w * vgy + 2 * cgy + 2 * vguy;
              guz += -2 * w * vgz + 2 * cgz + 2 * vguz;
              if (wantP) {
                // dL/dv = R g (forward rotation of g by q): g + 2w(u x g) + 2 u x (u x g)
                const ugx = uy * az - uz * ay, ugy = uz * ax - ux * az, ugz = ux * ay - uy * ax;
                const uugx = uy * ugz - uz * ugy, uugy = uz * ugx - ux * ugz, uugz = ux * ugy - uy * ugx;
                GX[i] += ax + 2 * w * ugx + 2 * uugx;
                GY[i] += ay + 2 * w * ugy + 2 * uugy;
                GZ[i] += az + 2 * w * ugz + 2 * uugz;
              }
            }
            g[p] += gux; g[p + 1] += guy; g[p + 2] += guz; g[p + 3] += gw;
          }
          break;
        }
      }
    }
  }
}

/** Central finite-difference gradient of any scalar function of the raw vector (for checking / fallback). */
export function finiteDifferenceGrad(
  f: (raw: Float64Array) => number,
  raw: Float64Array,
  h = 1e-5,
  out: Float64Array = new Float64Array(raw.length)
): Float64Array {
  const x = Float64Array.from(raw);
  for (let i = 0; i < x.length; i++) {
    const x0 = x[i];
    x[i] = x0 + h;
    const fp = f(x);
    x[i] = x0 - h;
    const fm = f(x);
    x[i] = x0;
    out[i] = (fp - fm) / (2 * h);
  }
  return out;
}
