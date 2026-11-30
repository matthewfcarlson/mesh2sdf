/**
 * Reference evaluators: direct tree walk and the RPN stack machine that the
 * WGSL interpreter must match.
 */

import { INSTRUCTION_FLOATS, MAX_STACK_DEPTH, Op } from './opcodes';
import type { EncodedRPN } from './encode';
import { RPNError } from './encode';
import type { SdfNode } from './tree';
import {
  primBox, primCapsule, primCylinder, primEllipsoid, primPlane, primRoundBox, primRoundCone, primRoundCylinder, primSphere, primTorus, rotateInv, smoothMin, smoothSubtract, type V3,
} from './math';

/** Distance of leaf opcode `op` with parameters a..d at local point p (plane for unknown leaf ops). */
export function evaluateLeafOp(op: number, p: V3, a: number, b: number, c: number, d: number): number {
  switch (op) {
    case Op.SPHERE: return primSphere(p, a);
    case Op.BOX: return primBox(p, [a, b, c]);
    case Op.CYLINDER: return primCylinder(p, a, b);
    case Op.TORUS: return primTorus(p, a, b);
    case Op.ROUND_BOX: return primRoundBox(p, [a, b, c], d);
    case Op.CAPSULE: return primCapsule(p, a, b);
    case Op.ELLIPSOID: return primEllipsoid(p, [a, b, c]);
    case Op.ROUND_CONE: return primRoundCone(p, a, b, c);
    case Op.ROUND_CYLINDER: return primRoundCylinder(p, a, b, c);
    default: return primPlane(p, [a, b, c], d);
  }
}

export function evaluateTree(n: SdfNode, p: V3): number {
  switch (n.type) {
    case 'sphere': return primSphere(p, n.r);
    case 'box': return primBox(p, n.h);
    case 'cylinder': return primCylinder(p, n.r, n.halfHeight);
    case 'torus': return primTorus(p, n.major, n.minor);
    case 'plane': return primPlane(p, n.n, n.offset);
    case 'roundBox': return primRoundBox(p, n.h, n.r);
    case 'capsule': return primCapsule(p, n.r, n.halfHeight);
    case 'ellipsoid': return primEllipsoid(p, n.r);
    case 'roundCone': return primRoundCone(p, n.r1, n.r2, n.halfHeight);
    case 'roundCylinder': return primRoundCylinder(p, n.r, n.halfHeight, n.rr);
    case 'union': return Math.min(evaluateTree(n.a, p), evaluateTree(n.b, p));
    case 'intersect': return Math.max(evaluateTree(n.a, p), evaluateTree(n.b, p));
    case 'subtract': return Math.max(evaluateTree(n.a, p), -evaluateTree(n.b, p));
    case 'smoothUnion': return smoothMin(evaluateTree(n.a, p), evaluateTree(n.b, p), n.k);
    case 'smoothSubtract': return smoothSubtract(evaluateTree(n.a, p), evaluateTree(n.b, p), n.k);
    case 'translate': return evaluateTree(n.child, [p[0] - n.t[0], p[1] - n.t[1], p[2] - n.t[2]]);
    case 'rotate': return evaluateTree(n.child, rotateInv(p, n.q));
    case 'scale': return evaluateTree(n.child, [p[0] / n.s, p[1] / n.s, p[2] / n.s]) * n.s;
  }
}

/**
 * Evaluate an encoded program at a point. Accepts either an EncodedRPN or a
 * raw Float32Array (terminated by END / zero padding).
 */
export function evaluateRPN(program: EncodedRPN | Float32Array, point: V3): number {
  const code = program instanceof Float32Array ? program : program.data;
  const n = program instanceof Float32Array ? Math.floor(code.length / INSTRUCTION_FLOATS) : program.count;
  const vs = new Float64Array(MAX_STACK_DEPTH);
  let vsp = 0;
  // transform stack: saved point + distance factor
  const xp = new Float64Array(MAX_STACK_DEPTH * 3);
  const xf = new Float64Array(MAX_STACK_DEPTH);
  let xsp = 0;
  let p: V3 = [point[0], point[1], point[2]];

  const push = (v: number) => {
    if (vsp >= MAX_STACK_DEPTH) throw new RPNError('value stack overflow');
    vs[vsp++] = v;
  };
  const pop = () => {
    if (vsp <= 0) throw new RPNError('value stack underflow');
    return vs[--vsp];
  };
  const begin = (factor: number, np: V3) => {
    if (xsp >= MAX_STACK_DEPTH) throw new RPNError('transform stack overflow');
    xp[xsp * 3] = p[0]; xp[xsp * 3 + 1] = p[1]; xp[xsp * 3 + 2] = p[2];
    xf[xsp++] = factor;
    p = np;
  };

  for (let i = 0; i < n; i++) {
    const o = i * INSTRUCTION_FLOATS;
    const op = code[o];
    const a = code[o + 1], b = code[o + 2], c = code[o + 3], d = code[o + 4];
    if (op === Op.END) break;
    switch (op) {
      case Op.SPHERE: push(primSphere(p, a)); break;
      case Op.BOX: push(primBox(p, [a, b, c])); break;
      case Op.CYLINDER: push(primCylinder(p, a, b)); break;
      case Op.TORUS: push(primTorus(p, a, b)); break;
      case Op.PLANE: push(primPlane(p, [a, b, c], d)); break;
      case Op.ROUND_BOX: push(primRoundBox(p, [a, b, c], d)); break;
      case Op.CAPSULE: push(primCapsule(p, a, b)); break;
      case Op.ELLIPSOID: push(primEllipsoid(p, [a, b, c])); break;
      case Op.ROUND_CONE: push(primRoundCone(p, a, b, c)); break;
      case Op.ROUND_CYLINDER: push(primRoundCylinder(p, a, b, c)); break;
      case Op.UNION: { const y = pop(), x = pop(); push(Math.min(x, y)); break; }
      case Op.INTERSECT: { const y = pop(), x = pop(); push(Math.max(x, y)); break; }
      case Op.SUBTRACT: { const y = pop(), x = pop(); push(Math.max(x, -y)); break; }
      case Op.SMOOTH_UNION: { const y = pop(), x = pop(); push(smoothMin(x, y, a)); break; }
      case Op.SMOOTH_SUBTRACT: { const y = pop(), x = pop(); push(smoothSubtract(x, y, a)); break; }
      case Op.TRANSLATE: begin(1, [p[0] - a, p[1] - b, p[2] - c]); break;
      case Op.ROTATE: begin(1, rotateInv(p, [a, b, c, d])); break;
      case Op.SCALE: begin(a, [p[0] / a, p[1] / a, p[2] / a]); break;
      case Op.POP_XFORM: {
        if (xsp <= 0) throw new RPNError('transform stack underflow');
        xsp--;
        p = [xp[xsp * 3], xp[xsp * 3 + 1], xp[xsp * 3 + 2]];
        push(pop() * xf[xsp]);
        break;
      }
      default: throw new RPNError(`unknown opcode ${op} at instruction ${i}`);
    }
  }
  if (vsp !== 1) throw new RPNError(`program left ${vsp} values on the stack (expected 1)`);
  if (xsp !== 0) throw new RPNError('unbalanced transform scopes');
  return vs[0];
}
