/** Tree -> RPN Float32Array encoder (format documented in opcodes.ts). */

import { INSTRUCTION_FLOATS, MAX_STACK_DEPTH, Op } from './opcodes';
import type { SdfNode } from './tree';

export interface EncodedRPN {
  /** count * INSTRUCTION_FLOATS floats */
  data: Float32Array;
  count: number;
  maxValueDepth: number;
  maxXformDepth: number;
}

export class RPNError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'RPNError';
  }
}

export function encodeRPN(root: SdfNode, maxDepth: number = MAX_STACK_DEPTH): EncodedRPN {
  const ins: number[][] = [];
  let vd = 0, maxV = 0, xd = 0, maxX = 0;
  const emit = (op: number, ...params: number[]) => ins.push([op, ...params]);
  const pushV = () => {
    maxV = Math.max(maxV, ++vd);
    if (vd > maxDepth) throw new RPNError(`value stack overflow (depth ${vd} > ${maxDepth})`);
  };
  const scope = (op: number, params: number[], child: SdfNode) => {
    emit(op, ...params);
    maxX = Math.max(maxX, ++xd);
    if (xd > maxDepth) throw new RPNError(`transform stack overflow (depth ${xd} > ${maxDepth})`);
    walk(child);
    emit(Op.POP_XFORM);
    xd--;
  };
  const walk = (n: SdfNode): void => {
    switch (n.type) {
      case 'sphere': emit(Op.SPHERE, n.r); pushV(); break;
      case 'box': emit(Op.BOX, ...n.h); pushV(); break;
      case 'cylinder': emit(Op.CYLINDER, n.r, n.halfHeight); pushV(); break;
      case 'torus': emit(Op.TORUS, n.major, n.minor); pushV(); break;
      case 'plane': emit(Op.PLANE, ...n.n, n.offset); pushV(); break;
      case 'roundBox': emit(Op.ROUND_BOX, ...n.h, n.r); pushV(); break;
      case 'capsule': emit(Op.CAPSULE, n.r, n.halfHeight); pushV(); break;
      case 'ellipsoid': emit(Op.ELLIPSOID, ...n.r); pushV(); break;
      case 'roundCone': emit(Op.ROUND_CONE, n.r1, n.r2, n.halfHeight); pushV(); break;
      case 'roundCylinder': emit(Op.ROUND_CYLINDER, n.r, n.halfHeight, n.rr); pushV(); break;
      case 'union': case 'intersect': case 'subtract': case 'smoothUnion': case 'smoothSubtract': {
        walk(n.a);
        walk(n.b);
        if (n.type === 'union') emit(Op.UNION);
        else if (n.type === 'intersect') emit(Op.INTERSECT);
        else if (n.type === 'subtract') emit(Op.SUBTRACT);
        else emit(n.type === 'smoothUnion' ? Op.SMOOTH_UNION : Op.SMOOTH_SUBTRACT, (n as { k: number }).k);
        vd--;
        break;
      }
      case 'translate': scope(Op.TRANSLATE, n.t, n.child); break;
      case 'rotate': scope(Op.ROTATE, n.q, n.child); break;
      case 'scale': scope(Op.SCALE, [n.s], n.child); break;
    }
  };
  walk(root);
  const data = new Float32Array(ins.length * INSTRUCTION_FLOATS);
  ins.forEach((row, i) => data.set(row, i * INSTRUCTION_FLOATS));
  return { data, count: ins.length, maxValueDepth: maxV, maxXformDepth: maxX };
}
