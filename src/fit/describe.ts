/** Human-readable program text (pure). */

import type { SdfNode } from '../rpn/tree';

const f = (v: number): string => {
  const s = (Math.abs(v) < 1e-9 ? 0 : v).toPrecision(3);
  return String(parseFloat(s));
};
const vec = (v: readonly number[]): string => `(${v.map(f).join(', ')})`;

/** Single-line expression, e.g. UNION(sphere r=0.5, translate(0.1, 0, 0, box h=(1, 1, 1))). */
export function formatProgram(n: SdfNode): string {
  switch (n.type) {
    case 'sphere': return `sphere r=${f(n.r)}`;
    case 'box': return `box h=${vec(n.h)}`;
    case 'cylinder': return `cylinder r=${f(n.r)} hh=${f(n.halfHeight)}`;
    case 'torus': return `torus R=${f(n.major)} r=${f(n.minor)}`;
    case 'plane': return `plane n=${vec(n.n)} d=${f(n.offset)}`;
    case 'roundBox': return `roundBox h=${vec(n.h)} r=${f(n.r)}`;
    case 'capsule': return `capsule r=${f(n.r)} hh=${f(n.halfHeight)}`;
    case 'ellipsoid': return `ellipsoid r=${vec(n.r)}`;
    case 'roundCone': return `roundCone r1=${f(n.r1)} r2=${f(n.r2)} hh=${f(n.halfHeight)}`;
    case 'roundCylinder': return `roundCylinder r=${f(n.r)} hh=${f(n.halfHeight)} rr=${f(n.rr)}`;
    case 'union': case 'intersect': case 'subtract':
      return `${n.type.toUpperCase()}(${formatProgram(n.a)}, ${formatProgram(n.b)})`;
    case 'smoothUnion': return `SMOOTH_UNION(${formatProgram(n.a)}, ${formatProgram(n.b)}, k=${f(n.k)})`;
    case 'smoothSubtract': return `SMOOTH_SUBTRACT(${formatProgram(n.a)}, ${formatProgram(n.b)}, k=${f(n.k)})`;
    case 'translate': return `translate(${n.t.map(f).join(', ')}, ${formatProgram(n.child)})`;
    case 'rotate': return `rotate(q=${vec(n.q)}, ${formatProgram(n.child)})`;
    case 'scale': return `scale(${f(n.s)}, ${formatProgram(n.child)})`;
  }
}

/** Multi-line indented form. */
export function formatProgramTree(n: SdfNode, indent = 0): string {
  const pad = '  '.repeat(indent);
  switch (n.type) {
    case 'union': case 'intersect': case 'subtract':
      return `${pad}${n.type.toUpperCase()}\n${formatProgramTree(n.a, indent + 1)}\n${formatProgramTree(n.b, indent + 1)}`;
    case 'smoothUnion': case 'smoothSubtract':
      return `${pad}${n.type === 'smoothUnion' ? 'SMOOTH_UNION' : 'SMOOTH_SUBTRACT'} k=${f(n.k)}\n${formatProgramTree(n.a, indent + 1)}\n${formatProgramTree(n.b, indent + 1)}`;
    case 'translate': return `${pad}translate ${vec(n.t)}\n${formatProgramTree(n.child, indent + 1)}`;
    case 'rotate': return `${pad}rotate q=${vec(n.q)}\n${formatProgramTree(n.child, indent + 1)}`;
    case 'scale': return `${pad}scale ${f(n.s)}\n${formatProgramTree(n.child, indent + 1)}`;
    default: return pad + formatProgram(n);
  }
}

/** Leaf primitives in order, each with its combining op (first has op 'base'). */
export function listPrimitives(n: SdfNode): string[] {
  const out: string[] = [];
  const walk = (node: SdfNode, xf: string[], op: string) => {
    switch (node.type) {
      case 'union': case 'intersect': case 'subtract':
        walk(node.a, xf, op);
        walk(node.b, xf, node.type);
        return;
      case 'smoothUnion': case 'smoothSubtract':
        walk(node.a, xf, op);
        walk(node.b, xf, node.type);
        return;
      case 'translate': walk(node.child, [...xf, `at ${vec(node.t)}`], op); return;
      case 'rotate': walk(node.child, [...xf, `rot ${vec(node.q)}`], op); return;
      case 'scale': walk(node.child, [...xf, `x${f(node.s)}`], op); return;
      default:
        out.push(`${op === 'base' ? '' : op + ' '}${formatProgram(node)}${xf.length ? ' ' + xf.join(' ') : ''}`);
    }
  };
  walk(n, [], 'base');
  return out;
}
