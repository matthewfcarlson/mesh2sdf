import { describe, it, expect } from 'vitest';
import { sphere, box, cylinder, union, subtract, smoothUnion, translate, scale, rotateAxisAngle } from '../src/rpn';
import type { SdfNode } from '../src/rpn';
import { layoutTree, type LayoutNode } from '../src/viz/tree-layout';

function chainOf(n: number): SdfNode {
  let t: SdfNode = sphere(1);
  for (let i = 1; i < n; i++) t = (i % 3 === 0 ? subtract : union)(t, translate(i % 2 ? box(1, 1, 1) : cylinder(0.5, 1), i, 0, 0));
  return t;
}

const overlap = (a: LayoutNode, b: LayoutNode) =>
  Math.abs(a.x - b.x) < (a.w + b.w) / 2 && Math.abs(a.y - b.y) < (a.h + b.h) / 2;

describe('layoutTree', () => {
  it('no overlaps, parents centred, inside bounds', () => {
    const trees = [chainOf(1), chainOf(2), chainOf(5), chainOf(12), chainOf(24),
      smoothUnion(union(sphere(1), box(1, 1, 1)), subtract(sphere(1), scale(sphere(1), 2)), 0.1)];
    for (const t of trees) {
      const L = layoutTree(t);
      for (let i = 0; i < L.nodes.length; i++)
        for (let j = i + 1; j < L.nodes.length; j++) expect(overlap(L.nodes[i], L.nodes[j])).toBe(false);
      for (const n of L.nodes) {
        if (n.children.length === 2) {
          // spine of a left-deep chain: above the left child; otherwise centred
          const spine = n.children[0].children.length > 0 && n.children[1].children.length === 0;
          expect(n.x).toBeCloseTo(spine ? n.children[0].x : (n.children[0].x + n.children[1].x) / 2, 9);
        }
        for (const c of n.children) expect(c.y).toBeGreaterThan(n.y);
        expect(n.x - n.w / 2).toBeGreaterThanOrEqual(0);
        expect(n.x + n.w / 2).toBeLessThanOrEqual(L.width + 1e-9);
        expect(n.y + n.h / 2).toBeLessThanOrEqual(L.height + 1e-9);
      }
    }
  });

  it('is deterministic', () => {
    const t = chainOf(7);
    expect(JSON.stringify(layoutTree(t))).toBe(JSON.stringify(layoutTree(t)));
  });

  it('indexes primitives left to right and collapses transforms into chips', () => {
    const t = subtract(union(sphere(1), scale(rotateAxisAngle(box(1, 1, 1), 0, 0, 1, 1), 2)), translate(sphere(0.3), 1, 2, 3));
    const L = layoutTree(t);
    expect(L.primitiveCount).toBe(3);
    expect(L.nodes.length).toBe(5);
    const prims = L.nodes.filter((n) => n.isPrimitive).sort((a, b) => a.primitiveIndex! - b.primitiveIndex!);
    expect(prims.map((p) => p.kind)).toEqual(['sphere', 'box', 'sphere']);
    expect(prims[1].chips.map((c) => c.type)).toEqual(['scale', 'rotate']);
    expect(prims[2].chips[0].text).toContain('(1, 2, 3)');
    const ops = L.nodes.filter((n) => !n.isPrimitive);
    expect(ops.map((o) => o.appearsAt).sort()).toEqual([2, 3]);
  });

  it('12-primitive left-deep chain has sensible size', () => {
    const L = layoutTree(chainOf(12));
    expect(L.primitiveCount).toBe(12);
    expect(L.height).toBeLessThan(12 * 140);
    expect(L.width).toBeLessThan(12 * 200);
    // aspect is not absurd
    expect(L.width / L.height).toBeLessThan(4);
  });

  it('long left-deep chains stay narrow (a column of ops, primitives beside them)', () => {
    const L12 = layoutTree(chainOf(12)), L24 = layoutTree(chainOf(24));
    expect(L24.primitiveCount).toBe(24);
    // width does not grow with the chain length
    expect(L24.width).toBeLessThan(500);
    expect(L24.width).toBeCloseTo(L12.width, 6);
    const ops = L24.nodes.filter((n) => !n.isPrimitive);
    const spineX = ops.map((o) => o.x);
    expect(Math.max(...spineX) - Math.min(...spineX)).toBeLessThan(1e-9);
  });
});
