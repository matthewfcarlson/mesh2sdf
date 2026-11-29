import { describe, expect, it } from 'vitest';
import { encodeRPN } from '../src/rpn/encode';
import { Op } from '../src/rpn/opcodes';
import {
  box, cylinder, intersect, plane, rotateAxisAngle, scale, smoothSubtract, smoothUnion, sphere, subtract, torus, translate, union,
} from '../src/rpn/tree';
import { evaluateWithOwner } from '../src/viz/raymarch-cpu';
import {
  buildCullGrid, cellIndex, cellLeafCount, evaluateFlat, extractPrimitives, flattenProgram, gridLayout, leafOrdinals, programLength,
  NO_LEAF,
} from '../src/viz/raymarch-cull';
import type { BoundingBox } from '../src/mesh/types';
import type { V3 } from '../src/rpn/math';
import { rng, syntheticChain } from './synthetic-programs';

const B: BoundingBox = { min: { x: -1.3, y: -1.3, z: -1.3 }, max: { x: 1.3, y: 1.3, z: 1.3 } };

const mixed = smoothSubtract(
  intersect(
    smoothUnion(translate(box(0.6, 0.4, 0.5), 0.2, 0, 0), scale(translate(rotateAxisAngle(torus(0.5, 0.15), 1, 0, 0, 0.4), 0, 0.3, 0), 1.3), 0.2),
    plane(0.2, 1, 0.1, 0.4)
  ),
  scale(rotateAxisAngle(translate(cylinder(0.2, 1.5), 0.1, 0, 0), 1, 0, 0, Math.PI / 2), 0.8), 0.1);

function randomPoints(n: number, seed: number, ext = 1.5): V3[] {
  const r = rng(seed);
  return Array.from({ length: n }, () => [(r() * 2 - 1) * ext, (r() * 2 - 1) * ext, (r() * 2 - 1) * ext] as V3);
}

describe('flattenProgram', () => {
  it('folds transforms into leaves and matches the bracketed interpreter (values and owners)', () => {
    for (const tree of [mixed, syntheticChain(60, { seed: 2 }), subtract(sphere(1), scale(scale(box(0.3, 0.3, 0.3), 2), 0.7))]) {
      const enc = encodeRPN(tree);
      const flat = flattenProgram(enc)!;
      expect(flat).not.toBeNull();
      // only leaves and binary ops remain
      for (let i = 0; i < flat.count; i++) {
        const op = flat.data[i * 20];
        expect(op <= Op.PLANE || (op >= Op.UNION && op <= Op.SMOOTH_SUBTRACT)).toBe(true);
      }
      for (const p of randomPoints(400, 3)) {
        const e = evaluateWithOwner(enc, p), f = evaluateFlat(flat, p);
        expect(f.d).toBeCloseTo(e.d, 5);
        expect(f.owner).toBe(e.owner);
      }
    }
  });

  it('rejects unknown opcodes and malformed programs', () => {
    const enc = encodeRPN(union(sphere(1), sphere(0.5)));
    const bad = Float32Array.from(enc.data);
    bad[8] = 0x7e;
    expect(flattenProgram(bad)).toBeNull();
    const unbalanced = new Float32Array(16);
    unbalanced[0] = Op.SPHERE; unbalanced[1] = 1; unbalanced[8] = Op.UNION;
    expect(flattenProgram(unbalanced)).toBeNull();
  });

  it('helpers: program length, leaf ordinals, primitive extraction', () => {
    const enc = encodeRPN(mixed);
    const n = programLength(enc);
    const ords = leafOrdinals(enc);
    expect(ords.length).toBe(n);
    expect([...ords].filter((o) => o !== NO_LEAF)).toEqual([0, 1, 2, 3]);
    const ex = extractPrimitives(enc, 1, 2);
    for (const p of randomPoints(100, 4)) {
      const hd = Math.min(evaluateWithOwner(enc, p, { highlight: 1 }).hd, evaluateWithOwner(enc, p, { highlight: 2 }).hd);
      expect(evaluateWithOwner(ex.code, p).d).toBeCloseTo(hd, 6);
    }
    expect([...ex.ordinals].filter((o) => o !== NO_LEAF)).toEqual([1, 2]);
  });
});

describe('culling grid (CPU mirror of raymarch-grid.wgsl)', () => {
  it.each([
    ['synthetic 150', syntheticChain(150, { seed: 5 })],
    ['mixed ops', mixed],
    ['intersections', intersect(union(sphere(1), translate(sphere(0.6), 1, 0, 0)), subtract(box(1.2, 0.7, 1.2), translate(sphere(0.4), 0, 0.6, 0)))],
  ])('%s: the masked program is exact inside every cell and far cells bound the value from below', (_name, tree) => {
    const enc = encodeRPN(tree);
    const flat = flattenProgram(enc)!;
    const layout = gridLayout(B, 12, 0.2);
    const grow = { first: 1, last: 2, amount: 0.35 };
    for (const g of [null, grow]) {
      const grid = buildCullGrid(flat, layout, g);
      for (const p of randomPoints(1500, 7, 1.5)) {
        const full = evaluateFlat(flat, p, { grow: g });
        const culled = evaluateFlat(flat, p, { grid, grow: g });
        expect(culled.d).toBe(full.d); // same operations on the kept operands
        expect(culled.owner).toBe(full.owner);
        const ci = cellIndex(layout, p);
        if (ci >= 0) {
          expect(grid.lo[ci]).toBeLessThanOrEqual(full.d + 1e-12);
          expect(grid.hi[ci]).toBeGreaterThanOrEqual(full.d - 1e-12);
          const far = evaluateFlat(flat, p, { grid, grow: g, farThreshold: 0.3 });
          if (far.far) expect(far.d).toBeLessThanOrEqual(full.d);
        }
      }
    }
  });

  it('prunes most primitives near the surface of a 300-primitive chain (and builds fast enough to test)', () => {
    const flat = flattenProgram(encodeRPN(syntheticChain(300, { seed: 3 })))!;
    const layout = gridLayout(B, 16, 0.3);
    const grid = buildCullGrid(flat, layout);
    let cells = 0, kept = 0;
    for (let c = 0; c < layout.res ** 3; c++) {
      if (grid.lo[c] > 0 || grid.hi[c] < 0) continue; // surface cells only
      cells++;
      kept += cellLeafCount(grid, c, flat);
    }
    expect(cells).toBeGreaterThan(50);
    expect(kept / cells).toBeLessThan(60); // of 300 (about 14 with the default 32^3 grid)
  });
});
