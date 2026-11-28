import { describe, expect, it } from 'vitest';
import {
  box, cylinder, encodeRPN, evaluateRPN, intersect, rotateAxisAngle, scale, smoothSubtract, smoothUnion, sphere,
  subtract, torus, translate, union, type SdfNode, Op,
} from '../src/rpn';
import type { V3 } from '../src/rpn/math';
import {
  cameraBasis, countProgramPrimitives, estimateSurfaceBounds, evaluateWithOwner, frameBounds, orbitDirection, rayBox,
  rayDirection, traceRay, primitiveColorCss, PRIMITIVE_PALETTE,
} from '../src/viz/raymarch-cpu';
import { packRaymarchUniforms, RAYMARCH_UNIFORM_BYTES, type RaymarchFrameState } from '../src/viz/raymarch-view';

const B = { min: { x: -2, y: -2, z: -2 }, max: { x: 2, y: 2, z: 2 } };

function rng(seed: number) {
  return () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 2 ** 32);
}

const trees: Record<string, SdfNode> = {
  mixed: smoothSubtract(
    smoothUnion(translate(box(0.6, 0.4, 0.5), 0.2, 0, 0), scale(translate(torus(0.5, 0.15), 0, 0.3, 0), 1.3), 0.2),
    rotateAxisAngle(cylinder(0.2, 1.5), 1, 0, 0, Math.PI / 2), 0.1),
  csg: intersect(subtract(union(sphere(1), translate(sphere(0.6), 1, 0, 0)), box(0.3, 2, 0.3)), box(1.5, 0.8, 1.5)),
};

describe('evaluateWithOwner', () => {
  it('matches evaluateRPN distances', () => {
    const r = rng(1);
    for (const t of Object.values(trees)) {
      const enc = encodeRPN(t);
      for (let i = 0; i < 300; i++) {
        const p: V3 = [r() * 4 - 2, r() * 4 - 2, r() * 4 - 2];
        expect(evaluateWithOwner(enc, p).d).toBeCloseTo(evaluateRPN(enc, p), 6);
      }
    }
  });

  it('assigns owners: union -> nearer, subtract -> cut face, intersect -> dominant', () => {
    const u = encodeRPN(union(sphere(1), translate(sphere(1), 3, 0, 0)));
    expect(evaluateWithOwner(u, [-1.5, 0, 0]).owner).toBe(0);
    expect(evaluateWithOwner(u, [4.5, 0, 0]).owner).toBe(1);
    const s = encodeRPN(subtract(box(1, 1, 1), sphere(0.5)));
    expect(evaluateWithOwner(s, [0, 0, 0]).owner).toBe(1); // inside the hole: the cut face
    expect(evaluateWithOwner(s, [0.95, 0.95, 0]).owner).toBe(0);
    const it = encodeRPN(intersect(sphere(1), box(2, 0.2, 2)));
    expect(evaluateWithOwner(it, [0, 0.5, 0]).owner).toBe(1);
    expect(evaluateWithOwner(it, [1.5, 0, 0]).owner).toBe(0);
    const sm = encodeRPN(smoothUnion(sphere(1), translate(sphere(1), 1.5, 0, 0), 0.3));
    expect(evaluateWithOwner(sm, [-1.2, 0, 0]).owner).toBe(0);
    expect(evaluateWithOwner(sm, [2.7, 0, 0]).owner).toBe(1);
  });

  it('reports the world distance to the highlighted primitive through scales', () => {
    const t = encodeRPN(union(sphere(0.5), scale(translate(sphere(0.5), 2, 0, 0), 2)));
    const p: V3 = [0, 3, 0];
    // primitive 1 is a sphere of radius 1 at (4, 0, 0) in world units
    expect(evaluateWithOwner(t, p, { highlight: 1 }).hd).toBeCloseTo(Math.hypot(4, 3) - 1, 6);
    expect(evaluateWithOwner(t, p, { highlight: 0 }).hd).toBeCloseTo(3 - 0.5, 6);
    expect(evaluateWithOwner(t, p).hd).toBe(1e9);
  });

  it('grow scales the chosen primitive about its local origin', () => {
    const t = encodeRPN(union(sphere(0.5), translate(sphere(0.5), 2, 0, 0)));
    expect(evaluateWithOwner(t, [2, 0, 0], { growPrimitive: 1, growAmount: 0.5 }).d).toBeCloseTo(-0.25, 6);
    expect(evaluateWithOwner(t, [2.5, 0, 0], { growPrimitive: 1, growAmount: 0.5 }).d).toBeCloseTo(0.25, 6);
    expect(evaluateWithOwner(t, [2, 0, 0], { growPrimitive: 1, growAmount: 0.5 }).owner).toBe(1);
    expect(evaluateWithOwner(t, [2.05, 0, 0], { growPrimitive: 1, growAmount: 0 }).d).toBeGreaterThan(0);
  });

  it('returns NaN for invalid programs', () => {
    const bad = new Float32Array(16);
    bad[0] = Op.SPHERE; bad[1] = 1; bad[8] = Op.UNION;
    expect(evaluateWithOwner(bad, [0, 0, 0]).d).toBeNaN();
    expect(evaluateWithOwner(new Float32Array(8), [0, 0, 0]).d).toBeNaN();
  });

  it('counts primitives', () => {
    expect(countProgramPrimitives(encodeRPN(trees.mixed))).toBe(3);
    expect(countProgramPrimitives(encodeRPN(trees.csg))).toBe(4);
  });
});

describe('camera and framing', () => {
  it('builds an orthonormal basis looking at the target', () => {
    const b = cameraBasis({ azimuth: 30, elevation: 20, distance: 3 }, [1, 2, 3], 2);
    const dot = (a: V3, c: V3) => a[0] * c[0] + a[1] * c[1] + a[2] * c[2];
    expect(dot(b.right, b.up)).toBeCloseTo(0);
    expect(dot(b.right, b.forward)).toBeCloseTo(0);
    expect(dot(b.up, b.forward)).toBeCloseTo(0);
    expect(b.up[1]).toBeGreaterThan(0);
    expect(Math.hypot(b.eye[0] - 1, b.eye[1] - 2, b.eye[2] - 3)).toBeCloseTo(6);
    const c = rayDirection(b, 16 / 9, 0, 0);
    c.forEach((v, i) => expect(v).toBeCloseTo(b.forward[i]));
    expect(orbitDirection(0, 0)).toEqual([0, 0, 1]);
  });

  it('estimates tight surface bounds', () => {
    const t = encodeRPN(translate(box(0.5, 0.25, 0.5), 0.5, -1, 0));
    const b = estimateSurfaceBounds(t, B, 40)!;
    expect(b.min.y).toBeGreaterThan(-1.5);
    expect(b.min.y).toBeLessThan(-1.15);
    expect(b.max.x).toBeLessThan(1.15);
    expect(b.min.x).toBeGreaterThan(-0.15);
    const f = frameBounds(b);
    expect(f.target[1]).toBeCloseTo(-1, 0);
    expect(estimateSurfaceBounds(encodeRPN(translate(sphere(0.1), 10, 0, 0)), B)).toBeNull();
  });

  it('traces rays and reports owners', () => {
    const t = encodeRPN(union(translate(sphere(0.5), -1, 0, 0), translate(box(0.4, 0.4, 0.4), 1, 0, 0)));
    const left = traceRay(t, B, [-1, 0, 5], [0, 0, -1])!;
    expect(left.owner).toBe(0);
    expect(left.t).toBeCloseTo(4.5, 3);
    const right = traceRay(t, B, [1, 0, 5], [0, 0, -1])!;
    expect(right.owner).toBe(1);
    expect(right.t).toBeCloseTo(4.6, 3);
    expect(traceRay(t, B, [0, 1.5, 5], [0, 0, -1])).toBeNull();
    expect(rayBox([0, 0, 5], [0, 0, -1], B)).toEqual([3, 7]);
  });
});

describe('uniform packing and palette', () => {
  it('lays out the WGSL Uniforms struct', () => {
    const s: RaymarchFrameState = {
      eye: [1, 2, 3], right: [1, 0, 0], up: [0, 1, 0], forward: [0, 0, -1], fovScale: 0.5, aspect: 2,
      width: 640, height: 320, instructionCount: 7, highlight: -1, boxMin: [-1, -1, -1], boxMax: [1, 1, 1],
      groundY: -0.5, sceneRadius: 1.5, bgTop: [0.1, 0.2, 0.3], bgBottom: [0, 0, 0], lightDir: [0, 1, 0], flags: 0x81,
      refMin: [-2, -2, -2], refVoxel: 0.1, refRes: 40, refChannel: 3, growPrimitive: 2, growAmount: 0.25,
      ghostColor: [1, 1, 1], ghostOpacity: 0.3, baseColor: [0.5, 0.5, 0.5], dimAmount: 0.8, maxSteps: 99,
      palette: [[1, 0, 0], [0, 1, 0]],
    };
    const buf = packRaymarchUniforms(s);
    expect(buf.byteLength).toBe(RAYMARCH_UNIFORM_BYTES);
    const f = new Float32Array(buf), u = new Uint32Array(buf), i = new Int32Array(buf);
    expect([f[0], f[1], f[2], f[3]]).toEqual([1, 2, 3, 0.5]);
    expect(u[11]).toBe(7);
    expect(i[15]).toBe(-1);
    expect(f[19]).toBe(-0.5);
    expect(u[35]).toBe(0x81);
    expect([u[40], u[41], i[42]]).toEqual([40, 3, 2]);
    expect([f[52], f[53], u[54], u[55]]).toEqual([640, 320, 99, 2]);
    expect([f[56], f[60 + 1]]).toEqual([1, 1]);
  });

  it('exposes CSS colours for the palette', () => {
    expect(primitiveColorCss(0)).toMatch(/^rgb\(\d+, \d+, \d+\)$/);
    expect(primitiveColorCss(PRIMITIVE_PALETTE.length)).toBe(primitiveColorCss(0));
  });
});
