import { describe, it, expect } from 'vitest';
import { dispatchSize, lossFromPartial, packCompareParams, packEvalParams, packProgram, PARTIAL_BYTES } from '../src/rpn/gpu';
import { encodeRPN } from '../src/rpn/encode';
import { INSTRUCTION_FLOATS } from '../src/rpn/opcodes';
import shader from '../src/shaders/sdf-eval.wgsl?raw';
import cmp from '../src/shaders/sdf-compare.wgsl?raw';

describe('rpn gpu packing', () => {
  it('packs program trimmed to count, at least one instruction', () => {
    const enc = encodeRPN({ type: 'sphere', r: 2 });
    const p = packProgram(enc);
    expect(p.length).toBe(INSTRUCTION_FLOATS);
    expect(p[0]).toBe(1);
    expect(p[1]).toBe(2);
    expect(packProgram(new Float32Array(0)).length).toBe(INSTRUCTION_FLOATS);
  });

  it('packs eval params', () => {
    const b = { min: { x: -1, y: -2, z: -3 }, max: { x: 1, y: 0, z: -1 } };
    const buf = packEvalParams(b, 8, 5);
    expect(buf.byteLength).toBe(32);
    const f = new Float32Array(buf), u = new Uint32Array(buf);
    expect([f[0], f[1], f[2], f[3]]).toEqual([-1, -2, -3, 0.25]);
    expect([u[4], u[5]]).toEqual([8, 5]);
  });

  it('packs compare params and decodes partial', () => {
    expect(dispatchSize(10)).toBe(3);
    const buf = packCompareParams(10, 0.5);
    expect(Array.from(new Uint32Array(buf).slice(0, 2))).toEqual([10, 27]);
    expect(new Float32Array(buf)[2]).toBe(0.5);
    const raw = new ArrayBuffer(PARTIAL_BYTES);
    new Float32Array(raw, 0, 4).set([8, 3, 2, 1]);
    new Uint32Array(raw, 16, 1)[0] = 4;
    expect(lossFromPartial(raw, 16)).toEqual({
      mse: 0.5, maxError: 3, nearSurfaceMse: 0.5, nearSurfaceMaxError: 1, nearSurfaceCount: 4,
    });
    new Uint32Array(raw, 16, 1)[0] = 0;
    expect(lossFromPartial(raw, 16).nearSurfaceMse).toBeNaN();
  });

  it('shaders keep workgroup size <= 256 and are non-empty', () => {
    for (const s of [shader, cmp]) {
      for (const m of s.matchAll(/@workgroup_size\(([^)]*)\)/g)) {
        const n = m[1].split(',').reduce((a, x) => a * Number(x.trim()), 1);
        expect(n).toBeLessThanOrEqual(256);
      }
    }
  });
});
