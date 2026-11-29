import { describe, expect, it } from 'vitest';
import { compileProgram } from '../src/fit/program';
import { parameterize, rawToNatural } from '../src/fit/params';
import { stepScaleFor } from '../src/fit/optimize';
import { Op } from '../src/rpn/opcodes';
import * as T from '../src/rpn/tree';
import {
  FLT_BIG, INSTRUCTION_WORDS, JOB, JOB_WORDS, JSTATE_WORDS, PSTATE_WORDS, U32_MAX,
  packInstructions, packJob, packJobState, packParamInfo, packParamState, packSamples,
  paddedBytesPerRow, samplesPerThread, sizeClassFor, specializeAdamShader, specializeEvalShader,
  chainLayout, packChainProgram, CHAIN_LINK_PARAMS,
  unpackFieldReadback, unpackJobState, unpackParamInfo,
} from '../src/fit-gpu';
import evalSrc from '../src/shaders/fit-eval.wgsl?raw';
import adamSrc from '../src/shaders/fit-adam.wgsl?raw';
import adamLargeSrc from '../src/shaders/fit-adam-large.wgsl?raw';

const tree = T.smoothUnion(
  T.translate(T.rotate(T.box(0.3, 0.2, 0.1), 0.1, 0.2, 0.3, 0.9), 0.1, 0.2, 0.3),
  T.intersect(T.scale(T.sphere(0.4), 1.5), T.plane(0, 1, 0, 0.2)),
  0.2
);

describe('fit-gpu packing', () => {
  it('packs instructions as 8 u32 words with unused indices zeroed', () => {
    const prog = compileProgram(parameterize(tree).param);
    const w = packInstructions(prog);
    expect(w.length).toBe(prog.code.length * INSTRUCTION_WORDS);
    prog.code.forEach((I, k) => {
      const o = k * INSTRUCTION_WORDS;
      expect(w[o]).toBe(I.op);
      expect(w[o + 1]).toBe(Math.max(0, I.p));
      expect(w[o + 4]).toBe(Math.max(0, I.out));
      expect(w[o + 7]).toBe(I.scopeOp);
    });
    const pop = prog.code.findIndex((I) => I.op === Op.POP_XFORM && I.scopeOp === Op.SCALE);
    expect(w[pop * INSTRUCTION_WORDS + 7]).toBe(Op.SCALE);
  });

  it('encodes kind / group / mask per parameter', () => {
    const { param } = parameterize(tree);
    const mask = Array.from({ length: param.size }, (_, i) => i !== 3);
    const info = packParamInfo(param, mask);
    for (const s of param.specs) {
      for (let j = 0; j < s.size; j++) {
        const d = unpackParamInfo(info[s.index + j]);
        expect(d.kind).toBe({ free: 0, log: 1, quat: 2, normal: 3 }[s.kind]);
        expect(d.size).toBe(s.size);
        expect(d.offset).toBe(j);
        expect(d.mask).toBe(s.index + j !== 3);
      }
    }
    expect(param.specs.some((s) => s.kind === 'quat') && param.specs.some((s) => s.kind === 'normal')).toBe(true);
  });

  it('initial parameter state holds raw, natural values and step scales', () => {
    const { param, raw } = parameterize(tree);
    const step = stepScaleFor(param, 2.5);
    const ps = packParamState(param, raw, step);
    const nat = rawToNatural(param, raw);
    for (let i = 0; i < param.size; i++) {
      expect(ps[i * PSTATE_WORDS]).toBeCloseTo(raw[i], 6);
      expect(ps[i * PSTATE_WORDS + 1]).toBeCloseTo(nat[i], 6);
      expect(ps[i * PSTATE_WORDS + 2]).toBe(0);
      expect(ps[i * PSTATE_WORDS + 4]).toBeCloseTo(raw[i], 6);
      expect(ps[i * PSTATE_WORDS + 5]).toBe(step[i]);
    }
  });

  it('job struct layout and defaults', () => {
    const buf = new ArrayBuffer(2 * JOB_WORDS * 4);
    const layout = {
      codeOff: 3, codeLen: 7, paramOff: 11, paramCount: 9, root: 5, slotCount: 6, frameCount: 2, partialOff: 40,
      wgCount: 4, spt: 2, sampleOff: 100, sampleCount: 500, outOff: 600, histOff: 50, invW: 0.25,
    };
    packJob(layout, { iterations: 80, lr: 0.02, lrFinalFraction: 0.05, beta1: 0.9, beta2: 0.999, eps: 1e-12, patience: Infinity, tolerance: 1e-4 }, buf, JOB_WORDS * 4);
    const u = new Uint32Array(buf, JOB_WORDS * 4), f = new Float32Array(buf, JOB_WORDS * 4);
    expect(u[JOB.sampleCount]).toBe(500);
    expect(u[JOB.iters]).toBe(80);
    expect(u[JOB.patience]).toBe(U32_MAX);
    expect(f[JOB.clampV]).toBeCloseTo(FLT_BIG, -32);
    expect(f[JOB.neg]).toBe(1);
    expect(f[JOB.signMis]).toBe(1);
    expect(f[JOB.lrEnd]).toBeCloseTo(0.001, 8);
    expect(f[JOB.invW]).toBe(0.25);
    expect(new Uint32Array(buf, 0, JOB_WORDS).every((x) => x === 0)).toBe(true);
    packJob(layout, { iterations: 1, lr: 1, lrFinalFraction: 1, beta1: 0, beta2: 0, eps: 0, patience: 15.7, tolerance: 0, asymmetry: { clamp: 0.3, negative: 2 } }, buf);
    const u0 = new Uint32Array(buf, 0, JOB_WORDS), f0 = new Float32Array(buf, 0, JOB_WORDS);
    expect(u0[JOB.patience]).toBe(15);
    expect(f0[JOB.clampV]).toBeCloseTo(0.3, 6);
    expect(f0[JOB.neg]).toBe(2);
  });

  it('job state round trip', () => {
    const buf = new ArrayBuffer(2 * JSTATE_WORDS * 4);
    packJobState(buf, JSTATE_WORDS * 4);
    const s = unpackJobState(buf, 1);
    expect(s).toMatchObject({ it: 0, done: false, iterations: 0 });
    expect(s.best).toBeCloseTo(FLT_BIG, -32);
  });

  it('sample packing and inverse weight sum', () => {
    const s = { x: Float64Array.of(1, 2), y: Float64Array.of(3, 4), z: Float64Array.of(5, 6), ref: Float64Array.of(-0.5, 0.5), weight: Float64Array.of(1, 3) };
    const p = packSamples(s);
    expect(Array.from(p.posRef)).toEqual([1, 3, 5, -0.5, 2, 4, 6, 0.5]);
    expect(p.invW).toBe(0.25);
    expect(packSamples({ ...s, weight: Float64Array.of(0, 0) }).invW).toBe(0);
  });

  it('size classes and shader specialisation', () => {
    const progs = [tree, T.sphere(1)].map((t) => compileProgram(parameterize(t).param));
    const c = sizeClassFor(progs);
    expect(c.slots).toBeGreaterThanOrEqual(progs[0].slotCount);
    expect(c.frames).toBeGreaterThanOrEqual(progs[0].frameCount);
    expect(c.params).toBeGreaterThanOrEqual(progs[0].param.size);
    expect(Math.log2(c.params) % 1).toBe(0);
    const e = specializeEvalShader(evalSrc, { slots: 128, frames: 64, params: 256, links: 64, adamParams: 256 });
    expect(e).toContain('const MAX_SLOTS: u32 = 128u;');
    expect(e).toContain('const MAX_FRAMES: u32 = 64u;');
    expect(e).toContain('const MAX_P: u32 = 256u;');
    expect(e).toContain('const MAX_LINKS: u32 = 64u;');
    expect(specializeAdamShader(adamSrc, c)).toContain(`const MAX_JP: u32 = ${c.adamParams}u;`);
    expect(c.adamParams).toBeGreaterThanOrEqual(progs[0].param.size);
    // the large-job Adam variant has no size-dependent arrays
    expect(adamLargeSrc).not.toContain('MAX_JP');
  });

  it('chain layout: links, parameter blocks, smooth k and the size class', () => {
    const links = [T.translate(T.sphere(0.3), 0.1, 0, 0), T.translate(T.rotate(T.box(0.2, 0.3, 0.1), 0, 0, 0, 1), -0.2, 0, 0),
      T.translate(T.rotate(T.cylinder(0.1, 0.4), 0.3, 0, 0, 1), 0, 0.2, 0), T.translate(T.torus(0.3, 0.05), 0, 0, 0.3)];
    const chain = T.smoothSubtract(T.union(T.smoothUnion(links[0], links[1], 0.05), links[2]), links[3], 0.02);
    const { param, raw } = parameterize(chain);
    const ch = chainLayout(param)!;
    expect(ch.links.map((l) => l.op)).toEqual([0, Op.SMOOTH_UNION, Op.UNION, Op.SMOOTH_SUBTRACT]);
    // pre-order: k of the root op (smoothSubtract), then k of the inner smoothUnion, then links 0..3
    expect(ch.links[3].kIndex).toBe(0);
    expect(ch.links[1].kIndex).toBe(1);
    expect(ch.links[2].kIndex).toBe(-1);
    expect(raw[0]).toBeCloseTo(Math.log(0.02));
    expect(raw[1]).toBeCloseTo(Math.log(0.05));
    let at = 2;
    ch.links.forEach((l, j) => {
      expect(l.pStart).toBe(at);
      const own = parameterize(links[j]);
      expect(l.pCount).toBe(own.param.size);
      expect(Array.from(raw.subarray(at, at + l.pCount))).toEqual(Array.from(own.raw));
      at += l.pCount;
    });
    expect(at).toBe(param.size);
    const prog = compileProgram(param);
    const c = sizeClassFor([prog], [ch]);
    expect(c.slots).toBeLessThan(prog.slotCount);
    expect(c.params).toBe(CHAIN_LINK_PARAMS);
    expect(c.links).toBe(32);
    const words = packChainProgram(ch, 10);
    expect(words[0]).toBe(10 + 4); // link 0's code starts after the 4 table entries
    expect(words[INSTRUCTION_WORDS * 1 + 6]).toBe(1); // link 1's k index
    expect(words[INSTRUCTION_WORDS * 2 + 6]).toBe(0xffffffff);
    // not a chain: a binary op in a right child
    expect(chainLayout(parameterize(T.union(links[0], T.union(links[1], links[2]))).param)).toBeNull();
  });

  it('shader structs match the packed word counts', () => {
    for (const src of [evalSrc, adamSrc, adamLargeSrc]) {
      const job = /struct Job \{([^}]*)\}/.exec(src)![1];
      expect(job.split(',').filter((m) => m.includes(':')).length).toBe(JOB_WORDS);
      for (const [k, i] of Object.entries(JOB)) expect(job.split(',').map((m) => m.split(':')[0].trim())[i]).toBe(k);
    }
  });

  it('samples per thread targets the thread budget', () => {
    expect(samplesPerThread(8000, 1)).toBe(1);
    expect(samplesPerThread(8000, 32)).toBe(4);
    expect(samplesPerThread(1e7, 64)).toBe(64);
  });

  it('unpacks padded texture readbacks', () => {
    const r = 3;
    const bpr1 = paddedBytesPerRow(r, 4), bpr4 = paddedBytesPerRow(r, 16);
    expect(bpr1).toBe(256);
    const raw1 = new Float32Array((bpr1 / 4) * r * r), raw4 = new Float32Array((bpr4 / 4) * r * r);
    for (let z = 0; z < r; z++) for (let y = 0; y < r; y++) for (let x = 0; x < r; x++) {
      const i = (z * r + y) * r + x;
      raw1[(z * r + y) * (bpr1 / 4) + x] = i;
      raw4.set([i, -i, 2 * i, 10 + i], (z * r + y) * (bpr4 / 4) + x * 4);
    }
    const a = unpackFieldReadback(raw1.buffer, r, 1, bpr1);
    expect(Array.from(a.data)).toEqual(Array.from({ length: 27 }, (_, i) => i));
    const b = unpackFieldReadback(raw4.buffer, r, 4, bpr4);
    expect(b.data[5]).toBe(15);
    expect(Array.from(b.normals!.subarray(15, 18))).toEqual([5, -5, 10]);
  });
});
