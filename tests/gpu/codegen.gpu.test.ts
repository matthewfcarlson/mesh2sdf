/**
 * Compiled shaders (src/rpn/codegen.ts via CompiledRaymarchView's probe) vs
 * the RPN interpreters (sdf-eval.wgsl via SdfEvaluator, raymarch.wgsl sdf()
 * via its probe) on random programs at random points, in inline and buffer
 * parameter modes; plus shader-compile validation / timing for long programs.
 */

import * as fs from 'node:fs';
import * as path from 'node:path';
import { afterAll, describe, expect, it } from 'vitest';
import { SdfEvaluator, encodeRPN, prefixTree, type SdfNode } from '../../src/rpn';
import { compileToWGSL, packParams, type ParamMode } from '../../src/rpn/codegen';
import { INSTRUCTION_FLOATS, LAST_LEAF_OP } from '../../src/rpn/opcodes';
import { COMPILED_UNIFORM_BYTES, probeCompiledSdf, viewCodegen, assembleCompiledShader } from '../../src/viz/compiled-raymarch';
import { exportFraming, exportShader } from '../../src/rpn/export-shader';
import { randomChain, randomPoints, randomTree, rng } from '../codegen-cases';
import { getNodeGPU, nodeGpuSkipReason, withValidation } from './node-gpu';

const gpu = await getNodeGPU();
if (!gpu) console.warn(`[gpu tests] skipping codegen parity: ${nodeGpuSkipReason}`);
afterAll(() => gpu?.device.destroy());

// Frozen copy of the raymarch.wgsl interpreter (owner semantics oracle; the live file is being
// reworked for grid culling). An extra probe entry adds owner2 / blend to its output.
const RAYMARCH_SRC = fs.readFileSync(path.resolve(__dirname, 'interp-ref.wgsl'), 'utf-8');
const INTERP_SRC = RAYMARCH_SRC + `
@group(0) @binding(5) var<storage, read_write> probe_out2: array<vec4f>;
@compute @workgroup_size(64)
fn probe_all(@builtin(global_invocation_id) gid: vec3u) {
    if (gid.x >= arrayLength(&probe_in)) { return; }
    let s = sdf(probe_in[gid.x].xyz);
    var owner = -1.0;
    if (s.owner != NO_OWNER) { owner = f32(s.owner); }
    probe_out[gid.x] = vec4f(s.d, owner, s.hd, sdf_d(probe_in[gid.x].xyz));
    probe_out2[gid.x] = vec4f(f32(s.owner2), s.blend, 0.0, 0.0);
}
`;

let interpPipeline: GPUComputePipeline | null = null;
/** Interpreter outputs: main = [d, owner, hd, sdf_d], extra = [owner2, blend]. */
async function probeInterpreter(device: GPUDevice, tree: SdfNode, points: Float32Array, o: { highlight?: number; growPrimitive?: number; growAmount?: number } = {}) {
  interpPipeline ??= device.createComputePipeline({
    layout: 'auto', compute: { module: device.createShaderModule({ code: INTERP_SRC }), entryPoint: 'probe_all' },
  });
  const enc0 = encodeRPN(tree);
  const prog = enc0.data.slice(0, enc0.count * INSTRUCTION_FLOATS);
  const n = points.length / 3;
  const uni = new ArrayBuffer(COMPILED_UNIFORM_BYTES);
  new Uint32Array(uni)[11] = enc0.count;
  new Int32Array(uni)[15] = o.highlight ?? -1;
  new Int32Array(uni)[42] = o.growPrimitive ?? -1;
  new Float32Array(uni)[43] = o.growAmount ?? 1;
  const pts = new Float32Array(n * 4);
  for (let k = 0; k < n; k++) pts.set(points.subarray(3 * k, 3 * k + 3), 4 * k);
  const mk = (data: ArrayBufferView | ArrayBuffer, usage: GPUBufferUsageFlags) => {
    const bytes = data instanceof ArrayBuffer ? new Uint8Array(data) : new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
    const b = device.createBuffer({ size: Math.max(16, bytes.byteLength), usage, mappedAtCreation: true });
    new Uint8Array(b.getMappedRange()).set(bytes);
    b.unmap();
    return b;
  };
  const ub = mk(uni, GPUBufferUsage.UNIFORM), pb = mk(prog, GPUBufferUsage.STORAGE), ib = mk(pts, GPUBufferUsage.STORAGE);
  const ob = device.createBuffer({ size: n * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const ob2 = device.createBuffer({ size: n * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const rb = device.createBuffer({ size: n * 32, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const bg = device.createBindGroup({
    layout: interpPipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: ub } }, { binding: 1, resource: { buffer: pb } },
      { binding: 3, resource: { buffer: ib } }, { binding: 4, resource: { buffer: ob } }, { binding: 5, resource: { buffer: ob2 } },
    ],
  });
  const enc = device.createCommandEncoder();
  const pass = enc.beginComputePass();
  pass.setPipeline(interpPipeline);
  pass.setBindGroup(0, bg);
  pass.dispatchWorkgroups(Math.ceil(n / 64));
  pass.end();
  enc.copyBufferToBuffer(ob, 0, rb, 0, n * 16);
  enc.copyBufferToBuffer(ob2, 0, rb, n * 16, n * 16);
  device.queue.submit([enc.finish()]);
  await rb.mapAsync(GPUMapMode.READ);
  const all = new Float32Array(rb.getMappedRange().slice(0));
  rb.unmap();
  for (const b of [ub, pb, ib, ob, ob2, rb]) b.destroy();
  return { main: all.slice(0, n * 4), extra: all.slice(n * 4) };
}

interface Parity { dMax: number; dMapMax: number; hdMax: number; ownerMismatch: number; owner2Mismatch: number; wMax: number; n: number }

async function parity(tree: SdfNode, points: Float32Array, mode: ParamMode, o: { highlight?: number; growPrimitive?: number; growAmount?: number } = {}): Promise<Parity> {
  const { device } = gpu!;
  const compiled = viewCodegen(tree, { mode });
  const got = await withValidation(device, () => probeCompiledSdf(device, compiled, points, o));
  const ref = await withValidation(device, () => probeInterpreter(device, tree, points, o));
  const n = points.length / 3;
  const r: Parity = { dMax: 0, dMapMax: 0, hdMax: 0, ownerMismatch: 0, owner2Mismatch: 0, wMax: 0, n };
  for (let i = 0; i < n; i++) {
    const tol = Math.max(1, Math.abs(ref.main[4 * i])); // relative for big |d|
    r.dMax = Math.max(r.dMax, Math.abs(got.main[4 * i] - ref.main[4 * i]) / tol);
    r.dMapMax = Math.max(r.dMapMax, Math.abs(got.main[4 * i + 3] - ref.main[4 * i + 3]) / tol);
    if (ref.main[4 * i + 2] < 1e8) r.hdMax = Math.max(r.hdMax, Math.abs(got.main[4 * i + 2] - ref.main[4 * i + 2]) / Math.max(1, Math.abs(ref.main[4 * i + 2])));
    else if (got.main[4 * i + 2] < 1e8) r.hdMax = Infinity;
    if (got.main[4 * i + 1] !== ref.main[4 * i + 1]) r.ownerMismatch++;
    if (got.extra[4 * i] !== ref.extra[4 * i]) r.owner2Mismatch++;
    r.wMax = Math.max(r.wMax, Math.abs(got.extra[4 * i + 1] - ref.extra[4 * i + 1]));
  }
  return r;
}

const expectParity = (r: Parity) => {
  expect(r.dMax).toBeLessThan(2e-5);
  expect(r.dMapMax).toBeLessThan(2e-5);
  expect(r.hdMax).toBeLessThan(2e-5);
  // owners may differ where two operands tie in f32 (different but equivalent arithmetic)
  expect(r.ownerMismatch).toBeLessThanOrEqual(Math.ceil(r.n * 2e-3));
  expect(r.owner2Mismatch).toBeLessThanOrEqual(Math.ceil(r.n * 4e-3));
};

describe.skipIf(!gpu)('compiled shader vs interpreter (random programs)', () => {
  const N = 4096;
  for (const mode of ['inline', 'buffer'] as const) {
    it(`random trees: all opcodes, nested transforms, smooth ops (${mode})`, async () => {
      const r = rng(mode === 'inline' ? 11 : 12);
      const worst: Parity = { dMax: 0, dMapMax: 0, hdMax: 0, ownerMismatch: 0, owner2Mismatch: 0, wMax: 0, n: 0 };
      for (let k = 0; k < 24; k++) {
        const tree = randomTree(r, 4);
        const pts = randomPoints(r, N, 1.2);
        const leaves = encodeRPN(tree).data.filter((_, i) => i % INSTRUCTION_FLOATS === 0).filter((op) => op >= 1 && op <= 5).length;
        const res = await parity(tree, pts, mode, { highlight: Math.floor(r() * leaves), growPrimitive: Math.floor(r() * leaves), growAmount: 0.3 + 0.7 * r() });
        expectParity(res);
        for (const key of ['dMax', 'dMapMax', 'hdMax', 'wMax'] as const) worst[key] = Math.max(worst[key], res[key]);
        worst.ownerMismatch += res.ownerMismatch; worst.owner2Mismatch += res.owner2Mismatch; worst.n += res.n;
      }
      console.log(`[codegen parity] random trees ${mode}:`, JSON.stringify(worst));
    });

    it.each([8, 24, 128, 300])(`left-deep chain of %i primitives (${mode})`, async (n) => {
      const r = rng(1000 + n + (mode === 'buffer' ? 7 : 0));
      const tree = randomChain(r, n, n > 100 ? 1.6 : 1);
      const pts = randomPoints(r, N, n > 100 ? 1.9 : 1.3);
      const res = await parity(tree, pts, mode, { highlight: n - 1, growPrimitive: Math.floor(n / 2), growAmount: 0.5 });
      console.log(`[codegen parity] chain ${n} ${mode}:`, JSON.stringify(res));
      expectParity(res);
    });
  }

  it('roundBox / capsule / ellipsoid trees and chains (inline + buffer)', async () => {
    const r = rng(77);
    for (const mode of ['inline', 'buffer'] as const) {
      for (let k = 0; k < 8; k++) {
        const tree = k % 2 ? randomTree(r, 4, true) : randomChain(r, 8 + Math.floor(r() * 56), 1, true);
        const pts = randomPoints(r, N, 1.3);
        const leaves = encodeRPN(tree).data.filter((_, i) => i % INSTRUCTION_FLOATS === 0).filter((op) => op >= 1 && op <= LAST_LEAF_OP).length;
        const res = await parity(tree, pts, mode, { highlight: Math.floor(r() * leaves), growPrimitive: Math.floor(r() * leaves), growAmount: 0.3 + 0.7 * r() });
        expectParity(res);
      }
    }
  });

  it('roundCone / roundCylinder trees and chains (inline + buffer)', async () => {
    const r = rng(78);
    for (const mode of ['inline', 'buffer'] as const) {
      for (let k = 0; k < 8; k++) {
        const tree = k % 2 ? randomTree(r, 4, true, true) : randomChain(r, 8 + Math.floor(r() * 56), 1, true, true);
        const pts = randomPoints(r, N, 1.3);
        const leaves = encodeRPN(tree).data.filter((_, i) => i % INSTRUCTION_FLOATS === 0).filter((op) => op >= 1 && op <= LAST_LEAF_OP).length;
        const res = await parity(tree, pts, mode, { highlight: Math.floor(r() * leaves), growPrimitive: Math.floor(r() * leaves), growAmount: 0.3 + 0.7 * r() });
        expectParity(res);
      }
    }
  });

  it('map() matches sdf-eval.wgsl (SdfEvaluator) on a grid', async () => {
    const { device } = gpu!;
    const r = rng(3);
    const bounds = { min: { x: -1.3, y: -1.3, z: -1.3 }, max: { x: 1.3, y: 1.3, z: 1.3 } };
    const res = 20, vs = 2.6 / res;
    const pts = new Float32Array(res ** 3 * 3);
    for (let z = 0, i = 0; z < res; z++) for (let y = 0; y < res; y++) for (let x = 0; x < res; x++, i++) {
      pts[3 * i] = -1.3 + (x + 0.5) * vs; pts[3 * i + 1] = -1.3 + (y + 0.5) * vs; pts[3 * i + 2] = -1.3 + (z + 0.5) * vs;
    }
    for (const tree of [randomTree(r, 4), randomTree(r, 5), randomChain(r, 24), randomChain(r, 128, 1.3)]) {
      const grid = await new SdfEvaluator(device).evaluate(encodeRPN(tree), bounds, res);
      for (const mode of ['inline', 'buffer'] as const) {
        const got = await probeCompiledSdf(device, viewCodegen(tree, { mode }), pts);
        let max = 0;
        for (let i = 0; i < grid.length; i++) max = Math.max(max, Math.abs(grid[i] - got.main[4 * i + 3]) / Math.max(1, Math.abs(grid[i])));
        expect(max).toBeLessThan(2e-5);
      }
    }
  });

  it('buffer mode: edited parameters via packParams match a fresh compile', async () => {
    const { device } = gpu!;
    const r = rng(77);
    const a = randomChain(r, 24), b0 = JSON.parse(JSON.stringify(a)) as SdfNode;
    // perturb every number of the copy (same structure)
    const jitter = (n: Record<string, unknown>): void => {
      for (const [k, v] of Object.entries(n)) {
        if (typeof v === 'number' && k !== 'type') n[k] = v * (1 + 0.2 * (r() - 0.5));
        else if (Array.isArray(v) && typeof v[0] === 'number') n[k] = v.map((x: number) => x * (1 + 0.2 * (r() - 0.5)));
        else if (v && typeof v === 'object') jitter(v as Record<string, unknown>);
      }
    };
    jitter(b0 as unknown as Record<string, unknown>);
    const ca = viewCodegen(a, { mode: 'buffer' }), cb = viewCodegen(b0, { mode: 'buffer' });
    expect(cb.key).toBe(ca.key);
    const edited = { ...ca, params: packParams(b0, ca) };
    const pts = randomPoints(r, 2048, 1.3);
    const x = await probeCompiledSdf(device, edited, pts);
    const y = await probeCompiledSdf(device, cb, pts);
    expect(Array.from(x.main)).toEqual(Array.from(y.main));
  });

  it('prefix visibility reproduces prefixTree (no recompile)', async () => {
    const { device } = gpu!;
    const r = rng(5);
    const tree = randomChain(r, 24);
    const compiled = viewCodegen(tree, { mode: 'buffer' });
    const pts = randomPoints(r, 2048, 1.3);
    for (const k of [1, 5, 13, 24]) {
      const got = await probeCompiledSdf(device, compiled, pts, { visible: k });
      const ref = await probeInterpreter(device, prefixTree(tree, k), pts);
      let dMax = 0, own = 0;
      for (let i = 0; i < pts.length / 3; i++) {
        dMax = Math.max(dMax, Math.abs(got.main[4 * i] - ref.main[4 * i]) / Math.max(1, Math.abs(ref.main[4 * i])));
        if (got.main[4 * i + 1] !== ref.main[4 * i + 1]) own++;
      }
      expect(dMax).toBeLessThan(2e-5);
      expect(own).toBeLessThanOrEqual(5);
    }
  });
});

describe.skipIf(!gpu)('generated WGSL compiles (Dawn) and compile-time scaling', () => {
  it('createShaderModule reports no errors for 8..300 primitives; timing table', async () => {
    const { device } = gpu!;
    const rows: Record<string, string | number>[] = [];
    const timeCompile = async (code: string, entry: string) => {
      const t0 = performance.now();
      const module = device.createShaderModule({ code });
      const info = await module.getCompilationInfo();
      const errors = info.messages.filter((m) => m.type === 'error');
      if (errors.length) throw new Error(errors.map((e) => `${e.lineNum}: ${e.message}`).join('\n'));
      await device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: entry } });
      return performance.now() - t0;
    };
    // A nonce that survives into the generated MSL defeats the (persistent) Metal shader cache.
    const nonce = (src: string, line: string, repl: (x: string) => string) => {
      if (!src.includes(line)) throw new Error('nonce marker missing');
      return src.replace(line, repl(String(Math.random())));
    };
    const compiledNonce = (src: string) => nonce(src, 'vec4f(f32(s.owner2), s.blend, 0.0, 0.0)', (x) => `vec4f(f32(s.owner2), s.blend, ${x}, 0.0)`);
    // interpreter baseline (structure independent: one pipeline for any program)
    const interpMs = await timeCompile(nonce(RAYMARCH_SRC, 'sdf_d(probe_in[gid.x].xyz));', (x) => `sdf_d(probe_in[gid.x].xyz) + ${x} * 1e-30);`), 'probe');
    for (const n of [8, 24, 64, 128, 300]) {
      const tree = randomChain(rng(n), n, 1.6);
      const row: Record<string, string | number> = { prims: n, interpreterMs: +interpMs.toFixed(1) };
      for (const mode of ['inline', 'buffer'] as const) {
        const c = viewCodegen(tree, { mode });
        const t0 = performance.now();
        compileToWGSL(tree, { params: mode });
        row[`${mode}CodegenMs`] = +(performance.now() - t0).toFixed(2);
        row[`${mode}KB`] = +(assembleCompiledShader(c).length / 1024).toFixed(1);
        row[`${mode}CompileMs`] = +(await withValidation(device, () => timeCompile(compiledNonce(assembleCompiledShader(c)), 'probe'))).toFixed(1);
      }
      // unchunked variant (single function) for comparison
      const big = viewCodegen(tree, { mode: 'inline', chunkSize: 100000 });
      row.inlineUnchunkedMs = +(await timeCompile(compiledNonce(assembleCompiledShader(big)), 'probe')).toFixed(1);
      rows.push(row);
    }
    console.log('[codegen compile, Dawn/Node, compute probe pipeline]');
    console.table(rows);
  });
});

describe.skipIf(!gpu)('exported standalone HTML page', () => {
  it('embedded WGSL compiles under Dawn and renders a non-empty image offscreen', async () => {
    const { device } = gpu!;
    const tree = randomChain(rng(21), 24);
    const html = exportShader(tree, { language: 'wgsl', target: 'standalone-html', bounds: { min: { x: -1.6, y: -1.6, z: -1.6 }, max: { x: 1.6, y: 1.6, z: 1.6 } } });
    const m = html.match(/const WGSL = (".*?");\n/s);
    expect(m).not.toBeNull();
    const wgsl = JSON.parse(m![1]) as string;
    const module = device.createShaderModule({ code: wgsl });
    const errors = (await module.getCompilationInfo()).messages.filter((x) => x.type === 'error');
    expect(errors.map((e) => e.message)).toEqual([]);
    const W = 64, H = 48;
    const pipeline = await device.createRenderPipelineAsync({
      layout: 'auto', vertex: { module, entryPoint: 'vs' }, fragment: { module, entryPoint: 'fs', targets: [{ format: 'rgba8unorm' }] },
    });
    // camera as the page's orbit script at its defaults: target = framing, looking down -z from +z
    const fr = exportFraming(compileToWGSL(tree).plan, { min: { x: -1.6, y: -1.6, z: -1.6 }, max: { x: 1.6, y: 1.6, z: 1.6 } });
    const u = new Float32Array(20);
    u.set([fr.target[0], fr.target[1], fr.target[2] + 4 * fr.radius], 0); u[3] = Math.tan((17.5 * Math.PI) / 180);
    u.set([1, 0, 0], 4); u[7] = W / H; u.set([0, 1, 0], 8); u[11] = H; u.set([0, 0, -1], 12); u.set([0.4, 0.8, 0.4], 16);
    const ubo = device.createBuffer({ size: 80, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(ubo, 0, u);
    const tex = device.createTexture({ size: [W, H], format: 'rgba8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
    const rb = device.createBuffer({ size: 256 * H, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = device.createCommandEncoder();
    const pass = enc.beginRenderPass({ colorAttachments: [{ view: tex.createView(), loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }] });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: ubo } }] }));
    pass.draw(3);
    pass.end();
    enc.copyTextureToBuffer({ texture: tex }, { buffer: rb, bytesPerRow: 256 }, [W, H]);
    device.queue.submit([enc.finish()]);
    await rb.mapAsync(GPUMapMode.READ);
    const px = new Uint8Array(rb.getMappedRange().slice(0));
    rb.unmap();
    // the model covers the centre: centre pixel is much brighter than the background corner
    const at = (x: number, y: number) => px[y * 256 + 4 * x] + px[y * 256 + 4 * x + 1] + px[y * 256 + 4 * x + 2];
    let lit = 0;
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) if (at(x, y) > at(0, 0) + 60) lit++;
    expect(lit).toBeGreaterThan(W * H * 0.05);
    for (const b of [ubo, rb]) b.destroy();
    tex.destroy();
  });
});
