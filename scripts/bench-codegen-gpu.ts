/**
 * Interpreter vs compiled SDF shader (src/rpn/codegen.ts) on the GPU, Node + Dawn:
 *
 *   npx vite-node scripts/bench-codegen-gpu.ts [-- --n 8,24,64,128,200,300 --res 512 --reps 20 --out out/bench-codegen.json]
 *
 * Both sides run the same compute sphere tracer (one ray per pixel, up to 160
 * steps) calling sdf_d(): the frozen raymarch.wgsl interpreter
 * (tests/gpu/interp-ref.wgsl, RPN program in a storage buffer) or the
 * compiled map() of the 3D view (viewCodegen: grow / prefix hooks, culling)
 * in 'inline' and 'buffer' parameter modes. Reports GPU time per frame (wall
 * time of `reps` queued dispatches / reps), pipeline-creation time and the
 * fraction of pixels where both sides agree on hit / miss.
 */

import * as fs from 'node:fs';
import * as path from 'node:path';
import { fileURLToPath } from 'node:url';
import { encodeRPN, type SdfNode } from '../src/rpn';
import { INSTRUCTION_FLOATS } from '../src/rpn/opcodes';
import { COMPILED_UNIFORM_BYTES, assembleCompiledShader, viewCodegen } from '../src/viz/compiled-raymarch';
import { syntheticChain } from '../tests/synthetic-programs';

const arg = (name: string, def: string) => {
  const i = process.argv.indexOf(`--${name}`);
  return i >= 0 ? process.argv[i + 1] : def;
};
const ns = arg('n', '8,24,64,128,200,300').split(',').map(Number);
const RES = Number(arg('res', '512'));
const REPS = Number(arg('reps', '20'));
const OUT = arg('out', '');

const { create, globals } = await import('webgpu');
Object.assign(globalThis, globals);
const gpu = create([]);
const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
if (!adapter) throw new Error('no WebGPU adapter');
const device = await adapter.requestDevice({ requiredLimits: { maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize } });
const info = (adapter as unknown as { info?: { vendor?: string; architecture?: string; device?: string } }).info;
const adapterName = info ? `${info.vendor} / ${info.architecture} / ${info.device}` : 'unknown';
console.log(`[bench-codegen] adapter ${adapterName}, ${RES}x${RES}, ${REPS} reps`);

const KERNEL = /* wgsl */ `
struct BenchCam { eye: vec3f, fov: f32, right: vec3f, w: f32, up: vec3f, h: f32, fwd: vec3f, tmax: f32 }
@group(0) @binding(7) var<uniform> bc: BenchCam;
@group(0) @binding(6) var<storage, read_write> bench_out: array<vec2f>;
@compute @workgroup_size(8, 8)
fn bench(@builtin(global_invocation_id) gid: vec3u) {
    let W = u32(bc.w);
    let H = u32(bc.h);
    if (gid.x >= W || gid.y >= H) { return; }
    let ndc = (vec2f(gid.xy) + 0.5) / vec2f(bc.w, bc.h) * 2.0 - 1.0;
    let rd = normalize(bc.fwd + bc.fov * (ndc.x * (bc.w / bc.h) * bc.right - ndc.y * bc.up));
    var t = 0.0;
    var steps = 0u;
    var hit = 0.0;
    for (var i = 0u; i < 160u; i++) {
        let d = sdf_d(bc.eye + rd * t);
        steps++;
        if (d < 1e-3 * max(t, 1.0)) { hit = 1.0; break; }
        t += d;
        if (t > bc.tmax) { break; }
    }
    bench_out[gid.y * W + gid.x] = vec2f(select(-1.0, t, hit > 0.0), f32(steps));
}
`;

const INTERP = fs.readFileSync(fileURLToPath(new URL('../tests/gpu/interp-ref.wgsl', import.meta.url)), 'utf-8');

const mk = (data: ArrayBufferView, usage: GPUBufferUsageFlags) => {
  const bytes = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
  const b = device.createBuffer({ size: Math.max(16, Math.ceil(bytes.byteLength / 4) * 4), usage, mappedAtCreation: true });
  new Uint8Array(b.getMappedRange()).set(bytes);
  b.unmap();
  return b;
};

interface RunResult { frameMs: number; pipelineMs: number; out: Float32Array; meanSteps: number }

async function run(code: string, uniforms: ArrayBuffer, storage: { binding: number; data: Float32Array } | null, spread: number): Promise<RunResult> {
  const t0 = performance.now();
  const module = device.createShaderModule({ code });
  const errs = (await module.getCompilationInfo()).messages.filter((m) => m.type === 'error');
  if (errs.length) throw new Error(errs.map((e) => `${e.lineNum}: ${e.message}`).join('\n'));
  const pipeline = await device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'bench' } });
  const pipelineMs = performance.now() - t0;
  const R = 3.2 * spread;
  const cam = new Float32Array([0.35 * R, 0.25 * R, R, Math.tan((20 * Math.PI) / 180), 1, 0, 0, RES, 0, 1, 0, RES, 0, 0, -1, 3 * R]);
  // look at the origin from cam.eye: build an orthonormal basis
  const eye = [cam[0], cam[1], cam[2]], len = Math.hypot(eye[0], eye[1], eye[2]);
  const fwd = eye.map((v) => -v / len);
  const right = [-fwd[2], 0, fwd[0]].map((v, _, a) => v / Math.hypot(a[0], a[1], a[2]));
  const up = [right[1] * fwd[2] - right[2] * fwd[1], right[2] * fwd[0] - right[0] * fwd[2], right[0] * fwd[1] - right[1] * fwd[0]];
  cam.set(right, 4); cam.set(up, 8); cam.set(fwd, 12);
  const ub = mk(new Uint8Array(uniforms), GPUBufferUsage.UNIFORM);
  const cb = mk(cam, GPUBufferUsage.UNIFORM);
  const ob = device.createBuffer({ size: RES * RES * 8, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const rb = device.createBuffer({ size: RES * RES * 8, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const sb = storage ? mk(storage.data, GPUBufferUsage.STORAGE) : null;
  const entries: GPUBindGroupEntry[] = [
    { binding: 0, resource: { buffer: ub } }, { binding: 6, resource: { buffer: ob } }, { binding: 7, resource: { buffer: cb } },
  ];
  if (storage && sb) entries.push({ binding: storage.binding, resource: { buffer: sb } });
  device.pushErrorScope('validation');
  const bg = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries });
  const bgErr = await device.popErrorScope();
  if (bgErr) throw new Error(`bind group: ${bgErr.message}`);
  const dispatch = (k: number) => {
    const enc = device.createCommandEncoder();
    for (let j = 0; j < k; j++) {
      const pass = enc.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bg);
      pass.dispatchWorkgroups(Math.ceil(RES / 8), Math.ceil(RES / 8));
      pass.end();
    }
    device.queue.submit([enc.finish()]);
    return device.queue.onSubmittedWorkDone();
  };
  device.pushErrorScope('validation');
  await dispatch(2); // warm-up
  const dErr = await device.popErrorScope();
  if (dErr) throw new Error(`dispatch: ${dErr.message}`);
  const t1 = performance.now();
  await dispatch(REPS);
  const frameMs = (performance.now() - t1) / REPS;
  const enc = device.createCommandEncoder();
  enc.copyBufferToBuffer(ob, 0, rb, 0, RES * RES * 8);
  device.queue.submit([enc.finish()]);
  await rb.mapAsync(GPUMapMode.READ);
  const out = new Float32Array(rb.getMappedRange().slice(0));
  rb.unmap();
  for (const b of [ub, cb, ob, rb, sb]) b?.destroy();
  let steps = 0;
  for (let i = 1; i < out.length; i += 2) steps += out[i];
  return { frameMs, pipelineMs, out, meanSteps: steps / (RES * RES) };
}

function baseUniforms(): ArrayBuffer {
  const uni = new ArrayBuffer(COMPILED_UNIFORM_BYTES);
  new Int32Array(uni)[15] = -1; // highlight
  new Int32Array(uni)[42] = -1; // grow_prim
  new Float32Array(uni)[43] = 1; // grow_amount
  return uni;
}

const agree = (a: Float32Array, b: Float32Array) => {
  let same = 0;
  for (let i = 0; i < a.length; i += 2) if ((a[i] >= 0) === (b[i] >= 0)) same++;
  return same / (a.length / 2);
};

const rows: Record<string, unknown>[] = [];
for (const n of ns) {
  const spread = 0.8; // synthetic fit-like chains live in roughly [-1, 1]^3
  const tree: SdfNode = syntheticChain(n, { seed: 1000 + n });
  const enc = encodeRPN(tree);
  const row: Record<string, unknown> = { prims: n, instructions: enc.count };

  const iu = baseUniforms();
  new Uint32Array(iu)[11] = enc.count;
  const interp = await run(INTERP + KERNEL, iu, { binding: 1, data: enc.data.slice(0, enc.count * INSTRUCTION_FLOATS) }, spread);
  row.interpMs = +interp.frameMs.toFixed(2);
  row.interpSteps = +interp.meanSteps.toFixed(1);

  for (const mode of ['inline', 'buffer'] as const) {
    const t0 = performance.now();
    const c = viewCodegen(tree, { mode });
    const codegenMs = performance.now() - t0;
    const cu = baseUniforms();
    new Uint32Array(cu)[11] = 0xffffffff; // visible_count: all
    // an unused probe binding keeps assembleCompiledShader's layout; only bench bindings are live
    // inline map() reads no parameters (the table buffer only feeds map_owner / map_prim), so the
    // auto layout has no binding 1 then
    const res = await run(assembleCompiledShader(c) + KERNEL, cu, mode === 'buffer' ? { binding: 1, data: c.params! } : null, spread);
    row[`${mode}Ms`] = +res.frameMs.toFixed(2);
    row[`${mode}Speedup`] = +(interp.frameMs / res.frameMs).toFixed(2);
    row[`${mode}PipelineMs`] = +res.pipelineMs.toFixed(0);
    row[`${mode}CodegenMs`] = +codegenMs.toFixed(1);
    row[`${mode}HitAgree`] = +agree(interp.out, res.out).toFixed(4);
  }
  row.interpPipelineMs = +interp.pipelineMs.toFixed(0);
  rows.push(row);
  console.log(JSON.stringify(row));
}
console.table(rows);
if (OUT) {
  fs.mkdirSync(path.dirname(OUT), { recursive: true });
  fs.writeFileSync(OUT, JSON.stringify({ adapter: adapterName, res: RES, reps: REPS, rows }, null, 2));
}
device.destroy();
