// Dawn/Metal probe: prints the adapter and runs a trivial compute dispatch (doubles 0..255). Exit 1 if no adapter or
// wrong result, so a host without a usable Metal adapter fails loudly (unlike the vitest suites, which skip).
import * as mod from 'webgpu';

Object.assign(globalThis, mod.globals);
const gpu = mod.create([]);
const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
if (!adapter) {
  console.log('NO ADAPTER (requestAdapter returned null)');
  process.exit(1);
}
const i = adapter.info ?? {};
console.log('adapter:', [i.vendor, i.architecture, i.device, i.description].filter(Boolean).join(' / '));
console.log('maxStorageBufferBindingSize:', adapter.limits.maxStorageBufferBindingSize, 'maxBufferSize:', adapter.limits.maxBufferSize);
const device = await adapter.requestDevice();
const N = 256;
const input = new Float32Array(N).map((_, k) => k);
const buf = device.createBuffer({ size: N * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
device.queue.writeBuffer(buf, 0, input);
const read = device.createBuffer({ size: N * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
const module = device.createShaderModule({
  code: `@group(0) @binding(0) var<storage, read_write> d: array<f32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3<u32>) { d[id.x] = d[id.x] * 2.0; }`,
});
const pipeline = device.createComputePipeline({ layout: 'auto', compute: { module, entryPoint: 'main' } });
const bind = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: buf } }] });
const enc = device.createCommandEncoder();
const pass = enc.beginComputePass();
pass.setPipeline(pipeline);
pass.setBindGroup(0, bind);
pass.dispatchWorkgroups(N / 64);
pass.end();
enc.copyBufferToBuffer(buf, 0, read, 0, N * 4);
device.queue.submit([enc.finish()]);
await read.mapAsync(GPUMapMode.READ);
const out = new Float32Array(read.getMappedRange().slice(0));
const ok = out.every((v, k) => v === k * 2);
console.log('compute dispatch:', ok ? 'OK' : 'WRONG RESULT', out.slice(0, 4).join(','));
process.exit(ok ? 0 : 1);
