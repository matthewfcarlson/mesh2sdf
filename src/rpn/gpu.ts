/**
 * GPU side of the RPN pipeline: evaluate a program on a voxel grid
 * (sdf-eval.wgsl) and compare the result to a reference field
 * (sdf-compare.wgsl). Semantics match evaluateOnGrid / computeLoss.
 */

import type { BoundingBox } from '../mesh/types';
import type { EncodedRPN } from './encode';
import type { FieldLoss } from './loss';
import { INSTRUCTION_FLOATS } from './opcodes';
import evalShader from '../shaders/sdf-eval.wgsl?raw';
import compareShader from '../shaders/sdf-compare.wgsl?raw';

export const SDF_WORKGROUP_SIZE = 4;
/** Bytes of one Partial in sdf-compare.wgsl (4 x f32 + u32). */
export const PARTIAL_BYTES = 20;

/** Program as the Float32Array uploaded to the GPU (at least one instruction, END-padded). */
export function packProgram(program: EncodedRPN | Float32Array): Float32Array {
  const data = program instanceof Float32Array ? program : program.data.subarray(0, program.count * INSTRUCTION_FLOATS);
  const count = Math.max(1, Math.floor(data.length / INSTRUCTION_FLOATS));
  const out = new Float32Array(count * INSTRUCTION_FLOATS);
  out.set(data.subarray(0, count * INSTRUCTION_FLOATS));
  return out;
}

/** Uniform block of sdf-eval.wgsl (32 bytes). Voxel size = (bounds.max.x - bounds.min.x) / resolution. */
export function packEvalParams(bounds: BoundingBox, resolution: number, instructionCount: number): ArrayBuffer {
  const buf = new ArrayBuffer(32);
  const f = new Float32Array(buf);
  const u = new Uint32Array(buf);
  f[0] = bounds.min.x; f[1] = bounds.min.y; f[2] = bounds.min.z;
  f[3] = (bounds.max.x - bounds.min.x) / resolution;
  u[4] = resolution;
  u[5] = instructionCount;
  return buf;
}

/** Number of workgroups per axis for a grid of `resolution`. */
export function dispatchSize(resolution: number): number {
  return Math.ceil(resolution / SDF_WORKGROUP_SIZE);
}

/**
 * Uniform block of sdf-compare.wgsl (16 bytes). `refChannel` is the texel
 * channel holding the reference distance: 0 for r32float, 3 for the
 * rgba32float normals layout (computeDistanceField withNormals).
 */
export function packCompareParams(resolution: number, band: number, refChannel: 0 | 3 = 0): ArrayBuffer {
  const buf = new ArrayBuffer(16);
  const u = new Uint32Array(buf);
  u[0] = resolution;
  u[1] = dispatchSize(resolution) ** 3;
  new Float32Array(buf)[2] = band;
  u[3] = refChannel;
  return buf;
}

/** Channel of `format` that holds the distance in a reference texture. */
export function referenceChannel(format: GPUTextureFormat): 0 | 3 {
  if (format === 'r32float') return 0;
  if (format === 'rgba32float') return 3;
  throw new Error(`unsupported reference texture format ${format}`);
}

/** Decode the folded Partial into a FieldLoss (same conventions as computeLoss). */
export function lossFromPartial(raw: ArrayBuffer, voxelCount: number): FieldLoss {
  const f = new Float32Array(raw, 0, 4);
  const nc = new Uint32Array(raw, 16, 1)[0];
  return {
    mse: voxelCount ? f[0] / voxelCount : 0,
    maxError: f[1],
    nearSurfaceMse: nc ? f[2] / nc : NaN,
    nearSurfaceMaxError: f[3],
    nearSurfaceCount: nc,
  };
}

function makeBuffer(device: GPUDevice, data: ArrayBuffer | ArrayBufferView, usage: GPUBufferUsageFlags): GPUBuffer {
  const buffer = device.createBuffer({ size: Math.max(16, (data.byteLength + 3) & ~3), usage, mappedAtCreation: true });
  const src = ArrayBuffer.isView(data)
    ? new Uint8Array(data.buffer, data.byteOffset, data.byteLength)
    : new Uint8Array(data);
  new Uint8Array(buffer.getMappedRange()).set(src);
  buffer.unmap();
  return buffer;
}

async function readBuffer(device: GPUDevice, src: GPUBuffer, size: number): Promise<ArrayBuffer> {
  const staging = device.createBuffer({ size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const enc = device.createCommandEncoder();
  enc.copyBufferToBuffer(src, 0, staging, 0, size);
  device.queue.submit([enc.finish()]);
  await staging.mapAsync(GPUMapMode.READ);
  const out = staging.getMappedRange().slice(0);
  staging.unmap();
  staging.destroy();
  return out;
}

/** Upload a CPU field (layout (z*res+y)*res+x) as an r32float 3D texture usable as a comparison reference. */
export function uploadReferenceTexture(device: GPUDevice, data: Float32Array, resolution: number): GPUTexture {
  const texture = device.createTexture({
    size: [resolution, resolution, resolution],
    format: 'r32float',
    dimension: '3d',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
  });
  device.queue.writeTexture(
    { texture },
    data as Float32Array<ArrayBuffer>,
    { bytesPerRow: resolution * 4, rowsPerImage: resolution },
    [resolution, resolution, resolution]
  );
  return texture;
}

/** Evaluates RPN programs on a voxel grid. Output buffers are f32, layout (z*res+y)*res+x. */
export class SdfEvaluator {
  private pipeline: GPUComputePipeline;

  constructor(private device: GPUDevice) {
    const module = device.createShaderModule({ label: 'sdf-eval', code: evalShader });
    this.pipeline = device.createComputePipeline({
      label: 'sdf-eval',
      layout: 'auto',
      compute: { module, entryPoint: 'main' },
    });
  }

  /**
   * Dispatch the program over a res^3 grid and return the (caller-owned)
   * storage buffer (STORAGE | COPY_SRC). Invalid programs produce NaN.
   */
  evaluateToBuffer(program: EncodedRPN | Float32Array, bounds: BoundingBox, resolution: number): GPUBuffer {
    const { device } = this;
    const packed = packProgram(program);
    const count = packed.length / INSTRUCTION_FLOATS;
    const params = makeBuffer(device, packEvalParams(bounds, resolution, count), GPUBufferUsage.UNIFORM);
    const prog = makeBuffer(device, packed, GPUBufferUsage.STORAGE);
    const output = device.createBuffer({
      label: 'sdf-eval-output',
      size: resolution ** 3 * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    const bindGroup = device.createBindGroup({
      layout: this.pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: params } },
        { binding: 1, resource: { buffer: prog } },
        { binding: 2, resource: { buffer: output } },
      ],
    });
    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, bindGroup);
    const n = dispatchSize(resolution);
    pass.dispatchWorkgroups(n, n, n);
    pass.end();
    device.queue.submit([enc.finish()]);
    params.destroy();
    prog.destroy();
    return output;
  }

  /** Evaluate and read back to the CPU (same layout as evaluateOnGrid). */
  async evaluate(program: EncodedRPN | Float32Array, bounds: BoundingBox, resolution: number): Promise<Float32Array> {
    const buf = this.evaluateToBuffer(program, bounds, resolution);
    const raw = await readBuffer(this.device, buf, resolution ** 3 * 4);
    buf.destroy();
    return new Float32Array(raw);
  }
}

/** Compares candidate buffers against a reference texture on the GPU. */
export class FieldComparator {
  private partialPipeline: GPUComputePipeline;
  private reducePipeline: GPUComputePipeline;

  constructor(private device: GPUDevice) {
    const module = device.createShaderModule({ label: 'sdf-compare', code: compareShader });
    this.partialPipeline = device.createComputePipeline({
      label: 'sdf-compare-partial', layout: 'auto', compute: { module, entryPoint: 'partial_sums' },
    });
    this.reducePipeline = device.createComputePipeline({
      label: 'sdf-compare-reduce', layout: 'auto', compute: { module, entryPoint: 'reduce' },
    });
  }

  /**
   * reference: r32float 3D texture, or rgba32float with the distance in w
   * (computeDistanceField withNormals), TEXTURE_BINDING, resolution^3.
   * candidate: f32 storage buffer (STORAGE), same layout as evaluateToBuffer output.
   * band: near-surface half-width in distance units.
   */
  async compare(
    reference: GPUTexture,
    candidate: GPUBuffer,
    resolution: number,
    band: number
  ): Promise<FieldLoss> {
    const { device } = this;
    const groups = dispatchSize(resolution) ** 3;
    const params = makeBuffer(
      device, packCompareParams(resolution, band, referenceChannel(reference.format)), GPUBufferUsage.UNIFORM
    );
    const partials = device.createBuffer({
      label: 'sdf-compare-partials',
      size: groups * PARTIAL_BYTES,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    const entries = (pipeline: GPUComputePipeline, withInputs: boolean) =>
      device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: withInputs
          ? [
              { binding: 0, resource: { buffer: params } },
              { binding: 1, resource: reference.createView() },
              { binding: 2, resource: { buffer: candidate } },
              { binding: 3, resource: { buffer: partials } },
            ]
          : [
              { binding: 0, resource: { buffer: params } },
              { binding: 3, resource: { buffer: partials } },
            ],
      });
    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(this.partialPipeline);
    pass.setBindGroup(0, entries(this.partialPipeline, true));
    const n = dispatchSize(resolution);
    pass.dispatchWorkgroups(n, n, n);
    pass.setPipeline(this.reducePipeline);
    pass.setBindGroup(0, entries(this.reducePipeline, false));
    pass.dispatchWorkgroups(1);
    pass.end();
    device.queue.submit([enc.finish()]);
    const raw = await readBuffer(device, partials, PARTIAL_BYTES);
    params.destroy();
    partials.destroy();
    return lossFromPartial(raw, resolution ** 3);
  }
}

/** One-shot convenience wrapper around FieldComparator. */
export function compareFields(
  device: GPUDevice,
  reference: GPUTexture,
  candidate: GPUBuffer,
  resolution: number,
  band: number
): Promise<FieldLoss> {
  return new FieldComparator(device).compare(reference, candidate, resolution, band);
}
