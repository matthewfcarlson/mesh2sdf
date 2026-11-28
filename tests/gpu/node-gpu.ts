/**
 * Real GPU access under Node for the *.gpu.test.ts suites, via the `webgpu`
 * package (Dawn's node bindings; Metal on macOS, Vulkan/D3D12 elsewhere).
 *
 * getNodeGPU() resolves to null (never throws) when the package is missing or
 * no adapter exists (typical CI), so suites can skip with a clear message:
 *
 *   const gpu = await getNodeGPU();
 *   describe.skipIf(!gpu)(...)   // or: const t = gpuTest(gpu)
 */

import * as fs from 'node:fs';
import * as path from 'node:path';
import { parseOBJ } from '../../src/mesh/obj-loader';
import type { Mesh } from '../../src/mesh/types';
import { createContextFromDevice, type GPUComputeContext } from '../../src/webgpu/context';

export interface NodeGPU {
  adapter: GPUAdapter;
  device: GPUDevice;
  ctx: GPUComputeContext;
  /** Human-readable adapter description (for logs) */
  description: string;
}

// Dawn's GPU instance must stay referenced for the process lifetime: if it is
// garbage-collected while a device is in use, the native side segfaults.
let keepAlive: GPU | undefined;
let cached: Promise<NodeGPU | null> | undefined;
export let nodeGpuSkipReason = 'not probed yet';

async function init(): Promise<NodeGPU | null> {
  if (process.env.SKIP_GPU_TESTS) {
    nodeGpuSkipReason = 'SKIP_GPU_TESTS is set';
    return null;
  }
  try {
    const mod = await import('webgpu');
    Object.assign(globalThis, mod.globals); // GPUBufferUsage, GPUMapMode, GPUTextureUsage, ...
    const gpu = mod.create(process.env.DAWN_NODE_OPTIONS ? process.env.DAWN_NODE_OPTIONS.split(';') : []);
    keepAlive = gpu;
    const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) {
      nodeGpuSkipReason = 'no WebGPU adapter available (requestAdapter returned null)';
      return null;
    }
    const device = await adapter.requestDevice({
      requiredLimits: {
        maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
        maxBufferSize: adapter.limits.maxBufferSize,
      },
    });
    const description = [adapter.info?.vendor, adapter.info?.architecture, adapter.info?.description].filter(Boolean).join(' / ');
    nodeGpuSkipReason = '';
    return { adapter, device, ctx: createContextFromDevice(device), description };
  } catch (e) {
    nodeGpuSkipReason = `WebGPU for Node unavailable: ${e instanceof Error ? e.message : String(e)}`;
    return null;
  }
}

/** Shared adapter + device (probed once per test file / worker); null when no GPU. */
/** @internal (keeps the Dawn instance referenced) */
export const _keepAlive = () => keepAlive;

export function getNodeGPU(): Promise<NodeGPU | null> {
  cached ??= init();
  return cached;
}

/** Throws (failing the test) on any WebGPU validation error raised inside fn. */
export async function withValidation<T>(device: GPUDevice, fn: () => Promise<T>): Promise<T> {
  device.pushErrorScope('validation');
  let result: T;
  try {
    result = await fn();
  } catch (e) {
    await device.popErrorScope();
    throw e;
  }
  const err = await device.popErrorScope();
  if (err) throw new Error(`WebGPU validation error: ${err.message}`);
  return result;
}

const MESH_DIR = path.resolve(__dirname, '../../public/meshes');
export function loadSampleMesh(name: string): Mesh {
  return parseOBJ(fs.readFileSync(path.join(MESH_DIR, `${name}.obj`), 'utf-8'));
}
