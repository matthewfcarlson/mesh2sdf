/**
 * Web Worker: downsample the reference field and run fitMesh off the main
 * thread. With settings.backend 'gpu' the worker opens its own WebGPU device
 * (Chrome exposes navigator.gpu in workers); without one it answers with an
 * error of code 'no-worker-gpu' so the page can run the GPU fit itself.
 */

import { runFitRequest } from '../fit-gpu/run-fit-request';
import { GpuRefiner } from '../fit-gpu/refiner';
import { isWorkerRequest, resolveFitSettings, type WorkerResponse } from './worker-protocol';

const post = (m: WorkerResponse, transfer: Transferable[] = []) =>
  (self as unknown as { postMessage(m: unknown, t: Transferable[]): void }).postMessage(m, transfer);

let refiner: GpuRefiner | null = null;

async function gpuRefiner(): Promise<GpuRefiner | null> {
  if (refiner) return refiner;
  const gpu = (self.navigator as Navigator & { gpu?: GPU }).gpu;
  if (!gpu) return null;
  const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) return null;
  const device = await adapter.requestDevice({
    requiredLimits: {
      maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
      maxBufferSize: adapter.limits.maxBufferSize,
    },
  });
  device.lost.then(() => { refiner = null; });
  refiner = new GpuRefiner(device);
  return refiner;
}

self.onmessage = async (ev: MessageEvent) => {
  if (!isWorkerRequest(ev.data)) {
    post({ type: 'error', message: 'invalid fit request' });
    return;
  }
  try {
    const req = ev.data;
    let r: GpuRefiner | undefined;
    if (resolveFitSettings(req.settings).backend === 'gpu') {
      const g = await gpuRefiner().catch(() => null);
      if (!g) {
        post({ type: 'error', code: 'no-worker-gpu', message: 'WebGPU is not available in the fit worker' });
        return;
      }
      r = g;
    }
    await runFitRequest(req, post, { refiner: r });
  } catch (e) {
    post({ type: 'error', message: e instanceof Error ? e.message : String(e) });
  }
};
