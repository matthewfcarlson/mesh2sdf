/**
 * Run a FitRequest (downsample, fitMesh / fitMeshGpu, post progress and the
 * result). Shared by the fit Web Worker and the main-thread GPU fallback
 * (browsers without WebGPU in workers).
 */

import { fitMesh } from '../fit/greedy';
import { downsampleFactor, downsampleField } from '../fit/downsample';
import { describeProgressEvent, resolveFitSettings, type FitRequest, type WorkerResponse } from '../fit/worker-protocol';
import { fitMeshGpu } from './fit-mesh';
import { GpuRefiner } from './refiner';

export interface RunFitOptions {
  /** Device for the GPU backend (required when settings.backend is 'gpu') */
  device?: GPUDevice;
  /** Reused across fits so the compiled pipelines are kept */
  refiner?: GpuRefiner;
  signal?: AbortSignal;
}

export async function runFitRequest(
  req: FitRequest,
  post: (m: WorkerResponse, transfer?: Transferable[]) => void,
  opts: RunFitOptions = {}
): Promise<void> {
  const { data, resolution, bounds } = req;
  const s = resolveFitSettings(req.settings);
  const t0 = performance.now();
  const factor = downsampleFactor(resolution, s.maxFitResolution);
  const ds = downsampleField(data, resolution, factor);
  const gpu = s.backend === 'gpu';
  post({
    type: 'progress',
    message: `fitting ${ds.resolution}^3 grid (max ${s.maxPrimitives} primitives, ${gpu ? 'GPU' : 'CPU'})...`,
  });
  const vs = (bounds.max.x - bounds.min.x) / ds.resolution;
  const field = { data: ds.data, resolution: ds.resolution, bounds };
  const options = {
    maxPrimitives: s.maxPrimitives,
    targetLoss: (s.targetVoxels * vs) ** 2,
    primitives: s.primitives,
    generators: s.generators,
    symmetry: s.symmetry,
    onProgress: (event: Parameters<typeof describeProgressEvent>[0]) => post({ type: 'progress', message: describeProgressEvent(event, vs), event }),
  };
  let result;
  if (gpu) {
    const refiner = opts.refiner ?? (opts.device ? new GpuRefiner(opts.device) : null);
    if (!refiner) throw new Error('runFitRequest: GPU backend needs a device');
    result = await fitMeshGpu(refiner, field, { ...options, signal: opts.signal });
  } else {
    result = fitMesh(field, options);
  }
  const program = result.encoded.data.slice(0, result.encoded.count * 8);
  post(
    {
      type: 'result',
      tree: result.tree,
      program,
      instructionCount: result.encoded.count,
      loss: result.loss,
      fieldLoss: result.fieldLoss,
      history: result.history,
      fitResolution: ds.resolution,
      elapsedMs: performance.now() - t0,
      backend: gpu ? 'gpu' : 'cpu',
    },
    [program.buffer]
  );
}
