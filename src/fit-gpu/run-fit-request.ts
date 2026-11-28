/**
 * Run a FitRequest (downsample, fitMesh / fitMeshGpu, post progress and the
 * result). Shared by the fit Web Worker and the main-thread GPU fallback
 * (browsers without WebGPU in workers).
 */

import { fitMesh } from '../fit/greedy';
import { downsampleFactor, downsampleField } from '../fit/downsample';
import { effectiveFarFieldWeight } from '../fit/samples';
import { describeProgressEvent, resolveFitSettings, type FitRequest, type FitSampling, type WorkerResponse } from '../fit/worker-protocol';
import { computeBounds, type Mesh } from '../mesh/types';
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
    message: `fitting ${ds.resolution}^3 grid (max ${s.maxPrimitives} primitives, ${gpu ? 'GPU' : 'CPU'}, ${s.sampling} samples${s.farFieldWeight !== undefined ? `, far-field weight ${s.farFieldWeight}` : ''})...`,
  });
  const vs = (bounds.max.x - bounds.min.x) / ds.resolution;
  const field = { data: ds.data, resolution: ds.resolution, bounds };
  // Mesh-derived samples need the mesh; without it the fit uses the grid.
  const sampling: FitSampling = s.sampling !== 'grid' && req.mesh ? s.sampling : 'grid';
  if (sampling !== s.sampling) post({ type: 'progress', message: `no mesh in the fit request: '${s.sampling}' sampling falls back to 'grid'` });
  const mesh: Mesh | undefined = sampling !== 'grid' && req.mesh ? {
    vertices: req.mesh.vertices, indices: req.mesh.indices, triangleCount: req.mesh.indices.length / 3,
    bounds: computeBounds(req.mesh.vertices),
  } : undefined;
  // one far-field knob: grid farWeight / hybrid volumeWeight (undefined: the library default)
  const w = s.farFieldWeight;
  const options = {
    sampling: { mode: sampling, ...(w === undefined ? {} : sampling === 'grid' ? { farWeight: w } : sampling === 'hybrid' ? { volumeWeight: w } : {}) },
    mesh,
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
      sampling,
      farFieldWeight: effectiveFarFieldWeight(options.sampling),
    },
    [program.buffer]
  );
}
