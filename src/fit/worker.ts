/** Web Worker: downsample the reference field and run fitMesh off the main thread. */

import { fitMesh } from './greedy';
import { downsampleFactor, downsampleField } from './downsample';
import { describeProgressEvent, isWorkerRequest, resolveFitSettings, type WorkerResponse } from './worker-protocol';

const post = (m: WorkerResponse, transfer: Transferable[] = []) =>
  (self as unknown as { postMessage(m: unknown, t: Transferable[]): void }).postMessage(m, transfer);

self.onmessage = (ev: MessageEvent) => {
  if (!isWorkerRequest(ev.data)) {
    post({ type: 'error', message: 'invalid fit request' });
    return;
  }
  try {
    const { data, resolution, bounds } = ev.data;
    const s = resolveFitSettings(ev.data.settings);
    const t0 = performance.now();
    const factor = downsampleFactor(resolution, s.maxFitResolution);
    const ds = downsampleField(data, resolution, factor);
    post({
      type: 'progress',
      message: `fitting ${ds.resolution}^3 grid (max ${s.maxPrimitives} primitives)...`,
    });
    const vs = (bounds.max.x - bounds.min.x) / ds.resolution;
    const result = fitMesh(
      { data: ds.data, resolution: ds.resolution, bounds },
      {
        maxPrimitives: s.maxPrimitives,
        targetLoss: (s.targetVoxels * vs) ** 2,
        primitives: s.primitives,
        generators: s.generators,
        symmetry: s.symmetry,
        onProgress: (event) => post({ type: 'progress', message: describeProgressEvent(event, vs), event }),
      }
    );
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
      },
      [program.buffer]
    );
  } catch (e) {
    post({ type: 'error', message: e instanceof Error ? e.message : String(e) });
  }
};
