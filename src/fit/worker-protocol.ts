/** Typed message protocol between the main thread and the fit Web Worker (pure, Node-testable). */

import type { BoundingBox } from '../mesh/types';
import type { SdfNode } from '../rpn/tree';
import type { FieldLoss } from '../rpn/loss';
import type { FitProgressEvent, FitStep, PrimitiveKind } from './greedy';
import type { ProposalGenerator } from './proposals';

/** User-facing fit settings (all optional; defaults applied by resolveFitSettings). */
export interface FitSettings {
  /** Max primitives in the fitted tree */
  maxPrimitives?: number;
  /** Stop when RMS error (near-surface weighted) falls below this many voxels of the fit grid */
  targetVoxels?: number;
  /** Fit grid resolution cap per axis (reference is downsampled to <= this) */
  maxFitResolution?: number;
  primitives?: PrimitiveKind[];
  /** Structure-proposal generators (fitMesh `generators`); default all */
  generators?: ProposalGenerator[];
  /** Mirror symmetry for paired proposals (fitMesh `symmetry`); default 'auto' */
  symmetry?: FitSymmetry;
  /** Run the refines on the GPU (fitMeshGpu); default 'cpu' */
  backend?: FitBackend;
  /**
   * Fit samples (fitMesh `sampling` mode): 'grid' voxels of the fit grid,
   * or mesh-derived 'surface' / 'hybrid' samples (needs FitRequest.mesh;
   * without it the fit falls back to 'grid'). Default DEFAULT_FIT_SETTINGS.sampling.
   */
  sampling?: FitSampling;
  /**
   * Weight of the samples away from the surface: grid `farWeight` (the
   * stratified |d| > band voxels) or hybrid `volumeWeight` (the volume
   * samples); ignored by 'surface'. Lower spends the primitives on the
   * surface (lower Chamfer / Hausdorff) at the cost of the far-field
   * distance accuracy (the full-grid RMS). Undefined: the library default of
   * the mode (see RESEARCH.md, far-field weight).
   */
  farFieldWeight?: number;
}

export type FitSampling = 'grid' | 'surface' | 'hybrid';
const SAMPLING_VALUES: readonly FitSampling[] = ['grid', 'surface', 'hybrid'];

export type FitBackend = 'cpu' | 'gpu';

export type FitSymmetry = 'auto' | 'none' | 'x' | 'y' | 'z';
const SYMMETRY_VALUES: readonly FitSymmetry[] = ['auto', 'none', 'x', 'y', 'z'];

export interface ResolvedFitSettings {
  maxPrimitives: number;
  targetVoxels: number;
  maxFitResolution: number;
  primitives?: PrimitiveKind[];
  generators?: ProposalGenerator[];
  symmetry: FitSymmetry;
  backend: FitBackend;
  sampling: FitSampling;
  /** Undefined: the mode's library default */
  farFieldWeight?: number;
}

export const DEFAULT_FIT_SETTINGS = { maxPrimitives: 12, targetVoxels: 0.1, maxFitResolution: 32, symmetry: 'auto', sampling: 'hybrid' } as const;
/**
 * Upper bound of the primitive budget (left-deep trees keep the stacks at 2
 * entries at any size). Budgets above SCALE_AUTO_BUDGET (24) use the
 * large-budget extension (FitOptions.scale, src/fit/greedy.ts).
 */
export const MAX_FIT_PRIMITIVES = 256;

export function resolveFitSettings(s: FitSettings = {}): ResolvedFitSettings {
  const num = (v: number | undefined, d: number, min: number, max: number) =>
    v !== undefined && Number.isFinite(v) ? Math.min(max, Math.max(min, v)) : d;
  return {
    maxPrimitives: Math.round(num(s.maxPrimitives, DEFAULT_FIT_SETTINGS.maxPrimitives, 1, MAX_FIT_PRIMITIVES)),
    targetVoxels: num(s.targetVoxels, DEFAULT_FIT_SETTINGS.targetVoxels, 0.001, 10),
    maxFitResolution: Math.round(num(s.maxFitResolution, DEFAULT_FIT_SETTINGS.maxFitResolution, 8, 64)),
    primitives: s.primitives,
    generators: s.generators,
    symmetry: SYMMETRY_VALUES.includes(s.symmetry as FitSymmetry) ? (s.symmetry as FitSymmetry) : DEFAULT_FIT_SETTINGS.symmetry,
    backend: s.backend === 'gpu' ? 'gpu' : 'cpu',
    sampling: SAMPLING_VALUES.includes(s.sampling as FitSampling) ? (s.sampling as FitSampling) : DEFAULT_FIT_SETTINGS.sampling,
    farFieldWeight: s.farFieldWeight !== undefined && Number.isFinite(s.farFieldWeight) && s.farFieldWeight > 0
      ? Math.min(1, Math.max(1e-3, s.farFieldWeight)) : undefined,
  };
}

export interface FitRequest {
  type: 'fit';
  /** Reference field, layout (z*res+y)*res+x (will be downsampled in the worker) */
  data: Float32Array;
  resolution: number;
  bounds: BoundingBox;
  settings: FitSettings;
  /** The mesh the field was computed from (for 'surface' / 'hybrid' sampling); transferable arrays */
  mesh?: { vertices: Float32Array; indices: Uint32Array };
}

export type WorkerRequest = FitRequest;

export interface FitResultMessage {
  type: 'result';
  tree: SdfNode;
  /** Encoded program (count * INSTRUCTION_FLOATS floats) */
  program: Float32Array;
  instructionCount: number;
  loss: number;
  /** Loss on the (downsampled) fit grid */
  fieldLoss: FieldLoss;
  history: FitStep[];
  fitResolution: number;
  elapsedMs: number;
  /** Backend the fit ran on */
  backend?: FitBackend;
  /** Sample source the fit used */
  sampling?: FitSampling;
  /** Far-field weight the fit used (grid farWeight / hybrid volumeWeight; 0 for 'surface') */
  farFieldWeight?: number;
}

export interface FitProgressMessage {
  type: 'progress';
  message: string;
  /** Structured fitMesh progress, when the message comes from its onProgress callback */
  event?: FitProgressEvent;
}

export type WorkerResponse =
  | FitProgressMessage
  | FitResultMessage
  /** code 'no-worker-gpu': the worker has no WebGPU; the page may run the GPU fit itself */
  | { type: 'error'; message: string; code?: 'no-worker-gpu' };

export function isWorkerRequest(m: unknown): m is WorkerRequest {
  if (!m || typeof m !== 'object') return false;
  const r = m as Partial<FitRequest>;
  return (
    r.type === 'fit' &&
    r.data instanceof Float32Array &&
    typeof r.resolution === 'number' &&
    r.data.length === r.resolution ** 3 &&
    !!r.bounds &&
    (r.mesh === undefined ||
      (!!r.mesh && r.mesh.vertices instanceof Float32Array && r.mesh.indices instanceof Uint32Array &&
        r.mesh.vertices.length % 3 === 0 && r.mesh.indices.length % 3 === 0 && r.mesh.indices.length > 0))
  );
}

/** One-line description of a fit progress event (distances in voxels of the fit grid). */
export function describeProgressEvent(e: FitProgressEvent, voxelSize: number): string {
  const vox = (loss: number) => (Math.sqrt(loss) / voxelSize).toFixed(3);
  switch (e.type) {
    case 'depth':
      return `depth ${e.depth}: expanding ${e.states} partial solution${e.states === 1 ? '' : 's'}` +
        (Number.isFinite(e.bestLoss) ? ` (best RMS ${vox(e.bestLoss)} vox)` : '');
    case 'candidate':
      return `depth ${e.depth}: ${e.accepted ? 'accepted' : 'rejected'} ${e.op} ${e.kind}, RMS ${vox(e.loss)} vox`;
    case 'stage':
      return e.message;
    case 'extend':
      return e.added
        ? `extend: added ${e.kind} -> ${e.primitives} primitives, RMS ${vox(e.loss)} vox`
        : `extend: no further gain at ${e.primitives} primitives (RMS ${vox(e.loss)} vox)`;
    case 'anneal':
      return `anneal ${e.iteration}: best ${e.bestPrimitives} primitives, energy ${e.bestEnergy.toFixed(4)} (T ${e.temperature.toPrecision(2)}, ${e.accepted}/${e.proposed} accepted)`;
    case 'prune':
      return `prune: removed ${e.kind} -> ${e.primitives} primitives, RMS ${vox(e.loss)} vox`;
    case 'done':
      return `done: ${e.primitives} primitive${e.primitives === 1 ? '' : 's'}, RMS ${vox(e.loss)} vox`;
  }
}

export function isWorkerResponse(m: unknown): m is WorkerResponse {
  if (!m || typeof m !== 'object') return false;
  const t = (m as { type?: unknown }).type;
  return t === 'progress' || t === 'result' || t === 'error';
}
