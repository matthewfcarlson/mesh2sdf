/** Typed message protocol between the main thread and the fit Web Worker (pure, Node-testable). */

import type { BoundingBox } from '../mesh/types';
import type { SdfNode } from '../rpn/tree';
import type { FieldLoss } from '../rpn/loss';
import type { FitStep, PrimitiveKind } from './greedy';

/** User-facing fit settings (all optional; defaults applied by resolveFitSettings). */
export interface FitSettings {
  /** Max primitives in the fitted tree */
  maxPrimitives?: number;
  /** Stop when RMS error (near-surface weighted) falls below this many voxels of the fit grid */
  targetVoxels?: number;
  /** Fit grid resolution cap per axis (reference is downsampled to <= this) */
  maxFitResolution?: number;
  primitives?: PrimitiveKind[];
}

export interface ResolvedFitSettings {
  maxPrimitives: number;
  targetVoxels: number;
  maxFitResolution: number;
  primitives?: PrimitiveKind[];
}

export const DEFAULT_FIT_SETTINGS = { maxPrimitives: 4, targetVoxels: 0.1, maxFitResolution: 32 } as const;

export function resolveFitSettings(s: FitSettings = {}): ResolvedFitSettings {
  const num = (v: number | undefined, d: number, min: number, max: number) =>
    v !== undefined && Number.isFinite(v) ? Math.min(max, Math.max(min, v)) : d;
  return {
    maxPrimitives: Math.round(num(s.maxPrimitives, DEFAULT_FIT_SETTINGS.maxPrimitives, 1, 12)),
    targetVoxels: num(s.targetVoxels, DEFAULT_FIT_SETTINGS.targetVoxels, 0.001, 10),
    maxFitResolution: Math.round(num(s.maxFitResolution, DEFAULT_FIT_SETTINGS.maxFitResolution, 8, 64)),
    primitives: s.primitives,
  };
}

export interface FitRequest {
  type: 'fit';
  /** Reference field, layout (z*res+y)*res+x (will be downsampled in the worker) */
  data: Float32Array;
  resolution: number;
  bounds: BoundingBox;
  settings: FitSettings;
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
}

export type WorkerResponse =
  | { type: 'progress'; message: string }
  | FitResultMessage
  | { type: 'error'; message: string };

export function isWorkerRequest(m: unknown): m is WorkerRequest {
  if (!m || typeof m !== 'object') return false;
  const r = m as Partial<FitRequest>;
  return (
    r.type === 'fit' &&
    r.data instanceof Float32Array &&
    typeof r.resolution === 'number' &&
    r.data.length === r.resolution ** 3 &&
    !!r.bounds
  );
}

export function isWorkerResponse(m: unknown): m is WorkerResponse {
  if (!m || typeof m !== 'object') return false;
  const t = (m as { type?: unknown }).type;
  return t === 'progress' || t === 'result' || t === 'error';
}
