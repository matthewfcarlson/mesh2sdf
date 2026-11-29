/** Pure planning logic for the build-up animation (settings -> FrameSequencer), Node-testable. */

import { FrameSequencer, type SequenceFrame } from '../viz/recorder';

export type AnimationStyleName = 'grow' | 'flyin';

export interface AnimationSettings {
  /** 'grow': primitives grow in place; 'flyin': they fly in with physics (src/anim/fly-in.ts) */
  style: AnimationStyleName;
  /** Seconds each step (primitivesPerStep primitives) takes to grow in */
  secondsPerPrimitive: number;
  /** Primitives that grow in together per step (large fits: batches keep the build short) */
  primitivesPerStep: number;
  /** Hold after each primitive, seconds */
  holdSeconds: number;
  /** Extra hold at the end, seconds */
  finalHoldSeconds: number;
  /** Camera spin, degrees per second */
  spinDegreesPerSecond: number;
  /** Camera elevation, degrees */
  elevation: number;
  fps: number;
  width: number;
  height: number;
  highlightNewest: boolean;
}

export const DEFAULT_ANIMATION_SETTINGS: AnimationSettings = {
  style: 'grow',
  secondsPerPrimitive: 1,
  primitivesPerStep: 1,
  holdSeconds: 0.3,
  finalHoldSeconds: 1.5,
  spinDegreesPerSecond: 30,
  elevation: 20,
  fps: 30,
  width: 1280,
  height: 720,
  highlightNewest: true,
};

export const FPS_OPTIONS = [24, 30, 60] as const;
export const RESOLUTION_PRESETS = ['640x360', '1280x720', '1920x1080'] as const;
/** Hard cap so a typo cannot queue an unbounded recording. */
export const MAX_FRAMES = 20000;
export const MAX_PRIMITIVES_PER_STEP = 500;

export function parseResolution(s: string): { width: number; height: number } | null {
  const m = /^\s*(\d{2,5})\s*[x×]\s*(\d{2,5})\s*$/i.exec(s);
  if (!m) return null;
  const width = parseInt(m[1], 10), height = parseInt(m[2], 10);
  return width >= 16 && height >= 16 && width <= 8192 && height <= 8192 ? { width, height } : null;
}

const clampNum = (v: unknown, d: number, lo: number, hi: number) =>
  typeof v === 'number' && Number.isFinite(v) ? Math.min(hi, Math.max(lo, v)) : d;

/** Fill defaults and clamp every field into a sane range. */
export function resolveAnimationSettings(s: Partial<AnimationSettings> = {}): AnimationSettings {
  const D = DEFAULT_ANIMATION_SETTINGS;
  const fps = (FPS_OPTIONS as readonly number[]).includes(s.fps as number) ? (s.fps as number) : D.fps;
  return {
    style: s.style === 'flyin' ? 'flyin' : 'grow',
    secondsPerPrimitive: clampNum(s.secondsPerPrimitive, D.secondsPerPrimitive, 0.05, 30),
    primitivesPerStep: Math.round(clampNum(s.primitivesPerStep, D.primitivesPerStep, 1, MAX_PRIMITIVES_PER_STEP)),
    holdSeconds: clampNum(s.holdSeconds, D.holdSeconds, 0, 30),
    finalHoldSeconds: clampNum(s.finalHoldSeconds, D.finalHoldSeconds, 0, 60),
    spinDegreesPerSecond: clampNum(s.spinDegreesPerSecond, D.spinDegreesPerSecond, -720, 720),
    elevation: clampNum(s.elevation, D.elevation, -85, 85),
    fps,
    width: Math.round(clampNum(s.width, D.width, 16, 8192)),
    height: Math.round(clampNum(s.height, D.height, 16, 8192)),
    highlightNewest: s.highlightNewest ?? D.highlightNewest,
  };
}

export interface AnimationPlan {
  sequencer: FrameSequencer;
  /** Primitives in the build and per animation step (the last step may hold fewer) */
  primitiveCount: number;
  primitivesPerStep: number;
  /** Animation steps = ceil(primitiveCount / primitivesPerStep) */
  stepCount: number;
  framesPerStep: number;
  frameCount: number;
  duration: number;
  /** True when frameCount was above MAX_FRAMES (the plan is not usable) */
  tooLong: boolean;
}

/** Primitives grown in at animation step `step` (inclusive range). */
export function stepPrimitives(step: number, primitivesPerStep: number, primitiveCount: number): { first: number; last: number } {
  const b = Math.max(1, Math.floor(primitivesPerStep));
  const first = Math.max(0, Math.min(primitiveCount - 1, step * b));
  return { first, last: Math.max(first, Math.min(primitiveCount - 1, first + b - 1)) };
}

/** Plan the build-up of `primitiveCount` primitives (settings.primitivesPerStep per step). */
export function planAnimation(settings: AnimationSettings, primitiveCount: number, startAzimuth = 35): AnimationPlan {
  const framesPerStep = Math.max(1, Math.round(settings.secondsPerPrimitive * settings.fps));
  const primitivesPerStep = Math.max(1, Math.round(settings.primitivesPerStep ?? 1));
  const stepCount = Math.ceil(Math.max(0, primitiveCount) / primitivesPerStep);
  const sequencer = new FrameSequencer({
    steps: stepCount,
    framesPerStep,
    fps: settings.fps,
    holdSeconds: settings.holdSeconds,
    finalHoldSeconds: settings.finalHoldSeconds,
    spinDegreesPerSecond: settings.spinDegreesPerSecond,
    startAzimuth,
    elevation: settings.elevation,
    easing: 'easeOut',
  });
  return {
    sequencer, primitiveCount, primitivesPerStep, stepCount, framesPerStep, frameCount: sequencer.frameCount, duration: sequencer.duration,
    tooLong: sequencer.frameCount > MAX_FRAMES,
  };
}

/** Steps above which primitives are batched (a 0.35 s step per primitive would exceed ~17 s). */
export const MAX_SINGLE_STEPS = 48;
/** Target number of animation steps for batched builds. */
export const BATCHED_STEPS = 40;

/**
 * Timing for a build of `primitiveCount` primitives: the defaults up to 8
 * primitives, then shorter steps so the build-up stays around 12 s
 * (24 primitives: 0.4 s grow + 0.1 s hold each). Above MAX_SINGLE_STEPS
 * primitives they grow in batches (about BATCHED_STEPS steps of 0.35 s:
 * 100 primitives -> 34 steps of 3, 300 -> 38 steps of 8), keeping the
 * build-up near 13 s instead of 0.35 s per primitive (105 s for 300).
 */
export function suggestedTiming(primitiveCount: number): Pick<AnimationSettings, 'secondsPerPrimitive' | 'holdSeconds' | 'primitivesPerStep'> {
  const D = DEFAULT_ANIMATION_SETTINGS;
  if (primitiveCount <= 8) return { secondsPerPrimitive: D.secondsPerPrimitive, holdSeconds: D.holdSeconds, primitivesPerStep: 1 };
  const primitivesPerStep = primitiveCount > MAX_SINGLE_STEPS ? Math.ceil(primitiveCount / BATCHED_STEPS) : 1;
  const steps = Math.ceil(primitiveCount / primitivesPerStep);
  const perStep = Math.max(0.35, 12 / steps);
  const hold = Math.round(0.2 * perStep * 20) / 20;
  return { secondsPerPrimitive: Math.round((perStep - hold) * 20) / 20, holdSeconds: hold, primitivesPerStep };
}

/**
 * Primitives to highlight for a frame: the step's newest primitives, except in
 * the final hold (fully built). `primitivesPerStep` = 1 gives { first: last: stepIndex }.
 */
export function newestRange(
  frame: SequenceFrame, primitiveCount: number, enabled: boolean, primitivesPerStep = 1
): { first: number; last: number } | null {
  if (!enabled || primitiveCount <= 0) return null;
  const steps = Math.ceil(primitiveCount / Math.max(1, Math.floor(primitivesPerStep)));
  if (frame.stepIndex >= steps - 1 && frame.blend >= 1) return null;
  return stepPrimitives(frame.stepIndex, primitivesPerStep, primitiveCount);
}

/** Primitive to highlight for a frame: the newest one, except in the final hold (fully built). */
export function newestHighlight(frame: SequenceFrame, stepCount: number, enabled: boolean): number | null {
  return newestRange(frame, stepCount, enabled, 1)?.first ?? null;
}

/** 'Show first k of N primitives' with k clamped into [1, N]. */
export function clampVisibleCount(k: number, n: number): number {
  if (n <= 0) return 0;
  return Math.max(1, Math.min(n, Math.round(Number.isFinite(k) ? k : n)));
}

export function formatStepLabel(k: number, n: number): string {
  return `Showing first ${k} of ${n} primitive${n === 1 ? '' : 's'}`;
}

export function formatDuration(seconds: number): string {
  return seconds < 60 ? `${seconds.toFixed(1)}s` : `${Math.floor(seconds / 60)}m ${Math.round(seconds % 60)}s`;
}

export function outputFilename(base: string, ext: string, s: Pick<AnimationSettings, 'width' | 'height' | 'fps'>): string {
  return `${base}-${s.width}x${s.height}-${s.fps}fps.${ext}`;
}
