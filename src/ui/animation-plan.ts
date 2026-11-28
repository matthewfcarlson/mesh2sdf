/** Pure planning logic for the build-up animation (settings -> FrameSequencer), Node-testable. */

import { FrameSequencer, type SequenceFrame } from '../viz/recorder';

export interface AnimationSettings {
  /** Seconds each primitive takes to grow in */
  secondsPerPrimitive: number;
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
  secondsPerPrimitive: 1,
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
    secondsPerPrimitive: clampNum(s.secondsPerPrimitive, D.secondsPerPrimitive, 0.05, 30),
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
  framesPerStep: number;
  frameCount: number;
  duration: number;
  /** True when frameCount was above MAX_FRAMES (the plan is not usable) */
  tooLong: boolean;
}

export function planAnimation(settings: AnimationSettings, stepCount: number, startAzimuth = 35): AnimationPlan {
  const framesPerStep = Math.max(1, Math.round(settings.secondsPerPrimitive * settings.fps));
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
    sequencer, framesPerStep, frameCount: sequencer.frameCount, duration: sequencer.duration,
    tooLong: sequencer.frameCount > MAX_FRAMES,
  };
}

/**
 * Per-primitive timing for a build of `stepCount` primitives: the defaults
 * up to 8 primitives, then shorter steps so the build-up stays around
 * 12 s (24 primitives: 0.4 s grow + 0.1 s hold each).
 */
export function suggestedTiming(stepCount: number): Pick<AnimationSettings, 'secondsPerPrimitive' | 'holdSeconds'> {
  const D = DEFAULT_ANIMATION_SETTINGS;
  if (stepCount <= 8) return { secondsPerPrimitive: D.secondsPerPrimitive, holdSeconds: D.holdSeconds };
  const perStep = Math.max(0.35, 12 / stepCount);
  const hold = Math.round(0.2 * perStep * 20) / 20;
  return { secondsPerPrimitive: Math.round((perStep - hold) * 20) / 20, holdSeconds: hold };
}

/** Primitive to highlight for a frame: the newest one, except in the final hold (fully built). */
export function newestHighlight(frame: SequenceFrame, stepCount: number, enabled: boolean): number | null {
  if (!enabled || stepCount <= 0) return null;
  if (frame.stepIndex === stepCount - 1 && frame.blend >= 1) return null;
  return frame.stepIndex;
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
