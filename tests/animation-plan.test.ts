import { describe, expect, it } from 'vitest';
import {
  DEFAULT_ANIMATION_SETTINGS, MAX_FRAMES, clampVisibleCount, formatStepLabel, newestHighlight, outputFilename,
  parseResolution, planAnimation, resolveAnimationSettings, suggestedTiming, newestRange, stepPrimitives, MAX_SINGLE_STEPS,
} from '../src/ui/animation-plan';

describe('animation plan', () => {
  it('parses resolutions', () => {
    expect(parseResolution('1280x720')).toEqual({ width: 1280, height: 720 });
    expect(parseResolution(' 640 × 360 ')).toEqual({ width: 640, height: 360 });
    expect(parseResolution('abc')).toBeNull();
    expect(parseResolution('4x4')).toBeNull();
    expect(parseResolution('99999x720')).toBeNull();
  });

  it('resolves the animation style (grow by default)', () => {
    expect(resolveAnimationSettings({}).style).toBe('grow');
    expect(resolveAnimationSettings({ style: 'flyin' }).style).toBe('flyin');
    expect(resolveAnimationSettings({ style: 'bogus' as never }).style).toBe('grow');
  });

  it('clamps settings and falls back on garbage', () => {
    const s = resolveAnimationSettings({ secondsPerPrimitive: NaN, elevation: 500, fps: 17, holdSeconds: -3, width: 100.4 });
    expect(s.secondsPerPrimitive).toBe(DEFAULT_ANIMATION_SETTINGS.secondsPerPrimitive);
    expect(s.elevation).toBe(85);
    expect(s.fps).toBe(30);
    expect(s.holdSeconds).toBe(0);
    expect(s.width).toBe(100);
  });

  it('plans frame counts from seconds and fps', () => {
    const s = resolveAnimationSettings({ secondsPerPrimitive: 0.5, holdSeconds: 0.2, finalHoldSeconds: 1, fps: 24 });
    const p = planAnimation(s, 4);
    expect(p.framesPerStep).toBe(12);
    expect(p.frameCount).toBe(4 * (12 + Math.round(0.2 * 24)) + 24);
    expect(p.duration).toBeCloseTo(p.frameCount / 24);
    expect(p.tooLong).toBe(false);
    expect(p.sequencer.frameAt(0).stepIndex).toBe(0);
    expect(p.sequencer.frameAt(p.frameCount - 1)).toMatchObject({ stepIndex: 3, blend: 1 });
  });

  it('spin and elevation come from settings', () => {
    const p = planAnimation(resolveAnimationSettings({ spinDegreesPerSecond: 60, elevation: 30, fps: 30 }), 2, 10);
    expect(p.sequencer.frameAt(0).azimuth).toBe(10);
    expect(p.sequencer.frameAt(30).azimuth).toBeCloseTo(70);
    expect(p.sequencer.frameAt(30).elevation).toBe(30);
  });

  it('flags absurdly long plans', () => {
    const p = planAnimation(resolveAnimationSettings({ secondsPerPrimitive: 30, fps: 60 }), 12);
    expect(p.frameCount).toBeGreaterThan(MAX_FRAMES);
    expect(p.tooLong).toBe(true);
  });

  it('highlights the newest primitive except in the final hold', () => {
    const p = planAnimation(resolveAnimationSettings({ secondsPerPrimitive: 0.1, fps: 30 }), 3);
    const f = p.sequencer.frames();
    expect(newestHighlight(f[0], 3, true)).toBe(0);
    expect(newestHighlight(f[0], 3, false)).toBeNull();
    expect(newestHighlight(f[f.length - 1], 3, true)).toBeNull();
    expect(newestHighlight(f[f.length - 1], 0, true)).toBeNull();
  });

  it('clamps the visible count and formats labels', () => {
    expect(clampVisibleCount(0, 5)).toBe(1);
    expect(clampVisibleCount(9, 5)).toBe(5);
    expect(clampVisibleCount(NaN, 5)).toBe(5);
    expect(clampVisibleCount(2, 0)).toBe(0);
    expect(formatStepLabel(1, 1)).toBe('Showing first 1 of 1 primitive');
    expect(formatStepLabel(2, 6)).toBe('Showing first 2 of 6 primitives');
    expect(outputFilename('a', 'webm', { width: 640, height: 360, fps: 24 })).toBe('a-640x360-24fps.webm');
  });

  it('shortens per-primitive timing for large builds', () => {
    expect(suggestedTiming(4)).toEqual({ secondsPerPrimitive: 1, holdSeconds: 0.3, primitivesPerStep: 1 });
    let last = Infinity;
    for (const n of [12, 16, 24, 32]) {
      const t = suggestedTiming(n);
      const build = n * (t.secondsPerPrimitive + t.holdSeconds);
      expect(build).toBeGreaterThan(9);
      expect(build).toBeLessThan(16);
      expect(t.secondsPerPrimitive).toBeLessThan(last);
      last = t.secondsPerPrimitive;
      const plan = planAnimation(resolveAnimationSettings({ ...t }), n);
      expect(plan.tooLong).toBe(false);
      expect(plan.duration).toBeLessThan(20);
    }
  });

  it('batches large builds so 100-300 primitives build up in about 12 s', () => {
    for (const n of [24, 48]) expect(suggestedTiming(n).primitivesPerStep).toBe(1);
    expect(suggestedTiming(MAX_SINGLE_STEPS + 1).primitivesPerStep).toBeGreaterThan(1);
    for (const n of [49, 100, 150, 200, 300, 1000]) {
      const t = suggestedTiming(n);
      const plan = planAnimation(resolveAnimationSettings({ ...t }), n);
      expect(plan.primitivesPerStep).toBe(t.primitivesPerStep);
      expect(plan.stepCount).toBe(Math.ceil(n / t.primitivesPerStep));
      expect(plan.stepCount).toBeLessThanOrEqual(50);
      const build = plan.stepCount * (t.secondsPerPrimitive + t.holdSeconds);
      expect(build).toBeGreaterThan(9);
      expect(build).toBeLessThan(16);
      expect(plan.tooLong).toBe(false);
      expect(plan.duration).toBeLessThan(20);
      // every primitive grows in exactly once, in order, and the last frame shows all of them
      const seen: number[] = [];
      for (let k = 0; k < plan.stepCount; k++) {
        const r = stepPrimitives(k, plan.primitivesPerStep, n);
        for (let i = r.first; i <= r.last; i++) seen.push(i);
      }
      expect(seen).toEqual(Array.from({ length: n }, (_, i) => i));
      const lastFrame = plan.sequencer.frameAt(plan.frameCount - 1);
      expect(stepPrimitives(lastFrame.stepIndex, plan.primitivesPerStep, n).last).toBe(n - 1);
      expect(newestRange(lastFrame, n, true, plan.primitivesPerStep)).toBeNull();
    }
    expect(suggestedTiming(300)).toEqual({ secondsPerPrimitive: 0.3, holdSeconds: 0.05, primitivesPerStep: 8 });
  });

  it('newest range and step primitives', () => {
    const f = { index: 0, time: 0, stepIndex: 2, blend: 0.5, azimuth: 0, elevation: 0 };
    expect(newestRange(f, 300, true, 8)).toEqual({ first: 16, last: 23 });
    expect(newestRange(f, 300, false, 8)).toBeNull();
    expect(newestRange(f, 5, true, 1)).toEqual({ first: 2, last: 2 });
    expect(stepPrimitives(37, 8, 300)).toEqual({ first: 296, last: 299 });
    expect(stepPrimitives(99, 8, 300)).toEqual({ first: 299, last: 299 });
    expect(resolveAnimationSettings({ primitivesPerStep: 0 }).primitivesPerStep).toBe(1);
    expect(resolveAnimationSettings({ primitivesPerStep: 7.4 }).primitivesPerStep).toBe(7);
    expect(resolveAnimationSettings({ primitivesPerStep: NaN }).primitivesPerStep).toBe(1);
  });

  it('frame applier: batched steps load the prefix program through the batch and grow / highlight the batch', async () => {
    const { makeFrameApplier } = await import('../src/ui/fit-view');
    const calls: string[] = [];
    const view = {
      setProgram: (p: Float32Array) => calls.push(`program ${p[0]}`),
      setHighlight: (i: number | null, last?: number) => calls.push(`hl ${i} ${last}`),
      setGrow: (i: number | null, a: number, last?: number) => calls.push(`grow ${i} ${a} ${last}`),
      setCamera: () => {},
      render: () => {},
    };
    const programs = Array.from({ length: 20 }, (_, i) => Float32Array.of(i));
    const apply = makeFrameApplier(view as never, programs, true, 8);
    apply({ index: 0, time: 0, stepIndex: 1, blend: 0.25, azimuth: 0, elevation: 0 });
    apply({ index: 1, time: 0, stepIndex: 1, blend: 0.5, azimuth: 0, elevation: 0 });
    apply({ index: 2, time: 0, stepIndex: 2, blend: 1, azimuth: 0, elevation: 0 });
    expect(calls).toEqual([
      'program 15', 'hl 8 15', 'grow 8 0.25 15',
      'hl 8 15', 'grow 8 0.5 15',
      'program 19', 'hl null undefined', 'grow 16 1 19',
    ]);
  });
});
