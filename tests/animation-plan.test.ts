import { describe, expect, it } from 'vitest';
import {
  DEFAULT_ANIMATION_SETTINGS, MAX_FRAMES, clampVisibleCount, formatStepLabel, newestHighlight, outputFilename,
  parseResolution, planAnimation, resolveAnimationSettings, suggestedTiming,
} from '../src/ui/animation-plan';

describe('animation plan', () => {
  it('parses resolutions', () => {
    expect(parseResolution('1280x720')).toEqual({ width: 1280, height: 720 });
    expect(parseResolution(' 640 × 360 ')).toEqual({ width: 640, height: 360 });
    expect(parseResolution('abc')).toBeNull();
    expect(parseResolution('4x4')).toBeNull();
    expect(parseResolution('99999x720')).toBeNull();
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
    expect(suggestedTiming(4)).toEqual({ secondsPerPrimitive: 1, holdSeconds: 0.3 });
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
});
