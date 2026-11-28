import { describe, expect, it } from 'vitest';
import { EASINGS, FrameSequencer, frameName, pickVideoMimeType } from '../src/viz/recorder';

describe('FrameSequencer', () => {
  it('counts frames from steps, transitions and holds', () => {
    const s = new FrameSequencer({ steps: 3, framesPerStep: 10, fps: 20, holdSeconds: 0.25, finalHoldSeconds: 1, leadInSeconds: 0.5 });
    expect(s.holdFrames).toBe(5);
    expect(s.leadInFrames).toBe(10);
    expect(s.finalHoldFrames).toBe(20);
    expect(s.frameCount).toBe(10 + 3 * 15 + 20);
    expect(s.duration).toBeCloseTo(s.frameCount / 20);
    expect(s.frames()).toHaveLength(s.frameCount);
  });

  it('runs blend 0 -> 1 per step, then holds at 1', () => {
    const s = new FrameSequencer({ steps: 2, framesPerStep: 5, holdSeconds: 0, finalHoldSeconds: 0, easing: 'linear', fps: 10 });
    const f = s.frames();
    expect(f.map((x) => x.stepIndex)).toEqual([0, 0, 0, 0, 0, 1, 1, 1, 1, 1]);
    expect(f.map((x) => x.blend)).toEqual([0, 0.25, 0.5, 0.75, 1, 0, 0.25, 0.5, 0.75, 1]);
  });

  it('lead-in shows step 0 at blend 0; holds and final hold at blend 1', () => {
    const s = new FrameSequencer({ steps: 2, framesPerStep: 4, fps: 4, holdSeconds: 0.5, finalHoldSeconds: 1, leadInSeconds: 0.5 });
    const f = s.frames();
    expect(f.slice(0, 2).every((x) => x.stepIndex === 0 && x.blend === 0)).toBe(true);
    // step 0 transition frames 2..5, hold 6..7
    expect(f[5].blend).toBe(1);
    expect(f[6]).toMatchObject({ stepIndex: 0, blend: 1 });
    expect(f[7]).toMatchObject({ stepIndex: 0, blend: 1 });
    expect(f[8]).toMatchObject({ stepIndex: 1, blend: 0 });
    expect(f.at(-1)).toMatchObject({ stepIndex: 1, blend: 1 });
    // blend is monotone within a step
    for (let i = 3; i <= 5; i++) expect(f[i].blend).toBeGreaterThanOrEqual(f[i - 1].blend);
  });

  it('spins by degrees per second', () => {
    const s = new FrameSequencer({ steps: 1, framesPerStep: 30, fps: 30, holdSeconds: 0, finalHoldSeconds: 0, spinDegreesPerSecond: 90, startAzimuth: 10, elevation: 25 });
    expect(s.frameAt(0).azimuth).toBe(10);
    expect(s.frameAt(15).azimuth).toBeCloseTo(10 + 45);
    expect(s.frameAt(15).elevation).toBe(25);
    expect(s.frameAt(15).time).toBeCloseTo(0.5);
  });

  it('total spin loops seamlessly (last frame one step short of a full turn)', () => {
    const s = new FrameSequencer({ steps: 0, fps: 10, finalHoldSeconds: 4, spinTotalDegrees: 360 });
    expect(s.frameCount).toBe(40);
    expect(s.frameAt(0).azimuth).toBe(0);
    expect(s.frameAt(39).azimuth).toBeCloseTo(360 - 9);
    expect(s.frameAt(20).azimuth).toBeCloseTo(180);
    expect(s.frameAt(0)).toMatchObject({ stepIndex: 0, blend: 0 });
  });

  it('elevation wobble is periodic and clamps indices', () => {
    const s = new FrameSequencer({ steps: 1, framesPerStep: 8, fps: 8, holdSeconds: 0, finalHoldSeconds: 0, elevation: 20, elevationWobble: 10 });
    expect(s.frameAt(0).elevation).toBeCloseTo(20);
    expect(s.frameAt(2).elevation).toBeCloseTo(30);
    expect(s.frameAt(-5).index).toBe(0);
    expect(s.frameAt(1e6).index).toBe(s.frameCount - 1);
  });

  it('supports custom and named easings', () => {
    const s = new FrameSequencer({ steps: 1, framesPerStep: 3, holdSeconds: 0, finalHoldSeconds: 0, easing: (t) => t * t });
    expect(s.frames().map((f) => f.blend)).toEqual([0, 0.25, 1]);
    for (const e of Object.values(EASINGS)) {
      expect(e(0)).toBeCloseTo(0);
      expect(e(1)).toBeCloseTo(1);
    }
    expect(EASINGS.easeInOut(0.5)).toBeCloseTo(0.5);
  });

  it('rejects a non-positive fps', () => {
    expect(() => new FrameSequencer({ fps: 0 })).toThrow();
  });
});

describe('recorder helpers', () => {
  it('pads frame names', () => {
    expect(frameName(7, 120)).toBe('frame-007.png');
    expect(frameName(7, 12000)).toBe('frame-00007.png');
  });

  it('picks the first supported mime type, preferring the requested one', () => {
    const ok = (t: string) => t === 'video/webm;codecs=vp8' || t === 'video/mp4';
    expect(pickVideoMimeType(undefined, ok)).toBe('video/webm;codecs=vp8');
    expect(pickVideoMimeType('video/mp4', ok)).toBe('video/mp4');
    expect(pickVideoMimeType(undefined, () => false)).toBeNull();
  });
});
