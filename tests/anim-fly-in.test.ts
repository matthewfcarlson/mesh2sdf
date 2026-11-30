import { describe, expect, it } from 'vitest';
import { enteredCount, flyInHighlight, flyInRayBounds, formatFlyInSummary, planFlyIn, type FlyInPlan } from '../src/anim/fly-in';
import { programAtFrame, simulate, sphereOffscreen, spinCameraAt, treeAtFrame } from '../src/anim/physics';
import { PRESET_NAMES } from '../src/anim/presets';
import { resolveAnimationSettings, suggestedTiming, formatDuration, type AnimationSettings } from '../src/ui/animation-plan';
import { makeFlyInApplier, type FlyInTarget } from '../src/ui/fit-view';
import {
  buildSteps, encodeSteps, evaluateRPN, evaluateTree, rotateAxisAngle, smoothUnion, sphere, box, cylinder, translate,
  union, subtract, type SdfNode, type EncodedRPN,
} from '../src/rpn';
import type { BoundingBox } from '../src/mesh/types';

function chain(n: number, smooth = true): SdfNode {
  let t: SdfNode | null = null;
  for (let i = 0; i < n; i++) {
    const a = i * 2.399963;
    const base: SdfNode = i % 3 === 0 ? sphere(0.25 + 0.02 * (i % 5)) : i % 3 === 1 ? box(0.2, 0.3, 0.15) : cylinder(0.15, 0.3);
    const rot = rotateAxisAngle(base, 0.3, 1, 0.2, a);
    const leaf = translate(rot, Math.cos(a) * (0.3 + 0.01 * i), 0.4 * Math.sin(a * 0.7), Math.sin(a) * (0.3 + 0.01 * i));
    t = t ? (smooth ? smoothUnion(t, leaf, 0.15) : i % 4 === 3 ? subtract(t, leaf) : union(t, leaf)) : leaf;
  }
  return t!;
}

const BOUNDS: BoundingBox = { min: { x: -1.2, y: -1.2, z: -1.2 }, max: { x: 1.2, y: 1.2, z: 1.2 } };
const FRAMING = { target: [0, 0, 0] as [number, number, number], radius: 1 };
const CAMERA = { azimuth: 35, distance: 4, fov: 35 };

function settingsFor(n: number, extra: Partial<AnimationSettings> = {}): AnimationSettings {
  return resolveAnimationSettings({ style: 'flyin', ...suggestedTiming(n), fps: 30, width: 640, height: 360, ...extra });
}

function plan(n: number, seed = 1, preset = 'Rain', extra: Partial<AnimationSettings> = {}, tree = chain(n)): { plan: FlyInPlan; steps: ReturnType<typeof buildSteps> } {
  const steps = buildSteps(tree);
  return { steps, plan: planFlyIn(settingsFor(n, extra), steps, { preset, seed }, FRAMING, CAMERA, BOUNDS) };
}

/** Records every view call; snapshots the program data of each frame. */
function fakeView() {
  const frames: { data: Float32Array | null; bounds: BoundingBox | undefined; azimuth: number | undefined; hl: number | null }[] = [];
  let cur: { data: Float32Array | null; bounds: BoundingBox | undefined } = { data: null, bounds: undefined };
  let az: number | undefined, hl: number | null = null;
  const view: FlyInTarget = {
    setProgram(p: EncodedRPN | Float32Array | null, b?: BoundingBox) {
      const data = p === null ? null : p instanceof Float32Array ? p : p.data.subarray(0, p.count * 8);
      cur = { data: data ? data.slice() : null, bounds: b };
    },
    setGrow() {},
    setHighlight(i: number | null) { hl = i; },
    setCamera(c) { az = c.azimuth; },
    render() { frames.push({ ...cur, azimuth: az, hl }); },
  } as FlyInTarget;
  return { view, frames };
}

describe('fly-in plan', () => {
  it('launches in groups of primitivesPerStep, one group per step period', () => {
    const { plan: p } = plan(300);
    const s = settingsFor(300);
    expect(s.primitivesPerStep).toBeGreaterThan(1);
    const lt = p.trajectory.launchTime;
    const b = p.batchSize;
    expect(b).toBe(s.primitivesPerStep);
    for (let i = 0; i < 300; i++) expect(lt[i]).toBe(lt[i - (i % b)]);
    const period = s.secondsPerPrimitive + s.holdSeconds;
    const gaps: number[] = [];
    for (let g = b; g < 300; g += b) gaps.push(lt[g] - lt[g - b]);
    const mean = gaps.reduce((a, x) => a + x, 0) / gaps.length;
    expect(mean).toBeGreaterThan(period * 0.8);
    expect(mean).toBeLessThan(period * 1.2);
    // batching keeps a 300-primitive build short (vs ~90 s one at a time)
    expect(p.duration).toBeLessThan(30);
    expect(p.groupCount).toBe(Math.ceil(300 / b));
    expect(formatFlyInSummary(p, formatDuration)).toContain(`launch groups of ${b}`);
  });

  it('starts every piece off-screen for the camera at its launch, with no overlapping starts in a group', () => {
    for (const preset of PRESET_NAMES) {
      const { plan: p } = plan(60, 3, preset);
      const tr = p.trajectory, spin = tr.config.spin!;
      expect(spin).not.toBeNull();
      for (let i = 0; i < tr.count; i++) {
        const c = tr.leaves[i].centre, o = tr.startOffset[i];
        const at: [number, number, number] = [c[0] + o[0], c[1] + o[1], c[2] + o[2]];
        expect(sphereOffscreen(spinCameraAt(spin, tr.launchTime[i]), at, tr.leaves[i].radius)).toBe(true);
        // pairwise disjoint launch spheres within the group
        const g0 = i - (i % p.batchSize);
        for (let j = g0; j < i; j++) {
          const cj = tr.leaves[j].centre, oj = tr.startOffset[j];
          const d = Math.hypot(cj[0] + oj[0] - at[0], cj[1] + oj[1] - at[1], cj[2] + oj[2] - at[2]);
          expect(d).toBeGreaterThanOrEqual(tr.leaves[i].radius + tr.leaves[j].radius);
        }
      }
    }
  });

  it('ray bounds contain the launch spheres and keep the ground side', () => {
    const { plan: p } = plan(60);
    const rb = p.rayBounds, tr = p.trajectory;
    expect(rb.min.y).toBe(BOUNDS.min.y);
    for (let i = 0; i < tr.count; i++) {
      const c = tr.leaves[i].centre, o = tr.startOffset[i], r = tr.leaves[i].radius;
      const q = [c[0] + o[0], c[1] + o[1], c[2] + o[2]];
      if (Math.hypot(q[0], q[2]) < 9) {
        expect(q[0] - r).toBeGreaterThanOrEqual(rb.min.x);
        expect(q[0] + r).toBeLessThanOrEqual(rb.max.x);
        expect(q[2] + r).toBeLessThanOrEqual(rb.max.z);
      }
    }
    // centred on the fitting volume in x/z (the ground shadow fades about its centre)
    expect((rb.min.x + rb.max.x) / 2).toBeCloseTo(0, 12);
    expect((rb.min.z + rb.max.z) / 2).toBeCloseTo(0, 12);
    expect(flyInRayBounds(tr, BOUNDS, 2).max.x).toBeLessThanOrEqual(2 * tr.sceneRadius + 1e-12);
  });

  it('converges to the fitted transforms exactly on the last frame', () => {
    for (const preset of PRESET_NAMES) {
      for (const tree of [chain(40), chain(40, false)]) {
        const { plan: p, steps } = plan(40, 5, preset, {}, tree);
        const last = p.frameCount - 1;
        expect(p.frameTime(last)).toBe(p.simDuration);
        const fs = p.trajectory.frameState(p.frameTime(last));
        expect(fs.started).toBe(40);
        for (let i = 0; i < 40; i++) {
          expect([fs.offset[3 * i], fs.offset[3 * i + 1], fs.offset[3 * i + 2]]).toEqual([0, 0, 0]);
          expect([fs.quat[4 * i], fs.quat[4 * i + 1], fs.quat[4 * i + 2], fs.quat[4 * i + 3]]).toEqual([0, 0, 0, 1]);
          expect(fs.scale[i]).toBe(1);
          expect(fs.kMul[i]).toBe(1);
        }
        // the physics program at rest evaluates bit-identically to the fitted tree
        const t = treeAtFrame(steps, fs);
        for (let k = 0; k < 40; k++) {
          const q: [number, number, number] = [Math.sin(k) * 1.1, Math.cos(k * 1.3), Math.sin(k * 0.7 + 2)];
          expect(evaluateTree(t, q)).toBe(evaluateTree(tree, q));
        }
        // and the applier draws the exact fitted program in the fitting volume
        const programs = encodeSteps(steps);
        const { view, frames } = fakeView();
        makeFlyInApplier(view, steps, programs, p, true)(last);
        const fin = frames[0];
        expect(fin.bounds).toBe(BOUNDS);
        expect(Array.from(fin.data!)).toEqual(Array.from(programs[39].data.subarray(0, programs[39].count * 8)));
        expect(fin.hl).toBeNull();
      }
    }
  });

  it('is deterministic by seed', () => {
    const a = plan(30, 9).plan, b = plan(30, 9).plan, c = plan(30, 10).plan;
    expect(a.frameCount).toBe(b.frameCount);
    for (let i = 0; i < a.frameCount; i += 7) {
      const fa = a.trajectory.frameState(a.frameTime(i)), fb = b.trajectory.frameState(b.frameTime(i));
      expect(Array.from(fa.offset)).toEqual(Array.from(fb.offset));
      expect(Array.from(fa.quat)).toEqual(Array.from(fb.quat));
      expect(Array.from(fa.kMul)).toEqual(Array.from(fb.kMul));
    }
    expect(Array.from(a.trajectory.startOffset.flat())).not.toEqual(Array.from(c.trajectory.startOffset.flat()));
  });

  it('renders the same frames however the exporter steps through them', () => {
    const { plan: p, steps } = plan(24, 2, 'Gooey blobs');
    const programs = encodeSteps(steps);
    const seq = fakeView();
    const applySeq = makeFlyInApplier(seq.view, steps, programs, p, true);
    for (let i = 0; i < p.frameCount; i++) applySeq(i);
    // reversed, shuffled and repeated frame requests with a fresh applier give the same pixels in
    const other = fakeView();
    const applyOther = makeFlyInApplier(other.view, steps, programs, p, true);
    const order: number[] = [];
    for (let i = p.frameCount - 1; i >= 0; i -= 3) order.push(i);
    for (let i = 0; i < p.frameCount; i += 5) order.push(i, i);
    for (const i of order) applyOther(i);
    order.forEach((i, k) => {
      const A = seq.frames[i], B = other.frames[k];
      expect(B.azimuth).toBe(A.azimuth);
      expect(B.hl).toBe(A.hl);
      expect(B.bounds).toBe(A.bounds);
      expect(B.data === null ? null : Array.from(B.data)).toEqual(A.data === null ? null : Array.from(A.data));
    });
    // the in-place fast path equals a fresh encode of the frame
    for (let i = 0; i < p.frameCount - 1; i += 4) {
      const fs = p.trajectory.frameState(p.frameTime(i));
      const k = enteredCount(p.trajectory, fs);
      if (k < 1) { expect(seq.frames[i].data).toBeNull(); continue; }
      const fresh = programAtFrame(steps, { ...fs, started: k });
      expect(Array.from(seq.frames[i].data!)).toEqual(Array.from(fresh.data.subarray(0, fresh.count * 8)));
      expect(seq.frames[i].bounds).toBe(p.rayBounds);
    }
    // 60 fps frame 2k shows the same instant as 30 fps frame k (same trajectory)
    const p60 = planFlyIn(settingsFor(24, { fps: 60 }), steps, { preset: 'Gooey blobs', seed: 2 }, FRAMING, CAMERA, BOUNDS);
    for (let k = 0; k < p.frameCount - 1; k += 6) {
      expect(p60.frameTime(2 * k)).toBeCloseTo(p.frameTime(k), 12);
      expect(Array.from(p60.trajectory.frameState(p60.frameTime(2 * k)).offset))
        .toEqual(Array.from(p.trajectory.frameState(p.frameTime(k)).offset));
    }
  });

  it('camera spins from the current azimuth and highlights the newest flying group', () => {
    const { plan: p } = plan(100, 1, 'Magnetic');
    expect(p.cameraAt(0).azimuth).toBe(CAMERA.azimuth);
    expect(p.cameraAt(2).azimuth).toBeCloseTo(CAMERA.azimuth + 2 * p.spinDegreesPerSecond, 12);
    const tr = p.trajectory, b = p.batchSize;
    const g = 3 * b;
    const fs = tr.frameState(tr.launchTime[g] + 0.01);
    expect(flyInHighlight(fs, b, true)).toEqual({ first: g, last: Math.min(fs.started - 1, g + b - 1) });
    expect(flyInHighlight(fs, b, false)).toBeNull();
    expect(flyInHighlight(tr.frameState(tr.duration), b, true)).toBeNull();
  });

  it('final settle hold follows the panel setting', () => {
    const steps = buildSteps(chain(10));
    const short = planFlyIn(settingsFor(10, { finalHoldSeconds: 0.5 }), steps, { preset: 'Rain', seed: 1 }, FRAMING, CAMERA, BOUNDS);
    const long = planFlyIn(settingsFor(10, { finalHoldSeconds: 3 }), steps, { preset: 'Rain', seed: 1 }, FRAMING, CAMERA, BOUNDS);
    expect(long.simDuration - short.simDuration).toBeGreaterThan(1);
    // still evaluates finite mid-flight
    const fs = short.trajectory.frameState(short.simDuration * 0.4);
    expect(Number.isFinite(evaluateRPN(programAtFrame(steps, fs), [0.1, 0.2, 0.3]))).toBe(true);
    expect(simulate({}, steps, 1).config.batchSize).toBe(1);
  });
});

describe('enteredCount', () => {
  it('is 0 at frame 0 (launches are off-screen, no stray shadow) and n at rest', () => {
    for (const n of [12, 40]) {
      const { plan: p } = plan(n);
      const tr = p.trajectory;
      expect(enteredCount(tr, tr.frameState(0))).toBe(0);
      expect(enteredCount(tr, tr.frameState(p.simDuration))).toBe(n);
    }
  });
  it('never exceeds the launched count and reaches n by the end', () => {
    const { plan: p } = plan(24);
    const tr = p.trajectory;
    for (let i = 0; i < p.frameCount; i += 7) {
      const fs = tr.frameState(p.frameTime(i));
      expect(enteredCount(tr, fs)).toBeLessThanOrEqual(Math.floor(fs.started));
    }
  });
});
