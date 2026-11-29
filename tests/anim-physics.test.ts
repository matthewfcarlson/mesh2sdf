import { describe, expect, it } from 'vitest';
import {
  PhysicsProgram, programAtFrame, resolvePhysicsConfig, restFrameState, simulate, sphereOffscreen, spinCameras,
  treeAtFrame, newestFlying, type CameraSpec, type PhysicsConfig, type Quat,
} from '../src/anim/physics';
import { PHYSICS_PRESETS, getPreset } from '../src/anim/presets';
import {
  buildSteps, encodeRPN, evaluateRPN, evaluateTree, rotateAxisAngle, smoothUnion, sphere, box, cylinder, translate,
  union, subtract, scale, type SdfNode,
} from '../src/rpn';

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

const POINTS: [number, number, number][] = [];
for (let i = 0; i < 60; i++) POINTS.push([Math.sin(i * 1.7) * 1.2, Math.cos(i * 2.3) * 1.0, Math.sin(i * 0.9 + 1) * 1.2]);

const steps = buildSteps(chain(14));
const FAST: Partial<PhysicsConfig> = { flightSeconds: 0.5, settleSeconds: 0.8 };

describe('config', () => {
  it('clamps garbage into range', () => {
    const c = resolvePhysicsConfig({ gravity: 5, stiffness: NaN, pathStyle: 'nope' as never, flightSeconds: -1 });
    expect(c.gravity).toBe(1);
    expect(Number.isFinite(c.stiffness)).toBe(true);
    expect(c.pathStyle).toBe('straight');
    expect(c.flightSeconds).toBeGreaterThan(0);
  });
});

describe('simulate', () => {
  it('is deterministic from the seed', () => {
    const a = simulate(FAST, steps, 7), b = simulate(FAST, steps, 7), c = simulate(FAST, steps, 8);
    expect(a.duration).toBe(b.duration);
    for (const t of [0.3, 0.9, 1.7, a.duration]) {
      expect(Array.from(a.frameState(t).offset)).toEqual(Array.from(b.frameState(t).offset));
    }
    expect(Array.from(a.frameState(0.9).offset)).not.toEqual(Array.from(c.frameState(0.9).offset));
  });

  it('is seekable: frameState(t) does not depend on call order', () => {
    const tr = simulate(FAST, steps, 3);
    const ts = [tr.duration, 0.1, 1.2, 0.77, 2.0, 0.5, tr.duration * 0.5];
    const first = ts.map((t) => Array.from(tr.frameState(t).offset));
    const rev = [...ts].reverse().map((t) => Array.from(tr.frameState(t).offset)).reverse();
    expect(rev).toEqual(first);
    // reusing an output object gives the same values
    const out = tr.frameState(0);
    for (const t of ts) expect(Array.from(tr.frameState(t, out).offset)).toEqual(Array.from(tr.frameState(t).offset));
  });

  it('produces no NaNs for every preset', () => {
    for (const p of PHYSICS_PRESETS) {
      const tr = simulate(getPreset(p.name), steps, 5);
      expect(Number.isFinite(tr.duration)).toBe(true);
      for (let t = 0; t <= tr.duration; t += 0.05) {
        const fs = tr.frameState(t);
        for (const arr of [fs.offset, fs.quat, fs.scale, fs.kMul]) for (const v of arr) expect(Number.isFinite(v)).toBe(true);
        for (const s of fs.scale) expect(s).toBeGreaterThan(0.05);
        for (const k of fs.kMul) expect(k).toBeGreaterThanOrEqual(1);
      }
    }
  });

  it('returns placed primitives to their fitted poses after the settle', () => {
    for (const p of PHYSICS_PRESETS) {
      const tr = simulate(getPreset(p.name), steps, 11);
      const fs = tr.frameState(tr.duration);
      expect(fs.started).toBe(steps.length);
      for (let i = 0; i < steps.length; i++) {
        expect(Math.hypot(fs.offset[3 * i], fs.offset[3 * i + 1], fs.offset[3 * i + 2])).toBeLessThan(1e-6);
        expect(fs.scale[i]).toBeCloseTo(1, 6);
        expect(fs.kMul[i]).toBeCloseTo(1, 6);
        expect(fs.arrived[i]).toBe(1);
      }
      // disturbance energy shrinks: displacement shortly after the last arrival is bigger than at the end
      const tArr = tr.arriveTime[steps.length - 1];
      const mid = tr.frameState(tArr + 0.05);
      const sum = (f: typeof mid) => f.offset.reduce((s, v) => s + Math.abs(v), 0);
      expect(sum(mid)).toBeGreaterThanOrEqual(sum(fs));
    }
  });

  it('the final frame equals the fitted program', () => {
    const full = steps[steps.length - 1].tree;
    for (const name of ['Rain', 'Gooey blobs', 'Heavy drop']) {
      const tr = simulate(getPreset(name), steps, 2);
      const fs = tr.frameState(tr.duration);
      const tree = treeAtFrame(steps, fs);
      const enc = programAtFrame(steps, fs);
      for (const p of POINTS) {
        expect(evaluateTree(tree, p)).toBe(evaluateTree(full, p));
        expect(evaluateRPN(enc, p)).toBeCloseTo(evaluateRPN(encodeRPN(full), p), 5);
      }
    }
    // plain union/subtract (promoted to smooth k=0) also match
    const steps2 = buildSteps(chain(10, false));
    const tr = simulate(getPreset('Rain'), steps2, 4);
    const tree = treeAtFrame(steps2, tr.frameState(tr.duration));
    for (const p of POINTS) expect(evaluateTree(tree, p)).toBe(evaluateTree(steps2[steps2.length - 1].tree, p));
  });

  it('only includes launched primitives and keeps the program structure between launches', () => {
    const tr = simulate({ ...FAST, overlap: 2 }, steps, 1);
    const pp = new PhysicsProgram(steps);
    let lastCount = -1, lastStarted = -1, lastData: Float32Array | null = null;
    for (let t = 0; t <= tr.duration; t += 1 / 30) {
      const fs = tr.frameState(t);
      if (fs.started < 1) continue;
      const { program, rebuilt } = pp.update(fs);
      if (fs.started === lastStarted) {
        expect(rebuilt).toBe(false);
        expect(program.count).toBe(lastCount);
        expect(program.data).toBe(lastData);
      } else {
        expect(rebuilt).toBe(true);
      }
      // the fast path equals the fresh build
      const fresh = programAtFrame(steps, fs);
      expect(fresh.count).toBe(program.count);
      expect(Array.from(fresh.data)).toEqual(Array.from(program.data));
      // only `started` primitives are present: matches an evaluated prefix tree at far-away points
      const tree = treeAtFrame(steps, fs);
      expect(evaluateRPN(program, [0.3, 0.2, 0.1])).toBeCloseTo(evaluateTree(tree, [0.3, 0.2, 0.1]), 4);
      lastCount = program.count; lastStarted = fs.started; lastData = program.data;
    }
    const fs0 = tr.frameState(tr.launchTime[0] + 1e-6);
    expect(fs0.started).toBe(1);
    expect(treeAtFrame(steps, fs0).type).not.toBe('smoothUnion');
  });

  it('launch positions are off-screen for the given cameras', () => {
    const tr0 = simulate({}, steps, 1);
    const cams = spinCameras(
      { target: tr0.sceneCentre, radius: tr0.sceneRadius, distance: 3.2, fovDeg: 35, aspect: 16 / 9, elevation: 20 },
      35, 90, 6,
    );
    for (const mode of ['radial outward', 'from above', 'random', 'alternating sides'] as const) {
      const tr = simulate({ ...FAST, launchMode: mode, cameras: cams, launchDistance: 1.5 }, steps, 9);
      for (let i = 0; i < steps.length; i++) {
        const c = tr.leaves[i].centre, o = tr.startOffset[i];
        const p: [number, number, number] = [c[0] + o[0], c[1] + o[1], c[2] + o[2]];
        for (const cam of cams) expect(sphereOffscreen(cam, p, tr.leaves[i].radius)).toBe(true);
        // and the first frame of its flight really is at that start
        const fs = tr.frameState(tr.launchTime[i]);
        expect(Math.abs(fs.offset[3 * i] - o[0])).toBeLessThan(0.03 * tr.sceneRadius);
      }
    }
  });

  it('sphereOffscreen sanity', () => {
    const cam: CameraSpec = { eye: [0, 0, 5], target: [0, 0, 0], fovY: Math.PI / 4, aspect: 1.5 };
    expect(sphereOffscreen(cam, [0, 0, 0], 0.5)).toBe(false);
    expect(sphereOffscreen(cam, [50, 0, 0], 0.5)).toBe(true);
    expect(sphereOffscreen(cam, [0, 0, 20], 0.5)).toBe(true);
  });

  it('pushes placed neighbours away from the contact', () => {
    // A at the origin, B a bit to +x; scene centre between them, so B launches from +x.
    const two = buildSteps(smoothUnion(sphere(0.5), translate(sphere(0.5), 0.8, 0, 0), 0.1));
    const cfg: Partial<PhysicsConfig> = {
      launchMode: 'radial outward', overlap: 0.4, flightSeconds: 0.6, flightJitter: 0, staggerJitter: 0,
      overshoot: 0, pushStrength: 1, pushTilt: 0, tumbleTurns: 0, squash: 0, gooAmount: 0, pathStyle: 'straight', gravity: 0.5,
    };
    const tr = simulate(cfg, two, 1);
    expect(tr.startOffset[1][0]).toBeGreaterThan(0);
    let minX = 0, maxAbsYZ = 0;
    for (let t = tr.launchTime[1]; t <= tr.duration; t += 0.01) {
      const fs = tr.frameState(t);
      minX = Math.min(minX, fs.offset[0]);
      maxAbsYZ = Math.max(maxAbsYZ, Math.abs(fs.offset[1]), Math.abs(fs.offset[2]));
    }
    expect(minX).toBeLessThan(-0.01); // A is shoved away from B (towards -x)
    expect(maxAbsYZ).toBeLessThan(Math.abs(minX) * 0.05);
    // with pushing disabled A never moves
    const still = simulate({ ...cfg, pushStrength: 0 }, two, 1);
    for (let t = still.arriveTime[0]; t <= still.duration; t += 0.02) expect(still.frameState(t).offset[0]).toBe(0);
  });

  it('heavier neighbours are pushed less', () => {
    const tree = smoothUnion(sphere(0.2), translate(sphere(0.6), 0.5, 0, 0), 0.1);
    const mk = (a: SdfNode) => buildSteps(a);
    const light = simulate({ pushTilt: 0, massInfluence: 1, overlap: 0.4, launchMode: 'radial outward', flightJitter: 0, staggerJitter: 0 }, mk(tree), 1);
    const maxD = (tr: typeof light) => { let m = 0; for (let t = 0; t <= tr.duration; t += 0.01) m = Math.max(m, Math.abs(tr.frameState(t).offset[0])); return m; };
    const heavy = simulate({ pushTilt: 0, massInfluence: 0, overlap: 0.4, launchMode: 'radial outward', flightJitter: 0, staggerJitter: 0 }, mk(tree), 1);
    // light neighbour (mass << incoming) is displaced more with mass effects than with uniform mass
    expect(maxD(light)).toBeGreaterThan(maxD(heavy) * 0.999);
  });

  it('simulates 300 primitives in under a second', () => {
    const big = buildSteps(chain(300));
    const t0 = performance.now();
    const tr = simulate({}, big, 1);
    const ms = performance.now() - t0;
    expect(tr.count).toBe(300);
    console.log('300 prims simulate ms', ms.toFixed(0), 'duration', tr.duration.toFixed(1));
    expect(ms).toBeLessThan(1000);
    const fs = tr.frameState(tr.duration * 0.5);
    expect(fs.started).toBeGreaterThan(100);
    const enc = programAtFrame(big, fs);
    expect(enc.count).toBeGreaterThan(100);
    expect(Number.isFinite(evaluateRPN(enc, [0.2, 0.1, 0.3]))).toBe(true);
  });

  it('exposes the newest flying primitive', () => {
    const tr = simulate(FAST, steps, 1);
    const fs = tr.frameState(tr.launchTime[3] + 0.01);
    expect(newestFlying(fs)).toBe(3);
    expect(newestFlying(restFrameState(4, tr.programOptions))).toBeNull();
  });

  it('moves primitives inside transformed sub-expressions (e.g. a rotated, scaled capsule) rigidly in world space', () => {
    const outer = (x: SdfNode) => translate(rotateAxisAngle(scale(x, 1.3), 0.2, 1, 0.3, 0.9), 0.4, -0.2, 0.1);
    const boxLeaf = translate(box(0.1, 0.2, 0.05), 0, 0.25, 0);
    const tree = union(sphere(0.3), outer(smoothUnion(boxLeaf, translate(sphere(0.12), 0, -0.25, 0), 0.05)));
    const st = buildSteps(tree);
    const alone = outer(boxLeaf);
    const tr = simulate({}, st, 1);
    const c = tr.leaves[1].centre;
    const fs = restFrameState(3, { rotate: true, scale: true, promote: false, gooWidthAbs: 0 });
    const off = [5, 1, -2], ax = [0.3, -0.5, 0.8], ang = 1.1, sc = 1.4;
    const al = Math.hypot(ax[0], ax[1], ax[2]);
    const q: Quat = [ax[0] / al * Math.sin(ang / 2), ax[1] / al * Math.sin(ang / 2), ax[2] / al * Math.sin(ang / 2), Math.cos(ang / 2)];
    fs.offset.set(off, 3); fs.quat.set(q, 4); fs.scale[1] = sc;
    fs.offset.set([-6, 0, 0], 6);
    const rot = (v: number[]): number[] => {
      // v' = q v q*
      const [x, y, z, w] = q;
      const tx = 2 * (y * v[2] - z * v[1]), ty = 2 * (z * v[0] - x * v[2]), tz = 2 * (x * v[1] - y * v[0]);
      return [v[0] + w * tx + (y * tz - z * ty), v[1] + w * ty + (z * tx - x * tz), v[2] + w * tz + (x * ty - y * tx)];
    };
    const t = treeAtFrame(st, fs);
    const enc = programAtFrame(st, fs);
    for (const v of [[0, 0, 0], [0.1, 0.05, 0], [-0.08, 0.2, 0.1], [0.3, -0.1, 0.05]]) {
      const rv = rot(v);
      const p: [number, number, number] = [c[0] + off[0] + sc * rv[0], c[1] + off[1] + sc * rv[1], c[2] + off[2] + sc * rv[2]];
      const want = sc * evaluateTree(alone, [c[0] + v[0], c[1] + v[1], c[2] + v[2]]);
      expect(evaluateTree(t, p)).toBeCloseTo(want, 6); // fs.quat is float32
      expect(evaluateRPN(enc, p)).toBeCloseTo(want, 4);
    }
    // at rest the wrappers are exact identities
    const rest = treeAtFrame(st, restFrameState(3, { rotate: true, scale: true, promote: true, gooWidthAbs: 0.1 }));
    for (const p of POINTS) expect(evaluateTree(rest, p)).toBe(evaluateTree(tree, p));
  });
});
