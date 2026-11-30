/**
 * Physical build-up animation: primitives fly in from off-screen, push the
 * already-placed primitives away (which spring back), and merge with a
 * transient "goo" boost of the smooth-union blend width.
 *
 * Pure, deterministic, DOM- and GPU-free (Node-testable).
 *
 * OVERVIEW
 *   const traj = simulate(config, steps, seed);   // precompute (fixed 240 Hz sub-stepping)
 *   const fs   = traj.frameState(t);              // seekable, order independent
 *   const prog = programAtFrame(steps, fs);       // EncodedRPN (or treeAtFrame -> SdfNode)
 *   // Fast path for playback / recording: structure only changes when a new
 *   // primitive launches, otherwise only floats of the same buffer change.
 *   const pp = new PhysicsProgram(steps);
 *   const { program, rebuilt } = pp.update(fs);   // `program.data` is reused in place
 *
 *   `steps` is the output of buildSteps(tree) (src/rpn/prefix.ts). Primitive i
 *   flies during [launchTime[i], arriveTime[i]]; only primitives whose launch
 *   time has passed are part of the program (the rest are omitted, exactly like
 *   a prefix of the build sequence). Every primitive (already wrapped in its
 *   fitted transforms) is wrapped in extra scopes
 *       translate(t) rotate(q) scale(s)  <fitted chain> <leaf>  (pop pop pop)
 *   whose parameters are chosen so the primitive moves/rotates/pulses about its
 *   own bounding-sphere centre; at rest t = 0, q = identity, s = 1 bit-exactly,
 *   so the final frame evaluates identically to the fitted program. The rotate /
 *   scale wrappers are only emitted when the config uses them (tumble/tilt,
 *   squash/flyScale), so the program structure depends on the config and the
 *   number of launched primitives only. Smooth ops get k * kMul[i] (the op that
 *   introduces primitive i). Plain union/subtract ops are promoted to
 *   smoothUnion/smoothSubtract with k = 0 at rest (identical result) so goo can
 *   widen them (disable with gooWidth = 0).
 *   Extra transform depth: 1..3 scopes per primitive on top of the fitted chain
 *   (MAX_STACK_DEPTH is 16); too deep a chain throws RPNError.
 *
 * INTEGRATION: src/anim/fly-in.ts plans a fly-in for the animation panel
 *   (camera spin, batching, ray volume, frame times) and fit-view.ts's
 *   makeFlyInApplier draws its frames. Launches happen in groups of
 *   `batchSize` primitives (the panel's "primitives per step"), `launchGap`
 *   seconds apart (the panel's step period), so large fits stay short.
 */

import { INSTRUCTION_FLOATS, MAX_STACK_DEPTH, Op } from '../rpn/opcodes';
import { RPNError, type EncodedRPN } from '../rpn/encode';
import { rotateInv } from '../rpn/math';
import type { SdfNode } from '../rpn/tree';
import type { BuildStep } from '../rpn/prefix';

export type V3 = [number, number, number];
export type Quat = [number, number, number, number];

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------

export type PathStyle = 'straight' | 'arc' | 'spiral' | 'ballistic';
export type LaunchMode = 'radial outward' | 'from above' | 'random' | 'alternating sides';
export type MassMode = 'uniform' | 'radius' | 'volume';

export interface CameraSpec {
  eye: V3;
  target: V3;
  /** Vertical field of view in radians. */
  fovY: number;
  /** width / height */
  aspect: number;
  up?: V3;
}

/** A camera orbiting `target` at `degPerSec` (raymarch-cpu OrbitCamera convention). */
export interface SpinSpec {
  target: V3;
  /** Scene radius the distance is measured in. */
  radius: number;
  /** Eye distance in scene radii. */
  distance: number;
  fovDeg: number;
  aspect: number;
  elevation: number;
  /** Azimuth (degrees) at t = 0. */
  azimuth0: number;
  degPerSec: number;
}

export interface PhysicsConfig {
  pathStyle: PathStyle;
  /** Minimum start distance from the final pose, in scene radii (raised until off-screen if cameras are given). */
  launchDistance: number;
  launchMode: LaunchMode;
  /** Seconds from launch to arrival of one primitive. */
  flightSeconds: number;
  /** Relative random variation of the flight time (0..0.9). */
  flightJitter: number;
  /** Average number of primitives in flight at once (launch gap = flight / overlap). */
  overlap: number;
  /** Relative random variation of the gap between launches (0..0.9). */
  staggerJitter: number;
  /** Seconds before the first launch. */
  leadIn: number;
  /** Primitives launched together (one group); groups are `launchGap` apart. */
  batchSize: number;
  /** Seconds between launch groups (0 = flightSeconds / overlap). */
  launchGap: number;

  /** 0 = soft ease-out arrival (floaty), 1 = accelerating fall (speed peaks at impact). */
  gravity: number;
  /** Sideways bulge of the 'arc' path (fraction of the start distance). */
  arcBulge: number;
  /** Turns of the 'spiral' path. */
  spiralTurns: number;
  /** Apex height of the 'ballistic' path in scene radii. */
  arcHeight: number;

  /** Fraction of the arrival velocity kept on impact (the primitive overshoots its pose and springs back). */
  overshoot: number;
  /** Settle spring stiffness (omega^2, 1/s^2). */
  stiffness: number;
  /** Settle spring damping ratio (1 = critical, < 1 underdamped). */
  damping: number;

  /** Contact repulsion strength (velocity kick per unit incoming speed). 0 = no pushing. */
  pushStrength: number;
  /** Extra reach beyond the bounding-sphere contact, in scene radii. */
  pushRange: number;
  /** Contact radius = (r_incoming + r_neighbour) * contactScale. */
  contactScale: number;
  /** Extra one-off kick multiplier at the moment of impact. */
  impactBoost: number;
  /** Kick accumulation rate while in contact (1/s). */
  pushRate: number;
  /** Rotation kick of neighbours (tilt); 0 = none. */
  pushTilt: number;
  /** Soft cap on the displacement of a placed primitive, in scene radii. */
  maxDisplacement: number;

  massMode: MassMode;
  /** Exponent applied to the normalised mass (0 = all equal, 1 = proportional). */
  massInfluence: number;

  /** Initial tumble in turns, easing to the final orientation on arrival (0 = none). */
  tumbleTurns: number;

  /** Peak extra blend factor: k multiplier peaks at 1 + gooAmount (0 = off). */
  gooAmount: number;
  /** Decay rate of the goo boost (1/s). */
  gooDecay: number;
  /** Width given to promoted union/subtract ops at full goo, in scene radii per unit gooAmount boost (0 = never promote). */
  gooWidth: number;

  /** Impact scale pulse amplitude (0 = off). */
  squash: number;
  /** Scale at launch, easing to 1 on arrival (1 = no scaling in flight). */
  flyScale: number;

  /** Hold after the last arrival (the sim runs on until everything is at rest). */
  settleSeconds: number;
  /** Camera(s) the launch points must be off-screen for (e.g. spinCameras()). */
  cameras: CameraSpec[];
  /** Spinning camera: each launch point must be off-screen for the camera at its own launch time (adds to `cameras`). */
  spin: SpinSpec | null;
  /** Launch directions within this cosine of the camera direction are bent sideways (0..1; 1 = off). */
  avoidCameraCone: number;
  /** Trajectory table rate in Hz (rounded so that 240/hz is an integer). */
  sampleHz: number;
  /** Override of the scene radius used for all 'scene radii' units (0 = auto from the primitive bounding spheres; pass view.getFraming().radius). */
  sceneRadius: number;
  /** Override of the model centre (null = auto). */
  sceneCentre: V3 | null;
}

export const DEFAULT_PHYSICS_CONFIG: PhysicsConfig = {
  pathStyle: 'straight',
  launchDistance: 2.5,
  launchMode: 'radial outward',
  flightSeconds: 0.9,
  flightJitter: 0.15,
  overlap: 3,
  staggerJitter: 0.25,
  leadIn: 0.05,
  batchSize: 1,
  launchGap: 0,
  gravity: 0.6,
  arcBulge: 0.35,
  spiralTurns: 1,
  arcHeight: 1,
  overshoot: 0.3,
  stiffness: 110,
  damping: 0.35,
  pushStrength: 0.15,
  pushRange: 0.35,
  contactScale: 0.7,
  impactBoost: 1.5,
  pushRate: 12,
  pushTilt: 0.3,
  maxDisplacement: 0.4,
  massMode: 'volume',
  massInfluence: 0.6,
  tumbleTurns: 0.5,
  gooAmount: 1.5,
  gooDecay: 3,
  gooWidth: 0.12,
  squash: 0.15,
  flyScale: 1,
  settleSeconds: 1.5,
  cameras: [],
  spin: null,
  avoidCameraCone: 0.6,
  sampleHz: 60,
  sceneRadius: 0,
  sceneCentre: null,
};

const clamp = (v: number, lo: number, hi: number) => (v < lo ? lo : v > hi ? hi : v);
const finiteOr = (v: unknown, d: number) => (typeof v === 'number' && Number.isFinite(v) ? v : d);

/** Merge onto defaults and clamp every field into a stable range. */
export function resolvePhysicsConfig(c: Partial<PhysicsConfig> = {}): PhysicsConfig {
  const D = DEFAULT_PHYSICS_CONFIG;
  const num = (k: keyof PhysicsConfig, lo: number, hi: number) => clamp(finiteOr(c[k], D[k] as number), lo, hi);
  const pick = <T extends string>(v: unknown, allowed: readonly T[], d: T): T =>
    (allowed as readonly string[]).includes(v as string) ? (v as T) : d;
  return {
    pathStyle: pick(c.pathStyle, ['straight', 'arc', 'spiral', 'ballistic'], D.pathStyle),
    launchDistance: num('launchDistance', 0.2, 30),
    launchMode: pick(c.launchMode, ['radial outward', 'from above', 'random', 'alternating sides'], D.launchMode),
    flightSeconds: num('flightSeconds', 0.05, 30),
    flightJitter: num('flightJitter', 0, 0.9),
    overlap: num('overlap', 0.2, 50),
    staggerJitter: num('staggerJitter', 0, 0.9),
    leadIn: num('leadIn', 0, 30),
    batchSize: Math.round(num('batchSize', 1, 500)),
    launchGap: num('launchGap', 0, 30),
    gravity: num('gravity', 0, 1),
    arcBulge: num('arcBulge', -3, 3),
    spiralTurns: num('spiralTurns', -10, 10),
    arcHeight: num('arcHeight', 0, 10),
    overshoot: num('overshoot', 0, 2),
    stiffness: num('stiffness', 1, 10000),
    damping: num('damping', 0.02, 5),
    pushStrength: num('pushStrength', 0, 5),
    pushRange: num('pushRange', 0, 3),
    contactScale: num('contactScale', 0.05, 3),
    impactBoost: num('impactBoost', 0, 20),
    pushRate: num('pushRate', 0, 200),
    pushTilt: num('pushTilt', 0, 5),
    maxDisplacement: num('maxDisplacement', 0.01, 5),
    massMode: pick(c.massMode, ['uniform', 'radius', 'volume'], D.massMode),
    massInfluence: num('massInfluence', 0, 2),
    tumbleTurns: num('tumbleTurns', 0, 10),
    gooAmount: num('gooAmount', 0, 20),
    gooDecay: num('gooDecay', 0.05, 100),
    gooWidth: num('gooWidth', 0, 2),
    squash: num('squash', 0, 2),
    flyScale: num('flyScale', 0.05, 3),
    settleSeconds: num('settleSeconds', 0, 60),
    cameras: Array.isArray(c.cameras) ? c.cameras : [],
    spin: validSpin(c.spin) ? { ...c.spin, target: [...c.spin.target] as V3 } : null,
    avoidCameraCone: num('avoidCameraCone', -1, 1),
    sampleHz: num('sampleHz', 15, 240),
    sceneRadius: num('sceneRadius', 0, 1e6),
    sceneCentre: Array.isArray(c.sceneCentre) && c.sceneCentre.length === 3 && c.sceneCentre.every(Number.isFinite) ? ([...c.sceneCentre] as V3) : null,
  };
}

function validSpin(s: unknown): s is SpinSpec {
  if (!s || typeof s !== 'object') return false;
  const v = s as SpinSpec;
  return Array.isArray(v.target) && v.target.length === 3 && v.target.every(Number.isFinite)
    && [v.radius, v.distance, v.fovDeg, v.aspect, v.elevation, v.azimuth0, v.degPerSec].every(Number.isFinite)
    && v.radius > 0 && v.distance > 0 && v.aspect > 0 && v.fovDeg > 0;
}

/** The spinning camera at time t. */
export function spinCameraAt(spin: SpinSpec, t: number): CameraSpec {
  return spinCameras(spin, spin.azimuth0 + spin.degPerSec * t, 0, 1)[0];
}

// ---------------------------------------------------------------------------
// Small vector / quaternion helpers
// ---------------------------------------------------------------------------

const dot = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const len = (a: V3) => Math.hypot(a[0], a[1], a[2]);
function normalize(a: V3, fallback: V3 = [0, 1, 0]): V3 {
  const l = len(a);
  return l > 1e-12 ? [a[0] / l, a[1] / l, a[2] / l] : [...fallback];
}
const quatMul = (a: Quat, b: Quat): Quat => [
  a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
  a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
  a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
  a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
];
function quatAxisAngle(ax: V3, angle: number): Quat {
  if (angle === 0) return [0, 0, 0, 1];
  const s = Math.sin(angle / 2);
  return [ax[0] * s, ax[1] * s, ax[2] * s, Math.cos(angle / 2)];
}
/** Quaternion from a rotation vector (axis * angle). */
function quatFromRotVec(x: number, y: number, z: number): Quat {
  const a = Math.hypot(x, y, z);
  if (a < 1e-12) return [0, 0, 0, 1];
  const s = Math.sin(a / 2) / a;
  return [x * s, y * s, z * s, Math.cos(a / 2)];
}
/** Rotate v by quaternion q (forward). */
const rotateFwd = (v: V3, q: Quat): V3 => rotateInv(v, [-q[0], -q[1], -q[2], q[3]]);
function rotateAbout(v: V3, axis: V3, angle: number): V3 {
  const c = Math.cos(angle), s = Math.sin(angle), d = dot(axis, v) * (1 - c);
  const cr = cross(axis, v);
  return [v[0] * c + cr[0] * s + axis[0] * d, v[1] * c + cr[1] * s + axis[1] * d, v[2] * c + cr[2] * s + axis[2] * d];
}

/** mulberry32 */
function makeRng(seed: number): () => number {
  let a = (seed | 0) ^ 0x9e3779b9;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ---------------------------------------------------------------------------
// Camera visibility
// ---------------------------------------------------------------------------

/** True if the sphere is completely outside the view frustum of `cam` (side planes) or behind the eye. */
export function sphereOffscreen(cam: CameraSpec, centre: V3, radius: number): boolean {
  const fwd = normalize([cam.target[0] - cam.eye[0], cam.target[1] - cam.eye[1], cam.target[2] - cam.eye[2]], [0, 0, -1]);
  const upHint = cam.up ?? [0, 1, 0];
  const right = normalize(cross(fwd, upHint), [1, 0, 0]);
  const up = cross(right, fwd);
  const d: V3 = [centre[0] - cam.eye[0], centre[1] - cam.eye[1], centre[2] - cam.eye[2]];
  const x = dot(d, right), y = dot(d, up), z = dot(d, fwd);
  if (z + radius < 0) return true;
  const ty = Math.tan(cam.fovY / 2), tx = ty * cam.aspect;
  const hy = Math.atan(ty), hx = Math.atan(tx);
  if (Math.abs(x) * Math.cos(hx) - z * Math.sin(hx) > radius) return true;
  if (Math.abs(y) * Math.cos(hy) - z * Math.sin(hy) > radius) return true;
  return false;
}

/**
 * Cameras for a spinning orbit around `target` (OrbitCamera convention of
 * raymarch-cpu: azimuth 0 looks from +Z; distance in scene radii).
 */
export function spinCameras(
  base: { target: V3; radius: number; distance: number; fovDeg: number; aspect: number; elevation: number },
  azimuth0: number,
  spinDegrees: number,
  count = 8,
): CameraSpec[] {
  const out: CameraSpec[] = [];
  const n = Math.max(1, Math.round(count));
  const el = (base.elevation * Math.PI) / 180;
  for (let i = 0; i < n; i++) {
    const az = ((azimuth0 + (n === 1 ? 0 : (spinDegrees * i) / (n - 1))) * Math.PI) / 180;
    const dir: V3 = [Math.sin(az) * Math.cos(el), Math.sin(el), Math.cos(az) * Math.cos(el)];
    const d = base.distance * base.radius;
    out.push({
      eye: [base.target[0] + dir[0] * d, base.target[1] + dir[1] * d, base.target[2] + dir[2] * d],
      target: [...base.target] as V3,
      fovY: (base.fovDeg * Math.PI) / 180,
      aspect: base.aspect,
    });
  }
  return out;
}

// ---------------------------------------------------------------------------
// Scene analysis (leaves, bounding spheres, counts)
// ---------------------------------------------------------------------------

type Binary = Extract<SdfNode, { a: SdfNode; b: SdfNode }>;
type Transform = Extract<SdfNode, { child: SdfNode }>;
const isBinary = (n: SdfNode): n is Binary => 'a' in n;
const isTransform = (n: SdfNode): n is Transform => 'child' in n;

export interface LeafInfo {
  index: number;
  /** World-space bounding sphere of the fitted primitive. */
  centre: V3;
  radius: number;
  /** Approximate volume (world units cubed). */
  volume: number;
  /**
   * Similarity of the transform scopes enclosing the primitive's own operand
   * (transforms over a sub-expression, e.g. a rotated capsule made of two
   * spheres): world = outerT + outerS * rotate(outerQ, local). Null when the
   * primitive is not inside such a scope (its flight wrapper then works in
   * world coordinates directly).
   */
  outer: { t: V3; q: Quat; s: number } | null;
}

interface ScenePlan {
  root: SdfNode;
  leaves: LeafInfo[];
  counts: Map<SdfNode, number>;
  /** Bounding sphere of the whole model. */
  centre: V3;
  radius: number;
  /** Volume weighted centre of mass. */
  com: V3;
  cache: { key: string; layout: Layout } | null;
}

const planCache = new WeakMap<object, ScenePlan>();

function leafBound(n: SdfNode): { r: number; vol: number } {
  switch (n.type) {
    case 'sphere': return { r: n.r, vol: (4 / 3) * Math.PI * n.r ** 3 };
    case 'box': return { r: Math.hypot(...n.h), vol: 8 * n.h[0] * n.h[1] * n.h[2] };
    case 'cylinder': return { r: Math.hypot(n.r, n.halfHeight), vol: 2 * Math.PI * n.r * n.r * n.halfHeight };
    case 'torus': return { r: n.major + n.minor, vol: 2 * Math.PI * Math.PI * n.major * n.minor * n.minor };
    case 'roundBox': {
      const [x, y, z] = n.h, r = n.r;
      // box + face slabs + edge quarter-cylinders + corner spheres
      const vol = 8 * x * y * z + 8 * r * (x * y + y * z + x * z) + 2 * Math.PI * r * r * (x + y + z) + (4 / 3) * Math.PI * r ** 3;
      return { r: Math.hypot(x, y, z) + r, vol };
    }
    case 'capsule': return { r: n.halfHeight + n.r, vol: 2 * Math.PI * n.r * n.r * n.halfHeight + (4 / 3) * Math.PI * n.r ** 3 };
    case 'ellipsoid': return { r: Math.max(...n.r), vol: (4 / 3) * Math.PI * n.r[0] * n.r[1] * n.r[2] };
    case 'roundCone': {
      // frustum between the two spheres plus the spheres (approximate volume)
      const { r1, r2, halfHeight: hh } = n;
      return { r: hh + Math.max(r1, r2), vol: (2 * Math.PI * hh * (r1 * r1 + r1 * r2 + r2 * r2)) / 3 + (2 / 3) * Math.PI * (r1 ** 3 + r2 ** 3) };
    }
    case 'roundCylinder': {
      const { r, halfHeight: hh, rr } = n;
      // core cylinder + side slab + top / bottom discs + rounded rim (Pappus) (exact)
      const vol = 2 * Math.PI * r * r * hh + 2 * Math.PI * (2 * r * rr + rr * rr) * hh + 2 * Math.PI * r * r * rr
        + Math.PI * Math.PI * rr * rr * r + (4 / 3) * Math.PI * rr ** 3;
      return { r: Math.hypot(r, hh) + rr, vol };
    }
    default: return { r: 0, vol: 0 };
  }
}

/** Compose transforms (outermost first) into world = t + s * rotate(q, local). */
function composeSimilarity(xf: Transform[]): { t: V3; q: Quat; s: number } {
  let t: V3 = [0, 0, 0], q: Quat = [0, 0, 0, 1], s = 1;
  for (const x of xf) {
    if (x.type === 'translate') {
      const r = rotateFwd(x.t, q);
      t = [t[0] + s * r[0], t[1] + s * r[1], t[2] + s * r[2]];
    } else if (x.type === 'rotate') q = quatMul(q, x.q);
    else s *= x.s;
  }
  return { t, q, s };
}

function analyze(steps: BuildStep[]): ScenePlan {
  const hit = planCache.get(steps);
  if (hit) return hit;
  if (steps.length === 0) throw new Error('physics: no build steps');
  const root = steps[steps.length - 1].tree;
  // iterative leaf collection (in-order), left-deep stack safe
  const leaves: LeafInfo[] = [];
  // `outer`: how many of xf enclose a binary node above the leaf (scopes over a sub-expression)
  const stack: { n: SdfNode; xf: Transform[]; outer: number }[] = [{ n: root, xf: [], outer: 0 }];
  const planes: number[] = [];
  while (stack.length) {
    const { n, xf, outer } = stack.pop()!;
    if (isBinary(n)) {
      stack.push({ n: n.b, xf, outer: xf.length });
      stack.push({ n: n.a, xf, outer: xf.length });
    } else if (isTransform(n)) {
      stack.push({ n: n.child, xf: [...xf, n], outer });
    } else {
      let { r, vol } = leafBound(n);
      let c: V3 = [0, 0, 0];
      if (n.type === 'plane') { c = [n.n[0] * n.offset, n.n[1] * n.offset, n.n[2] * n.offset]; planes.push(leaves.length); }
      for (let i = xf.length - 1; i >= 0; i--) {
        const t = xf[i];
        if (t.type === 'scale') { c = [c[0] * t.s, c[1] * t.s, c[2] * t.s]; r *= t.s; vol *= t.s ** 3; }
        else if (t.type === 'rotate') c = rotateFwd(c, t.q);
        else c = [c[0] + t.t[0], c[1] + t.t[1], c[2] + t.t[2]];
      }
      leaves.push({ index: leaves.length, centre: c, radius: r, volume: vol, outer: outer > 0 ? composeSimilarity(xf.slice(0, outer)) : null });
    }
  }
  // leaf counts (iterative post-order)
  const counts = new Map<SdfNode, number>();
  const work: { n: SdfNode; done: boolean }[] = [{ n: root, done: false }];
  while (work.length) {
    const w = work.pop()!;
    if (isBinary(w.n)) {
      if (!w.done) { work.push({ n: w.n, done: true }, { n: w.n.b, done: false }, { n: w.n.a, done: false }); }
      else counts.set(w.n, counts.get(w.n.a)! + counts.get(w.n.b)!);
    } else if (isTransform(w.n)) {
      if (!w.done) work.push({ n: w.n, done: true }, { n: w.n.child, done: false });
      else counts.set(w.n, counts.get(w.n.child)!);
    } else counts.set(w.n, 1);
  }
  // scene sphere from the non-plane leaves
  const real = leaves.filter((l) => !planes.includes(l.index));
  const set = real.length ? real : leaves;
  const lo: V3 = [Infinity, Infinity, Infinity], hi: V3 = [-Infinity, -Infinity, -Infinity];
  for (const l of set) for (let a = 0; a < 3; a++) { lo[a] = Math.min(lo[a], l.centre[a] - l.radius); hi[a] = Math.max(hi[a], l.centre[a] + l.radius); }
  const centre: V3 = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2];
  let radius = 0;
  for (const l of set) radius = Math.max(radius, Math.hypot(l.centre[0] - centre[0], l.centre[1] - centre[1], l.centre[2] - centre[2]) + l.radius);
  radius = Math.max(radius, 1e-6);
  const meanVol = set.reduce((s, l) => s + l.volume, 0) / set.length || 1;
  for (const i of planes) { const l = leaves[i]; l.radius = radius; l.volume = meanVol; }
  let wsum = 0;
  const com: V3 = [0, 0, 0];
  for (const l of set) {
    const w = Math.max(l.volume, 1e-12);
    wsum += w;
    for (let a = 0; a < 3; a++) com[a] += l.centre[a] * w;
  }
  for (let a = 0; a < 3; a++) com[a] /= wsum;
  const plan: ScenePlan = { root, leaves, counts, centre, radius, com, cache: null };
  planCache.set(steps, plan);
  return plan;
}

// ---------------------------------------------------------------------------
// Frame state + program construction
// ---------------------------------------------------------------------------

export interface ProgramOptions {
  /** Emit a rotate wrapper per primitive. */
  rotate: boolean;
  /** Emit a scale wrapper per primitive. */
  scale: boolean;
  /** Promote union/subtract to smooth ops with k = gooWidthAbs * (kMul - 1). */
  promote: boolean;
  /** Absolute width per unit goo boost (scene radius * config.gooWidth). */
  gooWidthAbs: number;
}

export interface FrameState {
  t: number;
  /** Number of launched primitives: indices < started are in the program. */
  started: number;
  /** 3 floats per primitive: translation offset of the primitive. */
  offset: Float32Array;
  /** 4 floats per primitive: rotation delta (x, y, z, w). */
  quat: Float32Array;
  /** Uniform scale pulse about the primitive's centre. */
  scale: Float32Array;
  /** Multiplier of the smooth-blend width k of the op introducing the primitive. */
  kMul: Float32Array;
  /** 1 once the primitive has reached its pose. */
  arrived: Uint8Array;
  options: ProgramOptions;
}

/** Identity frame (everything at rest, `started` primitives launched). */
export function restFrameState(n: number, options: ProgramOptions, started = n, t = 0): FrameState {
  const quat = new Float32Array(4 * n);
  for (let i = 0; i < n; i++) quat[4 * i + 3] = 1;
  return {
    t, started, offset: new Float32Array(3 * n), quat, scale: new Float32Array(n).fill(1),
    kMul: new Float32Array(n).fill(1), arrived: new Uint8Array(n).fill(1), options,
  };
}

interface Layout {
  m: number;
  /** Float64 mirror of the program rows. */
  rows: number[][];
  tRow: Int32Array;
  rRow: Int32Array;
  sRow: Int32Array;
  kRow: Int32Array;
  kBase: Float64Array;
  kPromoted: Uint8Array;
  data: Float32Array;
  encoded: EncodedRPN;
}

const leafRow = (n: SdfNode): number[] => {
  switch (n.type) {
    case 'sphere': return [Op.SPHERE, n.r];
    case 'box': return [Op.BOX, ...n.h];
    case 'cylinder': return [Op.CYLINDER, n.r, n.halfHeight];
    case 'torus': return [Op.TORUS, n.major, n.minor];
    case 'plane': return [Op.PLANE, ...n.n, n.offset];
    case 'roundBox': return [Op.ROUND_BOX, ...n.h, n.r];
    case 'capsule': return [Op.CAPSULE, n.r, n.halfHeight];
    case 'ellipsoid': return [Op.ELLIPSOID, ...n.r];
    case 'roundCone': return [Op.ROUND_CONE, n.r1, n.r2, n.halfHeight];
    case 'roundCylinder': return [Op.ROUND_CYLINDER, n.r, n.halfHeight, n.rr];
    default: throw new Error('not a leaf');
  }
};

function buildLayout(plan: ScenePlan, m: number, opts: ProgramOptions): Layout {
  const rows: number[][] = [];
  const tRow = new Int32Array(m).fill(-1), rRow = new Int32Array(m).fill(-1);
  const sRow = new Int32Array(m).fill(-1), kRow = new Int32Array(m).fill(-1);
  const kBase = new Float64Array(m);
  const kPromoted = new Uint8Array(m);
  let leafCounter = 0, vd = 0, maxV = 0, xd = 0, maxX = 0;
  const emit = (...row: number[]) => rows.push(row) - 1;
  const begin = (...row: number[]) => {
    const r = emit(...row);
    maxX = Math.max(maxX, ++xd);
    if (xd > MAX_STACK_DEPTH) throw new RPNError(`transform stack overflow (depth ${xd} > ${MAX_STACK_DEPTH})`);
    return r;
  };
  const end = () => { emit(Op.POP_XFORM); xd--; };

  const emitNonBinary = (n: SdfNode, k: number): void => {
    let leaf: SdfNode = n;
    const chain: Transform[] = [];
    while (isTransform(leaf)) { chain.push(leaf); leaf = leaf.child; }
    if (isBinary(leaf)) {
      // transform over a sub-expression (not a primitive chain): plain scope
      const t = n as Transform;
      begin(t.type === 'translate' ? Op.TRANSLATE : t.type === 'rotate' ? Op.ROTATE : Op.SCALE,
        ...(t.type === 'translate' ? t.t : t.type === 'rotate' ? t.q : [t.s]));
      emitNode(t.child, k);
      end();
      return;
    }
    const li = leafCounter++;
    let wrappers = 0;
    tRow[li] = begin(Op.TRANSLATE, 0, 0, 0); wrappers++;
    if (opts.rotate) { rRow[li] = begin(Op.ROTATE, 0, 0, 0, 1); wrappers++; }
    if (opts.scale) { sRow[li] = begin(Op.SCALE, 1); wrappers++; }
    for (const t of chain) {
      begin(t.type === 'translate' ? Op.TRANSLATE : t.type === 'rotate' ? Op.ROTATE : Op.SCALE,
        ...(t.type === 'translate' ? t.t : t.type === 'rotate' ? t.q : [t.s]));
    }
    emit(...leafRow(leaf));
    maxV = Math.max(maxV, ++vd);
    for (let i = 0; i < chain.length; i++) end();
    for (let i = 0; i < wrappers; i++) end();
  };

  const emitNode = (node: SdfNode, k: number): void => {
    const spine: { n: Binary; kb: number }[] = [];
    let cur = node, kc = k;
    while (isBinary(cur)) {
      const la = plan.counts.get(cur.a)!;
      if (kc > la) { spine.push({ n: cur, kb: kc - la }); kc = la; }
      cur = cur.a;
    }
    emitNonBinary(cur, kc);
    for (let s = spine.length - 1; s >= 0; s--) {
      const { n, kb } = spine[s];
      const intro = leafCounter;
      emitNode(n.b, kb);
      switch (n.type) {
        case 'union': case 'subtract': {
          if (opts.promote) {
            kRow[intro] = emit(n.type === 'union' ? Op.SMOOTH_UNION : Op.SMOOTH_SUBTRACT, 0);
            kBase[intro] = 0; kPromoted[intro] = 1;
          } else emit(n.type === 'union' ? Op.UNION : Op.SUBTRACT);
          break;
        }
        case 'intersect': emit(Op.INTERSECT); break;
        case 'smoothUnion': case 'smoothSubtract':
          kRow[intro] = emit(n.type === 'smoothUnion' ? Op.SMOOTH_UNION : Op.SMOOTH_SUBTRACT, n.k);
          kBase[intro] = n.k;
          break;
      }
      vd--;
    }
  };
  emitNode(plan.root, m);
  const data = new Float32Array(rows.length * INSTRUCTION_FLOATS);
  rows.forEach((r, i) => data.set(r, i * INSTRUCTION_FLOATS));
  return {
    m, rows, tRow, rRow, sRow, kRow, kBase, kPromoted, data,
    encoded: { data, count: rows.length, maxValueDepth: maxV, maxXformDepth: maxX },
  };
}

/** Write the per-primitive parameters of `fs` into the layout rows (float64) and the float32 buffer. */
function fillLayout(plan: ScenePlan, L: Layout, fs: FrameState): void {
  const { rows, data } = L;
  const set = (row: number, idx: number, v: number) => { rows[row][idx] = v; data[row * INSTRUCTION_FLOATS + idx] = v; };
  const o = fs.options;
  for (let i = 0; i < L.m; i++) {
    const leaf = plan.leaves[i];
    const c = leaf.centre;
    let q: Quat = o.rotate ? [fs.quat[4 * i], fs.quat[4 * i + 1], fs.quat[4 * i + 2], fs.quat[4 * i + 3]] : [0, 0, 0, 1];
    const ql = Math.hypot(q[0], q[1], q[2], q[3]) || 1;
    q = [q[0] / ql, q[1] / ql, q[2] / ql, q[3] / ql];
    const s = o.scale ? fs.scale[i] : 1;
    const ox = fs.offset[3 * i], oy = fs.offset[3 * i + 1], oz = fs.offset[3 * i + 2];
    const rest = ox === 0 && oy === 0 && oz === 0 && s === 1 && q[0] === 0 && q[1] === 0 && q[2] === 0;
    const tr = L.tRow[i];
    if (rest) {
      // bit-exact identity wrappers (the fitted program)
      set(tr, 1, 0); set(tr, 2, 0); set(tr, 3, 0);
      q = [0, 0, 0, 1];
    } else if (!leaf.outer) {
      // forward map in world space: x -> off + c + s R (x - c) = (off + c - s R c) + s R x
      const rc = rotateFwd(c, q);
      set(tr, 1, ox + (c[0] - s * rc[0]));
      set(tr, 2, oy + (c[1] - s * rc[1]));
      set(tr, 3, oz + (c[2] - s * rc[2]));
    } else {
      // inside scopes M (world = T + S Ro local): the wrapper is M^-1 F M in local
      // coordinates: translate Ro^-1 (off + c - T + s R (T - c)) / S, rotate Ro^-1 R Ro, scale s
      const { t: T, q: qo, s: S } = leaf.outer;
      const d = rotateFwd([T[0] - c[0], T[1] - c[1], T[2] - c[2]], q);
      const w: V3 = [ox + c[0] - T[0] + s * d[0], oy + c[1] - T[1] + s * d[1], oz + c[2] - T[2] + s * d[2]];
      const lw = rotateInv(w, qo);
      set(tr, 1, lw[0] / S); set(tr, 2, lw[1] / S); set(tr, 3, lw[2] / S);
      const qi: Quat = [-qo[0], -qo[1], -qo[2], qo[3]];
      q = quatMul(quatMul(qi, q), qo);
    }
    if (L.rRow[i] >= 0) {
      for (let a = 0; a < 4; a++) set(L.rRow[i], 1 + a, q[a]);
    }
    if (L.sRow[i] >= 0) set(L.sRow[i], 1, s);
    if (L.kRow[i] >= 0) {
      const km = fs.kMul[i];
      set(L.kRow[i], 1, L.kPromoted[i] ? o.gooWidthAbs * Math.max(0, km - 1) : L.kBase[i] * km);
    }
  }
}

function layoutFor(plan: ScenePlan, fs: FrameState, fresh: boolean): Layout {
  const m = clamp(Math.floor(fs.started), 0, plan.leaves.length);
  if (m < 1) throw new Error('physics: no primitive has launched yet at this frame');
  const o = fs.options;
  const key = `${m}|${o.rotate ? 1 : 0}${o.scale ? 1 : 0}${o.promote ? 1 : 0}`;
  if (!fresh && plan.cache && plan.cache.key === key) return plan.cache.layout;
  const L = buildLayout(plan, m, o);
  if (!fresh) plan.cache = { key, layout: L };
  return L;
}

/** Decode a float64 row program into an SdfNode (iterative; stack safe for long chains). */
function rowsToTree(rows: number[][]): SdfNode {
  const vals: SdfNode[] = [];
  const scopes: { type: 'translate' | 'rotate' | 'scale'; p: number[] }[] = [];
  for (const r of rows) {
    switch (r[0]) {
      case Op.SPHERE: vals.push({ type: 'sphere', r: r[1] }); break;
      case Op.BOX: vals.push({ type: 'box', h: [r[1], r[2], r[3]] }); break;
      case Op.CYLINDER: vals.push({ type: 'cylinder', r: r[1], halfHeight: r[2] }); break;
      case Op.TORUS: vals.push({ type: 'torus', major: r[1], minor: r[2] }); break;
      case Op.PLANE: vals.push({ type: 'plane', n: [r[1], r[2], r[3]], offset: r[4] }); break;
      case Op.ROUND_BOX: vals.push({ type: 'roundBox', h: [r[1], r[2], r[3]], r: r[4] }); break;
      case Op.CAPSULE: vals.push({ type: 'capsule', r: r[1], halfHeight: r[2] }); break;
      case Op.ELLIPSOID: vals.push({ type: 'ellipsoid', r: [r[1], r[2], r[3]] }); break;
      case Op.ROUND_CONE: vals.push({ type: 'roundCone', r1: r[1], r2: r[2], halfHeight: r[3] }); break;
      case Op.ROUND_CYLINDER: vals.push({ type: 'roundCylinder', r: r[1], halfHeight: r[2], rr: r[3] }); break;
      case Op.UNION: case Op.INTERSECT: case Op.SUBTRACT: {
        const b = vals.pop()!, a = vals.pop()!;
        vals.push({ type: r[0] === Op.UNION ? 'union' : r[0] === Op.INTERSECT ? 'intersect' : 'subtract', a, b });
        break;
      }
      case Op.SMOOTH_UNION: case Op.SMOOTH_SUBTRACT: {
        const b = vals.pop()!, a = vals.pop()!;
        vals.push({ type: r[0] === Op.SMOOTH_UNION ? 'smoothUnion' : 'smoothSubtract', a, b, k: r[1] });
        break;
      }
      case Op.TRANSLATE: scopes.push({ type: 'translate', p: r.slice(1, 4) }); break;
      case Op.ROTATE: scopes.push({ type: 'rotate', p: r.slice(1, 5) }); break;
      case Op.SCALE: scopes.push({ type: 'scale', p: [r[1]] }); break;
      case Op.POP_XFORM: {
        const child = vals.pop()!, s = scopes.pop()!;
        vals.push(s.type === 'translate' ? { type: 'translate', child, t: [s.p[0], s.p[1], s.p[2]] }
          : s.type === 'rotate' ? { type: 'rotate', child, q: [s.p[0], s.p[1], s.p[2], s.p[3]] }
            : { type: 'scale', child, s: s.p[0] });
        break;
      }
      default: throw new Error(`unknown opcode ${r[0]}`);
    }
  }
  return vals[0];
}

/** SdfNode for a frame (float64 parameters; only launched primitives). */
export function treeAtFrame(steps: BuildStep[], fs: FrameState): SdfNode {
  const plan = analyze(steps);
  const L = layoutFor(plan, fs, true);
  fillLayout(plan, L, fs);
  return rowsToTree(L.rows);
}

/** EncodedRPN for a frame (a fresh copy: safe to keep). For playback prefer PhysicsProgram. */
export function programAtFrame(steps: BuildStep[], fs: FrameState): EncodedRPN {
  const plan = analyze(steps);
  const L = layoutFor(plan, fs, true);
  fillLayout(plan, L, fs);
  return { ...L.encoded, data: L.data.slice() };
}

/**
 * Fast path: the structure (instruction list) only changes when a new primitive
 * launches; every other frame just rewrites floats in the same buffer. `program`
 * is returned by reference and mutated in place, so re-upload it each frame
 * (or only the changed range) with `rebuilt` telling whether the instruction
 * count / layout changed.
 */
export class PhysicsProgram {
  private plan: ScenePlan;
  private layout: Layout | null = null;
  private key = '';
  constructor(steps: BuildStep[]) {
    this.plan = analyze(steps);
  }

  update(fs: FrameState): { program: EncodedRPN; rebuilt: boolean } {
    const m = clamp(Math.floor(fs.started), 1, this.plan.leaves.length);
    const o = fs.options;
    const key = `${m}|${o.rotate ? 1 : 0}${o.scale ? 1 : 0}${o.promote ? 1 : 0}`;
    let rebuilt = false;
    if (!this.layout || key !== this.key) {
      this.layout = buildLayout(this.plan, m, o);
      this.key = key;
      rebuilt = true;
    }
    fillLayout(this.plan, this.layout, fs);
    return { program: this.layout.encoded, rebuilt };
  }
}

// ---------------------------------------------------------------------------
// Simulation
// ---------------------------------------------------------------------------

const SIM_HZ = 240;
const STRIDE = 10; // ox oy oz qx qy qz qw scale kMul arrived

export interface Trajectory {
  config: PhysicsConfig;
  seed: number;
  count: number;
  duration: number;
  /** Actual table rate. */
  hz: number;
  launchTime: Float64Array;
  arriveTime: Float64Array;
  /** Start offset (from the final pose) of each primitive's flight, world units. */
  startOffset: V3[];
  mass: Float64Array;
  leaves: LeafInfo[];
  sceneCentre: V3;
  sceneRadius: number;
  centreOfMass: V3;
  programOptions: ProgramOptions;
  /** Interpolated state at time t (clamped to [0, duration]); pure function of t. */
  frameState(t: number, out?: FrameState): FrameState;
}

export function programOptionsFor(c: PhysicsConfig, sceneRadius: number): ProgramOptions {
  return {
    rotate: c.tumbleTurns > 0 || c.pushTilt > 0,
    scale: c.squash > 0 || c.flyScale !== 1,
    promote: c.gooWidth > 0 && c.gooAmount > 0,
    gooWidthAbs: c.gooWidth * sceneRadius,
  };
}

/** Precompute the whole trajectory. Deterministic in (config, steps, seed). */
export function simulate(configIn: Partial<PhysicsConfig>, steps: BuildStep[], seed = 1): Trajectory {
  const cfg = resolvePhysicsConfig(configIn);
  const plan = analyze(steps);
  const n = plan.leaves.length;
  const R = cfg.sceneRadius > 0 ? cfg.sceneRadius : plan.radius;
  const SC: V3 = cfg.sceneCentre ?? plan.centre;
  const rnd = makeRng(seed);
  const leaves = plan.leaves;

  // masses
  const mass = new Float64Array(n);
  {
    const meanVol = leaves.reduce((s, l) => s + l.volume, 0) / n || 1;
    const meanR = leaves.reduce((s, l) => s + l.radius, 0) / n || 1;
    for (let i = 0; i < n; i++) {
      const raw = cfg.massMode === 'uniform' ? 1 : cfg.massMode === 'radius' ? leaves[i].radius / meanR : leaves[i].volume / meanVol;
      mass[i] = clamp(Math.pow(Math.max(raw, 1e-6), cfg.massInfluence), 0.1, 8);
    }
  }

  // launch schedule
  const launchTime = new Float64Array(n), arriveTime = new Float64Array(n), flightT = new Float64Array(n);
  // groups of batchSize launch together (same launch time, so the program
  // structure only changes once per group); groups are `gap` apart
  const gap = cfg.launchGap > 0 ? cfg.launchGap : cfg.flightSeconds / cfg.overlap;
  let tl = cfg.leadIn;
  for (let i = 0; i < n; i++) {
    if (i > 0 && i % cfg.batchSize === 0) tl += gap * (1 + cfg.staggerJitter * (2 * rnd() - 1));
    launchTime[i] = tl;
    flightT[i] = cfg.flightSeconds * (1 + cfg.flightJitter * (2 * rnd() - 1));
    arriveTime[i] = tl + flightT[i];
  }

  // launch directions + off-screen start offsets
  const startOffset: V3[] = [];
  const pathAxis: V3[] = [], tumbleAxis: V3[] = [], tumbleSign = new Float64Array(n);
  const up: V3 = [0, 1, 0];
  const spin = cfg.spin;
  for (let i = 0; i < n; i++) {
    // cameras the start must be hidden from: the fixed ones plus the spinning camera at launch
    const cams = spin ? [...cfg.cameras, spinCameraAt(spin, launchTime[i]), spinCameraAt(spin, launchTime[i] + 1 / 30)] : cfg.cameras;
    const c = leaves[i].centre;
    let dir: V3;
    const rel: V3 = [c[0] - SC[0], c[1] - SC[1], c[2] - SC[2]];
    const randDir = (): V3 => {
      const z = 2 * rnd() - 1, a = 2 * Math.PI * rnd(), s = Math.sqrt(1 - z * z);
      return [s * Math.cos(a), z, s * Math.sin(a)];
    };
    const r1 = rnd(), r2 = rnd(), r3 = rnd();
    switch (cfg.launchMode) {
      case 'radial outward':
        dir = len(rel) > 0.05 * R ? normalize(rel) : randDir();
        break;
      case 'from above': {
        const a = 2 * Math.PI * r1, tilt = 0.45 * Math.sqrt(r2);
        dir = normalize([Math.cos(a) * tilt, 1, Math.sin(a) * tilt]);
        break;
      }
      case 'alternating sides': {
        const side = i % 2 === 0 ? -1 : 1;
        const rightAx: V3 = cams.length ? normalize(cross(normalize([cams[0].target[0] - cams[0].eye[0], cams[0].target[1] - cams[0].eye[1], cams[0].target[2] - cams[0].eye[2]], [0, 0, -1]), up), [1, 0, 0]) : [1, 0, 0];
        dir = normalize([rightAx[0] * side + 0.15 * (r1 - 0.5), 0.05 + 0.3 * (r2 - 0.5), rightAx[2] * side + 0.15 * (r3 - 0.5)]);
        break;
      }
      default:
        dir = randDir();
    }
    // keep launches out of the cone pointing at the camera (they would fly into the lens)
    if (cams.length && cfg.avoidCameraCone < 1) {
      // (rays along the view axis, towards or away from the camera, never leave a narrow frustum)
      for (const cam of cams) {
        const toCam = normalize([cam.eye[0] - SC[0], cam.eye[1] - SC[1], cam.eye[2] - SC[2]]);
        const d = dot(dir, toCam);
        if (Math.abs(d) > cfg.avoidCameraCone) {
          const side = normalize(cross(toCam, up), [1, 0, 0]);
          const lat = normalize([dir[0] - toCam[0] * d, dir[1] - toCam[1] * d, dir[2] - toCam[2] * d], side);
          const w = (Math.abs(d) - cfg.avoidCameraCone) / (1 - cfg.avoidCameraCone + 1e-9);
          const mix: V3 = [dir[0] * (1 - w) + lat[0] * w, dir[1] * (1 - w) + lat[1] * w, dir[2] * (1 - w) + lat[2] * w];
          dir = normalize(mix, lat);
          if (Math.abs(dot(dir, toCam)) > cfg.avoidCameraCone) dir = lat;
        }
      }
    }
    // push the start out until the whole bounding sphere is off-screen for
    // every camera and clear of the starts of the rest of its launch group
    let s = cfg.launchDistance * R;
    const rad = leaves[i].radius * 1.05;
    const maxS = 80 * R;
    const g0 = i - (i % cfg.batchSize);
    const clearOfGroup = (p: V3): boolean => {
      for (let j = g0; j < i; j++) {
        const cj = leaves[j].centre, oj = startOffset[j];
        const d = Math.hypot(cj[0] + oj[0] - p[0], cj[1] + oj[1] - p[1], cj[2] + oj[2] - p[2]);
        if (d < leaves[i].radius + leaves[j].radius) return false;
      }
      return true;
    };
    while (s < maxS) {
      const p: V3 = [c[0] + dir[0] * s, c[1] + dir[1] * s, c[2] + dir[2] * s];
      if (cams.every((cam) => sphereOffscreen(cam, p, rad)) && clearOfGroup(p)) break;
      s += 0.15 * R;
    }
    startOffset.push([dir[0] * s, dir[1] * s, dir[2] * s]);
    // per-primitive random axes
    pathAxis.push(cfg.pathStyle === 'ballistic' || cfg.pathStyle === 'arc' ? normalize(cross(dir, up), [1, 0, 0]) : normalize(cross(dir, randDir()), [0, 1, 0]));
    tumbleAxis.push(randDir());
    tumbleSign[i] = rnd() < 0.5 ? -1 : 1;
  }

  // flight path: offset from the final pose at progress u in [0, 1]
  const g = cfg.gravity;
  const progress = (tau: number) => (1 - g) * (1 - (1 - tau) * (1 - tau)) + g * tau * tau;
  const pathOffset = (i: number, u: number, out: V3): void => {
    const d0 = startOffset[i];
    const f = 1 - u;
    let x = d0[0] * f, y = d0[1] * f, z = d0[2] * f;
    switch (cfg.pathStyle) {
      case 'arc': {
        const l = len(d0), e = pathAxis[i], b = cfg.arcBulge * l * 4 * u * f;
        // bulge perpendicular to the start direction (and to the pathAxis)
        const perp = normalize(cross(e, normalize(d0)), up);
        x += perp[0] * b; y += perp[1] * b; z += perp[2] * b;
        break;
      }
      case 'spiral': {
        const r = rotateAbout([x, y, z], normalize(up), cfg.spiralTurns * 2 * Math.PI * u);
        x = r[0]; y = r[1]; z = r[2];
        break;
      }
      case 'ballistic': {
        const b = cfg.arcHeight * R * 4 * u * f;
        y += b;
        break;
      }
      default:
    }
    out[0] = x; out[1] = y; out[2] = z;
  };

  // --- state ---
  const pos = new Float64Array(3 * n), vel = new Float64Array(3 * n);
  const rv = new Float64Array(3 * n), wv = new Float64Array(3 * n);
  const sx = new Float64Array(n), sv = new Float64Array(n), goo = new Float64Array(n);
  const status = new Uint8Array(n); // 0 waiting, 1 flying, 2 placed
  const active = new Uint8Array(n);
  const prevPos = new Float64Array(3 * n);
  const uNow = new Float64Array(n);
  const flying: number[] = [], placed: number[] = [];
  for (let i = 0; i < n; i++) { pos[3 * i] = startOffset[i][0]; pos[3 * i + 1] = startOffset[i][1]; pos[3 * i + 2] = startOffset[i][2]; }

  const h = 1 / SIM_HZ;
  const per = Math.max(1, Math.round(SIM_HZ / cfg.sampleHz));
  const hz = SIM_HZ / per;
  const w2 = Math.min(cfg.stiffness, 100 * 100), w1 = Math.sqrt(w2);
  const kSpring = w2, cSpring = 2 * cfg.damping * w1;
  const wp = 1.6 * w1; // squash pulse spring
  const gooFactor = Math.exp(-cfg.gooDecay * h);
  const maxD = cfg.maxDisplacement * R;
  const lastArrive = arriveTime.reduce((a, b) => Math.max(a, b), 0);
  const plannedEnd = lastArrive + cfg.settleSeconds;
  const hardEnd = plannedEnd + 8;
  const frames: Float32Array[] = [];
  const tmp: V3 = [0, 0, 0];
  const cx = new Float64Array(3 * n), crad = new Float64Array(n);
  for (let i = 0; i < n; i++) { cx.set(leaves[i].centre, 3 * i); crad[i] = leaves[i].radius; }

  const contactW = (d: number, rin: number, rj: number): number => {
    const contact = (rin + rj) * cfg.contactScale;
    const reach = contact + cfg.pushRange * R;
    if (d >= reach) return 0;
    const s = clamp((reach - d) / (cfg.pushRange * R + contact * 0.5 + 1e-9), 0, 1.5);
    return s * s;
  };
  const kick = (j: number, f: number, nx: number, ny: number, nz: number, amount: number, wgt: number) => {
    const mf = mass[f] / (mass[f] + mass[j]);
    const dv = amount * mf * wgt;
    vel[3 * j] += nx * dv; vel[3 * j + 1] += ny * dv; vel[3 * j + 2] += nz * dv;
    // tilt around an axis perpendicular to the contact normal
    if (cfg.pushTilt > 0) {
      let ax = cross([nx, ny, nz], up);
      if (len(ax) < 1e-3) ax = cross([nx, ny, nz], [1, 0, 0]);
      ax = normalize(ax);
      const dw = (cfg.pushTilt * dv) / Math.max(leaves[j].radius, 1e-6);
      wv[3 * j] += ax[0] * dw; wv[3 * j + 1] += ax[1] * dw; wv[3 * j + 2] += ax[2] * dw;
    }
    if (cfg.squash > 0) sv[j] += 0.5 * cfg.squash * wp * Math.min(1, wgt) * Math.min(1, dv / (0.2 * R) + 0.3);
    if (cfg.gooAmount > 0) goo[j] = Math.max(goo[j], cfg.gooAmount * clamp(wgt, 0, 1) * 0.8);
    active[j] = 1;
  };

  const writeFrame = (): void => {
    const f = new Float32Array(n * STRIDE);
    for (let i = 0; i < n; i++) {
      const o = i * STRIDE;
      if (status[i] === 2 && !active[i]) { f[o + 6] = 1; f[o + 7] = 1; f[o + 8] = 1; f[o + 9] = 1; continue; }
      f[o] = pos[3 * i]; f[o + 1] = pos[3 * i + 1]; f[o + 2] = pos[3 * i + 2];
      let q = quatFromRotVec(rv[3 * i], rv[3 * i + 1], rv[3 * i + 2]);
      let sc = Math.exp(sx[i]);
      if (status[i] < 2) {
        const u = uNow[i];
        if (cfg.tumbleTurns > 0) {
          q = quatMul(q, quatAxisAngle(tumbleAxis[i], tumbleSign[i] * cfg.tumbleTurns * 2 * Math.PI * (1 - u)));
        }
        sc *= cfg.flyScale + (1 - cfg.flyScale) * u;
      }
      f[o + 3] = q[0]; f[o + 4] = q[1]; f[o + 5] = q[2]; f[o + 6] = q[3];
      f[o + 7] = sc; f[o + 8] = 1 + goo[i]; f[o + 9] = status[i] === 2 ? 1 : 0;
    }
    frames.push(f);
  };

  // Tumble at launch for waiting primitives uses u = 0.
  let step = 0;
  for (;;) {
    const time = step * h;
    // launches
    for (let i = 0; i < n; i++) {
      if (status[i] === 0 && time >= launchTime[i]) {
        status[i] = 1; flying.push(i);
        prevPos[3 * i] = pos[3 * i]; prevPos[3 * i + 1] = pos[3 * i + 1]; prevPos[3 * i + 2] = pos[3 * i + 2];
      }
    }
    // flying primitives follow their path; arrivals
    for (let fi = flying.length - 1; fi >= 0; fi--) {
      const i = flying[fi];
      const tau = (time - launchTime[i]) / flightT[i];
      const prevX = prevPos[3 * i], prevY = prevPos[3 * i + 1], prevZ = prevPos[3 * i + 2];
      if (tau >= 1 - 1e-12) {
        // arrival
        const sp = Math.hypot(pos[3 * i] - prevX, pos[3 * i + 1] - prevY, pos[3 * i + 2] - prevZ) / h;
        const vx = (pos[3 * i] - prevX) / h, vy = (pos[3 * i + 1] - prevY) / h, vz = (pos[3 * i + 2] - prevZ) / h;
        // impact kick on neighbours
        if (cfg.pushStrength > 0) {
          const ci = leaves[i].centre;
          for (const j of placed) {
            const cj = leaves[j].centre;
            const dx = cj[0] + pos[3 * j] - ci[0], dy = cj[1] + pos[3 * j + 1] - ci[1], dz = cj[2] + pos[3 * j + 2] - ci[2];
            const d = Math.hypot(dx, dy, dz);
            const wgt = contactW(d, leaves[i].radius, leaves[j].radius);
            if (wgt <= 0) continue;
            const nrm = d > 1e-9 ? [dx / d, dy / d, dz / d] : [0, 1, 0];
            kick(j, i, nrm[0], nrm[1], nrm[2], cfg.pushStrength * cfg.impactBoost * sp, wgt);
          }
        }
        pos[3 * i] = 0; pos[3 * i + 1] = 0; pos[3 * i + 2] = 0;
        vel[3 * i] = cfg.overshoot * vx; vel[3 * i + 1] = cfg.overshoot * vy; vel[3 * i + 2] = cfg.overshoot * vz;
        if (cfg.squash > 0) sv[i] += cfg.squash * wp * clamp(sp / (3 * R / Math.max(cfg.flightSeconds, 0.3)) , 0.2, 1.5) * Math.sqrt(Math.min(mass[i], 4));
        uNow[i] = 1;
        status[i] = 2; active[i] = 1;
        flying.splice(fi, 1);
        placed.push(i);
        continue;
      }
      const u = progress(clamp(tau, 0, 1));
      uNow[i] = u;
      pathOffset(i, u, tmp);
      prevPos[3 * i] = pos[3 * i]; prevPos[3 * i + 1] = pos[3 * i + 1]; prevPos[3 * i + 2] = pos[3 * i + 2];
      pos[3 * i] = tmp[0]; pos[3 * i + 1] = tmp[1]; pos[3 * i + 2] = tmp[2];
    }
    if (time >= hardEnd || (time >= plannedEnd && flying.length === 0 && !active.some((a, i) => a && status[i] === 2))) {
      writeFrame();
      break;
    }
    if (step % per === 0) writeFrame();

    // contact push from flying primitives
    if (cfg.pushStrength > 0 && flying.length) {
      for (const f of flying) {
        const cf = leaves[f].centre, rf = leaves[f].radius;
        const fx = cf[0] + pos[3 * f], fy = cf[1] + pos[3 * f + 1], fz = cf[2] + pos[3 * f + 2];
        const sp = Math.hypot(pos[3 * f] - prevPos[3 * f], pos[3 * f + 1] - prevPos[3 * f + 1], pos[3 * f + 2] - prevPos[3 * f + 2]) / h;
        const reachBase = cfg.contactScale, rangeAbs = cfg.pushRange * R;
        let near = 0;
        for (let pi = 0; pi < placed.length; pi++) {
          const j = placed[pi];
          const dx = cx[3 * j] + pos[3 * j] - fx, dy = cx[3 * j + 1] + pos[3 * j + 1] - fy, dz = cx[3 * j + 2] + pos[3 * j + 2] - fz;
          const d2 = dx * dx + dy * dy + dz * dz;
          const reach = (rf + crad[j]) * reachBase + rangeAbs;
          if (d2 >= reach * reach) continue;
          const d = Math.sqrt(d2);
          const wgt = contactW(d, rf, crad[j]);
          if (wgt <= 0) continue;
          near = Math.max(near, wgt);
          const nx = d > 1e-9 ? dx / d : 0, ny = d > 1e-9 ? dy / d : 1, nz = d > 1e-9 ? dz / d : 0;
          kick(j, f, nx, ny, nz, cfg.pushStrength * sp * cfg.pushRate * h, wgt);
        }
        if (cfg.gooAmount > 0 && near > 0) goo[f] = Math.max(goo[f], cfg.gooAmount * clamp(near, 0, 1));
      }
    }

    // integrate: placed (springs), goo decay for everything
    for (const i of placed) {
      if (!active[i]) continue;
      for (let a = 0; a < 3; a++) {
        const k = 3 * i + a;
        vel[k] += (-kSpring * pos[k] - cSpring * vel[k]) * h;
        pos[k] += vel[k] * h;
        wv[k] += (-kSpring * rv[k] - cSpring * wv[k]) * h;
        rv[k] += wv[k] * h;
      }
      const ml = Math.hypot(pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]);
      if (ml > maxD) {
        const s = maxD / ml;
        pos[3 * i] *= s; pos[3 * i + 1] *= s; pos[3 * i + 2] *= s;
        const vn = (vel[3 * i] * pos[3 * i] + vel[3 * i + 1] * pos[3 * i + 1] + vel[3 * i + 2] * pos[3 * i + 2]) / (maxD * maxD);
        if (vn > 0) { vel[3 * i] -= vn * pos[3 * i]; vel[3 * i + 1] -= vn * pos[3 * i + 1]; vel[3 * i + 2] -= vn * pos[3 * i + 2]; }
      }
      const rl = Math.hypot(rv[3 * i], rv[3 * i + 1], rv[3 * i + 2]);
      if (rl > 0.6) { const s = 0.6 / rl; rv[3 * i] *= s; rv[3 * i + 1] *= s; rv[3 * i + 2] *= s; }
      sv[i] += (-wp * wp * sx[i] - 2 * 0.25 * wp * sv[i]) * h;
      sx[i] += sv[i] * h;
      sx[i] = clamp(sx[i], -0.5, 0.5);
      goo[i] *= gooFactor;
      const small = Math.abs(pos[3 * i]) + Math.abs(pos[3 * i + 1]) + Math.abs(pos[3 * i + 2]) < 1e-4 * R
        && Math.abs(vel[3 * i]) + Math.abs(vel[3 * i + 1]) + Math.abs(vel[3 * i + 2]) < 1e-3 * R
        && Math.abs(rv[3 * i]) + Math.abs(rv[3 * i + 1]) + Math.abs(rv[3 * i + 2]) < 1e-3
        && Math.abs(wv[3 * i]) + Math.abs(wv[3 * i + 1]) + Math.abs(wv[3 * i + 2]) < 1e-2
        && Math.abs(sx[i]) < 1e-3 && Math.abs(sv[i]) < 1e-2 && goo[i] < 1e-3;
      if (small) {
        for (let a = 0; a < 3; a++) { pos[3 * i + a] = 0; vel[3 * i + a] = 0; rv[3 * i + a] = 0; wv[3 * i + a] = 0; }
        sx[i] = 0; sv[i] = 0; goo[i] = 0; active[i] = 0;
      }
    }
    for (const f of flying) goo[f] *= gooFactor;
    step++;
  }

  // the last frame is the fully settled pose (snap whatever is still moving at the hard limit)
  {
    const last = frames[frames.length - 1];
    for (let i = 0; i < n; i++) {
      const o = i * STRIDE;
      if (status[i] === 2 && !active[i]) continue;
      last.set([0, 0, 0, 0, 0, 0, 1, 1, 1, 1], o);
    }
  }
  const sampleTimeStep = per * h;
  const finalDuration = step * h;

  const options = programOptionsFor(cfg, R);
  const frameAt = (t: number): { a: Float32Array; b: Float32Array; f: number } => {
    const tc = clamp(finiteOr(t, 0), 0, finalDuration);
    const x = tc / sampleTimeStep;
    // the final frame sits at finalDuration (not necessarily on the sample grid)
    const lastIdx = frames.length - 1;
    const gridLast = lastIdx - 1;
    if (x >= gridLast) {
      const t0 = gridLast * sampleTimeStep;
      const span = Math.max(finalDuration - t0, 1e-9);
      return { a: frames[gridLast], b: frames[lastIdx], f: clamp((tc - t0) / span, 0, 1) };
    }
    const i0 = Math.floor(x);
    return { a: frames[i0], b: frames[i0 + 1], f: x - i0 };
  };

  const traj: Trajectory = {
    config: cfg, seed, count: n, duration: finalDuration, hz, launchTime, arriveTime, startOffset, mass, leaves,
    sceneCentre: SC, sceneRadius: R, centreOfMass: plan.com, programOptions: options,
    frameState(t: number, out?: FrameState): FrameState {
      const fs = out && out.offset.length === 3 * n ? out : restFrameState(n, options);
      fs.options = options;
      const tc = clamp(finiteOr(t, 0), 0, finalDuration);
      fs.t = tc;
      let started = 0;
      // launchTime is non-decreasing: binary search
      let lo = 0, hi = n;
      while (lo < hi) { const mid = (lo + hi) >> 1; if (launchTime[mid] <= tc) lo = mid + 1; else hi = mid; }
      started = lo;
      fs.started = started;
      const { a, b, f } = frameAt(tc);
      for (let i = 0; i < n; i++) {
        const o = i * STRIDE;
        for (let k = 0; k < 3; k++) fs.offset[3 * i + k] = a[o + k] + (b[o + k] - a[o + k]) * f;
        let qx = a[o + 3] + (b[o + 3] - a[o + 3]) * f, qy = a[o + 4] + (b[o + 4] - a[o + 4]) * f;
        let qz = a[o + 5] + (b[o + 5] - a[o + 5]) * f, qw = a[o + 6] + (b[o + 6] - a[o + 6]) * f;
        // shortest-arc: flip b towards a
        const d = a[o + 3] * b[o + 3] + a[o + 4] * b[o + 4] + a[o + 5] * b[o + 5] + a[o + 6] * b[o + 6];
        if (d < 0) {
          qx = a[o + 3] + (-b[o + 3] - a[o + 3]) * f; qy = a[o + 4] + (-b[o + 4] - a[o + 4]) * f;
          qz = a[o + 5] + (-b[o + 5] - a[o + 5]) * f; qw = a[o + 6] + (-b[o + 6] - a[o + 6]) * f;
        }
        const ql = Math.hypot(qx, qy, qz, qw) || 1;
        fs.quat[4 * i] = qx / ql; fs.quat[4 * i + 1] = qy / ql; fs.quat[4 * i + 2] = qz / ql; fs.quat[4 * i + 3] = qw / ql;
        fs.scale[i] = a[o + 7] + (b[o + 7] - a[o + 7]) * f;
        fs.kMul[i] = a[o + 8] + (b[o + 8] - a[o + 8]) * f;
        fs.arrived[i] = tc >= arriveTime[i] ? 1 : 0;
      }
      return fs;
    },
  };
  return traj;
}

/** Index of the newest primitive still in flight at this frame (for highlighting), or null. */
export function newestFlying(fs: FrameState): number | null {
  for (let i = fs.started - 1; i >= 0; i--) if (!fs.arrived[i]) return i;
  return null;
}
