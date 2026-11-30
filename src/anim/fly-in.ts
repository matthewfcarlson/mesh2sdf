/**
 * Fly-in build-up planning for the animation panel (pure, Node-testable).
 *
 * The panel's timing inputs keep their meaning: primitives launch in groups of
 * `primitivesPerStep` (the same batching as the grow animation, see
 * suggestedTiming), one group every `secondsPerPrimitive + holdSeconds`
 * seconds, and `finalHoldSeconds` is the settle after the last arrival. The
 * camera spins at `spinDegreesPerSecond` from the current azimuth, and every
 * launch point is off-screen for the camera at its own launch time.
 *
 * Frame i of a preview or recording shows time frameTime(i) = min(i / fps,
 * duration); the last frame is exactly `duration`, where every primitive is
 * at rest (Trajectory.frameState is a pure function of t, so frames can be
 * rendered in any order, e.g. by the WebCodecs exporter).
 */

import type { BoundingBox } from '../mesh/types';
import type { BuildStep } from '../rpn/prefix';
import { MAX_FRAMES, type AnimationSettings } from '../ui/animation-plan';
import { simulate, spinCameraAt, sphereOffscreen, type FrameState, type PhysicsConfig, type Trajectory, type V3 } from './physics';
import { getPreset } from './presets';

export interface FlyInOptions {
  /** Preset name (PHYSICS_PRESETS) the config is merged onto, or 'Custom' */
  preset: string;
  /** Overrides on top of the preset (e.g. the full config from the physics controls) */
  config?: Partial<PhysicsConfig>;
  seed: number;
}

/** What the plan needs from the view: framing of the full fit and the current camera. */
export interface FlyInFraming {
  target: V3;
  radius: number;
}
export interface FlyInCamera {
  azimuth: number;
  /** Eye distance in scene radii */
  distance: number;
  /** Vertical field of view, degrees (default 35) */
  fov?: number;
}

export interface FlyInPlan {
  trajectory: Trajectory;
  fps: number;
  frameCount: number;
  /** Seconds of animation (frameCount / fps) */
  duration: number;
  /** Simulation end (frameTime of the last frame) */
  simDuration: number;
  tooLong: boolean;
  primitiveCount: number;
  batchSize: number;
  groupCount: number;
  startAzimuth: number;
  elevation: number;
  spinDegreesPerSecond: number;
  /** Fitting volume (rays clipped to it once everything has landed) */
  bounds: BoundingBox;
  /** Volume containing the launch points (rays are clipped to it while pieces fly) */
  rayBounds: BoundingBox;
  /** Simulation time of frame i */
  frameTime(i: number): number;
  /** Orbit camera at simulation time t */
  cameraAt(t: number): { azimuth: number; elevation: number };
}

/** Physics config the panel settings and fly-in options resolve to. */
export function flyInConfig(
  settings: AnimationSettings, opts: FlyInOptions, framing: FlyInFraming, camera: FlyInCamera, aspect: number,
): Partial<PhysicsConfig> {
  return {
    ...getPreset(opts.preset),
    ...(opts.config ?? {}),
    batchSize: settings.primitivesPerStep,
    launchGap: Math.max(0.02, settings.secondsPerPrimitive + settings.holdSeconds),
    settleSeconds: settings.finalHoldSeconds,
    leadIn: 0,
    sceneRadius: framing.radius,
    sceneCentre: [...framing.target] as V3,
    cameras: [],
    spin: {
      target: [...framing.target] as V3,
      radius: framing.radius,
      distance: camera.distance,
      fovDeg: camera.fov ?? 35,
      aspect: Math.max(0.1, aspect),
      elevation: settings.elevation,
      azimuth0: camera.azimuth,
      degPerSec: settings.spinDegreesPerSecond,
    },
  };
}

/**
 * Ray clip volume for the flight: the fitting volume grown to contain every
 * launch sphere (capped at `maxRadii` scene radii from the centre). x/z stay
 * centred on the original volume (the ground shadow fades around its centre)
 * and min.y is kept, so pieces launched from below rise out of the ground.
 */
export function flyInRayBounds(traj: Trajectory, bounds: BoundingBox, maxRadii = 10): BoundingBox {
  const c: V3 = [(bounds.min.x + bounds.max.x) / 2, (bounds.min.y + bounds.max.y) / 2, (bounds.min.z + bounds.max.z) / 2];
  const cap = maxRadii * traj.sceneRadius;
  let hx = (bounds.max.x - bounds.min.x) / 2, hz = (bounds.max.z - bounds.min.z) / 2, maxY = bounds.max.y;
  for (let i = 0; i < traj.count; i++) {
    const l = traj.leaves[i], o = traj.startOffset[i];
    const r = l.radius * 1.05;
    hx = Math.max(hx, Math.min(cap, Math.abs(l.centre[0] + o[0] - c[0]) + r));
    hz = Math.max(hz, Math.min(cap, Math.abs(l.centre[2] + o[2] - c[2]) + r));
    maxY = Math.max(maxY, Math.min(c[1] + cap, l.centre[1] + o[1] + r));
  }
  return { min: { x: c[0] - hx, y: bounds.min.y, z: c[2] - hz }, max: { x: c[0] + hx, y: maxY, z: c[2] + hz } };
}

/** Plan a fly-in build of `steps` (buildSteps of the fitted tree). */
export function planFlyIn(
  settings: AnimationSettings, steps: BuildStep[], opts: FlyInOptions, framing: FlyInFraming, camera: FlyInCamera,
  bounds: BoundingBox, aspect = settings.width / settings.height,
): FlyInPlan {
  const traj = simulate(flyInConfig(settings, opts, framing, camera, aspect), steps, opts.seed);
  const fps = settings.fps;
  const simDuration = traj.duration;
  const frameCount = Math.ceil(simDuration * fps - 1e-9) + 1;
  const batchSize = traj.config.batchSize;
  const startAzimuth = camera.azimuth, elevation = settings.elevation, spin = settings.spinDegreesPerSecond;
  return {
    trajectory: traj, fps, frameCount, duration: frameCount / fps, simDuration, tooLong: frameCount > MAX_FRAMES,
    primitiveCount: traj.count, batchSize, groupCount: Math.ceil(traj.count / batchSize),
    startAzimuth, elevation, spinDegreesPerSecond: spin,
    bounds, rayBounds: flyInRayBounds(traj, bounds),
    frameTime: (i) => (i >= frameCount - 1 ? simDuration : Math.max(0, Math.min(simDuration, i / fps))),
    cameraAt: (t) => ({ azimuth: startAzimuth + spin * t, elevation }),
  };
}

/**
 * Number of leading primitives to put in the rendered program at a frame:
 * the prefix up to the last launched primitive whose bounding sphere is on
 * screen (or has landed). A piece still off-screen would otherwise still cast
 * its soft shadow on the visible ground (frame 0 showed it).
 */
export function enteredCount(traj: Trajectory, fs: FrameState): number {
  const spin = traj.config.spin;
  const n = Math.min(Math.floor(fs.started), traj.count);
  if (!spin) return n;
  const cam = spinCameraAt(spin, fs.t);
  for (let i = n - 1; i >= 0; i--) {
    if (fs.arrived[i]) return i + 1;
    const l = traj.leaves[i];
    const c: V3 = [l.centre[0] + fs.offset[3 * i], l.centre[1] + fs.offset[3 * i + 1], l.centre[2] + fs.offset[3 * i + 2]];
    if (!sphereOffscreen(cam, c, l.radius * 1.05)) return i + 1;
  }
  return 0;
}

/**
 * Primitives to highlight in a fly-in frame: the newest launch group that
 * still has a piece in flight (null once everything has landed or when disabled).
 */
export function flyInHighlight(fs: FrameState, batchSize: number, enabled: boolean): { first: number; last: number } | null {
  if (!enabled) return null;
  const b = Math.max(1, Math.floor(batchSize));
  for (let i = fs.started - 1; i >= 0; i--) {
    if (fs.arrived[i]) continue;
    const first = i - (i % b);
    return { first, last: Math.min(fs.started - 1, first + b - 1) };
  }
  return null;
}

export function formatFlyInSummary(p: FlyInPlan, formatDuration: (s: number) => string): string {
  if (p.tooLong) return `${p.frameCount} frames: too long, reduce time or fps`;
  const groups = p.batchSize > 1 ? `${p.groupCount} launch groups of ${p.batchSize}` : `${p.primitiveCount} launches`;
  return `Fly-in: ${groups}, ${p.frameCount} frames, ${formatDuration(p.duration)} at ${p.fps} fps`;
}
