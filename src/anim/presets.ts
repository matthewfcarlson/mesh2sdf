/** Named presets for the physical fly-in animation (partial configs merged onto the defaults). */

import { DEFAULT_PHYSICS_CONFIG, resolvePhysicsConfig, type PhysicsConfig } from './physics';

export interface PhysicsPreset {
  name: string;
  description: string;
  config: Partial<PhysicsConfig>;
}

export const PHYSICS_PRESETS: PhysicsPreset[] = [
  {
    name: 'Rain',
    description: 'Quick pieces drop in from above, many at once; crisp little bounces on the neighbours.',
    config: {
      launchMode: 'from above', pathStyle: 'straight', launchDistance: 1.5, flightSeconds: 0.55, overlap: 4.5,
      gravity: 1, overshoot: 0.25, stiffness: 160, damping: 0.3,
      pushStrength: 0.12, pushRange: 0.25, impactBoost: 1.5, pushTilt: 0.25,
      tumbleTurns: 0.15, gooAmount: 0.8, gooDecay: 4, squash: 0.12, massInfluence: 0.4, settleSeconds: 1.2,
    },
  },
  {
    name: 'Spiral galaxy',
    description: 'Pieces swirl in from far away along spiral arms, tumbling slowly into place; soft, floaty landings.',
    config: {
      launchMode: 'radial outward', pathStyle: 'spiral', launchDistance: 1.5, spiralTurns: 1.1, flightSeconds: 1.5,
      overlap: 5, gravity: 0.35, overshoot: 0.15, stiffness: 70, damping: 0.5,
      pushStrength: 0.1, pushRange: 0.4, impactBoost: 1, pushTilt: 0.4,
      tumbleTurns: 1.5, gooAmount: 1.2, gooDecay: 2.5, squash: 0.06, massInfluence: 0.3, settleSeconds: 1.8,
    },
  },
  {
    name: 'Magnetic',
    description: 'Pieces from every direction are pulled straight in, accelerating, and snap into place with a ringing shudder.',
    config: {
      launchMode: 'random', pathStyle: 'straight', launchDistance: 1.5, flightSeconds: 0.85, overlap: 3.5,
      gravity: 0.95, overshoot: 0.6, stiffness: 260, damping: 0.14,
      pushStrength: 0.18, pushRange: 0.45, impactBoost: 2.2, pushTilt: 0.5,
      tumbleTurns: 0, gooAmount: 1, gooDecay: 5, squash: 0.2, massInfluence: 0.5, settleSeconds: 1.8,
    },
  },
  {
    name: 'Gooey blobs',
    description: 'Pieces lob in from alternating sides on arcs and melt into the shape: big, slow-decaying blend width.',
    config: {
      launchMode: 'alternating sides', pathStyle: 'arc', arcBulge: 0.5, launchDistance: 1.5, flightSeconds: 1.1,
      overlap: 2.5, gravity: 0.5, overshoot: 0.2, stiffness: 55, damping: 0.4,
      pushStrength: 0.1, pushRange: 0.5, contactScale: 0.9, impactBoost: 1.2, pushTilt: 0.15,
      tumbleTurns: 0.3, gooAmount: 4, gooDecay: 1.4, gooWidth: 0.25, squash: 0.3, flyScale: 0.7,
      massInfluence: 0.2, settleSeconds: 2,
    },
  },
  {
    name: 'Heavy drop',
    description: 'Big pieces crash down ballistically one or two at a time; heavy shockwave pushes neighbours far and they wobble back slowly.',
    config: {
      launchMode: 'from above', pathStyle: 'ballistic', arcHeight: 0.6, launchDistance: 1.5, flightSeconds: 0.75,
      overlap: 1.6, gravity: 1, overshoot: 0.1, stiffness: 45, damping: 0.18,
      pushStrength: 0.3, pushRange: 0.3, impactBoost: 3, pushTilt: 0.7, maxDisplacement: 0.55,
      massMode: 'volume', massInfluence: 1, tumbleTurns: 0.1, gooAmount: 0.6, gooDecay: 3,
      squash: 0.25, settleSeconds: 2.2,
    },
  },
];

export const PRESET_NAMES: string[] = PHYSICS_PRESETS.map((p) => p.name);

/** Preset by name (case-insensitive) merged onto the defaults; unknown names give the defaults. */
export function getPreset(name: string, overrides: Partial<PhysicsConfig> = {}): PhysicsConfig {
  const p = PHYSICS_PRESETS.find((x) => x.name.toLowerCase() === name.toLowerCase());
  return resolvePhysicsConfig({ ...DEFAULT_PHYSICS_CONFIG, ...(p?.config ?? {}), ...overrides });
}
