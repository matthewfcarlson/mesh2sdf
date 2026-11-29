/**
 * Pure DOM builder for the physical fly-in controls: a style selector
 * ('Grow in place' | 'Fly-in (physics)'), a preset dropdown, a seed and
 * (folded in a <details>) sliders / selects for the PhysicsConfig fields.
 * Launch spacing, batch size and the final hold come from the animation
 * panel's own step inputs, so they have no slider here. Takes the `document`
 * (so it can be tested with a tiny fake) and returns the element plus accessors.
 */

import { resolvePhysicsConfig, type PhysicsConfig } from './physics';
import { PHYSICS_PRESETS, getPreset } from './presets';

export type AnimationStyle = 'grow' | 'flyin';
export const STYLE_LABELS: Record<AnimationStyle, string> = { grow: 'Grow in place', flyin: 'Fly-in (physics)' };

export interface SliderSpec { key: keyof PhysicsConfig; label: string; min: number; max: number; step: number }
export interface SelectSpec { key: keyof PhysicsConfig; label: string; options: string[] }

export const PHYSICS_SLIDERS: SliderSpec[] = [
  { key: 'flightSeconds', label: 'Flight time (s)', min: 0.2, max: 4, step: 0.05 },
  { key: 'launchDistance', label: 'Launch distance (radii)', min: 0.5, max: 8, step: 0.1 },
  { key: 'gravity', label: 'Gravity (fall acceleration)', min: 0, max: 1, step: 0.01 },
  { key: 'overshoot', label: 'Overshoot', min: 0, max: 1.5, step: 0.01 },
  { key: 'stiffness', label: 'Settle stiffness', min: 10, max: 600, step: 1 },
  { key: 'damping', label: 'Settle damping', min: 0.05, max: 2, step: 0.01 },
  { key: 'pushStrength', label: 'Push strength', min: 0, max: 1, step: 0.01 },
  { key: 'pushRange', label: 'Push range (radii)', min: 0, max: 1.5, step: 0.01 },
  { key: 'tumbleTurns', label: 'Tumble (turns)', min: 0, max: 4, step: 0.05 },
  { key: 'gooAmount', label: 'Goo (blend boost)', min: 0, max: 8, step: 0.1 },
  { key: 'gooDecay', label: 'Goo decay (1/s)', min: 0.2, max: 12, step: 0.1 },
  { key: 'squash', label: 'Squash pulse', min: 0, max: 0.6, step: 0.01 },
  { key: 'massInfluence', label: 'Mass influence', min: 0, max: 1.5, step: 0.05 },
];

export const PHYSICS_SELECTS: SelectSpec[] = [
  { key: 'pathStyle', label: 'Path', options: ['straight', 'arc', 'spiral', 'ballistic'] },
  { key: 'launchMode', label: 'Launch direction', options: ['radial outward', 'from above', 'random', 'alternating sides'] },
  { key: 'massMode', label: 'Mass model', options: ['uniform', 'radius', 'volume'] },
];

export interface PhysicsControlsOptions {
  config?: Partial<PhysicsConfig>;
  preset?: string;
  style?: AnimationStyle;
  seed?: number;
  /** Called after any change with the full resolved config, the preset name ('Custom' once edited) and the style. */
  onChange?: (state: PhysicsControlsState) => void;
}

export interface PhysicsControlsState { style: AnimationStyle; preset: string; config: PhysicsConfig; seed: number }

export interface PhysicsControls {
  element: HTMLElement;
  getState(): PhysicsControlsState;
  setPreset(name: string): void;
  setStyle(style: AnimationStyle): void;
  /** Enable / disable every input (e.g. while recording). */
  setDisabled(disabled: boolean): void;
}

export function buildPhysicsControls(doc: Document, options: PhysicsControlsOptions = {}): PhysicsControls {
  let style: AnimationStyle = options.style ?? 'flyin';
  let seed = Math.round(Number.isFinite(options.seed) ? options.seed! : 1);
  let preset = options.preset ?? PHYSICS_PRESETS[0].name;
  let config = options.config ? resolvePhysicsConfig({ ...getPreset(preset), ...options.config }) : getPreset(preset);
  if (options.config) preset = 'Custom';

  const el = (tag: string, text?: string, cls?: string): HTMLElement => {
    const e = doc.createElement(tag);
    if (text !== undefined) e.textContent = text;
    if (cls) e.className = cls;
    return e;
  };
  const root = el('div', undefined, 'physics-controls');
  const labelled = (label: string, input: HTMLElement): HTMLElement => {
    const row = el('label', undefined, 'physics-row');
    row.appendChild(el('span', label));
    row.appendChild(input);
    return row;
  };
  const makeSelect = (values: string[], value: string): HTMLSelectElement => {
    const s = doc.createElement('select') as HTMLSelectElement;
    for (const v of values) {
      const o = doc.createElement('option') as HTMLOptionElement;
      o.value = v; o.textContent = v;
      s.appendChild(o);
    }
    s.value = value;
    return s;
  };

  const styleSel = makeSelect(Object.values(STYLE_LABELS), STYLE_LABELS[style]);
  const presetSel = makeSelect([...PHYSICS_PRESETS.map((p) => p.name), 'Custom'], preset);
  const body = el('div', undefined, 'physics-body');
  const desc = el('div', undefined, 'physics-description');
  const details = el('details', undefined, 'physics-details');
  details.appendChild(el('summary', 'Physics settings'));
  const seedIn = doc.createElement('input') as HTMLInputElement;
  seedIn.type = 'number';
  seedIn.step = '1';
  seedIn.value = String(seed);

  const sliders = new Map<keyof PhysicsConfig, { input: HTMLInputElement; out: HTMLElement }>();
  const selects = new Map<keyof PhysicsConfig, HTMLSelectElement>();

  const emit = () => options.onChange?.({ style, preset, config, seed });
  const sync = () => {
    presetSel.value = preset;
    styleSel.value = STYLE_LABELS[style];
    body.style.display = style === 'flyin' ? '' : 'none';
    desc.textContent = PHYSICS_PRESETS.find((p) => p.name === preset)?.description ?? 'Custom settings';
    for (const [k, { input, out }] of sliders) {
      const v = config[k] as number;
      input.value = String(v);
      out.textContent = String(Math.round(v * 100) / 100);
    }
    for (const [k, s] of selects) s.value = String(config[k]);
  };

  for (const spec of PHYSICS_SLIDERS) {
    const input = doc.createElement('input') as HTMLInputElement;
    input.type = 'range';
    input.min = String(spec.min); input.max = String(spec.max); input.step = String(spec.step);
    const out = el('output');
    const wrap = el('span', undefined, 'physics-slider');
    wrap.appendChild(input);
    wrap.appendChild(out);
    sliders.set(spec.key, { input, out });
    input.addEventListener('input', () => {
      config = resolvePhysicsConfig({ ...config, [spec.key]: parseFloat(input.value) });
      preset = 'Custom';
      sync();
      emit();
    });
    details.appendChild(labelled(spec.label, wrap));
  }
  for (const spec of PHYSICS_SELECTS) {
    const s = makeSelect(spec.options, String(config[spec.key]));
    selects.set(spec.key, s);
    s.addEventListener('change', () => {
      config = resolvePhysicsConfig({ ...config, [spec.key]: s.value });
      preset = 'Custom';
      sync();
      emit();
    });
    details.appendChild(labelled(spec.label, s));
  }

  const setPreset = (name: string) => {
    if (name === 'Custom') { preset = 'Custom'; sync(); emit(); return; }
    if (!PHYSICS_PRESETS.some((p) => p.name === name)) return;
    preset = name;
    config = getPreset(name);
    sync();
    emit();
  };
  const setStyle = (s: AnimationStyle) => { style = s; sync(); emit(); };

  styleSel.addEventListener('change', () => {
    const entry = (Object.entries(STYLE_LABELS) as [AnimationStyle, string][]).find(([, l]) => l === styleSel.value);
    if (entry) setStyle(entry[0]);
  });
  presetSel.addEventListener('change', () => setPreset(presetSel.value));
  seedIn.addEventListener('input', () => {
    const v = parseInt(seedIn.value, 10);
    if (!Number.isFinite(v)) return;
    seed = v;
    emit();
  });

  root.appendChild(labelled('Style', styleSel));
  body.appendChild(labelled('Preset', presetSel));
  body.appendChild(desc);
  body.appendChild(labelled('Seed', seedIn));
  body.appendChild(details);
  root.appendChild(body);
  sync();

  const setDisabled = (d: boolean) => {
    styleSel.disabled = d; presetSel.disabled = d; seedIn.disabled = d;
    for (const { input } of sliders.values()) input.disabled = d;
    for (const s of selects.values()) s.disabled = d;
  };

  return { element: root, getState: () => ({ style, preset, config, seed }), setPreset, setStyle, setDisabled };
}
