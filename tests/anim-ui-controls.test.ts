import { describe, expect, it } from 'vitest';
import { buildPhysicsControls, PHYSICS_SLIDERS } from '../src/anim/ui-controls';
import { PHYSICS_PRESETS, getPreset } from '../src/anim/presets';

/** Minimal fake DOM: just enough for the builder. */
class FakeEl {
  children: FakeEl[] = [];
  listeners: Record<string, (() => void)[]> = {};
  style: Record<string, string> = {};
  value = '';
  textContent = '';
  className = '';
  type = '';
  disabled = false;
  min = ''; max = ''; step = '';
  constructor(public tag: string) {}
  get firstChild() { return this.children[0] ?? null; }
  appendChild(c: FakeEl) { this.children.push(c); return c; }
  insertBefore(c: FakeEl, ref: FakeEl | null) { const i = ref ? this.children.indexOf(ref) : -1; this.children.splice(i < 0 ? this.children.length : i, 0, c); return c; }
  addEventListener(ev: string, fn: () => void) { (this.listeners[ev] ??= []).push(fn); }
  fire(ev: string) { for (const f of this.listeners[ev] ?? []) f(); }
  find(pred: (e: FakeEl) => boolean): FakeEl[] { return [...(pred(this) ? [this] : []), ...this.children.flatMap((c) => c.find(pred))]; }
}
const fakeDoc = { createElement: (t: string) => new FakeEl(t) } as unknown as Document;

describe('buildPhysicsControls', () => {
  it('builds a slider per field plus selects and reports changes', () => {
    const events: { preset: string; style: string; gravity: number }[] = [];
    const c = buildPhysicsControls(fakeDoc, {
      onChange: (s) => events.push({ preset: s.preset, style: s.style, gravity: s.config.gravity }),
    });
    const root = c.element as unknown as FakeEl;
    const ranges = root.find((e) => e.tag === 'input' && e.type === 'range');
    expect(ranges.length).toBe(PHYSICS_SLIDERS.length);
    expect(c.getState().config).toEqual(getPreset(PHYSICS_PRESETS[0].name));

    const g = PHYSICS_SLIDERS.findIndex((s) => s.key === 'gravity');
    ranges[g].value = '0.2';
    ranges[g].fire('input');
    expect(events.at(-1)).toMatchObject({ preset: 'Custom', gravity: 0.2 });

    c.setPreset('Magnetic');
    expect(c.getState().preset).toBe('Magnetic');
    expect(c.getState().config.gravity).toBe(getPreset('Magnetic').gravity);
    expect(ranges[g].value).toBe(String(getPreset('Magnetic').gravity));
  });

  it('hides the physics body for the grow style', () => {
    const c = buildPhysicsControls(fakeDoc, { style: 'flyin' });
    const body = (c.element as unknown as FakeEl).children.find((e) => e.className === 'physics-body')!;
    expect(body.style.display).toBe('');
    c.setStyle('grow');
    expect(body.style.display).toBe('none');
    expect(c.getState().style).toBe('grow');
  });

  it('reports seed edits and disables every input', () => {
    const seen: number[] = [];
    const c = buildPhysicsControls(fakeDoc, { seed: 4, onChange: (s) => seen.push(s.seed) });
    expect(c.getState().seed).toBe(4);
    const root = c.element as unknown as FakeEl;
    const seed = root.find((e) => e.tag === 'input' && e.type === 'number')[0];
    seed.value = '17';
    seed.fire('input');
    expect(seen.at(-1)).toBe(17);
    c.setDisabled(true);
    const all = root.find((e) => e.tag === 'input' || e.tag === 'select');
    expect(all.length).toBeGreaterThan(PHYSICS_SLIDERS.length);
    expect(all.every((e) => e.disabled)).toBe(true);
  });
});
