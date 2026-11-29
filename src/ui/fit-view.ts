/**
 * "3D view" of a finished fit: RaymarchView + style toggles, primitive tree,
 * a step stepper and the selection state shared between them. DOM structure
 * lives in index.html; this module only wires it up.
 */

import type { BoundingBox } from '../mesh/types';
import type { EncodedRPN } from '../rpn/encode';
import { buildSteps, encodeSteps, type BuildStep } from '../rpn/prefix';
import type { SdfNode } from '../rpn/tree';
import {
  RaymarchView, attachOrbitControls, createTreeView, primitiveColorCss,
  type ReferenceVolume, type RaymarchStyle, type TreeView,
} from '../viz';
import type { SequenceFrame } from '../viz/recorder';
import { clampVisibleCount, formatStepLabel, newestRange, stepPrimitives } from './animation-plan';

const byId = <T extends HTMLElement>(id: string) => {
  const e = document.getElementById(id);
  if (!e) throw new Error(`missing element #${id}`);
  return e as T;
};

export interface FitViewElements {
  canvas: HTMLCanvasElement;
  container: HTMLElement;
  treeContainer: HTMLElement;
  stepSlider: HTMLInputElement;
  stepLabel: HTMLElement;
  stepPrev: HTMLButtonElement;
  stepNext: HTMLButtonElement;
  selection: HTMLElement;
  toggles: Record<'ghost' | 'shadows' | 'ao' | 'ground' | 'edges' | 'color' | 'light', HTMLInputElement>;
}

export function queryFitViewElements(): FitViewElements {
  return {
    canvas: byId('view3d-canvas'),
    container: byId('view3d-container'),
    treeContainer: byId('tree-container'),
    stepSlider: byId('step-slider'),
    stepLabel: byId('step-label'),
    stepPrev: byId('step-prev'),
    stepNext: byId('step-next'),
    selection: byId('selection-info'),
    toggles: {
      ghost: byId('v3-ghost'), shadows: byId('v3-shadows'), ao: byId('v3-ao'), ground: byId('v3-ground'),
      edges: byId('v3-edges'), color: byId('v3-color'), light: byId('v3-light'),
    },
  };
}

/**
 * Applies SequenceFrames to a view: swaps the prefix program only when the step
 * changes, sets grow-in blend, highlight and camera, and renders. With
 * `primitivesPerStep` > 1, step k grows primitives k*b .. k*b+b-1 together.
 */
export function makeFrameApplier(
  view: RaymarchView, programs: (EncodedRPN | Float32Array)[], highlightNewest: boolean, primitivesPerStep = 1
) {
  let loaded = -1;
  return (f: SequenceFrame): void => {
    const r = stepPrimitives(f.stepIndex, primitivesPerStep, programs.length);
    if (r.last !== loaded) {
      view.setProgram(programs[r.last], undefined, { reframe: false });
      loaded = r.last;
    }
    const h = newestRange(f, programs.length, highlightNewest, primitivesPerStep);
    view.setHighlight(h ? h.first : null, h?.last);
    view.setGrow(r.first, f.blend, r.last);
    view.setCamera({ azimuth: f.azimuth, elevation: f.elevation });
    view.render();
  };
}

export class FitView {
  readonly view: RaymarchView;
  readonly steps: BuildStep[];
  /** Program after k+1 primitives; the last entry is the exact fitted program. */
  readonly programs: (EncodedRPN | Float32Array)[];
  private readonly tree: TreeView;
  private readonly detachOrbit: () => void;
  private readonly ro: ResizeObserver;
  private visible: number;
  private selected: number | null = null;
  private animating = false;
  private destroyed = false;
  /** Fired when the user changes selection/step manually (so playback can pause). */
  onUserInteract: (() => void) | null = null;

  constructor(
    readonly device: GPUDevice,
    readonly reference: ReferenceVolume,
    readonly bounds: BoundingBox,
    readonly fittedTree: SdfNode,
    fittedProgram: Float32Array,
    private readonly els: FitViewElements
  ) {
    this.steps = buildSteps(fittedTree);
    this.programs = encodeSteps(this.steps);
    this.programs[this.programs.length - 1] = fittedProgram;
    this.visible = this.steps.length;

    this.view = new RaymarchView(device, els.canvas);
    this.view.setProgram(fittedProgram, bounds);
    this.view.setReference(reference);
    this.view.setCamera({ azimuth: 35, elevation: 20 });
    this.applyStyle();
    this.detachOrbit = attachOrbitControls(els.canvas, this.view);

    els.treeContainer.textContent = '';
    this.tree = createTreeView(els.treeContainer, fittedTree, {
      onSelect: (i) => this.userSelect(i),
      primitiveColor: primitiveColorCss,
    });

    // click (not drag) in the 3D view picks a primitive
    let down: { x: number; y: number } | null = null;
    els.canvas.addEventListener('pointerdown', this.onDown = (e) => { down = { x: e.clientX, y: e.clientY }; });
    els.canvas.addEventListener('pointerup', this.onUp = (e) => {
      if (!down || Math.hypot(e.clientX - down.x, e.clientY - down.y) > 4) { down = null; return; }
      down = null;
      const r = els.canvas.getBoundingClientRect();
      const hit = this.view.pick(e.clientX - r.left, e.clientY - r.top);
      this.userSelect(hit);
    });

    for (const t of Object.values(els.toggles)) t.addEventListener('change', this.onToggle);
    els.stepSlider.addEventListener('input', this.onSlider);
    els.stepPrev.addEventListener('click', this.onPrev);
    els.stepNext.addEventListener('click', this.onNext);

    els.stepSlider.min = '1';
    els.stepSlider.max = String(this.steps.length);
    this.syncStepper();
    this.setSelectionInfo();
    this.ro = new ResizeObserver(() => this.resizeAndRender());
    this.ro.observe(els.container);
    this.resizeAndRender();
  }

  private onDown: (e: PointerEvent) => void;
  private onUp: (e: PointerEvent) => void;
  private onToggle = () => { this.applyStyle(); this.render(); };
  private onSlider = () => { this.interact(); this.setVisibleCount(parseInt(this.els.stepSlider.value, 10)); };
  private onPrev = () => { this.interact(); this.setVisibleCount(this.visible - 1); };
  private onNext = () => { this.interact(); this.setVisibleCount(this.visible + 1); };

  get stepCount(): number { return this.steps.length; }
  get visibleCount(): number { return this.visible; }
  get selectedPrimitive(): number | null { return this.selected; }

  /** Current on-page style (as set by the toggles). */
  getStyle(): RaymarchStyle { return this.view.getStyle(); }

  private interact(): void { this.onUserInteract?.(); }

  private applyStyle(): void {
    const t = this.els.toggles;
    this.view.setStyle({
      ghost: t.ghost.checked, shadows: t.shadows.checked, ambientOcclusion: t.ao.checked, ground: t.ground.checked,
      edges: t.edges.checked, colorByPrimitive: t.color.checked, theme: t.light.checked ? 'light' : 'dark',
    });
  }

  resizeAndRender(): void {
    if (this.destroyed || !this.els.canvas.clientWidth) return; // hidden tab
    this.view.resize();
    this.render();
  }

  render(): void {
    if (!this.destroyed && this.els.canvas.clientWidth) this.view.render();
  }

  private userSelect(i: number | null): void {
    if (this.animating) this.interact();
    // selecting a primitive that is not shown yet reveals it
    if (i !== null && i >= this.visible) this.setVisibleCount(i + 1, false);
    this.select(this.selected === i ? null : i);
  }

  /** Highlight primitive i (null clears) in both the 3D view and the tree. */
  select(i: number | null): void {
    this.selected = i;
    this.view.setHighlight(i);
    this.tree.setHighlight(i);
    this.setSelectionInfo();
    this.render();
  }

  private setSelectionInfo(): void {
    const i = this.selected;
    this.els.selection.textContent = i === null
      ? 'Click a primitive in the tree or the 3D view to highlight it.'
      : `${i + 1}. ${this.steps[i]?.label ?? ''}`;
    this.els.selection.style.borderLeftColor = i === null ? '' : primitiveColorCss(i);
  }

  /** Show only the first k primitives (static, no animation). */
  setVisibleCount(k: number, keepSelection = true): void {
    this.visible = clampVisibleCount(k, this.steps.length);
    this.view.setProgram(this.programs[this.visible - 1], undefined, { reframe: false });
    this.view.setGrow(null);
    this.view.setHighlight(keepSelection ? this.selected : null);
    this.tree.setVisibleCount(this.visible);
    this.syncStepper();
    this.render();
  }

  private syncStepper(): void {
    const e = this.els, n = this.steps.length;
    e.stepSlider.value = String(this.visible);
    e.stepLabel.textContent = formatStepLabel(this.visible, n);
    e.stepPrev.disabled = this.animating || this.visible <= 1;
    e.stepNext.disabled = this.animating || this.visible >= n;
    e.stepSlider.disabled = this.animating || n <= 1;
  }

  /** Disable manual stepping while a sequence is running or recording. */
  setBusy(busy: boolean): void {
    this.animating = busy;
    this.syncStepper();
  }

  /** Playback entry point: frame applier for the on-page view plus tree/stepper sync. */
  makePlaybackApplier(highlightNewest: boolean, primitivesPerStep = 1): (f: SequenceFrame) => void {
    const apply = makeFrameApplier(this.view, this.programs, highlightNewest, primitivesPerStep);
    return (f) => {
      apply(f);
      const k = stepPrimitives(f.stepIndex, primitivesPerStep, this.steps.length).last + 1;
      if (k !== this.visible) {
        this.visible = k;
        this.tree.setVisibleCount(k);
        this.syncStepper();
      }
      const h = newestRange(f, this.steps.length, highlightNewest, primitivesPerStep);
      this.selected = h ? h.first : null;
      this.tree.setHighlight(h ? h.first : null, h?.last);
      this.setSelectionInfo();
    };
  }

  /** Back to a static state at the currently shown step (after pause / end of playback). */
  settle(): void {
    this.setVisibleCount(this.visible);
    this.select(this.selected);
  }

  /** Make the full fit visible with no highlight. */
  showAll(): void {
    this.selected = null;
    this.tree.setHighlight(null);
    this.setSelectionInfo();
    this.setVisibleCount(this.steps.length, false);
  }

  /** Start frame for animation orbit */
  get azimuth(): number { return this.view.getCamera().azimuth; }

  destroy(): void {
    if (this.destroyed) return;
    this.destroyed = true;
    this.ro.disconnect();
    this.detachOrbit();
    this.els.canvas.removeEventListener('pointerdown', this.onDown);
    this.els.canvas.removeEventListener('pointerup', this.onUp);
    for (const t of Object.values(this.els.toggles)) t.removeEventListener('change', this.onToggle);
    this.els.stepSlider.removeEventListener('input', this.onSlider);
    this.els.stepPrev.removeEventListener('click', this.onPrev);
    this.els.stepNext.removeEventListener('click', this.onNext);
    this.tree.destroy();
    this.view.destroy();
  }
}
