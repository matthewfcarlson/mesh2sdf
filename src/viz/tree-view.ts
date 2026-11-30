/**
 * SVG diagram of an SdfNode tree. Layout math lives in tree-layout.ts.
 *
 * Large fits (> 40 primitives by default) are drawn compact and with the
 * chain folded into segments of 20 primitives (tree-layout.ts): a folded
 * segment is one dashed box (click to expand); clicking an operator of an
 * expanded segment folds it again. The segment holding the highlighted
 * primitive is expanded automatically (selection in the 3D view, playback).
 *
 * Colours come from CSS variables (--tv-*) with light defaults and dark overrides
 * (prefers-color-scheme, or `[data-theme="dark"]` on any ancestor); override them
 * on the container to restyle.
 */

import type { SdfNode } from '../rpn/tree';
import { DEFAULT_FOLD_SEGMENT, foldSegmentOf, layoutTree, type LayoutNode, type LayoutOptions, type TreeLayout } from './tree-layout';

export interface TreeViewOptions {
  onSelect?: (primitiveIndex: number) => void;
  layout?: LayoutOptions;
  /** Smallest scale before the container scrolls instead of shrinking further (default 0.6). */
  minScale?: number;
  /** How primitives not yet added are shown (default 'dim'). */
  hiddenMode?: 'dim' | 'hide';
  /** CSS colour for a primitive's swatch (e.g. primitiveColorCss to match the 3D view); omit for no swatch. */
  primitiveColor?: (primitiveIndex: number) => string;
}

export interface TreeView {
  setTree(root: SdfNode): void;
  /** Highlight a primitive (and the operator joining it), or primitives index..last; null clears. */
  setHighlight(primitiveIndex: number | null, last?: number): void;
  /** Only the first k primitives (and operators joining them) count as present; others are dimmed/hidden. */
  setVisibleCount(k: number | null): void;
  onSelect(cb: ((primitiveIndex: number) => void) | null): void;
  readonly svg: SVGSVGElement;
  destroy(): void;
}

const NS = 'http://www.w3.org/2000/svg';
const STYLE_ID = 'tree-view-styles';

const CSS = `
.tree-view{--tv-bg:transparent;--tv-op-fill:#eef1f6;--tv-op-stroke:#8793a8;--tv-prim-fill:#ffffff;--tv-prim-stroke:#5b6b86;
--tv-text:#1b2230;--tv-muted:#5d6a80;--tv-edge:#9aa6ba;--tv-accent:#d9480f;--tv-accent-soft:#ffe8cc;
--tv-chip-fill:#e3eafc;--tv-chip-text:#2b3f7a;--tv-subtract:#c92a2a;--tv-union:#2b8a3e;--tv-intersect:#7048e8;
overflow:auto;background:var(--tv-bg);font:12px/1.2 system-ui,-apple-system,Segoe UI,sans-serif}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]) .tree-view{--tv-op-fill:#242b38;--tv-op-stroke:#6c7a93;--tv-prim-fill:#1a1f29;--tv-prim-stroke:#8a9ab5;
--tv-text:#e6eaf2;--tv-muted:#9aa7bd;--tv-edge:#56627a;--tv-accent:#ffa94d;--tv-accent-soft:#4a3414;--tv-chip-fill:#2a3558;--tv-chip-text:#c5d0f5;
--tv-subtract:#ff8787;--tv-union:#69db7c;--tv-intersect:#b197fc}}
:root[data-theme="dark"] .tree-view{--tv-op-fill:#242b38;--tv-op-stroke:#6c7a93;--tv-prim-fill:#1a1f29;--tv-prim-stroke:#8a9ab5;
--tv-text:#e6eaf2;--tv-muted:#9aa7bd;--tv-edge:#56627a;--tv-accent:#ffa94d;--tv-accent-soft:#4a3414;--tv-chip-fill:#2a3558;--tv-chip-text:#c5d0f5;
--tv-subtract:#ff8787;--tv-union:#69db7c;--tv-intersect:#b197fc}
.tree-view svg{display:block;margin:0 auto}
.tree-view .tv-edge{fill:none;stroke:var(--tv-edge);stroke-width:1.5}
.tree-view .tv-box{fill:var(--tv-prim-fill);stroke:var(--tv-prim-stroke);stroke-width:1.5}
.tree-view .tv-op .tv-box{fill:var(--tv-op-fill);stroke:var(--tv-op-stroke)}
.tree-view .tv-op.tv-subtract .tv-box{stroke:var(--tv-subtract)}
.tree-view .tv-op.tv-union .tv-box,.tree-view .tv-op.tv-smoothUnion .tv-box{stroke:var(--tv-union)}
.tree-view .tv-op.tv-intersect .tv-box{stroke:var(--tv-intersect)}
.tree-view .tv-title{fill:var(--tv-text);font-weight:600;font-size:12px}
.tree-view .tv-detail{fill:var(--tv-muted);font-size:10.5px;font-variant-numeric:tabular-nums}
.tree-view .tv-chip{fill:var(--tv-chip-fill)}
.tree-view .tv-chip-text{fill:var(--tv-chip-text);font-size:10px}
.tree-view .tv-icon{fill:none;stroke:var(--tv-muted);stroke-width:1.4}
.tree-view .tv-node{transition:opacity .2s}
.tree-view .tv-prim{cursor:pointer}
.tree-view .tv-prim:focus{outline:none}
.tree-view .tv-prim:hover .tv-box,.tree-view .tv-prim:focus-visible .tv-box{stroke:var(--tv-accent)}
.tree-view .tv-hl .tv-box{stroke:var(--tv-accent);stroke-width:2.5;fill:var(--tv-accent-soft)}
.tree-view .tv-group .tv-box{fill:var(--tv-op-fill);stroke:var(--tv-op-stroke);stroke-dasharray:5 3}
.tree-view .tv-group,.tree-view .tv-foldable{cursor:pointer}
.tree-view .tv-group:hover .tv-box,.tree-view .tv-foldable:hover .tv-box{stroke:var(--tv-accent)}
.tree-view .tv-dim{opacity:.22}
.tree-view .tv-hide{opacity:0;pointer-events:none}
`;

function ensureStyles(doc: Document): void {
  if (doc.getElementById(STYLE_ID)) return;
  const s = doc.createElement('style');
  s.id = STYLE_ID;
  s.textContent = CSS;
  doc.head.appendChild(s);
}

function el<K extends keyof SVGElementTagNameMap>(tag: K, attrs: Record<string, string | number> = {}, parent?: Element): SVGElementTagNameMap[K] {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, String(v));
  parent?.appendChild(e);
  return e;
}

function icon(kind: string, g: SVGGElement, cx: number, cy: number): void {
  const t = el('g', { class: 'tv-icon', transform: `translate(${cx} ${cy})` }, g);
  switch (kind) {
    case 'sphere': el('circle', { r: 6 }, t); el('ellipse', { rx: 6, ry: 2.2 }, t); break;
    case 'box': el('rect', { x: -5, y: -4, width: 8, height: 8 }, t); el('path', { d: 'M-5 -4 L-2 -7 L6 -7 L6 1 L3 4 M3 -4 L6 -7' }, t); break;
    case 'cylinder': el('ellipse', { cy: -4, rx: 5, ry: 2 }, t); el('path', { d: 'M-5 -4 V4 A5 2 0 0 0 5 4 V-4' }, t); break;
    case 'torus': el('ellipse', { rx: 7, ry: 4 }, t); el('ellipse', { rx: 2.5, ry: 1.2 }, t); break;
    case 'plane': el('path', { d: 'M-7 3 L-3 -4 L7 -4 L3 3 Z' }, t); break;
    case 'roundBox': el('rect', { x: -6, y: -5, width: 12, height: 10, rx: 3 }, t); break;
    case 'capsule': el('rect', { x: -4, y: -7, width: 8, height: 14, rx: 4 }, t); break;
    case 'ellipsoid': el('ellipse', { rx: 7, ry: 4.5 }, t); el('ellipse', { rx: 7, ry: 1.6 }, t); break;
    case 'roundCone': el('path', { d: 'M-5 3 A5 5 0 0 0 5 3 L2.5 -5 A2.5 2.5 0 0 0 -2.5 -5 Z' }, t); break;
    case 'roundCylinder': el('rect', { x: -7, y: -3, width: 14, height: 6, rx: 3 }, t); break;
  }
}

const OP_SYMBOL: Record<string, string> = {
  union: '∪', smoothUnion: '∪', intersect: '∩', subtract: '−', smoothSubtract: '−',
};

function edgePath(a: LayoutNode, b: LayoutNode): string {
  const x1 = a.x, y1 = a.y + a.h / 2, x2 = b.x, y2 = b.y - b.h / 2;
  const my = (y1 + y2) / 2;
  return `M${x1} ${y1} C${x1} ${my} ${x2} ${my} ${x2} ${y2}`;
}

export function createTreeView(container: HTMLElement, root: SdfNode, options: TreeViewOptions = {}): TreeView {
  ensureStyles(container.ownerDocument);
  container.classList.add('tree-view');
  const minScale = options.minScale ?? 0.6;
  const hiddenMode = options.hiddenMode ?? 'dim';
  let select = options.onSelect ?? null;
  let layout: TreeLayout;
  let svg: SVGSVGElement = el('svg', { role: 'group' });
  let nodeEls = new Map<LayoutNode, SVGGElement>();
  let edgeEls: { path: SVGPathElement; to: LayoutNode }[] = [];
  let highlight: { first: number; last: number } | null = null;
  let visible: number | null = null;
  let tree = root;
  // folding: segments the user expanded, plus the one holding the highlight
  const userExpanded = new Set<number>();
  let autoSegment: number | null = null;
  const fold = options.layout?.fold;
  const segmentSize = typeof fold === 'object' && fold.segment ? fold.segment : DEFAULT_FOLD_SEGMENT;
  const foldOption = (): LayoutOptions['fold'] => {
    if (fold === false) return false;
    const expanded = new Set(userExpanded);
    if (autoSegment !== null) expanded.add(autoSegment);
    const base = typeof fold === 'object' ? fold : {};
    return fold === true ? { ...base, minPrimitives: -1, expanded } : { ...base, expanded };
  };
  const toggleSegment = (seg: number, open: boolean) => {
    if (open) userExpanded.add(seg);
    else { userExpanded.delete(seg); if (autoSegment === seg) autoSegment = null; }
    render(tree);
  };

  const render = (t: SdfNode) => {
    if (t !== tree) { userExpanded.clear(); autoSegment = null; }
    tree = t;
    const scrollTop = container.scrollTop, scrollLeft = container.scrollLeft;
    layout = layoutTree(t, { ...options.layout, fold: foldOption() });
    svg.remove();
    svg = el('svg', {
      viewBox: `0 0 ${layout.width} ${layout.height}`, role: 'group',
      'aria-label': `SDF tree with ${layout.primitiveCount} primitive${layout.primitiveCount === 1 ? '' : 's'}`,
      preserveAspectRatio: 'xMidYMin meet',
    });
    svg.style.width = `max(100%, ${Math.round(layout.width * minScale)}px)`;
    // tall trees (long chains) are not scaled up: they would only scroll further
    svg.style.maxWidth = `${Math.round(layout.width * (layout.height > 2 * layout.width ? 1 : 1.5))}px`;
    svg.style.aspectRatio = `${layout.width} / ${layout.height}`;
    const edgeG = el('g', {}, svg);
    edgeEls = layout.edges.map((e) => ({
      path: el('path', { class: 'tv-edge', d: edgePath(e.from, e.to) }, edgeG),
      to: e.to,
    }));
    nodeEls = new Map();
    for (const n of layout.nodes) {
      const isGroup = n.kind === 'group';
      const foldable = !isGroup && !n.isPrimitive && layout.segment > 0 && n.segment !== undefined;
      const cls = n.isPrimitive ? 'tv-prim' : isGroup ? 'tv-group' : `tv-op tv-${n.kind}${foldable ? ' tv-foldable' : ''}`;
      const g = el('g', { class: `tv-node ${cls}`, transform: `translate(${n.x} ${n.y})` }, svg);
      const desc = [n.title, n.detail, ...n.chips.map((c) => c.text)].filter(Boolean).join(', ');
      const t = el('title', {}, g);
      const segRange = (seg: number) => `${seg * layout.segment + 1}–${Math.min(layout.primitiveCount, (seg + 1) * layout.segment)}`;
      t.textContent = n.isPrimitive ? `Primitive ${n.primitiveIndex! + 1}: ${desc}`
        : isGroup ? `Folded: ${desc} (click to expand)`
        : `Operator: ${desc}${foldable ? ` (click to fold primitives ${segRange(n.segment!)})` : ''}`;
      if (isGroup || foldable) {
        const seg = n.segment!;
        g.setAttribute('role', 'button');
        g.setAttribute('tabindex', '0');
        g.setAttribute('aria-expanded', isGroup ? 'false' : 'true');
        g.setAttribute('aria-label', isGroup ? `Expand ${n.title}` : `Fold primitives ${segRange(seg)}`);
        const act = () => toggleSegment(seg, isGroup);
        g.addEventListener('click', act);
        g.addEventListener('keydown', (ev) => {
          if (ev.key === 'Enter' || ev.key === ' ') { ev.preventDefault(); act(); }
        });
      }
      if (n.isPrimitive) {
        g.setAttribute('role', 'button');
        g.setAttribute('tabindex', '0');
        g.setAttribute('aria-label', `Primitive ${n.primitiveIndex! + 1}: ${desc}`);
        const idx = n.primitiveIndex!;
        g.addEventListener('click', () => select?.(idx));
        g.addEventListener('keydown', (ev) => {
          if (ev.key === 'Enter' || ev.key === ' ') { ev.preventDefault(); select?.(idx); }
        });
      }
      const top = -n.h / 2;
      el('rect', { class: 'tv-box', x: -n.w / 2, y: top, width: n.w, height: n.h, rx: n.isPrimitive ? 6 : n.h / 2 - 2 }, g);
      const ty = top + (n.detail ? 18 : 27);
      if (n.isPrimitive) {
        if (options.primitiveColor) {
          const sw = el('rect', { class: 'tv-swatch', x: -n.w / 2 + 3, y: top + 5, width: 4, height: n.h - 10, rx: 2 }, g);
          sw.setAttribute('fill', options.primitiveColor(n.primitiveIndex!));
        }
        icon(n.kind, g, -n.w / 2 + 16, top + 23);
        const tt = el('text', { class: 'tv-title', x: -n.w / 2 + 30, y: ty }, g);
        tt.textContent = `${n.primitiveIndex! + 1}. ${n.title}`;
        if (n.detail) { const d = el('text', { class: 'tv-detail', x: -n.w / 2 + 30, y: top + 34 }, g); d.textContent = n.detail; }
      } else if (isGroup) {
        const tt = el('text', { class: 'tv-title', x: 0, y: ty, 'text-anchor': 'middle' }, g);
        tt.textContent = `▸ ${n.title}`;
        if (n.detail) { const d = el('text', { class: 'tv-detail', x: 0, y: top + 34, 'text-anchor': 'middle' }, g); d.textContent = n.detail; }
      } else {
        const tt = el('text', { class: 'tv-title', x: 0, y: ty, 'text-anchor': 'middle' }, g);
        tt.textContent = `${OP_SYMBOL[n.kind] ?? ''} ${n.title}`;
        if (n.detail) { const d = el('text', { class: 'tv-detail', x: 0, y: top + 34, 'text-anchor': 'middle' }, g); d.textContent = n.detail; }
      }
      if (!layout.compact) n.chips.forEach((c, i) => {
        const cw = c.text.length * 6.0 + 12;
        const cy = top + 46 + i * 20 - 2;
        el('rect', { class: 'tv-chip', x: -cw / 2, y: cy, width: cw, height: 16, rx: 8 }, g);
        const ct = el('text', { class: 'tv-chip-text', x: 0, y: cy + 11.5, 'text-anchor': 'middle' }, g);
        ct.textContent = c.text;
      });
      nodeEls.set(n, g);
    }
    container.appendChild(svg);
    container.scrollTop = scrollTop;
    container.scrollLeft = scrollLeft;
    applyState();
  };

  const isPresent = (n: LayoutNode) => visible === null || n.appearsAt <= visible;

  const applyState = () => {
    for (const [n, g] of nodeEls) {
      const present = isPresent(n);
      g.classList.toggle('tv-dim', !present && hiddenMode === 'dim');
      g.classList.toggle('tv-hide', !present && hiddenMode === 'hide');
      const h = highlight;
      const inHl = (i: number | null) => h !== null && i !== null && i >= h.first && i <= h.last;
      const hl = h !== null && (inHl(n.primitiveIndex) || (!n.range && inHl(n.joinsPrimitive))
        || (!!n.range && n.range.first <= h.last && n.range.last >= h.first));
      g.classList.toggle('tv-hl', hl);
      if (n.isPrimitive) g.setAttribute('aria-current', hl ? 'true' : 'false');
    }
    for (const e of edgeEls) {
      const present = isPresent(e.to);
      e.path.style.opacity = present ? '' : hiddenMode === 'hide' ? '0' : '0.18';
    }
  };

  container.style.overflow = 'auto';
  render(root);

  return {
    setTree: render,
    setHighlight(i, last = i ?? undefined) {
      highlight = i === null || i < 0 ? null : { first: i, last: Math.max(i, last ?? i) };
      // expand the folded segment holding the (first) highlighted primitive
      const seg = highlight && layout.segment > 0 ? foldSegmentOf(highlight.first, segmentSize) : null;
      if (seg !== null && seg !== autoSegment && !userExpanded.has(seg)) { autoSegment = seg; render(tree); return; }
      applyState();
    },
    setVisibleCount(k) { visible = k; applyState(); },
    onSelect(cb) { select = cb; },
    get svg() { return svg; },
    destroy() { svg.remove(); container.classList.remove('tree-view'); },
  };
}
