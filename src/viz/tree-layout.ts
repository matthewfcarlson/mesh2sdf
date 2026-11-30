/**
 * Pure tidy-tree layout for SdfNode diagrams (no DOM; Node-testable).
 *
 * Transform nodes (translate/rotate/scale) are not boxes: they are collapsed into
 * `chips` on the node they wrap. Binary ops and primitives become boxes. Positions
 * are box centres; layout is Reingold-Tilford-like (subtrees packed by per-level
 * contours, parents centred over their two children, levels stacked top to bottom).
 * On the spine of a left-deep chain a parent sits above its left child instead.
 *
 * LARGE TREES. Fits of 100-300 primitives are long left-deep chains, which
 * would become a column hundreds of boxes tall. Two things keep them usable:
 *   - folding (LayoutOptions.fold): the chain's spine is cut into segments of
 *     `segment` primitives (segment s = primitives s*segment .. (s+1)*segment-1,
 *     by the primitive each spine op joins), and every segment that is not
 *     listed in `expanded` collapses into one 'group' box summarising its
 *     primitives and ops. Group boxes keep the spine order, so expanding any
 *     subset of segments gives a valid diagram;
 *   - a compact style (LayoutOptions.compact): shorter boxes, smaller gaps and
 *     transform chips left out of the geometry (the view shows them in the
 *     tooltip only).
 * Both default to 'auto': on when the tree has more than 40 primitives.
 */

import type { SdfNode } from '../rpn/tree';

export type LayoutKind = 'union' | 'intersect' | 'subtract' | 'smoothUnion' | 'smoothSubtract'
  | 'sphere' | 'box' | 'cylinder' | 'torus' | 'plane' | 'roundBox' | 'capsule' | 'ellipsoid' | 'roundCone' | 'roundCylinder' | 'group';

export interface Chip { type: 'translate' | 'rotate' | 'scale'; text: string }

export interface LayoutNode {
  id: number;
  kind: LayoutKind;
  isPrimitive: boolean;
  /** Title line (op name or primitive kind). */
  title: string;
  /** Second line (key params), may be empty. */
  detail: string;
  chips: Chip[];
  /** Leaf index in left-to-right order (primitives only). */
  primitiveIndex: number | null;
  /** Number of primitives that must have been added for this node to exist. */
  appearsAt: number;
  /** Op nodes: index of the leaf that this op first joins (first leaf of its b side). */
  joinsPrimitive: number | null;
  depth: number;
  x: number; y: number; w: number; h: number;
  children: LayoutNode[];
  /**
   * Folded layouts: chain segment of spine nodes and group nodes; group nodes
   * (folded segments) also carry the primitives they cover (inclusive).
   */
  segment?: number;
  range?: { first: number; last: number };
}

export interface LayoutEdge { from: LayoutNode; to: LayoutNode }

export interface TreeLayout {
  nodes: LayoutNode[];
  edges: LayoutEdge[];
  root: LayoutNode;
  width: number;
  height: number;
  primitiveCount: number;
  /** Compact style in effect (chips not drawn) */
  compact: boolean;
  /** Fold segment size in effect (0 = not folded) */
  segment: number;
}

export interface FoldOptions {
  /** Primitives per chain segment (default 20) */
  segment?: number;
  /** 'auto' folding applies only above this many primitives (default 40) */
  minPrimitives?: number;
  /** Segments drawn expanded */
  expanded?: Iterable<number>;
}

export interface LayoutOptions {
  gapX?: number;
  gapY?: number;
  padding?: number;
  opWidth?: number;
  primWidth?: number;
  boxHeight?: number;
  chipRowHeight?: number;
  /** Estimated glyph width for text sizing. */
  charWidth?: number;
  /** Fold long chains into segments; false = never, true = always, default 'auto' (> fold.minPrimitives) */
  fold?: boolean | 'auto' | FoldOptions;
  /** Compact boxes without chip rows; default 'auto' (> AUTO_COMPACT_PRIMITIVES primitives) */
  compact?: boolean | 'auto';
}

type GeometryOptions = Required<Omit<LayoutOptions, 'fold' | 'compact'>>;

const DEFAULTS: GeometryOptions = {
  gapX: 18, gapY: 34, padding: 16, opWidth: 112, primWidth: 132, boxHeight: 46, chipRowHeight: 20, charWidth: 6.4,
};
const COMPACT: Partial<GeometryOptions> = { gapX: 12, gapY: 16, boxHeight: 34, opWidth: 96, primWidth: 116 };
export const AUTO_COMPACT_PRIMITIVES = 40;
export const DEFAULT_FOLD_SEGMENT = 20;

const fmt = (v: number): string => {
  const s = (Math.abs(v) < 1e-9 ? 0 : v).toPrecision(3);
  return String(parseFloat(s));
};
const fvec = (v: readonly number[]): string => `(${v.map(fmt).join(', ')})`;

const OP_TITLE: Record<string, string> = {
  union: 'union', intersect: 'intersect', subtract: 'subtract', smoothUnion: 'smooth union', smoothSubtract: 'smooth subtract',
};

function primDetail(n: SdfNode): string {
  switch (n.type) {
    case 'sphere': return `r ${fmt(n.r)}`;
    case 'box': return `h ${fvec(n.h)}`;
    case 'cylinder': return `r ${fmt(n.r)}  hh ${fmt(n.halfHeight)}`;
    case 'torus': return `R ${fmt(n.major)}  r ${fmt(n.minor)}`;
    case 'plane': return `n ${fvec(n.n)}  d ${fmt(n.offset)}`;
    case 'roundBox': return `h ${fvec(n.h)}  r ${fmt(n.r)}`;
    case 'capsule': return `r ${fmt(n.r)}  hh ${fmt(n.halfHeight)}`;
    case 'ellipsoid': return `r ${fvec(n.r)}`;
    case 'roundCone': return `r1 ${fmt(n.r1)}  r2 ${fmt(n.r2)}  hh ${fmt(n.halfHeight)}`;
    case 'roundCylinder': return `r ${fmt(n.r)}  hh ${fmt(n.halfHeight)}  rr ${fmt(n.rr)}`;
    default: return '';
  }
}

/** Quaternion -> "axis (x,y,z) angle deg" text. */
export function rotationText(q: readonly number[]): string {
  const [x, y, z, w] = q;
  const s = Math.hypot(x, y, z);
  const ang = (2 * Math.atan2(s, Math.abs(w)) * 180) / Math.PI;
  if (s < 1e-9) return 'rot 0°';
  const sg = w < 0 ? -1 : 1;
  return `rot ${fmt(ang)}° ${fvec([sg * x / s, sg * y / s, sg * z / s])}`;
}

/** Build the display tree (before geometry). */
function build(root: SdfNode, o: GeometryOptions): { root: LayoutNode; count: number } {
  let id = 0;
  let leaf = 0;
  const mk = (kind: LayoutKind, isPrimitive: boolean): LayoutNode => ({
    id: id++, kind, isPrimitive, title: '', detail: '', chips: [], primitiveIndex: null, appearsAt: 1,
    joinsPrimitive: null, depth: 0, x: 0, y: 0, w: isPrimitive ? o.primWidth : o.opWidth, h: o.boxHeight, children: [],
  });
  const walk = (n: SdfNode, chips: Chip[]): LayoutNode => {
    switch (n.type) {
      case 'translate': return walk(n.child, [...chips, { type: 'translate', text: `at ${fvec(n.t)}` }]);
      case 'rotate': return walk(n.child, [...chips, { type: 'rotate', text: rotationText(n.q) }]);
      case 'scale': return walk(n.child, [...chips, { type: 'scale', text: `×${fmt(n.s)}` }]);
      case 'union': case 'intersect': case 'subtract': case 'smoothUnion': case 'smoothSubtract': {
        const node = mk(n.type, false);
        node.title = OP_TITLE[n.type];
        if ('k' in n) node.detail = `k ${fmt(n.k)}`;
        node.chips = chips;
        const a = walk(n.a, []);
        const b = walk(n.b, []);
        node.children = [a, b];
        node.joinsPrimitive = firstLeaf(b);
        node.appearsAt = (node.joinsPrimitive ?? 0) + 1;
        return node;
      }
      default: {
        const node = mk(n.type, true);
        node.title = n.type;
        node.detail = primDetail(n);
        node.chips = chips;
        node.primitiveIndex = leaf++;
        node.appearsAt = node.primitiveIndex + 1;
        return node;
      }
    }
  };
  const r = walk(root, []);
  return { root: r, count: leaf };
}

function firstLeaf(n: LayoutNode): number | null {
  let c = n;
  while (!c.isPrimitive) c = c.children[0];
  return c.primitiveIndex;
}

function lastLeaf(n: LayoutNode): number {
  let c = n;
  while (!c.isPrimitive) {
    if (c.range) return c.range.last; // folded group
    c = c.children[c.children.length - 1];
  }
  return c.primitiveIndex!;
}

function sizeNode(n: LayoutNode, o: GeometryOptions, compact: boolean): void {
  const textW = Math.max(n.title.length, n.detail.length) * o.charWidth + (n.isPrimitive ? 36 : 24);
  const chips = compact ? 0 : n.chips.length;
  const chipsW = chips ? Math.max(...n.chips.map((c) => c.text.length * o.charWidth + 14)) + 12 : 0;
  n.w = Math.max(n.w, textW, chipsW);
  n.h = o.boxHeight + chips * o.chipRowHeight;
}

/** Fold segment of a primitive (for expanding the segment that contains it). */
export function foldSegmentOf(primitiveIndex: number, segment = DEFAULT_FOLD_SEGMENT): number {
  return Math.floor(Math.max(0, primitiveIndex) / Math.max(1, segment));
}

/** Resolved fold settings for a tree of `primitiveCount` primitives (segment 0 = no folding). */
export function resolveFold(fold: LayoutOptions['fold'], primitiveCount: number): { segment: number; expanded: Set<number> } {
  if (fold === false) return { segment: 0, expanded: new Set() };
  const f: FoldOptions = typeof fold === 'object' ? fold : {};
  const segment = Math.max(1, Math.floor(f.segment ?? DEFAULT_FOLD_SEGMENT));
  const auto = fold === undefined || fold === 'auto' || typeof fold === 'object';
  if (auto && primitiveCount <= (f.minPrimitives ?? AUTO_COMPACT_PRIMITIVES)) return { segment: 0, expanded: new Set() };
  return { segment, expanded: new Set(f.expanded ?? []) };
}

/**
 * Collapse the left spine of the display tree into group nodes per segment
 * (segments in `expanded` keep their nodes). Spine op i belongs to segment
 * floor(joinsPrimitive / segment); the bottom leaf (primitive 0) to segment 0.
 */
function foldSpine(root: LayoutNode, segment: number, expanded: Set<number>, nextId: () => number, o: GeometryOptions): LayoutNode {
  const spine: LayoutNode[] = [];
  let c = root;
  while (!c.isPrimitive) { spine.push(c); c = c.children[0]; }
  // bottom-up: the leaf, then spine ops from the deepest to the root
  const items = [c, ...spine.reverse()];
  const segOf = (n: LayoutNode) => (n.isPrimitive ? 0 : Math.floor(n.joinsPrimitive! / segment));
  let below: LayoutNode | null = null;
  for (let i = 0; i < items.length;) {
    const s = segOf(items[i]);
    let j = i;
    while (j + 1 < items.length && segOf(items[j + 1]) === s) j++;
    if (expanded.has(s) || i === j) {
      for (let k = i; k <= j; k++) {
        if (below) items[k].children[0] = below;
        items[k].segment = s; // spine node of a shown segment (the view folds it on click)
        below = items[k];
      }
    } else {
      const run = items.slice(i, j + 1);
      const first = below ? lastLeaf(below) + 1 : 0;
      const last = lastLeaf(run[run.length - 1]);
      const ops = new Map<string, number>();
      for (const n of run) if (!n.isPrimitive) ops.set(n.kind, (ops.get(n.kind) ?? 0) + 1);
      const g: LayoutNode = {
        id: nextId(), kind: 'group', isPrimitive: false,
        title: `primitives ${first + 1}–${last + 1}`,
        detail: [...ops].map(([k, v]) => `${v} ${OP_TITLE[k] ?? k}`).join(', '),
        chips: [], primitiveIndex: null, appearsAt: first + 1, joinsPrimitive: first, depth: 0,
        x: 0, y: 0, w: o.opWidth, h: o.boxHeight, children: below ? [below] : [], segment: s, range: { first, last },
      };
      below = g;
    }
    i = j + 1;
  }
  return below!;
}

export function layoutTree(root: SdfNode, options: LayoutOptions = {}): TreeLayout {
  const { fold, compact: compactOpt, ...geom } = options;
  const pre = build(root, { ...DEFAULTS, ...geom });
  const compact = compactOpt === true || ((compactOpt === undefined || compactOpt === 'auto') && pre.count > AUTO_COMPACT_PRIMITIVES);
  const o: GeometryOptions = { ...DEFAULTS, ...(compact ? COMPACT : {}), ...geom };
  const built = compact ? build(root, o) : pre;
  const folding = resolveFold(fold, built.count);
  if (folding.segment > 0) {
    let id = 0;
    const count = (n: LayoutNode) => { id = Math.max(id, n.id + 1); n.children.forEach(count); };
    count(built.root);
    built.root = foldSpine(built.root, folding.segment, folding.expanded, () => id++, o);
  }
  const nodes: LayoutNode[] = [];
  const edges: LayoutEdge[] = [];

  const collect = (n: LayoutNode, depth: number) => {
    n.depth = depth;
    sizeNode(n, o, compact);
    nodes.push(n);
    for (const c of n.children) { edges.push({ from: n, to: c }); collect(c, depth + 1); }
  };
  collect(built.root, 0);

  // Level heights / y positions.
  const maxDepth = Math.max(...nodes.map((n) => n.depth));
  const levelH: number[] = new Array(maxDepth + 1).fill(0);
  for (const n of nodes) levelH[n.depth] = Math.max(levelH[n.depth], n.h);
  const levelY: number[] = [];
  let y = o.padding;
  for (let d = 0; d <= maxDepth; d++) { levelY.push(y); y += levelH[d] + o.gapY; }
  const height = y - o.gapY + o.padding;
  for (const n of nodes) n.y = levelY[n.depth] + levelH[n.depth] / 2;

  // Horizontal: relative offsets + contours (per level, relative to subtree root centre).
  interface Contour { l: number[]; r: number[] }
  const rel = new Map<LayoutNode, number>(); // child offset relative to parent centre
  const place = (n: LayoutNode): Contour => {
    const own = { l: -n.w / 2, r: n.w / 2 };
    if (n.children.length === 0) return { l: [own.l], r: [own.r] };
    if (n.children.length === 1) {
      // folded group: its single child (the rest of the chain) straight below
      const cc = place(n.children[0]);
      rel.set(n.children[0], 0);
      return { l: [own.l, ...cc.l], r: [own.r, ...cc.r] };
    }
    const [ca, cb] = n.children.map(place);
    let off = 0;
    const shared = Math.min(ca.r.length, cb.l.length);
    for (let d = 0; d < shared; d++) off = Math.max(off, ca.r[d] - cb.l[d] + o.gapX);
    // children centres at 0 and off; parent centred between them, except on
    // the spine of a left-deep chain (left child an op, right child a leaf),
    // where it sits above its left child: long chains become a vertical
    // column of ops with their primitives beside them, not a diagonal.
    const spine = n.children[0].children.length > 0 && n.children[1].children.length === 0;
    const mid = spine ? 0 : off / 2;
    rel.set(n.children[0], -mid);
    rel.set(n.children[1], off - mid);
    const len = Math.max(ca.l.length, cb.l.length);
    const l = [own.l], r = [own.r];
    for (let d = 0; d < len; d++) {
      const al = d < ca.l.length ? ca.l[d] - mid : Infinity;
      const bl = d < cb.l.length ? cb.l[d] + off - mid : Infinity;
      const ar = d < ca.r.length ? ca.r[d] - mid : -Infinity;
      const br = d < cb.r.length ? cb.r[d] + off - mid : -Infinity;
      l.push(Math.min(al, bl));
      r.push(Math.max(ar, br));
    }
    return { l, r };
  };
  place(built.root);
  built.root.x = 0;
  const assign = (n: LayoutNode) => { for (const c of n.children) { c.x = n.x + rel.get(c)!; assign(c); } };
  assign(built.root);
  let minX = Infinity, maxX = -Infinity;
  for (const n of nodes) { minX = Math.min(minX, n.x - n.w / 2); maxX = Math.max(maxX, n.x + n.w / 2); }
  for (const n of nodes) n.x += o.padding - minX;
  return {
    nodes, edges, root: built.root, width: maxX - minX + 2 * o.padding, height, primitiveCount: built.count,
    compact, segment: folding.segment,
  };
}
