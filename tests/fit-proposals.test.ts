import { describe, it, expect } from 'vitest';
import {
  box, cylinder, encodeRPN, evaluateOnGrid, evaluateTree, intersect, plane, rotateAxisAngle, sphere, translate, union, type SdfNode,
} from '../src/rpn';
import {
  connectedComponents, fitCircle2D, fitMesh, fitSphere, gridPoints, proposeFromRegions, quatFromFrame, symmetricEigen3,
  type FitProgressEvent, type Proposal, type ReferenceField, type V3,
} from '../src/fit';

const RES = 24;
const bounds = { min: { x: -1, y: -1, z: -1 }, max: { x: 1, y: 1, z: 1 } };
const vs = 2 / RES;

/** Field of a tree, with normals from its gradient (central differences, h << voxel). */
function fieldOf(tree: SdfNode): ReferenceField {
  const data = evaluateOnGrid(encodeRPN(tree), bounds, RES);
  const pts = gridPoints({ data, resolution: RES, bounds });
  const normals = new Float32Array(data.length * 3);
  const h = 1e-4;
  for (let i = 0; i < data.length; i++) {
    const p: V3 = [pts.x[i], pts.y[i], pts.z[i]];
    const g = [0, 1, 2].map((k) => {
      const a: V3 = [...p], b: V3 = [...p];
      a[k] += h; b[k] -= h;
      return evaluateTree(tree, a) - evaluateTree(tree, b);
    });
    const l = Math.hypot(...g) || 1;
    normals.set(g.map((v) => v / l), i * 3);
  }
  return { data, resolution: RES, bounds, normals };
}

/** Columns of the rotation matrix of quaternion (x,y,z,w): the images of local X, Y, Z. */
function quatAxes([x, y, z, w]: number[]): [V3, V3, V3] {
  return [
    [1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w)],
    [2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w)],
    [2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y)],
  ];
}

const dot = (a: number[], b: number[]) => a.reduce((s, v, i) => s + v * b[i], 0);
const dist = (a: number[], b: number[]) => Math.hypot(...a.map((v, i) => v - b[i]));

/** Unpack translate(rotate(prim)) / translate(prim). */
function unpack(n: SdfNode): { t: number[]; q: number[]; prim: SdfNode } {
  if (n.type !== 'translate') throw new Error('expected translate');
  const c = n.child;
  return c.type === 'rotate' ? { t: n.t, q: c.q, prim: c.child } : { t: n.t, q: [0, 0, 0, 1], prim: c };
}

const only = (ps: Proposal[], kind: string) => ps.filter((p) => p.kind === kind);

describe('proposal math helpers', () => {
  it('symmetricEigen3 recovers a rotated diagonal matrix', () => {
    const [e0, e1, e2] = quatAxes((rotateAxisAngle(sphere(1), 1, 2, 3, 0.7) as Extract<SdfNode, { type: 'rotate' }>).q);
    const lam = [5, 2, 0.5];
    const m = Array.from({ length: 9 }, (_, k) => {
      const i = Math.floor(k / 3), j = k % 3;
      return lam[0] * e0[i] * e0[j] + lam[1] * e1[i] * e1[j] + lam[2] * e2[i] * e2[j];
    });
    const { values, vectors } = symmetricEigen3(m);
    values.forEach((v, i) => expect(v).toBeCloseTo(lam[i], 8));
    [e0, e1, e2].forEach((e, i) => expect(Math.abs(dot(e, vectors[i]))).toBeCloseTo(1, 8));
  });

  it('quatFromFrame maps local X and Y to the given axes', () => {
    const x: V3 = [0.6, 0.8, 0], y: V3 = [0, 0, 1];
    const [ax, ay, az] = quatAxes(quatFromFrame(x, y));
    ax.forEach((v, i) => expect(v).toBeCloseTo(x[i], 10));
    ay.forEach((v, i) => expect(v).toBeCloseTo(y[i], 10));
    expect(dot(az, [0.8, -0.6, 0])).toBeCloseTo(1, 10);
  });

  it('fitSphere and fitCircle2D are exact on exact data', () => {
    const pts: V3[] = [];
    for (let i = 0; i < 40; i++) {
      const u = Math.acos(1 - (2 * (i + 0.5)) / 40), v = i * 2.4;
      pts.push([0.3 + 0.7 * Math.sin(u) * Math.cos(v), -0.2 + 0.7 * Math.sin(u) * Math.sin(v), 0.1 + 0.7 * Math.cos(u)]);
    }
    const s = fitSphere(pts)!;
    expect(s.radius).toBeCloseTo(0.7, 10);
    expect(dist(s.center, [0.3, -0.2, 0.1])).toBeLessThan(1e-10);
    const c = fitCircle2D(Array.from({ length: 12 }, (_, i) => [1 + 2 * Math.cos(i), -1 + 2 * Math.sin(i)] as [number, number]))!;
    expect(c.radius).toBeCloseTo(2, 10);
    expect(dist(c.center, [1, -1])).toBeLessThan(1e-10);
  });

  it('connectedComponents splits separate blobs, largest first', () => {
    const r = 6, mask = new Uint8Array(r ** 3);
    const at = (x: number, y: number, z: number) => (z * r + y) * r + x;
    for (let x = 0; x < 3; x++) for (let y = 0; y < 2; y++) mask[at(x, y, 0)] = 1; // 6 voxels
    mask[at(5, 5, 5)] = 1;
    mask[at(5, 4, 5)] = 1; // 2 voxels
    mask[at(4, 4, 4)] = 1; // diagonal only: its own component
    expect(connectedComponents(mask, r).map((c) => c.length)).toEqual([6, 2, 1]);
  });
});

describe('region proposal generators on synthetic fields', () => {
  it('normalBox recovers a rotated box (axes, extents, centre)', () => {
    const truth = translate(rotateAxisAngle(box(0.5, 0.3, 0.2), 1, 1, 0, 0.6), 0.05, 0.1, -0.05);
    const field = fieldOf(truth);
    const props = only(proposeFromRegions(field, field.normals!, null, 'union', { generators: ['normalBox'] }), 'box:normals');
    expect(props).toHaveLength(1);
    const { t, q, prim } = unpack(props[0].node);
    const tq = ((truth as { child: { q: number[] } }).child).q;
    const truthAxes = quatAxes(tq), axes = quatAxes(q);
    const h = (prim as { h: number[] }).h;
    // every fitted axis is parallel to a truth axis, with the matching half extent
    axes.forEach((a, k) => {
      const j = [0, 1, 2].reduce((b, i) => (Math.abs(dot(a, truthAxes[i])) > Math.abs(dot(a, truthAxes[b])) ? i : b), 0);
      expect(Math.abs(dot(a, truthAxes[j]))).toBeGreaterThan(Math.cos((3 * Math.PI) / 180));
      expect(Math.abs(h[k] - [0.5, 0.3, 0.2][j])).toBeLessThan(0.5 * vs);
    });
    expect(dist(t, [0.05, 0.1, -0.05])).toBeLessThan(0.5 * vs);
  });

  it('components gives a PCA-oriented box close to a rotated box', () => {
    const truth = translate(rotateAxisAngle(box(0.6, 0.25, 0.15), 0, 0, 1, 0.5), 0, 0.1, 0);
    const field = fieldOf(truth);
    const props = only(proposeFromRegions(field, field.normals!, null, 'union', { generators: ['components'] }), 'box:pca');
    expect(props).toHaveLength(1);
    const { t, q } = unpack(props[0].node);
    // the long axis is found
    expect(Math.abs(dot(quatAxes(q)[0], [Math.cos(0.5), Math.sin(0.5), 0]))).toBeGreaterThan(Math.cos((5 * Math.PI) / 180));
    expect(dist(t, [0, 0.1, 0])).toBeLessThan(vs);
  });

  it('cylinderFit recovers a tilted cylinder (axis, radius, centre)', () => {
    const truth = translate(rotateAxisAngle(cylinder(0.3, 0.55), 1, 0, 1, 0.8), 0.1, -0.05, 0.05);
    const field = fieldOf(truth);
    const props = only(proposeFromRegions(field, field.normals!, null, 'union', { generators: ['cylinderFit'] }), 'cylinder:fit');
    expect(props.length).toBeGreaterThanOrEqual(1);
    const { t, q, prim } = unpack(props[0].node);
    const tq = ((truth as { child: { q: number[] } }).child).q;
    expect(Math.abs(dot(quatAxes(q)[1], quatAxes(tq)[1]))).toBeGreaterThan(Math.cos((3 * Math.PI) / 180));
    const c = prim as { r: number; halfHeight: number };
    expect(Math.abs(c.r - 0.3)).toBeLessThan(0.25 * vs);
    expect(Math.abs(c.halfHeight - 0.55)).toBeLessThan(vs);
    expect(dist(t, [0.1, -0.05, 0.05])).toBeLessThan(0.5 * vs);
  });

  it('sphereFit recovers an offset sphere', () => {
    const field = fieldOf(translate(sphere(0.45), 0.2, -0.15, 0.1));
    const props = only(proposeFromRegions(field, field.normals!, null, 'union', { generators: ['sphereFit'] }), 'sphere:fit');
    expect(props.length).toBeGreaterThanOrEqual(1);
    const { t, prim } = unpack(props[0].node);
    expect(Math.abs((prim as { r: number }).r - 0.45)).toBeLessThan(0.1 * vs);
    expect(dist(t, [0.2, -0.15, 0.1])).toBeLessThan(0.1 * vs);
  });

  it('sphereFit finds a spherical hole for SUBTRACT', () => {
    // reference: box with a spherical bite; model: the full box
    const full = box(0.6, 0.6, 0.6);
    const hole = translate(sphere(0.35), 0.5, 0.2, 0);
    const field = fieldOf({ type: 'subtract', a: full, b: hole });
    const model = Float64Array.from(evaluateOnGrid(encodeRPN(full), bounds, RES));
    const props = only(proposeFromRegions(field, field.normals!, model, 'subtract', { generators: ['sphereFit'] }), 'sphere:fit');
    expect(props.length).toBeGreaterThanOrEqual(1);
    const { t, prim } = unpack(props[0].node);
    expect(Math.abs((prim as { r: number }).r - 0.35)).toBeLessThan(0.25 * vs);
    expect(dist(t, [0.5, 0.2, 0])).toBeLessThan(0.25 * vs);
  });

  it('planeCut finds the cut plane of a truncated sphere', () => {
    // reference: sphere with everything above y = 0.2 removed; model: the whole sphere
    const s = sphere(0.7);
    const field = fieldOf(intersect(s, plane(0, 1, 0, 0.2)));
    const model = Float64Array.from(evaluateOnGrid(encodeRPN(s), bounds, RES));
    const props = only(proposeFromRegions(field, field.normals!, model, 'subtract', { generators: ['planeCut'] }), 'plane:cut');
    expect(props.length).toBeGreaterThanOrEqual(1);
    const p = props[0].node as Extract<SdfNode, { type: 'plane' }>;
    // removes y > 0.2: n = (0,-1,0), offset = -0.2
    expect(dot(p.n, [0, -1, 0])).toBeGreaterThan(0.999);
    expect(Math.abs(p.offset + 0.2)).toBeLessThan(0.1 * vs);
  });

  it('respects the allowed primitive kinds', () => {
    const field = fieldOf(translate(sphere(0.45), 0.2, -0.15, 0.1));
    const props = proposeFromRegions(field, field.normals!, null, 'union', { kinds: ['box'] });
    expect(props.length).toBeGreaterThan(0);
    expect(props.every((p) => p.kind.startsWith('box'))).toBe(true);
  });
});

describe('fitMesh with region generators', () => {
  it('fits a tilted cylinder with one primitive and reports progress', () => {
    const truth = translate(rotateAxisAngle(cylinder(0.3, 0.55), 1, 0, 1, 0.8), 0.1, -0.05, 0.05);
    const field = fieldOf(truth);
    const events: FitProgressEvent[] = [];
    const fit = fitMesh(field, { maxPrimitives: 1, onProgress: (e) => events.push(e) });
    expect(fit.primitiveCount).toBe(1);
    expect(Math.sqrt(fit.loss) / vs).toBeLessThan(0.05);
    expect(events[0]).toMatchObject({ type: 'depth', depth: 1 });
    expect(events.some((e) => e.type === 'candidate' && e.accepted)).toBe(true);
    expect(events[events.length - 1]).toMatchObject({ type: 'done', primitives: 1 });
  });

  it('generators: [] keeps the axis-aligned-only proposals', () => {
    const field = fieldOf(union(translate(sphere(0.35), -0.35, 0, 0), translate(sphere(0.3), 0.4, 0.1, 0)));
    const kinds: string[] = [];
    fitMesh(field, { maxPrimitives: 1, generators: [], onProgress: (e) => e.type === 'candidate' && kinds.push(e.kind) });
    expect(kinds.length).toBeGreaterThan(0);
    expect(kinds.every((k) => !k.includes(':'))).toBe(true);
  });
});
