/**
 * Openness of the reference shape around a candidate primitive, for an
 * adaptive thickness floor (FitOptions.thinPartOpenness, RESEARCH.md
 * 2026-11-29 "adaptive thickness floor").
 *
 * Openness at a point is the fraction of reference grid voxels outside the
 * shape within a ball of radius rho. A free-standing thin part (teapot handle
 * or spout, an ear) is surrounded by air on all sides: ~0.8-0.85 with rho =
 * 2 x thickness + 1 voxel. A ridge or bar lying on a larger body (suzanne's
 * brow capsules, a teapot lid knob) has the body on one side: ~0.55-0.65.
 * The local medial radius cannot tell these apart: the brow ridge is as thin
 * in world units as the teapot spout.
 */
import type { SdfNode } from '../rpn/tree';
import { makeEvaluator, nodeSphere } from './chain-eval';
import { parameterize } from './params';
import { voxelSizeOf, type ReferenceField } from './samples';

/** Grid indices [x, y, z] of up to `maxPoints` voxels inside the primitive (evenly strided), or the voxel nearest its bounding-sphere centre. */
export function primitiveCoreVoxels(
  field: ReferenceField, node: SdfNode, sphere: [number, number, number, number], maxPoints = 12,
): [number, number, number][] {
  const R = field.resolution, vs = voxelSizeOf(field), b = field.bounds.min;
  const [cx, cy, cz, rad] = sphere;
  const toIdx = (v: number, m: number) => Math.min(R - 1, Math.max(0, Math.round((v - m) / vs - 0.5)));
  const c = [toIdx(cx, b.x), toIdx(cy, b.y), toIdx(cz, b.z)] as [number, number, number];
  const m = Math.ceil(rad / vs) + 1;
  const ids: [number, number, number][] = [];
  const xs: number[] = [], ys: number[] = [], zs: number[] = [];
  for (let k = c[2] - m; k <= c[2] + m; k++) for (let j = c[1] - m; j <= c[1] + m; j++) for (let i = c[0] - m; i <= c[0] + m; i++) {
    if (i < 0 || j < 0 || k < 0 || i >= R || j >= R || k >= R) continue;
    ids.push([i, j, k]);
    xs.push(b.x + (i + 0.5) * vs); ys.push(b.y + (j + 0.5) * vs); zs.push(b.z + (k + 0.5) * vs);
  }
  if (!ids.length) return [c];
  const { param, raw } = parameterize(node);
  const vals = makeEvaluator(param, { x: Float64Array.from(xs), y: Float64Array.from(ys), z: Float64Array.from(zs) }).forward(raw);
  const inside: number[] = [];
  for (let i = 0; i < vals.length; i++) if (vals[i] < 0) inside.push(i);
  if (!inside.length) return [c];
  const stride = Math.max(1, Math.ceil(inside.length / maxPoints));
  const out: [number, number, number][] = [];
  for (let i = 0; i < inside.length; i += stride) out.push(ids[inside[i]]);
  return out;
}

/** Fraction of grid voxels outside the reference (d > 0) within `rho` (world) of voxel v; voxels beyond the grid count as outside. */
export function opennessAt(field: ReferenceField, v: [number, number, number], rho: number): number {
  const R = field.resolution, vs = voxelSizeOf(field), d = field.data;
  const m = Math.floor(rho / vs), r2 = (rho / vs) ** 2;
  let tot = 0, out = 0;
  for (let c = -m; c <= m; c++) for (let b = -m; b <= m; b++) for (let a = -m; a <= m; a++) {
    if (a * a + b * b + c * c > r2) continue;
    tot++;
    const X = v[0] + a, Y = v[1] + b, Z = v[2] + c;
    if (X < 0 || Y < 0 || Z < 0 || X >= R || Y >= R || Z >= R || d[(Z * R + Y) * R + X] > 0) out++;
  }
  return tot ? out / tot : 1;
}

/**
 * Openness of the reference around a primitive: the median over its core
 * voxels (primitiveCoreVoxels) of opennessAt with rho = 2 x `thickness` + 1
 * voxel. 1 when the primitive has no bounding sphere.
 */
export function primitiveOpenness(
  field: ReferenceField, node: SdfNode, sphere: [number, number, number, number] | null, thickness: number, maxPoints = 12,
): number {
  if (!sphere) return 1;
  const rho = 2 * thickness + voxelSizeOf(field);
  const o = primitiveCoreVoxels(field, node, sphere, maxPoints).map((v) => opennessAt(field, v, rho)).sort((a, b) => a - b);
  return o[Math.floor((o.length - 1) / 2)];
}

/**
 * Indices of `nodes` (chain links) thinner than `floor` (world) whose openness
 * (primitiveOpenness) is below `openMin`, plus their mirrored partners (a link
 * whose bounding sphere is the reflection within half a voxel and 10 % radius),
 * so mirrored pairs are handled together. `thickness` is primitiveThickness
 * (passed in: it lives in greedy.ts). Ascending. Used by
 * FitOptions.initMinThickness on the refined ellipsoid init.
 */
export function thinClosedLinks(
  field: ReferenceField, nodes: SdfNode[], floor: number, openMin: number,
  mirror: { axis: number; center: number } | null, thickness: (n: SdfNode) => number,
): number[] {
  const vs = voxelSizeOf(field);
  const spheres = nodes.map((n) => nodeSphere(n));
  const bad = new Set<number>();
  nodes.forEach((n, i) => {
    const t = thickness(n);
    if (t < floor && primitiveOpenness(field, n, spheres[i], t) < openMin) bad.add(i);
  });
  if (mirror) for (const i of [...bad]) {
    const s = spheres[i];
    if (!s) continue;
    const m = [s[0], s[1], s[2]];
    m[mirror.axis] = 2 * mirror.center - m[mirror.axis];
    spheres.forEach((q, j) => {
      if (q && j !== i && Math.hypot(q[0] - m[0], q[1] - m[1], q[2] - m[2]) < 0.5 * vs && Math.abs(q[3] - s[3]) < 0.1 * s[3]) bad.add(j);
    });
  }
  return [...bad].sort((a, b) => a - b);
}
