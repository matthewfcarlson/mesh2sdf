/** SDF expression tree and builder API. */

export type SdfNode =
  | { type: 'sphere'; r: number }
  | { type: 'box'; h: [number, number, number] }
  | { type: 'cylinder'; r: number; halfHeight: number }
  | { type: 'torus'; major: number; minor: number }
  | { type: 'plane'; n: [number, number, number]; offset: number }
  | { type: 'roundBox'; h: [number, number, number]; r: number }
  | { type: 'capsule'; r: number; halfHeight: number }
  | { type: 'ellipsoid'; r: [number, number, number] }
  | { type: 'roundCone'; r1: number; r2: number; halfHeight: number }
  | { type: 'roundCylinder'; r: number; halfHeight: number; rr: number }
  | { type: 'union' | 'intersect' | 'subtract'; a: SdfNode; b: SdfNode }
  | { type: 'smoothUnion'; a: SdfNode; b: SdfNode; k: number }
  | { type: 'smoothSubtract'; a: SdfNode; b: SdfNode; k: number }
  | { type: 'translate'; child: SdfNode; t: [number, number, number] }
  | { type: 'rotate'; child: SdfNode; q: [number, number, number, number] }
  | { type: 'scale'; child: SdfNode; s: number };

export const sphere = (r: number): SdfNode => ({ type: 'sphere', r });
export const box = (hx: number, hy: number, hz: number): SdfNode => ({ type: 'box', h: [hx, hy, hz] });
export const cylinder = (r: number, halfHeight: number): SdfNode => ({ type: 'cylinder', r, halfHeight });
export const torus = (major: number, minor: number): SdfNode => ({ type: 'torus', major, minor });
/** Box of half extents h rounded by r (outer half extents h + r). */
export const roundBox = (hx: number, hy: number, hz: number, r: number): SdfNode => ({ type: 'roundBox', h: [hx, hy, hz], r });
/** Capsule along Y: segment [-halfHeight, halfHeight], radius r (total half length halfHeight + r). */
export const capsule = (r: number, halfHeight: number): SdfNode => ({ type: 'capsule', r, halfHeight });
/** Ellipsoid with radii (rx, ry, rz); approximate distance, see opcodes.ts. */
export const ellipsoid = (rx: number, ry: number, rz: number): SdfNode => ({ type: 'ellipsoid', r: [rx, ry, rz] });
/**
 * Round cone (tapered capsule) along Y: spheres of radius r1 at y = -halfHeight
 * and r2 at y = +halfHeight and their convex hull. Exact distance.
 */
export const roundCone = (r1: number, r2: number, halfHeight: number): SdfNode => ({ type: 'roundCone', r1, r2, halfHeight });
/**
 * Rounded cylinder (disc / puck) along Y: cylinder of radius r and half height
 * halfHeight rounded by rr (outer radius r + rr, outer half height halfHeight + rr). Exact distance.
 */
export const roundCylinder = (r: number, halfHeight: number, rr: number): SdfNode => ({ type: 'roundCylinder', r, halfHeight, rr });
/** Plane with (not necessarily unit) normal; d = dot(n,p) - offset. */
export function plane(nx: number, ny: number, nz: number, offset: number): SdfNode {
  const l = Math.hypot(nx, ny, nz);
  if (!(l > 0)) throw new Error('plane normal must be non-zero');
  return { type: 'plane', n: [nx / l, ny / l, nz / l], offset: offset / l };
}
export const union = (a: SdfNode, b: SdfNode): SdfNode => ({ type: 'union', a, b });
export const intersect = (a: SdfNode, b: SdfNode): SdfNode => ({ type: 'intersect', a, b });
/** a minus b */
export const subtract = (a: SdfNode, b: SdfNode): SdfNode => ({ type: 'subtract', a, b });
export const smoothUnion = (a: SdfNode, b: SdfNode, k: number): SdfNode => ({ type: 'smoothUnion', a, b, k });
/** a minus b with a smooth blend of width k (k -> 0 gives subtract) */
export const smoothSubtract = (a: SdfNode, b: SdfNode, k: number): SdfNode => ({ type: 'smoothSubtract', a, b, k });
export const translate = (child: SdfNode, x: number, y: number, z: number): SdfNode => ({
  type: 'translate',
  child,
  t: [x, y, z],
});
/** Rotate by quaternion (x,y,z,w); normalized. */
export function rotate(child: SdfNode, x: number, y: number, z: number, w: number): SdfNode {
  const l = Math.hypot(x, y, z, w);
  if (!(l > 0)) throw new Error('quaternion must be non-zero');
  return { type: 'rotate', child, q: [x / l, y / l, z / l, w / l] };
}
/** Rotate by `angle` radians about `axis`. */
export function rotateAxisAngle(child: SdfNode, ax: number, ay: number, az: number, angle: number): SdfNode {
  const l = Math.hypot(ax, ay, az);
  const s = Math.sin(angle / 2) / l;
  return rotate(child, ax * s, ay * s, az * s, Math.cos(angle / 2));
}
export function scale(child: SdfNode, s: number): SdfNode {
  if (!(s > 0)) throw new Error('scale must be positive');
  return { type: 'scale', child, s };
}
