/** Shared scalar math so the tree and RPN evaluators agree exactly. */

export type V3 = [number, number, number];

export function primSphere(p: V3, r: number): number {
  return Math.hypot(p[0], p[1], p[2]) - r;
}
export function primBox(p: V3, h: V3): number {
  const qx = Math.abs(p[0]) - h[0], qy = Math.abs(p[1]) - h[1], qz = Math.abs(p[2]) - h[2];
  return Math.hypot(Math.max(qx, 0), Math.max(qy, 0), Math.max(qz, 0)) + Math.min(Math.max(qx, qy, qz), 0);
}
export function primCylinder(p: V3, r: number, hh: number): number {
  const dx = Math.hypot(p[0], p[2]) - r, dy = Math.abs(p[1]) - hh;
  return Math.min(Math.max(dx, dy), 0) + Math.hypot(Math.max(dx, 0), Math.max(dy, 0));
}
export function primTorus(p: V3, major: number, minor: number): number {
  return Math.hypot(Math.hypot(p[0], p[2]) - major, p[1]) - minor;
}
export function primPlane(p: V3, n: V3, offset: number): number {
  return p[0] * n[0] + p[1] * n[1] + p[2] * n[2] - offset;
}
export function primRoundBox(p: V3, h: V3, r: number): number {
  return primBox(p, h) - r;
}
export function primCapsule(p: V3, r: number, hh: number): number {
  const y = Math.abs(p[1]) - hh;
  return Math.hypot(p[0], y > 0 ? y : 0, p[2]) - r;
}
/**
 * Round cone (tapered capsule) on Y, exact (iq's sdRoundCone, centred): spheres
 * r1 at y = -hh and r2 at y = +hh and their hull. When one sphere contains the
 * other (|r1 - r2| >= 2 hh) the shape is that sphere: the min of both.
 */
export function primRoundCone(p: V3, r1: number, r2: number, hh: number): number {
  const h = 2 * hh, x = Math.hypot(p[0], p[2]), y = p[1] + hh;
  const b = (r1 - r2) / h;
  if (!(Math.abs(b) < 1)) return Math.min(Math.hypot(x, y) - r1, Math.hypot(x, y - h) - r2);
  const a = Math.sqrt(1 - b * b);
  const k = -b * x + a * y;
  if (k < 0) return Math.hypot(x, y) - r1;
  if (k > a * h) return Math.hypot(x, y - h) - r2;
  return a * x + b * y - r1;
}
/** Rounded cylinder on Y: cylinder(p, r, hh) - rr (exact). */
export function primRoundCylinder(p: V3, r: number, hh: number, rr: number): number {
  return primCylinder(p, r, hh) - rr;
}
/**
 * Approximate ellipsoid distance (first-order estimate F / |grad F| of
 * F = |p / r| - 1 scaled to k0 (k0 - 1) / k1), clamped to >= -min(r) inside
 * so it is continuous at the centre. Exact zero set; outside it never exceeds
 * the true distance (safe for sphere tracing) but is not 1-Lipschitz.
 */
export function primEllipsoid(p: V3, r: V3): number {
  const ux = p[0] / r[0], uy = p[1] / r[1], uz = p[2] / r[2];
  const vx = ux / r[0], vy = uy / r[1], vz = uz / r[2];
  const k0 = Math.sqrt(ux * ux + uy * uy + uz * uz), k1 = Math.sqrt(vx * vx + vy * vy + vz * vz);
  const m = -Math.min(r[0], r[1], r[2]);
  if (!(k1 > 0)) return m;
  const d = (k0 * (k0 - 1)) / k1;
  return d > m ? d : m;
}
export function smoothMin(a: number, b: number, k: number): number {
  if (!(k > 0)) return Math.min(a, b);
  const h = Math.max(k - Math.abs(a - b), 0) / k;
  return Math.min(a, b) - (h * h * k) / 4;
}
/** Smooth a minus b: max(a, -b) + h^2 k / 4 with h = max(k - |a + b|, 0) / k (= -smoothMin(-a, b, k)). */
export function smoothSubtract(a: number, b: number, k: number): number {
  if (!(k > 0)) return Math.max(a, -b);
  const h = Math.max(k - Math.abs(a + b), 0) / k;
  return Math.max(a, -b) + (h * h * k) / 4;
}
/** Rotate p by the INVERSE of unit quaternion q (maps world point into child space). */
export function rotateInv(p: V3, q: [number, number, number, number]): V3 {
  // conjugate quaternion c = (-qx,-qy,-qz,qw); v' = v + 2w(c.xyz x v) + 2 c.xyz x (c.xyz x v)
  const cx = -q[0], cy = -q[1], cz = -q[2], w = q[3];
  const tx = 2 * (cy * p[2] - cz * p[1]);
  const ty = 2 * (cz * p[0] - cx * p[2]);
  const tz = 2 * (cx * p[1] - cy * p[0]);
  return [
    p[0] + w * tx + (cy * tz - cz * ty),
    p[1] + w * ty + (cz * tx - cx * tz),
    p[2] + w * tz + (cx * ty - cy * tx),
  ];
}
