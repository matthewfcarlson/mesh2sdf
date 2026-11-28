/**
 * Generalized winding number (Jacobson et al. 2013, "Robust Inside-Outside
 * Segmentation using Generalized Winding Numbers").
 *
 * w(p) = (1 / 4π) Σ Ω_t(p), where Ω_t is the signed solid angle subtended by
 * triangle t at p (Van Oosterom & Strackee 1983). For a closed, outward
 * oriented mesh w is 1 inside and 0 outside; for meshes with holes it varies
 * smoothly and thresholding at 0.5 still gives a sensible inside/outside
 * segmentation, unlike pseudonormal signs which flip near boundaries.
 *
 * The WGSL shader (`src/shaders/mesh-distance.wgsl`) uses the same
 * normalized-vector atan2 form; keep the two in sync.
 */

import type { Mesh, Vec3 } from '../mesh/types';
import { computeMeshDiagnostics, type MeshDiagnostics } from '../mesh/diagnostics';

type V3 = [number, number, number];

/** Sign determination strategy for the signed distance field. */
export type SignMode = 'pseudonormal' | 'winding';
/** `'auto'` picks winding for non-watertight meshes, pseudonormal otherwise. */
export type SignModeOption = SignMode | 'auto';

/** Numeric ids passed to the shader; must match SIGN_MODE_* in the WGSL. */
export const SIGN_MODE_ID: Record<SignMode, number> = { pseudonormal: 0, winding: 1 };

/**
 * Query points closer than this (relative to the triangle's vertex distance)
 * to a vertex skip that triangle: the solid angle is undefined there, and the
 * point lies on the surface anyway. Must match the shader.
 */
export const WINDING_VERTEX_EPS = 1e-20;

/**
 * Signed solid angle of triangle (a, b, c) seen from p, in [-2π, 2π].
 * Positive when p is behind the triangle (on the side opposite to the
 * normal (b - a) x (c - a)).
 */
export function triangleSolidAngle(p: V3, a: V3, b: V3, c: V3): number {
  const ax = a[0] - p[0], ay = a[1] - p[1], az = a[2] - p[2];
  const bx = b[0] - p[0], by = b[1] - p[1], bz = b[2] - p[2];
  const cx = c[0] - p[0], cy = c[1] - p[1], cz = c[2] - p[2];
  const la2 = ax * ax + ay * ay + az * az;
  const lb2 = bx * bx + by * by + bz * bz;
  const lc2 = cx * cx + cy * cy + cz * cz;
  if (la2 <= WINDING_VERTEX_EPS || lb2 <= WINDING_VERTEX_EPS || lc2 <= WINDING_VERTEX_EPS) return 0;
  const la = Math.sqrt(la2), lb = Math.sqrt(lb2), lc = Math.sqrt(lc2);
  // Normalize so every term is O(1) (keeps the f32 shader version accurate).
  const ux = ax / la, uy = ay / la, uz = az / la;
  const vx = bx / lb, vy = by / lb, vz = bz / lb;
  const wx = cx / lc, wy = cy / lc, wz = cz / lc;
  const num = ux * (vy * wz - vz * wy) + uy * (vz * wx - vx * wz) + uz * (vx * wy - vy * wx);
  const den = 1 + (ux * vx + uy * vy + uz * vz) + (vx * wx + vy * wy + vz * wz) + (wx * ux + wy * uy + wz * uz);
  if (num === 0 && den === 0) return 0;
  return 2 * Math.atan2(num, den);
}

/** Generalized winding number of `mesh` at `p` (brute force over triangles). */
export function windingNumber(mesh: Mesh, p: V3 | Vec3): number {
  const q: V3 = Array.isArray(p) ? p : [p.x, p.y, p.z];
  const v = mesh.vertices;
  const idx = mesh.indices;
  let sum = 0;
  for (let t = 0; t < mesh.triangleCount; t++) {
    const i0 = idx[t * 3] * 3, i1 = idx[t * 3 + 1] * 3, i2 = idx[t * 3 + 2] * 3;
    sum += triangleSolidAngle(
      q,
      [v[i0], v[i0 + 1], v[i0 + 2]],
      [v[i1], v[i1 + 1], v[i1 + 2]],
      [v[i2], v[i2 + 1], v[i2 + 2]]
    );
  }
  return sum / (4 * Math.PI);
}

/** Resolve `'auto'` (default) to a concrete sign mode using mesh diagnostics. */
export function resolveSignMode(
  mesh: Mesh,
  mode: SignModeOption = 'auto',
  diagnostics?: MeshDiagnostics
): SignMode {
  if (mode !== 'auto') return mode;
  return (diagnostics ?? computeMeshDiagnostics(mesh)).isWatertight ? 'pseudonormal' : 'winding';
}
