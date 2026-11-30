/**
 * RPN SDF binary format.
 *
 * LAYOUT
 *   Each instruction is INSTRUCTION_FLOATS = 8 floats = 2 RGBA32F texels:
 *     texel 0: [opcode, p0, p1, p2]
 *     texel 1: [p3, p4, p5, p6]
 *   Instruction i lives at float offset 8*i (texels 2i, 2i+1). A 1D texture of
 *   width 2*N (or a storage buffer of f32) holds the program. Opcode 0 (END)
 *   terminates the program, so zero padding is safe.
 *
 *   Parameters (unlisted = unused, zero):
 *     SPHERE        radius
 *     BOX           hx, hy, hz            (half extents)
 *     CYLINDER      radius, halfHeight    (axis = Y, centred at origin)
 *     TORUS         majorR, minorR        (axis = Y)
 *     PLANE         nx, ny, nz, offset    (unit normal; d = dot(n,p) - offset)
 *     ROUND_BOX     hx, hy, hz, r         (box of half extents h, rounded by r: box(p, h) - r;
 *                                          outer half extents h + r)
 *     CAPSULE       radius, halfHeight    (segment from -halfHeight to +halfHeight on Y, radius r)
 *     ELLIPSOID     rx, ry, rz            (radii; NOT an exact distance: the first-order estimate
 *                                          k0 (k0 - 1) / k1, k0 = |p / r|, k1 = |p / r^2|, clamped
 *                                          to >= -min(r) inside; exact zero set, <= the true
 *                                          distance outside, not 1-Lipschitz, so the culling
 *                                          bounds treat it as unbounded)
 *     ROUND_CONE    r1, r2, halfHeight    (tapered capsule on Y: sphere r1 at y = -halfHeight, r2 at
 *                                          +halfHeight and their hull; exact)
 *     ROUND_CYLINDER r, halfHeight, rr    (cylinder(p, r, halfHeight) - rr: a rounded disc; outer radius
 *                                          r + rr, outer half height halfHeight + rr; exact)
 *     UNION/INTERSECT/SUBTRACT            (pop b, pop a, push combined; SUBTRACT = a minus b)
 *     SMOOTH_UNION  k                     (polynomial smooth min, blend width k)
 *     SMOOTH_SUBTRACT k                   (a minus b with the same polynomial blend: -smin(-a, b, k))
 *     TRANSLATE     tx, ty, tz            (begin scope)
 *     ROTATE        qx, qy, qz, qw        (unit quaternion, begin scope)
 *     SCALE         s                     (uniform, s > 0, begin scope)
 *     POP_XFORM                           (end scope)
 *
 * TRANSFORM DESIGN
 *   Distance is evaluated per query point, so a transform must change the
 *   point seen by its child subtree, which in plain postfix order is emitted
 *   BEFORE the transform would be read. Rather than reversing the program or
 *   recursing, transforms BRACKET their subtree:
 *
 *       TRANSLATE t   <child instructions...>   POP_XFORM
 *
 *   The interpreter keeps a second small stack (transform stack) of saved
 *   (point, distanceScale) pairs. A begin op (TRANSLATE/ROTATE/SCALE) pushes
 *   the current point and its own distance factor, then replaces the current
 *   point by the inverse-transformed point (p - t; conj(q)*p; p / s). POP_XFORM
 *   restores the saved point and multiplies the value-stack top (the child's
 *   distance) by the saved factor (1 for translate/rotate, s for scale), which
 *   makes uniform scale yield correct world distances. Nesting composes
 *   naturally because each scope saves the already-transformed point.
 *   Execution is a single forward linear pass: no recursion, two fixed-size
 *   arrays (value stack and transform stack), each bounded by MAX_STACK_DEPTH.
 *
 *   Binary ops (UNION etc.) are ordinary postfix: children are emitted a, b
 *   then the op. Siblings inside a binary op are evaluated at the point of the
 *   enclosing scope, since every scope is closed before its sibling starts.
 */

export const INSTRUCTION_FLOATS = 8;
export const INSTRUCTION_TEXELS = 2;
/** Max depth for both the value stack and the transform stack (WGSL array size). */
export const MAX_STACK_DEPTH = 16;

export const Op = {
  END: 0x00,
  SPHERE: 0x01,
  BOX: 0x02,
  CYLINDER: 0x03,
  TORUS: 0x04,
  PLANE: 0x05,
  ROUND_BOX: 0x06,
  CAPSULE: 0x07,
  ELLIPSOID: 0x08,
  ROUND_CONE: 0x09,
  ROUND_CYLINDER: 0x0a,
  UNION: 0x10,
  INTERSECT: 0x11,
  SUBTRACT: 0x12,
  SMOOTH_UNION: 0x13,
  SMOOTH_SUBTRACT: 0x14,
  TRANSLATE: 0x20,
  ROTATE: 0x21,
  SCALE: 0x22,
  POP_XFORM: 0x2f,
} as const;

/** Last primitive (leaf) opcode: leaves are SPHERE..LAST_LEAF_OP. */
export const LAST_LEAF_OP = 0x0a;

export type OpCode = (typeof Op)[keyof typeof Op];
