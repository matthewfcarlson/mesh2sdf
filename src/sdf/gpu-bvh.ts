/**
 * Packing of the triangle BVH (src/sdf/bvh.ts) into GPU storage buffers for
 * src/shaders/mesh-distance.wgsl, plus the acceleration choice for the GPU
 * reference field. Pure logic (no GPU calls), so it is testable in Node.
 *
 * Buffer layouts (std430 / WGSL storage layout, 32 bytes per node each):
 *  - nodes:        struct BvhNode { bmin: vec3f, a: u32, bmax: vec3f, b: u32 }
 *                  leaf: a = start, b = count (> 0); internal: a = right
 *                  child, b = 0 (left child is always node + 1)
 *  - windingNodes: struct WindingNode { normal: vec3f, radius: f32,
 *                  center: vec3f, _pad: f32 } (summed area normal, bounding
 *                  sphere for the dipole far-field test)
 *  - order:        u32 triangle ids; leaves reference runs of this array, the
 *                  ids are original triangle indices (so the pseudonormal
 *                  buffer needs no reordering)
 */

import { BVH_TRIANGLE_THRESHOLD, type Bvh } from './bvh';

/** Fixed traversal stack size of mesh-distance.wgsl (BVH_STACK_SIZE there). */
export const GPU_BVH_STACK_SIZE = 64;

/** Bytes per node in both packed node buffers. */
export const GPU_BVH_NODE_BYTES = 32;

/** Closest-triangle / winding acceleration for the GPU reference field. */
export type DistanceAccel = 'bvh' | 'brute';
/** `'auto'`: BVH for meshes with at least BVH_TRIANGLE_THRESHOLD triangles. */
export type DistanceAccelOption = DistanceAccel | 'auto';

/** Depth of the deepest node (root = 0); -1 for an empty BVH. */
export function bvhMaxDepth(bvh: Bvh): number {
  if (bvh.nodeCount === 0) return -1;
  // Children have larger indices than their parent (depth-first layout), so
  // one forward pass propagates depths.
  const depth = new Int32Array(bvh.nodeCount);
  let max = 0;
  for (let n = 0; n < bvh.nodeCount; n++) {
    if (depth[n] > max) max = depth[n];
    if (bvh.count[n] === 0) {
      depth[n + 1] = depth[n] + 1;
      depth[bvh.right[n]] = depth[n] + 1;
    }
  }
  return max;
}

/**
 * Stack entries needed by the shader's depth-first traversal (pop one, push
 * up to two children): when a node at depth k is popped, at most k pending
 * siblings (one per ancestor level) are on the stack, so pushing both
 * children of the deepest internal node (depth D - 1) needs D + 1 slots.
 * 0 for an empty BVH, 1 for a single leaf.
 */
export function bvhTraversalStackSize(bvh: Bvh): number {
  const d = bvhMaxDepth(bvh);
  return d < 0 ? 0 : d + 1;
}

const f32Scratch = new Float32Array(1);
const u32Scratch = new Uint32Array(f32Scratch.buffer);

/** Largest f32 <= x (x finite). */
export function f32RoundDown(x: number): number {
  const f = Math.fround(x);
  if (f <= x) return f;
  f32Scratch[0] = f;
  if (f === 0) return -Math.pow(2, -149);
  u32Scratch[0] += f > 0 ? -1 : 1;
  return f32Scratch[0];
}

/** Smallest f32 >= x (x finite). */
export function f32RoundUp(x: number): number {
  return -f32RoundDown(-x);
}

export interface PackedGpuBvh {
  nodeCount: number;
  /** BvhNode array, nodeCount * 32 bytes */
  nodes: ArrayBuffer;
  /** WindingNode array, nodeCount * 32 bytes */
  windingNodes: ArrayBuffer;
  /** Triangle ids in leaf order */
  order: Uint32Array;
  /** See bvhTraversalStackSize */
  stackSize: number;
}

/**
 * Pack a BVH for the shader. Boxes are rounded outward and radii upward to
 * f32 so the GPU never prunes a node that the float64 bounds would keep.
 */
export function packBvhForGpu(bvh: Bvh): PackedGpuBvh {
  const n = bvh.nodeCount;
  const nodes = new ArrayBuffer(n * GPU_BVH_NODE_BYTES);
  const nf = new Float32Array(nodes);
  const nu = new Uint32Array(nodes);
  const windingNodes = new ArrayBuffer(n * GPU_BVH_NODE_BYTES);
  const wf = new Float32Array(windingNodes);
  for (let i = 0; i < n; i++) {
    const o = i * 8;
    for (let k = 0; k < 3; k++) {
      nf[o + k] = f32RoundDown(bvh.bounds[i * 6 + k]);
      nf[o + 4 + k] = f32RoundUp(bvh.bounds[i * 6 + 3 + k]);
      wf[o + k] = bvh.areaNormal[i * 3 + k];
      wf[o + 4 + k] = bvh.center[i * 3 + k];
    }
    const leaf = bvh.count[i] > 0;
    nu[o + 3] = leaf ? bvh.start[i] : bvh.right[i];
    nu[o + 7] = leaf ? bvh.count[i] : 0;
    wf[o + 3] = f32RoundUp(bvh.radius[i]);
  }
  return { nodeCount: n, nodes, windingNodes, order: bvh.order, stackSize: bvhTraversalStackSize(bvh) };
}

/**
 * Resolve the acceleration option: 'auto' uses the BVH for meshes with at
 * least BVH_TRIANGLE_THRESHOLD triangles (same rule as the CPU field).
 */
export function resolveDistanceAccel(triangleCount: number, option: DistanceAccelOption = 'auto'): DistanceAccel {
  if (option !== 'auto') return option;
  return triangleCount >= BVH_TRIANGLE_THRESHOLD ? 'bvh' : 'brute';
}
