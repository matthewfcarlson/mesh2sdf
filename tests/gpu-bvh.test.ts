import { describe, it, expect } from 'vitest';
import * as fs from 'fs';
import * as path from 'path';
import { parseOBJ } from '../src/mesh/obj-loader';
import { computeBounds, type Mesh } from '../src/mesh/types';
import { buildBvh, bvhClosestTriangle, BVH_TRIANGLE_THRESHOLD, type Bvh, type V3 } from '../src/sdf/bvh';
import { closestPointOnTriangle, type Vec3Tuple } from '../src/sdf/cpu-distance-field';
import {
  packBvhForGpu,
  bvhMaxDepth,
  bvhTraversalStackSize,
  f32RoundDown,
  f32RoundUp,
  resolveDistanceAccel,
  GPU_BVH_STACK_SIZE,
  GPU_BVH_NODE_BYTES,
  type PackedGpuBvh,
} from '../src/sdf/gpu-bvh';

const root = path.join(__dirname, '..');
const loadOBJ = (f: string) => parseOBJ(fs.readFileSync(path.join(root, 'public', 'meshes', f), 'utf-8'));

function vtx(mesh: Mesh, i: number): Vec3Tuple {
  return [mesh.vertices[i * 3], mesh.vertices[i * 3 + 1], mesh.vertices[i * 3 + 2]];
}
function triDistSq(mesh: Mesh, t: number, q: V3): number {
  const ix = mesh.indices;
  return closestPointOnTriangle(q, vtx(mesh, ix[t * 3]), vtx(mesh, ix[t * 3 + 1]), vtx(mesh, ix[t * 3 + 2])).distSq;
}

/** Decoded view of the packed buffers, as the shader reads them. */
function decode(p: PackedGpuBvh) {
  const nf = new Float32Array(p.nodes);
  const nu = new Uint32Array(p.nodes);
  const wf = new Float32Array(p.windingNodes);
  return {
    bmin: (n: number) => [nf[n * 8], nf[n * 8 + 1], nf[n * 8 + 2]],
    bmax: (n: number) => [nf[n * 8 + 4], nf[n * 8 + 5], nf[n * 8 + 6]],
    a: (n: number) => nu[n * 8 + 3],
    b: (n: number) => nu[n * 8 + 7],
    normal: (n: number) => [wf[n * 8], wf[n * 8 + 1], wf[n * 8 + 2]],
    radius: (n: number) => wf[n * 8 + 3],
    center: (n: number) => [wf[n * 8 + 4], wf[n * 8 + 5], wf[n * 8 + 6]],
  };
}

/**
 * JS port of closest_bvh in mesh-distance.wgsl (packed buffers, fixed stack,
 * conditional push). Returns the triangle and the peak stack occupancy.
 */
function shaderClosest(mesh: Mesh, p: PackedGpuBvh, q: V3, stackSize: number) {
  const d = decode(p);
  const box = (n: number) => {
    const lo = d.bmin(n), hi = d.bmax(n);
    let s = 0;
    for (let k = 0; k < 3; k++) {
      const e = Math.max(lo[k] - q[k], q[k] - hi[k], 0);
      s += e * e;
    }
    return s;
  };
  let bestD = 3.4e38, bestT = 0, peak = 1;
  const stack = new Array<number>(stackSize);
  stack[0] = 0;
  let sp = 1;
  while (sp > 0) {
    const n = stack[--sp];
    const bound = bestD * 1.0001;
    if (box(n) > bound) continue;
    const a = d.a(n), c = d.b(n);
    if (c > 0) {
      for (let i = a; i < a + c; i++) {
        const t = p.order[i];
        const dd = triDistSq(mesh, t, q);
        if (dd < bestD || (dd === bestD && t < bestT)) { bestD = dd; bestT = t; }
      }
    } else {
      if (sp + 2 > stackSize) return { tri: -2, peak };
      const l = n + 1, dl = box(l), dr = box(a);
      const [near, far, dn, df] = dl > dr ? [a, l, dr, dl] : [l, a, dl, dr];
      if (df <= bound) stack[sp++] = far;
      if (dn <= bound) stack[sp++] = near;
      peak = Math.max(peak, sp);
    }
  }
  return { tri: bestT, peak };
}

/** Peak stack occupancy of an unpruned traversal pushing both children (worst case). */
function fullTraversalPeak(bvh: Bvh): number {
  const stack = [0];
  let peak = 1;
  while (stack.length) {
    const n = stack.pop()!;
    if (bvh.count[n] === 0) {
      stack.push(bvh.right[n], n + 1);
      peak = Math.max(peak, stack.length);
    }
  }
  return peak;
}

function rng(seed: number) {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function meshFromTris(verts: number[]): Mesh {
  const vertices = new Float32Array(verts);
  const indices = new Uint32Array(vertices.length / 3).map((_, i) => i);
  return { vertices, indices, triangleCount: indices.length / 3, bounds: computeBounds(vertices) };
}

describe('f32 outward rounding', () => {
  it('brackets doubles with adjacent floats', () => {
    for (const x of [0.1, -0.1, 1 / 3, -1 / 3, 1e-30, -1e-30, 12345.678901]) {
      const lo = f32RoundDown(x), hi = f32RoundUp(x);
      expect(lo).toBeLessThanOrEqual(x);
      expect(hi).toBeGreaterThanOrEqual(x);
      expect(Math.fround(lo)).toBe(lo);
      expect(Math.fround(hi)).toBe(hi);
      expect(hi).toBeGreaterThan(lo);
    }
  });
  it('is the identity on f32 values', () => {
    for (const x of [0, 1, -2.5, Math.fround(0.1), Math.fround(-7.3)]) {
      expect(f32RoundDown(x)).toBe(x);
      expect(f32RoundUp(x)).toBe(x);
    }
  });
});

describe('packBvhForGpu', () => {
  for (const name of ['cube', 'sphere', 'teapot']) {
    it(`${name}: packed buffers decode to the BVH`, () => {
      const mesh = loadOBJ(`${name}.obj`);
      const bvh = buildBvh(mesh);
      const p = packBvhForGpu(bvh);
      expect(p.nodeCount).toBe(bvh.nodeCount);
      expect(p.nodes.byteLength).toBe(bvh.nodeCount * GPU_BVH_NODE_BYTES);
      expect(p.windingNodes.byteLength).toBe(bvh.nodeCount * GPU_BVH_NODE_BYTES);
      expect(Array.from(p.order).sort((a, b) => a - b)).toEqual(Array.from({ length: mesh.triangleCount }, (_, i) => i));
      const d = decode(p);
      const covered = new Uint8Array(mesh.triangleCount);
      for (let n = 0; n < bvh.nodeCount; n++) {
        const lo = d.bmin(n), hi = d.bmax(n);
        for (let k = 0; k < 3; k++) {
          expect(lo[k]).toBeLessThanOrEqual(bvh.bounds[n * 6 + k]);
          expect(hi[k]).toBeGreaterThanOrEqual(bvh.bounds[n * 6 + 3 + k]);
          expect(d.normal(n)[k]).toBeCloseTo(bvh.areaNormal[n * 3 + k], 5);
          expect(d.center(n)[k]).toBeCloseTo(bvh.center[n * 3 + k], 5);
        }
        expect(d.radius(n)).toBeGreaterThanOrEqual(bvh.radius[n]);
        if (bvh.count[n] > 0) {
          expect(d.a(n)).toBe(bvh.start[n]);
          expect(d.b(n)).toBe(bvh.count[n]);
          for (let i = d.a(n); i < d.a(n) + d.b(n); i++) covered[p.order[i]]++;
        } else {
          expect(d.a(n)).toBe(bvh.right[n]);
          expect(d.b(n)).toBe(0);
        }
      }
      expect(covered.every((c) => c === 1)).toBe(true);
    });
  }

  it('handles an empty BVH', () => {
    const empty: Mesh = { vertices: new Float32Array(0), indices: new Uint32Array(0), triangleCount: 0, bounds: computeBounds(new Float32Array(0)) };
    const p = packBvhForGpu(buildBvh(empty));
    expect(p.nodeCount).toBe(0);
    expect(p.stackSize).toBe(0);
    expect(p.nodes.byteLength).toBe(0);
  });
});

describe('traversal stack depth bound', () => {
  it('single leaf needs one slot', () => {
    const bvh = buildBvh(meshFromTris([0, 0, 0, 1, 0, 0, 0, 1, 0]));
    expect(bvhMaxDepth(bvh)).toBe(0);
    expect(bvhTraversalStackSize(bvh)).toBe(1);
  });

  for (const name of ['cube', 'sphere', 'torus', 'suzanne', 'teapot', 'bunny']) {
    it(`${name}: bound holds and fits the shader stack`, () => {
      const mesh = loadOBJ(`${name}.obj`);
      const bvh = buildBvh(mesh);
      const size = bvhTraversalStackSize(bvh);
      expect(size).toBe(bvhMaxDepth(bvh) + 1);
      expect(fullTraversalPeak(bvh)).toBeLessThanOrEqual(size);
      expect(size).toBeLessThanOrEqual(GPU_BVH_STACK_SIZE);
    });
  }

  it('a degenerate chain exceeds the stack and is detected', () => {
    // Hand-built worst case (a builder on real meshes stays balanced):
    // internal nodes 0..n-1 form a left spine (left = node + 1), each with a
    // leaf right child stored after the spine.
    const bvh = buildBvh(meshFromTris([0, 0, 0, 1, 0, 0, 0, 1, 0]));
    const n = GPU_BVH_STACK_SIZE + 4;
    const chain: Bvh = {
      ...bvh,
      nodeCount: 2 * n + 1,
      count: new Int32Array(2 * n + 1),
      right: new Int32Array(2 * n + 1).fill(-1),
    };
    for (let i = 0; i < n; i++) chain.right[i] = n + 1 + i;
    for (let i = n; i < 2 * n + 1; i++) chain.count[i] = 1;
    expect(bvhMaxDepth(chain)).toBe(n);
    expect(bvhTraversalStackSize(chain)).toBeGreaterThan(GPU_BVH_STACK_SIZE);
  });
});

describe('shader traversal (JS port over packed buffers) matches brute force', () => {
  for (const name of ['sphere', 'torus', 'suzanne', 'teapot']) {
    it(name, () => {
      const mesh = loadOBJ(`${name}.obj`);
      const bvh = buildBvh(mesh);
      const p = packBvhForGpu(bvh);
      const r = rng(3);
      const { min, max } = mesh.bounds;
      for (let i = 0; i < 200; i++) {
        const f = (a: number, b: number) => a - 0.3 * (b - a) + r() * 1.6 * (b - a);
        const q: V3 = i < 20
          ? vtx(mesh, Math.floor(r() * (mesh.vertices.length / 3)))
          : [f(min.x, max.x), f(min.y, max.y), f(min.z, max.z)];
        let bruteT = 0, bruteD = Infinity;
        for (let t = 0; t < mesh.triangleCount; t++) {
          const d = triDistSq(mesh, t, q);
          if (d < bruteD) { bruteD = d; bruteT = t; }
        }
        const s = shaderClosest(mesh, p, q, GPU_BVH_STACK_SIZE);
        expect(s.tri).toBe(bruteT);
        expect(s.peak).toBeLessThanOrEqual(p.stackSize);
        expect(bvhClosestTriangle(bvh, q, (t) => triDistSq(mesh, t, q))).toBe(bruteT);
      }
    });
  }

  it('reports overflow with a too-small stack', () => {
    const mesh = loadOBJ('teapot.obj');
    const p = packBvhForGpu(buildBvh(mesh));
    expect(shaderClosest(mesh, p, [0, 0, 0], 2).tri).toBe(-2);
  });
});

describe('resolveDistanceAccel', () => {
  it('uses the CPU threshold for auto and honours forcing', () => {
    expect(resolveDistanceAccel(BVH_TRIANGLE_THRESHOLD - 1)).toBe('brute');
    expect(resolveDistanceAccel(BVH_TRIANGLE_THRESHOLD)).toBe('bvh');
    expect(resolveDistanceAccel(12, 'bvh')).toBe('bvh');
    expect(resolveDistanceAccel(100000, 'brute')).toBe('brute');
  });
});

describe('mesh-distance.wgsl constants', () => {
  it('BVH_STACK_SIZE matches GPU_BVH_STACK_SIZE', () => {
    const src = fs.readFileSync(path.join(root, 'src', 'shaders', 'mesh-distance.wgsl'), 'utf-8');
    const m = src.match(/const BVH_STACK_SIZE: u32 = (\d+)u;/);
    expect(m).not.toBeNull();
    expect(Number(m![1])).toBe(GPU_BVH_STACK_SIZE);
    expect(src).toMatch(/@binding\(5\) var<storage, read> bvh_nodes/);
    expect(src).toMatch(/@binding\(7\) var<storage, read> bvh_order/);
    // Default limit maxStorageBuffersPerShaderStage = 8.
    expect((src.match(/var<storage/g) ?? []).length).toBeLessThanOrEqual(8);
  });
});
