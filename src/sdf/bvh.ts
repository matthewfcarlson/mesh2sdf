/**
 * Triangle BVH used to accelerate the CPU reference distance field.
 *
 * Layout (flat typed arrays, depth-first order, left child = node + 1):
 *  - `bounds`:  6 floats per node (min xyz, max xyz), float64
 *  - `right`:   index of the right child (internal nodes), -1 for leaves
 *  - `start`/`count`: leaf range into `order` (count > 0 only for leaves)
 *  - `order`:   triangle indices, permuted so each leaf is a contiguous run
 *  - winding data per node: `areaNormal` (sum of 0.5*cross, 3 floats),
 *    `center` (area-weighted centroid, 3), `radius` (max vertex distance
 *    from `center`)
 *
 * Because the arrays are flat and index-based they could be uploaded to a
 * GPU storage buffer as-is (see the note at the bottom of this file).
 *
 * Closest-triangle search is exact: branch and bound with squared
 * point-AABB distance, near child first. Ties on squared distance resolve to
 * the lowest triangle index so results are identical to a brute-force scan.
 */

import type { Mesh } from '../mesh/types';

export type V3 = [number, number, number];

export interface Bvh {
  nodeCount: number;
  bounds: Float64Array;
  right: Int32Array;
  start: Int32Array;
  count: Int32Array;
  order: Uint32Array;
  areaNormal: Float64Array;
  center: Float64Array;
  radius: Float64Array;
  mesh: Mesh;
}

export interface BvhBuildOptions {
  /** Maximum triangles per leaf (default 4) */
  leafSize?: number;
  /** SAH bins; 0 forces a plain median split (default 12) */
  sahBins?: number;
}

/** Meshes with at least this many triangles use the BVH by default. */
export const BVH_TRIANGLE_THRESHOLD = 256;

export function buildBvh(mesh: Mesh, options: BvhBuildOptions = {}): Bvh {
  const leafSize = Math.max(1, options.leafSize ?? 4);
  const bins = options.sahBins ?? 12;
  const T = mesh.triangleCount;
  const v = mesh.vertices;
  const idx = mesh.indices;

  const tmin = new Float64Array(T * 3);
  const tmax = new Float64Array(T * 3);
  const cen = new Float64Array(T * 3);
  for (let t = 0; t < T; t++) {
    for (let k = 0; k < 3; k++) {
      const a = v[idx[t * 3] * 3 + k], b = v[idx[t * 3 + 1] * 3 + k], c = v[idx[t * 3 + 2] * 3 + k];
      tmin[t * 3 + k] = Math.min(a, b, c);
      tmax[t * 3 + k] = Math.max(a, b, c);
      cen[t * 3 + k] = (a + b + c) / 3;
    }
  }

  const order = new Uint32Array(T);
  for (let t = 0; t < T; t++) order[t] = t;

  const maxNodes = Math.max(1, 2 * T);
  const bounds = new Float64Array(maxNodes * 6);
  const right = new Int32Array(maxNodes).fill(-1);
  const start = new Int32Array(maxNodes);
  const count = new Int32Array(maxNodes);
  let nodeCount = 0;

  const binMin = new Float64Array(bins * 3);
  const binMax = new Float64Array(bins * 3);
  const binCnt = new Int32Array(bins);
  const area = (x: number, y: number, z: number) => x * y + y * z + z * x;

  const build = (lo: number, hi: number): number => {
    const node = nodeCount++;
    let bx0 = Infinity, by0 = Infinity, bz0 = Infinity, bx1 = -Infinity, by1 = -Infinity, bz1 = -Infinity;
    let cx0 = Infinity, cy0 = Infinity, cz0 = Infinity, cx1 = -Infinity, cy1 = -Infinity, cz1 = -Infinity;
    for (let i = lo; i < hi; i++) {
      const t = order[i] * 3;
      bx0 = Math.min(bx0, tmin[t]); by0 = Math.min(by0, tmin[t + 1]); bz0 = Math.min(bz0, tmin[t + 2]);
      bx1 = Math.max(bx1, tmax[t]); by1 = Math.max(by1, tmax[t + 1]); bz1 = Math.max(bz1, tmax[t + 2]);
      cx0 = Math.min(cx0, cen[t]); cy0 = Math.min(cy0, cen[t + 1]); cz0 = Math.min(cz0, cen[t + 2]);
      cx1 = Math.max(cx1, cen[t]); cy1 = Math.max(cy1, cen[t + 1]); cz1 = Math.max(cz1, cen[t + 2]);
    }
    bounds.set([bx0, by0, bz0, bx1, by1, bz1], node * 6);
    const n = hi - lo;
    const cmin = [cx0, cy0, cz0], cext = [cx1 - cx0, cy1 - cy0, cz1 - cz0];
    const axis = cext[0] >= cext[1] && cext[0] >= cext[2] ? 0 : cext[1] >= cext[2] ? 1 : 2;

    const makeLeaf = () => {
      start[node] = lo;
      count[node] = n;
      return node;
    };
    if (n <= leafSize || cext[axis] <= 0) {
      // Coincident centroids can't be split spatially; oversized leaf is fine.
      return makeLeaf();
    }

    let mid = -1;
    if (bins > 1) {
      const scale = bins / cext[axis];
      binMin.fill(Infinity); binMax.fill(-Infinity); binCnt.fill(0);
      for (let i = lo; i < hi; i++) {
        const t = order[i] * 3;
        const b = Math.min(bins - 1, Math.floor((cen[t + axis] - cmin[axis]) * scale));
        binCnt[b]++;
        for (let k = 0; k < 3; k++) {
          binMin[b * 3 + k] = Math.min(binMin[b * 3 + k], tmin[t + k]);
          binMax[b * 3 + k] = Math.max(binMax[b * 3 + k], tmax[t + k]);
        }
      }
      // Sweep from the right for suffix areas/counts, then left.
      const rightCost = new Float64Array(bins);
      const rightN = new Int32Array(bins);
      const m = [Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity];
      let c = 0;
      for (let b = bins - 1; b > 0; b--) {
        if (binCnt[b]) for (let k = 0; k < 3; k++) {
          m[k] = Math.min(m[k], binMin[b * 3 + k]);
          m[k + 3] = Math.max(m[k + 3], binMax[b * 3 + k]);
        }
        c += binCnt[b];
        rightN[b] = c;
        rightCost[b] = c ? area(m[3] - m[0], m[4] - m[1], m[5] - m[2]) : 0;
      }
      const l = [Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity];
      let lc = 0, bestCost = Infinity, bestBin = -1;
      for (let b = 0; b < bins - 1; b++) {
        if (binCnt[b]) for (let k = 0; k < 3; k++) {
          l[k] = Math.min(l[k], binMin[b * 3 + k]);
          l[k + 3] = Math.max(l[k + 3], binMax[b * 3 + k]);
        }
        lc += binCnt[b];
        if (lc === 0 || rightN[b + 1] === 0) continue;
        const cost = lc * area(l[3] - l[0], l[4] - l[1], l[5] - l[2]) + rightN[b + 1] * rightCost[b + 1];
        if (cost < bestCost) { bestCost = cost; bestBin = b; }
      }
      if (bestBin >= 0) {
        // Partition by bin index.
        let i = lo, j = hi - 1;
        while (i <= j) {
          const b = Math.min(bins - 1, Math.floor((cen[order[i] * 3 + axis] - cmin[axis]) * scale));
          if (b <= bestBin) i++;
          else { const tmp = order[i]; order[i] = order[j]; order[j] = tmp; j--; }
        }
        if (i > lo && i < hi) mid = i;
      }
    }
    if (mid < 0) {
      // Median split on centroid along the widest axis.
      const sub = Array.from(order.subarray(lo, hi)).sort((a, b) => cen[a * 3 + axis] - cen[b * 3 + axis] || a - b);
      order.set(sub, lo);
      mid = lo + (n >> 1);
    }

    build(lo, mid);
    right[node] = build(mid, hi);
    return node;
  };

  if (T > 0) build(0, T);

  // Winding-number aggregates, bottom-up (children have larger indices).
  const areaNormal = new Float64Array(nodeCount * 3);
  const center = new Float64Array(nodeCount * 3);
  const radius = new Float64Array(nodeCount);
  const areaSum = new Float64Array(nodeCount);
  const wsum = new Float64Array(nodeCount * 3); // area-weighted centroid accumulator
  const triArea = (t: number) => {
    const a = idx[t * 3] * 3, b = idx[t * 3 + 1] * 3, c = idx[t * 3 + 2] * 3;
    const ux = v[b] - v[a], uy = v[b + 1] - v[a + 1], uz = v[b + 2] - v[a + 2];
    const wx = v[c] - v[a], wy = v[c + 1] - v[a + 1], wz = v[c + 2] - v[a + 2];
    return [0.5 * (uy * wz - uz * wy), 0.5 * (uz * wx - ux * wz), 0.5 * (ux * wy - uy * wx)];
  };
  for (let node = nodeCount - 1; node >= 0; node--) {
    if (count[node] > 0) {
      for (let i = start[node]; i < start[node] + count[node]; i++) {
        const t = order[i];
        const n = triArea(t);
        const A = Math.hypot(n[0], n[1], n[2]);
        for (let k = 0; k < 3; k++) {
          areaNormal[node * 3 + k] += n[k];
          wsum[node * 3 + k] += A * cen[t * 3 + k];
        }
        areaSum[node] += A;
      }
      for (let k = 0; k < 3; k++) {
        const bmid = 0.5 * (bounds[node * 6 + k] + bounds[node * 6 + 3 + k]);
        center[node * 3 + k] = areaSum[node] > 0 ? wsum[node * 3 + k] / areaSum[node] : bmid;
      }
      let r2 = 0;
      for (let i = start[node]; i < start[node] + count[node]; i++) {
        const t = order[i];
        for (let c = 0; c < 3; c++) {
          const o = idx[t * 3 + c] * 3;
          const dx = v[o] - center[node * 3], dy = v[o + 1] - center[node * 3 + 1], dz = v[o + 2] - center[node * 3 + 2];
          r2 = Math.max(r2, dx * dx + dy * dy + dz * dz);
        }
      }
      radius[node] = Math.sqrt(r2);
    } else {
      const l = node + 1, r = right[node];
      for (let k = 0; k < 3; k++) {
        areaNormal[node * 3 + k] = areaNormal[l * 3 + k] + areaNormal[r * 3 + k];
        wsum[node * 3 + k] = wsum[l * 3 + k] + wsum[r * 3 + k];
      }
      areaSum[node] = areaSum[l] + areaSum[r];
      for (let k = 0; k < 3; k++) {
        const bmid = 0.5 * (bounds[node * 6 + k] + bounds[node * 6 + 3 + k]);
        center[node * 3 + k] = areaSum[node] > 0 ? wsum[node * 3 + k] / areaSum[node] : bmid;
      }
      // Child spheres enclose child vertices, so this encloses all vertices.
      let rad = 0;
      for (const ch of [l, r]) {
        const dx = center[ch * 3] - center[node * 3], dy = center[ch * 3 + 1] - center[node * 3 + 1], dz = center[ch * 3 + 2] - center[node * 3 + 2];
        rad = Math.max(rad, Math.hypot(dx, dy, dz) + radius[ch]);
      }
      radius[node] = rad;
    }
  }

  return {
    nodeCount, bounds, right, start, count, order, areaNormal, center, radius, mesh,
  };
}

function boxDistSq(b: Float64Array, node: number, q: V3): number {
  const o = node * 6;
  let d = 0;
  for (let k = 0; k < 3; k++) {
    const x = q[k];
    const lo = b[o + k], hi = b[o + 3 + k];
    const e = x < lo ? lo - x : x > hi ? x - hi : 0;
    d += e * e;
  }
  return d;
}

/**
 * Closest triangle to `q`. `evalTri(t)` returns the squared distance of
 * triangle t (the caller keeps the full closest-point record; `onBest` is
 * invoked each time a new best is found, with the squared distance).
 * Returns the triangle index, or -1 for an empty mesh. Ties go to the lowest
 * triangle index, matching a forward brute-force scan with strict `<`.
 */
export function bvhClosestTriangle(
  bvh: Bvh,
  q: V3,
  evalTri: (t: number) => number
): number {
  if (bvh.nodeCount === 0) return -1;
  let bestD = Infinity;
  let bestT = -1;
  const stack: number[] = [0];
  const stackD: number[] = [boxDistSq(bvh.bounds, 0, q)];
  // Rounding slack so a box whose true bound equals bestD is never pruned.
  const slack = 1 + 1e-12;
  while (stack.length) {
    const node = stack.pop()!;
    const nd = stackD.pop()!;
    if (nd > bestD * slack) continue;
    const c = bvh.count[node];
    if (c > 0) {
      const s = bvh.start[node];
      for (let i = s; i < s + c; i++) {
        const t = bvh.order[i];
        const d = evalTri(t);
        if (d < bestD || (d === bestD && t < bestT)) {
          bestD = d;
          bestT = t;
        }
      }
    } else {
      const l = node + 1, r = bvh.right[node];
      const dl = boxDistSq(bvh.bounds, l, q), dr = boxDistSq(bvh.bounds, r, q);
      // Push far child first so the near one is popped first.
      if (dl <= dr) {
        stack.push(r, l); stackD.push(dr, dl);
      } else {
        stack.push(l, r); stackD.push(dl, dr);
      }
    }
  }
  return bestT;
}

/** Default far-field ratio: use the dipole when dist > beta * radius. */
export const WINDING_BETA = 2;

/**
 * Hierarchical generalized winding number. Nodes whose bounding sphere is
 * farther than `beta * radius` contribute a first-order (dipole) solid-angle
 * approximation N . (c - p) / |c - p|^3 with N the summed area normal;
 * nearer nodes recurse down to exact per-triangle solid angles
 * (`exactTri`). Error shrinks as beta grows; with beta = Infinity the result
 * equals the exact sum. Cost is roughly O(log T) per point for far-field
 * heavy queries.
 */
export function bvhWindingNumber(
  bvh: Bvh,
  q: V3,
  exactTri: (t: number) => number,
  beta: number = WINDING_BETA
): number {
  if (bvh.nodeCount === 0) return 0;
  let sum = 0;
  const stack: number[] = [0];
  while (stack.length) {
    const node = stack.pop()!;
    const dx = bvh.center[node * 3] - q[0];
    const dy = bvh.center[node * 3 + 1] - q[1];
    const dz = bvh.center[node * 3 + 2] - q[2];
    const d2 = dx * dx + dy * dy + dz * dz;
    const r = bvh.radius[node];
    if (d2 > beta * beta * r * r) {
      const d = Math.sqrt(d2);
      sum += (bvh.areaNormal[node * 3] * dx + bvh.areaNormal[node * 3 + 1] * dy + bvh.areaNormal[node * 3 + 2] * dz) / (d2 * d);
      continue;
    }
    const c = bvh.count[node];
    if (c > 0) {
      for (let i = bvh.start[node]; i < bvh.start[node] + c; i++) sum += exactTri(bvh.order[i]);
    } else {
      stack.push(node + 1, bvh.right[node]);
    }
  }
  return sum / (4 * Math.PI);
}

/*
 * GPU note (not implemented): `bounds` (f32 x6, pad to vec4 pairs), `right`,
 * `start`, `count` and `order` can be uploaded as storage buffers and
 * traversed in WGSL with a fixed-size local stack (e.g. array<u32, 32>; depth
 * is bounded by log2(T) for SAH/median splits plus a few). The loop body is
 * identical to bvhClosestTriangle: pop, skip if boxDistSq > best, else test
 * leaf triangles with the existing closestPointOnTriangle routine and keep
 * the lowest-index tie-break. The existing pseudonormal buffer is indexed by
 * the original triangle id (`order[i]`), so it needs no reordering. For
 * winding mode upload areaNormal/center/radius the same way.
 */
