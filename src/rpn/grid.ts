import type { BoundingBox } from '../mesh/types';
import type { EncodedRPN } from './encode';
import { evaluateRPN } from './evaluate';

/**
 * Evaluate a program on the voxel centres of a cubic grid, in the layout of
 * computeDistanceFieldCPU: index = (z*res + y)*res + x, voxel size =
 * (bounds.max.x - bounds.min.x) / resolution. Pass the `bounds` of the target
 * field (CpuDistanceField.bounds).
 */
export function evaluateOnGrid(
  encoded: EncodedRPN | Float32Array,
  bounds: BoundingBox,
  resolution: number
): Float32Array {
  const vs = (bounds.max.x - bounds.min.x) / resolution;
  const out = new Float32Array(resolution ** 3);
  for (let z = 0; z < resolution; z++)
    for (let y = 0; y < resolution; y++)
      for (let x = 0; x < resolution; x++)
        out[(z * resolution + y) * resolution + x] = evaluateRPN(encoded, [
          bounds.min.x + (x + 0.5) * vs,
          bounds.min.y + (y + 0.5) * vs,
          bounds.min.z + (z + 0.5) * vs,
        ]);
  return out;
}
