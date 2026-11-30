import type { Mesh } from '../mesh/types';
import type { SdfNode } from '../rpn/tree';
import { evaluateFitDense } from './dense-eval';

export interface SurfaceChamfer {
  /** Mean of the mesh->model and model->mesh surface distances, world units */
  chamfer: number;
  /** The same in voxels of `voxelSize` */
  chamferVox: number;
}

/**
 * Surface Chamfer of a fitted tree against its mesh: the mean of the precision
 * (model surface -> mesh) and recall (mesh -> model surface) mean distances.
 * Reduced sampling (the on-page readout runs on the main thread).
 */
export function surfaceChamfer(mesh: Mesh, tree: SdfNode, voxelSize: number): SurfaceChamfer {
  const d = evaluateFitDense(mesh, tree, { surfacePoints: 20000, gridResolution: 64, normalPoints: 1, farFieldCells: 0 });
  return { chamfer: d.chamfer, chamferVox: d.chamfer / voxelSize };
}
