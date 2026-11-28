export interface FieldLoss {
  mse: number;
  maxError: number;
  /** MSE over voxels where |reference| <= band (NaN if none) */
  nearSurfaceMse: number;
  /** Max abs error over the same voxels (0 if none) */
  nearSurfaceMaxError: number;
  nearSurfaceCount: number;
}

/** Compare a candidate field to a reference field; `band` is the near-surface half-width in distance units. */
export function computeLoss(reference: Float32Array, candidate: Float32Array, band: number): FieldLoss {
  if (reference.length !== candidate.length) {
    throw new Error(`field size mismatch: ${reference.length} vs ${candidate.length}`);
  }
  let sum = 0, max = 0, nsum = 0, nmax = 0, nc = 0;
  for (let i = 0; i < reference.length; i++) {
    const e = Math.abs(candidate[i] - reference[i]);
    sum += e * e;
    if (e > max) max = e;
    if (Math.abs(reference[i]) <= band) {
      nsum += e * e;
      nc++;
      if (e > nmax) nmax = e;
    }
  }
  return {
    mse: reference.length ? sum / reference.length : 0,
    maxError: max,
    nearSurfaceMse: nc ? nsum / nc : NaN,
    nearSurfaceMaxError: nmax,
    nearSurfaceCount: nc,
  };
}
