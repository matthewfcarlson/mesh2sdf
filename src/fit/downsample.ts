/** Reference-field downsampling for fitting (pure). */

/** Smallest integer factor f dividing `resolution` with resolution / f <= maxResolution. */
export function downsampleFactor(resolution: number, maxResolution: number): number {
  if (resolution <= maxResolution) return 1;
  for (let f = Math.ceil(resolution / maxResolution); f < resolution; f++) {
    if (resolution % f === 0) return f;
  }
  return resolution;
}

/**
 * Box-average downsample of a cubic field by an integer factor. Voxel centres
 * of the output coincide with block centres, so the same bounds apply.
 */
export function downsampleField(
  data: Float32Array,
  resolution: number,
  factor: number
): { data: Float32Array; resolution: number } {
  if (factor === 1) return { data, resolution };
  if (!Number.isInteger(factor) || factor < 1 || resolution % factor !== 0) {
    throw new Error(`factor ${factor} does not divide resolution ${resolution}`);
  }
  const n = resolution / factor;
  const out = new Float32Array(n ** 3);
  const inv = 1 / factor ** 3;
  for (let z = 0; z < n; z++)
    for (let y = 0; y < n; y++)
      for (let x = 0; x < n; x++) {
        let s = 0;
        for (let dz = 0; dz < factor; dz++)
          for (let dy = 0; dy < factor; dy++) {
            const base = ((z * factor + dz) * resolution + (y * factor + dy)) * resolution + x * factor;
            for (let dx = 0; dx < factor; dx++) s += data[base + dx];
          }
        out[(z * n + y) * n + x] = s * inv;
      }
  return { data: out, resolution: n };
}
