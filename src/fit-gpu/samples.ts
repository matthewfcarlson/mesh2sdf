/**
 * Sample buffers for the GPU refiner from a reference field, either a CPU
 * field (CpuDistanceField / ReferenceField) or a GPU 3D texture (r32float,
 * or rgba32float with the distance in .w as produced by computeDistanceField
 * withNormals). Sample selection itself (near-surface band + stratified far
 * voxels, with inverse-probability weights) stays selectSamples on the CPU:
 * a field readback is at most a few MB and happens once per fit.
 */

import type { BoundingBox } from '../mesh/types';
import { selectSamples, type ReferenceField, type SampleOptions, type SampleSet } from '../fit/samples';
import type { GpuRefiner, GpuSamples } from './refiner';

/** Bytes per row padded to the 256-byte copy alignment. */
export function paddedBytesPerRow(width: number, bytesPerTexel: number): number {
  return Math.ceil((width * bytesPerTexel) / 256) * 256;
}

/**
 * Unpack a texture readback (rows padded to `bytesPerRow`) into a dense
 * (z*res+y)*res+x distance array (+ normals for 4-channel textures).
 */
export function unpackFieldReadback(
  raw: ArrayBuffer,
  resolution: number,
  channels: 1 | 4,
  bytesPerRow: number
): { data: Float32Array; normals?: Float32Array } {
  const r = resolution;
  const data = new Float32Array(r * r * r);
  const normals = channels === 4 ? new Float32Array(r * r * r * 3) : undefined;
  const rowFloats = bytesPerRow / 4;
  const src = new Float32Array(raw);
  for (let z = 0; z < r; z++)
    for (let y = 0; y < r; y++) {
      const row = (z * r + y) * rowFloats;
      for (let x = 0; x < r; x++) {
        const i = (z * r + y) * r + x;
        if (channels === 1) data[i] = src[row + x];
        else {
          const o = row + x * 4;
          normals![i * 3] = src[o]; normals![i * 3 + 1] = src[o + 1]; normals![i * 3 + 2] = src[o + 2];
          data[i] = src[o + 3];
        }
      }
    }
  return { data, normals };
}

/** Read a cubic distance texture back into a ReferenceField. */
export async function readReferenceField(
  device: GPUDevice,
  texture: GPUTexture,
  bounds: BoundingBox,
  resolution = texture.width
): Promise<ReferenceField> {
  const channels = texture.format === 'rgba32float' ? 4 : texture.format === 'r32float' ? 1 : 0;
  if (!channels) throw new Error(`readReferenceField: unsupported format ${texture.format}`);
  if (!(texture.usage & GPUTextureUsage.COPY_SRC)) throw new Error('readReferenceField: texture needs COPY_SRC usage');
  const bpr = paddedBytesPerRow(resolution, channels * 4);
  const size = bpr * resolution * resolution;
  const buf = device.createBuffer({ size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const enc = device.createCommandEncoder();
  enc.copyTextureToBuffer({ texture }, { buffer: buf, bytesPerRow: bpr, rowsPerImage: resolution }, [resolution, resolution, resolution]);
  device.queue.submit([enc.finish()]);
  await buf.mapAsync(GPUMapMode.READ);
  const raw = buf.getMappedRange().slice(0);
  buf.unmap();
  buf.destroy();
  const { data, normals } = unpackFieldReadback(raw, resolution, channels as 1 | 4, bpr);
  return { data, resolution, bounds, normals };
}

/** selectSamples on a field and upload the result; returns both (CPU copy for rescoring / CPU fallbacks). */
export function uploadFieldSamples(
  refiner: GpuRefiner,
  field: ReferenceField,
  options?: SampleOptions
): { samples: SampleSet; gpu: GpuSamples } {
  const samples = selectSamples(field, options);
  return { samples, gpu: refiner.uploadSamples(samples) };
}
