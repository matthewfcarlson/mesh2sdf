/**
 * Distance field generation from meshes using WebGPU compute shaders.
 */

import { GPUComputeContext, createBuffer, createShaderModule } from '../webgpu/context';
import { Mesh, BoundingBox, boundsCenter, boundsSize } from '../mesh/types';
import distanceFieldShader from '../shaders/mesh-distance.wgsl?raw';
import { computePseudonormals } from './pseudonormals';
import { resolveSignMode, SIGN_MODE_ID, type SignMode, type SignModeOption } from './winding-number';
import { buildBvh, WINDING_BETA } from './bvh';
import {
  packBvhForGpu,
  resolveDistanceAccel,
  GPU_BVH_STACK_SIZE,
  type DistanceAccel,
  type DistanceAccelOption,
  type PackedGpuBvh,
} from './gpu-bvh';

export interface DistanceFieldConfig {
  /** Resolution of the 3D texture (e.g., 64 for 64³) */
  resolution: number;
  /** Padding around the mesh bounds (as fraction of max extent) */
  padding: number;
  /**
   * Sign determination: 'pseudonormal', 'winding' (generalized winding
   * number, robust to holes), or 'auto' (default): winding when
   * computeMeshDiagnostics reports the mesh is not watertight.
   */
  signMode?: SignModeOption;
  /**
   * Also output the per-voxel unit normal (gradient of the signed distance).
   * GPU: the texture becomes rgba32float with xyz = normal, w = signed
   * distance (default false: r32float, distance in r). CPU: adds `normals`.
   */
  withNormals?: boolean;
}

export interface DistanceField {
  /**
   * 3D texture of signed distances: r32float (distance in r), or with
   * `withNormals` rgba32float (xyz = unit normal, w = distance).
   */
  texture: GPUTexture;
  /** True when `texture` is the rgba32float normal + distance layout */
  withNormals: boolean;
  /** Resolution of the texture */
  resolution: number;
  /** World-space bounds of the distance field volume */
  bounds: BoundingBox;
  /** Size of one voxel in world units */
  voxelSize: number;
  /** Sign mode actually used (after resolving 'auto') */
  signMode: SignMode;
  /** Closest-triangle acceleration actually used (after resolving 'auto') */
  accel?: DistanceAccel;
}

/** GPU-only options for computeDistanceField (mirrors CpuFieldOptions). */
export interface GpuFieldOptions {
  /**
   * 'auto' (default): triangle BVH when the mesh has at least
   * BVH_TRIANGLE_THRESHOLD triangles (and its depth fits the shader's
   * traversal stack), else brute force. 'bvh' / 'brute' force either; both
   * give the same closest triangle (ties to the lowest index).
   */
  accel?: DistanceAccelOption;
  /** With the BVH in winding sign mode: exact O(T) winding number instead of the hierarchical dipole approximation (default false). */
  exactWinding?: boolean;
  /** Dipole far-field ratio for the hierarchical winding number (default WINDING_BETA). */
  windingBeta?: number;
}

/**
 * WGSL source of mesh-distance.wgsl for the requested output layout. The
 * shader is written for r32float; the normals variant switches the storage
 * texture format and the WITH_NORMALS constant.
 */
export function distanceShaderSource(withNormals: boolean): string {
  if (!withNormals) return distanceFieldShader;
  const out = distanceFieldShader
    .replace('texture_storage_3d<r32float, write>', 'texture_storage_3d<rgba32float, write>')
    .replace('const WITH_NORMALS: bool = false;', 'const WITH_NORMALS: bool = true;');
  if (out === distanceFieldShader) throw new Error('mesh-distance.wgsl: normals variant markers not found');
  return out;
}

/**
 * Distance, as a fraction of the voxel size, at or below which a voxel centre
 * counts as on the surface: its normal then falls back to the closest
 * feature's pseudonormal (the distance gradient is undefined there). Passed to
 * the shader as a uniform; also used by computeDistanceFieldCPU.
 */
export const SURFACE_EPS_VOXELS = 1e-4;

/** Per-axis compute workgroup size of mesh-distance.wgsl. */
export const DISTANCE_WORKGROUP_SIZE = 4;

const DEFAULT_CONFIG: DistanceFieldConfig = {
  resolution: 64,
  padding: 0.1,
};

export interface VolumeInfo {
  /** World-space bounds of the padded volume */
  bounds: BoundingBox;
  /** Size of one voxel in world units */
  voxelSize: number;
}

/**
 * Compute the padded cubic volume bounds and voxel size for a mesh's bounding box.
 * Creates a cube centered on the mesh with uniform padding.
 */
export function computeVolumeBounds(
  meshBounds: BoundingBox,
  config: DistanceFieldConfig
): VolumeInfo {
  const meshCenter = boundsCenter(meshBounds);
  const meshSize = boundsSize(meshBounds);
  const maxExtent = Math.max(meshSize.x, meshSize.y, meshSize.z);
  const halfExtent = (maxExtent * (1 + config.padding)) / 2;

  const bounds: BoundingBox = {
    min: {
      x: meshCenter.x - halfExtent,
      y: meshCenter.y - halfExtent,
      z: meshCenter.z - halfExtent,
    },
    max: {
      x: meshCenter.x + halfExtent,
      y: meshCenter.y + halfExtent,
      z: meshCenter.z + halfExtent,
    },
  };

  const voxelSize = (halfExtent * 2) / config.resolution;

  return { bounds, voxelSize };
}

/**
 * Compute a signed distance field from a triangle mesh.
 */
export async function computeDistanceField(
  ctx: GPUComputeContext,
  mesh: Mesh,
  config: Partial<DistanceFieldConfig> = {},
  gpuOptions: GpuFieldOptions = {}
): Promise<DistanceField> {
  const cfg = { ...DEFAULT_CONFIG, ...config };
  const { device, queue } = ctx;

  const { bounds: volumeBounds, voxelSize } = computeVolumeBounds(mesh.bounds, cfg);
  const signMode = resolveSignMode(mesh, cfg.signMode);
  const withNormals = cfg.withNormals ?? false;

  // Create output 3D texture
  const texture = device.createTexture({
    label: 'Distance Field',
    size: [cfg.resolution, cfg.resolution, cfg.resolution],
    format: withNormals ? 'rgba32float' : 'r32float',
    dimension: '3d',
    usage:
      GPUTextureUsage.STORAGE_BINDING |
      GPUTextureUsage.TEXTURE_BINDING |
      GPUTextureUsage.COPY_SRC,
  });

  // Upload mesh data
  const vertexBuffer = createBuffer(
    device,
    mesh.vertices,
    GPUBufferUsage.STORAGE,
    'Mesh Vertices'
  );

  const indexBuffer = createBuffer(
    device,
    mesh.indices,
    GPUBufferUsage.STORAGE,
    'Mesh Indices'
  );

  // Angle-weighted pseudonormals (face/edge/vertex per triangle): sign, and
  // the on-surface normal fallback
  const pseudonormals = computePseudonormals(mesh);
  const normalBuffer = createBuffer(
    device,
    pseudonormals.triangleNormals,
    GPUBufferUsage.STORAGE,
    'Mesh Pseudonormals'
  );

  // Triangle BVH (bindings 5-7). The brute-force path binds small dummy
  // buffers since the pipeline layout includes them either way.
  let accel = mesh.triangleCount > 0 ? resolveDistanceAccel(mesh.triangleCount, gpuOptions.accel) : 'brute';
  let packed: PackedGpuBvh | null = null;
  if (accel === 'bvh') {
    packed = packBvhForGpu(buildBvh(mesh));
    // Too deep for the fixed stack: every voxel would overflow and fall back
    // to brute force inside the shader, so skip the traversal ('auto' only).
    if ((gpuOptions.accel ?? 'auto') === 'auto' && packed.stackSize > GPU_BVH_STACK_SIZE) {
      packed = null;
      accel = 'brute';
    }
  }
  const dummy = new Uint32Array(8);
  const bvhNodeBuffer = createBuffer(device, packed ? packed.nodes : dummy, GPUBufferUsage.STORAGE, 'BVH Nodes');
  const bvhWindingBuffer = createBuffer(device, packed ? packed.windingNodes : dummy, GPUBufferUsage.STORAGE, 'BVH Winding Nodes');
  const bvhOrderBuffer = createBuffer(device, packed ? packed.order : dummy, GPUBufferUsage.STORAGE, 'BVH Triangle Order');

  // Create uniform buffer with volume info
  const uniformData = new Float32Array([
    volumeBounds.min.x, volumeBounds.min.y, volumeBounds.min.z, 0, // min (vec3 + padding)
    volumeBounds.max.x, volumeBounds.max.y, volumeBounds.max.z, 0, // max (vec3 + padding)
    cfg.resolution, mesh.triangleCount, SIGN_MODE_ID[signMode], SURFACE_EPS_VOXELS * voxelSize, // resolution, triangleCount, signMode, surfaceEps
    packed ? 1 : 0, gpuOptions.windingBeta ?? WINDING_BETA, gpuOptions.exactWinding ? 1 : 0, 0, // useBvh, windingBeta, exactWinding, pad
  ]);

  const uniformBuffer = createBuffer(
    device,
    uniformData,
    GPUBufferUsage.UNIFORM,
    'Distance Field Uniforms'
  );

  // Create compute pipeline
  const shaderModule = createShaderModule(device, distanceShaderSource(withNormals), 'Distance Field Shader');

  const pipeline = device.createComputePipeline({
    label: 'Distance Field Pipeline',
    layout: 'auto',
    compute: {
      module: shaderModule,
      entryPoint: 'main',
    },
  });

  // Create bind group
  const bindGroup = device.createBindGroup({
    label: 'Distance Field Bind Group',
    layout: pipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: uniformBuffer } },
      { binding: 1, resource: { buffer: vertexBuffer } },
      { binding: 2, resource: { buffer: indexBuffer } },
      { binding: 3, resource: texture.createView() },
      { binding: 4, resource: { buffer: normalBuffer } },
      { binding: 5, resource: { buffer: bvhNodeBuffer } },
      { binding: 6, resource: { buffer: bvhWindingBuffer } },
      { binding: 7, resource: { buffer: bvhOrderBuffer } },
    ],
  });

  // Dispatch compute shader
  const commandEncoder = device.createCommandEncoder();
  const passEncoder = commandEncoder.beginComputePass();
  passEncoder.setPipeline(pipeline);
  passEncoder.setBindGroup(0, bindGroup);

  // Dispatch workgroups (must match @workgroup_size in mesh-distance.wgsl)
  const workgroupSize = DISTANCE_WORKGROUP_SIZE;
  const workgroupCount = Math.ceil(cfg.resolution / workgroupSize);
  passEncoder.dispatchWorkgroups(workgroupCount, workgroupCount, workgroupCount);

  passEncoder.end();
  queue.submit([commandEncoder.finish()]);

  // Wait for GPU to finish
  await queue.onSubmittedWorkDone();

  // Clean up temporary buffers
  vertexBuffer.destroy();
  indexBuffer.destroy();
  normalBuffer.destroy();
  uniformBuffer.destroy();
  bvhNodeBuffer.destroy();
  bvhWindingBuffer.destroy();
  bvhOrderBuffer.destroy();

  return {
    texture,
    withNormals,
    resolution: cfg.resolution,
    bounds: volumeBounds,
    voxelSize,
    signMode,
    accel,
  };
}

/** Read every texel of the field's texture (channels per texel: 1 for r32float, 4 for rgba32float). */
async function readTexels(ctx: GPUComputeContext, df: DistanceField): Promise<{ texels: Float32Array; channels: number }> {
  const { device, queue } = ctx;
  const res = df.resolution;
  const channels = df.withNormals ? 4 : 1;
  // copyTextureToBuffer requires bytesPerRow to be a multiple of 256.
  const rowBytes = res * 4 * channels;
  const paddedRowBytes = Math.ceil(rowBytes / 256) * 256;
  const paddedRowFloats = paddedRowBytes / 4;
  const rowFloats = res * channels;

  const stagingBuffer = device.createBuffer({
    size: paddedRowBytes * res * res,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  const commandEncoder = device.createCommandEncoder();
  commandEncoder.copyTextureToBuffer(
    { texture: df.texture },
    { buffer: stagingBuffer, bytesPerRow: paddedRowBytes, rowsPerImage: res },
    [res, res, res]
  );
  queue.submit([commandEncoder.finish()]);

  // Map, read and strip row padding (x fastest, then y, then z)
  await stagingBuffer.mapAsync(GPUMapMode.READ);
  const padded = new Float32Array(stagingBuffer.getMappedRange());
  const texels = new Float32Array(res * res * res * channels);
  for (let row = 0; row < res * res; row++) {
    texels.set(padded.subarray(row * paddedRowFloats, row * paddedRowFloats + rowFloats), row * rowFloats);
  }
  stagingBuffer.unmap();
  stagingBuffer.destroy();
  return { texels, channels };
}

/**
 * Read back the signed distances from GPU to CPU (for debugging/testing),
 * layout (z*res + y)*res + x, for either texture layout.
 */
export async function readDistanceFieldData(
  ctx: GPUComputeContext,
  df: DistanceField
): Promise<Float32Array> {
  const { texels, channels } = await readTexels(ctx, df);
  if (channels === 1) return texels;
  const data = new Float32Array(texels.length / 4);
  for (let i = 0; i < data.length; i++) data[i] = texels[i * 4 + 3];
  return data;
}

/**
 * Read back the per-voxel normals of a `withNormals` field: 3 floats per
 * voxel, same order as readDistanceFieldData (matches CpuDistanceField.normals).
 */
export async function readDistanceFieldNormals(
  ctx: GPUComputeContext,
  df: DistanceField
): Promise<Float32Array> {
  if (!df.withNormals) throw new Error('readDistanceFieldNormals: field was computed without normals');
  const { texels } = await readTexels(ctx, df);
  const out = new Float32Array((texels.length / 4) * 3);
  for (let i = 0; i < texels.length / 4; i++) {
    out[i * 3] = texels[i * 4];
    out[i * 3 + 1] = texels[i * 4 + 1];
    out[i * 3 + 2] = texels[i * 4 + 2];
  }
  return out;
}
