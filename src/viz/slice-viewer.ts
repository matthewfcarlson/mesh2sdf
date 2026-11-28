/**
 * Axis-aligned slice viewer for a 3D signed distance texture.
 */

import { GPUContext, createShaderModule } from '../webgpu/context';
import type { DistanceField } from '../sdf/distance-field';
import sliceShader from '../shaders/slice-view.wgsl?raw';

export type SliceAxis = 0 | 1 | 2;

export class SliceViewer {
  private readonly pipeline: GPURenderPipeline;
  private readonly uniformBuffer: GPUBuffer;
  private bindGroup: GPUBindGroup | null = null;
  private field: DistanceField | null = null;

  constructor(private readonly ctx: GPUContext) {
    const { device, format } = ctx;
    const module = createShaderModule(device, sliceShader, 'Slice View Shader');
    const bindGroupLayout = device.createBindGroupLayout({
      label: 'Slice View Layout',
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.FRAGMENT,
          buffer: { type: 'uniform' },
        },
        {
          binding: 1,
          visibility: GPUShaderStage.FRAGMENT,
          texture: { sampleType: 'unfilterable-float', viewDimension: '3d' },
        },
      ],
    });
    this.pipeline = device.createRenderPipeline({
      label: 'Slice View Pipeline',
      layout: device.createPipelineLayout({ bindGroupLayouts: [bindGroupLayout] }),
      vertex: { module, entryPoint: 'vs' },
      fragment: { module, entryPoint: 'fs', targets: [{ format }] },
      primitive: { topology: 'triangle-list' },
    });
    this.uniformBuffer = device.createBuffer({
      label: 'Slice View Params',
      size: 32,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.bindGroupLayout = bindGroupLayout;
  }

  private readonly bindGroupLayout: GPUBindGroupLayout;

  /** Set the field to display (or null to detach). Does not take texture ownership. */
  setField(field: DistanceField | null): void {
    this.field = field;
    this.bindGroup = field
      ? this.ctx.device.createBindGroup({
          label: 'Slice View Bind Group',
          layout: this.bindGroupLayout,
          entries: [
            { binding: 0, resource: { buffer: this.uniformBuffer } },
            { binding: 1, resource: field.texture.createView({ dimension: '3d' }) },
          ],
        })
      : null;
  }

  render(axis: SliceAxis, slice: number): void {
    const { device, queue, context } = this.ctx;
    const field = this.field;
    if (!field || !this.bindGroup) return;

    const res = field.resolution;
    const idx = Math.min(Math.max(Math.round(slice), 0), res - 1);
    const params = new ArrayBuffer(32);
    const u32 = new Uint32Array(params);
    const f32 = new Float32Array(params);
    u32[0] = axis;
    u32[1] = idx;
    u32[2] = res;
    f32[4] = field.voxelSize * res * 0.25; // color range
    f32[5] = field.voxelSize * 0.5; // zero line half-width
    queue.writeBuffer(this.uniformBuffer, 0, params);

    const encoder = device.createCommandEncoder();
    const pass = encoder.beginRenderPass({
      colorAttachments: [
        {
          view: context.getCurrentTexture().createView(),
          loadOp: 'clear',
          storeOp: 'store',
          clearValue: { r: 0.07, g: 0.07, b: 0.07, a: 1 },
        },
      ],
    });
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, this.bindGroup);
    pass.draw(3);
    pass.end();
    queue.submit([encoder.finish()]);
  }

  destroy(): void {
    this.uniformBuffer.destroy();
  }
}
