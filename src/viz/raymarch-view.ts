/**
 * 3D sphere-traced view of an RPN SDF program (raymarch.wgsl): orbit
 * camera, soft shading / AO / ground shadow, per-primitive colours, a
 * highlighted-primitive mode, optional edge outlines and an optional
 * reference-field "ghost" surface for comparing fit vs reference.
 *
 *   const view = new RaymarchView(device, canvas);
 *   view.setProgram(result.encoded, field.bounds);
 *   view.setReference(field);            // optional ghost (r32float / rgba32float 3D texture)
 *   const detach = attachOrbitControls(canvas, view);
 *   view.render();
 */

import type { BoundingBox } from '../mesh/types';
import type { EncodedRPN } from '../rpn/encode';
import { packProgram, referenceChannel } from '../rpn/gpu';
import { INSTRUCTION_FLOATS } from '../rpn/opcodes';
import type { V3 } from '../rpn/math';
import raymarchShader from '../shaders/raymarch.wgsl?raw';
import {
  DEFAULT_CAMERA, PRIMITIVE_PALETTE, cameraBasis, clampElevation, countProgramPrimitives, estimateSurfaceBounds,
  evaluateWithOwner, frameBounds, rayDirection, traceRay, type OrbitCamera,
} from './raymarch-cpu';

export type RGB = [number, number, number];

export interface RaymarchStyle {
  /** Preset background / ground; default 'dark' */
  theme?: 'dark' | 'light';
  /** Background gradient (sRGB 0..1); overrides the theme */
  background?: { top: RGB; bottom: RGB };
  /** Colour each primitive from `palette` (default true); else `baseColor` */
  colorByPrimitive?: boolean;
  baseColor?: RGB;
  palette?: readonly RGB[];
  /** Shadow-catcher ground under the shape (default true) */
  ground?: boolean;
  /** Soft shadows on the shape and ground (default true) */
  shadows?: boolean;
  ambientOcclusion?: boolean;
  /** Ink outlines at primitive boundaries, silhouettes and creases (default false) */
  edges?: boolean;
  /** With a highlight: overlay the full highlighted primitive x-ray style (default true) */
  xray?: boolean;
  /** 0..1 desaturation / fade of non-highlighted primitives (default 0.8) */
  dimAmount?: number;
  /** Show the reference ghost when a reference is set (default true) */
  ghost?: boolean;
  ghostColor?: RGB;
  /** Ghost opacity 0..1 (default 0.35 dark theme, 0.7 light) */
  ghostOpacity?: number;
  /** Sphere-tracing step budget (default 160) */
  maxSteps?: number;
  /** Light direction relative to the camera: degrees (default azimuth +40 from camera, elevation 55) */
  lightAzimuthOffset?: number;
  lightElevation?: number;
}

/** Reference distance field for the ghost surface (e.g. a DistanceField). */
export interface ReferenceVolume {
  texture: GPUTexture;
  resolution: number;
  bounds: BoundingBox;
}

const THEMES = {
  dark: { top: [0.16, 0.18, 0.22] as RGB, bottom: [0.05, 0.055, 0.07] as RGB, ghost: [0.85, 0.9, 1.0] as RGB, ghostOpacity: 0.35, base: [0.75, 0.75, 0.78] as RGB },
  light: { top: [0.97, 0.97, 0.98] as RGB, bottom: [0.80, 0.82, 0.86] as RGB, ghost: [0.12, 0.2, 0.4] as RGB, ghostOpacity: 0.7, base: [0.6, 0.6, 0.65] as RGB },
};

const DEFAULT_STYLE: Required<Omit<RaymarchStyle, 'background' | 'baseColor' | 'ghostColor' | 'ghostOpacity' | 'palette'>> = {
  theme: 'dark',
  colorByPrimitive: true,
  ground: true,
  shadows: true,
  ambientOcclusion: true,
  edges: false,
  xray: true,
  dimAmount: 0.8,
  ghost: true,
  maxSteps: 160,
  lightAzimuthOffset: 40,
  lightElevation: 55,
};

export const RAYMARCH_UNIFORM_BYTES = 480;
const PALETTE_SLOTS = 16;
const FLAG = { ground: 1, shadows: 2, ao: 4, edges: 8, ghost: 16, palette: 32, xray: 64, valid: 128 };

const srgbToLinear = (c: number) => Math.pow(Math.max(0, Math.min(1, c)), 2.2);
const lin = (c: readonly number[]): RGB => [srgbToLinear(c[0]), srgbToLinear(c[1]), srgbToLinear(c[2])];

/** Everything the shader needs for one frame (pure input to packRaymarchUniforms). */
export interface RaymarchFrameState {
  eye: V3; right: V3; up: V3; forward: V3; fovScale: number;
  aspect: number;
  width: number; height: number;
  instructionCount: number;
  highlight: number;
  boxMin: V3; boxMax: V3;
  groundY: number;
  sceneRadius: number;
  bgTop: RGB; bgBottom: RGB;
  lightDir: V3;
  flags: number;
  refMin: V3; refVoxel: number; refRes: number; refChannel: number;
  growPrimitive: number; growAmount: number;
  ghostColor: RGB; ghostOpacity: number;
  baseColor: RGB; dimAmount: number;
  maxSteps: number;
  /** Linear RGB */
  palette: readonly RGB[];
}

/** Pack the Uniforms struct of raymarch.wgsl (RAYMARCH_UNIFORM_BYTES bytes). Colours are linear. */
export function packRaymarchUniforms(s: RaymarchFrameState): ArrayBuffer {
  const buf = new ArrayBuffer(RAYMARCH_UNIFORM_BYTES);
  const f = new Float32Array(buf), u = new Uint32Array(buf), i = new Int32Array(buf);
  const v3 = (o: number, v: readonly number[]) => { f[o] = v[0]; f[o + 1] = v[1]; f[o + 2] = v[2]; };
  v3(0, s.eye); f[3] = s.fovScale;
  v3(4, s.right); f[7] = s.aspect;
  v3(8, s.up); u[11] = s.instructionCount;
  v3(12, s.forward); i[15] = s.highlight;
  v3(16, s.boxMin); f[19] = s.groundY;
  v3(20, s.boxMax); f[23] = s.sceneRadius;
  v3(24, s.bgTop); f[27] = 1;
  v3(28, s.bgBottom); f[31] = 1;
  v3(32, s.lightDir); u[35] = s.flags;
  v3(36, s.refMin); f[39] = s.refVoxel;
  u[40] = s.refRes; u[41] = s.refChannel; i[42] = s.growPrimitive; f[43] = s.growAmount;
  v3(44, s.ghostColor); f[47] = s.ghostOpacity;
  v3(48, s.baseColor); f[51] = s.dimAmount;
  f[52] = s.width; f[53] = s.height; u[54] = s.maxSteps;
  const n = Math.min(PALETTE_SLOTS, s.palette.length);
  u[55] = n;
  for (let k = 0; k < n; k++) { v3(56 + 4 * k, s.palette[k]); f[59 + 4 * k] = 1; }
  return buf;
}

export class RaymarchView {
  readonly context: GPUCanvasContext;
  readonly format: GPUTextureFormat;
  private readonly pipeline: GPURenderPipeline;
  private readonly layout: GPUBindGroupLayout;
  private readonly uniformBuffer: GPUBuffer;
  private programBuffer: GPUBuffer;
  private readonly dummyRef: GPUTexture;
  private bindGroup: GPUBindGroup | null = null;

  private program: Float32Array | null = null;
  private instructionCount = 0;
  private valid = false;
  private bounds: BoundingBox | null = null;
  private target: V3 = [0, 0, 0];
  private radius = 1;
  private groundY = 0;
  private primitiveCount = 0;
  private camera: OrbitCamera = { ...DEFAULT_CAMERA };
  private highlight: number | null = null;
  private grow: { primitive: number; amount: number } | null = null;
  private style: RaymarchStyle = {};
  private reference: ReferenceVolume | null = null;
  private destroyed = false;

  constructor(readonly device: GPUDevice, readonly canvas: HTMLCanvasElement) {
    const ctx = canvas.getContext('webgpu');
    if (!ctx) throw new Error('RaymarchView: failed to get a WebGPU canvas context');
    this.context = ctx;
    this.format = navigator.gpu.getPreferredCanvasFormat();
    ctx.configure({ device, format: this.format, alphaMode: 'opaque' });

    const module = device.createShaderModule({ label: 'raymarch', code: raymarchShader });
    this.layout = device.createBindGroupLayout({
      label: 'raymarch',
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'unfilterable-float', viewDimension: '3d' } },
      ],
    });
    this.pipeline = device.createRenderPipeline({
      label: 'raymarch',
      layout: device.createPipelineLayout({ bindGroupLayouts: [this.layout] }),
      vertex: { module, entryPoint: 'vs' },
      fragment: { module, entryPoint: 'fs', targets: [{ format: this.format }] },
      primitive: { topology: 'triangle-list' },
    });
    this.uniformBuffer = device.createBuffer({
      label: 'raymarch-uniforms', size: RAYMARCH_UNIFORM_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.programBuffer = this.makeProgramBuffer(INSTRUCTION_FLOATS * 4 * 8);
    this.dummyRef = device.createTexture({
      size: [1, 1, 1], dimension: '3d', format: 'r32float', usage: GPUTextureUsage.TEXTURE_BINDING,
    });
    this.rebind();
  }

  private makeProgramBuffer(size: number): GPUBuffer {
    return this.device.createBuffer({
      label: 'raymarch-program', size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
  }

  private rebind(): void {
    this.bindGroup = this.device.createBindGroup({
      label: 'raymarch',
      layout: this.layout,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuffer } },
        { binding: 1, resource: { buffer: this.programBuffer } },
        { binding: 2, resource: (this.reference?.texture ?? this.dummyRef).createView({ dimension: '3d' }) },
      ],
    });
  }

  /**
   * Set the program and the volume it lives in (the fitting volume, e.g.
   * DistanceField.bounds). Rays are clipped to `bounds`; the camera target,
   * scene radius and ground height are auto-framed from the region where the
   * program is negative (falling back to `bounds`). Pass null to clear.
   * Keeps the current camera angles unless `reframe` is false (then the
   * framing is kept too, which avoids jumps while stepping through prefixes).
   */
  setProgram(program: EncodedRPN | Float32Array | null, bounds?: BoundingBox, options: { reframe?: boolean } = {}): void {
    if (!program) {
      this.program = null; this.valid = false; this.instructionCount = 0; this.primitiveCount = 0;
      return;
    }
    const packed = packProgram(program);
    this.program = packed;
    this.instructionCount = packed.length / INSTRUCTION_FLOATS;
    this.primitiveCount = countProgramPrimitives(packed);
    if (bounds) this.bounds = bounds;
    const b = this.bounds;
    if (!b) throw new Error('RaymarchView.setProgram: bounds required for the first program');
    const centre: V3 = [(b.min.x + b.max.x) / 2, (b.min.y + b.max.y) / 2, (b.min.z + b.max.z) / 2];
    this.valid = Number.isFinite(evaluateWithOwner(packed, centre).d);
    if (options.reframe !== false) {
      const tight = this.valid ? estimateSurfaceBounds(packed, b) : null;
      const fr = frameBounds(tight ?? b);
      this.target = fr.target;
      this.radius = fr.radius;
      this.groundY = (tight ?? b).min.y;
    }
    if (packed.byteLength > this.programBuffer.size) {
      this.programBuffer.destroy();
      this.programBuffer = this.makeProgramBuffer(Math.max(packed.byteLength, this.programBuffer.size * 2));
      this.rebind();
    }
    this.device.queue.writeBuffer(this.programBuffer, 0, packed as Float32Array<ArrayBuffer>);
  }

  /** Reference distance field drawn as a translucent ghost (not owned). Null to remove. */
  setReference(ref: ReferenceVolume | null): void {
    if (ref) referenceChannel(ref.texture.format); // throws on unsupported formats
    this.reference = ref;
    this.rebind();
  }

  /** Update any of azimuth / elevation (degrees), distance (scene radii), fov, target. */
  setCamera(cam: Partial<OrbitCamera>): void {
    this.camera = { ...this.camera, ...cam };
    this.camera.elevation = clampElevation(this.camera.elevation);
    this.camera.distance = Math.max(0.2, this.camera.distance);
  }

  getCamera(): OrbitCamera {
    return { ...this.camera };
  }

  /** Auto-framed look-at point and scene radius (world units). */
  getFraming(): { target: V3; radius: number; groundY: number } {
    return { target: [...this.target] as V3, radius: this.radius, groundY: this.groundY };
  }

  getPrimitiveCount(): number {
    return this.primitiveCount;
  }

  /** Primitive ordinal (program order) to emphasize, or null. */
  setHighlight(index: number | null): void {
    this.highlight = index == null || index < 0 ? null : index;
  }

  /**
   * Grow-in effect for build-up animations: primitive `index` is drawn
   * scaled by `amount` about its local origin (its centre for fitted
   * primitives), so 0 hides it and 1 shows it fully; unions grow in,
   * subtractions cut in. Null clears.
   */
  setGrow(index: number | null, amount = 1): void {
    this.grow = index == null ? null : { primitive: index, amount: Math.max(0, Math.min(1, amount)) };
  }

  setStyle(style: Partial<RaymarchStyle>): void {
    this.style = { ...this.style, ...style };
  }

  getStyle(): RaymarchStyle {
    return { ...this.style };
  }

  /**
   * Match the canvas backing size to its CSS size (times devicePixelRatio,
   * capped at maxPixelRatio), or set an explicit pixel size.
   */
  resize(width?: number, height?: number, maxPixelRatio = 2): void {
    const dpr = Math.min(maxPixelRatio, (typeof window !== 'undefined' && window.devicePixelRatio) || 1);
    const w = Math.max(1, Math.round(width ?? this.canvas.clientWidth * dpr));
    const h = Math.max(1, Math.round(height ?? this.canvas.clientHeight * dpr));
    if (this.canvas.width !== w) this.canvas.width = w;
    if (this.canvas.height !== h) this.canvas.height = h;
  }

  private frameState(): RaymarchFrameState {
    const st = { ...DEFAULT_STYLE, ...this.style };
    const theme = THEMES[st.theme];
    const bg = st.background ?? theme;
    const cam = { ...DEFAULT_CAMERA, ...this.camera };
    const target = cam.target ?? this.target;
    const basis = cameraBasis(cam, target, this.radius);
    const w = this.canvas.width, h = this.canvas.height;
    const b = this.bounds ?? { min: { x: -1, y: -1, z: -1 }, max: { x: 1, y: 1, z: 1 } };
    const pad = (b.max.x - b.min.x) * 1e-3;
    const ref = this.reference;
    const la = (cam.azimuth + st.lightAzimuthOffset) * (Math.PI / 180);
    const le = st.lightElevation * (Math.PI / 180);
    let flags = 0;
    if (st.ground) flags |= FLAG.ground;
    if (st.shadows) flags |= FLAG.shadows;
    if (st.ambientOcclusion) flags |= FLAG.ao;
    if (st.edges) flags |= FLAG.edges;
    if (st.ghost && ref) flags |= FLAG.ghost;
    if (st.colorByPrimitive) flags |= FLAG.palette;
    if (st.xray) flags |= FLAG.xray;
    if (this.valid && this.program) flags |= FLAG.valid;
    return {
      ...basis,
      aspect: w / h, width: w, height: h,
      instructionCount: this.program ? this.instructionCount : 0,
      highlight: this.highlight ?? -1,
      boxMin: [b.min.x - pad, b.min.y - pad, b.min.z - pad],
      boxMax: [b.max.x + pad, b.max.y + pad, b.max.z + pad],
      groundY: this.groundY,
      sceneRadius: this.radius,
      bgTop: lin(bg.top), bgBottom: lin(bg.bottom),
      lightDir: [Math.sin(la) * Math.cos(le), Math.sin(le), Math.cos(la) * Math.cos(le)],
      flags,
      refMin: ref ? [ref.bounds.min.x, ref.bounds.min.y, ref.bounds.min.z] : [0, 0, 0],
      refVoxel: ref ? (ref.bounds.max.x - ref.bounds.min.x) / ref.resolution : 1,
      refRes: ref ? ref.resolution : 1,
      refChannel: ref ? referenceChannel(ref.texture.format) : 0,
      growPrimitive: this.grow ? this.grow.primitive : -1,
      growAmount: this.grow ? this.grow.amount : 1,
      ghostColor: lin(st.ghostColor ?? theme.ghost),
      ghostOpacity: st.ghostOpacity ?? theme.ghostOpacity,
      baseColor: lin(st.baseColor ?? theme.base),
      dimAmount: st.dimAmount,
      maxSteps: st.maxSteps,
      palette: (st.palette ?? PRIMITIVE_PALETTE).slice(0, PALETTE_SLOTS).map(lin),
    };
  }

  /** Draw one frame into the canvas (call again after any change). */
  render(): void {
    if (this.destroyed || !this.bindGroup) return;
    const { device } = this;
    device.queue.writeBuffer(this.uniformBuffer, 0, packRaymarchUniforms(this.frameState()));
    const enc = device.createCommandEncoder({ label: 'raymarch' });
    const pass = enc.beginRenderPass({
      colorAttachments: [{
        view: this.context.getCurrentTexture().createView(),
        loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 },
      }],
    });
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, this.bindGroup);
    pass.draw(3);
    pass.end();
    device.queue.submit([enc.finish()]);
  }

  /**
   * Primitive under a canvas position (CSS pixels relative to the canvas),
   * or null. CPU sphere trace using the same camera and owner rules.
   */
  pick(x: number, y: number): number | null {
    if (!this.program || !this.valid || !this.bounds) return null;
    const rect = this.canvas.getBoundingClientRect();
    const w = rect.width || this.canvas.width, h = rect.height || this.canvas.height;
    const cam = { ...DEFAULT_CAMERA, ...this.camera };
    const basis = cameraBasis(cam, cam.target ?? this.target, this.radius);
    const rd = rayDirection(basis, this.canvas.width / this.canvas.height, (x / w) * 2 - 1, 1 - (y / h) * 2);
    const hit = traceRay(this.program, this.bounds, basis.eye, rd);
    return hit ? hit.owner : null;
  }

  destroy(): void {
    if (this.destroyed) return;
    this.destroyed = true;
    this.uniformBuffer.destroy();
    this.programBuffer.destroy();
    this.dummyRef.destroy();
    this.context.unconfigure();
  }
}

export interface OrbitControlsOptions {
  /** Degrees per CSS pixel of drag (default 0.4) */
  rotateSpeed?: number;
  /** Zoom factor exponent per wheel delta unit (default 0.0015) */
  zoomSpeed?: number;
  minDistance?: number;
  maxDistance?: number;
  /** Called after every camera change (default: view.render() on the next animation frame) */
  onChange?: (camera: OrbitCamera) => void;
}

/**
 * Pointer-drag orbit, wheel zoom and two-finger pinch zoom for a RaymarchView.
 * Returns a function that removes the listeners.
 */
export function attachOrbitControls(canvas: HTMLCanvasElement, view: RaymarchView, opts: OrbitControlsOptions = {}): () => void {
  const rot = opts.rotateSpeed ?? 0.4, zoom = opts.zoomSpeed ?? 0.0015;
  const minD = opts.minDistance ?? 0.6, maxD = opts.maxDistance ?? 20;
  const pointers = new Map<number, { x: number; y: number }>();
  let pinchStart = 0, pinchDistance = 0;
  let raf = 0;
  const changed = () => {
    if (opts.onChange) { opts.onChange(view.getCamera()); return; }
    if (raf) return;
    raf = requestAnimationFrame(() => { raf = 0; view.render(); });
  };
  const setDistance = (d: number) => { view.setCamera({ distance: Math.max(minD, Math.min(maxD, d)) }); changed(); };
  const spread = () => {
    const [a, b] = [...pointers.values()];
    return Math.hypot(a.x - b.x, a.y - b.y);
  };

  const onDown = (e: PointerEvent) => {
    canvas.setPointerCapture?.(e.pointerId);
    pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    if (pointers.size === 2) { pinchStart = spread(); pinchDistance = view.getCamera().distance; }
  };
  const onMove = (e: PointerEvent) => {
    const prev = pointers.get(e.pointerId);
    if (!prev) return;
    const cur = { x: e.clientX, y: e.clientY };
    pointers.set(e.pointerId, cur);
    if (pointers.size === 1) {
      const c = view.getCamera();
      view.setCamera({ azimuth: c.azimuth - (cur.x - prev.x) * rot, elevation: c.elevation + (cur.y - prev.y) * rot });
      changed();
    } else if (pointers.size === 2 && pinchStart > 0) {
      const s = spread();
      if (s > 0) setDistance(pinchDistance * (pinchStart / s));
    }
  };
  const onUp = (e: PointerEvent) => {
    pointers.delete(e.pointerId);
    if (pointers.size < 2) pinchStart = 0;
  };
  const onWheel = (e: WheelEvent) => {
    e.preventDefault();
    const unit = e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? 400 : 1;
    setDistance(view.getCamera().distance * Math.exp(e.deltaY * unit * zoom));
  };
  const prevTouch = canvas.style.touchAction;
  canvas.style.touchAction = 'none';
  canvas.addEventListener('pointerdown', onDown);
  canvas.addEventListener('pointermove', onMove);
  canvas.addEventListener('pointerup', onUp);
  canvas.addEventListener('pointercancel', onUp);
  canvas.addEventListener('wheel', onWheel, { passive: false });
  return () => {
    if (raf) cancelAnimationFrame(raf);
    canvas.style.touchAction = prevTouch;
    canvas.removeEventListener('pointerdown', onDown);
    canvas.removeEventListener('pointermove', onMove);
    canvas.removeEventListener('pointerup', onUp);
    canvas.removeEventListener('pointercancel', onUp);
    canvas.removeEventListener('wheel', onWheel);
  };
}

/**
 * Evaluate raymarch.wgsl's sdf() at points on the GPU (testing / parity).
 * Returns 4 floats per point: distance, owner (-1 invalid), highlight distance, 0.
 */
export async function probeRaymarchSdf(
  device: GPUDevice,
  program: EncodedRPN | Float32Array,
  points: Float32Array,
  options: { highlight?: number; growPrimitive?: number; growAmount?: number } = {}
): Promise<Float32Array> {
  const packed = packProgram(program);
  const n = Math.floor(points.length / 3);
  const module = device.createShaderModule({ label: 'raymarch-probe', code: raymarchShader });
  const pipeline = device.createComputePipeline({ label: 'raymarch-probe', layout: 'auto', compute: { module, entryPoint: 'probe' } });
  const uni = new ArrayBuffer(RAYMARCH_UNIFORM_BYTES);
  const u = new Uint32Array(uni), i = new Int32Array(uni), f = new Float32Array(uni);
  u[11] = packed.length / INSTRUCTION_FLOATS;
  i[15] = options.highlight ?? -1;
  i[42] = options.growPrimitive ?? -1;
  f[43] = options.growAmount ?? 1;
  const mk = (data: ArrayBuffer | Float32Array, usage: GPUBufferUsageFlags) => {
    const b = device.createBuffer({ size: Math.max(16, data.byteLength), usage, mappedAtCreation: true });
    new Uint8Array(b.getMappedRange()).set(new Uint8Array(data instanceof Float32Array ? data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength) : data));
    b.unmap();
    return b;
  };
  const pts = new Float32Array(Math.max(1, n) * 4);
  for (let k = 0; k < n; k++) pts.set(points.subarray(3 * k, 3 * k + 3), 4 * k);
  const ub = mk(uni, GPUBufferUsage.UNIFORM);
  const pb = mk(packed, GPUBufferUsage.STORAGE);
  const ib = mk(pts.subarray(0, n * 4), GPUBufferUsage.STORAGE);
  const ob = device.createBuffer({ size: Math.max(16, n * 16), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const rb = device.createBuffer({ size: Math.max(16, n * 16), usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const bg = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: ub } },
      { binding: 1, resource: { buffer: pb } },
      { binding: 3, resource: { buffer: ib } },
      { binding: 4, resource: { buffer: ob } },
    ],
  });
  const enc = device.createCommandEncoder();
  const pass = enc.beginComputePass();
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, bg);
  pass.dispatchWorkgroups(Math.ceil(n / 64));
  pass.end();
  enc.copyBufferToBuffer(ob, 0, rb, 0, Math.max(16, n * 16));
  device.queue.submit([enc.finish()]);
  await rb.mapAsync(GPUMapMode.READ);
  const out = new Float32Array(rb.getMappedRange().slice(0, n * 16));
  rb.unmap();
  for (const b of [ub, pb, ib, ob, rb]) b.destroy();
  return out;
}
