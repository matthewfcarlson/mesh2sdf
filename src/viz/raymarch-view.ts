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
import gridShader from '../shaders/raymarch-grid.wgsl?raw';
import {
  FLAT_FLOATS, cullMargin, extractPrimitives, flattenProgram, gridLayout, leafOrdinals, programLength, type FlatProgram, type GridLayout,
} from './raymarch-cull';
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
  /** Spatial culling grid (raymarch-cull.ts); default true. Off = interpret the whole program everywhere. */
  culling?: boolean;
  /** Culling grid cells per axis (default 32; lowered automatically for huge programs) */
  gridResolution?: number;
  /**
   * Interpret the flattened program (transforms folded into the leaves; default true).
   * False with culling off reproduces the plain raw-program interpreter (benchmarks / parity).
   * The culling grid needs the flat program, so culling implies it.
   */
  flatProgram?: boolean;
  /**
   * Distance-only queries in far grid cells return the cell's lower bound (default true; culling only).
   * Off, culled frames are bit-identical to the flat interpreter (the bound changes sphere-tracing step sizes).
   */
  farCells?: boolean;
  /**
   * Debug output instead of shading (tests / benchmarks): r = 1 on a hit, g / b = owner
   * ordinal low / high byte (0xffff = none), straight from the main march.
   */
  debugHits?: boolean;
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
  culling: true,
  gridResolution: 32,
  flatProgram: true,
  farCells: true,
  debugHits: false,
};

export const RAYMARCH_UNIFORM_BYTES = 528;
const PALETTE_SLOTS = 16;
const FLAG = { ground: 1, shadows: 2, ao: 4, edges: 8, ghost: 16, palette: 32, xray: 64, valid: 128, debugHits: 256 };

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
  /** Last highlighted / grown ordinal (ranges highlight..hlLast, growPrimitive..growLast); default = first */
  hlLast?: number;
  growLast?: number;
  /** Culling grid (gridRes 0 = off) */
  gridMin?: V3; gridCell?: number; gridRes?: number; gridWords?: number;
  /** Distance-only queries return the cell's lower bound when it is >= farThreshold */
  farThreshold?: number;
  /** Highlight program location in the program buffer (instructions) */
  hlOffset?: number; hlCount?: number;
  /** Flat program instructions (0 = interpret the raw program) */
  flatCount?: number;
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
  v3(120, s.gridMin ?? [0, 0, 0]); f[123] = s.gridCell ?? 1;
  u[124] = s.gridRes ?? 0; u[125] = s.gridWords ?? 0; f[126] = s.farThreshold ?? 3e38; i[127] = s.hlLast ?? s.highlight;
  i[128] = s.growLast ?? s.growPrimitive; u[129] = s.hlOffset ?? 0; u[130] = s.hlCount ?? 0; u[131] = s.flatCount ?? 0;
  return buf;
}

export const GRID_PARAM_BYTES = 48;

/** Pack raymarch-grid.wgsl's GridParams. */
export function packGridParams(layout: GridLayout, length: number, words: number, grow: { first: number; last: number; amount: number } | null): ArrayBuffer {
  const buf = new ArrayBuffer(GRID_PARAM_BYTES);
  const f = new Float32Array(buf), u = new Uint32Array(buf), i = new Int32Array(buf);
  f[0] = layout.min[0]; f[1] = layout.min[1]; f[2] = layout.min[2]; f[3] = layout.cell;
  u[4] = layout.res; u[5] = words; u[6] = length;
  i[7] = grow ? grow.first : -1; i[8] = grow ? grow.last : -2; f[9] = grow ? grow.amount : 1;
  f[10] = cullMargin(layout);
  return buf;
}

/** Largest grid resolution <= wanted whose masks fit in maxBytes. */
export function fitGridResolution(wanted: number, words: number, maxBytes: number): number {
  let r = Math.max(1, Math.floor(wanted));
  while (r > 4 && r ** 3 * words * 4 > maxBytes) r--;
  return r;
}

/**
 * GPU-side program state shared by RaymarchView and probeRaymarchSdf: the
 * program buffer (main program, then the highlight program), per-instruction
 * primitive ordinals, and the culling grid (cells + masks) with its builder.
 */
class ProgramResources {
  programBuffer: GPUBuffer;
  ordBuffer: GPUBuffer;
  cellBuffer: GPUBuffer;
  maskBuffer: GPUBuffer;
  flatBuffer: GPUBuffer;
  private readonly paramBuffer: GPUBuffer;
  private readonly gridPipeline: GPUComputePipeline;
  private gridBindGroup: GPUBindGroup | null = null;
  /** Bumped whenever a buffer is reallocated (bind groups must be rebuilt) */
  generation = 0;

  main: Float32Array = new Float32Array(INSTRUCTION_FLOATS);
  length = 0;
  ords: Uint32Array = new Uint32Array(1);
  hlOffset = 0;
  hlCount = 0;
  layout: GridLayout | null = null;
  /** Flattened program (null: unsupported opcodes / malformed; no culling) */
  flat: FlatProgram | null = null;
  words = 1;

  constructor(readonly device: GPUDevice) {
    const mk = (label: string, size: number) => device.createBuffer({ label, size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    this.programBuffer = mk('raymarch-program', INSTRUCTION_FLOATS * 4 * 8);
    this.ordBuffer = mk('raymarch-ordinals', 4 * 8);
    this.cellBuffer = mk('raymarch-cells', 16);
    this.maskBuffer = mk('raymarch-masks', 16);
    this.flatBuffer = mk('raymarch-flat', FLAT_FLOATS * 4 * 8);
    this.paramBuffer = device.createBuffer({ label: 'raymarch-grid-params', size: GRID_PARAM_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const module = device.createShaderModule({ label: 'raymarch-grid', code: gridShader });
    this.gridPipeline = device.createComputePipeline({ label: 'raymarch-grid', layout: 'auto', compute: { module, entryPoint: 'build' } });
  }

  /** Grow a buffer to at least `bytes` (contents are lost); true when reallocated. */
  private ensure(name: 'programBuffer' | 'ordBuffer' | 'cellBuffer' | 'maskBuffer' | 'flatBuffer', bytes: number): boolean {
    const b = this[name];
    if (bytes <= b.size) return false;
    const label = b.label;
    b.destroy();
    this[name] = this.device.createBuffer({ label, size: Math.max(bytes, b.size * 2), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    this.generation++;
    this.gridBindGroup = null;
    return true;
  }

  /** Upload the main program (clears the highlight program). */
  setProgram(packed: Float32Array): void {
    this.main = packed;
    this.length = programLength(packed);
    this.ords = leafOrdinals(packed, this.length);
    this.flat = this.length ? flattenProgram(packed) : null;
    this.words = Math.max(1, Math.ceil((this.flat?.count ?? 0) / 32));
    this.hlOffset = this.length;
    this.hlCount = 0;
    const bytes = Math.max(1, this.length) * INSTRUCTION_FLOATS * 4;
    this.ensure('programBuffer', bytes);
    this.ensure('ordBuffer', Math.max(1, this.length) * 4);
    if (this.length) {
      this.device.queue.writeBuffer(this.programBuffer, 0, packed.buffer, packed.byteOffset, bytes);
      this.device.queue.writeBuffer(this.ordBuffer, 0, this.ords as Uint32Array<ArrayBuffer>);
    }
    if (this.flat) {
      this.ensure('flatBuffer', this.flat.data.byteLength);
      this.device.queue.writeBuffer(this.flatBuffer, 0, this.flat.data as Float32Array<ArrayBuffer>);
    }
  }

  /** Highlight program for primitives first..last (null clears). */
  setHighlight(range: { first: number; last: number } | null): void {
    if (!range) { this.hlCount = 0; return; }
    const ex = extractPrimitives(this.main, range.first, range.last);
    this.hlOffset = this.length;
    this.hlCount = ex.ordinals.length;
    if (!this.hlCount) return;
    const grownP = this.ensure('programBuffer', (this.length + this.hlCount) * INSTRUCTION_FLOATS * 4);
    const grownO = this.ensure('ordBuffer', (this.length + this.hlCount) * 4);
    if ((grownP || grownO) && this.length) {
      // reallocation dropped the main program: upload it again (and rebuild the grid from it)
      this.device.queue.writeBuffer(this.programBuffer, 0, this.main.buffer, this.main.byteOffset, this.length * INSTRUCTION_FLOATS * 4);
      this.device.queue.writeBuffer(this.ordBuffer, 0, this.ords as Uint32Array<ArrayBuffer>);
    }
    this.device.queue.writeBuffer(this.programBuffer, this.length * INSTRUCTION_FLOATS * 4, ex.code as Float32Array<ArrayBuffer>);
    this.device.queue.writeBuffer(this.ordBuffer, this.length * 4, ex.ordinals as Uint32Array<ArrayBuffer>);
  }

  /** Lay out the grid (allocating cell / mask storage); returns false when culling is impossible. */
  setGrid(layout: GridLayout | null): boolean {
    this.layout = null;
    if (!layout || !this.flat) return false;
    const maxBytes = Math.min(this.device.limits.maxStorageBufferBindingSize, 96 * 1024 * 1024);
    const res = fitGridResolution(layout.res, this.words, maxBytes);
    const l = res === layout.res ? layout : { ...layout, cell: (layout.cell * layout.res) / res, res };
    this.ensure('cellBuffer', res ** 3 * 8);
    this.ensure('maskBuffer', res ** 3 * this.words * 4);
    this.layout = l;
    return true;
  }

  /** Encode the grid build (call after setGrid; grow as drawn this frame). */
  encodeBuild(enc: GPUCommandEncoder, grow: { first: number; last: number; amount: number } | null): void {
    const l = this.layout;
    if (!l) return;
    this.device.queue.writeBuffer(this.paramBuffer, 0, packGridParams(l, this.flat!.count, this.words, grow));
    this.gridBindGroup ??= this.device.createBindGroup({
      label: 'raymarch-grid',
      layout: this.gridPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.paramBuffer } },
        { binding: 1, resource: { buffer: this.flatBuffer } },
        { binding: 2, resource: { buffer: this.cellBuffer } },
        { binding: 3, resource: { buffer: this.maskBuffer } },
      ],
    });
    const pass = enc.beginComputePass({ label: 'raymarch-grid' });
    pass.setPipeline(this.gridPipeline);
    pass.setBindGroup(0, this.gridBindGroup);
    pass.dispatchWorkgroups(Math.ceil(l.res ** 3 / 64));
    pass.end();
  }

  /** Uniform fields describing this state. */
  uniformFields(farThreshold: number): Pick<RaymarchFrameState, 'instructionCount' | 'gridMin' | 'gridCell' | 'gridRes' | 'gridWords' | 'farThreshold' | 'hlOffset' | 'hlCount' | 'flatCount'> {
    const l = this.layout;
    return {
      instructionCount: this.length,
      gridMin: l ? l.min : [0, 0, 0], gridCell: l ? l.cell : 1, gridRes: l ? l.res : 0, gridWords: this.words,
      farThreshold, hlOffset: this.hlOffset, hlCount: this.hlCount, flatCount: this.flat?.count ?? 0,
    };
  }

  destroy(): void {
    for (const b of [this.programBuffer, this.ordBuffer, this.cellBuffer, this.maskBuffer, this.flatBuffer, this.paramBuffer]) b.destroy();
  }
}

/** Grid margin and far threshold for a scene radius (see raymarch-cull.ts). */
export function cullingParams(bounds: BoundingBox, sceneRadius: number, res: number): { layout: GridLayout; farThreshold: number } {
  return { layout: gridLayout(bounds, res, 0.25 * sceneRadius), farThreshold: 0.5 * sceneRadius };
}

/** Render target without a canvas (RaymarchView renders into a texture). */
export interface OffscreenTarget {
  width: number;
  height: number;
  /** Default rgba8unorm */
  format?: GPUTextureFormat;
}

function isOffscreen(c: HTMLCanvasElement | OffscreenTarget): c is OffscreenTarget {
  return typeof (c as HTMLCanvasElement).getContext !== 'function';
}

export class RaymarchView {
  /** Null for an offscreen target */
  readonly context: GPUCanvasContext | null;
  readonly format: GPUTextureFormat;
  private offscreen: GPUTexture | null = null;
  private readonly pipeline: GPURenderPipeline;
  private readonly layout: GPUBindGroupLayout;
  private readonly uniformBuffer: GPUBuffer;
  private readonly res: ProgramResources;
  private readonly dummyRef: GPUTexture;
  private bindGroup: GPUBindGroup | null = null;
  private boundGeneration = -1;

  private program: Float32Array | null = null;
  private valid = false;
  private bounds: BoundingBox | null = null;
  private target: V3 = [0, 0, 0];
  private radius = 1;
  private groundY = 0;
  private primitiveCount = 0;
  private camera: OrbitCamera = { ...DEFAULT_CAMERA };
  private highlight: { first: number; last: number } | null = null;
  private grow: { first: number; last: number; amount: number } | null = null;
  private style: RaymarchStyle = {};
  private reference: ReferenceVolume | null = null;
  private destroyed = false;
  /** Grid / highlight program must be rebuilt before the next frame */
  private gridDirty = true;
  private highlightDirty = true;
  /** Grid state of the last built grid (to skip identical rebuilds) */
  private builtKey = '';

  /**
   * `canvas` is an HTML canvas (drawn through its WebGPU context) or an
   * OffscreenTarget (rendered into an rgba8unorm texture, e.g. for tests or
   * benchmarks without a browser; read back with readPixels()).
   */
  constructor(readonly device: GPUDevice, readonly canvas: HTMLCanvasElement | OffscreenTarget) {
    if (isOffscreen(canvas)) {
      this.context = null;
      this.format = canvas.format ?? 'rgba8unorm';
    } else {
      const ctx = canvas.getContext('webgpu');
      if (!ctx) throw new Error('RaymarchView: failed to get a WebGPU canvas context');
      this.context = ctx;
      this.format = navigator.gpu.getPreferredCanvasFormat();
      ctx.configure({ device, format: this.format, alphaMode: 'opaque' });
    }

    const module = device.createShaderModule({ label: 'raymarch', code: raymarchShader });
    const ro = (binding: number): GPUBindGroupLayoutEntry => ({ binding, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } });
    this.layout = device.createBindGroupLayout({
      label: 'raymarch',
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        ro(1),
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'unfilterable-float', viewDimension: '3d' } },
        ro(5), ro(6), ro(7), ro(8),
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
    this.res = new ProgramResources(device);
    this.dummyRef = device.createTexture({
      size: [1, 1, 1], dimension: '3d', format: 'r32float', usage: GPUTextureUsage.TEXTURE_BINDING,
    });
    this.rebind();
  }

  private rebind(): void {
    const r = this.res;
    this.boundGeneration = r.generation;
    this.bindGroup = this.device.createBindGroup({
      label: 'raymarch',
      layout: this.layout,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuffer } },
        { binding: 1, resource: { buffer: r.programBuffer } },
        { binding: 2, resource: (this.reference?.texture ?? this.dummyRef).createView({ dimension: '3d' }) },
        { binding: 5, resource: { buffer: r.ordBuffer } },
        { binding: 6, resource: { buffer: r.cellBuffer } },
        { binding: 7, resource: { buffer: r.maskBuffer } },
        { binding: 8, resource: { buffer: r.flatBuffer } },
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
      this.program = null; this.valid = false; this.primitiveCount = 0;
      return;
    }
    const packed = packProgram(program);
    this.program = packed;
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
    this.res.setProgram(packed);
    this.gridDirty = true;
    this.highlightDirty = true;
    this.builtKey = '';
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

  /** Primitive ordinal (program order) to emphasize, or null; `last` highlights index..last together. */
  setHighlight(index: number | null, last = index): void {
    const next = index == null || index < 0 ? null : { first: index, last: Math.max(index, last ?? index) };
    const cur = this.highlight;
    if (cur?.first === next?.first && cur?.last === next?.last) return;
    this.highlight = next;
    this.highlightDirty = true;
  }

  /** Highlighted primitive range, or null. */
  getHighlight(): { first: number; last: number } | null {
    return this.highlight ? { ...this.highlight } : null;
  }

  /**
   * Grow-in effect for build-up animations: primitive `index` (or the range
   * index..last) is drawn scaled by `amount` about its local origin (its
   * centre for fitted primitives), so 0 hides it and 1 shows it fully;
   * unions grow in, subtractions cut in. Null clears. The culling grid is
   * rebuilt on the GPU for every new amount (one compute dispatch).
   */
  setGrow(index: number | null, amount = 1, last = index): void {
    const next = index == null ? null : { first: index, last: Math.max(index, last ?? index), amount: Math.max(0, Math.min(1, amount)) };
    const cur = this.grow;
    if (cur?.first === next?.first && cur?.last === next?.last && cur?.amount === next?.amount) return;
    this.grow = next;
    this.gridDirty = true;
  }

  setStyle(style: Partial<RaymarchStyle>): void {
    if ('culling' in style || 'gridResolution' in style) this.gridDirty = true;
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
    const c = this.canvas;
    const w = Math.max(1, Math.round(width ?? (isOffscreen(c) ? c.width : c.clientWidth * dpr)));
    const h = Math.max(1, Math.round(height ?? (isOffscreen(c) ? c.height : c.clientHeight * dpr)));
    if (this.canvas.width !== w) this.canvas.width = w;
    if (this.canvas.height !== h) this.canvas.height = h;
  }

  private frameState(): RaymarchFrameState {
    const st = { ...DEFAULT_STYLE, ...this.style };
    const cull = this.res.uniformFields(0.5 * this.radius);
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
    if (st.debugHits) flags |= FLAG.debugHits;
    if (!st.culling && !st.flatProgram) cull.flatCount = 0;
    if (!st.farCells) cull.farThreshold = 3e38;
    return {
      ...basis,
      aspect: w / h, width: w, height: h,
      ...cull,
      instructionCount: this.program ? cull.instructionCount : 0,
      highlight: this.highlight ? this.highlight.first : -1,
      hlLast: this.highlight ? this.highlight.last : -2,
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
      growPrimitive: this.grow ? this.grow.first : -1,
      growLast: this.grow ? this.grow.last : -2,
      growAmount: this.grow ? this.grow.amount : 1,
      ghostColor: lin(st.ghostColor ?? theme.ghost),
      ghostOpacity: st.ghostOpacity ?? theme.ghostOpacity,
      baseColor: lin(st.baseColor ?? theme.base),
      dimAmount: st.dimAmount,
      maxSteps: st.maxSteps,
      palette: (st.palette ?? PRIMITIVE_PALETTE).slice(0, PALETTE_SLOTS).map(lin),
    };
  }

  /** Bring the highlight program and culling grid up to date (encodes the grid build into `enc`). */
  private prepare(enc: GPUCommandEncoder): void {
    const r = this.res;
    if (this.highlightDirty) {
      r.setHighlight(this.program && this.highlight ? this.highlight : null);
      this.highlightDirty = false;
    }
    if (this.gridDirty) {
      const st = { ...DEFAULT_STYLE, ...this.style };
      const on = !!(st.culling && this.program && this.valid && this.bounds);
      const key = on ? JSON.stringify([st.gridResolution, this.radius, this.bounds, this.grow]) : 'off';
      if (key !== this.builtKey) {
        if (on && r.setGrid(cullingParams(this.bounds!, this.radius, st.gridResolution).layout)) r.encodeBuild(enc, this.grow);
        else r.setGrid(null);
        this.builtKey = key;
      }
      this.gridDirty = false;
    }
    if (r.generation !== this.boundGeneration) this.rebind();
  }

  /** Culling grid currently in use (null = interpreting the full program). */
  getCullingGrid(): GridLayout | null {
    return this.res.layout ? { ...this.res.layout } : null;
  }

  /** Draw one frame into the canvas (call again after any change). */
  render(): void {
    if (this.destroyed || !this.bindGroup) return;
    const { device } = this;
    const enc = device.createCommandEncoder({ label: 'raymarch' });
    this.prepare(enc);
    device.queue.writeBuffer(this.uniformBuffer, 0, packRaymarchUniforms(this.frameState()));
    const pass = enc.beginRenderPass({
      colorAttachments: [{
        view: this.targetTexture().createView(),
        loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 },
      }],
    });
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, this.bindGroup);
    pass.draw(3);
    pass.end();
    device.queue.submit([enc.finish()]);
  }

  private targetTexture(): GPUTexture {
    if (this.context) return this.context.getCurrentTexture();
    const { width, height } = this.canvas;
    if (!this.offscreen || this.offscreen.width !== width || this.offscreen.height !== height) {
      this.offscreen?.destroy();
      this.offscreen = this.device.createTexture({
        label: 'raymarch-offscreen', size: [width, height], format: this.format,
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
      });
    }
    return this.offscreen;
  }

  /** Offscreen targets: RGBA8 pixels of the last frame (rows top to bottom). */
  async readPixels(): Promise<Uint8Array> {
    if (!this.offscreen) throw new Error('RaymarchView.readPixels: offscreen target only (render first)');
    const { width, height } = this.offscreen;
    const bpr = Math.ceil((width * 4) / 256) * 256;
    const buf = this.device.createBuffer({ size: bpr * height, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = this.device.createCommandEncoder();
    enc.copyTextureToBuffer({ texture: this.offscreen }, { buffer: buf, bytesPerRow: bpr }, [width, height]);
    this.device.queue.submit([enc.finish()]);
    await buf.mapAsync(GPUMapMode.READ);
    const src = new Uint8Array(buf.getMappedRange());
    const out = new Uint8Array(width * height * 4);
    for (let y = 0; y < height; y++) out.set(src.subarray(y * bpr, y * bpr + width * 4), y * width * 4);
    buf.unmap();
    buf.destroy();
    return out;
  }

  /**
   * Primitive under a canvas position (CSS pixels relative to the canvas),
   * or null. CPU sphere trace using the same camera and owner rules.
   */
  pick(x: number, y: number): number | null {
    if (!this.program || !this.valid || !this.bounds) return null;
    const c = this.canvas;
    const rect = isOffscreen(c) ? { width: c.width, height: c.height } : c.getBoundingClientRect();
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
    this.res.destroy();
    this.dummyRef.destroy();
    this.offscreen?.destroy();
    this.context?.unconfigure();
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
 * Returns 4 floats per point: distance, owner (-1 invalid), highlight distance
 * (distance to the highlighted primitives alone, 1e9 if none), sdf_d().
 * With `cull`, the culling grid is built first (as in RaymarchView) and the
 * masked interpreters / far-cell bounds are exercised.
 */
export async function probeRaymarchSdf(
  device: GPUDevice,
  program: EncodedRPN | Float32Array,
  points: Float32Array,
  options: {
    highlight?: number; highlightLast?: number; growPrimitive?: number; growLast?: number; growAmount?: number;
    cull?: { bounds: BoundingBox; sceneRadius: number; resolution?: number };
    /** false: force the raw interpreter (default: flat when the program flattens) */
    flat?: boolean;
  } = {}
): Promise<Float32Array> {
  const packed = packProgram(program);
  const n = Math.floor(points.length / 3);
  const res = new ProgramResources(device);
  res.setProgram(packed);
  const hl = options.highlight ?? -1;
  if (hl >= 0) res.setHighlight({ first: hl, last: options.highlightLast ?? hl });
  const gp = options.growPrimitive ?? -1;
  const grow = gp >= 0 ? { first: gp, last: options.growLast ?? gp, amount: Math.max(0, Math.min(1, options.growAmount ?? 1)) } : null;
  let far = 3e38;
  const enc = device.createCommandEncoder();
  if (options.cull) {
    const c = cullingParams(options.cull.bounds, options.cull.sceneRadius, options.cull.resolution ?? DEFAULT_STYLE.gridResolution);
    if (res.setGrid(c.layout)) { res.encodeBuild(enc, grow); far = c.farThreshold; }
  }
  const module = device.createShaderModule({ label: 'raymarch-probe', code: raymarchShader });
  const pipeline = device.createComputePipeline({ label: 'raymarch-probe', layout: 'auto', compute: { module, entryPoint: 'probe' } });
  const uni = new ArrayBuffer(RAYMARCH_UNIFORM_BYTES);
  const u = new Uint32Array(uni), i = new Int32Array(uni), f = new Float32Array(uni);
  const fields = res.uniformFields(far);
  u[11] = fields.instructionCount;
  i[15] = hl;
  i[127] = hl >= 0 ? options.highlightLast ?? hl : -2;
  i[42] = grow ? grow.first : -1;
  i[128] = grow ? grow.last : -2;
  f[43] = grow ? grow.amount : 1;
  const l = res.layout;
  if (l) { f[120] = l.min[0]; f[121] = l.min[1]; f[122] = l.min[2]; f[123] = l.cell; u[124] = l.res; }
  u[125] = fields.gridWords!; f[126] = far; u[129] = fields.hlOffset!; u[130] = fields.hlCount!; u[131] = options.flat === false ? 0 : fields.flatCount!;
  const mk = (data: ArrayBuffer | Float32Array, usage: GPUBufferUsageFlags) => {
    const b = device.createBuffer({ size: Math.max(16, data.byteLength), usage, mappedAtCreation: true });
    new Uint8Array(b.getMappedRange()).set(new Uint8Array(data instanceof Float32Array ? data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength) : data));
    b.unmap();
    return b;
  };
  const pts = new Float32Array(Math.max(1, n) * 4);
  for (let k = 0; k < n; k++) pts.set(points.subarray(3 * k, 3 * k + 3), 4 * k);
  const ub = mk(uni, GPUBufferUsage.UNIFORM);
  const ib = mk(pts.subarray(0, n * 4), GPUBufferUsage.STORAGE);
  const ob = device.createBuffer({ size: Math.max(16, n * 16), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const rb = device.createBuffer({ size: Math.max(16, n * 16), usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const bg = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: ub } },
      { binding: 1, resource: { buffer: res.programBuffer } },
      { binding: 3, resource: { buffer: ib } },
      { binding: 4, resource: { buffer: ob } },
      { binding: 5, resource: { buffer: res.ordBuffer } },
      { binding: 6, resource: { buffer: res.cellBuffer } },
      { binding: 7, resource: { buffer: res.maskBuffer } },
      { binding: 8, resource: { buffer: res.flatBuffer } },
    ],
  });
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
  for (const b of [ub, ib, ob, rb]) b.destroy();
  res.destroy();
  return out;
}
