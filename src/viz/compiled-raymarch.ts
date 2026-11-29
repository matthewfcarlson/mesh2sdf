/**
 * Sphere-traced 3D view of a COMPILED SDF program (src/rpn/codegen.ts): the
 * tree is turned into straight-line WGSL map functions that are spliced into
 * the shading template below, instead of interpreting the RPN program per
 * step like RaymarchView / raymarch.wgsl. Same camera, style, highlight /
 * x-ray, grow-in, owner colours, edges and reference ghost as RaymarchView,
 * plus prefix visibility (setVisiblePrimitives) for build-up animations
 * without recompiling.
 *
 *   const view = new CompiledRaymarchView(device, canvas);
 *   await view.setProgram(tree, field.bounds);            // compiles (cached by structure in 'buffer' mode)
 *   view.render();
 *
 * Parameter modes (CompiledProgramOptions.mode):
 *   'buffer' (default)  structure compiled once; numbers live in a storage
 *                       buffer, so a tree with the same structure (edited
 *                       parameters) reuses the cached pipeline and only
 *                       rewrites the buffer.
 *   'inline'            every number is a literal (fastest per frame on some
 *                       GPUs, but any edit recompiles).
 *
 * The shading part of the shader (TEMPLATE_SHADING) is a copy of the
 * rendering section of src/shaders/raymarch.wgsl ("reference field" to the
 * end) with scene(mode 1) calling map_prim; keep the two in sync when the
 * look changes. The uniform block is the same layout as raymarch.wgsl's except
 * that `instruction_count` is reused as `visible_count`.
 */

import type { BoundingBox } from '../mesh/types';
import { referenceChannel } from '../rpn/gpu';
import type { V3 } from '../rpn/math';
import type { SdfNode } from '../rpn/tree';
import { compileToWGSL, evaluatePlan, packParams, type CompiledSdf, type ParamMode, type Plan } from '../rpn/codegen';
import {
  DEFAULT_CAMERA, PRIMITIVE_PALETTE, cameraBasis, clampElevation, frameBounds, rayBox, rayDirection, type OrbitCamera,
} from './raymarch-cpu';
import type { RaymarchStyle, ReferenceVolume, RGB } from './raymarch-view';

const THEMES = {
  dark: { top: [0.16, 0.18, 0.22] as RGB, bottom: [0.05, 0.055, 0.07] as RGB, ghost: [0.85, 0.9, 1.0] as RGB, ghostOpacity: 0.35, base: [0.75, 0.75, 0.78] as RGB },
  light: { top: [0.97, 0.97, 0.98] as RGB, bottom: [0.80, 0.82, 0.86] as RGB, ghost: [0.12, 0.2, 0.4] as RGB, ghostOpacity: 0.7, base: [0.6, 0.6, 0.65] as RGB },
};
const DEFAULT_STYLE = {
  theme: 'dark' as 'dark' | 'light',
  colorByPrimitive: true, ground: true, shadows: true, ambientOcclusion: true, edges: false, xray: true,
  dimAmount: 0.8, ghost: true, maxSteps: 160, lightAzimuthOffset: 40, lightElevation: 55,
};

export const COMPILED_UNIFORM_BYTES = 480;
const PALETTE_SLOTS = 16;
const FLAG = { ground: 1, shadows: 2, ao: 4, edges: 8, ghost: 16, palette: 32, xray: 64, valid: 128 };
const srgbToLinear = (c: number) => Math.pow(Math.max(0, Math.min(1, c)), 2.2);
const lin = (c: readonly number[]): RGB => [srgbToLinear(c[0]), srgbToLinear(c[1]), srgbToLinear(c[2])];

export interface CompiledFrameState {
  eye: V3; right: V3; up: V3; forward: V3; fovScale: number;
  aspect: number; width: number; height: number;
  /** Visible primitive count (prefix), 0xffffffff = all */
  visibleCount: number;
  highlight: number;
  boxMin: V3; boxMax: V3; groundY: number; sceneRadius: number;
  bgTop: RGB; bgBottom: RGB; lightDir: V3; flags: number;
  refMin: V3; refVoxel: number; refRes: number; refChannel: number;
  growPrimitive: number; growAmount: number;
  ghostColor: RGB; ghostOpacity: number; baseColor: RGB; dimAmount: number; maxSteps: number;
  palette: readonly RGB[];
}

/** Pack the Uniforms struct of the compiled shader (COMPILED_UNIFORM_BYTES; raymarch.wgsl layout). */
export function packCompiledUniforms(s: CompiledFrameState): ArrayBuffer {
  const buf = new ArrayBuffer(COMPILED_UNIFORM_BYTES);
  const f = new Float32Array(buf), u = new Uint32Array(buf), i = new Int32Array(buf);
  const v3 = (o: number, v: readonly number[]) => { f[o] = v[0]; f[o + 1] = v[1]; f[o + 2] = v[2]; };
  v3(0, s.eye); f[3] = s.fovScale;
  v3(4, s.right); f[7] = s.aspect;
  v3(8, s.up); u[11] = s.visibleCount >>> 0;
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

const TEMPLATE_HEAD = /* wgsl */ `
struct Uniforms {
    cam_pos: vec3f,
    fov_scale: f32,
    cam_right: vec3f,
    aspect: f32,
    cam_up: vec3f,
    visible_count: u32,      // raymarch.wgsl: instruction_count
    cam_fwd: vec3f,
    highlight: i32,
    box_min: vec3f,
    ground_y: f32,
    box_max: vec3f,
    scene_radius: f32,
    bg_top: vec4f,
    bg_bottom: vec4f,
    light_dir: vec3f,
    flags: u32,
    ref_min: vec3f,
    ref_voxel: f32,
    ref_res: u32,
    ref_channel: u32,
    grow_prim: i32,
    grow_amount: f32,
    ghost_color: vec4f,
    base_color: vec4f,
    resolution: vec2f,
    max_steps: u32,
    palette_size: u32,
    palette: array<vec4f, 16>,
}

const FLAG_GROUND: u32 = 1u;
const FLAG_SHADOWS: u32 = 2u;
const FLAG_AO: u32 = 4u;
const FLAG_EDGES: u32 = 8u;
const FLAG_GHOST: u32 = 16u;
const FLAG_PALETTE: u32 = 32u;
const FLAG_XRAY: u32 = 64u;
const FLAG_VALID: u32 = 128u;
const NO_OWNER: u32 = 0xffffffffu;

@group(0) @binding(0) var<uniform> u: Uniforms;
`;

const TEMPLATE_GLUE = /* wgsl */ `
struct Sample {
    d: f32,
    owner: u32,
    owner2: u32,
    blend: f32,
    hd: f32,
}

// World distance to the highlighted primitive alone (1e9 if none).
fn hl_dist(p: vec3f) -> f32 {
    if (u.highlight < 0) { return 1e9; }
    return map_prim(p, u32(u.highlight));
}

fn sdf_d(p: vec3f) -> f32 {
    return map(p);
}

fn sdf(p: vec3f) -> Sample {
    let r = map_owner(p);
    var s: Sample;
    s.d = r.d;
    s.owner = r.owner;
    s.owner2 = r.owner2;
    s.blend = r.w;
    s.hd = hl_dist(p);
    return s;
}

// ---------------------------------------------------------------- probe
// Compute entry used by tests: (map_owner d, owner, highlight distance, map d) and (owner2, w, 0, 0).
@group(0) @binding(3) var<storage, read> probe_in: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> probe_out: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> probe_out2: array<vec4f>;

@compute @workgroup_size(64)
fn probe(@builtin(global_invocation_id) gid: vec3u) {
    if (gid.x >= arrayLength(&probe_in)) { return; }
    let p = probe_in[gid.x].xyz;
    let s = sdf(p);
    var owner = -1.0;
    if (s.owner != NO_OWNER) { owner = f32(s.owner); }
    probe_out[gid.x] = vec4f(s.d, owner, s.hd, sdf_d(p));
    probe_out2[gid.x] = vec4f(f32(s.owner2), s.blend, 0.0, 0.0);
}
`;

// Copied from src/shaders/raymarch.wgsl ("reference field" .. end); scene() mode 1 uses hl_dist().
const TEMPLATE_SHADING = /* wgsl */ `
// ---------------------------------------------------------------- reference field
@group(0) @binding(2) var ref_tex: texture_3d<f32>;

fn ref_load(c: vec3i) -> f32 {
    let n = i32(u.ref_res) - 1;
    let t = textureLoad(ref_tex, clamp(c, vec3i(0), vec3i(n)), 0);
    return select(t.x, t.w, u.ref_channel == 3u);
}

// Trilinear reference distance; voxel centres at ref_min + (i + 0.5) * voxel.
fn ref_sdf(p: vec3f) -> f32 {
    let g = (p - u.ref_min) / u.ref_voxel - vec3f(0.5);
    let i0 = vec3i(floor(g));
    let f = g - floor(g);
    let c000 = ref_load(i0);
    let c100 = ref_load(i0 + vec3i(1, 0, 0));
    let c010 = ref_load(i0 + vec3i(0, 1, 0));
    let c110 = ref_load(i0 + vec3i(1, 1, 0));
    let c001 = ref_load(i0 + vec3i(0, 0, 1));
    let c101 = ref_load(i0 + vec3i(1, 0, 1));
    let c011 = ref_load(i0 + vec3i(0, 1, 1));
    let c111 = ref_load(i0 + vec3i(1, 1, 1));
    let x00 = mix(c000, c100, f.x);
    let x10 = mix(c010, c110, f.x);
    let x01 = mix(c001, c101, f.x);
    let x11 = mix(c011, c111, f.x);
    return mix(mix(x00, x10, f.y), mix(x01, x11, f.y), f.z);
}

// ---------------------------------------------------------------- rendering
struct VSOut {
    @builtin(position) pos: vec4f,
    @location(0) ndc: vec2f,
}

@vertex
fn vs(@builtin(vertex_index) i: u32) -> VSOut {
    let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
    var out: VSOut;
    out.pos = vec4f(p * 2.0 - 1.0, 0.0, 1.0);
    out.ndc = p * 2.0 - 1.0;
    return out;
}

fn box_range(ro: vec3f, rd: vec3f, bmin: vec3f, bmax: vec3f) -> vec2f {
    let inv = 1.0 / rd;
    let t0 = (bmin - ro) * inv;
    let t1 = (bmax - ro) * inv;
    let tmin = min(t0, t1);
    let tmax = max(t0, t1);
    return vec2f(max(max(tmin.x, tmin.y), max(tmin.z, 0.0)), min(min(tmax.x, tmax.y), tmax.z));
}

struct March {
    t: f32,
    hit: bool,
    owner: u32,
    owner2: u32,
    blend: f32,
}

// Pixel footprint per unit distance (cone half-angle) for the hit threshold.
fn pixel_size() -> f32 {
    return 2.0 * u.fov_scale / u.resolution.y;
}

// mode 0: program, 1: highlighted primitive alone, 2: reference field.
fn scene(p: vec3f, mode: u32) -> f32 {
    if (mode == 2u) { return ref_sdf(p); }
    if (mode == 1u) { return hl_dist(p); }
    return sdf_d(p);
}

fn march(ro: vec3f, rd: vec3f, range: vec2f, mode: u32) -> March {
    var m: March;
    m.hit = false;
    m.t = range.y;
    m.owner = NO_OWNER;
    m.owner2 = NO_OWNER;
    m.blend = 0.0;
    if (!(range.x < range.y)) { return m; }
    let px = pixel_size();
    var t = range.x;
    for (var i: u32 = 0u; i < u.max_steps; i++) {
        let d = scene(ro + rd * t, mode);
        if (!(abs(d) < 1e30)) { break; } // NaN / inf: invalid program
        let eps = max(px * t * 0.5, u.scene_radius * 1e-4);
        if (d < eps) {
            m.hit = true;
            m.t = t;
            break;
        }
        t += d * 0.9;
        if (t > range.y) { break; }
    }
    if (m.hit && mode == 0u) {
        // Owner lookup only at the hit point.
        let s = sdf(ro + rd * m.t);
        m.owner = s.owner;
        m.owner2 = s.owner2;
        m.blend = s.blend;
    } else if (m.hit && mode == 1u) {
        m.owner = u32(max(u.highlight, 0));
    }
    return m;
}

// Tetrahedron-technique normal (4 evaluations).
fn normal_at(p: vec3f, h: f32, mode: u32) -> vec3f {
    let k = vec2f(1.0, -1.0);
    let n = k.xyy * scene(p + k.xyy * h, mode)
          + k.yyx * scene(p + k.yyx * h, mode)
          + k.yxy * scene(p + k.yxy * h, mode)
          + k.xxx * scene(p + k.xxx * h, mode);
    let l = length(n);
    if (!(l > 0.0)) { return vec3f(0.0, 1.0, 0.0); }
    return n / l;
}

fn soft_shadow(ro: vec3f, rd: vec3f, tmax_in: f32) -> f32 {
    var res = 1.0;
    var t = u.scene_radius * 0.02;
    let tmax = min(tmax_in, box_range(ro, rd, u.box_min, u.box_max).y);
    for (var i = 0; i < 32; i++) {
        if (t >= tmax) { break; }
        let d = sdf_d(ro + rd * t);
        if (!(abs(d) < 1e30)) { break; }
        res = min(res, 10.0 * d / t);
        if (res < 0.002) { break; }
        t += clamp(d, u.scene_radius * 0.015, u.scene_radius * 0.25);
    }
    return clamp(res, 0.0, 1.0);
}

fn ambient_occlusion(p: vec3f, n: vec3f) -> f32 {
    var occ = 0.0;
    var w = 1.0;
    for (var i = 1; i <= 5; i++) {
        let h = u.scene_radius * 0.04 * f32(i);
        let d = sdf_d(p + n * h);
        occ += (h - d) * w;
        w *= 0.7;
    }
    return clamp(1.0 - 2.5 * occ / u.scene_radius, 0.0, 1.0);
}

fn luminance(c: vec3f) -> f32 {
    return dot(c, vec3f(0.2126, 0.7152, 0.0722));
}

fn primitive_color(owner: u32) -> vec3f {
    if ((u.flags & FLAG_PALETTE) == 0u || owner == NO_OWNER || u.palette_size == 0u) { return u.base_color.rgb; }
    return u.palette[owner % u.palette_size].rgb;
}

fn owner_dim(owner: u32) -> f32 {
    if (u.highlight >= 0 && owner != u32(u.highlight)) { return u.base_color.a; }
    return 0.0;
}

fn shade(p: vec3f, n: vec3f, rd: vec3f, m: March) -> vec3f {
    // Blend colour (and highlight dimming) across smooth-op fillets.
    let w = select(0.0, m.blend, m.owner2 != NO_OWNER);
    let dim = mix(owner_dim(m.owner), owner_dim(m.owner2), w);
    var albedo = mix(primitive_color(m.owner), primitive_color(m.owner2), w);
    albedo = mix(albedo, vec3f(luminance(albedo)), dim);
    let l = normalize(u.light_dir);
    let ndl = dot(n, l);
    let diff = clamp(ndl * 0.8 + 0.2, 0.0, 1.0); // soft wrap
    var sh = 1.0;
    if ((u.flags & FLAG_SHADOWS) != 0u && ndl > 0.0) {
        sh = soft_shadow(p + n * u.scene_radius * 0.005, l, u.scene_radius * 3.0);
    }
    var ao = 1.0;
    if ((u.flags & FLAG_AO) != 0u) { ao = ambient_occlusion(p, n); }
    let sky = mix(u.bg_bottom.rgb, u.bg_top.rgb, 0.5 + 0.5 * n.y);
    let h = normalize(l - rd);
    let spec = pow(clamp(dot(n, h), 0.0, 1.0), 48.0) * 0.35 * sh;
    let fres = pow(1.0 - clamp(dot(n, -rd), 0.0, 1.0), 4.0);
    var col = albedo * (0.25 * ao * (0.6 + 0.4 * sky) + 0.85 * diff * mix(0.35, 1.0, sh) * (0.5 + 0.5 * ao));
    col += vec3f(spec) * (1.0 - dim);
    col += fres * 0.15 * ao * sky;
    // Dimmed primitives read as translucent: pull toward the background.
    col = mix(col, mix(u.bg_bottom.rgb, u.bg_top.rgb, 0.5), dim * 0.45);
    return col;
}

@fragment
fn fs(in: VSOut) -> @location(0) vec4f {
    let ndc = in.ndc;
    let rd = normalize(u.cam_fwd + ndc.x * u.aspect * u.fov_scale * u.cam_right + ndc.y * u.fov_scale * u.cam_up);
    let ro = u.cam_pos;
    let bg = mix(u.bg_bottom.rgb, u.bg_top.rgb, clamp(ndc.y * 0.5 + 0.5, 0.0, 1.0));
    var col = bg;
    let valid = (u.flags & FLAG_VALID) != 0u;

    let range = box_range(ro, rd, u.box_min, u.box_max);
    var m: March;
    m.hit = false;
    m.t = 1e9;
    m.owner = NO_OWNER;
    m.owner2 = NO_OWNER;
    m.blend = 0.0;
    if (valid) { m = march(ro, rd, range, 0u); }

    var n = vec3f(0.0, 1.0, 0.0);
    if (m.hit) {
        let p = ro + rd * m.t;
        n = normal_at(p, max(pixel_size() * m.t * 0.5, u.scene_radius * 2e-4), 0u);
        col = shade(p, n, rd, m);
        if ((u.flags & FLAG_GHOST) != 0u) {
            // Hatch fitted surface lying more than one voxel outside the reference (excess material).
            let e = ref_sdf(p);
            if (e > u.ref_voxel) {
                let stripe = step(0.5, fract((in.pos.x + in.pos.y) / 10.0));
                col = mix(col, u.ghost_color.rgb, 0.35 * stripe * smoothstep(u.ref_voxel, 2.0 * u.ref_voxel, e));
            }
        }
    } else if ((u.flags & FLAG_GROUND) != 0u && rd.y < 0.0) {
        // Shadow catcher: ground only darkens the background.
        let tg = (u.ground_y - ro.y) / rd.y;
        if (tg > 0.0) {
            let pg = ro + rd * tg;
            let c = 0.5 * (u.box_min + u.box_max);
            let r = length(pg.xz - c.xz) / (u.scene_radius * 2.5);
            let fade = clamp(1.0 - r * r, 0.0, 1.0);
            var occl = 0.0;
            if (valid && fade > 0.0) {
                let l = normalize(u.light_dir);
                var sh = 1.0;
                if ((u.flags & FLAG_SHADOWS) != 0u) {
                    let gr = box_range(pg, l, u.box_min, u.box_max);
                    if (gr.x < gr.y) { sh = soft_shadow(pg + l * gr.x, l, gr.y - gr.x); }
                }
                // contact darkening from the distance to the shape (bound via the clip box)
                let q = clamp(pg, u.box_min, u.box_max);
                let dc = max(sdf_d(q), 0.0) + length(pg - q);
                var contact = 0.0;
                if (abs(dc) < 1e30) { contact = 1.0 - smoothstep(0.0, u.scene_radius * 0.35, dc); }
                occl = max((1.0 - sh) * 0.45, contact * 0.35) * fade;
            }
            col = bg * (1.0 - occl);
        }
    }

    // X-ray of the highlighted primitive's full shape (also where hidden or subtracted).
    if (valid && u.highlight >= 0 && (u.flags & FLAG_XRAY) != 0u) {
        let hm = march(ro, rd, range, 1u);
        if (hm.hit && (!m.hit || hm.t < m.t - u.scene_radius * 0.002 || m.owner != u32(u.highlight))) {
            let hp = ro + rd * hm.t;
            let hn = normal_at(hp, u.scene_radius * 5e-4, 1u);
            let rim = pow(1.0 - clamp(abs(dot(hn, rd)), 0.0, 1.0), 2.0);
            let hc = primitive_color(u32(u.highlight));
            var a = 0.18 + 0.6 * rim;
            if (m.hit && hm.t > m.t) { a = a * 0.6; } // behind the visible surface
            col = mix(col, hc * 1.15, clamp(a, 0.0, 0.85));
        }
    }

    // Reference ghost: translucent rim-lit surface where it lies in front of the fit.
    if ((u.flags & FLAG_GHOST) != 0u && u.ghost_color.a > 0.0) {
        let gmin = u.ref_min;
        let gmax = u.ref_min + vec3f(f32(u.ref_res) * u.ref_voxel);
        let gr = box_range(ro, rd, gmin, gmax);
        // Stop half a voxel before the fitted surface so coincident surfaces don't z-fight.
        let gm = march(ro, rd, vec2f(gr.x, min(gr.y, select(gr.y, m.t - 0.5 * u.ref_voxel, m.hit))), 2u);
        if (gm.hit) {
            let gp = ro + rd * gm.t;
            let gn = normal_at(gp, u.ref_voxel * 0.5, 2u);
            let rim = pow(1.0 - clamp(abs(dot(gn, rd)), 0.0, 1.0), 2.0);
            let lit = 0.75 + 0.25 * clamp(dot(gn, normalize(u.light_dir)), 0.0, 1.0);
            let a = u.ghost_color.a * (0.35 + 0.65 * rim);
            col = mix(col, u.ghost_color.rgb * lit, clamp(a, 0.0, 1.0));
        }
    }

    // Edge outline: owner changes, silhouettes and creases (screen-space derivatives).
    var ownf = -1.0;
    if (m.hit && m.owner != NO_OWNER) { ownf = f32(m.owner); }
    let depth = select(1e4, m.t, m.hit);
    let e_owner = fwidth(ownf);
    let e_depth = fwidth(depth) / max(depth, 1e-6);
    let e_norm = length(fwidth(n));
    if ((u.flags & FLAG_EDGES) != 0u) {
        var e = 0.0;
        if (e_owner > 0.0) { e = 1.0; }
        if (m.hit && e_depth > 0.03) { e = 1.0; }
        e = max(e, smoothstep(0.35, 0.9, e_norm) * select(0.0, 1.0, m.hit));
        col = mix(col, vec3f(0.01), e * 0.75);
    }

    // Gamma (render target is a non-sRGB canvas format).
    return vec4f(pow(clamp(col, vec3f(0.0), vec3f(1.0)), vec3f(1.0 / 2.2)), 1.0);
}
`;

export interface CompiledProgramOptions {
  /** Parameter mode (default 'buffer') */
  mode?: ParamMode;
  /** Re-frame camera target / radius / ground on the new program (default true) */
  reframe?: boolean;
  /** Table-driven owner / highlight lookups (default true; see CodegenOptions.tables) */
  tables?: boolean;
  /** Culling and chunking knobs (see CodegenOptions) */
  cull?: boolean;
  clusterSize?: number;
  chunkSize?: number;
}

export interface CompileTiming {
  /** Tree -> WGSL (ms) */
  codegenMs: number;
  /** createShaderModule + getCompilationInfo (ms); 0 on a cache hit */
  moduleMs: number;
  /** createRenderPipelineAsync (ms); 0 on a cache hit */
  pipelineMs: number;
  cached: boolean;
  key: string;
  sourceBytes: number;
}

/** Assemble the full render / probe shader for a compiled program (mode decides the param binding). */
export function assembleCompiledShader(compiled: CompiledSdf): string {
  const decl = compiled.params
    ? '@group(0) @binding(1) var<storage, read> m2s_params: array<vec4f>;\n'
    : '';
  return TEMPLATE_HEAD + decl + compiled.source + TEMPLATE_GLUE + TEMPLATE_SHADING;
}

/** Codegen options used by the view (grow / prefix hooks bound to the uniform block). */
export function viewCodegen(tree: SdfNode, opts: CompiledProgramOptions = {}): CompiledSdf {
  return compileToWGSL(tree, {
    params: opts.mode ?? 'buffer',
    paramsName: 'm2s_params',
    grow: { prim: 'u.grow_prim', amount: 'u.grow_amount' },
    visible: 'u.visible_count',
    tables: opts.tables ?? true,
    cull: opts.cull, clusterSize: opts.clusterSize, chunkSize: opts.chunkSize,
  });
}

/** Tight bounds of the negative region (CPU, plan mirror); null if nothing is inside. */
export function estimatePlanBounds(plan: Plan, bounds: BoundingBox, res = 20): BoundingBox | null {
  const lo: V3 = [bounds.min.x, bounds.min.y, bounds.min.z], hi: V3 = [bounds.max.x, bounds.max.y, bounds.max.z];
  const step: V3 = [(hi[0] - lo[0]) / res, (hi[1] - lo[1]) / res, (hi[2] - lo[2]) / res];
  const min: V3 = [Infinity, Infinity, Infinity], max: V3 = [-Infinity, -Infinity, -Infinity];
  for (let z = 0; z < res; z++) for (let y = 0; y < res; y++) for (let x = 0; x < res; x++) {
    const p: V3 = [lo[0] + (x + 0.5) * step[0], lo[1] + (y + 0.5) * step[1], lo[2] + (z + 0.5) * step[2]];
    if (!(evaluatePlan(plan, p).d <= 0)) continue;
    for (let k = 0; k < 3; k++) { min[k] = Math.min(min[k], p[k] - step[k]); max[k] = Math.max(max[k], p[k] + step[k]); }
  }
  if (!(min[0] <= max[0])) return null;
  return {
    min: { x: Math.max(min[0], lo[0]), y: Math.max(min[1], lo[1]), z: Math.max(min[2], lo[2]) },
    max: { x: Math.min(max[0], hi[0]), y: Math.min(max[1], hi[1]), z: Math.min(max[2], hi[2]) },
  };
}

const CACHE_LIMIT = 24;

export class CompiledRaymarchView {
  readonly context: GPUCanvasContext;
  readonly format: GPUTextureFormat;
  private readonly layout: GPUBindGroupLayout;
  private readonly pipelineLayout: GPUPipelineLayout;
  private readonly uniformBuffer: GPUBuffer;
  private paramBuffer: GPUBuffer;
  private readonly dummyRef: GPUTexture;
  private bindGroup: GPUBindGroup | null = null;
  /** key -> pipeline (LRU by insertion order) */
  private readonly cache = new Map<string, Promise<GPURenderPipeline>>();
  private pipeline: GPURenderPipeline | null = null;
  private compiled: CompiledSdf | null = null;
  private generation = 0;

  private bounds: BoundingBox | null = null;
  private target: V3 = [0, 0, 0];
  private radius = 1;
  private groundY = 0;
  private camera: OrbitCamera = { ...DEFAULT_CAMERA };
  private highlight: number | null = null;
  private grow: { primitive: number; amount: number } | null = null;
  private visible: number | null = null;
  private style: RaymarchStyle = {};
  private reference: ReferenceVolume | null = null;
  private destroyed = false;
  lastCompile: CompileTiming | null = null;

  constructor(readonly device: GPUDevice, readonly canvas: HTMLCanvasElement) {
    const ctx = canvas.getContext('webgpu');
    if (!ctx) throw new Error('CompiledRaymarchView: failed to get a WebGPU canvas context');
    this.context = ctx;
    this.format = navigator.gpu.getPreferredCanvasFormat();
    ctx.configure({ device, format: this.format, alphaMode: 'opaque' });
    this.layout = device.createBindGroupLayout({
      label: 'compiled-raymarch',
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'unfilterable-float', viewDimension: '3d' } },
      ],
    });
    this.pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [this.layout] });
    this.uniformBuffer = device.createBuffer({
      label: 'compiled-raymarch-uniforms', size: COMPILED_UNIFORM_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.paramBuffer = this.makeParamBuffer(256);
    this.dummyRef = device.createTexture({ size: [1, 1, 1], dimension: '3d', format: 'r32float', usage: GPUTextureUsage.TEXTURE_BINDING });
    this.rebind();
  }

  private makeParamBuffer(size: number): GPUBuffer {
    return this.device.createBuffer({ label: 'compiled-raymarch-params', size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  }

  private rebind(): void {
    this.bindGroup = this.device.createBindGroup({
      label: 'compiled-raymarch',
      layout: this.layout,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuffer } },
        { binding: 1, resource: { buffer: this.paramBuffer } },
        { binding: 2, resource: (this.reference?.texture ?? this.dummyRef).createView({ dimension: '3d' }) },
      ],
    });
  }

  private writeParams(params: Float32Array | null): void {
    if (!params) return;
    if (params.byteLength > this.paramBuffer.size) {
      this.paramBuffer.destroy();
      this.paramBuffer = this.makeParamBuffer(Math.max(params.byteLength, this.paramBuffer.size * 2));
      this.rebind();
    }
    this.device.queue.writeBuffer(this.paramBuffer, 0, params as Float32Array<ArrayBuffer>);
  }

  private async pipelineFor(compiled: CompiledSdf, timing: CompileTiming): Promise<GPURenderPipeline> {
    const key = `${compiled.key}|${this.format}`;
    const hit = this.cache.get(key);
    if (hit) {
      this.cache.delete(key); this.cache.set(key, hit); // LRU touch
      timing.cached = true;
      return hit;
    }
    const make = async () => {
      const t0 = performance.now();
      const module = this.device.createShaderModule({ label: `compiled-raymarch ${compiled.key}`, code: assembleCompiledShader(compiled) });
      const info = await module.getCompilationInfo();
      const errors = info.messages.filter((m) => m.type === 'error');
      if (errors.length) throw new Error(`compiled raymarch shader: ${errors.map((e) => `${e.lineNum}:${e.linePos} ${e.message}`).join('; ')}`);
      const t1 = performance.now();
      const pipeline = await this.device.createRenderPipelineAsync({
        label: 'compiled-raymarch',
        layout: this.pipelineLayout,
        vertex: { module, entryPoint: 'vs' },
        fragment: { module, entryPoint: 'fs', targets: [{ format: this.format }] },
        primitive: { topology: 'triangle-list' },
      });
      timing.moduleMs = t1 - t0;
      timing.pipelineMs = performance.now() - t1;
      return pipeline;
    };
    const p = make();
    this.cache.set(key, p);
    p.catch(() => this.cache.delete(key));
    while (this.cache.size > CACHE_LIMIT) this.cache.delete(this.cache.keys().next().value as string);
    return p;
  }

  /**
   * Compile and show `tree` inside `bounds` (required for the first program).
   * Resolves when the pipeline is ready (the previous program keeps rendering
   * meanwhile). A tree with the same structure in buffer mode only rewrites
   * the parameter buffer. Pass null to clear.
   */
  async setProgram(tree: SdfNode | null, bounds?: BoundingBox, options: CompiledProgramOptions = {}): Promise<CompileTiming | null> {
    const gen = ++this.generation;
    if (!tree) { this.compiled = null; this.pipeline = null; return null; }
    if (bounds) this.bounds = bounds;
    const b = this.bounds;
    if (!b) throw new Error('CompiledRaymarchView.setProgram: bounds required for the first program');
    const t0 = performance.now();
    const compiled = viewCodegen(tree, options);
    const timing: CompileTiming = {
      codegenMs: performance.now() - t0, moduleMs: 0, pipelineMs: 0, cached: false, key: compiled.key, sourceBytes: compiled.source.length,
    };
    const pipeline = await this.pipelineFor(compiled, timing);
    if (gen !== this.generation || this.destroyed) return timing; // superseded
    if (options.reframe !== false) {
      const tight = estimatePlanBounds(compiled.plan, b);
      const fr = frameBounds(tight ?? b);
      this.target = fr.target; this.radius = fr.radius; this.groundY = (tight ?? b).min.y;
    }
    this.writeParams(compiled.params);
    this.compiled = compiled;
    this.pipeline = pipeline;
    this.lastCompile = timing;
    return timing;
  }

  /**
   * Buffer mode: new parameters for the current structure (no recompile).
   * Throws if the structure differs (use setProgram then).
   */
  updateParameters(tree: SdfNode): void {
    const c = this.compiled;
    if (!c || c.mode !== 'buffer') throw new Error('updateParameters needs a buffer-mode program');
    this.writeParams(packParams(tree, c));
  }

  getCompiled(): CompiledSdf | null { return this.compiled; }

  /** Show only the first n primitives (prefixTree semantics); null = all. */
  setVisiblePrimitives(n: number | null): void {
    this.visible = n == null ? null : Math.max(0, Math.floor(n));
  }

  setReference(ref: ReferenceVolume | null): void {
    if (ref) referenceChannel(ref.texture.format);
    this.reference = ref;
    this.rebind();
  }
  setCamera(cam: Partial<OrbitCamera>): void {
    this.camera = { ...this.camera, ...cam };
    this.camera.elevation = clampElevation(this.camera.elevation);
    this.camera.distance = Math.max(0.2, this.camera.distance);
  }
  getCamera(): OrbitCamera { return { ...this.camera }; }
  getFraming(): { target: V3; radius: number; groundY: number } {
    return { target: [...this.target] as V3, radius: this.radius, groundY: this.groundY };
  }
  getPrimitiveCount(): number { return this.compiled?.ownerCount ?? 0; }
  setHighlight(index: number | null): void { this.highlight = index == null || index < 0 ? null : index; }
  setGrow(index: number | null, amount = 1): void {
    this.grow = index == null ? null : { primitive: index, amount: Math.max(0, Math.min(1, amount)) };
  }
  setStyle(style: Partial<RaymarchStyle>): void { this.style = { ...this.style, ...style }; }
  getStyle(): RaymarchStyle { return { ...this.style }; }
  resize(width?: number, height?: number, maxPixelRatio = 2): void {
    const dpr = Math.min(maxPixelRatio, (typeof window !== 'undefined' && window.devicePixelRatio) || 1);
    const w = Math.max(1, Math.round(width ?? this.canvas.clientWidth * dpr));
    const h = Math.max(1, Math.round(height ?? this.canvas.clientHeight * dpr));
    if (this.canvas.width !== w) this.canvas.width = w;
    if (this.canvas.height !== h) this.canvas.height = h;
  }

  private frameState(): CompiledFrameState {
    const st = { ...DEFAULT_STYLE, ...this.style };
    const theme = THEMES[st.theme];
    const bg = st.background ?? theme;
    const cam = { ...DEFAULT_CAMERA, ...this.camera };
    const basis = cameraBasis(cam, cam.target ?? this.target, this.radius);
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
    if (this.compiled) flags |= FLAG.valid;
    return {
      ...basis,
      aspect: w / h, width: w, height: h,
      visibleCount: this.visible ?? 0xffffffff,
      highlight: this.highlight ?? -1,
      boxMin: [b.min.x - pad, b.min.y - pad, b.min.z - pad],
      boxMax: [b.max.x + pad, b.max.y + pad, b.max.z + pad],
      groundY: this.groundY, sceneRadius: this.radius,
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
      dimAmount: st.dimAmount, maxSteps: st.maxSteps,
      palette: (st.palette ?? PRIMITIVE_PALETTE).slice(0, PALETTE_SLOTS).map(lin),
    };
  }

  /** Draw one frame (clears to black until the first pipeline is ready). */
  render(): void {
    if (this.destroyed || !this.bindGroup) return;
    const { device } = this;
    device.queue.writeBuffer(this.uniformBuffer, 0, packCompiledUniforms(this.frameState()));
    const enc = device.createCommandEncoder({ label: 'compiled-raymarch' });
    const pass = enc.beginRenderPass({
      colorAttachments: [{
        view: this.context.getCurrentTexture().createView(),
        loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 },
      }],
    });
    if (this.pipeline) {
      pass.setPipeline(this.pipeline);
      pass.setBindGroup(0, this.bindGroup);
      pass.draw(3);
    }
    pass.end();
    device.queue.submit([enc.finish()]);
  }

  /** Primitive under a canvas position (CSS px), CPU trace of the compiled plan. */
  pick(x: number, y: number): number | null {
    const c = this.compiled, b = this.bounds;
    if (!c || !b) return null;
    const rect = this.canvas.getBoundingClientRect();
    const w = rect.width || this.canvas.width, h = rect.height || this.canvas.height;
    const cam = { ...DEFAULT_CAMERA, ...this.camera };
    const basis = cameraBasis(cam, cam.target ?? this.target, this.radius);
    const rd = rayDirection(basis, this.canvas.width / this.canvas.height, (x / w) * 2 - 1, 1 - (y / h) * 2);
    const [t0, t1] = rayBox(basis.eye, rd, b);
    if (!(t0 < t1)) return null;
    const eps = Math.hypot(b.max.x - b.min.x, b.max.y - b.min.y, b.max.z - b.min.z) * 1e-4;
    const vis = this.visible ?? undefined;
    for (let i = 0, t = t0; i < 256 && t <= t1; i++) {
      const p: V3 = [basis.eye[0] + rd[0] * t, basis.eye[1] + rd[1] * t, basis.eye[2] + rd[2] * t];
      const s = evaluatePlan(c.plan, p, { visible: vis });
      if (s.d < eps) return s.owner;
      t += s.d * 0.9;
    }
    return null;
  }

  destroy(): void {
    if (this.destroyed) return;
    this.destroyed = true;
    this.uniformBuffer.destroy();
    this.paramBuffer.destroy();
    this.dummyRef.destroy();
    this.cache.clear();
    this.context.unconfigure();
  }
}

/**
 * Evaluate the compiled shader's sdf() at points on the GPU (tests / parity).
 * Returns per point [d (map_owner), owner (-1 none), highlight distance, d (map)]
 * and [owner2, blend weight, 0, 0].
 */
export async function probeCompiledSdf(
  device: GPUDevice,
  compiled: CompiledSdf,
  points: Float32Array,
  options: { highlight?: number; growPrimitive?: number; growAmount?: number; visible?: number } = {}
): Promise<{ main: Float32Array; extra: Float32Array; compileMs: number }> {
  const n = Math.floor(points.length / 3);
  const t0 = performance.now();
  const module = device.createShaderModule({ label: 'compiled-probe', code: assembleCompiledShader(compiled) });
  const info = await module.getCompilationInfo();
  const errors = info.messages.filter((m) => m.type === 'error');
  if (errors.length) throw new Error(`compiled probe shader: ${errors.map((e) => `${e.lineNum}:${e.linePos} ${e.message}`).join('; ')}`);
  const pipeline = await device.createComputePipelineAsync({ label: 'compiled-probe', layout: 'auto', compute: { module, entryPoint: 'probe' } });
  const compileMs = performance.now() - t0;
  const uni = new ArrayBuffer(COMPILED_UNIFORM_BYTES);
  const u = new Uint32Array(uni), i = new Int32Array(uni), f = new Float32Array(uni);
  u[11] = options.visible ?? 0xffffffff;
  i[15] = options.highlight ?? -1;
  i[42] = options.growPrimitive ?? -1;
  f[43] = options.growAmount ?? 1;
  const mk = (data: ArrayBuffer, usage: GPUBufferUsageFlags) => {
    const b = device.createBuffer({ size: Math.max(16, data.byteLength), usage, mappedAtCreation: true });
    new Uint8Array(b.getMappedRange()).set(new Uint8Array(data));
    b.unmap();
    return b;
  };
  const pts = new Float32Array(Math.max(1, n) * 4);
  for (let k = 0; k < n; k++) pts.set(points.subarray(3 * k, 3 * k + 3), 4 * k);
  const bytes = Math.max(16, n * 16);
  const ub = mk(uni, GPUBufferUsage.UNIFORM);
  const params = compiled.params ?? new Float32Array(4);
  const pb = mk(params.buffer.slice(params.byteOffset, params.byteOffset + params.byteLength) as ArrayBuffer, GPUBufferUsage.STORAGE);
  const ib = mk(pts.buffer.slice(0, n * 16) as ArrayBuffer, GPUBufferUsage.STORAGE);
  const ob = device.createBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const ob2 = device.createBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const rb = device.createBuffer({ size: bytes * 2, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const entries: GPUBindGroupEntry[] = [
    { binding: 0, resource: { buffer: ub } },
    { binding: 3, resource: { buffer: ib } },
    { binding: 4, resource: { buffer: ob } },
    { binding: 5, resource: { buffer: ob2 } },
  ];
  if (compiled.params) entries.push({ binding: 1, resource: { buffer: pb } });
  const bg = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries });
  const enc = device.createCommandEncoder();
  const pass = enc.beginComputePass();
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, bg);
  pass.dispatchWorkgroups(Math.ceil(n / 64));
  pass.end();
  enc.copyBufferToBuffer(ob, 0, rb, 0, bytes);
  enc.copyBufferToBuffer(ob2, 0, rb, bytes, bytes);
  device.queue.submit([enc.finish()]);
  await rb.mapAsync(GPUMapMode.READ);
  const all = new Float32Array(rb.getMappedRange().slice(0));
  rb.unmap();
  for (const b of [ub, pb, ib, ob, ob2, rb]) b.destroy();
  return { main: all.slice(0, n * 4), extra: all.slice(bytes / 4, bytes / 4 + n * 4), compileMs };
}
