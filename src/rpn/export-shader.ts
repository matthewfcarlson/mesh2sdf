/**
 * Shader export of a fitted SDF tree (pure, no GPU):
 *
 *   exportShader(tree, { language: 'wgsl', target: 'function' })        bare `fn map(p: vec3f) -> f32` (+ helpers)
 *   exportShader(tree, { language: 'glsl', target: 'function' })        bare `float map(vec3 p)` (GLSL ES 3.00)
 *   exportShader(tree, { language: 'glsl', target: 'shadertoy' })       Shadertoy Image tab: mainImage with an
 *                                                                         orbit camera (iMouse drag, else iTime spin)
 *   exportShader(tree, { language: 'wgsl', target: 'standalone-html' }) one-file WebGPU page (drag / wheel orbit)
 *   exportShader(tree, { language: 'glsl', target: 'standalone-html' }) one-file WebGL2 page running the Shadertoy shader
 *
 * All numbers are inlined (codegen 'inline' mode); no grow / prefix hooks.
 * The camera frames the region where the program is negative inside
 * `bounds` (if given), else the root bounding sphere.
 */

import type { BoundingBox } from '../mesh/types';
import type { SdfNode } from './tree';
import type { V3 } from './math';
import { compileSdf, evaluatePlan, formatFloat, type Plan, type ShaderLanguage } from './codegen';

export type ExportTarget = 'function' | 'shadertoy' | 'standalone-html';

export interface ExportOptions {
  language: ShaderLanguage;
  target: ExportTarget;
  /** Fitting volume (improves framing; also used as the march clip region) */
  bounds?: BoundingBox;
  /** Title for the HTML page */
  title?: string;
  /** Initial camera (degrees; distance in scene radii) */
  camera?: { azimuth?: number; elevation?: number; distance?: number };
}

/** sRGB palette, same as PRIMITIVE_PALETTE in src/viz/raymarch-cpu.ts. */
const PALETTE: V3[] = [
  [0.306, 0.475, 0.655], [0.949, 0.557, 0.169], [0.882, 0.341, 0.349], [0.463, 0.718, 0.698],
  [0.349, 0.631, 0.310], [0.929, 0.788, 0.282], [0.690, 0.478, 0.631], [1.000, 0.616, 0.655],
  [0.612, 0.459, 0.373], [0.337, 0.706, 0.914], [0.800, 0.475, 0.655], [0.580, 0.400, 0.741],
];

export interface ExportFraming { target: V3; radius: number; groundY: number }

/** Camera target / radius from the negative region (sampled) or the root bound. */
export function exportFraming(plan: Plan, bounds?: BoundingBox, res = 20): ExportFraming {
  if (bounds) {
    const lo: V3 = [bounds.min.x, bounds.min.y, bounds.min.z], hi: V3 = [bounds.max.x, bounds.max.y, bounds.max.z];
    const min: V3 = [Infinity, Infinity, Infinity], max: V3 = [-Infinity, -Infinity, -Infinity];
    for (let z = 0; z < res; z++) for (let y = 0; y < res; y++) for (let x = 0; x < res; x++) {
      const p: V3 = [0, 1, 2].map((k) => lo[k] + (([x, y, z][k] + 0.5) * (hi[k] - lo[k])) / res) as V3;
      if (!(evaluatePlan(plan, p).d <= 0)) continue;
      for (let k = 0; k < 3; k++) {
        const s = (hi[k] - lo[k]) / res;
        min[k] = Math.max(lo[k], Math.min(min[k], p[k] - s));
        max[k] = Math.min(hi[k], Math.max(max[k], p[k] + s));
      }
    }
    const a = min[0] <= max[0] ? min : lo, b = min[0] <= max[0] ? max : hi;
    const radius = Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]) / 2 || 1;
    return { target: [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2], radius, groundY: a[1] };
  }
  const r = plan.root.bound;
  if (Number.isFinite(r.r) && r.r > 0) return { target: r.c, radius: r.r, groundY: r.c[1] - r.r };
  return { target: [0, 0, 0], radius: 1, groundY: -1 };
}

const v3 = (lang: ShaderLanguage, v: readonly number[]) => `${lang === 'wgsl' ? 'vec3f' : 'vec3'}(${v.map(formatFloat).join(', ')})`;

function shadertoyMain(fr: ExportFraming, cam: Required<NonNullable<ExportOptions['camera']>>): string {
  const f = formatFloat;
  return `
// ---------------------------------------------------------------- viewer
const vec3 M2S_TARGET = ${v3('glsl', fr.target)};
const float M2S_RADIUS = ${f(fr.radius)};
const float M2S_GROUND = ${f(fr.groundY)};

vec3 m2s_palette(uint i) {
    const vec3 P[12] = vec3[12](${PALETTE.map((c) => v3('glsl', c.map((x) => Math.pow(x, 2.2)))).join(', ')});
    return P[i % 12u];
}

vec3 m2s_normal(vec3 p, float h) {
    const vec2 k = vec2(1.0, -1.0);
    vec3 n = k.xyy * map(p + k.xyy * h) + k.yyx * map(p + k.yyx * h) + k.yxy * map(p + k.yxy * h) + k.xxx * map(p + k.xxx * h);
    float l = length(n);
    return l > 0.0 ? n / l : vec3(0.0, 1.0, 0.0);
}

float m2s_shadow(vec3 ro, vec3 rd, float tmax) {
    float res = 1.0;
    float t = M2S_RADIUS * 0.02;
    for (int i = 0; i < 40; i++) {
        if (t >= tmax) break;
        float d = map(ro + rd * t);
        res = min(res, 10.0 * d / t);
        if (res < 0.002) break;
        t += clamp(d, M2S_RADIUS * 0.015, M2S_RADIUS * 0.25);
    }
    return clamp(res, 0.0, 1.0);
}

float m2s_ao(vec3 p, vec3 n) {
    float occ = 0.0;
    float w = 1.0;
    for (int i = 1; i <= 5; i++) {
        float h = M2S_RADIUS * 0.04 * float(i);
        occ += (h - map(p + n * h)) * w;
        w *= 0.7;
    }
    return clamp(1.0 - 2.5 * occ / M2S_RADIUS, 0.0, 1.0);
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    vec2 ndc = (2.0 * fragCoord - iResolution.xy) / iResolution.y;
    // Orbit: drag with the mouse, otherwise spin slowly.
    bool manual = iMouse.x > 0.0 || iMouse.y > 0.0;
    float az = manual ? (iMouse.x / iResolution.x - 0.5) * 6.2831853 : radians(${f(cam.azimuth)}) + 0.3 * iTime;
    float el = manual ? clamp((iMouse.y / iResolution.y - 0.5) * 3.0, -1.45, 1.45) : radians(${f(cam.elevation)});
    vec3 dir = vec3(sin(az) * cos(el), sin(el), cos(az) * cos(el));
    vec3 ro = M2S_TARGET + dir * (M2S_RADIUS * ${f(cam.distance)});
    vec3 fw = -dir;
    vec3 rt = normalize(cross(fw, vec3(0.0, 1.0, 0.0)));
    vec3 up = cross(rt, fw);
    float fs = tan(radians(17.5));
    vec3 rd = normalize(fw + fs * (ndc.x * rt + ndc.y * up));
    vec3 bgTop = vec3(0.022, 0.028, 0.037), bgBot = vec3(0.0013, 0.0017, 0.0029);
    vec3 col = mix(bgBot, bgTop, clamp(ndc.y * 0.5 + 0.5, 0.0, 1.0));
    vec3 light = normalize(vec3(sin(az + 0.7) * 0.57, 0.82, cos(az + 0.7) * 0.57));

    // clip to the bounding sphere of the model
    vec3 oc = ro - M2S_TARGET;
    float b = dot(oc, rd);
    float c = dot(oc, oc) - 1.44 * M2S_RADIUS * M2S_RADIUS;
    float disc = b * b - c;
    bool hit = false;
    float t = 0.0;
    if (disc > 0.0) {
        float s = sqrt(disc);
        t = max(-b - s, 0.0);
        float t1 = -b + s;
        float px = 2.0 * fs / iResolution.y;
        for (int i = 0; i < 200; i++) {
            float d = map(ro + rd * t);
            if (d < max(px * t * 0.5, M2S_RADIUS * 1e-4)) { hit = true; break; }
            t += d * 0.9;
            if (t > t1) break;
        }
    }
    if (hit) {
        vec3 p = ro + rd * t;
        vec3 n = m2s_normal(p, max(t * 1e-3, M2S_RADIUS * 2e-4));
        MapResult m = map_owner(p);
        vec3 albedo = mix(m2s_palette(m.owner), m2s_palette(m.owner2), m.w);
        float ndl = dot(n, light);
        float diff = clamp(ndl * 0.8 + 0.2, 0.0, 1.0);
        float sh = ndl > 0.0 ? m2s_shadow(p + n * M2S_RADIUS * 0.005, light, M2S_RADIUS * 3.0) : 1.0;
        float ao = m2s_ao(p, n);
        vec3 sky = mix(bgBot, bgTop, 0.5 + 0.5 * n.y);
        vec3 h = normalize(light - rd);
        float spec = pow(clamp(dot(n, h), 0.0, 1.0), 48.0) * 0.35 * sh;
        float fres = pow(1.0 - clamp(dot(n, -rd), 0.0, 1.0), 4.0);
        col = albedo * (0.25 * ao * (0.6 + 0.4 * sky) + 0.85 * diff * mix(0.35, 1.0, sh) * (0.5 + 0.5 * ao));
        col += vec3(spec) + fres * 0.15 * ao * sky;
    } else if (rd.y < 0.0) {
        // shadow-catcher ground
        float tg = (M2S_GROUND - ro.y) / rd.y;
        vec3 pg = ro + rd * tg;
        float r = length(pg.xz - M2S_TARGET.xz) / (M2S_RADIUS * 2.5);
        float fade = clamp(1.0 - r * r, 0.0, 1.0);
        if (tg > 0.0 && fade > 0.0) {
            float sh = m2s_shadow(pg + light * M2S_RADIUS * 0.01, light, M2S_RADIUS * 4.0);
            col *= 1.0 - (1.0 - sh) * 0.45 * fade;
        }
    }
    fragColor = vec4(pow(clamp(col, 0.0, 1.0), vec3(1.0 / 2.2)), 1.0);
}
`;
}

/** Wrap a Shadertoy image shader as a WebGL2 fragment shader (iResolution, iTime, iMouse uniforms). */
export function wrapShadertoyForWebGL2(src: string): string {
  return `#version 300 es
precision highp float;
precision highp int;
uniform vec3 iResolution;
uniform float iTime;
uniform vec4 iMouse;
out vec4 m2s_fragColor;
${src}
void main() { mainImage(m2s_fragColor, gl_FragCoord.xy); }
`;
}

function wgslViewer(fr: ExportFraming): string {
  const f = formatFloat;
  return `
// ---------------------------------------------------------------- viewer
struct View {
    eye: vec3f, fov_scale: f32,
    right: vec3f, aspect: f32,
    up: vec3f, height: f32,
    fwd: vec3f, _pad: f32,
    light: vec3f, _pad2: f32,
}
@group(0) @binding(0) var<uniform> view: View;

const M2S_TARGET = ${v3('wgsl', fr.target)};
const M2S_RADIUS: f32 = ${f(fr.radius)};
const M2S_GROUND: f32 = ${f(fr.groundY)};
const M2S_PALETTE = array<vec3f, 12>(${PALETTE.map((c) => v3('wgsl', c.map((x) => Math.pow(x, 2.2)))).join(', ')});

fn m2s_palette(i: u32) -> vec3f {
    var pal = M2S_PALETTE;
    return pal[i % 12u];
}

fn m2s_normal(p: vec3f, h: f32) -> vec3f {
    let k = vec2f(1.0, -1.0);
    let n = k.xyy * map(p + k.xyy * h) + k.yyx * map(p + k.yyx * h) + k.yxy * map(p + k.yxy * h) + k.xxx * map(p + k.xxx * h);
    let l = length(n);
    if (!(l > 0.0)) { return vec3f(0.0, 1.0, 0.0); }
    return n / l;
}

fn m2s_shadow(ro: vec3f, rd: vec3f, tmax: f32) -> f32 {
    var res = 1.0;
    var t = M2S_RADIUS * 0.02;
    for (var i = 0; i < 40; i++) {
        if (t >= tmax) { break; }
        let d = map(ro + rd * t);
        res = min(res, 10.0 * d / t);
        if (res < 0.002) { break; }
        t += clamp(d, M2S_RADIUS * 0.015, M2S_RADIUS * 0.25);
    }
    return clamp(res, 0.0, 1.0);
}

fn m2s_ao(p: vec3f, n: vec3f) -> f32 {
    var occ = 0.0;
    var w = 1.0;
    for (var i = 1; i <= 5; i++) {
        let h = M2S_RADIUS * 0.04 * f32(i);
        occ += (h - map(p + n * h)) * w;
        w *= 0.7;
    }
    return clamp(1.0 - 2.5 * occ / M2S_RADIUS, 0.0, 1.0);
}

struct VSOut { @builtin(position) pos: vec4f, @location(0) ndc: vec2f }

@vertex
fn vs(@builtin(vertex_index) i: u32) -> VSOut {
    let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
    var o: VSOut;
    o.pos = vec4f(p * 2.0 - 1.0, 0.0, 1.0);
    o.ndc = p * 2.0 - 1.0;
    return o;
}

@fragment
fn fs(in: VSOut) -> @location(0) vec4f {
    let ndc = in.ndc;
    let rd = normalize(view.fwd + view.fov_scale * (ndc.x * view.aspect * view.right + ndc.y * view.up));
    let ro = view.eye;
    let bg_top = vec3f(0.022, 0.028, 0.037);
    let bg_bot = vec3f(0.0013, 0.0017, 0.0029);
    var col = mix(bg_bot, bg_top, clamp(ndc.y * 0.5 + 0.5, 0.0, 1.0));
    let light = view.light;
    let oc = ro - M2S_TARGET;
    let b = dot(oc, rd);
    let c = dot(oc, oc) - 1.44 * M2S_RADIUS * M2S_RADIUS;
    let disc = b * b - c;
    var hit = false;
    var t = 0.0;
    if (disc > 0.0) {
        let s = sqrt(disc);
        t = max(-b - s, 0.0);
        let t1 = -b + s;
        let px = 2.0 * view.fov_scale / view.height;
        for (var i = 0; i < 200; i++) {
            let d = map(ro + rd * t);
            if (d < max(px * t * 0.5, M2S_RADIUS * 1e-4)) { hit = true; break; }
            t += d * 0.9;
            if (t > t1) { break; }
        }
    }
    if (hit) {
        let p = ro + rd * t;
        let n = m2s_normal(p, max(t * 1e-3, M2S_RADIUS * 2e-4));
        let m = map_owner(p);
        let albedo = mix(m2s_palette(m.owner), m2s_palette(m.owner2), m.w);
        let ndl = dot(n, light);
        let diff = clamp(ndl * 0.8 + 0.2, 0.0, 1.0);
        var sh = 1.0;
        if (ndl > 0.0) { sh = m2s_shadow(p + n * M2S_RADIUS * 0.005, light, M2S_RADIUS * 3.0); }
        let ao = m2s_ao(p, n);
        let sky = mix(bg_bot, bg_top, 0.5 + 0.5 * n.y);
        let h = normalize(light - rd);
        let spec = pow(clamp(dot(n, h), 0.0, 1.0), 48.0) * 0.35 * sh;
        let fres = pow(1.0 - clamp(dot(n, -rd), 0.0, 1.0), 4.0);
        col = albedo * (0.25 * ao * (0.6 + 0.4 * sky) + 0.85 * diff * mix(0.35, 1.0, sh) * (0.5 + 0.5 * ao));
        col += vec3f(spec) + fres * 0.15 * ao * sky;
    } else if (rd.y < 0.0) {
        let tg = (M2S_GROUND - ro.y) / rd.y;
        let pg = ro + rd * tg;
        let r = length(pg.xz - M2S_TARGET.xz) / (M2S_RADIUS * 2.5);
        let fade = clamp(1.0 - r * r, 0.0, 1.0);
        if (tg > 0.0 && fade > 0.0) {
            let sh = m2s_shadow(pg + light * M2S_RADIUS * 0.01, light, M2S_RADIUS * 4.0);
            col *= 1.0 - (1.0 - sh) * 0.45 * fade;
        }
    }
    return vec4f(pow(clamp(col, vec3f(0.0), vec3f(1.0)), vec3f(1.0 / 2.2)), 1.0);
}
`;
}

const escapeHtml = (s: string) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
const scriptString = (s: string) => JSON.stringify(s).replace(/<\//g, '<\\/');

/** Orbit-camera driver shared by both HTML pages (plain JS, inserted into a <script>). */
function orbitScript(cam: Required<NonNullable<ExportOptions['camera']>>, fr: ExportFraming): string {
  return `
const cam = { az: ${cam.azimuth}, el: ${cam.elevation}, dist: ${cam.distance} };
const target = ${JSON.stringify(fr.target)}, radius = ${fr.radius};
function basis() {
  const az = cam.az * Math.PI / 180, el = cam.el * Math.PI / 180;
  const dir = [Math.sin(az) * Math.cos(el), Math.sin(el), Math.cos(az) * Math.cos(el)];
  const eye = dir.map((d, i) => target[i] + d * cam.dist * radius);
  const fwd = dir.map((d) => -d);
  let right = [fwd[1] * 0 - fwd[2] * 1, fwd[2] * 0 - fwd[0] * 0, fwd[0] * 1 - fwd[1] * 0];
  const rl = Math.hypot(...right) || 1; right = right.map((v) => v / rl);
  const up = [right[1] * fwd[2] - right[2] * fwd[1], right[2] * fwd[0] - right[0] * fwd[2], right[0] * fwd[1] - right[1] * fwd[0]];
  const la = az + 0.7;
  const light = [Math.sin(la) * 0.57, 0.82, Math.cos(la) * 0.57];
  return { eye, fwd, right, up, light };
}
let dirty = true, drag = null;
canvas.addEventListener('pointerdown', (e) => { drag = { x: e.clientX, y: e.clientY }; canvas.setPointerCapture(e.pointerId); });
canvas.addEventListener('pointerup', () => { drag = null; });
canvas.addEventListener('pointermove', (e) => {
  if (!drag) return;
  cam.az -= (e.clientX - drag.x) * 0.4; cam.el = Math.max(-89, Math.min(89, cam.el + (e.clientY - drag.y) * 0.4));
  drag = { x: e.clientX, y: e.clientY }; dirty = true;
});
canvas.addEventListener('wheel', (e) => { e.preventDefault(); cam.dist = Math.max(0.6, Math.min(20, cam.dist * Math.exp(e.deltaY * 0.0015))); dirty = true; }, { passive: false });
new ResizeObserver(() => { dirty = true; }).observe(canvas);
function fit() {
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const w = Math.max(1, Math.round(canvas.clientWidth * dpr)), h = Math.max(1, Math.round(canvas.clientHeight * dpr));
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
}
`;
}

function htmlPage(title: string, body: string): string {
  return `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>${escapeHtml(title)}</title>
<style>
  html, body { margin: 0; height: 100%; background: #0b0c10; color: #ccd; font: 14px system-ui, sans-serif; }
  canvas { width: 100%; height: 100%; display: block; touch-action: none; cursor: grab; }
  #msg { position: fixed; left: 12px; bottom: 10px; opacity: 0.75; pointer-events: none; }
</style>
</head>
<body>
<canvas id="c"></canvas>
<div id="msg">${escapeHtml(title)}: drag to orbit, scroll to zoom</div>
${body}
</body>
</html>
`;
}

function webgpuHtml(title: string, wgsl: string, fr: ExportFraming, cam: Required<NonNullable<ExportOptions['camera']>>): string {
  return htmlPage(title, `<script type="module">
const WGSL = ${scriptString(wgsl)};
const canvas = document.getElementById('c'), msg = document.getElementById('msg');
window.__m2s = { ready: false, error: null, frames: 0 };
async function main() {
  if (!navigator.gpu) throw new Error('WebGPU is not available in this browser');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('no WebGPU adapter');
  const device = await adapter.requestDevice();
  const ctx = canvas.getContext('webgpu');
  const format = navigator.gpu.getPreferredCanvasFormat();
  ctx.configure({ device, format, alphaMode: 'opaque' });
  const module = device.createShaderModule({ code: WGSL });
  const info = await module.getCompilationInfo();
  const errs = info.messages.filter((m) => m.type === 'error');
  if (errs.length) throw new Error('shader: ' + errs.map((e) => e.lineNum + ': ' + e.message).join('\\n'));
  const pipeline = await device.createRenderPipelineAsync({
    layout: 'auto', vertex: { module, entryPoint: 'vs' }, fragment: { module, entryPoint: 'fs', targets: [{ format }] },
  });
  const ubo = device.createBuffer({ size: 80, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const bind = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: ubo } }] });
${orbitScript(cam, fr)}
  function frame() {
    if (dirty) {
      dirty = false;
      fit();
      const b = basis();
      const u = new Float32Array(20);
      u.set(b.eye, 0); u[3] = Math.tan(17.5 * Math.PI / 180);
      u.set(b.right, 4); u[7] = canvas.width / canvas.height;
      u.set(b.up, 8); u[11] = canvas.height;
      u.set(b.fwd, 12); u.set(b.light, 16);
      device.queue.writeBuffer(ubo, 0, u);
      const enc = device.createCommandEncoder();
      const pass = enc.beginRenderPass({ colorAttachments: [{ view: ctx.getCurrentTexture().createView(), loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }] });
      pass.setPipeline(pipeline); pass.setBindGroup(0, bind); pass.draw(3); pass.end();
      device.queue.submit([enc.finish()]);
      device.queue.onSubmittedWorkDone().then(() => { window.__m2s.frames++; window.__m2s.ready = true; });
    }
    requestAnimationFrame(frame);
  }
  frame();
}
main().catch((e) => { window.__m2s.error = String(e && e.message || e); msg.textContent = 'Error: ' + window.__m2s.error; });
</script>`);
}

function webgl2Html(title: string, frag: string, fr: ExportFraming, cam: Required<NonNullable<ExportOptions['camera']>>): string {
  return htmlPage(title, `<script>
const FRAG = ${scriptString(frag)};
const canvas = document.getElementById('c'), msg = document.getElementById('msg');
window.__m2s = { ready: false, error: null, frames: 0 };
try {
  const gl = canvas.getContext('webgl2');
  if (!gl) throw new Error('WebGL2 is not available');
  const sh = (type, src) => { const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s)); return s; };
  const prog = gl.createProgram();
  gl.attachShader(prog, sh(gl.VERTEX_SHADER, '#version 300 es\\nvoid main(){vec2 p=vec2(float((gl_VertexID<<1)&2),float(gl_VertexID&2));gl_Position=vec4(p*2.0-1.0,0.0,1.0);}'));
  gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, FRAG));
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
  const loc = (n) => gl.getUniformLocation(prog, n);
${orbitScript(cam, fr)}
  // Map the orbit camera onto Shadertoy's iMouse convention (x: azimuth, y: elevation).
  function frame() {
    if (dirty) {
      dirty = false;
      fit();
      gl.viewport(0, 0, canvas.width, canvas.height);
      gl.useProgram(prog);
      gl.uniform3f(loc('iResolution'), canvas.width, canvas.height, 1);
      gl.uniform1f(loc('iTime'), 0);
      const az = ((cam.az % 360) + 540) % 360 - 180;
      gl.uniform4f(loc('iMouse'), (az / 360 + 0.5) * canvas.width, (cam.el * Math.PI / 180 / 3 + 0.5) * canvas.height, 0, 0);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      window.__m2s.frames++; window.__m2s.ready = true;
    }
    requestAnimationFrame(frame);
  }
  frame();
} catch (e) { window.__m2s.error = String(e && e.message || e); msg.textContent = 'Error: ' + window.__m2s.error; }
</script>`);
}

/** Export a tree as shader source (see the file header for the targets). */
export function exportShader(tree: SdfNode, opts: ExportOptions): string {
  const { language, target } = opts;
  const cam = { azimuth: 35, elevation: 22, distance: 4, ...opts.camera };
  const title = opts.title ?? 'SDF model';
  if (target === 'function') {
    return compileSdf(tree, { language, owner: false, params: 'inline' }).source;
  }
  const c = compileSdf(tree, { language, owner: true, prim: false, params: 'inline' });
  const fr = exportFraming(c.plan, opts.bounds);
  if (language === 'glsl') {
    const header = `// ${title}: ${c.ownerCount} primitives, generated by mesh2sdf.\n// Shadertoy: paste into the Image tab. Drag to orbit (otherwise it spins).\n`;
    const toy = header + c.source + shadertoyMain(fr, cam);
    if (target === 'shadertoy') return toy;
    return webgl2Html(title, wrapShadertoyForWebGL2(toy), fr, cam);
  }
  if (target === 'shadertoy') throw new Error('shadertoy export is GLSL only');
  const wgsl = `// ${title}: ${c.ownerCount} primitives, generated by mesh2sdf.\n` + c.source + wgslViewer(fr);
  return webgpuHtml(title, wgsl, fr, cam);
}

/** Suggested file name / MIME type for an export. */
export function exportFileInfo(opts: Pick<ExportOptions, 'language' | 'target'>, base = 'sdf-model'): { name: string; mime: string } {
  if (opts.target === 'standalone-html') return { name: `${base}${opts.language === 'glsl' ? '-webgl2' : ''}.html`, mime: 'text/html' };
  if (opts.target === 'shadertoy') return { name: `${base}-shadertoy.glsl`, mime: 'text/plain' };
  return { name: `${base}.${opts.language}`, mime: 'text/plain' };
}
