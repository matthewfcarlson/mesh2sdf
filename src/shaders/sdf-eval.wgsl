// RPN SDF interpreter: each invocation evaluates the program at one voxel
// centre of a res^3 grid. Keep in sync with src/rpn/opcodes.ts (format),
// src/rpn/evaluate.ts and src/rpn/math.ts (reference semantics) and
// src/rpn/grid.ts (voxel layout: index = (z*res + y)*res + x, voxel centre =
// min + (i + 0.5) * voxel_size).
// Program: array<vec4f>, 2 vec4 per instruction: [op, p0, p1, p2], [p3, p4, p5, p6].

struct Params {
    grid_min: vec3f,
    voxel_size: f32,
    resolution: u32,
    instruction_count: u32,
    _pad0: u32,
    _pad1: u32,
}

const MAX_DEPTH: u32 = 16u;

const OP_END: u32 = 0u;
const OP_SPHERE: u32 = 1u;
const OP_BOX: u32 = 2u;
const OP_CYLINDER: u32 = 3u;
const OP_TORUS: u32 = 4u;
const OP_PLANE: u32 = 5u;
const OP_ROUND_BOX: u32 = 6u;
const OP_CAPSULE: u32 = 7u;
const OP_ELLIPSOID: u32 = 8u;
const OP_ROUND_CONE: u32 = 9u;
const OP_ROUND_CYLINDER: u32 = 10u;
const OP_UNION: u32 = 0x10u;
const OP_INTERSECT: u32 = 0x11u;
const OP_SUBTRACT: u32 = 0x12u;
const OP_SMOOTH_UNION: u32 = 0x13u;
const OP_SMOOTH_SUBTRACT: u32 = 0x14u;
const OP_TRANSLATE: u32 = 0x20u;
const OP_ROTATE: u32 = 0x21u;
const OP_SCALE: u32 = 0x22u;
const OP_POP_XFORM: u32 = 0x2fu;

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> program: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;

// Ellipsoid estimate k0 (k0 - 1) / k1 clamped to >= -min(r) (src/rpn/math.ts primEllipsoid).
fn ellipsoid_d(p: vec3f, r: vec3f) -> f32 {
    let u = p / r;
    let v = u / r;
    let k0 = length(u);
    let k1 = length(v);
    let m = -min(r.x, min(r.y, r.z));
    if (!(k1 > 0.0)) { return m; }
    return max(k0 * (k0 - 1.0) / k1, m);
}

fn capsule_d(p: vec3f, r: f32, hh: f32) -> f32 {
    return length(vec3f(p.x, max(abs(p.y) - hh, 0.0), p.z)) - r;
}

// Round cone on Y (src/rpn/math.ts primRoundCone): spheres r1 at y = -hh, r2 at +hh and their hull.
fn round_cone_d(p: vec3f, r1: f32, r2: f32, hh: f32) -> f32 {
    let h = 2.0 * hh;
    let x = length(p.xz);
    let y = p.y + hh;
    let b = (r1 - r2) / h;
    if (!(abs(b) < 1.0)) { return min(length(vec2f(x, y)) - r1, length(vec2f(x, y - h)) - r2); }
    let a = sqrt(1.0 - b * b);
    let k = a * y - b * x;
    if (k < 0.0) { return length(vec2f(x, y)) - r1; }
    if (k > a * h) { return length(vec2f(x, y - h)) - r2; }
    return a * x + b * y - r1;
}

fn smooth_min(a: f32, b: f32, k: f32) -> f32 {
    if (!(k > 0.0)) { return min(a, b); }
    let h = max(k - abs(a - b), 0.0) / k;
    return min(a, b) - h * h * k * 0.25;
}

// Rotate p by the inverse of unit quaternion q (xyz, w).
fn rotate_inv(p: vec3f, q: vec4f) -> vec3f {
    let c = vec3f(-q.x, -q.y, -q.z);
    let t = 2.0 * cross(c, p);
    return p + q.w * t + cross(c, t);
}

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
    let res = params.resolution;
    if (gid.x >= res || gid.y >= res || gid.z >= res) { return; }

    var p = params.grid_min + (vec3f(gid) + vec3f(0.5)) * params.voxel_size;

    var vs: array<f32, 16>;
    var vsp: u32 = 0u;
    var xp: array<vec3f, 16>;
    var xf: array<f32, 16>;
    var xsp: u32 = 0u;
    var bad = false;

    for (var i: u32 = 0u; i < params.instruction_count; i++) {
        let r0 = program[2u * i];
        let r1 = program[2u * i + 1u];
        let op = u32(r0.x + 0.5);
        if (op == OP_END) { break; }

        if (op >= OP_SPHERE && op <= OP_ROUND_CYLINDER) {
            if (vsp >= MAX_DEPTH) { bad = true; break; }
            var v = 0.0;
            if (op == OP_SPHERE) {
                v = length(p) - r0.y;
            } else if (op == OP_BOX) {
                let q = abs(p) - vec3f(r0.y, r0.z, r0.w);
                v = length(max(q, vec3f(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0);
            } else if (op == OP_CYLINDER) {
                let d = vec2f(length(p.xz) - r0.y, abs(p.y) - r0.z);
                v = min(max(d.x, d.y), 0.0) + length(max(d, vec2f(0.0)));
            } else if (op == OP_TORUS) {
                v = length(vec2f(length(p.xz) - r0.y, p.y)) - r0.z;
            } else if (op == OP_ROUND_BOX) {
                let q = abs(p) - vec3f(r0.y, r0.z, r0.w);
                v = length(max(q, vec3f(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0) - r1.x;
            } else if (op == OP_CAPSULE) {
                v = capsule_d(p, r0.y, r0.z);
            } else if (op == OP_ELLIPSOID) {
                v = ellipsoid_d(p, vec3f(r0.y, r0.z, r0.w));
            } else if (op == OP_ROUND_CONE) {
                v = round_cone_d(p, r0.y, r0.z, r0.w);
            } else if (op == OP_ROUND_CYLINDER) {
                let d = vec2f(length(p.xz) - r0.y, abs(p.y) - r0.z);
                v = min(max(d.x, d.y), 0.0) + length(max(d, vec2f(0.0))) - r0.w;
            } else {
                v = dot(p, vec3f(r0.y, r0.z, r0.w)) - r1.x;
            }
            vs[vsp] = v;
            vsp++;
        } else if (op >= OP_UNION && op <= OP_SMOOTH_SUBTRACT) {
            if (vsp < 2u) { bad = true; break; }
            let b = vs[vsp - 1u];
            let a = vs[vsp - 2u];
            vsp--;
            var v = 0.0;
            if (op == OP_UNION) { v = min(a, b); }
            else if (op == OP_INTERSECT) { v = max(a, b); }
            else if (op == OP_SUBTRACT) { v = max(a, -b); }
            else if (op == OP_SMOOTH_UNION) { v = smooth_min(a, b, r0.y); }
            else { v = -smooth_min(-a, b, r0.y); }
            vs[vsp - 1u] = v;
        } else if (op == OP_TRANSLATE || op == OP_ROTATE || op == OP_SCALE) {
            if (xsp >= MAX_DEPTH) { bad = true; break; }
            xp[xsp] = p;
            if (op == OP_TRANSLATE) {
                xf[xsp] = 1.0;
                p = p - vec3f(r0.y, r0.z, r0.w);
            } else if (op == OP_ROTATE) {
                xf[xsp] = 1.0;
                p = rotate_inv(p, vec4f(r0.y, r0.z, r0.w, r1.x));
            } else {
                xf[xsp] = r0.y;
                p = p / r0.y;
            }
            xsp++;
        } else if (op == OP_POP_XFORM) {
            if (xsp == 0u || vsp == 0u) { bad = true; break; }
            xsp--;
            p = xp[xsp];
            vs[vsp - 1u] = vs[vsp - 1u] * xf[xsp];
        } else {
            bad = true;
            break;
        }
    }

    if (vsp != 1u || xsp != 0u) { bad = true; }
    // Invalid programs yield NaN.
    var nan_bits: u32 = 0x7fc00000u; // runtime value: constant NaN is rejected by WGSL
    var result = bitcast<f32>(nan_bits);
    if (!bad) { result = vs[0]; }
    output[(gid.z * res + gid.y) * res + gid.x] = result;
}
