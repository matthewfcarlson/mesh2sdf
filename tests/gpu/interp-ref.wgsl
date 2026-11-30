// FROZEN reference: the RPN interpreter + probe of src/shaders/raymarch.wgsl at commit 4c444a0
// (lines 1-297), used by codegen.gpu.test.ts as the owner-semantics oracle for compiled shaders.
// raymarch.wgsl itself is evolving (culling grid); this copy pins the semantics the codegen matches.

// Sphere tracer for RPN SDF programs (src/viz/raymarch-view.ts).
//
// The interpreter `sdf()` duplicates sdf-eval.wgsl (same instruction layout,
// value stack + transform stack of MAX_DEPTH, same SMOOTH_* formulas, NaN for
// invalid programs) and additionally carries, per value-stack slot, the
// ordinal of the primitive ("owner") whose distance determines the value:
//   UNION / SMOOTH_UNION        owner of the smaller operand
//   INTERSECT                   owner of the larger operand
//   SUBTRACT / SMOOTH_SUBTRACT  a's owner if a >= -b, else b's (the cut face)
//   transforms                  preserve the owner
// Keep in sync with sdf-eval.wgsl and src/viz/raymarch-cpu.ts
// (evaluateWithOwner, the CPU mirror used for tests and picking).

struct Uniforms {
    cam_pos: vec3f,
    fov_scale: f32,          // tan(fov_y / 2)
    cam_right: vec3f,
    aspect: f32,
    cam_up: vec3f,
    instruction_count: u32,
    cam_fwd: vec3f,
    highlight: i32,          // primitive ordinal, -1 = none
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
    grow_prim: i32,          // primitive ordinal drawn scaled about its local origin, -1 = none
    grow_amount: f32,        // that scale, 0..1
    ghost_color: vec4f,      // rgb + opacity
    base_color: vec4f,       // rgb used when FLAG_PALETTE is off; a = dim amount for non-highlighted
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
const FLAG_XRAY: u32 = 64u;      // show the full highlighted primitive as an x-ray overlay
const FLAG_VALID: u32 = 128u;    // program present and structurally valid

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> program: array<vec4f>;

const MAX_DEPTH: u32 = 16u;
const NO_OWNER: u32 = 0xffffffffu;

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

fn rotate_inv(p: vec3f, q: vec4f) -> vec3f {
    let c = vec3f(-q.x, -q.y, -q.z);
    let t = 2.0 * cross(c, p);
    return p + q.w * t + cross(c, t);
}

fn nan_f32() -> f32 {
    var bits: u32 = 0x7fc00000u;
    return bitcast<f32>(bits);
}

struct Sample {
    d: f32,
    owner: u32,
    // Colour blend inside SMOOTH_* fillets: secondary owner and its weight (0..0.5).
    owner2: u32,
    blend: f32,
    // World distance to the highlighted primitive alone (1e9 if none).
    hd: f32,
}

// Primitive distance in its local frame (same formulas as sdf-eval.wgsl).
fn prim_dist(op: u32, p: vec3f, r0: vec4f, r1: vec4f) -> f32 {
    if (op == OP_SPHERE) {
        return length(p) - r0.y;
    } else if (op == OP_BOX) {
        let q = abs(p) - vec3f(r0.y, r0.z, r0.w);
        return length(max(q, vec3f(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0);
    } else if (op == OP_CYLINDER) {
        let d = vec2f(length(p.xz) - r0.y, abs(p.y) - r0.z);
        return min(max(d.x, d.y), 0.0) + length(max(d, vec2f(0.0)));
    } else if (op == OP_TORUS) {
        return length(vec2f(length(p.xz) - r0.y, p.y)) - r0.z;
    } else if (op == OP_ROUND_BOX) {
        let q = abs(p) - vec3f(r0.y, r0.z, r0.w);
        return length(max(q, vec3f(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0) - r1.x;
    } else if (op == OP_CAPSULE) {
        return length(vec3f(p.x, max(abs(p.y) - r0.z, 0.0), p.z)) - r0.y;
    } else if (op == OP_ELLIPSOID) {
        // k0 (k0 - 1) / k1 clamped to >= -min(r) (src/rpn/math.ts primEllipsoid)
        let r = vec3f(r0.y, r0.z, r0.w);
        let u = p / r;
        let k0 = length(u);
        let k1 = length(u / r);
        let m = -min(r.x, min(r.y, r.z));
        if (!(k1 > 0.0)) { return m; }
        return max(k0 * (k0 - 1.0) / k1, m);
    } else if (op == OP_ROUND_CONE) {
        return round_cone_d(p, r0.y, r0.z, r0.w);
    } else if (op == OP_ROUND_CYLINDER) {
        let d = vec2f(length(p.xz) - r0.y, abs(p.y) - r0.z);
        return min(max(d.x, d.y), 0.0) + length(max(d, vec2f(0.0))) - r0.w;
    }
    return dot(p, vec3f(r0.y, r0.z, r0.w)) - r1.x;
}

// Distance only: the same interpreter without owner / highlight tracking
// (fewer live arrays, used for marching, normals, shadows and AO).
// Must stay equivalent to sdf().d; the probe entry checks both.
fn sdf_d(p_world: vec3f) -> f32 {
    var p = p_world;
    var vs: array<f32, 16>;
    var vsp: u32 = 0u;
    var xp: array<vec3f, 16>;
    var xf: array<f32, 16>;
    var xsp: u32 = 0u;
    var leaf: i32 = 0;
    for (var i: u32 = 0u; i < u.instruction_count; i++) {
        let r0 = program[2u * i];
        let op = u32(r0.x + 0.5);
        if (op == OP_END) { break; }
        if (op >= OP_SPHERE && op <= OP_ROUND_CYLINDER) {
            if (vsp >= MAX_DEPTH) { return nan_f32(); }
            var gs = 1.0;
            if (leaf == u.grow_prim) { gs = max(u.grow_amount, 1e-3); }
            vs[vsp] = prim_dist(op, p / gs, r0, program[2u * i + 1u]) * gs;
            vsp++;
            leaf++;
        } else if (op >= OP_UNION && op <= OP_SMOOTH_SUBTRACT) {
            if (vsp < 2u) { return nan_f32(); }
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
            if (xsp >= MAX_DEPTH) { return nan_f32(); }
            xp[xsp] = p;
            if (op == OP_TRANSLATE) {
                xf[xsp] = 1.0;
                p = p - vec3f(r0.y, r0.z, r0.w);
            } else if (op == OP_ROTATE) {
                xf[xsp] = 1.0;
                p = rotate_inv(p, vec4f(r0.y, r0.z, r0.w, program[2u * i + 1u].x));
            } else {
                xf[xsp] = r0.y;
                p = p / r0.y;
            }
            xsp++;
        } else if (op == OP_POP_XFORM) {
            if (xsp == 0u || vsp == 0u) { return nan_f32(); }
            xsp--;
            p = xp[xsp];
            vs[vsp - 1u] = vs[vsp - 1u] * xf[xsp];
        } else {
            return nan_f32();
        }
    }
    if (vsp != 1u || xsp != 0u) { return nan_f32(); }
    return vs[0];
}

fn sdf(p_world: vec3f) -> Sample {
    var p = p_world;
    var vs: array<f32, 16>;
    var os: array<u32, 16>;
    var os2: array<u32, 16>;
    var ow: array<f32, 16>;
    var vsp: u32 = 0u;
    var xp: array<vec3f, 16>;
    var xf: array<f32, 16>;
    var xsp: u32 = 0u;
    var scale_acc = 1.0;
    var leaf: i32 = 0;
    var hd = 1e9;
    var bad = false;

    for (var i: u32 = 0u; i < u.instruction_count; i++) {
        let r0 = program[2u * i];
        let r1 = program[2u * i + 1u];
        let op = u32(r0.x + 0.5);
        if (op == OP_END) { break; }

        if (op >= OP_SPHERE && op <= OP_ROUND_CYLINDER) {
            if (vsp >= MAX_DEPTH) { bad = true; break; }
            // Grow-in animation: scale this primitive about its local origin.
            var gs = 1.0;
            if (leaf == u.grow_prim) { gs = max(u.grow_amount, 1e-3); }
            let v = prim_dist(op, p / gs, r0, r1) * gs;
            if (leaf == u.highlight) { hd = v * scale_acc; }
            vs[vsp] = v;
            os[vsp] = u32(leaf);
            os2[vsp] = u32(leaf);
            ow[vsp] = 0.0;
            vsp++;
            leaf++;
        } else if (op >= OP_UNION && op <= OP_SMOOTH_SUBTRACT) {
            if (vsp < 2u) { bad = true; break; }
            let b = vs[vsp - 1u];
            let a = vs[vsp - 2u];
            let ob = os[vsp - 1u];
            let oa = os[vsp - 2u];
            vsp--;
            var v = 0.0;
            var take_b = false;
            var gap = 1e30; // |difference| of the operands for smooth blending
            if (op == OP_UNION) { v = min(a, b); take_b = b < a; }
            else if (op == OP_INTERSECT) { v = max(a, b); take_b = b > a; }
            else if (op == OP_SUBTRACT) { v = max(a, -b); take_b = -b > a; }
            else if (op == OP_SMOOTH_UNION) { v = smooth_min(a, b, r0.y); take_b = b < a; gap = abs(a - b); }
            else { v = -smooth_min(-a, b, r0.y); take_b = -b > a; gap = abs(a + b); }
            let wi = select(vsp - 1u, vsp, take_b);   // winner slot (vsp is the popped b)
            let li = select(vsp, vsp - 1u, take_b);   // loser slot
            var o2 = os2[wi];
            var w = ow[wi];
            if (gap < 1e30 && r0.y > 0.0) {
                let h = max(r0.y - gap, 0.0) / r0.y;
                if (h > 0.0) { o2 = os[li]; w = 0.5 * smoothstep(0.5, 1.0, h); }
            }
            vs[vsp - 1u] = v;
            os[vsp - 1u] = os[wi];
            os2[vsp - 1u] = o2;
            ow[vsp - 1u] = w;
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
                scale_acc = scale_acc * r0.y;
            }
            xsp++;
        } else if (op == OP_POP_XFORM) {
            if (xsp == 0u || vsp == 0u) { bad = true; break; }
            xsp--;
            p = xp[xsp];
            vs[vsp - 1u] = vs[vsp - 1u] * xf[xsp];
            scale_acc = scale_acc / xf[xsp];
        } else {
            bad = true;
            break;
        }
    }

    if (vsp != 1u || xsp != 0u) { bad = true; }
    var s: Sample;
    s.hd = hd;
    if (bad) {
        s.d = nan_f32();
        s.owner = NO_OWNER;
        s.owner2 = NO_OWNER;
        s.blend = 0.0;
    } else {
        s.d = vs[0];
        s.owner = os[0];
        s.owner2 = os2[0];
        s.blend = ow[0];
    }
    return s;
}

// ---------------------------------------------------------------- probe
// Compute entry used by tests: evaluates sdf() (and sdf_d in w) at arbitrary points.
@group(0) @binding(3) var<storage, read> probe_in: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> probe_out: array<vec4f>;

@compute @workgroup_size(64)
fn probe(@builtin(global_invocation_id) gid: vec3u) {
    if (gid.x >= arrayLength(&probe_in)) { return; }
    let s = sdf(probe_in[gid.x].xyz);
    var owner = -1.0;
    if (s.owner != NO_OWNER) { owner = f32(s.owner); }
    probe_out[gid.x] = vec4f(s.d, owner, s.hd, sdf_d(probe_in[gid.x].xyz));
}
