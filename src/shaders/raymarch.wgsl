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
//
// Spatial culling: raymarch-grid.wgsl builds a uniform grid over the clip
// box whose cells hold the bitmask of instructions that can affect the value
// inside the cell (dominated operands dropped) plus [lo, hi] bounds; the
// interpreters walk only the masked instructions (exact, see
// src/viz/raymarch-cull.ts) and distance-only queries in far cells
// (lo >= far_t) return lo. Primitive ordinals come from leaf_ord (the masked
// walk skips leaves, so they cannot be counted on the fly).

struct Uniforms {
    cam_pos: vec3f,
    fov_scale: f32,          // tan(fov_y / 2)
    cam_right: vec3f,
    aspect: f32,
    cam_up: vec3f,
    instruction_count: u32,
    cam_fwd: vec3f,
    highlight: i32,          // first highlighted primitive ordinal, -1 = none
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
    grid_min: vec3f,         // culling grid (raymarch-grid.wgsl); grid_res 0 = off
    grid_cell: f32,
    grid_res: u32,
    grid_words: u32,         // mask words per cell
    far_t: f32,              // distance-only queries return the cell bound when lo >= far_t
    hl_last: i32,            // highlighted primitives: highlight..hl_last
    grow_last: i32,          // grown primitives: grow_prim..grow_last
    hl_offset: u32,          // highlight program: instructions hl_offset .. hl_offset + hl_count
    hl_count: u32,
    flat_count: u32,         // flat program instructions (0 = use the raw program)
}

const FLAG_GROUND: u32 = 1u;
const FLAG_SHADOWS: u32 = 2u;
const FLAG_AO: u32 = 4u;
const FLAG_EDGES: u32 = 8u;
const FLAG_GHOST: u32 = 16u;
const FLAG_PALETTE: u32 = 32u;
const FLAG_XRAY: u32 = 64u;      // show the full highlighted primitive as an x-ray overlay
const FLAG_VALID: u32 = 128u;    // program present and structurally valid
const FLAG_DEBUG_HITS: u32 = 256u; // output hit / owner instead of shading (tests, benchmarks)

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> program: array<vec4f>;
@group(0) @binding(5) var<storage, read> leaf_ord: array<u32>;   // primitive ordinal per instruction
@group(0) @binding(6) var<storage, read> cells: array<vec2f>;    // culling grid: [lo, hi] per cell
@group(0) @binding(7) var<storage, read> masks: array<u32>;      // culling grid: flat-instruction bitmask per cell
@group(0) @binding(8) var<storage, read> flat: array<vec4f>;     // flat program (raymarch-cull.ts), 5 vec4 per instruction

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

// ---------------------------------------------------------------- instruction sources
// The interpreters walk an instruction source: a contiguous range (the whole
// program, or the highlight program appended after it) or a culling-grid
// cell's bitmask (raymarch-grid.wgsl; see src/viz/raymarch-cull.ts for why
// interpreting only the kept instructions is exact inside the cell).
const DONE: u32 = 0xffffffffu;

struct Iter {
    idx: u32,
    end: u32,
    base: u32,
    word: u32,
    bits: u32,
    masked: bool,
}

fn iter_range(a: u32, b: u32) -> Iter {
    return Iter(a, b, 0u, 0u, 0u, false);
}

fn iter_cell(ci: u32) -> Iter {
    let base = ci * u.grid_words;
    return Iter(0u, u.grid_words, base, 0u, masks[base], true);
}

fn iter_next(it: ptr<function, Iter>) -> u32 {
    if (!(*it).masked) {
        let i = (*it).idx;
        if (i >= (*it).end) { return DONE; }
        (*it).idx = i + 1u;
        return i;
    }
    loop {
        let b = (*it).bits;
        if (b != 0u) {
            (*it).bits = b & (b - 1u);
            return (*it).word * 32u + countTrailingZeros(b);
        }
        (*it).word = (*it).word + 1u;
        if ((*it).word >= (*it).end) { return DONE; }
        (*it).bits = masks[(*it).base + (*it).word];
    }
}

// Culling-grid cell containing p, or -1 (outside the grid / culling off).
fn cell_of(p: vec3f) -> i32 {
    if (u.grid_res == 0u) { return -1; }
    let g = (p - u.grid_min) / u.grid_cell;
    let r = f32(u.grid_res);
    if (any(g < vec3f(0.0)) || any(g >= vec3f(r))) { return -1; }
    let c = vec3u(g);
    return i32(c.x + u.grid_res * (c.y + u.grid_res * c.z));
}

fn grow_scale(leaf: u32) -> f32 {
    if (u.grow_prim >= 0 && leaf >= u32(u.grow_prim) && i32(leaf) <= u.grow_last) { return max(u.grow_amount, 1e-3); }
    return 1.0;
}

fn in_highlight(owner: u32) -> bool {
    return u.highlight >= 0 && owner != NO_OWNER && owner >= u32(u.highlight) && i32(owner) <= u.hl_last;
}

// Distance only: the interpreter without owner tracking (fewer live arrays;
// used for marching, normals, shadows and AO). Must stay equivalent to
// run_s().d; the probe entry checks both.
fn run_d(p_world: vec3f, it: ptr<function, Iter>) -> f32 {
    var p = p_world;
    var vs: array<f32, 16>;
    var vsp: u32 = 0u;
    var xp: array<vec3f, 16>;
    var xf: array<f32, 16>;
    var xsp: u32 = 0u;
    loop {
        let i = iter_next(it);
        if (i == DONE) { break; }
        let r0 = program[2u * i];
        let op = u32(r0.x + 0.5);
        if (op == OP_END) { break; }
        if (op >= OP_SPHERE && op <= OP_ROUND_CYLINDER) {
            if (vsp >= MAX_DEPTH) { return nan_f32(); }
            let gs = grow_scale(leaf_ord[i]);
            vs[vsp] = prim_dist(op, p / gs, r0, program[2u * i + 1u]) * gs;
            vsp++;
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

// ---------------------------------------------------------------- flat programs
// Transforms folded into the leaves (affine rows in v2..v4, scale in v1.y),
// values in world units, smooth widths pre-scaled; see raymarch-cull.ts.
fn flat_leaf(i: u32, p: vec3f) -> f32 {
    let r0 = flat[5u * i];
    let r1 = flat[5u * i + 1u];
    let a = flat[5u * i + 2u];
    let b = flat[5u * i + 3u];
    let c = flat[5u * i + 4u];
    let q = vec3f(dot(a.xyz, p) + a.w, dot(b.xyz, p) + b.w, dot(c.xyz, p) + c.w);
    let gs = grow_scale(u32(r1.z));
    return prim_dist(u32(r0.x + 0.5), q / gs, r0, r1) * gs * r1.y;
}

fn run_fd(p: vec3f, it: ptr<function, Iter>) -> f32 {
    var vs: array<f32, 16>;
    var vsp: u32 = 0u;
    loop {
        let i = iter_next(it);
        if (i == DONE) { break; }
        let r0 = flat[5u * i];
        let op = u32(r0.x + 0.5);
        if (op <= OP_ROUND_CYLINDER) {
            vs[min(vsp, MAX_DEPTH - 1u)] = flat_leaf(i, p);
            vsp++;
        } else {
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
        }
    }
    return vs[0];
}

fn run_fs(p: vec3f, it: ptr<function, Iter>) -> Sample {
    var vs: array<f32, 16>;
    var os: array<u32, 16>;
    var os2: array<u32, 16>;
    var ow: array<f32, 16>;
    var vsp: u32 = 0u;
    loop {
        let i = iter_next(it);
        if (i == DONE) { break; }
        let r0 = flat[5u * i];
        let op = u32(r0.x + 0.5);
        if (op <= OP_ROUND_CYLINDER) {
            let j = min(vsp, MAX_DEPTH - 1u);
            let leaf = u32(flat[5u * i + 1u].z);
            vs[j] = flat_leaf(i, p);
            os[j] = leaf;
            os2[j] = leaf;
            ow[j] = 0.0;
            vsp++;
        } else {
            let b = vs[vsp - 1u];
            let a = vs[vsp - 2u];
            vsp--;
            var v = 0.0;
            var take_b = false;
            var gap = 1e30;
            if (op == OP_UNION) { v = min(a, b); take_b = b < a; }
            else if (op == OP_INTERSECT) { v = max(a, b); take_b = b > a; }
            else if (op == OP_SUBTRACT) { v = max(a, -b); take_b = -b > a; }
            else if (op == OP_SMOOTH_UNION) { v = smooth_min(a, b, r0.y); take_b = b < a; gap = abs(a - b); }
            else { v = -smooth_min(-a, b, r0.y); take_b = -b > a; gap = abs(a + b); }
            let wi = select(vsp - 1u, vsp, take_b);
            let li = select(vsp, vsp - 1u, take_b);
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
        }
    }
    var s: Sample;
    s.d = vs[0];
    s.owner = os[0];
    s.owner2 = os2[0];
    s.blend = ow[0];
    return s;
}

// Program distance. Flat programs (validated on the CPU) use the culling
// grid when present; in far cells (lo >= far_t) the cell's lower bound is
// returned. Other programs run the raw interpreter over the whole program.
fn sdf_d(p: vec3f) -> f32 {
    var it: Iter;
    if (u.flat_count > 0u) {
        let ci = cell_of(p);
        if (ci >= 0) {
            let b = cells[ci];
            if (b.x >= u.far_t) { return b.x; }
            it = iter_cell(u32(ci));
        } else {
            it = iter_range(0u, u.flat_count);
        }
        return run_fd(p, &it);
    }
    it = iter_range(0u, u.instruction_count);
    return run_d(p, &it);
}

fn run_s(p_world: vec3f, it: ptr<function, Iter>) -> Sample {
    var p = p_world;
    var vs: array<f32, 16>;
    var os: array<u32, 16>;
    var os2: array<u32, 16>;
    var ow: array<f32, 16>;
    var vsp: u32 = 0u;
    var xp: array<vec3f, 16>;
    var xf: array<f32, 16>;
    var xsp: u32 = 0u;
    var bad = false;

    loop {
        let i = iter_next(it);
        if (i == DONE) { break; }
        let r0 = program[2u * i];
        let r1 = program[2u * i + 1u];
        let op = u32(r0.x + 0.5);
        if (op == OP_END) { break; }

        if (op >= OP_SPHERE && op <= OP_ROUND_CYLINDER) {
            if (vsp >= MAX_DEPTH) { bad = true; break; }
            // Grow-in animation: scale this primitive about its local origin.
            let leaf = leaf_ord[i];
            let gs = grow_scale(leaf);
            vs[vsp] = prim_dist(op, p / gs, r0, r1) * gs;
            os[vsp] = leaf;
            os2[vsp] = leaf;
            ow[vsp] = 0.0;
            vsp++;
        } else if (op >= OP_UNION && op <= OP_SMOOTH_SUBTRACT) {
            if (vsp < 2u) { bad = true; break; }
            let b = vs[vsp - 1u];
            let a = vs[vsp - 2u];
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
    var s: Sample;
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

// Program value with owner tracking (exact: culled cells use their mask, never the far bound).
fn sdf(p: vec3f) -> Sample {
    var it: Iter;
    if (u.flat_count > 0u) {
        let ci = cell_of(p);
        if (ci >= 0) { it = iter_cell(u32(ci)); } else { it = iter_range(0u, u.flat_count); }
        return run_fs(p, &it);
    }
    it = iter_range(0u, u.instruction_count);
    return run_s(p, &it);
}

// The highlighted primitive(s) alone (highlight program appended after the main program).
fn hl_sdf(p: vec3f) -> Sample {
    if (u.hl_count == 0u) {
        var s: Sample;
        s.d = 1e9;
        s.owner = NO_OWNER;
        s.owner2 = NO_OWNER;
        s.blend = 0.0;
        return s;
    }
    var it = iter_range(u.hl_offset, u.hl_offset + u.hl_count);
    return run_s(p, &it);
}

// ---------------------------------------------------------------- probe
// Compute entry used by tests: evaluates sdf() (and sdf_d in w) at arbitrary points.
@group(0) @binding(3) var<storage, read> probe_in: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> probe_out: array<vec4f>;

@compute @workgroup_size(64)
fn probe(@builtin(global_invocation_id) gid: vec3u) {
    if (gid.x >= arrayLength(&probe_in)) { return; }
    let q = probe_in[gid.x].xyz;
    let s = sdf(q);
    var owner = -1.0;
    if (s.owner != NO_OWNER) { owner = f32(s.owner); }
    probe_out[gid.x] = vec4f(s.d, owner, hl_sdf(q).d, sdf_d(q));
}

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
    if (mode == 1u) { return hl_sdf(p).d; }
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
        m.owner = hl_sdf(ro + rd * m.t).owner;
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
    if (u.highlight >= 0 && !in_highlight(owner)) { return u.base_color.a; }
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
    if ((u.flags & FLAG_DEBUG_HITS) != 0u) {
        var o = 0xffffu;
        if (m.hit && m.owner != NO_OWNER) { o = min(m.owner, 0xfffeu); }
        return vec4f(select(0.0, 1.0, m.hit), f32(o & 255u) / 255.0, f32(o >> 8u) / 255.0, 1.0);
    }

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
        if (hm.hit && (!m.hit || hm.t < m.t - u.scene_radius * 0.002 || !in_highlight(m.owner))) {
            let hp = ro + rd * hm.t;
            let hn = normal_at(hp, u.scene_radius * 5e-4, 1u);
            let rim = pow(1.0 - clamp(abs(dot(hn, rd)), 0.0, 1.0), 2.0);
            let hc = primitive_color(hm.owner);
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
