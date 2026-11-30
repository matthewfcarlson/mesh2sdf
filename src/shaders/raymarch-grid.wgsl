// Culling-grid builder for raymarch.wgsl (one thread per cell).
//
// Interval interpretation of the *flat* program (transforms folded into the
// leaves, values in world units; layout in src/viz/raymarch-cull.ts) over
// each cell of a uniform grid: writes the cell's instruction bitmask (the
// instructions that must be interpreted for points inside the cell;
// dominated operands are dropped) and the [lo, hi] bounds of the program's
// value over the cell. The algorithm, its invariants and the proof that the
// masked program is exact inside the cell are in src/viz/raymarch-cull.ts
// (cullCell is the float64 mirror of this kernel; keep both in sync, and
// prim_dist / smooth_min / flat_leaf in sync with raymarch.wgsl).

struct GridParams {
    grid_min: vec3f,
    cell: f32,
    res: u32,
    words: u32,
    length: u32,          // flat instructions
    grow_first: i32,      // grow-in range (primitive ordinals), -1 = none
    grow_last: i32,
    grow_amount: f32,
    margin: f32,          // float rounding slack for the pruning tests
    _pad: f32,
}

@group(0) @binding(0) var<uniform> g: GridParams;
@group(0) @binding(1) var<storage, read> flat: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> cells: array<vec2f>;
@group(0) @binding(3) var<storage, read_write> masks: array<u32>;

const MAX_DEPTH: u32 = 16u;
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

// Clear mask bits first..last (inclusive) of the cell starting at word `base`.
fn clear_range(base: u32, first: u32, last: u32) {
    let w0 = first >> 5u;
    let w1 = last >> 5u;
    for (var w = w0; w <= w1; w++) {
        var m = 0xffffffffu;
        if (w == w0) { m = m & ~((1u << (first & 31u)) - 1u); }
        if (w == w1 && (last & 31u) < 31u) { m = m & ((1u << ((last & 31u) + 1u)) - 1u); }
        masks[base + w] = masks[base + w] & ~m;
    }
}

fn fill_full(base: u32) {
    for (var w = 0u; w < g.words; w++) {
        let rem = g.length - min(g.length, w * 32u);
        var m = 0xffffffffu;
        if (rem < 32u) { m = (1u << rem) - 1u; }
        masks[base + w] = m;
    }
}

@compute @workgroup_size(64)
fn build(@builtin(global_invocation_id) gid: vec3u) {
    let n = g.res * g.res * g.res;
    let ci = gid.x;
    if (ci >= n) { return; }
    let base = ci * g.words;
    fill_full(base);
    let ix = ci % g.res;
    let iy = (ci / g.res) % g.res;
    let iz = ci / (g.res * g.res);
    let p = g.grid_min + (vec3f(f32(ix), f32(iy), f32(iz)) + vec3f(0.5)) * g.cell;
    let half_diag = 0.8660254 * g.cell;

    var lo: array<f32, 16>;
    var hi: array<f32, 16>;
    var st: array<u32, 16>;
    var vsp: u32 = 0u;
    var ok = true;

    for (var i: u32 = 0u; i < g.length; i++) {
        let r0 = flat[5u * i];
        let op = u32(r0.x + 0.5);
        if (op >= OP_SPHERE && op <= OP_ROUND_CYLINDER) {
            if (vsp >= MAX_DEPTH) { ok = false; break; }
            let r1 = flat[5u * i + 1u];
            let q = vec3f(dot(flat[5u * i + 2u].xyz, p) + flat[5u * i + 2u].w,
                          dot(flat[5u * i + 3u].xyz, p) + flat[5u * i + 3u].w,
                          dot(flat[5u * i + 4u].xyz, p) + flat[5u * i + 4u].w);
            let ord = i32(r1.z);
            var gs = 1.0;
            if (ord >= g.grow_first && ord <= g.grow_last) { gs = max(g.grow_amount, 1e-3); }
            let v = prim_dist(op, q / gs, r0, r1) * gs * r1.y;
            lo[vsp] = v - half_diag;
            hi[vsp] = v + half_diag;
            st[vsp] = i;
            vsp++;
        } else if (op >= OP_UNION && op <= OP_SMOOTH_SUBTRACT) {
            if (vsp < 2u) { ok = false; break; }
            let bl = lo[vsp - 1u];
            let bh = hi[vsp - 1u];
            let bs = st[vsp - 1u];
            vsp--;
            let t = vsp - 1u;
            let al = lo[t];
            let ah = hi[t];
            let as_ = st[t];
            var k = 0.0;
            if ((op == OP_SMOOTH_UNION || op == OP_SMOOTH_SUBTRACT) && r0.y > 0.0) { k = r0.y; }
            let m = g.margin;
            var drop_a = false;
            var drop_b = false;
            if (op == OP_UNION || op == OP_SMOOTH_UNION) {
                if (bl >= ah + k + m) { drop_b = true; } else if (al >= bh + k + m) { drop_a = true; }
            } else if (op == OP_INTERSECT) {
                if (al >= bh + m) { drop_b = true; } else if (bl >= ah + m) { drop_a = true; }
            } else if (al >= -bl + k + m) {
                drop_b = true;
            }
            if (drop_b) {
                clear_range(base, bs, i);
            } else if (drop_a) {
                clear_range(base, as_, bs - 1u);
                clear_range(base, i, i);
                lo[t] = bl;
                hi[t] = bh;
            } else if (op == OP_UNION) {
                lo[t] = min(al, bl); hi[t] = min(ah, bh);
            } else if (op == OP_INTERSECT) {
                lo[t] = max(al, bl); hi[t] = max(ah, bh);
            } else if (op == OP_SUBTRACT) {
                lo[t] = max(al, -bh); hi[t] = max(ah, -bl);
            } else if (op == OP_SMOOTH_UNION) {
                lo[t] = smooth_min(al, bl, r0.y); hi[t] = smooth_min(ah, bh, r0.y);
            } else {
                lo[t] = -smooth_min(-al, bh, r0.y); hi[t] = -smooth_min(-ah, bl, r0.y);
            }
        } else {
            ok = false;
            break;
        }
    }
    if (!ok || vsp != 1u) {
        fill_full(base);
        cells[ci] = vec2f(-3.0e38, 3.0e38);
        return;
    }
    cells[ci] = vec2f(lo[0], hi[0]);
}
