// Compute signed distance field from a triangle mesh.
// Each thread computes the distance for one voxel.
//
// Distance: exact closest point on each triangle (Ericson, "Real-Time
// Collision Detection", 5.1.5) with a segment fallback for degenerate
// triangles. Sign (uniforms.sign_mode): either the angle-weighted
// pseudonormal of the closest feature (Baerentzen & Aanaes 2005), precomputed
// on the CPU (src/sdf/pseudonormals.ts), or the generalized winding number
// (Jacobson et al. 2013; src/sdf/winding-number.ts), which is robust to holes.
// Keep in sync with src/sdf/cpu-distance-field.ts.
//
// Acceleration (uniforms.use_bvh): brute force over all triangles, or a
// triangle BVH (src/sdf/bvh.ts, packed by src/sdf/gpu-bvh.ts) traversed with
// a fixed-size stack: branch and bound on squared point-box distance, near
// child first, ties to the lowest triangle index, so the result equals the
// brute-force scan. In winding mode the BVH path uses the hierarchical dipole
// approximation (bvhWindingNumber) unless uniforms.exact_winding is set. If a
// traversal would overflow the stack, that voxel falls back to brute force.
//
// Output layout: r32float with the signed distance in r (default), or, in the
// variant built by distanceShaderSource(true) (src/sdf/distance-field.ts),
// rgba32float with xyz = unit gradient of the signed distance
// (sign * (p - closest) / |p - closest|; the closest feature's pseudonormal
// when the voxel centre is within surface_eps of the surface) and
// w = signed distance.

struct Uniforms {
    volume_min: vec3f,
    _pad0: f32,
    volume_max: vec3f,
    _pad1: f32,
    resolution: f32,
    triangle_count: f32,
    sign_mode: f32,
    // Distance at or below which the normal falls back to the pseudonormal
    surface_eps: f32,
    // 1 = BVH traversal, 0 = brute force
    use_bvh: f32,
    // Dipole far-field ratio (WINDING_BETA in src/sdf/bvh.ts)
    winding_beta: f32,
    // 1 = exact O(T) winding number even with the BVH
    exact_winding: f32,
    _pad2: f32,
}

// Replaced with `true` (together with the storage format) by
// distanceShaderSource(true). Keep this exact spelling.
const WITH_NORMALS: bool = false;

// Feature ids; must match TriangleFeature in src/sdf/pseudonormals.ts.
const FEATURE_FACE: u32 = 0u;
const FEATURE_EDGE01: u32 = 1u;
const FEATURE_EDGE12: u32 = 2u;
const FEATURE_EDGE20: u32 = 3u;
const FEATURE_VERTEX0: u32 = 4u;
const FEATURE_VERTEX1: u32 = 5u;
const FEATURE_VERTEX2: u32 = 6u;
const NORMALS_PER_TRIANGLE: u32 = 7u;

// Must match SIGN_MODE_ID in src/sdf/winding-number.ts.
const SIGN_MODE_PSEUDONORMAL: u32 = 0u;
const SIGN_MODE_WINDING: u32 = 1u;

// Must match WINDING_VERTEX_EPS in src/sdf/winding-number.ts.
const WINDING_VERTEX_EPS: f32 = 1e-20;
const INV_4PI: f32 = 0.07957747154594767;

// Must match DEGENERATE_EPS in src/sdf/cpu-distance-field.ts.
const DEGENERATE_EPS: f32 = 1e-12;

// Must match GPU_BVH_STACK_SIZE in src/sdf/gpu-bvh.ts.
const BVH_STACK_SIZE: u32 = 64u;
// Relative slack so f32 rounding never prunes a box whose true distance
// equals the current best (keeps ties identical to brute force).
const BVH_PRUNE_SLACK: f32 = 1.0001;

@group(0) @binding(0) var<uniform> uniforms: Uniforms;
@group(0) @binding(1) var<storage, read> vertices: array<f32>;
@group(0) @binding(2) var<storage, read> indices: array<u32>;
@group(0) @binding(3) var output: texture_storage_3d<r32float, write>;
// NORMALS_PER_TRIANGLE pseudonormals per triangle, indexed by feature id.
@group(0) @binding(4) var<storage, read> tri_normals: array<vec4f>;

// BVH (layouts documented in src/sdf/gpu-bvh.ts). Leaf: a = start into
// bvh_order, b = count > 0. Internal: a = right child, b = 0, left = node + 1.
struct BvhNode {
    bmin: vec3f,
    a: u32,
    bmax: vec3f,
    b: u32,
}
struct WindingNode {
    normal: vec3f,
    radius: f32,
    center: vec3f,
    _pad: f32,
}
@group(0) @binding(5) var<storage, read> bvh_nodes: array<BvhNode>;
@group(0) @binding(6) var<storage, read> bvh_wnodes: array<WindingNode>;
@group(0) @binding(7) var<storage, read> bvh_order: array<u32>;

struct ClosestPoint {
    point: vec3f,
    feature: u32,
}

struct Closest {
    dist_sq: f32,
    tri: u32,
    point: vec3f,
    feature: u32,
}

// Get vertex position from flat vertex array
fn get_vertex(idx: u32) -> vec3f {
    let base = idx * 3u;
    return vec3f(vertices[base], vertices[base + 1u], vertices[base + 2u]);
}

// Get triangle vertices by triangle index
fn get_triangle(tri_idx: u32) -> array<vec3f, 3> {
    let base = tri_idx * 3u;
    let i0 = indices[base];
    let i1 = indices[base + 1u];
    let i2 = indices[base + 2u];
    return array<vec3f, 3>(get_vertex(i0), get_vertex(i1), get_vertex(i2));
}

fn dist_sq(a: vec3f, b: vec3f) -> f32 {
    let d = a - b;
    return dot(d, d);
}

// Closest point on segment a-b, classified as edge or endpoint vertex.
fn closest_on_segment(p: vec3f, a: vec3f, b: vec3f, edge: u32, va: u32, vb: u32) -> ClosestPoint {
    let ab = b - a;
    let len2 = dot(ab, ab);
    var t = 0.0;
    if len2 > 0.0 {
        t = clamp(dot(p - a, ab) / len2, 0.0, 1.0);
    }
    var feature = edge;
    if t <= 0.0 {
        feature = va;
    } else if t >= 1.0 {
        feature = vb;
    }
    return ClosestPoint(a + ab * t, feature);
}

// Closest point on a zero-area triangle: nearest point on its three edges.
fn closest_point_degenerate(p: vec3f, a: vec3f, b: vec3f, c: vec3f) -> ClosestPoint {
    var best = closest_on_segment(p, a, b, FEATURE_EDGE01, FEATURE_VERTEX0, FEATURE_VERTEX1);
    var best_d = dist_sq(p, best.point);
    let r1 = closest_on_segment(p, b, c, FEATURE_EDGE12, FEATURE_VERTEX1, FEATURE_VERTEX2);
    let d1 = dist_sq(p, r1.point);
    if d1 < best_d {
        best = r1;
        best_d = d1;
    }
    let r2 = closest_on_segment(p, c, a, FEATURE_EDGE20, FEATURE_VERTEX2, FEATURE_VERTEX0);
    if dist_sq(p, r2.point) < best_d {
        best = r2;
    }
    return best;
}

// Exact closest point on triangle (a, b, c) to p and the feature region hit.
fn closest_point_on_triangle(p: vec3f, a: vec3f, b: vec3f, c: vec3f) -> ClosestPoint {
    let ab = b - a;
    let ac = c - a;
    let bc = c - b;

    let n = cross(ab, ac);
    let max_len2 = max(dot(ab, ab), max(dot(ac, ac), dot(bc, bc)));
    if dot(n, n) <= DEGENERATE_EPS * max_len2 * max_len2 {
        return closest_point_degenerate(p, a, b, c);
    }

    let ap = p - a;
    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return ClosestPoint(a, FEATURE_VERTEX0);
    }

    let bp = p - b;
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return ClosestPoint(b, FEATURE_VERTEX1);
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return ClosestPoint(a + ab * v, FEATURE_EDGE01);
    }

    let cp = p - c;
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return ClosestPoint(c, FEATURE_VERTEX2);
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return ClosestPoint(a + ac * w, FEATURE_EDGE20);
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return ClosestPoint(b + bc * w, FEATURE_EDGE12);
    }

    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    return ClosestPoint(a + ab * v + ac * w, FEATURE_FACE);
}

// Signed solid angle of triangle (a, b, c) seen from p (Van Oosterom &
// Strackee), using unit vectors so all terms are O(1) in f32. Returns 0 when
// p coincides with a vertex (solid angle undefined; p is on the surface).
fn triangle_solid_angle(p: vec3f, a: vec3f, b: vec3f, c: vec3f) -> f32 {
    let da = a - p;
    let db = b - p;
    let dc = c - p;
    let la2 = dot(da, da);
    let lb2 = dot(db, db);
    let lc2 = dot(dc, dc);
    if la2 <= WINDING_VERTEX_EPS || lb2 <= WINDING_VERTEX_EPS || lc2 <= WINDING_VERTEX_EPS {
        return 0.0;
    }
    let u = da * inverseSqrt(la2);
    let v = db * inverseSqrt(lb2);
    let w = dc * inverseSqrt(lc2);
    let num = dot(u, cross(v, w));
    let den = 1.0 + dot(u, v) + dot(v, w) + dot(w, u);
    if num == 0.0 && den == 0.0 {
        return 0.0;
    }
    return 2.0 * atan2(num, den);
}

fn tri_closest(p: vec3f, t: u32) -> ClosestPoint {
    let tri = get_triangle(t);
    return closest_point_on_triangle(p, tri[0], tri[1], tri[2]);
}

fn tri_solid_angle(p: vec3f, t: u32) -> f32 {
    let tri = get_triangle(t);
    return triangle_solid_angle(p, tri[0], tri[1], tri[2]);
}

// Forward scan, strict `<`: ties go to the lowest triangle index.
fn closest_brute(p: vec3f) -> Closest {
    var best = Closest(3.4e38, 0u, p, FEATURE_FACE);
    let tri_count = u32(uniforms.triangle_count);
    for (var i = 0u; i < tri_count; i++) {
        let r = tri_closest(p, i);
        let d = dist_sq(p, r.point);
        if d < best.dist_sq {
            best = Closest(d, i, r.point, r.feature);
        }
    }
    return best;
}

// Squared distance from p to a node's box (0 inside).
fn box_dist_sq(p: vec3f, n: u32) -> f32 {
    let e = max(max(bvh_nodes[n].bmin - p, p - bvh_nodes[n].bmax), vec3f(0.0));
    return dot(e, e);
}

// Same result as closest_brute (see bvhClosestTriangle in src/sdf/bvh.ts).
fn closest_bvh(p: vec3f) -> Closest {
    var best = Closest(3.4e38, 0u, p, FEATURE_FACE);
    var stack: array<u32, BVH_STACK_SIZE>;
    stack[0] = 0u;
    var sp = 1u;
    var overflow = false;
    while sp > 0u {
        sp -= 1u;
        let n = stack[sp];
        let bound = best.dist_sq * BVH_PRUNE_SLACK;
        if box_dist_sq(p, n) > bound {
            continue;
        }
        let a = bvh_nodes[n].a;
        let c = bvh_nodes[n].b;
        if c > 0u {
            for (var i = a; i < a + c; i++) {
                let t = bvh_order[i];
                let r = tri_closest(p, t);
                let d = dist_sq(p, r.point);
                if d < best.dist_sq || (d == best.dist_sq && t < best.tri) {
                    best = Closest(d, t, r.point, r.feature);
                }
            }
        } else {
            if sp + 2u > BVH_STACK_SIZE {
                overflow = true;
                break;
            }
            let l = n + 1u;
            let dl = box_dist_sq(p, l);
            let dr = box_dist_sq(p, a);
            // Push the far child first so the near one is popped first.
            var near = l;
            var far = a;
            var dn = dl;
            var df = dr;
            if dl > dr {
                near = a;
                far = l;
                dn = dr;
                df = dl;
            }
            if df <= bound {
                stack[sp] = far;
                sp += 1u;
            }
            if dn <= bound {
                stack[sp] = near;
                sp += 1u;
            }
        }
    }
    if overflow {
        return closest_brute(p);
    }
    return best;
}

// Sum of triangle solid angles (exact, O(T)).
fn winding_exact(p: vec3f) -> f32 {
    var sum = 0.0;
    let tri_count = u32(uniforms.triangle_count);
    for (var i = 0u; i < tri_count; i++) {
        sum += tri_solid_angle(p, i);
    }
    return sum;
}

// Hierarchical solid-angle sum (see bvhWindingNumber in src/sdf/bvh.ts):
// nodes whose bounding sphere is farther than beta * radius contribute the
// dipole term N . (c - p) / |c - p|^3.
fn winding_bvh(p: vec3f) -> f32 {
    var sum = 0.0;
    let beta2 = uniforms.winding_beta * uniforms.winding_beta;
    var stack: array<u32, BVH_STACK_SIZE>;
    stack[0] = 0u;
    var sp = 1u;
    var overflow = false;
    while sp > 0u {
        sp -= 1u;
        let n = stack[sp];
        let w = bvh_wnodes[n];
        let dv = w.center - p;
        let d2 = dot(dv, dv);
        if d2 > beta2 * w.radius * w.radius {
            sum += dot(w.normal, dv) / (d2 * sqrt(d2));
            continue;
        }
        let a = bvh_nodes[n].a;
        let c = bvh_nodes[n].b;
        if c > 0u {
            for (var i = a; i < a + c; i++) {
                sum += tri_solid_angle(p, bvh_order[i]);
            }
        } else {
            if sp + 2u > BVH_STACK_SIZE {
                overflow = true;
                break;
            }
            stack[sp] = n + 1u;
            stack[sp + 1u] = a;
            sp += 2u;
        }
    }
    if overflow {
        return winding_exact(p);
    }
    return sum;
}

// 4x4x4 = 64 invocations: within WebGPU's default limit of 256
// (8x8x8 = 512 fails pipeline creation on default device limits).
// Must match WORKGROUP_SIZE in src/sdf/distance-field.ts.
@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
    let resolution = u32(uniforms.resolution);

    // Check bounds
    if gid.x >= resolution || gid.y >= resolution || gid.z >= resolution {
        return;
    }

    // Compute world position for this voxel (center of voxel)
    let voxel_size = (uniforms.volume_max - uniforms.volume_min) / uniforms.resolution;
    let p = uniforms.volume_min + (vec3f(gid) + 0.5) * voxel_size;

    let sign_mode = u32(uniforms.sign_mode);
    let use_bvh = uniforms.use_bvh > 0.5;
    var best: Closest;
    if use_bvh {
        best = closest_bvh(p);
    } else {
        best = closest_brute(p);
    }
    var solid_angle_sum = 0.0;
    if sign_mode == SIGN_MODE_WINDING {
        if use_bvh && uniforms.exact_winding < 0.5 {
            solid_angle_sum = winding_bvh(p);
        } else {
            solid_angle_sum = winding_exact(p);
        }
    }
    let min_dist_sq = best.dist_sq;
    let closest_tri = best.tri;
    let closest_point = best.point;
    let closest_feature = best.feature;

    // Angle-weighted pseudonormal of the closest feature
    let pn = tri_normals[closest_tri * NORMALS_PER_TRIANGLE + closest_feature].xyz;
    var inside = false;
    if sign_mode == SIGN_MODE_WINDING {
        // Generalized winding number: inside when w > 0.5
        inside = solid_angle_sum * INV_4PI > 0.5;
    } else {
        inside = dot(p - closest_point, pn) < 0.0;
    }
    let s = select(1.0, -1.0, inside);
    let dist = sqrt(min_dist_sq);

    if WITH_NORMALS {
        var n = vec3f(0.0);
        if dist > uniforms.surface_eps && dist > 0.0 {
            n = (p - closest_point) * (s / dist);
        } else if dot(pn, pn) > 0.0 {
            n = normalize(pn);
        }
        textureStore(output, gid, vec4f(n, s * dist));
    } else {
        textureStore(output, gid, vec4f(s * dist, 0.0, 0.0, 0.0));
    }
}
