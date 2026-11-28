// Compare a candidate field (storage buffer, layout (z*res+y)*res+x) against a
// reference field (3D texture, textureLoad): r32float with the distance in r,
// or the rgba32float normals layout (xyz normal, w distance) when
// params.ref_channel == 3. Mirrors computeLoss in
// src/rpn/loss.ts. Two entry points:
//   partial_sums: one workgroup (4x4x4) -> one Partial
//   reduce:       a single workgroup folds all partials into partials_out[0]

struct Params {
    resolution: u32,
    group_count: u32,
    band: f32,
    // Texel channel holding the reference distance: 0 (r32float) or 3 (rgba32float .w)
    ref_channel: u32,
}

struct Partial {
    sum: f32,
    max_err: f32,
    near_sum: f32,
    near_max: f32,
    near_count: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var reference: texture_3d<f32>;
@group(0) @binding(2) var<storage, read> candidate: array<f32>;
@group(0) @binding(3) var<storage, read_write> partials: array<Partial>;

var<workgroup> s_sum: array<f32, 64>;
var<workgroup> s_max: array<f32, 64>;
var<workgroup> s_nsum: array<f32, 64>;
var<workgroup> s_nmax: array<f32, 64>;
var<workgroup> s_ncnt: array<u32, 64>;

fn tree_reduce(lid: u32) {
    for (var s: u32 = 32u; s > 0u; s = s >> 1u) {
        workgroupBarrier();
        if (lid < s) {
            s_sum[lid] += s_sum[lid + s];
            s_max[lid] = max(s_max[lid], s_max[lid + s]);
            s_nsum[lid] += s_nsum[lid + s];
            s_nmax[lid] = max(s_nmax[lid], s_nmax[lid + s]);
            s_ncnt[lid] += s_ncnt[lid + s];
        }
    }
    workgroupBarrier();
}

@compute @workgroup_size(4, 4, 4)
fn partial_sums(
    @builtin(global_invocation_id) gid: vec3u,
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wid: vec3u,
    @builtin(num_workgroups) nwg: vec3u,
) {
    let res = params.resolution;
    var sum = 0.0;
    var mx = 0.0;
    var nsum = 0.0;
    var nmx = 0.0;
    var ncnt = 0u;
    if (gid.x < res && gid.y < res && gid.z < res) {
        let texel = textureLoad(reference, vec3i(gid), 0);
        let ref_v = select(texel.x, texel.w, params.ref_channel == 3u);
        let cand = candidate[(gid.z * res + gid.y) * res + gid.x];
        let e = abs(cand - ref_v);
        sum = e * e;
        mx = e;
        if (abs(ref_v) <= params.band) {
            nsum = e * e;
            nmx = e;
            ncnt = 1u;
        }
    }
    s_sum[lid] = sum;
    s_max[lid] = mx;
    s_nsum[lid] = nsum;
    s_nmax[lid] = nmx;
    s_ncnt[lid] = ncnt;
    tree_reduce(lid);
    if (lid == 0u) {
        let g = (wid.z * nwg.y + wid.y) * nwg.x + wid.x;
        partials[g] = Partial(s_sum[0], s_max[0], s_nsum[0], s_nmax[0], s_ncnt[0]);
    }
}

// Reads partials[0..group_count), writes the folded result to partials[0].
@compute @workgroup_size(64)
fn reduce(@builtin(local_invocation_index) lid: u32) {
    var sum = 0.0;
    var mx = 0.0;
    var nsum = 0.0;
    var nmx = 0.0;
    var ncnt = 0u;
    for (var i = lid; i < params.group_count; i += 64u) {
        let p = partials[i];
        sum += p.sum;
        mx = max(mx, p.max_err);
        nsum += p.near_sum;
        nmx = max(nmx, p.near_max);
        ncnt += p.near_count;
    }
    s_sum[lid] = sum;
    s_max[lid] = mx;
    s_nsum[lid] = nsum;
    s_nmax[lid] = nmx;
    s_ncnt[lid] = ncnt;
    tree_reduce(lid);
    workgroupBarrier();
    if (lid == 0u) {
        partials[0] = Partial(s_sum[0], s_max[0], s_nsum[0], s_nmax[0], s_ncnt[0]);
    }
}
