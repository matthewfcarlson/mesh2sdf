// Batched evaluation and reverse-mode gradients of parameterized SDF programs
// (GPU port of BatchEvaluator in src/fit/program.ts).
//
// A batch holds J "jobs" (independent problems: program + parameter block +
// sample range + loss shape). Dispatch is (workgroups per job, J): workgroup
// (x, j) handles samples [x * SPT * 64, (x + 1) * SPT * 64) of job j, each
// thread SPT samples strided by 64 (coalesced).
//
// Gradients use a per-thread tape: one thread runs the forward pass for a
// sample, keeping every slot value and frame point in private arrays, then
// immediately the reverse pass over the same instructions. Nothing per
// instruction goes to global memory; only the per-workgroup parameter
// partial sums do (deterministic shared-memory reduction, see grad_main).
//
// Array sizes below are replaced by the TS side per size class
// (src/fit-gpu/pack.ts sizeClassFor) because function/private arrays need
// const sizes.

const MAX_SLOTS: u32 = 64u;
const MAX_FRAMES: u32 = 32u;
const MAX_P: u32 = 64u;
const WG: u32 = 64u;
const CHUNK: u32 = 32u;
const RED_STRIDE: u32 = 33u; // CHUNK + 1: conflict-free column reads

const OP_SPHERE: u32 = 0x01u;
const OP_BOX: u32 = 0x02u;
const OP_CYLINDER: u32 = 0x03u;
const OP_TORUS: u32 = 0x04u;
const OP_PLANE: u32 = 0x05u;
const OP_UNION: u32 = 0x10u;
const OP_INTERSECT: u32 = 0x11u;
const OP_SUBTRACT: u32 = 0x12u;
const OP_SMOOTH_UNION: u32 = 0x13u;
const OP_SMOOTH_SUBTRACT: u32 = 0x14u;
const OP_TRANSLATE: u32 = 0x20u;
const OP_ROTATE: u32 = 0x21u;
const OP_SCALE: u32 = 0x22u;
const OP_POP_XFORM: u32 = 0x2fu;

// 32 x 4 bytes; layout mirrored by JOB_* in src/fit-gpu/pack.ts
struct Job {
  codeOff: u32, codeLen: u32, paramOff: u32, paramCount: u32,
  root: u32, slotCount: u32, frameCount: u32, partialOff: u32,
  wgCount: u32, spt: u32, sampleOff: u32, sampleCount: u32,
  outOff: u32, histOff: u32, iters: u32, patience: u32,
  neg: f32, pos: f32, clampV: f32, signMis: f32,
  invW: f32, lr0: f32, lrEnd: f32, b1: f32,
  b2: f32, eps: f32, tol: f32, outerMode: u32,
  outerOff: u32, outerSign: f32, outerK: f32, pad4: f32,
}

// Per global parameter (8 x f32)
struct PState { x: f32, nat: f32, m: f32, v: f32, best: f32, step: f32, pad0: f32, pad1: f32 }

// Per job (8 x 4 bytes)
struct JState { it: u32, sinceBest: u32, done: u32, iterations: u32, best: f32, last: f32, pad0: f32, pad1: f32 }

@group(0) @binding(0) var<storage, read> samples: array<vec4f>; // x, y, z, reference distance
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<storage, read> code: array<vec4u>;    // 2 per instruction
@group(0) @binding(3) var<storage, read> jobs: array<Job>;
@group(0) @binding(4) var<storage, read> pstate: array<PState>;
@group(0) @binding(5) var<storage, read> jstate: array<JState>;
@group(0) @binding(6) var<storage, read_write> partials: array<f32>;
@group(0) @binding(7) var<storage, read_write> dist: array<f32>;
// Frozen-outer data per (job, sample): (lo, hi) for clamp mode, (base, -) for smooth modes
@group(0) @binding(8) var<storage, read> outer: array<vec2f>;

var<private> vals: array<f32, MAX_SLOTS>;
var<private> adj: array<f32, MAX_SLOTS>;
var<private> fp: array<vec3f, MAX_FRAMES>;
var<private> gp: array<vec3f, MAX_FRAMES>;
var<private> g: array<f32, MAX_P>;

var<workgroup> wJob: Job;
var<workgroup> wDone: u32;
var<workgroup> red: array<f32, 2112>; // WG * RED_STRIDE

fn nat(po: u32, i: u32) -> f32 {
  return pstate[po + i].nat;
}

fn forward(job: Job, pos: vec3f) -> f32 {
  fp[0] = pos;
  let po = job.paramOff;
  for (var c = 0u; c < job.codeLen; c++) {
    let i0 = code[2u * (job.codeOff + c)];
    let i1 = code[2u * (job.codeOff + c) + 1u];
    let op = i0.x; let p = i0.y; let f = i0.z; let cf = i0.w;
    let o = i1.x; let ia = i1.y; let ib = i1.z;
    switch op {
      case OP_SPHERE: {
        vals[o] = length(fp[f]) - nat(po, p);
      }
      case OP_BOX: {
        let q = abs(fp[f]) - vec3f(nat(po, p), nat(po, p + 1u), nat(po, p + 2u));
        let inner = max(q.x, max(q.y, q.z));
        vals[o] = length(max(q, vec3f(0.0))) + min(inner, 0.0);
      }
      case OP_CYLINDER: {
        let P = fp[f];
        let dx = sqrt(P.x * P.x + P.z * P.z) - nat(po, p);
        let dy = abs(P.y) - nat(po, p + 1u);
        vals[o] = min(max(dx, dy), 0.0) + length(max(vec2f(dx, dy), vec2f(0.0)));
      }
      case OP_TORUS: {
        let P = fp[f];
        let a = sqrt(P.x * P.x + P.z * P.z) - nat(po, p);
        vals[o] = sqrt(a * a + P.y * P.y) - nat(po, p + 1u);
      }
      case OP_PLANE: {
        let n = vec3f(nat(po, p), nat(po, p + 1u), nat(po, p + 2u));
        vals[o] = dot(fp[f], n) - nat(po, p + 3u);
      }
      case OP_UNION: { vals[o] = min(vals[ia], vals[ib]); }
      case OP_INTERSECT: { vals[o] = max(vals[ia], vals[ib]); }
      case OP_SUBTRACT: { vals[o] = max(vals[ia], -vals[ib]); }
      case OP_SMOOTH_UNION: {
        let A = vals[ia]; let B = vals[ib]; let k = nat(po, p);
        let h = max(k - abs(A - B), 0.0) / k;
        vals[o] = min(A, B) - h * h * k * 0.25;
      }
      case OP_SMOOTH_SUBTRACT: {
        let A = vals[ia]; let B = vals[ib]; let k = nat(po, p);
        let h = max(k - abs(A + B), 0.0) / k;
        vals[o] = max(A, -B) + h * h * k * 0.25;
      }
      case OP_TRANSLATE: {
        fp[cf] = fp[f] - vec3f(nat(po, p), nat(po, p + 1u), nat(po, p + 2u));
      }
      case OP_ROTATE: {
        // inverse rotation p' = R^T p (conjugate quaternion)
        let cq = -vec3f(nat(po, p), nat(po, p + 1u), nat(po, p + 2u));
        let w = nat(po, p + 3u);
        let P = fp[f];
        let t = 2.0 * cross(cq, P);
        fp[cf] = P + w * t + cross(cq, t);
      }
      case OP_SCALE: {
        fp[cf] = fp[f] * (1.0 / nat(po, p));
      }
      case OP_POP_XFORM: {
        var s = 1.0;
        if (i1.w == OP_SCALE) { s = nat(po, p); }
        vals[o] = vals[ia] * s;
      }
      default: {}
    }
  }
  return vals[job.root];
}

// Frozen outer (src/fit/chain.ts frozenObjective / appendedObjective): final
// value of the job at sample s from the free program's value c, and d(final)/dc.
fn applyOuter(job: Job, s: u32, c: f32) -> vec2f {
  if (job.outerMode == 0u) { return vec2f(c, 1.0); }
  let o = outer[job.outerOff + s];
  if (job.outerMode == 1u) {
    let v = job.outerSign * c;
    if (v < o.x) { return vec2f(o.x, 0.0); }
    if (v > o.y) { return vec2f(o.y, 0.0); }
    return vec2f(v, job.outerSign);
  }
  let k = job.outerK;
  let a = o.x;
  if (job.outerMode == 2u) {
    let h = max(k - abs(a - c), 0.0) / k;
    return vec2f(min(a, c) - h * h * k * 0.25, select(h * 0.5, 1.0 - h * 0.5, c < a));
  }
  let h = max(k - abs(a + c), 0.0) / k;
  return vec2f(max(a, -c) + h * h * k * 0.25, -select(h * 0.5, 1.0 - h * 0.5, c < -a));
}

fn sgn(x: f32) -> f32 {
  return select(select(0.0, -1.0, x < 0.0), 1.0, x > 0.0);
}

// Reverse pass; requires forward() for the same point and adj[root] seeded.
// Accumulates dLoss/d(natural parameter) into g.
fn backward(job: Job) {
  let po = job.paramOff;
  for (var cc = job.codeLen; cc > 0u; cc--) {
    let c = cc - 1u;
    let i0 = code[2u * (job.codeOff + c)];
    let i1 = code[2u * (job.codeOff + c) + 1u];
    let op = i0.x; let p = i0.y; let f = i0.z; let cf = i0.w;
    let o = i1.x; let ia = i1.y; let ib = i1.z;
    switch op {
      case OP_SPHERE: {
        let a = adj[o];
        if (a != 0.0) {
          g[p] -= a;
          let P = fp[f];
          let L = length(P);
          if (L > 0.0) { gp[f] += (a / L) * P; }
        }
      }
      case OP_BOX: {
        let a = adj[o];
        if (a != 0.0) {
          let P = fp[f];
          let q = abs(P) - vec3f(nat(po, p), nat(po, p + 1u), nat(po, p + 2u));
          let m = max(q, vec3f(0.0));
          let L = length(m);
          var d = vec3f(0.0);
          if (L > 0.0) {
            d = m / L;
          } else if (q.x >= q.y && q.x >= q.z) {
            d.x = 1.0;
          } else if (q.y >= q.z) {
            d.y = 1.0;
          } else {
            d.z = 1.0;
          }
          g[p] -= a * d.x; g[p + 1u] -= a * d.y; g[p + 2u] -= a * d.z;
          gp[f] += a * d * vec3f(sgn(P.x), sgn(P.y), sgn(P.z));
        }
      }
      case OP_CYLINDER: {
        let a = adj[o];
        if (a != 0.0) {
          let P = fp[f];
          let rho = sqrt(P.x * P.x + P.z * P.z);
          let dx = rho - nat(po, p);
          let dy = abs(P.y) - nat(po, p + 1u);
          let mx = max(dx, 0.0); let my = max(dy, 0.0);
          let L = sqrt(mx * mx + my * my);
          var ex = 0.0; var ey = 0.0;
          if (L > 0.0) { ex = mx / L; ey = my / L; } else if (dx >= dy) { ex = 1.0; } else { ey = 1.0; }
          g[p] -= a * ex; g[p + 1u] -= a * ey;
          var gq = vec3f(0.0, a * ey * sgn(P.y), 0.0);
          if (rho > 0.0) {
            let s = (a * ex) / rho;
            gq.x = s * P.x; gq.z = s * P.z;
          }
          gp[f] += gq;
        }
      }
      case OP_TORUS: {
        let a = adj[o];
        if (a != 0.0) {
          let P = fp[f];
          let rho = sqrt(P.x * P.x + P.z * P.z);
          let u = rho - nat(po, p);
          let v = P.y;
          let L = sqrt(u * u + v * v);
          g[p + 1u] -= a;
          if (L > 0.0) {
            g[p] -= (a * u) / L;
            var gq = vec3f(0.0, (a * v) / L, 0.0);
            if (rho > 0.0) {
              let s = (a * u) / (L * rho);
              gq.x = s * P.x; gq.z = s * P.z;
            }
            gp[f] += gq;
          }
        }
      }
      case OP_PLANE: {
        let a = adj[o];
        if (a != 0.0) {
          let P = fp[f];
          g[p] += a * P.x; g[p + 1u] += a * P.y; g[p + 2u] += a * P.z; g[p + 3u] -= a;
          gp[f] += a * vec3f(nat(po, p), nat(po, p + 1u), nat(po, p + 2u));
        }
      }
      case OP_UNION: {
        let a = adj[o];
        if (a != 0.0) { if (vals[ia] < vals[ib]) { adj[ia] += a; } else { adj[ib] += a; } }
      }
      case OP_INTERSECT: {
        let a = adj[o];
        if (a != 0.0) { if (vals[ia] > vals[ib]) { adj[ia] += a; } else { adj[ib] += a; } }
      }
      case OP_SUBTRACT: {
        let a = adj[o];
        if (a != 0.0) { if (vals[ia] > -vals[ib]) { adj[ia] += a; } else { adj[ib] -= a; } }
      }
      case OP_SMOOTH_UNION: {
        let a = adj[o];
        if (a != 0.0) {
          let A = vals[ia]; let B = vals[ib]; let k = nat(po, p);
          let delta = A - B; let ad = abs(delta);
          let aMin = A < B;
          if (ad >= k) {
            if (aMin) { adj[ia] += a; } else { adj[ib] += a; }
          } else {
            let h = 1.0 - ad / k; let s = sgn(delta);
            adj[ia] += a * (select(0.0, 1.0, aMin) + h * s * 0.5);
            adj[ib] += a * (select(1.0, 0.0, aMin) - h * s * 0.5);
            g[p] += a * (-(h * ad) / (2.0 * k) - h * h * 0.25);
          }
        }
      }
      case OP_SMOOTH_SUBTRACT: {
        let a = adj[o];
        if (a != 0.0) {
          let A = vals[ia]; let B = vals[ib]; let k = nat(po, p);
          let sum = A + B; let ad = abs(sum);
          let aMax = A > -B;
          if (ad >= k) {
            if (aMax) { adj[ia] += a; } else { adj[ib] -= a; }
          } else {
            let h = 1.0 - ad / k; let s = sgn(sum);
            adj[ia] += a * (select(0.0, 1.0, aMax) - h * s * 0.5);
            adj[ib] += a * (select(-1.0, 0.0, aMax) - h * s * 0.5);
            g[p] += a * ((h * ad) / (2.0 * k) + h * h * 0.25);
          }
        }
      }
      case OP_POP_XFORM: {
        let a = adj[o];
        if (i1.w == OP_SCALE) {
          adj[ia] += a * nat(po, p);
          g[p] += a * vals[ia];
        } else {
          adj[ia] += a;
        }
      }
      case OP_TRANSLATE: {
        let C = gp[cf];
        g[p] -= C.x; g[p + 1u] -= C.y; g[p + 2u] -= C.z;
        gp[f] += C;
      }
      case OP_SCALE: {
        let C = gp[cf];
        let inv = 1.0 / nat(po, p);
        g[p] -= dot(C, fp[cf]) * inv;
        gp[f] += C * inv;
      }
      case OP_ROTATE: {
        let C = gp[cf];
        if (C.x != 0.0 || C.y != 0.0 || C.z != 0.0) {
          // p' = v - 2w(u x v) + 2 u x (u x v), v = parent point, q = (u, w) unit
          let u = vec3f(nat(po, p), nat(po, p + 1u), nat(po, p + 2u));
          let w = nat(po, p + 3u);
          let v = fp[f];
          let cr = cross(u, v);
          g[p + 3u] -= 2.0 * dot(C, cr);
          let gu = -2.0 * w * cross(v, C) + 2.0 * cross(cr, C) + 2.0 * cross(v, cross(C, u));
          g[p] += gu.x; g[p + 1u] += gu.y; g[p + 2u] += gu.z;
          // dL/dv = R C (forward rotation of C by q)
          let ug = cross(u, C);
          gp[f] += C + 2.0 * w * ug + 2.0 * cross(u, ug);
        }
      }
      default: {}
    }
  }
}

// Distances of every (job, sample): dist[job.outOff + s].
@compute @workgroup_size(64)
fn forward_main(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3u) {
  let job = jobs[wid.y];
  let s = wid.x * WG + lid;
  if (s >= job.sampleCount) { return; }
  let smp = samples[job.sampleOff + s];
  dist[job.outOff + s] = applyOuter(job, s, forward(job, smp.xyz)).x;
}

// Per-workgroup partial sums of dL/d(natural params) (unnormalized: the
// 1 / sum(w) factor is applied in the reduce pass) and of the loss, written
// to partials[job.partialOff + wid.x * (P + 1) + i], i = P being the loss.
@compute @workgroup_size(64)
fn grad_main(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3u) {
  if (lid == 0u) {
    wJob = jobs[wid.y];
    wDone = jstate[wid.y].done;
  }
  let job = workgroupUniformLoad(&wJob);
  let done = workgroupUniformLoad(&wDone);
  if (done != 0u || wid.x >= job.wgCount) { return; }

  let P = job.paramCount;
  for (var i = 0u; i < P; i++) { g[i] = 0.0; }
  var lossAcc = 0.0;
  let c = job.clampV;
  for (var t = 0u; t < job.spt; t++) {
    let s = (wid.x * job.spt + t) * WG + lid;
    if (s < job.sampleCount) {
      let smp = samples[job.sampleOff + s];
      let w = weights[job.sampleOff + s];
      let od = applyOuter(job, s, forward(job, smp.xyz));
      let d = od.x;
      var di = d;
      var keep = 1.0;
      if (di > c) { di = c; keep = 0.0; } else if (di < -c) { di = -c; keep = 0.0; }
      let r = clamp(smp.w, -c, c);
      let e = di - r;
      var ew = w * select(job.pos, job.neg, e < 0.0);
      if (d * smp.w < 0.0) { ew *= job.signMis; }
      lossAcc += ew * e * e;
      let seed = 2.0 * ew * e * keep * od.y;
      if (seed != 0.0) {
        for (var k = 0u; k < job.slotCount; k++) { adj[k] = 0.0; }
        for (var k = 0u; k < job.frameCount; k++) { gp[k] = vec3f(0.0); }
        adj[job.root] = seed;
        backward(job);
      }
    }
  }

  // Deterministic reduction over the 64 threads, CHUNK parameters at a time.
  let P1 = P + 1u;
  for (var base = 0u; base < P1; base += CHUNK) {
    for (var j = 0u; j < CHUNK; j++) {
      let idx = base + j;
      var v = 0.0;
      if (idx < P) { v = g[idx]; } else if (idx == P) { v = lossAcc; }
      red[lid * RED_STRIDE + j] = v;
    }
    workgroupBarrier();
    if (lid < CHUNK && base + lid < P1) {
      var acc = 0.0;
      for (var r = 0u; r < WG; r++) { acc += red[r * RED_STRIDE + lid]; }
      partials[job.partialOff + wid.x * P1 + base + lid] = acc;
    }
    workgroupBarrier();
  }
}
