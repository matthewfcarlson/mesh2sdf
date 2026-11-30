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
const OP_ROUND_BOX: u32 = 0x06u;
const OP_CAPSULE: u32 = 0x07u;
const OP_ELLIPSOID: u32 = 0x08u;
const OP_ROUND_CONE: u32 = 0x09u;
const OP_ROUND_CYLINDER: u32 = 0x0au;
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
  outerOff: u32, outerSign: f32, outerK: f32, chainCount: u32,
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

// Round cone on Y (src/fit/program.ts roundConeGrad): distance, d/d(r1, r2, hh)
// and d/dp at local point P.
struct RcOut { d: f32, gprm: vec3f, gpos: vec3f }
fn roundCone(P: vec3f, r1: f32, r2: f32, hh: f32) -> RcOut {
  let h = 2.0 * hh;
  let rho = sqrt(P.x * P.x + P.z * P.z);
  let y = P.y + hh;
  let b = (r1 - r2) / h;
  var branch = 3u;
  var a = 0.0;
  if (!(abs(b) < 1.0)) {
    branch = select(2u, 1u, sqrt(rho * rho + y * y) - r1 <= sqrt(rho * rho + (y - h) * (y - h)) - r2);
  } else {
    a = sqrt(1.0 - b * b);
    let k = -b * rho + a * y;
    if (k < 0.0) { branch = 1u; } else if (k > a * h) { branch = 2u; }
  }
  var o: RcOut;
  if (branch == 3u) {
    o.d = a * rho + b * y - r1;
    let D = y - (b / a) * rho;
    o.gprm = vec3f(D / h - 1.0, -D / h, (-2.0 * b / h) * D + b);
    o.gpos = vec3f(0.0, b, 0.0);
    if (rho > 0.0) { o.gpos.x = a * P.x / rho; o.gpos.z = a * P.z / rho; }
    return o;
  }
  let yy = select(y - h, y, branch == 1u);
  let L = sqrt(rho * rho + yy * yy);
  o.d = L - select(r2, r1, branch == 1u);
  o.gprm = vec3f(select(0.0, -1.0, branch == 1u), select(0.0, -1.0, branch == 2u), 0.0);
  o.gpos = vec3f(0.0);
  if (L > 0.0) {
    o.gprm.z = select(-yy, yy, branch == 1u) / L;
    o.gpos = vec3f(P.x, yy, P.z) / L;
  }
  return o;
}

// Runs instructions [codeOff, codeOff + codeLen) at point pos (parameters at
// pstate[po + p]) and returns slot `root`; leaves the tape in vals / fp.
fn forwardCode(codeOff: u32, codeLen: u32, po: u32, root: u32, pos: vec3f) -> f32 {
  fp[0] = pos;
  for (var c = 0u; c < codeLen; c++) {
    let i0 = code[2u * (codeOff + c)];
    let i1 = code[2u * (codeOff + c) + 1u];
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
      case OP_CYLINDER, OP_ROUND_CYLINDER: {
        let P = fp[f];
        let dx = sqrt(P.x * P.x + P.z * P.z) - nat(po, p);
        let dy = abs(P.y) - nat(po, p + 1u);
        var rr = 0.0;
        if (op == OP_ROUND_CYLINDER) { rr = nat(po, p + 2u); }
        vals[o] = min(max(dx, dy), 0.0) + length(max(vec2f(dx, dy), vec2f(0.0))) - rr;
      }
      case OP_ROUND_CONE: {
        vals[o] = roundCone(fp[f], nat(po, p), nat(po, p + 1u), nat(po, p + 2u)).d;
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
      case OP_ROUND_BOX: {
        let q = abs(fp[f]) - vec3f(nat(po, p), nat(po, p + 1u), nat(po, p + 2u));
        let inner = max(q.x, max(q.y, q.z));
        vals[o] = length(max(q, vec3f(0.0))) + min(inner, 0.0) - nat(po, p + 3u);
      }
      case OP_CAPSULE: {
        let P = fp[f];
        let my = max(abs(P.y) - nat(po, p + 1u), 0.0);
        vals[o] = sqrt(P.x * P.x + my * my + P.z * P.z) - nat(po, p);
      }
      case OP_ELLIPSOID: {
        let r = vec3f(nat(po, p), nat(po, p + 1u), nat(po, p + 2u));
        let u = fp[f] / r;
        let v = u / r;
        let k0 = sqrt(dot(u, u));
        let k1 = sqrt(dot(v, v));
        let m = -min(r.x, min(r.y, r.z));
        var d = m;
        if (k1 > 0.0) { d = max(k0 * (k0 - 1.0) / k1, m); }
        vals[o] = d;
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
  return vals[root];
}

fn forward(job: Job, pos: vec3f) -> f32 {
  if (job.chainCount > 0u) { return chainForward(job, pos); }
  return forwardCode(job.codeOff, job.codeLen, job.paramOff, job.root, pos);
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
fn backwardCode(codeOff: u32, codeLen: u32, po: u32) {
  for (var cc = codeLen; cc > 0u; cc--) {
    let c = cc - 1u;
    let i0 = code[2u * (codeOff + c)];
    let i1 = code[2u * (codeOff + c) + 1u];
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
      case OP_BOX, OP_ROUND_BOX: {
        let a = adj[o];
        if (a != 0.0) {
          let P = fp[f];
          if (op == OP_ROUND_BOX) { g[p + 3u] -= a; }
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
      case OP_ROUND_CONE: {
        let a = adj[o];
        if (a != 0.0) {
          let R = roundCone(fp[f], nat(po, p), nat(po, p + 1u), nat(po, p + 2u));
          g[p] += a * R.gprm.x; g[p + 1u] += a * R.gprm.y; g[p + 2u] += a * R.gprm.z;
          gp[f] += a * R.gpos;
        }
      }
      case OP_CYLINDER, OP_ROUND_CYLINDER: {
        let a = adj[o];
        if (a != 0.0) {
          if (op == OP_ROUND_CYLINDER) { g[p + 2u] -= a; }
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
      case OP_CAPSULE: {
        let a = adj[o];
        if (a != 0.0) {
          g[p] -= a;
          let P = fp[f];
          let my = max(abs(P.y) - nat(po, p + 1u), 0.0);
          let L = sqrt(P.x * P.x + my * my + P.z * P.z);
          if (L > 0.0) {
            let s = a / L;
            g[p + 1u] -= s * my;
            gp[f] += vec3f(s * P.x, s * my * sgn(P.y), s * P.z);
          }
        }
      }
      case OP_ELLIPSOID: {
        let a = adj[o];
        if (a != 0.0) {
          let r = vec3f(nat(po, p), nat(po, p + 1u), nat(po, p + 2u));
          let u = fp[f] / r;
          let v = u / r;
          let k0 = sqrt(dot(u, u));
          let k1 = sqrt(dot(v, v));
          let m = -min(r.x, min(r.y, r.z));
          var d = m;
          if (k1 > 0.0) { d = k0 * (k0 - 1.0) / k1; }
          if (!(k1 > 0.0) || !(d > m)) {
            // clamped: d = -min(r) (first minimal radius, as src/fit/program.ts)
            if (r.x <= r.y && r.x <= r.z) { g[p] -= a; } else if (r.y <= r.z) { g[p + 1u] -= a; } else { g[p + 2u] -= a; }
          } else {
            let a0 = a * (2.0 * k0 - 1.0) / (k1 * k0);
            let a1 = -a * d / (k1 * k1);
            let gr = -(a0 * u * u + 2.0 * a1 * v * v) / r;
            g[p] += gr.x; g[p + 1u] += gr.y; g[p + 2u] += gr.z;
            gp[f] += (a0 * u + a1 * v / r) / r;
          }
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

// ---------------------------------------------------------------------------
// Chain mode (job.chainCount > 0): the program is a left-deep chain
// op_n(... op_1(L_0, L_1) ..., L_n) of links L_j (a primitive under its
// transforms), op in {UNION, INTERSECT, SUBTRACT, SMOOTH_UNION,
// SMOOTH_SUBTRACT}. code[job.codeOff + j] (2 vec4u) is link j's entry:
//   e0 = (code offset, code length, root slot, first parameter)
//   e1 = (parameter count, op | slots << 8 | frames << 16, k parameter or NONE, 0)
// and each link's code is compiled on its own (local slots, frames and
// parameter indices), so the private tape is one link long whatever the
// chain length.
//
// Culling (exact): each workgroup first computes every link's bounding sphere
// (centre, radius) from the current parameters (wSph). An exact primitive SDF
// is >= |p - c| - r, so a UNION / SMOOTH_UNION link whose bound exceeds the
// running value P + k cannot change P (and has zero gradient), likewise a
// SUBTRACT / SMOOTH_SUBTRACT link whose bound exceeds k - P: such links are
// skipped without evaluating them.
//
// Backward (streaming, no tape over links): with a_i = dP_i/dP_{i-1},
// b_j = dP_j/dv_j and kd_j = dP_j/dk_j, dF/dv_j = b_j * prod_{i>j} a_i.
// Pass 1 (the forward) records the last link z with a_z = 0 (where the chain
// value stopped depending on the earlier links) and LS = sum_{i>z} log a_i;
// pass 2 re-runs the chain from link z and gets each link's coefficient as
// b_j exp(LS - sum_{z<i<=j} log a_i). A hard chain has a single nonzero
// coefficient (the owner link); smooth blends a few (at most CMAX are kept,
// the largest). Gradients are then reduced per link across the workgroup in
// rounds over the links any thread touched (deterministic order) and added
// to this workgroup's partials row, which it owns: no per-thread gradient
// array over all parameters.

const NONE: u32 = 0xffffffffu;
const MAX_LINKS: u32 = 32u;
const MASK_WORDS: u32 = MAX_LINKS / 32u;
const CMAX: u32 = 16u;
const LRS: u32 = 16u; // red row stride in chain rounds (> parameters per link)
const BIG: f32 = 3.0e38;

var<workgroup> wSph: array<vec4f, MAX_LINKS>;
var<workgroup> wMask: array<atomic<u32>, MASK_WORDS>;
var<workgroup> wNext: u32;

var<private> bo: array<vec3f, MAX_FRAMES>;
var<private> bq: array<vec4f, MAX_FRAMES>;
var<private> bs: array<f32, MAX_FRAMES>;
var<private> cj: array<u32, CMAX>;
var<private> cv: array<f32, CMAX>;
var<private> ck: array<f32, CMAX>;
var<private> cn: u32;
// pass-1 state: last link z with a_z = 0, chain value / b / kd after it, sum of log a after it
var<private> zLink: u32;
var<private> zVal: f32;
var<private> zB: f32;
var<private> zK: f32;
var<private> zLS: f32;

fn qrot(q: vec4f, v: vec3f) -> vec3f {
  let t = 2.0 * cross(q.xyz, v);
  return v + q.w * t + cross(q.xyz, t);
}

fn qmul(a: vec4f, b: vec4f) -> vec4f {
  return vec4f(a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz), a.w * b.w - dot(a.xyz, b.xyz));
}

// World bounding sphere of link j (radius BIG: unbounded, never culled).
fn linkBound(job: Job, j: u32) -> vec4f {
  let e0 = code[2u * (job.codeOff + j)];
  let po = job.paramOff + e0.w;
  bo[0] = vec3f(0.0);
  bq[0] = vec4f(0.0, 0.0, 0.0, 1.0);
  bs[0] = 1.0;
  var prims = 0u;
  var sph = vec4f(0.0, 0.0, 0.0, BIG);
  for (var c = 0u; c < e0.y; c++) {
    let i0 = code[2u * (e0.x + c)];
    let op = i0.x; let p = i0.y; let f = i0.z; let cf = i0.w;
    switch op {
      case OP_TRANSLATE: {
        bo[cf] = bo[f] + bs[f] * qrot(bq[f], vec3f(nat(po, p), nat(po, p + 1u), nat(po, p + 2u)));
        bq[cf] = bq[f]; bs[cf] = bs[f];
      }
      case OP_ROTATE: {
        bo[cf] = bo[f]; bs[cf] = bs[f];
        bq[cf] = qmul(bq[f], vec4f(nat(po, p), nat(po, p + 1u), nat(po, p + 2u), nat(po, p + 3u)));
      }
      case OP_SCALE: {
        bo[cf] = bo[f]; bq[cf] = bq[f]; bs[cf] = bs[f] * nat(po, p);
      }
      case OP_SPHERE: { prims++; sph = vec4f(bo[f], bs[f] * nat(po, p)); }
      case OP_BOX: { prims++; sph = vec4f(bo[f], bs[f] * length(vec3f(nat(po, p), nat(po, p + 1u), nat(po, p + 2u)))); }
      case OP_CYLINDER: { prims++; sph = vec4f(bo[f], bs[f] * length(vec2f(nat(po, p), nat(po, p + 1u)))); }
      case OP_TORUS: { prims++; sph = vec4f(bo[f], bs[f] * (nat(po, p) + nat(po, p + 1u))); }
      case OP_ROUND_BOX: { prims++; sph = vec4f(bo[f], bs[f] * (length(vec3f(nat(po, p), nat(po, p + 1u), nat(po, p + 2u))) + nat(po, p + 3u))); }
      case OP_CAPSULE: { prims++; sph = vec4f(bo[f], bs[f] * (nat(po, p) + nat(po, p + 1u))); }
      case OP_ROUND_CONE: { prims++; sph = vec4f(bo[f], bs[f] * (nat(po, p + 2u) + max(nat(po, p), nat(po, p + 1u)))); }
      case OP_ROUND_CYLINDER: { prims++; sph = vec4f(bo[f], bs[f] * (length(vec2f(nat(po, p), nat(po, p + 1u))) + nat(po, p + 2u))); }
      // ellipsoid: not an exact distance (below |p - c| - r far away): never culled
      case OP_ELLIPSOID: { prims += 2u; }
      case OP_PLANE: { prims += 2u; }
      default: {}
    }
  }
  if (prims != 1u) { return vec4f(0.0, 0.0, 0.0, BIG); }
  return sph;
}

// True if the link with bounding sphere sph cannot change the running value P.
fn culled(op: u32, P: f32, k: f32, pos: vec3f, sph: vec4f) -> bool {
  let lb = length(pos - sph.xyz) - sph.w;
  // f32 slack: lb and the link's own value are rounded differently
  let eps = 1e-5 * (abs(pos.x) + abs(pos.y) + abs(pos.z) + abs(P) + sph.w + 1.0);
  if (op == OP_UNION || op == OP_SMOOTH_UNION) { return lb > P + k + eps; }
  if (op == OP_SUBTRACT || op == OP_SMOOTH_SUBTRACT) { return lb > k - P + eps; }
  return false;
}

// One chain op on (A = running value, B = link value): (value, dA, dB, dk),
// same formulas and tie-breaking as BatchEvaluator (src/fit/program.ts).
fn applyOp(op: u32, A: f32, B: f32, k: f32) -> vec4f {
  switch op {
    case OP_UNION: { if (A < B) { return vec4f(A, 1.0, 0.0, 0.0); } return vec4f(B, 0.0, 1.0, 0.0); }
    case OP_INTERSECT: { if (A > B) { return vec4f(A, 1.0, 0.0, 0.0); } return vec4f(B, 0.0, 1.0, 0.0); }
    case OP_SUBTRACT: { if (A > -B) { return vec4f(A, 1.0, 0.0, 0.0); } return vec4f(-B, 0.0, -1.0, 0.0); }
    case OP_SMOOTH_UNION: {
      let delta = A - B; let ad = abs(delta);
      let aMin = A < B;
      let m = select(B, A, aMin);
      if (ad >= k) { return vec4f(m, select(0.0, 1.0, aMin), select(1.0, 0.0, aMin), 0.0); }
      let h = 1.0 - ad / k; let s = sgn(delta);
      let hv = max(k - ad, 0.0) / k;
      return vec4f(m - hv * hv * k * 0.25, select(0.0, 1.0, aMin) + h * s * 0.5, select(1.0, 0.0, aMin) - h * s * 0.5,
        -(h * ad) / (2.0 * k) - h * h * 0.25);
    }
    case OP_SMOOTH_SUBTRACT: {
      let sum = A + B; let ad = abs(sum);
      let aMax = A > -B;
      let m = select(-B, A, aMax);
      if (ad >= k) { return vec4f(m, select(0.0, 1.0, aMax), select(-1.0, 0.0, aMax), 0.0); }
      let h = 1.0 - ad / k; let s = sgn(sum);
      let hv = max(k - ad, 0.0) / k;
      return vec4f(m + hv * hv * k * 0.25, select(0.0, 1.0, aMax) - h * s * 0.5, select(-1.0, 0.0, aMax) - h * s * 0.5,
        (h * ad) / (2.0 * k) + h * h * 0.25);
    }
    default: { return vec4f(A, 1.0, 0.0, 0.0); }
  }
}

fn linkValue(job: Job, j: u32, pos: vec3f) -> f32 {
  let e0 = code[2u * (job.codeOff + j)];
  return forwardCode(e0.x, e0.y, job.paramOff + e0.w, e0.z, pos);
}

fn linkK(job: Job, e1: vec4u) -> f32 {
  if (e1.z == NONE) { return 0.0; }
  return nat(job.paramOff, e1.z);
}

// Chain value at pos (needs wSph); also records the pass-1 state for chainPass2.
fn chainForward(job: Job, pos: vec3f) -> f32 {
  var P = linkValue(job, 0u, pos);
  zLink = 0u; zVal = P; zB = 1.0; zK = 0.0; zLS = 0.0;
  for (var j = 1u; j < job.chainCount; j++) {
    let e1 = code[2u * (job.codeOff + j) + 1u];
    let op = e1.y & 0xffu;
    let k = linkK(job, e1);
    if (culled(op, P, k, pos, wSph[j])) { continue; }
    let r = applyOp(op, P, linkValue(job, j, pos), k);
    if (r.y == 0.0) {
      zLink = j; zVal = r.x; zB = r.z; zK = r.w; zLS = 0.0;
    } else {
      zLS += log(r.y);
    }
    P = r.x;
  }
  return P;
}

fn addContrib(j: u32, v: f32, kk: f32) {
  if (v == 0.0 && kk == 0.0) { return; }
  if (cn < CMAX) {
    cj[cn] = j; cv[cn] = v; ck[cn] = kk;
    cn++;
    return;
  }
  var mi = 0u;
  var mv = abs(cv[0]) + abs(ck[0]);
  for (var i = 1u; i < CMAX; i++) {
    let a = abs(cv[i]) + abs(ck[i]);
    if (a < mv) { mv = a; mi = i; }
  }
  if (abs(v) + abs(kk) > mv) { cj[mi] = j; cv[mi] = v; ck[mi] = kk; }
}

// Pass 2 (after chainForward at the same pos): per-link coefficients times seed into (cj, cv, ck).
fn chainPass2(job: Job, pos: vec3f, seed: f32) {
  let LS = zLS;
  let z = zLink;
  addContrib(z, seed * zB * exp(LS), seed * zK * exp(LS));
  var P = zVal;
  var LSj = 0.0;
  for (var j = z + 1u; j < job.chainCount; j++) {
    let e1 = code[2u * (job.codeOff + j) + 1u];
    let op = e1.y & 0xffu;
    let k = linkK(job, e1);
    if (culled(op, P, k, pos, wSph[j])) { continue; }
    let r = applyOp(op, P, linkValue(job, j, pos), k);
    LSj += log(r.y);
    let A = exp(LS - LSj);
    addContrib(j, seed * r.z * A, seed * r.w * A);
    P = r.x;
  }
}

fn computeBounds(job: Job, lid: u32) {
  for (var j = lid; j < job.chainCount; j += WG) { wSph[j] = linkBound(job, j); }
}

// Loss term and backward seed of one sample (shared by both gradient paths).
fn lossSeed(job: Job, smp: vec4f, w: f32, od: vec2f) -> vec2f {
  let c = job.clampV;
  let d = od.x;
  var di = d;
  var keep = 1.0;
  if (di > c) { di = c; keep = 0.0; } else if (di < -c) { di = -c; keep = 0.0; }
  let r = clamp(smp.w, -c, c);
  let e = di - r;
  var ew = w * select(job.pos, job.neg, e < 0.0);
  if (d * smp.w < 0.0) { ew *= job.signMis; }
  return vec2f(ew * e * e, 2.0 * ew * e * keep * od.y);
}

fn chainGrad(job: Job, lid: u32, wx: u32) {
  let P = job.paramCount;
  let P1 = P + 1u;
  let row = job.partialOff + wx * P1;
  for (var i = lid; i < P1; i += WG) { partials[row + i] = 0.0; }
  for (var i = lid; i < MASK_WORDS; i += WG) { atomicStore(&wMask[i], 0u); }
  computeBounds(job, lid);
  storageBarrier();
  workgroupBarrier();
  var lossAcc = 0.0;
  for (var t = 0u; t < job.spt; t++) {
    let s = (wx * job.spt + t) * WG + lid;
    cn = 0u;
    var pos = vec3f(0.0);
    if (s < job.sampleCount) {
      let smp = samples[job.sampleOff + s];
      pos = smp.xyz;
      let ls = lossSeed(job, smp, weights[job.sampleOff + s], applyOuter(job, s, chainForward(job, pos)));
      lossAcc += ls.x;
      if (ls.y != 0.0) { chainPass2(job, pos, ls.y); }
      for (var q = 0u; q < cn; q++) { atomicOr(&wMask[cj[q] >> 5u], 1u << (cj[q] & 31u)); }
    }
    workgroupBarrier();
    // one round per link touched by any thread, in increasing link order
    loop {
      if (lid == 0u) {
        var nxt = NONE;
        for (var w = 0u; w < MASK_WORDS; w++) {
          let m = atomicLoad(&wMask[w]);
          if (m != 0u) {
            let b = firstTrailingBit(m);
            atomicStore(&wMask[w], m & ~(1u << b));
            nxt = w * 32u + b;
            break;
          }
        }
        wNext = nxt;
      }
      let j = workgroupUniformLoad(&wNext);
      if (j == NONE) { break; }
      let e0 = code[2u * (job.codeOff + j)];
      let e1 = code[2u * (job.codeOff + j) + 1u];
      let np = e1.x;
      for (var i = 0u; i < LRS; i++) { red[lid * LRS + i] = 0.0; }
      for (var q = 0u; q < cn; q++) {
        if (cj[q] == j) {
          let po = job.paramOff + e0.w;
          let slots = (e1.y >> 8u) & 0xffu;
          let frames = (e1.y >> 16u) & 0xffu;
          forwardCode(e0.x, e0.y, po, e0.z, pos);
          for (var k = 0u; k < slots; k++) { adj[k] = 0.0; }
          for (var k = 0u; k < frames; k++) { gp[k] = vec3f(0.0); }
          for (var k = 0u; k < np; k++) { g[k] = 0.0; }
          adj[e0.z] = cv[q];
          backwardCode(e0.x, e0.y, po);
          for (var k = 0u; k < np; k++) { red[lid * LRS + k] = g[k]; }
          red[lid * LRS + np] = ck[q];
        }
      }
      workgroupBarrier();
      if (lid <= np) {
        var acc = 0.0;
        for (var r = 0u; r < WG; r++) { acc += red[r * LRS + lid]; }
        if (lid < np) {
          partials[row + e0.w + lid] += acc;
        } else if (e1.z != NONE) {
          partials[row + e1.z] += acc;
        }
      }
      workgroupBarrier();
    }
  }
  red[lid] = lossAcc;
  workgroupBarrier();
  if (lid == 0u) {
    var a = 0.0;
    for (var r = 0u; r < WG; r++) { a += red[r]; }
    partials[row + P] = a;
  }
}

// Distances of every (job, sample): dist[job.outOff + s].
@compute @workgroup_size(64)
fn forward_main(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3u) {
  if (lid == 0u) { wJob = jobs[wid.y]; }
  let job = workgroupUniformLoad(&wJob);
  if (job.chainCount > 0u) {
    computeBounds(job, lid);
    workgroupBarrier();
  }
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
  if (job.chainCount > 0u) {
    chainGrad(job, lid, wid.x);
    return;
  }

  let P = job.paramCount;
  for (var i = 0u; i < P; i++) { g[i] = 0.0; }
  var lossAcc = 0.0;
  for (var t = 0u; t < job.spt; t++) {
    let s = (wid.x * job.spt + t) * WG + lid;
    if (s < job.sampleCount) {
      let smp = samples[job.sampleOff + s];
      let ls = lossSeed(job, smp, weights[job.sampleOff + s], applyOuter(job, s, forward(job, smp.xyz)));
      lossAcc += ls.x;
      let seed = ls.y;
      if (seed != 0.0) {
        for (var k = 0u; k < job.slotCount; k++) { adj[k] = 0.0; }
        for (var k = 0u; k < job.frameCount; k++) { gp[k] = vec3f(0.0); }
        adj[job.root] = seed;
        backwardCode(job.codeOff, job.codeLen, job.paramOff);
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
