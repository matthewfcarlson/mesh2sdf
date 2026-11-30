// Reduce + Adam step for the batched GPU refiner (one workgroup per job),
// variant for jobs with more parameters than fit-adam.wgsl's workgroup arrays
// (ADAM_SMALL_MAX_PARAMS in src/fit-gpu/pack.ts): one parameter group per
// thread, no per-job workgroup arrays. Same semantics as fit-adam.wgsl.
// GPU port of adam() in src/fit/optimize.ts, including the chain rule from
// natural to raw parameters (naturalGradToRaw in src/fit/params.ts), the
// cosine learning-rate schedule, best-point tracking, patience early stopping
// and quaternion / plane-normal renormalisation (normalizeRaw).
//
// MODE 0: only reduce: write the loss (jstate.last) and the raw gradient
//         (gradOut) at the current point; no state change.
// MODE 1: one Adam iteration (for jobs not done).

override MODE: u32 = 1u;

const WG: u32 = 64u;
const FLT_BIG: f32 = 3.0e38;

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
struct PState { x: f32, nat: f32, m: f32, v: f32, best: f32, step: f32, pad0: f32, pad1: f32 }
struct JState { it: u32, sinceBest: u32, done: u32, iterations: u32, best: f32, last: f32, pad0: f32, pad1: f32 }

@group(0) @binding(0) var<storage, read> jobs: array<Job>;
@group(0) @binding(1) var<storage, read> partials: array<f32>;
@group(0) @binding(2) var<storage, read_write> pstate: array<PState>;
// bits 0-1 kind (0 free, 1 log, 2 quat, 3 normal), 2-4 group size, 5-7 offset in group, 8 mask,
// 9 mirror-tied, 10 tie sign negative, 11-31 tie partner (index in the job)
@group(0) @binding(3) var<storage, read> pinfo: array<u32>;
@group(0) @binding(4) var<storage, read_write> jstate: array<JState>;
@group(0) @binding(5) var<storage, read_write> gradOut: array<f32>;
@group(0) @binding(6) var<storage, read_write> hist: array<f32>;

var<workgroup> wJob: Job;
var<workgroup> wState: JState;
var<workgroup> wStop: u32;
var<workgroup> wImproved: u32;
@compute @workgroup_size(64)
fn adam_main(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3u) {
  let j = wid.x;
  if (lid == 0u) {
    wJob = jobs[j];
    wState = jstate[j];
  }
  let job = workgroupUniformLoad(&wJob);
  let st = workgroupUniformLoad(&wState);
  if (MODE == 1u && st.done != 0u) { return; }

  let P = job.paramCount;
  let P1 = P + 1u;
  let po = job.paramOff;

  if (lid == 0u) {
    var s = 0.0;
    for (var w = 0u; w < job.wgCount; w++) { s += partials[job.partialOff + w * P1 + P]; }
    let L = s * job.invW;
    var stop = 0u;
    var improved = 0u;
    if (MODE == 1u) {
      let it = st.it;
      var since = st.sinceBest + 1u;
      if (L < st.best * (1.0 - job.tol)) { since = 0u; }
      var best = st.best;
      if (L < best) { best = L; improved = 1u; }
      if (it < job.iters) { hist[job.histOff + it] = L; }
      if (it >= job.iters || since > job.patience || !(L > 0.0)) { stop = 1u; }
      var ns = st;
      ns.sinceBest = since;
      ns.best = best;
      ns.last = L;
      if (stop != 0u) {
        ns.done = 1u;
        ns.iterations = it;
      } else {
        ns.it = it + 1u;
      }
      jstate[j] = ns;
    } else {
      var ns = st;
      ns.last = L;
      jstate[j] = ns;
    }
    wStop = stop;
    wImproved = improved;
  }
  let stop = workgroupUniformLoad(&wStop);
  let improved = wImproved; // visible after the barrier in workgroupUniformLoad

  // Raw gradient (chain rule through exp / normalisation), best tracking, Adam
  // step, mirror-tie projection, renormalisation and rawToNatural, one
  // parameter group (a scalar, a quaternion or a plane normal) per thread: no
  // per-job workgroup arrays, so the parameter count is unbounded. The phases
  // exchange data through storage (gradOut, PState.x, PState.pad0) with
  // storage barriers, since mirror ties couple parameters of different groups.
  let it = f32(st.it);
  let lr = job.lrEnd + 0.5 * (job.lr0 - job.lrEnd) * (1.0 + cos(3.14159265358979 * it / f32(max(job.iters, 1u))));
  let c1 = 1.0 - pow(job.b1, it + 1.0);
  let c2 = 1.0 - pow(job.b2, it + 1.0);
  for (var i = lid; i < P; i += WG) {
    let info = pinfo[po + i];
    let kind = info & 3u;
    if (((info >> 5u) & 7u) != 0u) { continue; } // not a group leader
    var size = 1u;
    if (kind >= 2u) { size = (info >> 2u) & 7u; }
    var gn = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
    for (var k = 0u; k < size; k++) {
      var s = 0.0;
      for (var w = 0u; w < job.wgCount; w++) { s += partials[job.partialOff + w * P1 + i + k]; }
      gn[k] = s * job.invW;
    }
    var gr = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
    if (kind == 0u) {
      gr[0] = gn[0];
    } else if (kind == 1u) {
      gr[0] = gn[0] * pstate[po + i].nat;
    } else {
      // d(u/|u|)/du = (I - n n^T) / |u|
      var l = 0.0;
      var d = 0.0;
      for (var k = 0u; k < size; k++) {
        let q = pstate[po + i + k];
        l += q.x * q.x;
        d += q.nat * gn[k];
      }
      l = sqrt(l);
      if (!(l > 0.0)) { l = 1.0; }
      for (var k = 0u; k < size; k++) { gr[k] = (gn[k] - pstate[po + i + k].nat * d) / l; }
    }
    for (var k = 0u; k < size; k++) { gradOut[po + i + k] = gr[k]; }
  }
  if (MODE == 0u) { return; }
  storageBarrier();

  // Adam step (gradients projected onto the mirror-tied subspace: g -> (g + s g_partner) / 2)
  for (var i = lid; i < P; i += WG) {
    let info = pinfo[po + i];
    var ps = pstate[po + i];
    if (improved != 0u) { ps.best = ps.x; }
    if (stop == 0u && ((info >> 8u) & 1u) != 0u) {
      var gr = gradOut[po + i];
      if (((info >> 9u) & 1u) != 0u) {
        let sg = select(1.0, -1.0, ((info >> 10u) & 1u) != 0u);
        gr = 0.5 * (gr + sg * gradOut[po + (info >> 11u)]);
      }
      ps.m = job.b1 * ps.m + (1.0 - job.b1) * gr;
      ps.v = job.b2 * ps.v + (1.0 - job.b2) * gr * gr;
      let step = (lr * (ps.m / c1)) / (sqrt(ps.v / c2) + job.eps);
      ps.x = ps.x - step * ps.step;
    }
    pstate[po + i] = ps;
  }
  if (stop != 0u) { return; }
  storageBarrier();

  // mirror ties: x -> (x + s x_partner + offset) / 2 (offset in PState.pad1), into pad0
  for (var i = lid; i < P; i += WG) {
    let info = pinfo[po + i];
    var x = pstate[po + i].x;
    if (((info >> 9u) & 1u) != 0u) {
      let sg = select(1.0, -1.0, ((info >> 10u) & 1u) != 0u);
      x = 0.5 * (x + sg * pstate[po + (info >> 11u)].x + pstate[po + i].pad1);
    }
    pstate[po + i].pad0 = x;
  }
  storageBarrier();

  // normalizeRaw: unit quaternion / normal blocks, then rawToNatural
  for (var i = lid; i < P; i += WG) {
    let info = pinfo[po + i];
    let kind = info & 3u;
    if (((info >> 5u) & 7u) != 0u) { continue; } // not a group leader
    var size = 1u;
    if (kind >= 2u) { size = (info >> 2u) & 7u; }
    var xs = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
    for (var k = 0u; k < size; k++) { xs[k] = pstate[po + i + k].pad0; }
    if (kind >= 2u) {
      var l = 0.0;
      for (var k = 0u; k < size; k++) { l += xs[k] * xs[k]; }
      l = sqrt(l);
      if (l > 0.0) {
        for (var k = 0u; k < size; k++) { xs[k] = xs[k] / l; }
      } else {
        xs[size - 1u] = 1.0;
      }
      var l2 = 0.0;
      for (var k = 0u; k < size; k++) { l2 += xs[k] * xs[k]; }
      l2 = sqrt(l2);
      for (var k = 0u; k < size; k++) {
        var n = select(0.0, 1.0, k == size - 1u);
        if (l2 > 0.0) { n = xs[k] / l2; }
        pstate[po + i + k].x = xs[k];
        pstate[po + i + k].nat = n;
      }
    } else {
      var n = xs[0];
      if (kind == 1u) { n = exp(xs[0]); }
      pstate[po + i].x = xs[0];
      pstate[po + i].nat = n;
    }
  }
}
