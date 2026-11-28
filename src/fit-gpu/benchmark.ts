/**
 * CPU refine() vs GPU refineBatch benchmark (runs in Node via Dawn or in a
 * browser; see scripts/bench-fit-gpu.ts). Every case refines K candidate
 * starts for a fixed iteration count (no early stopping) on the same samples
 * and reports time per Adam step and per refine on both backends plus the
 * final-loss agreement.
 */

import { BatchEvaluator, compileProgram } from '../fit/program';
import { parameterize } from '../fit/params';
import { refine } from '../fit/optimize';
import { makeRng, selectSamples, type ReferenceField, type SampleSet } from '../fit/samples';
import * as T from '../rpn/tree';
import type { SdfNode } from '../rpn/tree';
import { GpuRefiner } from './refiner';

export interface BenchCase {
  name: string;
  /** K candidate starts (same or different templates) */
  starts: SdfNode[];
  samples: SampleSet;
  lengthScale: number;
}

export interface BenchRow {
  name: string;
  K: number;
  samples: number;
  params: number;
  iterations: number;
  cpuMsPerStep: number;
  gpuMsPerStep: number;
  cpuMsPerRefine: number;
  gpuMsBatch: number;
  speedupStep: number;
  speedupBatch: number;
  /** max over candidates of |L_gpu - L_cpu| / L_cpu (final best loss) */
  lossRelDiff: number;
}

const now = () => (typeof performance !== 'undefined' ? performance.now() : Date.now());

/** Field-relative random start trees: chains of `n` rotated/translated primitives around the centre. */
export function randomChain(n: number, field: ReferenceField, seed: number, smooth = false): SdfNode {
  const rng = makeRng(seed);
  const b = field.bounds;
  const c = [(b.min.x + b.max.x) / 2, (b.min.y + b.max.y) / 2, (b.min.z + b.max.z) / 2];
  const e = (b.max.x - b.min.x) / 2;
  const prim = (k: number): SdfNode => {
    const s = e * (0.15 + 0.2 * rng());
    const shape = [T.box(s, s * 0.8, s * 0.6), T.sphere(s), T.cylinder(s * 0.6, s), T.torus(s, s * 0.35)][k % 4];
    const rot = T.rotateAxisAngle(shape, rng() - 0.5, rng() - 0.5, rng() - 0.5, rng() * 2);
    return T.translate(rot, c[0] + (rng() - 0.5) * e, c[1] + (rng() - 0.5) * e, c[2] + (rng() - 0.5) * e);
  };
  let t = prim(0);
  for (let k = 1; k < n; k++) {
    const p = prim(k);
    t = k % 3 === 2 ? T.subtract(t, p) : smooth ? T.smoothUnion(t, p, e * 0.05) : T.union(t, p);
  }
  return t;
}

/** Standard case list on one reference field (samples as fitMesh would select them). */
export function standardCases(field: ReferenceField, Ks: number[] = [1, 16, 32]): BenchCase[] {
  const samples = selectSamples(field);
  const b = field.bounds;
  const e = (b.max.x - b.min.x) / 2;
  const c: [number, number, number] = [(b.min.x + b.max.x) / 2, (b.min.y + b.max.y) / 2, (b.min.z + b.max.z) / 2];
  const jitter = (k: number) => [Math.sin(k * 1.7) * e * 0.05, Math.cos(k * 2.3) * e * 0.05, Math.sin(k * 0.7) * e * 0.05];
  const families: Record<string, (k: number) => SdfNode> = {
    sphere: (k) => { const j = jitter(k); return T.translate(T.sphere(e * (0.4 + 0.01 * k)), c[0] + j[0], c[1] + j[1], c[2] + j[2]); },
    rotated_box: (k) => { const j = jitter(k); return T.translate(T.rotateAxisAngle(T.box(e * 0.4, e * 0.3, e * 0.35), 1, 0.5 + 0.01 * k, 0.2, 0.3), c[0] + j[0], c[1] + j[1], c[2] + j[2]); },
    two_spheres: (k) => T.union(T.translate(T.sphere(e * 0.3), c[0] - e * (0.3 + 0.01 * k), c[1], c[2]), T.translate(T.sphere(e * 0.3), c[0] + e * 0.3, c[1], c[2])),
    chain3: (k) => randomChain(3, field, 100 + k),
    chain6: (k) => randomChain(6, field, 200 + k, true),
  };
  return Object.entries(families).flatMap(([name, f]) =>
    Ks.map((K) => ({ name, starts: Array.from({ length: K }, (_, k) => f(k)), samples, lengthScale: e * 2 })));
}

export async function runBenchmark(
  device: GPUDevice,
  cases: BenchCase[],
  options: { iterations?: number; lr?: number; maxCpuRefines?: number; log?: (s: string) => void } = {}
): Promise<BenchRow[]> {
  const iterations = options.iterations ?? 100;
  const lr = options.lr ?? 0.02;
  const maxCpu = options.maxCpuRefines ?? 4;
  const log = options.log ?? (() => {});
  const refiner = new GpuRefiner(device);
  const rows: BenchRow[] = [];
  for (const bc of cases) {
    const opts = { iterations, lr, lengthScale: bc.lengthScale };
    const gs = refiner.uploadSamples(bc.samples);
    const items = bc.starts.map((s) => parameterize(s));
    const jobs = items.map((it) => ({ param: it.param, raw: it.raw }));
    // warm-up (pipeline compile) with 2 iterations
    await refiner.refineBatch(jobs, gs, { ...opts, iterations: 2 });
    const tg = now();
    const gpu = await refiner.refineBatch(jobs, gs, opts);
    const gpuMs = now() - tg;
    // CPU: refine a subset serially (extrapolated per refine), plus one bare step timing
    const nCpu = Math.min(maxCpu, items.length);
    let lossRel = 0;
    const tc = now();
    for (let k = 0; k < nCpu; k++) {
      const r = refine({ param: items[k].param, raw: items[k].raw }, bc.samples, opts);
      lossRel = Math.max(lossRel, Math.abs(gpu[k].loss - r.loss) / r.loss);
    }
    const cpuPerRefine = (now() - tc) / nCpu;
    const ev = new BatchEvaluator(compileProgram(items[0].param), bc.samples);
    const g = new Float64Array(items[0].param.size);
    const reps = 20;
    const ts = now();
    for (let i = 0; i < reps; i++) ev.lossAndGrad(items[0].raw, bc.samples.ref, bc.samples.weight, g);
    const cpuStep = (now() - ts) / reps;
    gs.destroy();
    const K = bc.starts.length;
    const row: BenchRow = {
      name: bc.name, K, samples: bc.samples.x.length, params: items[0].param.size, iterations,
      cpuMsPerStep: cpuStep, gpuMsPerStep: gpuMs / (iterations + 1),
      cpuMsPerRefine: cpuPerRefine, gpuMsBatch: gpuMs,
      speedupStep: (cpuStep * K) / (gpuMs / (iterations + 1)),
      speedupBatch: (cpuPerRefine * K) / gpuMs,
      lossRelDiff: lossRel,
    };
    rows.push(row);
    log(formatRow(row));
  }
  return rows;
}

export function formatRow(r: BenchRow): string {
  const f = (x: number, d = 2) => x.toFixed(d).padStart(8);
  return `${r.name.padEnd(12)} K=${String(r.K).padStart(2)} N=${String(r.samples).padStart(6)} P=${String(r.params).padStart(3)}`
    + ` | CPU step ${f(r.cpuMsPerStep, 3)}ms x K = ${f(r.cpuMsPerStep * r.K)}ms  GPU step(all K) ${f(r.gpuMsPerStep, 3)}ms  => ${f(r.speedupStep, 1)}x`
    + ` | CPU refines ${f(r.cpuMsPerRefine * r.K, 0)}ms  GPU batch ${f(r.gpuMsBatch, 0)}ms => ${f(r.speedupBatch, 1)}x | dL ${r.lossRelDiff.toExponential(1)}`;
}
