import { describe, expect, it } from 'vitest';
import * as T from '../src/rpn/tree';
import {
  decideRejectBatch, parallel, runFitCpu, runGroupCpu, runJobs, type FitGen, type FitJob, type JobResult,
} from '../src/fit/jobs';
import type { SampleSet } from '../src/fit/samples';

const S = {} as SampleSet;
const opts = { iterations: 30, lr: 0.02, lengthScale: 1 };

/** A fake job whose CPU run "converges" to `final`, passing through `at20` at iteration 20. */
function job(final: number, at20: number, log: string[], name: string, extra: Partial<FitJob> = {}): FitJob {
  return {
    kind: 'frozen', tree: T.sphere(1), samples: S, opts, ...extra,
    cpu: (abort) => {
      log.push(name);
      if (abort?.(20, at20)) return { loss: at20, nodes: [] };
      return { loss: final, nodes: [] };
    },
  };
}

describe('fit job batches', () => {
  it("CPU 'keep' rejection compares against the keep-th best finished job", () => {
    const log: string[] = [];
    const r = runGroupCpu({
      jobs: [job(1, 2, log, 'a'), job(2, 3, log, 'b'), job(0.5, 5, log, 'c'), job(0.4, 3.9, log, 'd')],
      reject: { type: 'keep', at: 20, keep: 2, factor: 2 },
    });
    // after a, b: keep-th best = 2 -> c (5 > 4) is rejected, d (3.9) is not
    expect(r.map((x) => x.loss)).toEqual([1, 2, 5, 0.4]);
  });

  it("'gain' and 'best' policies (CPU and batch)", () => {
    const log: string[] = [];
    const gainJobs = [job(6, 8, log, 'a'), job(9, 9.6, log, 'b', { nprim: 2, bias: 1.3 }), job(7, 9, log, 'c')];
    // base 10: a gains 4 (best 4); b at 20 gains 0.2/prim < 2 -> rejected; c gains 1 < 2 -> rejected
    expect(runGroupCpu({ jobs: gainJobs, reject: { type: 'gain', at: 20, base: 10, fraction: 0.5 } }).map((x) => x.loss)).toEqual([6, 9.6, 9]);
    expect(decideRejectBatch({ type: 'gain', at: 20, base: 10, fraction: 0.5 }, gainJobs, [8, 9.6, 9.2])).toEqual([false, true, true]);
    const bestJobs = [job(1, 3, log, 'a'), job(2, 1.6, log, 'b'), job(2, 1.4, log, 'c')];
    expect(runGroupCpu({ jobs: bestJobs, reject: { type: 'best', at: 20, factor: 1.5 } }).map((x) => x.loss)).toEqual([1, 1.6, 2]);
    expect(decideRejectBatch({ type: 'best', at: 20, factor: 1.5 }, bestJobs, [3, 1.6, NaN])).toEqual([true, false, false]);
    expect(decideRejectBatch({ type: 'keep', at: 20, keep: 1, factor: 2 }, bestJobs, [3, 1, 2.5])).toEqual([true, false, true]);
    expect(decideRejectBatch({ type: 'keep', at: 20, keep: 3, factor: 2 }, bestJobs, [3, 1, 2.5])).toEqual([false, false, false]);
  });

  it('parallel: sequential order vs lockstep merging give the same values', () => {
    const mk = (tag: string, rounds: number) => (function* (): FitGen<string> {
      let acc = tag;
      for (let r = 0; r < rounds; r++) {
        const res = yield* runJobs([0, 1].map((i) => ({ kind: 'full', tree: T.sphere(1), samples: S, opts, cpu: () => ({ loss: r * 10 + i, nodes: [] }) } as FitJob)));
        acc += res.map((x: JobResult) => x.loss).join('');
      }
      return acc;
    })();
    const seq = runFitCpu(parallel([mk('a', 2), mk('b', 3), mk('c', 0)], false));
    const sizes: number[] = [];
    const lock = parallel([mk('a', 2), mk('b', 3), mk('c', 0)], true);
    let r = lock.next(undefined as never);
    while (!r.done) {
      sizes.push(r.value.length);
      r = lock.next(r.value.map(runGroupCpu));
    }
    expect(r.value).toEqual(seq);
    expect(seq).toEqual(['a011011', 'b0110112021', 'c']);
    expect(sizes).toEqual([2, 2, 1]); // a and b merged in rounds 1-2, b alone in round 3
  });
});
