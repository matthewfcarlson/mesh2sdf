import { describe, it, expect } from 'vitest';
import { box, cylinder, evaluateTree, rotateAxisAngle, smoothUnion, sphere, subtract, translate, union } from '../src/rpn';
import {
  appendBounds, chainToTree, evaluateNode, finiteDifferenceGrad, fitFrozen, frozenBounds, frozenObjective,
  makeRng, parameterize, residualLoss, treeToChain, type SampleSet,
} from '../src/fit';

const links = [
  translate(box(0.5, 0.3, 0.3), 0, 0, 0),
  translate(sphere(0.35), 0.45, 0.1, 0),
  translate(rotateAxisAngle(cylinder(0.12, 0.6), 1, 0, 0, 1.57), -0.1, 0, 0),
  translate(sphere(0.2), -0.5, 0.2, 0.1),
];
const tree = union(subtract(union(links[0], links[1]), links[2]), links[3]);

function randomSamples(n: number, seed = 5): SampleSet {
  const rng = makeRng(seed);
  const s: SampleSet = {
    x: new Float64Array(n), y: new Float64Array(n), z: new Float64Array(n),
    ref: new Float64Array(n), weight: new Float64Array(n).fill(1), index: new Uint32Array(n),
  };
  for (let i = 0; i < n; i++) {
    s.x[i] = rng() * 2 - 1; s.y[i] = rng() * 2 - 1; s.z[i] = rng() * 2 - 1;
    s.ref[i] = Math.hypot(s.x[i], s.y[i], s.z[i]) - 0.6;
  }
  return s;
}

describe('left-deep chains', () => {
  it('round-trips a union/subtract tree and rejects others', () => {
    const chain = treeToChain(tree)!;
    expect(chain.map((l) => l.op)).toEqual(['union', 'union', 'subtract', 'union']);
    expect(chainToTree(chain)).toEqual(tree);
    expect(treeToChain(smoothUnion(links[0], links[1], 0.1))).toBeNull();
  });

  it('frozen bounds reproduce the whole tree for every link', () => {
    const s = randomSamples(300);
    const chain = treeToChain(tree)!;
    const vals = chain.map((l) => evaluateNode(l.node, s));
    for (let k = 0; k < chain.length; k++) {
      const { sign, lo, hi } = frozenBounds(chain, vals, k);
      for (let i = 0; i < s.x.length; i++) {
        const v = Math.min(Math.max(sign * vals[k][i], lo[i]), hi[i]);
        expect(v).toBeCloseTo(evaluateTree(tree, [s.x[i], s.y[i], s.z[i]]), 12);
      }
    }
    // appending to a frozen tree
    const whole = evaluateNode(tree, s), extra = evaluateNode(links[1], s);
    const b = appendBounds(whole, 'subtract', s.x.length);
    const full = evaluateNode(subtract(tree, links[1]), s);
    for (let i = 0; i < s.x.length; i++) expect(Math.min(Math.max(b.sign * extra[i], b.lo[i]), b.hi[i])).toBeCloseTo(full[i], 12);
  });

  it('frozen objective gradient matches finite differences', () => {
    const s = randomSamples(200);
    const chain = treeToChain(tree)!;
    const vals = chain.map((l) => evaluateNode(l.node, s));
    for (const k of [1, 2]) {
      const { param, raw } = parameterize(chain[k].node);
      const { f } = frozenObjective(param, s, frozenBounds(chain, vals, k), { negative: 3, signMismatch: 2, clamp: 0.4 });
      const g = new Float64Array(param.size);
      f(Float64Array.from(raw), g);
      const fd = finiteDifferenceGrad((x) => f(x), Float64Array.from(raw), 1e-6);
      for (let i = 0; i < param.size; i++) expect(g[i]).toBeCloseTo(fd[i], 4);
    }
  });

  it('fitFrozen recovers a perturbed link', () => {
    const s = randomSamples(800);
    const chain = treeToChain(tree)!;
    s.ref = evaluateNode(tree, s);
    const vals = chain.map((l) => evaluateNode(l.node, s));
    const start = translate(sphere(0.25), 0.35, 0.2, 0.05);
    const bounds = frozenBounds(chain, vals, 1);
    const r = fitFrozen(start, s, bounds, { iterations: 200, lengthScale: 2 });
    const before = residualLoss(evaluateNode(chainToTree(chain.map((l, j) => (j === 1 ? { ...l, node: start } : l))), s), s.ref, s.weight);
    expect(r.loss).toBeLessThan(0.05 * before);
  });
});
