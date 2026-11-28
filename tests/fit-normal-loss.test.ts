import { describe, it, expect } from 'vitest';
import * as fs from 'fs';
import * as path from 'path';
import {
  box, cylinder, intersect, plane, rotateAxisAngle, scale, smoothUnion, sphere, subtract, torus, translate, union,
  type SdfNode,
} from '../src/rpn';
import {
  BatchEvaluator, NormalObjective, compileProgram, finiteDifferenceGrad, fitMesh, makeObjective, makeRng,
  normalErrorOnField, parameterize, referenceNormals, voxelSizeOf, type SampleSet,
} from '../src/fit';
import { parseOBJ } from '../src/mesh/obj-loader';
import { computeDistanceFieldCPU } from '../src/sdf/cpu-distance-field';

const kitchenSink: SdfNode = smoothUnion(
  subtract(
    translate(rotateAxisAngle(box(0.4, 0.3, 0.2), 1, 2, 0.5, 0.7), 0.1, -0.2, 0.05),
    scale(translate(cylinder(0.15, 0.5), 0.05, 0, 0.1), 1.3)
  ),
  intersect(
    union(translate(sphere(0.3), -0.4, 0.3, 0), rotateAxisAngle(torus(0.35, 0.1), 0, 0, 1, 0.4)),
    plane(0.2, 1, 0.1, 0.25)
  ),
  0.12
);

function randomSamples(n: number, seed = 5): SampleSet {
  const rng = makeRng(seed);
  const s: SampleSet = {
    x: new Float64Array(n), y: new Float64Array(n), z: new Float64Array(n),
    ref: new Float64Array(n), weight: new Float64Array(n), index: new Uint32Array(n),
    nx: new Float64Array(n), ny: new Float64Array(n), nz: new Float64Array(n),
  };
  for (let i = 0; i < n; i++) {
    s.x[i] = rng() * 2 - 1; s.y[i] = rng() * 2 - 1; s.z[i] = rng() * 2 - 1;
    s.ref[i] = (rng() - 0.5) * 0.2;
    s.weight[i] = 0.5 + rng();
    const v = [rng() - 0.5, rng() - 0.5, rng() - 0.5];
    const l = Math.hypot(...v);
    s.nx![i] = v[0] / l; s.ny![i] = v[1] / l; s.nz![i] = v[2] / l;
  }
  return s;
}

describe('NormalObjective', () => {
  const { param, raw } = parameterize(kitchenSink);
  const prog = compileProgram(param);
  const samples = randomSamples(300);

  for (const creaseRobust of [true, false]) it(`analytic gradient matches central finite differences (creaseRobust ${creaseRobust})`, () => {
    const obj = new NormalObjective(prog, samples, { weight: 0.7, eikonalWeight: 0.3, band: 1, h: 0.01, creaseRobust });
    expect(obj.n).toBe(300);
    const g = new Float64Array(param.size);
    const L = obj.lossAndGrad(raw, g);
    expect(L).toBeGreaterThan(0);
    const fd = finiteDifferenceGrad((x) => obj.lossAndGrad(x), Float64Array.from(raw), 1e-6);
    for (let i = 0; i < param.size; i++) expect(g[i]).toBeCloseTo(fd[i], 4);
    expect(Math.max(...g.map(Math.abs))).toBeGreaterThan(1e-3);
  });

  it('subsamples to maxSamples', () => {
    expect(new NormalObjective(prog, samples, { weight: 1, band: 1, h: 0.01, maxSamples: 50 }).n).toBe(50);
  });

  it('makeObjective combines distance and normal terms with a consistent gradient', () => {
    const term = { weight: 0.02, eikonalWeight: 0.01, band: 0.08, h: 0.01 };
    const { f, loss, distanceLoss, normal } = makeObjective(param, samples, 'analytic', undefined, term);
    expect(normal).not.toBeNull();
    expect(normal!.n).toBeGreaterThan(20);
    expect(normal!.n).toBeLessThan(300);
    const x = Float64Array.from(raw);
    const g = new Float64Array(param.size);
    const L = f(x, g);
    expect(L).toBeCloseTo(loss(x), 12);
    expect(L).toBeGreaterThan(distanceLoss(x));
    const fd = finiteDifferenceGrad(loss, x, 1e-6);
    for (let i = 0; i < param.size; i++) expect(g[i]).toBeCloseTo(fd[i], 4);
  });

  it('is ~0 when the candidate is the reference shape', () => {
    // Reference normals = exact gradient of the same box, away from its creases.
    const tree = translate(rotateAxisAngle(box(0.4, 0.3, 0.2), 1, 0, 0, 0.3), 0.1, 0, 0);
    const p = parameterize(tree);
    const s = randomSamples(400, 9);
    const ev = new BatchEvaluator(compileProgram(p.param), s);
    s.ref = Float64Array.from(ev.forward(p.raw));
    const h = 1e-6;
    const shifted = (axis: number, d: number) => {
      const q = { x: Float64Array.from(s.x), y: Float64Array.from(s.y), z: Float64Array.from(s.z) };
      const c = [q.x, q.y, q.z][axis];
      for (let i = 0; i < c.length; i++) c[i] += d;
      return Float64Array.from(new BatchEvaluator(compileProgram(p.param), q).forward(p.raw));
    };
    const gs = [0, 1, 2].map((a) => {
      const fp = shifted(a, h), fm = shifted(a, -h);
      return fp.map((v, i) => (v - fm[i]) / (2 * h));
    });
    for (let i = 0; i < s.ref.length; i++) {
      const l = Math.hypot(gs[0][i], gs[1][i], gs[2][i]);
      s.nx![i] = gs[0][i] / l; s.ny![i] = gs[1][i] / l; s.nz![i] = gs[2][i] / l;
    }
    const obj = new NormalObjective(compileProgram(p.param), s, { weight: 1, eikonalWeight: 1, band: 10, h: 1e-3 });
    const t = obj.terms(p.raw);
    // only samples within h of the box's medial creases contribute
    expect(t.normal).toBeLessThan(0.01);
    expect(t.eikonal).toBeLessThan(0.01);
  });
});

describe('fitMesh with the normal term', () => {
  const load = (f: string) =>
    computeDistanceFieldCPU(parseOBJ(fs.readFileSync(path.join(__dirname, '..', 'public', 'meshes', f), 'utf-8')), {
      resolution: 20, withNormals: true,
    });

  it('referenceNormals falls back to grid gradients without field normals', () => {
    const field = load('cube.obj');
    const fb = referenceNormals({ data: field.data, resolution: field.resolution, bounds: field.bounds });
    let agree = 0, near = 0;
    for (let i = 0; i < field.data.length; i++) {
      if (Math.abs(field.data[i]) > voxelSizeOf(field)) continue;
      near++;
      const c = fb[i * 3] * field.normals![i * 3] + fb[i * 3 + 1] * field.normals![i * 3 + 1] + fb[i * 3 + 2] * field.normals![i * 3 + 2];
      if (c > 0.9) agree++;
    }
    expect(agree / near).toBeGreaterThan(0.8);
  });

  for (const [file, kind] of [['cube.obj', 'box'], ['sphere.obj', 'sphere'], ['cylinder.obj', 'cylinder']]) {
    it(`${file} still -> one ${kind}, normals near the surface agree`, () => {
      const field = load(file);
      const vs = voxelSizeOf(field);
      const fit = fitMesh(field, { normalWeight: 1, eikonalWeight: 0.1, restarts: 0 });
      expect(fit.primitiveCount).toBe(1);
      expect(fit.history[0].kind.startsWith(kind)).toBe(true);
      expect(Math.sqrt(fit.loss) / vs).toBeLessThan(0.1);
      expect(fit.objective).toBeGreaterThanOrEqual(fit.loss);
      expect(fit.normalError.count).toBeGreaterThan(0);
      expect(fit.normalError.meanAngleDeg).toBeLessThan(6);
    });
  }

  it('normalErrorOnField flags a rounded fit of a sharp cube', () => {
    const field = load('cube.obj');
    const err = (tree: SdfNode) => {
      const { param, raw } = parameterize(tree);
      return normalErrorOnField(field, (p) => new BatchEvaluator(compileProgram(param), p).forward(raw));
    };
    const sharp = err(box(0.5, 0.5, 0.5));
    const round = err(sphere(0.6));
    expect(sharp.maxAngleDeg).toBeLessThan(1);
    expect(round.meanAngleDeg).toBeGreaterThan(5 * sharp.meanAngleDeg + 5);
  });
});
