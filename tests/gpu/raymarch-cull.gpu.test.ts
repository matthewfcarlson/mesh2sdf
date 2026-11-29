/**
 * Culling grid (raymarch-grid.wgsl + masked interpreters in raymarch.wgsl)
 * against plain interpretation and the CPU mirror (raymarch-cull.ts).
 */
import { describe, expect, it } from 'vitest';
import { encodeRPN } from '../../src/rpn/encode';
import type { BoundingBox } from '../../src/mesh/types';
import { RaymarchView, probeRaymarchSdf, cullingParams, type RaymarchStyle } from '../../src/viz/raymarch-view';
import { evaluateWithOwner } from '../../src/viz/raymarch-cpu';
import { buildCullGrid, cellIndex, flattenProgram } from '../../src/viz/raymarch-cull';
import { rng, syntheticChain } from '../synthetic-programs';
import { getNodeGPU, nodeGpuSkipReason, withValidation } from './node-gpu';

const gpu = await getNodeGPU();
if (!gpu) console.warn(`skipping culling GPU tests: ${nodeGpuSkipReason}`);

const B: BoundingBox = { min: { x: -1.3, y: -1.3, z: -1.3 }, max: { x: 1.3, y: 1.3, z: 1.3 } };
const R = 1.3;

function randomPoints(n: number, seed: number, ext = 1.6): Float32Array {
  const r = rng(seed);
  const p = new Float32Array(n * 3);
  for (let i = 0; i < p.length; i++) p[i] = (r() * 2 - 1) * ext;
  return p;
}

describe.skipIf(!gpu)('raymarch culling grid on the GPU', () => {
  it.each([[8, 1], [64, 2], [200, 3]])('%i primitives: masked evaluation is exact, far cells are lower bounds', async (n, seed) => {
    const { device } = gpu!;
    const enc = encodeRPN(syntheticChain(n, { seed }));
    const pts = randomPoints(6000, seed + 10);
    const cull = { bounds: B, sceneRadius: R, resolution: 24 };
    const grow = { growPrimitive: Math.floor(n / 2), growLast: Math.floor(n / 2) + 2, growAmount: 0.4 };
    for (const g of [{}, grow]) {
      const full = await withValidation(device, () => probeRaymarchSdf(device, enc, pts, { ...g, flat: false }));
      const culled = await withValidation(device, () => probeRaymarchSdf(device, enc, pts, { ...g, cull }));
      const { farThreshold } = cullingParams(B, R, 24);
      let exactD = 0, owner = 0, far = 0, maxDiff = 0;
      for (let i = 0; i < pts.length / 3; i++) {
        const fd = full[4 * i], cd = culled[4 * i];
        maxDiff = Math.max(maxDiff, Math.abs(fd - cd));
        if (fd === cd) exactD++;
        if (full[4 * i + 1] === culled[4 * i + 1]) owner++;
        const fdd = full[4 * i + 3], cdd = culled[4 * i + 3];
        if (Math.abs(cdd - fdd) > 2e-5) {
          // far cell: a lower bound at or above the threshold
          expect(cdd).toBeGreaterThanOrEqual(farThreshold);
          expect(cdd).toBeLessThanOrEqual(fdd + 1e-5);
          far++;
        }
      }
      // flat (affine folded into leaves) vs raw interpretation: float32 rounding only
      expect(maxDiff).toBeLessThan(2e-5);
      expect(exactD).toBeGreaterThan(0);
      expect(owner).toBeGreaterThan(pts.length / 3 * 0.999);
      expect(far).toBeGreaterThan(0);
    }
  });

  it('highlight program distance matches the CPU mirror, also for ranges', async () => {
    const { device } = gpu!;
    const enc = encodeRPN(syntheticChain(40, { seed: 4 }));
    const pts = randomPoints(500, 9);
    const out = await withValidation(device, () => probeRaymarchSdf(device, enc, pts, { highlight: 7, growPrimitive: 7, growAmount: 0.5, cull: { bounds: B, sceneRadius: R } }));
    const outRange = await withValidation(device, () => probeRaymarchSdf(device, enc, pts, { highlight: 7, highlightLast: 9 }));
    for (let i = 0; i < 500; i++) {
      const q: [number, number, number] = [pts[3 * i], pts[3 * i + 1], pts[3 * i + 2]];
      expect(out[4 * i + 2]).toBeCloseTo(evaluateWithOwner(enc, q, { highlight: 7, growPrimitive: 7, growAmount: 0.5 }).hd, 4);
      const hd = Math.min(...[7, 8, 9].map((h) => evaluateWithOwner(enc, q, { highlight: h }).hd));
      expect(outRange[4 * i + 2]).toBeCloseTo(hd, 4);
    }
  });

  it('agrees with the CPU grid mirror on which cells are far', async () => {
    const { device } = gpu!;
    const enc = encodeRPN(syntheticChain(50, { seed: 6 }));
    const { layout, farThreshold } = cullingParams(B, R, 16);
    const cpu = buildCullGrid(flattenProgram(enc)!, layout);
    const pts = randomPoints(3000, 3);
    const out = await withValidation(device, () => probeRaymarchSdf(device, enc, pts, { cull: { bounds: B, sceneRadius: R, resolution: 16 } }));
    let checked = 0;
    for (let i = 0; i < 3000; i++) {
      const q: [number, number, number] = [pts[3 * i], pts[3 * i + 1], pts[3 * i + 2]];
      const c = cellIndex(layout, q);
      if (c < 0) continue;
      const lo = cpu.lo[c];
      if (Math.abs(lo - farThreshold) < 1e-3) continue; // float32 vs float64 at the boundary
      const exact = evaluateWithOwner(enc, q).d;
      if (lo >= farThreshold) { expect(out[4 * i + 3]).toBeCloseTo(lo, 3); checked++; }
      else expect(out[4 * i + 3]).toBeCloseTo(exact, 4);
    }
    expect(checked).toBeGreaterThan(100);
  });

  it('flat, flat + grid and raw interpreters agree bit for bit where culling is exact', async () => {
    const { device } = gpu!;
    const enc = encodeRPN(syntheticChain(120, { seed: 8 }));
    const pts = randomPoints(4000, 21);
    const flat = await withValidation(device, () => probeRaymarchSdf(device, enc, pts));
    const grid = await withValidation(device, () => probeRaymarchSdf(device, enc, pts, { cull: { bounds: B, sceneRadius: R } }));
    let same = 0;
    for (let i = 0; i < 4000; i++) {
      // masked interpretation runs the same f32 operations on the kept operands
      if (flat[4 * i] === grid[4 * i] && flat[4 * i + 1] === grid[4 * i + 1]) same++;
    }
    expect(same).toBeGreaterThan(4000 * 0.995);
  });

  it('programs that cannot be flattened fall back to the raw interpreter', async () => {
    const { device } = gpu!;
    const enc = encodeRPN(syntheticChain(10, { seed: 2 }));
    const data = new Float32Array(enc.data);
    // unknown opcode right before END makes the program invalid for both paths
    const n = enc.count;
    const bad = new Float32Array(data.length + 8); bad.set(data); bad[n * 8] = 0x7e;
    const pts = randomPoints(64, 1);
    const out = await withValidation(device, () => probeRaymarchSdf(device, bad, pts, { cull: { bounds: B, sceneRadius: R } }));
    for (let i = 0; i < 64; i++) expect(Number.isNaN(out[4 * i])).toBe(true);
  });

  // ---------------------------------------------------------------- full frames
  const W = 192, H = 144;
  async function frame(view: RaymarchView, style: Partial<RaymarchStyle>): Promise<Uint8Array> {
    view.setStyle(style);
    view.render();
    return view.readPixels();
  }
  function hitStats(a: Uint8Array, b: Uint8Array) {
    let hitA = 0, hitSame = 0, bothHit = 0, ownerSame = 0;
    for (let i = 0; i < a.length; i += 4) {
      const ha = a[i] > 127, hb = b[i] > 127;
      if (ha) hitA++;
      if (ha === hb) hitSame++;
      if (ha && hb) { bothHit++; if (a[i + 1] === b[i + 1] && a[i + 2] === b[i + 2]) ownerSame++; }
    }
    const px = a.length / 4;
    return { hitFrac: hitA / px, hitAgree: hitSame / px, ownerAgree: bothHit ? ownerSame / bothHit : 1 };
  }
  function imageStats(a: Uint8Array, b: Uint8Array) {
    let sum = 0, big = 0;
    for (let i = 0; i < a.length; i += 4) {
      const d = Math.max(Math.abs(a[i] - b[i]), Math.abs(a[i + 1] - b[i + 1]), Math.abs(a[i + 2] - b[i + 2]));
      sum += d;
      if (d > 24) big++;
    }
    return { meanAbs: sum / (a.length / 4), bigFrac: big / (a.length / 4) };
  }

  it.each([[24, 11], [128, 12], [300, 13]])('%i primitives: culled frames match the unculled raw interpreter (hits, owners, shaded image)', async (n, seed) => {
    const { device } = gpu!;
    const enc = encodeRPN(syntheticChain(n, { seed }));
    const view = new RaymarchView(device, { width: W, height: H });
    try {
      view.setProgram(enc, B);
      view.setCamera({ azimuth: 35, elevation: 20 });
      view.setStyle({ farCells: true });
      const states: { name: string; apply: () => void }[] = [
        { name: 'plain', apply: () => { view.setGrow(null); view.setHighlight(null); } },
        { name: 'grow + highlight range', apply: () => { view.setGrow(Math.floor(n / 2), 0.45, Math.floor(n / 2) + 3); view.setHighlight(Math.floor(n / 3), Math.floor(n / 3) + 2); } },
      ];
      for (const st of states) {
        st.apply();
        const raw = { culling: false, flatProgram: false };
        const rawHits = await withValidation(device, () => frame(view, { ...raw, debugHits: true }));
        const flatHits = await withValidation(device, () => frame(view, { culling: false, flatProgram: true, debugHits: true }));
        const culledHits = await withValidation(device, () => frame(view, { culling: true, farCells: true, debugHits: true }));
        const nearHits = await withValidation(device, () => frame(view, { culling: true, farCells: false, debugHits: true }));
        expect(view.getCullingGrid()).not.toBeNull();
        const rawImg = await withValidation(device, () => frame(view, { ...raw, debugHits: false }));
        const culledImg = await withValidation(device, () => frame(view, { culling: true, farCells: true, debugHits: false }));
        const hc = hitStats(rawHits, culledHits), hf = hitStats(rawHits, flatHits), im = imageStats(rawImg, culledImg);
        // masks alone (no far-cell bounds): the same f32 operations as the flat interpreter, so identical output
        expect(Buffer.compare(Buffer.from(nearHits), Buffer.from(flatHits))).toBe(0);
        console.log(`[cull frames] n=${n} ${st.name}: hits ${(hc.hitFrac * 100).toFixed(1)}%, culled vs raw hit agree ${hc.hitAgree.toFixed(5)} owner agree ${hc.ownerAgree.toFixed(5)}; flat vs raw ${hf.hitAgree.toFixed(5)} / ${hf.ownerAgree.toFixed(5)}; image mean |d| ${im.meanAbs.toFixed(3)}/255, >24: ${(im.bigFrac * 100).toFixed(3)}%`);
        expect(hc.hitFrac).toBeGreaterThan(0.05);
        expect(hc.hitAgree).toBeGreaterThan(0.998);
        // far-cell bounds change the step sequence, so the hit point moves within the hit tolerance
        // and owners flip on some boundary pixels (more boundaries with more primitives)
        expect(hc.ownerAgree).toBeGreaterThan(0.99);
        expect(hf.hitAgree).toBeGreaterThan(0.998);
        expect(im.meanAbs).toBeLessThan(1.0);
        expect(im.bigFrac).toBeLessThan(0.005);
      }
    } finally {
      view.destroy();
    }
  });
});
