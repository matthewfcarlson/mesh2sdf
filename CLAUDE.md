# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Browser-based (WebGPU) tool that converts a triangle mesh into a signed distance field, with the long-term goal of fitting an RPN-encoded primitive SDF to it. `PLANNING.md` holds the original design (pipeline stages, opcode set, phases); `RESEARCH.md` holds prior art and the dated benchmark/status sections for each experiment. Implemented: mesh loading, reference distance field (CPU and GPU, BVH, winding-number signs, normals), the RPN format with CPU/GPU evaluators and loss, the fitter (`src/fit/`, GPU backend in `src/fit-gpu/`), and the 3D view, primitive tree view and build-up animation/recording UI.

## Commands

- `npm run dev` — Vite dev server (needs a WebGPU-capable browser)
- `npm run build` — `tsc && vite build`
- `npm run typecheck` — `tsc --noEmit`
- `npm test` — `vitest run` (Node environment, tests in `tests/**/*.test.ts`, excluding `tests/gpu/`)
- `npm run test:gpu` — real-GPU parity tests (`tests/gpu/*.gpu.test.ts`, `vitest.gpu.config.ts`) run in Node through the `webgpu` package (Dawn bindings; no browser). Skips with a warning when no adapter exists or `SKIP_GPU_TESTS=1`; not run in CI
- Single test file: `npx vitest run tests/obj-loader.test.ts`; by name: `npx vitest run -t "pattern"`
- `npm run q:test-gpu [-- tests/gpu/X.gpu.test.ts]` — run the GPU suite on a remote Mac (gpu host) via the shared job queue; `npm run q:bench -- CMD...` runs any command remotely; `node scripts/queue/mq.mjs status|cancel --all`. Jobs are named `mesh2sdf`, low priority; see `scripts/queue/README.md`. Chrome/Playwright are still never used for tests.
- `node scripts/take-screenshots.mjs` — Playwright screenshots of the app (used by the PR screenshots workflow after a build)
- `node scripts/generate-test-meshes.mjs` — regenerates the sample meshes in `public/meshes/`

CI (`.github/workflows/ci.yml`) runs typecheck, tests, then build on Node 20.

## Architecture

- `src/main.ts` — browser entry point wiring UI, mesh loading, and distance field generation (excluded from coverage).
- `src/mesh/` — `types.ts` (Mesh, BoundingBox and helpers like `boundsCenter`/`boundsSize`), plus `obj-loader.ts` and `stl-loader.ts` parsers. Re-exported via `index.ts`.
- `src/webgpu/context.ts` — device/adapter setup, `WebGPUError`, `isWebGPUSupported`, and buffer/shader-module helpers.
- `src/sdf/distance-field.ts` — builds a padded **cubic** volume around the mesh (`computeVolumeBounds`), uploads mesh buffers, dispatches the compute shader, and returns a 3D texture of signed distances plus bounds/voxel size.
- `src/sdf/bvh.ts` / `src/sdf/gpu-bvh.ts` — triangle BVH (CPU closest-triangle + hierarchical winding) and its GPU buffer packing; `computeDistanceField` uses it for meshes with >= `BVH_TRIANGLE_THRESHOLD` triangles (`GpuFieldOptions.accel` forces either path).
- `src/shaders/mesh-distance.wgsl` — compute shader doing per-voxel nearest-triangle distance (brute force or BVH traversal) and inside/outside sign. It is imported into TS with Vite's `?raw` suffix (typed in `src/vite-env.d.ts`), so it only resolves under Vite/Vitest.
- `src/fit/`, `src/fit-gpu/` — the fitter (greedy beam search, Adam with reverse-mode gradients, symmetry, annealing, grid/surface/hybrid sampling) and its GPU backend. Budgets above 24 primitives use a local joint-refinement mode (up to 256); long chains use a per-link GPU "chain mode" (`CHAIN_MIN_LINKS`) and a CPU culling evaluator (`src/fit/chain-eval.ts`).
- `src/rpn/codegen.ts`, `export-shader.ts`, `src/viz/compiled-raymarch.ts`, `src/ui/export-panel.ts` — compile the RPN tree to a WGSL/GLSL `map()` (bounding-sphere culling) and export WGSL, Shadertoy GLSL or a standalone HTML page. Checked against `evaluateRPN` in Node (`tests/shader-interp.ts`) and on Dawn; exported pages and the GLSL are unverified in a browser.
- `src/viz/raymarch-view.ts`, `raymarch-cull.ts`, `src/shaders/raymarch-grid.wgsl` — raymarcher with a flattened program and GPU-built 32^3 cell masks for culling (300 primitives render in ~8.5 ms); `tree-layout.ts` folds long chains and `animation-plan.ts` batches large builds.
- `src/anim/` — pure, seeded physics for the optional "Fly-in (physics)" build-up animation (`physics.ts`, `presets.ts`, `fly-in.ts`, `ui-controls.ts`); deterministic under video frame stepping.

## Testing notes

`npm test` runs in plain Node with no GPU, so it covers the pure logic (loaders, bounds/volume math, error types, support detection, the fitter and the sample models in `public/meshes/`). GPU dispatch is verified by `npm run test:gpu` (below). **Do not use Chrome/Playwright to test or verify anything**: check GPU work under Node with the Dawn bindings, render images offscreen with Dawn and write PNGs from Node, and report anything that only a browser can check as unverified. Keep local load low: run at most one or two heavy processes at once, and send benchmarks and sweeps to the job queue once it exists rather than running them in parallel on the laptop.

GPU tests (`npm run test:gpu`): `tests/gpu/node-gpu.ts` exports `getNodeGPU()` (shared `{adapter, device, ctx}` or `null`) and `withValidation()`; use `createContextFromDevice(device)` (`src/webgpu/context.ts`) to pass a headless context to `computeDistanceField`. The Dawn `GPU` instance must stay referenced (it is, in `node-gpu.ts`) or GC causes a native segfault. They cover GPU vs CPU distance fields (both sign modes, normals), BVH vs brute force, `sdf-eval.wgsl` vs `evaluateRPN`, `sdf-compare.wgsl` vs `computeLoss`, and `raymarch.wgsl` sdf parity. Normals are compared by fraction because medial-axis voxels have ambiguous normals.

## Journal

Keep `JOURNAL.md` up to date as you work: add a dated entry whenever something goes wrong, a result disappoints, or the user pushes back, saying what went wrong and what the user did not like. Commit and push verified work as you go without asking.
