# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Browser-based (WebGPU) tool that converts a triangle mesh into a signed distance field, with the long-term goal of fitting an RPN-encoded primitive SDF to it. `PLANNING.md` holds the full design (pipeline stages, draft opcode set, phases). Only Phase 1–2 (mesh loading + reference distance field generation) is implemented so far; RPN encoding, evaluation and optimization are planned, not present.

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

## Testing notes

Tests run in plain Node with no GPU, so they cover the pure logic (loaders, bounds/volume math, error types, support detection, and the sample models in `public/meshes/`). GPU dispatch itself isn't unit-tested; verify it in a browser.

GPU tests (`npm run test:gpu`): `tests/gpu/node-gpu.ts` exports `getNodeGPU()` (shared `{adapter, device, ctx}` or `null`) and `withValidation()`; use `createContextFromDevice(device)` (`src/webgpu/context.ts`) to pass a headless context to `computeDistanceField`. The Dawn `GPU` instance must stay referenced (it is, in `node-gpu.ts`) or GC causes a native segfault. They cover GPU vs CPU distance fields (both sign modes, normals), BVH vs brute force, `sdf-eval.wgsl` vs `evaluateRPN`, `sdf-compare.wgsl` vs `computeLoss`, and `raymarch.wgsl` sdf parity. Normals are compared by fraction because medial-axis voxels have ambiguous normals.
