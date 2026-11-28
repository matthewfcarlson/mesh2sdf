# Research Notes

Prior art and ideas relevant to fitting an RPN-encoded primitive SDF to a mesh.
Source: a web search done during development. The search agent worked from search
results and snippets and did not fetch the pages, so venues, details and code
availability marked *(unverified)* still need checking before citing.

## 1. Fitting primitives / CSG to SDFs, meshes, point clouds

| Work | Notes |
|---|---|
| **Marching-Primitives** (Liu, Wu, Ruan, Chirikjian; CVPR 2023) — arXiv 2303.13190 | Closest to our problem: takes an SDF, grows superquadrics from connected voxel regions at different SDF levels. MATLAB code (github.com/ChirikjianLab/Marching-Primitives). |
| **Superquadrics Revisited** (Paschalidou et al.; CVPR 2019) — arXiv 1904.09970 | Unsupervised superquadric parsing with an analytic Chamfer loss. |
| **Efficient RANSAC for Point-Cloud Shape Detection** (Schnabel, Wahl, Klein; CGF 26(2), 2007) | Planes, spheres, cylinders, cones, tori. Good proposal source. Ships in CGAL *(unverified)*. |
| **CoACD** (Wei et al.; TOG 2022) — arXiv 2205.02961 | Collision-aware convex decomposition. MIT C++ code with a Python package. |
| **InverseCSG** (Du et al.; SIGGRAPH Asia 2018) | RANSAC primitive detection, then program search over CSG. *(venue/code unverified)* |
| **CSGNet** (Sharma et al., 2018) | RNN, needs supervision. *(unverified)* |
| **UCSG-Net** — arXiv 2006.09102 | Unsupervised box/sphere primitives plus operations. |
| **BSP-Net** — arXiv 1911.06971 | Union-only convex decomposition. |
| **CAPRI-Net** (CVPR 2022) — arXiv 2104.05652; **D²CSG** (NeurIPS 2023) — arXiv 2301.11497; **CSG-Stump** — arXiv 2108.11305 | Learned CSG with restricted structures (e.g. cover shape minus residual shape). Need training data. |
| Survey: *A Survey of Methods for Converting Unstructured Data to CSG Models* — arXiv 2305.01220 | Map of the area. |

No WebGPU or real-time mesh-to-SDF-primitives project was found, so this
combination may be fairly novel.

## 2. SDF operation trees / lists evaluated on the GPU

- **Jonathan Swerdlow** — jonathanswerdlow.com/misc. Early-stage CSG tree of SDFs
  rendered by a GPU stack-based interpreter; lists minimizing stack size as an
  open problem. Closest match to our interpreter design.
- **Media Molecule, *Dreams*** (Alex Evans; SIGGRAPH 2015 "Learning from Failure",
  advances.realtimerendering.com/s2015/). Models are flat *edit lists*
  (1 to 100,000 edits), each a primitive with a transform, evaluated into SDFs.
- **Matt Keeter, "Massively Parallel Rendering of Complex Closed-Form Implicit
  Surfaces"** (TOG 2020, mattkeeter.com/research/mpr). GPU evaluation with interval
  arithmetic to skip empty regions and build shortened per-tile expressions.
- **Fidget** (github.com/mkeeter/fidget). Pipeline: math tree, deduplicated graph,
  SSA tape, register-allocated bytecode, then interpreter or JIT. libfive is the
  predecessor.
- **kylebeck/sdf** (compiles CSG tree to one fused Taichi GPU kernel) and **sdf-js**
  (tree to WebGL fragment shader): code generation rather than interpretation.
- Unity: Clayxels (commercial), TheAllenChou/unity-ray-marching (BVH over
  primitives), EmmetOT/IsoMesh. Curated list: github.com/CedricGuillemet/SDF.

## 3. Differentiable / program-synthesis approaches

- **PLAD** — arXiv 2011.13045; **ShapeAssembly** — arXiv 2009.08026 (program
  execution is differentiable, so gradients reach continuous parameters);
  **Point2CAD** — arXiv 2312.04962 (B-rep, not CSG).
- Smooth min/max for differentiable CSG is standard (Quilez), but no primary source
  was verified.

## Ideas to borrow

1. **Interval-arithmetic pruning** (Keeter). Evaluate the program over blocks of
   voxels with interval arithmetic and emit a shortened program per block when a
   subtree provably cannot affect the result. Speeds up both viewing and the
   fitting loss. Needs interval versions of every opcode. Rotated primitives give
   loose bounds.
2. **Flat edit list / SSA tape** with fixed-width instructions (Dreams, Fidget).
   Fits greedy "add one primitive" proposals. Minimize stack depth by choosing
   child evaluation order (Swerdlow).
3. **Keep the data-driven interpreter** rather than generating shader code: the
   structure changes every fitting iteration and an interpreter avoids shader
   recompiles in WebGPU.
4. **Proposals from algorithms, refinement by gradients.** RANSAC (Schnabel) or
   Marching-Primitives-style region growing seeds sphere/box/cylinder/plane
   candidates; gradient descent refines them against the reference SDF.
5. **Smooth CSG during optimization**, annealed toward hard operations (our own
   suggestion, no verified source). Biases distances near joins.
6. **Restricted structure for searchability** (CSG-Stump, D²CSG): e.g. cover shape
   minus residual shape.

## Open idea: avoiding "blobby" fits by encoding normals

Distance alone says little about surface orientation, and a fit that matches the
distance values can still round off sharp edges. Options, roughly in order of cost:

**A. Gradient / normal channel in the reference field.** Store the reference as
RGBA32F: `xyz` = unit gradient (the surface normal direction at the nearest point,
which our pseudonormal or closest-point code already yields) and `w` = signed
distance. This is the analogue of the MTSDF layout used for text rendering
(msdfgen): there, RGB hold three channel-separated distances whose median keeps
corners sharp, and alpha holds the true SDF. In 3D the gradient channels play
a similar role for sharp features.
Note the text-rendering trick stores *distances to edge subsets* to preserve
corners, not normals, so we would be borrowing the layout idea and the goal rather
than the exact encoding.

**B. Add a normal term to the loss.** Compare the candidate's gradient direction
(analytic, or central differences from 6 extra evaluations) with the reference
normal at near-surface voxels, e.g. `1 - dot(n_ref, n_cand)`, plus an eikonal
term `(|grad| - 1)^2`. This penalizes rounded, wrong-orientation fits directly
and needs only the reference channel from option A.

**C. Hermite data / sharp-feature detection.** Normals at surface crossings (as in
dual contouring) can also locate corners and edges (normal discontinuities) to
guide primitive proposals: planes where normals are constant, cylinders where
they are coplanar, etc.

Open questions: gradient at voxel centres far from the surface is smooth and
uninformative, so weight the normal term toward the near-surface band; and where
the nearest feature is an edge or vertex the pseudonormal blends neighbouring faces,
so the sharp-edge normals need the face normals instead.

### Status: A and B implemented (opt-in)

- **A.** `computeDistanceFieldCPU` / `computeDistanceField` take `withNormals`.
  The normal is the distance gradient `sign * (p - c) / |p - c|`, which is radial
  near edges and corners outside and the nearest face's normal inside. It falls
  back to the feature pseudonormal within `SURFACE_EPS_VOXELS` of the surface,
  which sidesteps the blended-pseudonormal concern above. On the GPU the texture
  becomes rgba32float (xyz normal, w distance); the default r32float path is
  unchanged. `FieldComparator` accepts either layout. CPU and GPU agree to
  about 1e-6 voxel in distance. The few normals that differ (<1.3%) are all
  exact medial ties, where both answers are valid.
- **B.** `fitMesh({ normalWeight, eikonalWeight, normalInCandidates, ... })`
  adds `normalWeight * vs^2 * mean(1 - n_ref . n_cand)` over near-surface
  samples. `n_cand` comes from finite differences of the batch evaluator, and
  `BatchEvaluator.vjp` gives the exact parameter gradient. Near the
  candidate's creases, each sample uses the best of the central and per-axis
  one-sided stencils. Without that, the reference normal on a symmetric grid's
  medial planes is one arbitrary face normal, and the exact box fit of
  cube.obj drifted by 0.04 voxel. `FitResult.normalError` reports the angle
  between the fitted and reference normals near the surface.
- **Measured at 24^3** (near-surface RMS / near max in voxels, mean angle in
  degrees; base -> normalWeight 1 with normalInCandidates):
  suzanne 0.64/2.63/39.2 -> 0.53/2.00/30.6; bunny 0.61/2.52/34.0 -> 0.59/3.04/31.3;
  cube from spheres+cylinders 0.64/3.07/15.6 -> 0.64/3.08/15.0. Single-primitive
  meshes (sphere, cube, cylinder, torus) and teapot (1 box) are unchanged,
  because faceting sets the residual. Weight 4 makes fits worse: the term's
  floor (faceting, plus edges the primitives can't represent) eats the 10%
  acceptance margin, so fewer primitives are accepted. The term costs 3.5-7x
  fit time. Its effect is mostly through which greedy path is taken, not
  through refinement. The bottleneck is structure proposal (axis-aligned
  primitives only), which points to option C.


### Status: C implemented (structure proposals, default on)

`src/fit/proposals.ts` adds region generators that `fitMesh` runs next to the
axis-aligned deepest-voxel seeds (`generators`, default all; `[]` restores
the old search exactly). Per 6-connected component of the region the model
gets wrong, the generators propose: a PCA box, cylinder, disk and ring
(`components`); a box from 3 near-orthogonal normal clusters (`normalBox`);
RANSAC cylinders of any axis (axis = n1 x n2, refined by the null vector of
sum(n n^T) and a 2D circle fit) and spheres (`cylinderFit`, `sphereFit`); and
half-space cuts for SUBTRACT (`planeCut`). Regions come from the conservative
tree, which is what later primitives grow on, and also from the full refine,
which exposes concavities to subtract. Duplicate proposals and near-duplicate
beam states are dropped, and after the first level only the 8 best
candidates by conservative loss get a full refine (`expandWidth`).
`onProgress` reports the search to the worker and UI.

Measured at 24^3 with the default 4 primitives (weighted RMS, near-surface
max in voxels; old -> new): teapot 0.83/3.34 (1 box) -> 0.37/1.92
(4 primitives); suzanne 0.58/2.63 -> 0.50/2.01; bunny 0.57/2.52 -> 0.58/2.57.
The simple meshes are unchanged. With 6 primitives: teapot 0.35, bunny
0.49 -> 0.48. Combined with `normalWeight: 1` the beam takes different paths,
and suzanne is worse (0.47 old -> 0.55 new). The search is greedy and
path-dependent. Each component is fitted as one primitive, so a component
that mixes parts (head plus ears) gets one compromise shape.


### Status: search quality and speed for complex meshes

Measured on teapot / suzanne / bunny at 32^3 with `maxPrimitives: 8`.
Weighted RMS is on the fixed default sample set, near RMS / max on the full
grid (|ref| <= 2 voxels), all in voxels. Values are the mean over 3 sampling
seeds (single-seed spread is +-0.05 to 0.1, because the greedy path is
sensitive to sampling noise). Times are wall time, Node, 3 fits running in parallel.

| mesh | before (HEAD) | new default | new + `searchRestarts: 2` |
|---|---|---|---|
| teapot  | 0.217 / 0.260 / 1.64, 6.3 prims, 48 s | 0.239 / 0.278 / 1.79, 5.3 prims, 14 s | 0.206 / 0.237 / 1.67, 7.3 prims, 30 s |
| suzanne | 0.439 / 0.500 / 2.05, 6.7 prims, 60 s | 0.389 / 0.412 / 1.86, 7.3 prims, 16 s | 0.381 / 0.430 / 1.69, 7.0 prims, 30 s |
| bunny   | 0.600 / 0.593 / 2.47, 7.0 prims, 73 s | 0.505 / 0.513 / 2.41, 8.0 prims, 20 s | 0.489 / 0.498 / 2.38, 8.0 prims, 38 s |

(weighted RMS / near RMS / near max). At 24^3 with the default 4 primitives
and seed 1: teapot 0.392 -> 0.306, suzanne 0.494 -> 0.423, bunny
0.571 -> 0.521 (weighted RMS), 5.6/9.6/20.9 s -> 5.0/6.2/8.6 s. On teapot
the single-search default trades a little accuracy for 3.4x speed.

What helped (now the default):
- **Frozen-rest candidate fits** (`src/fit/chain.ts`). In a left-deep
  union/subtract chain, freezing every link but one turns the tree into
  `clamp(s * c, lo, hi)` of the free primitive, so a candidate costs one
  primitive evaluation instead of the whole tree. Results are identical to
  the old masked refine. Early rejection (`earlyReject`) drops fits that are
  2x behind the keep-th best after 20 iterations.
- **Refine from the parent too** (`refineStart: 'both'`). Before, a
  candidate's full refine started from the conservative tree plus the
  candidate, and was often worse than its parent (e.g. 0.27 -> 0.50 on
  teapot), so good primitives were rejected. Also refining from the parent's
  refined tree plus the candidate (re-fitted against it) gave the largest single
  gain. It doubles the full refines.
- **Budget-scaled acceptance** (`acceptance: 'budget'`). The required drop
  is `minImprovement * (remaining budget) / maxPrimitives`. Later primitives
  are accepted instead of stopping at 5.
- **Sparser search samples** (`searchSampling`, default stride round(res/8),
  2000 near samples). The search uses about 2.5x fewer samples at 32^3 with no
  measurable quality loss, and pays for `refineStart: 'both'`. The final stages
  use the full set.
- **Replace pass** (`replacePasses: 1`). Coordinate descent over primitives:
  each one is re-fitted against the frozen rest, starting from itself and from
  fresh proposals on what the rest gets wrong. It is cheap with frozen fits.
  It mostly helps suzanne (-0.07).
- **Smooth refinement** (`smoothUnion`, `smoothSubtract`, new SMOOTH_SUBTRACT
  opcode 0x14 in the CPU/GPU interpreters). UNION / SUBTRACT become smooth
  ops with a fitted (log-parameter) k, tried from 0.5 and 1.5 voxels and kept if
  better. Smooth union gives -0.01 to -0.03, smooth subtract another -0.02 to
  -0.05 on suzanne and bunny.
- `searchRestarts: 2` (opt-in) runs the search twice on differently seeded
  search samples and keeps the better result. It is still under 60 s.

Tried, not default:
- **Decaying clamp polish** (`polishClamp: [4, 2, 1]`, DeepSDF-style
  clamp of model and reference). Near-surface RMS drops a lot (suzanne
  0.47 -> 0.33, max 2.08 -> 1.35), but weighted RMS rises (0.44 -> 0.53),
  because the far field is given up. It is opt-in, with
  `polishClampTolerance` to accept the trade.
- **Occupancy (sign-mismatch) weight** in candidate fits (`occupancyWeight: 4`).
  Fewer primitives were accepted, and results were mixed to worse.
- **Multi-resolution search at 16^3** (box-downsampled field). Uncovered
  regions after the first primitive are thinner than a coarse voxel, so no
  candidates were proposed, and the search stopped at 1 primitive. Removed.
- **Fill the budget after the search**, **wider beam (5)**, **screening both
  refine starts for 40 iterations**, and **a third smooth k (3 voxels)** gave
  no gain or only noise.

Limitations: the search stays greedy and path-dependent (see the seed
spread). Proposals dry up once the residual is under about 1 voxel deep, so
teapot often stops at 5-7 primitives. Each component is still fitted as one
primitive. Run time is dominated by the all-parameter Adam refines
(forward/backward of the batch evaluator). Allocation and GC are under 1%.


### Status: large primitive budgets (12-32), mirror symmetry

Before, `fitMesh` stopped at 4-9 primitives on suzanne whatever the budget:
the budget-scaled acceptance asked for an 8-10% drop per primitive when
the budget was large, and the region proposals dried up once the residual
was thinner than a voxel. Now the beam search only grows the first
`searchPrimitives` (the whole budget up to 8, else 3), and a greedy
extension fills the rest:

- **Residual-peak proposals** (`proposeFromPeaks`): every local maximum
  of the missing-material score min(-ref, model - ref) (or the excess score
  for SUBTRACT) seeds a sphere, an axis box, a rod and a disk. Thin residuals
  still produce seeds. Regions use up to 6 components of 4+ voxels.
- **Mirror symmetry** (`src/fit/symmetry.ts`, `symmetry: 'auto' | 'none' | axis`):
  the field is compared with its reflection across x/y/z planes near the
  volume centre. Suzanne is exactly symmetric about x = -2.494, the volume
  centre (0.000 voxel RMS mismatch). Teapot is symmetric about z, and bunny
  is not (2.5 voxels). Off-plane proposals are also fitted as mirrored pairs
  with tied parameters: min(P(p), P(Mp)) on the samples and their reflections.
  This needs no new opcode. The mirror image is another translate(rotate(prim))
  with R' = L R diag(-1,1,1), and the pair becomes two consecutive links.
  Pairs are ranked by gain per primitive x `pairBias` (1.3).
- **Acceptance**: the best of the top 3 frozen fits (after an all-parameter
  refine) is kept if the loss drops by more than `extendGain` (0.3%) per
  primitive. If none of them passes, the next 3 are tried, then the next 3.
- **Smooth mode** (`extendSmooth`, default [0, 1]): the extension runs twice
  from the search result. One run is a hard chain with frozen-clamp
  insertions (at the end, or before the first SUBTRACT). The other smooths
  the tree first and appends SMOOTH_UNION / SMOOTH_SUBTRACT links
  (`fitAppended`: exact gradient of the blend, also for mirrored pairs).
  The better finished tree is kept.

Suzanne, weighted RMS / near-surface RMS / near max / two-sided surface
max ("Hausdorff-like": max |model| on the reference surface and max |ref|
on the model surface), all in fit-grid voxels, sampling seed 1. Times are
single-process wall times in Node.

| grid | budget | HEAD (prims used) | new |
|---|---|---|---|
| 32^3 | 8  | 0.371 / 0.348 / 2.11 / 1.80 (8) | same (search only) |
| 32^3 | 12 | 0.362 / 0.333 / 2.07 / 1.69 (9) | 0.288 / 0.334 / 1.42 / 1.61 |
| 32^3 | 16 | 0.362 (9) | 0.242 / 0.282 / 1.38 / 1.50 |
| 32^3 | 20 | - | 0.220 / 0.256 / 1.55 / 1.53 |
| 32^3 | 24 | 0.520 / 0.547 / 1.96 / 2.21 (4) | 0.187 / 0.215 / 0.93 / 1.31, 28 s |
| 48^3 | 12 | 0.428 / 0.477 / 2.75 / 2.56 (9) | 0.397 / 0.464 / 2.61 / 2.28 |
| 48^3 | 16 | 0.446 / 0.507 / 2.72 / 2.66 (8) | 0.344 / 0.397 / 2.45 / 2.50 |
| 48^3 | 20 | - | 0.316 / 0.351 / 1.63 / 2.28 |
| 48^3 | 24 | 0.446 (8) | 0.294 / 0.350 / 2.28 / 2.30, 58 s |

Over 6 sampling seeds at 32^3 with 24 primitives, the weighted RMS is
0.189 +- 0.005 in smooth mode and 0.212 +- 0.02 for the hard chain. Bunny
at 32^3 with 24 primitives gives 0.254 (HEAD with 8: 0.50). Teapot stops at
about 15 primitives (0.216), because nothing gains 0.3% beyond that.

Tried, not kept: a longer beam search before the extension (8 search
primitives: 0.26 vs 0.21 at 24); mirrored sample sets for the refines (no
gain); swap moves (drop the cheapest link, refill: about -0.001); replace
passes during the extension; multiple extension starts from distinct search
results; and a coarse-to-fine schedule (`coarseToFine`, opt-in), which fits
75% of the budget at 24^3 and continues at 48^3: about 25% faster, equal
quality within the seed noise. The search depth, smooth mode and pair
ranking matter most. The 48^3 results are no better than the 32^3 results
in world units, so the limit there is still the proposals, not the
resolution.


### Status: GPU backend for fitMesh, annealing over structure

**GPU backend** (`fitMeshGpu(device | GpuRefiner, field, options)`,
`src/fit-gpu/fit-mesh.ts`; the sync CPU `fitMesh` is unchanged and throws
for `backend: 'gpu'`). The search in `greedy.ts` is now a generator
(`fitMeshCore`) that yields batches of independent refine jobs
(`src/fit/jobs.ts`). The CPU driver runs each job's original closure in
order: the CPU results are bit-identical to before (checked with
`scripts/fit-baseline.ts`). The GPU driver runs each batch as one
`refineBatch`. Beam states of a depth and the two extension modes run in
lockstep, so they share batches. Frozen-rest fits evaluate only the free
primitive on the GPU. The frozen part is passed per sample, as clamp bounds
or as a smooth-blend base (new `outer` job modes in `fit-eval.wgsl`).
Mirrored pairs are fitted untied on the search samples plus their
reflections, from an exactly mirrored start. That loss is invariant under
swapping the two halves through the mirror, so Adam keeps the pair mirrored
(the same as the CPU's tied fit). Early rejection works across the batch
(`batchAbort`): at iteration 20 each job is compared with the others at
the same iteration. On the CPU it is compared with the jobs that finished
before it. Polish restarts run as one parallel batch. The winner is
re-scored in f64. The normal / eikonal term falls back to the CPU.

32^3, mean ± sd over sampling seeds 1-3. All distances are in voxels.
Weighted RMS is on the default sample set. Near RMS / max is for
|ref| <= 2 voxels. Hausdorff-like is max(|model| where |ref| <= 0.5 voxel,
|ref| where |model| <= 0.5 voxel). Wall times are Node + Dawn (Metal),
one process.

| mesh | budget | CPU wRMS / near / max / Haus. (prims, s) | GPU wRMS / near / max / Haus. (prims, s) |
|---|---|---|---|
| suzanne | 12 | 0.268±0.017 / 0.308 / 1.44 / 1.54 (12, 16.5 s) | 0.256±0.028 / 0.291 / 1.32 / 1.55 (12, 2.6 s) |
| suzanne | 24 | 0.197±0.010 / 0.224 / 1.01 / 1.25 (24, 35.2 s) | 0.217±0.024 / 0.239 / 1.22 / 1.51 (24, 8.0 s) |
| teapot | 12 | 0.218±0.005 / 0.230 / 1.10 / 1.42 (12, 14.8 s) | 0.206±0.005 / 0.221 / 1.17 / 1.40 (12, 2.0 s) |
| teapot | 24 | 0.195±0.019 / 0.205 / 0.94 / 1.20 (17, 19.8 s) | 0.184±0.040 / 0.200 / 1.05 / 1.26 (16.3, 3.0 s) |
| bunny | 12 | 0.388±0.016 / 0.389 / 1.83 / 1.93 (12, 19.5 s) | 0.383±0.019 / 0.381 / 1.79 / 1.88 (12, 3.2 s) |
| bunny | 24 | 0.256±0.004 / 0.256 / 1.24 / 1.47 (24, 33.9 s) | 0.265±0.026 / 0.264 / 1.26 / 1.52 (24, 8.1 s) |

The two backends have the same quality within the seed noise, and the GPU
is 4-7x faster. The paths differ because of f32 and the batch-wise early
rejection. Cube, sphere and torus recover the same single primitive as the
CPU.

**Annealing** (`anneal: {...}`, opt-in, `src/fit/anneal.ts`). It runs
after the greedy result. Each iteration, K = 4 chains (temperatures
T0 * 3^c, geometric cooling, reheat after 6 stalled iterations, replica
exchange every 2) each propose M = 6 neighbours. The moves are: add a
residual-peak proposal (at the full budget, a random link is dropped
first), delete, merge the nearest same-op pair, swap op (union <->
subtract, hard <-> smooth), change kind, reorder two links, jitter, and
mirrored split. New primitives get a masked pre-fit, then every neighbour
gets a 40-step refine at 0.25x lr. Each of these steps is one batch for
all K*M neighbours. The energy is wloss / vox^2 + lambda * n (lambda
2e-4). Each chain takes its best neighbour if it passes Metropolis. The
best-ever state is polished and kept only if its energy beats the start.
Results are deterministic for a seed and iteration count. GPU backend,
3 seeds, wRMS (near max / Hausdorff-like):

| mesh | budget | greedy (1x) | anneal, +1x time (2x) | +2x (3x) | searchRestarts 2 (2x) | restarts 3 (3x) |
|---|---|---|---|---|---|---|
| suzanne | 24 | 0.217 (1.22/1.51) | 0.212 (1.11/1.39) | 0.206 (1.16/1.37) | 0.196 (1.15/1.44) | 0.195 (1.17/1.37) |
| suzanne | 12 | 0.256 (1.32/1.55) | 0.253 (1.29/1.48) | 0.249 (1.30/1.41) | 0.247 (1.33/1.67) | 0.240 (1.11/1.40) |
| teapot | 24 | 0.184 (1.05/1.26) | 0.166 (1.04/1.21) | 0.161 (0.89/1.08) | 0.146 (0.96/1.17) | 0.146 |
| teapot | 12 | 0.206 (1.17/1.40) | 0.197 (1.18/1.41) | 0.196 (1.15/1.37) | 0.183 (1.31/1.56) | 0.183 |
| bunny | 24 | 0.265 (1.26/1.52) | 0.259 (1.25/1.50) | 0.257 (1.29/1.53) | 0.255 (1.22/1.49) | 0.247 (1.24/1.56) |
| bunny | 12 | 0.383 (1.79/1.88) | 0.369 (1.75/1.80) | 0.364 (1.78/1.82) | 0.370 (1.64/1.96) | 0.370 |

Annealing improved every one of the 18 runs, by a paired mean of -0.0095
(1x) and -0.013 (2x) wRMS, and it usually lowers the Hausdorff-like max.
Its gain is smaller than the seed spread (+-0.02-0.04), and spending the same
time on `searchRestarts` does better on average (-0.019 at 2x, -0.022 at 3x,
though restarts win only 10-12 of 18). It stays off by default. Moves that
lowered the best-ever energy (summed over all runs): jitter 236, reorder
58, add 30, kind 25, split 22, swapOp 18, delete 13, merge 5. Short
low-lr refines are mostly a parameter-noise search. Structural moves rarely
pay off after only 40 steps, against a tree that has already been
polished. The primitive count changes little at lambda 2e-4 (teapot 16 ->
18; everything else stays at the budget).

The annealing gain adds to that of restarts. `searchRestarts: 2` followed
by anneal for 1x the greedy time (3x in total) against `searchRestarts: 3`
at the same wall time (budget 24):
suzanne 0.191 (Haus. 1.32) vs 0.195 (1.37), teapot 0.128 (0.97) vs 0.146
(1.17), bunny 0.250 (1.52) vs 0.247 (1.56). So annealing pays off as a
last stage once restarts stop helping, but not in their place.
Limitations: the GPU batch cost grows with the tree size (each neighbour
is a full-tree refine), so only about 0.5-0.6 s per iteration of 24
neighbours at 24 primitives. Wall-clock budgets break determinism (use
`iterations`). Pairs are mirrored only through `add` / `split`.
