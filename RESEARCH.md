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


### Status: mesh-derived samples (`sampling: 'grid' | 'surface' | 'hybrid'`)

`fitMesh(field, { mesh, sampling: 'hybrid' })` (or `{ sampling: { mode, seed,
surfaceCount, volumeCount, volumeWeight, ... } }`; `fitMeshFromMesh(mesh, opts)`
builds a 32^3 field itself; `fitMeshGpu` takes the same options) fits on
the samples of `surface-samples.ts` instead of the voxel grid: area-weighted
shells at +-0.25/1/3 L along the face normals (`surface`), plus one jittered
volume sample per cell of a 16^3 lattice (`hybrid`), every distance and
normal exact from the BVH. Default is still `'grid'`, bit-identical
(`scripts/fit-baseline.ts` unchanged). What uses which data:

- Full set, search subset `ss` (1/4 of the shells, 1/8 of the volume,
  reseeded per restart), polish and the reported `loss`: the mesh samples.
  The normal term uses their exact normals.
- Structure proposals: `src/fit/point-proposals.ts` runs the same
  generators on the full sample set (`proposeForComponent` is now shared
  with the grid path). Region membership and scores use the same
  predicates as the grid. Volumes and moments are weighted by each
  sample's measure, `weight * (1 + |ref|/band)`. Components come from a
  radius graph (union-find, link < 1.5 spacing, where spacing is the 90th
  percentile nearest-neighbour distance of the volume samples).
  `residualClusters` was tried first, but its 26-connected hash cells
  split the jittered interior unless the cells are coarse. Local maxima
  use a radius of max(sqrt 3 vox, spacing). The axis "march" walks a tube
  of samples. A voxel-hash residual field was not needed: the proposals
  only seed continuous refines, and every shape fit (RANSAC
  cylinder/sphere, normal box, plane cut) gets better input from the exact
  point+normal samples than from projected voxels.
- Still on the grid field: volume bounds, the voxel length scale (band,
  tolerances), mirror detection (`detectSymmetry`, exact on suzanne), and
  the reported `fieldLoss` / `normalError`.
- `volumeWeight` (hybrid, default 0.1) scales the volume samples' weights.
  `farWeight` (grid, default 1 at the time; now 0.1 for fits, see "Status:
  far-field weight" below) does the same to the grid's stratified far
  samples, as a control.

**Fair metric** (`src/fit/dense-eval.ts`, `scripts/fit-sampling-bench.ts`).
The same for every mode:
- |model| at 200k area-uniform mesh-surface points;
- |d_mesh| (BVH) at the model's zero set (sign changes on a 129^3 lattice,
  Newton-projected, weighted 1/(|nx|+|ny|+|nz|) to be area-uniform);
- Chamfer = mean of both, Hausdorff = max of both;
- mean angle between the model gradient and the face normal at 20k mesh
  points;
- the old weighted RMS on the default 32^3 grid samples (wRMS32).
Distances are in 32^3 voxels (1 vox = 1/32 of the padded cube, about 2.5% of
the mesh diagonal for suzanne). Mean ± sd over seeds 1-3 at 32^3. The 3 CPU
processes ran in parallel with the GPU process.

| mesh | budget | grid: Chamfer / Haus / normal deg / wRMS32 | hybrid | surface |
|---|---|---|---|---|
| suzanne | 12 GPU | 0.235±0.023 / 1.45 / 28.9 / 0.256 (3.0 s) | 0.220±0.011 / 1.45 / 27.7 / 0.301 (2.9 s) | 0.217±0.018 / 1.57 / 28.8 / 0.380 (2.2 s) |
| suzanne | 12 CPU | 0.244±0.010 / 1.54 / 30.0 / 0.268 (23 s) | 0.228±0.023 / 1.36 / 27.7 / 0.300 (19 s) | 0.217±0.019 / 1.51 / 27.9 / 0.373 (12 s) |
| suzanne | 24 GPU | 0.193±0.009 / 1.27 / 26.9 / 0.217 (7.0 s) | 0.175±0.002 / 1.22 / 26.1 / 0.237 (6.8 s) | 0.183±0.017 / 1.47 / 26.6 / 0.342 (4.6 s) |
| suzanne | 24 CPU | 0.186±0.004 / 1.17 / 26.7 / 0.197 (51 s) | 0.177±0.004 / 1.31 / 26.4 / 0.232 (32 s) | 0.180±0.015 / 1.35 / 25.4 / 0.367 (18 s) |
| teapot | 12 GPU | 0.162±0.009 / 1.19 / 16.9 / 0.206 (2.5 s) | 0.153±0.037 / 1.25 / 15.8 / 0.244 (2.7 s) | 0.147±0.036 / 1.31 / 15.7 / 0.328 (1.9 s) |
| teapot | 12 CPU | 0.168±0.013 / 1.19 / 16.0 / 0.218 (19 s) | 0.154±0.023 / 1.22 / 16.3 / 0.235 (15 s) | 0.178±0.073 / 3.53±4.0 / 16.4 / 0.477 (9 s) |
| teapot | 24 GPU | 0.150±0.018 / 1.06 / 16.0 / 0.184 (3.3 s, 16 prims) | 0.102±0.010 / 1.16 / 14.1 / 0.173 (4.0 s, 23) | 0.156±0.103 / 4.34±5.6 / 14.5 / 0.439 (3.4 s) |
| teapot | 24 CPU | 0.158±0.021 / 1.15 / 16.0 / 0.195 (31 s, 17) | 0.117±0.025 / 1.18 / 15.1 / 0.193 (25 s, 21) | 0.127±0.046 / 3.36±3.8 / 14.4 / 0.485 (16 s) |
| bunny | 12 GPU | 0.299±0.010 / 1.89 / 22.3 / 0.383 (4.0 s) | 0.259±0.015 / 1.67 / 20.6 / 0.414 (4.8 s) | 0.258±0.001 / 2.32 / 21.8 / 0.607 (4.1 s) |
| bunny | 12 CPU | 0.305±0.006 / 2.01 / 23.0 / 0.388 (28 s) | 0.265±0.013 / 1.81 / 21.5 / 0.417 (25 s) | 0.275±0.014 / 2.38 / 22.5 / 0.568 (14 s) |
| bunny | 24 GPU | 0.206±0.012 / 1.64 / 18.6 / 0.265 (10 s) | 0.188±0.013 / 1.63 / 18.2 / 0.304 (9.9 s) | 0.183±0.010 / 2.24 / 18.8 / 0.478 (8.1 s) |
| bunny | 24 CPU | 0.197±0.001 / 1.65 / 18.3 / 0.256 (58 s) | 0.186±0.013 / 1.63 / 18.1 / 0.316 (37 s) | 0.185±0.006 / 2.15 / 18.8 / 0.451 (23 s) |

Sanity meshes (all modes, both budgets, GPU) recover the single primitive.
Two-sided Chamfer and Hausdorff are within 0.003 / 0.02 vox of the grid
fit: sphere 0.019 / 0.05, cube 0 / 0, torus 0.023-0.026 / 0.09-0.10,
cylinder 0.012 / 0.05.

Paired over 36 fits (3 meshes x 2 budgets x 2 backends x 3 seeds), against
grid:
- hybrid: Chamfer -0.023 vox (better in 29/36), Hausdorff -0.03 (21/36),
  normal angle -1.0 deg (27/36), wRMS32 worse (far field).
- surface: Chamfer -0.016 (30/36), but Hausdorff +0.86. Without volume
  samples nothing constrains the model beyond about 7 voxels from the
  surface. On teapot, 1 seed in 3 grows a spurious sheet (Hausdorff 7-11
  vox, wRMS32 up to 1.0), and bunny Hausdorff is 2.2-2.4 vs 1.6-1.9. It is
  the fastest (about half the samples).

**Where the gain comes from (honest attribution).** Most of the gain is
the weighting, not the sampling. Hybrid with the unbiased volume weight
(`volumeWeight: 1`) matches grid:

| GPU, 24 prims | suzanne | teapot | bunny |
|---|---|---|---|
| grid | 0.193 / 1.27 | 0.150 / 1.06 | 0.206 / 1.64 |
| hybrid, volumeWeight 1 | 0.199 / 1.43 | 0.122 / 1.18 | 0.211 / 1.65 |
| hybrid, volumeWeight 0.1 (default) | 0.175 / 1.22 | 0.102 / 1.16 | 0.188 / 1.63 |
| grid, farWeight 0.1 | 0.157 / 0.96 | 0.115 / 0.93 | 0.178 / 1.64 |

(Chamfer / Hausdorff vox.) At budget 12 the picture is the same:
- hybrid vw1: suzanne 0.250, teapot 0.166, bunny 0.288;
- grid farWeight 0.1: 0.208, 0.157, 0.249.
Down-weighting the far field on the plain grid is at least as good as
hybrid sampling: over 18 paired fits it gives Chamfer -0.030 and
Hausdorff -0.14. The trade is the same, with wRMS32 rising by 0.01-0.05.
Teapot is the one place where the samples themselves help: with weight 1,
hybrid already reaches 0.122 vs grid 0.150. The point proposals keep
finding primitives there, and the fit uses about 22 of 24, where grid
stops at about 16.

**Resolution cap.** Grid at 48^3 / 64^3 against hybrid on a 32^3 field
(GPU, 24 prims, Chamfer / Hausdorff vox, time):
- suzanne: grid 0.181 / 1.16, 13 s (48^3) and 0.177 / 1.13, 21 s (64^3);
  hybrid@32 0.175 / 1.22, 6.8 s.
- teapot: grid 0.135 / 1.00, 10 s and 0.134 / 0.81, 15 s; hybrid@32
  0.102 / 1.16, 4.0 s.
- bunny: grid 0.187 / 1.63, 16 s and 0.181 / 1.63, 27 s; hybrid@32
  0.188 / 1.63, 9.9 s.
Hybrid on a 32^3 field reaches the 64^3 grid's Chamfer at a third to half
the time. But 64^3 itself is only 0.01-0.02 better than 32^3, and grid
farWeight 0.1 at 32^3 does as well. So at 12-24 primitives there was
little resolution cap to break: the limit is still structure, as the 48^3
result above already suggested. A finer field under hybrid (48 / 64:
0.181 / 0.165 suzanne, 0.096 / 0.110 teapot, 0.183 / 0.180 bunny) only
changes the voxel-scale tolerances, so the effect is within the noise.

**Sample counts** (hybrid totals 2/3 shells + 1/3 volume; actual kept
counts are lower, because shell points outside their own prism and volume
points inside the shells are dropped). Chamfer, GPU, 24 primitives:

| requested (kept) | suzanne | teapot | bunny |
|---|---|---|---|
| 8k (4.0-5.1k) | 0.188±0.013, 4.7 s | 0.119±0.032, 2.4 s | 0.194±0.006, 6.9 s |
| default 8192+4096 (6.0-7.8k) | 0.175±0.002, 6.8 s | 0.102±0.010, 4.0 s | 0.188±0.013, 9.9 s |
| 24k (11.8-15.2k) | 0.173±0.004, 9.3 s | 0.125±0.030, 5.3 s | 0.186±0.006, 10.6 s |
| 50k (25-32k) | 0.169±0.015, 15.5 s | 0.127±0.061, 7.3 s | 0.168±0.006, 18.2 s |

More samples help bunny (-0.02 at 50k for 1.8x time), and help suzanne a
little. Teapot gets noisier: more samples resolve fine residuals, the
extension stops earlier (18 primitives), and the path varies. The default
count is the cost / quality knee.

**Recommendation.**
- `fitMesh` keeps `'grid'` as its default (exact old behaviour).
  `fitMeshFromMesh` and the app use `'hybrid'`. It beats default grid on
  Chamfer and normals in most paired runs, ties on Hausdorff, and costs
  the same on the GPU (0.6-0.9x on the CPU).
- `'surface'` is not recommended alone: its spurious far-field surfaces
  are unbounded.
- If the far-field distance matters (the UI's grid RMS, CSG with other
  SDFs), use grid, or hybrid with `volumeWeight: 1`. The UI's "RMS ... vox"
  is a full-grid number, so it reads worse for hybrid (suzanne 0.67 vs
  0.49) even when the surface is closer.
- The cheapest near-surface gain is grid `farWeight: 0.1` (opt-in). It is
  worth testing as a grid default next; it was not made one here, to keep
  grid bit-identical.

**App.** A "Fit samples" selector, default "Mesh: surface shells + volume".
The page copies the mesh vertices / indices into the FitRequest and
transfers them to the worker. `runFitRequest` falls back to grid (with a
progress note) when a request has no mesh. Checked in real Chrome
(Playwright, headless: false, --enable-unsafe-webgpu, GPU fit in the
worker): suzanne 64^3, 12 primitives, hybrid fit in 2.7 s. The 3D view and
the build-up animation work.


### Status: far-field weight (grid `farWeight` default 0.1; hybrid `volumeWeight` stays 0.1)

Question: should grid fits default to `farWeight: 0.1`, and is hybrid's
`volumeWeight: 0.1` the right default? A lower far weight makes the fit
spend its primitives near the surface, so the far-field distances get
worse. The risk to check was that the model would then claim more free
space than there is, so that sphere tracing skips surfaces.

**Setup.** `scripts/fit-sampling-bench.ts` (new flags `--far`, `--vw`,
`--trees`) on the GPU backend under Node / Dawn (no Chrome). 32^3, budgets
12 and 24, seeds 1-4, suzanne / teapot / bunny:
- grid at farWeight 1 / 0.3 / 0.1 / 0.03 / 0.01;
- hybrid at volumeWeight 1 / 0.3 / 0.1 / 0.03.
That is 216 fits. Then:
- CPU backend, 2 seeds (grid 1 / 0.3 / 0.1 / 0.03, hybrid 0.3 / 0.1 / 0.03;
  84 fits);
- the sanity meshes once;
- `searchRestarts: 2` and `anneal: { iterations: 15 }` (budget 24, 4 seeds,
  grid 1 vs 0.1).
The metrics are those of `evaluateFitDense` (Chamfer / Hausdorff in 32^3
voxels, normal angle in degrees) plus the full-grid wRMS32, and a new
far-field metric.

**New far-field metric** (`evaluateFarField` in `src/fit/dense-eval.ts`,
added to `DenseEvalResult.farField`; `farFieldCells: 0` turns it off). It
takes one jittered point per cell of a 32^3 lattice over the padded volume
and compares the model distance m with the exact signed mesh distance t
(BVH, pseudonormal sign). Points are binned by |t| in [0,1), [1,3), [3,8)
and [8,inf) vox. Per bin it reports:
- the mean signed error m - t, and the mean / rms of |m - t|;
- the overestimation rate |m| > |t| + 0.1 vox (and the rate at + 1 vox);
- the underestimation rate;
- the max of |m| - |t|;
- the sign mismatch rate.

**Grid, GPU** (Chamfer ± sd / Hausdorff ± sd / normal deg / wRMS32; mean of
4 seeds):

| mesh, budget | w 1 (old) | w 0.3 | w 0.1 (new default) | w 0.03 | w 0.01 |
|---|---|---|---|---|---|
| suzanne 12 | 0.235±0.019 / 1.50±0.20 / 29.0 / 0.258 | 0.209±0.012 / 1.33±0.05 / 27.7 / 0.260 | 0.210±0.012 / 1.41±0.15 / 28.7 / 0.293 | 0.195±0.013 / 1.33±0.14 / 27.3 / 0.355 | 0.193±0.008 / 1.36±0.20 / 27.7 / 0.464 |
| suzanne 24 | 0.190±0.009 / 1.21±0.19 / 26.6 / 0.211 | 0.163±0.007 / 1.00±0.09 / 25.4 / 0.202 | 0.160±0.007 / 1.01±0.12 / 24.8 / 0.226 | 0.153±0.009 / 0.97±0.11 / 24.8 / 0.265 | 0.150±0.010 / 1.06±0.07 / 25.0 / 0.335 |
| teapot 12 | 0.160±0.008 / 1.15±0.09 / 16.7 / 0.200 | 0.147±0.032 / 1.10±0.07 / 16.5 / 0.219 | 0.160±0.012 / 1.04±0.17 / 16.7 / 0.250 | 0.125±0.026 / 0.94±0.08 / 15.0 / 0.284 | 0.124±0.026 / 1.06±0.32 / 14.7 / 0.311 |
| teapot 24 | 0.147±0.016 / 1.01±0.14 / 15.8 / 0.176 | 0.138±0.037 / 1.04±0.09 / 16.1 / 0.198 | 0.118±0.011 / 0.93±0.12 / 14.8 / 0.203 | 0.091±0.012 / 0.90±0.15 / 13.7 / 0.213 | 0.089±0.013 / 1.05±0.32 / 13.4 / 0.231 |
| bunny 12 | 0.300±0.008 / 1.82±0.18 / 22.6 / 0.384 | 0.272±0.001 / 1.66±0.04 / 22.0 / 0.403 | 0.247±0.018 / 1.72±0.11 / 21.6 / 0.426 | 0.245±0.018 / 2.11±0.56 / 20.7 / 0.529 | 0.236±0.010 / 2.09±0.83 / 20.9 / 0.625 |
| bunny 24 | 0.205±0.010 / 1.64±0.02 / 19.0 / 0.265 | 0.178±0.004 / 1.63±0.01 / 17.4 / 0.271 | 0.181±0.011 / 1.63±0.01 / 18.0 / 0.310 | 0.168±0.006 / 1.63±0.02 / 17.4 / 0.377 | 0.162±0.004 / 1.64±0.01 / 17.3 / 0.446 |

Paired against farWeight 1 (24 pairs each; mean delta, with wins = lower in
brackets):

| grid w | dChamfer | dHausdorff | dNormal deg | dwRMS32 | d far-field abs, \|t\| >= 8 vox |
|---|---|---|---|---|---|
| 0.3 | -0.022 (19/24) | -0.096 (17/24) | -0.77 (19/24) | +0.010 (9/24) | +0.03 |
| **0.1** | -0.027 (21/24) | -0.099 (16/24) | -0.85 (18/24) | +0.036 (2/24) | +0.08 |
| 0.03 | -0.043 (24/24) | -0.076 (20/24) | -1.80 (24/24) | +0.088 (1/24) | +0.17 |
| 0.01 | -0.047 (24/24) | -0.014 (14/24) | -1.77 (24/24) | +0.153 (1/24) | +0.28 |

Far field, grid, GPU (mean over the 3 meshes x 2 budgets x 4 seeds; vox):

| grid w | mean \|m - t\|, \|t\| in [0,1) / [1,3) / [3,8) / 8+ | mean m - t, [3,8) / 8+ | over > 0.1 vox, % | over > 1 vox, % (worst bin) | max (\|m\| - \|t\|) mean (worst) | sign mismatch % |
|---|---|---|---|---|---|---|
| 1 | 0.21 / 0.21 / 0.19 / 0.17 | -0.03 / -0.05 | 29 | 0.22 | 1.10 (1.64) | 1.12 |
| 0.3 | 0.19 / 0.20 / 0.21 / 0.20 | -0.05 / -0.08 | 26 | 0.10 | 1.04 (1.45) | 1.00 |
| 0.1 | 0.18 / 0.21 / 0.24 / 0.25 | -0.08 / -0.14 | 24 | 0.06 | 0.97 (1.41) | 0.99 |
| 0.03 | 0.17 / 0.21 / 0.29 / 0.34 | -0.15 / -0.27 | 19 | 0.04 | 0.90 (1.24) | 0.94 |
| 0.01 | 0.16 / 0.22 / 0.34 / 0.46 | -0.21 / -0.40 | 17 | 0.03 | 0.92 (1.65) | 0.92 |

The far-field error grows with lower weight, but in the safe direction. The
model *under*-estimates the far distance: m - t goes negative, and bunny 12
at w 0.01 reaches -0.85 vox beyond 8 vox. Overestimation (the case that
matters for sphere tracing) goes *down*:
- the rate goes from 29% to 17% (0.1 vox tolerance);
- the max overestimate shrinks;
- the sign mismatch drops.
The extra far-field error is a looser bound, not a dangerous one.

**CPU confirmation** (2 seeds, 12 pairs vs w 1):

| grid w | dChamfer | dHausdorff | dNormal deg | dwRMS32 |
|---|---|---|---|---|
| 0.3 | -0.028 (10/12) | -0.087 (9/12) | -1.79 (10/12) | +0.002 (6/12) |
| 0.1 | -0.031 (12/12) | -0.236 (10/12) | -1.49 (11/12) | +0.037 (0/12) |
| 0.03 | -0.050 (12/12) | -0.116 (9/12) | -1.79 (11/12) | +0.079 (1/12) |

**Interactions** (GPU, budget 24, 4 seeds, 12 pairs of grid 0.1 vs 1).
Chamfer / Hausdorff, w 1 -> w 0.1:
- with `searchRestarts: 2`, the gain holds: dChamfer -0.020 (11/12), dHaus
  -0.087 (8/12), dNormal -0.73 (9/12), dwRMS32 +0.042.
  - suzanne 0.184 / 1.39 -> 0.156 / 1.14
  - teapot 0.123 / 0.93 -> 0.114 / 0.92
  - bunny 0.202 / 1.63 -> 0.180 / 1.63
- with `anneal: { iterations: 15 }`, the gain holds: dChamfer -0.029
  (12/12), dHaus -0.062 (6/12, a tie), dNormal -1.68 (12/12), dwRMS32 +0.025.
  - suzanne 0.183 / 1.21 -> 0.152 / 1.00
  - teapot 0.132 / 0.94 -> 0.107 / 0.97
  - bunny 0.202 / 1.64 -> 0.172 / 1.63
  The anneal energy is loss + lambda * primitives, and the loss is smaller
  under w 0.1. So the same lambda penalises primitives relatively more, but
  the fits still used 23.8 primitives on average (vs 22.4 at w 1).
Wall time is the same: within ±1 s, depending on GPU contention.

**Sanity meshes** (GPU, budgets 12 / 24, grid 1 / 0.1 / 0.03, hybrid 0.3 /
0.1). Every fit is 1 primitive. Chamfer / Hausdorff are within 0.003 /
0.016 vox of grid w 1:
- sphere 0.019 / 0.05
- cube 0 / 0
- torus 0.024-0.026 / 0.085-0.10
- cylinder 0.012 / 0.05
Torus is the largest move: Hausdorff 0.085 -> 0.093 at w 0.1.

**Hybrid volumeWeight** (GPU, 24 pairs against the default 0.1):

| hybrid vw | dChamfer | dHausdorff | dNormal deg | dwRMS32 |
|---|---|---|---|---|
| 1 | +0.026 (1/24) | +0.043 (7/24) | +1.49 (3/24) | -0.018 (17/24) |
| 0.3 | +0.007 (11/24) | -0.008 (13/24) | +0.68 (5/24) | -0.022 (19/24) |
| 0.03 | -0.002 (13/24) | +0.089 (6/24) | +0.33 (9/24) | +0.013 (9/24) |

On the CPU (12 pairs vs 0.1):
- vw 0.3: dChamfer -0.005 (8/12), dHaus +0.048 (4/12);
- vw 0.03: dChamfer -0.012 (10/12), dHaus +0.107 (4/12).
Hybrid's far field barely changes below 0.3 (its 16^3 volume samples are
sparse anyway). 0.03 raises the overestimation rate (> 1 vox: 0.42% in the
worst bin, vs 0.25% at 0.1) and the worst max overestimate (2.15 vox).
**Decision: hybrid keeps 0.1.** Its Chamfer / normals tie or beat 0.3, at a
small wRMS32 cost; 0.03 hurts Hausdorff.

**Raymarch safety** (`scripts/raymarch-safety.ts`, the CPU mirror of
raymarch.wgsl's `march()`):
- cone epsilon `max(px * t / 2, 1e-4 radius)`;
- 8 viewpoints, 96^2 pixels, clipped to the padded volume;
- compared against exact ray / mesh-triangle hits (BVH), and against a
  robust trace of the same model at 48^2 (steps capped at 0.5 vox, with
  sign-change bisection);
- a Lipschitz probe: the finite-difference |grad m| at 4000 volume points.

Run on suzanne and teapot (budget 24, seeds 1-2) and bunny 12 (seed 2, the
fit with the worst Hausdorff at w 0.01), at grid w 1 / 0.1 / 0.01:
- Lipschitz: max |grad m| = 1.000 in every fit, 0 points above 1.01. The
  fitted trees (CSG of exact primitives, uniform scale) are conservative
  bounds of their own surface at any weight, so sphere tracing cannot
  overshoot the *model* surface. Mesh-relative overestimation (above) is
  fit error, not tracer error.
- Tracer-induced error, at maxSteps 160 and step 0.9 (the shader defaults):
  - robust hit but sphere-trace miss: 0-0.2% of the model's pixels (grazing
    silhouette rays);
  - hit more than 1 vox behind the robust hit: 0-0.13%;
  - no dependence on the weight (w 1: 0-0.12%, w 0.01: 0-0.21%, both
    within the pixel noise).
- Step budget: about 4-5.5 steps per ray inside the box. No ray exhausts
  64 steps. At maxSteps 16, 1.3-3.5% of rays run out (step 1.0 < 0.9 <
  0.8), again independent of the weight.
- Against the mesh (maxSteps 160, step 0.9; holes = mesh hit, model miss;
  spurious = model hit, mesh miss; both as fractions of mesh pixels):

| fit | holes w 1 / 0.1 / 0.01 | spurious w 1 / 0.1 / 0.01 | mean depth err vox |
|---|---|---|---|
| suzanne 24 s1 | 2.4% / 1.1% / 0.9% | 3.7% / 5.1% / 5.8% | 0.47 / 0.44 / 0.45 |
| suzanne 24 s2 | 0.8% / 0.5% / 0.8% | 5.9% / 5.7% / 5.9% | 0.48 / 0.46 / 0.46 |
| teapot 24 s1 | 0.7% / 0.9% / 0.5% | 6.1% / 6.4% / 7.5% | 0.44 / 0.44 / 0.45 |
| teapot 24 s2 | 1.9% / 0.5% / 0.7% | 5.8% / 6.5% / 6.9% | 0.51 / 0.43 / 0.43 |
| bunny 12 s2 | 4.7% / 2.3% / 2.0% | 5.9% / 6.5% / 7.1% | 0.70 / 0.68 / 0.63 |

  Lower weight trades holes for a slightly fatter silhouette: about +1% of
  spurious pixels at 0.01, +0.5% at 0.1. This is the fit's geometry, and it
  matches the signed far-field error.
- Step-size safety factor: 0.8 instead of 0.9 removes no artefact (there is
  no overshoot to remove) and costs about 10% more steps. **No change to
  the raymarcher.**

**Decision.**
- `fitMesh` / `fitMeshGpu` grid fits now default to `farWeight: 0.1`
  (`GRID_FAR_WEIGHT` in `src/fit/samples.ts`, applied in `fitMeshCore`).
  `selectSamples` itself still defaults to 1, because it is the unbiased
  wRMS32 metric used by the scripts and tests. This changes existing grid
  results: the trees, and the reported `loss` (now weighted by 0.1 in the
  far field, so numerically smaller). Pass `sampling: { farWeight: 1 }` to
  reproduce the old fits exactly.
- `scripts/fit-baseline.ts -- --far 1` prints the old fingerprint, unchanged
  (checked against HEAD). The new default fingerprint:

```
cube 24: loss 4.59700322331745e-18 prims 1 hist box:normals
torus 24: loss 0.0000011688065922872506 prims 1 hist torusx
suzanne 24 {maxPrimitives:4}: loss 0.003060443103017212 prims 4 hist cylindery,box,sphere:fit,cylinder:pca
suzanne 32 {maxPrimitives:12}: loss 0.0006614671765991701 prims 12 hist cylinder:fit,box,torusz,torusx,box:peak,sphere:peak,box:peak,box:peak,cylinder:peak,box:peak:pair,box:peak:pair,cylinder:peak-disk
teapot 24 {maxPrimitives:6,searchRestarts:2,polishClamp:[2,1]}: loss 0.003725826591177356 prims 6 hist cylinder:fit,cylinder:fit,cylinder:pca-disk,cylinder:peak-disk:pair,cylinder:peak-disk:pair,box:peak
```

- Why 0.1 and not 0.03 / 0.01: below 0.1 the Chamfer still improves (0.03
  vs 0.1: -0.017, 21/24), but Hausdorff stops improving: lower in 16/24
  pairs, yet +0.024 on the mean because of a heavy tail. In that tail the weakly constrained far field starts growing stray
  surfaces. Bunny 12 at w 0.03 / 0.01 has model->mesh maxima of 2.8 and
  3.3 vox on seed 2 (vs 1.6-2.0 at w 1 / 0.1), and the Hausdorff sd rises
  to 0.56-0.83. The far-field error also doubles again (0.34 / 0.46 vox
  beyond 8 vox), and the full-grid RMS in the UI degrades visibly
  (suzanne 64^3, 12 prims, UI: 0.49 vox at w 1, 0.56 at 0.1, 1.52 at 0.01).
  0.1 also matches hybrid's default, so one knob means the same in both
  modes.
- Ambiguous parts:
  - 0.3 is nearly as good on Chamfer (-0.022) at almost no wRMS32 cost
    (+0.010), but it is the weaker setting on the CPU and on normals.
  - At budget 12, teapot gains nothing at w 0.1 (0.160 vs 0.160).
  - Hausdorff wins are 16/24, not a sweep. Bunny at budget 24 is pinned at
    1.63-1.64 at every weight (one thin feature).
- If far-field distances matter (CSG with other SDFs, a full-grid RMS
  target), use `farWeight: 1`, or the UI's "1" option.

**UI.** A "Far-field weight" select next to "Fit samples" sets
`FitSettings.farFieldWeight`:
- "Default (0.1)", plus 1, 0.3, 0.1, 0.03, 0.01;
- the tooltip explains the trade-off;
- it is disabled for surface-only samples.
`runFitRequest` maps it to grid `farWeight` or hybrid `volumeWeight`, for
both the worker and the main-thread GPU fallback (the same function). The
result message reports the weight it used, shown in the status line.
Checked in real Chrome (Playwright, headless: false,
--enable-unsafe-webgpu, GPU fit in the worker; suzanne 64^3, 12 primitives):
- grid at default / 1 / 0.01: status "far-field weight 0.1 / 1 / 0.01", UI
  RMS 0.56 / 0.49 / 1.52 vox, programs of 65 / 63 / 67 instructions;
- hybrid at default / 1: 0.67 / 0.48 vox;
- the 3D view renders each fit, and no console errors.
The main-thread fallback was not exercised (Chrome has WebGPU in workers).
It shares `runFitRequest`, which the Node unit test covers.


### Status: scaling the fit to 100-300 primitives (`FitOptions.scale`, GPU chain mode)

Before: the UI / worker capped the budget at 32, every accepted primitive
triggered an all-parameter refine of the whole tree (O(n^2) total), the GPU
backward pass kept a private tape the length of the whole program (about
1.5k floats per thread at 32 primitives), and the extension stopped at the
first round where none of its top fits passed.

**What changed** (all behind `maxPrimitives > SCALE_AUTO_BUDGET = 24`, or
`scale: true | {...}`; budgets <= 24 run exactly the old code, see below):

1. **Culled chain evaluation, CPU** (`src/fit/chain-eval.ts`,
   `ChainEvaluator`, used by `makeEvaluator` for left-deep chains of >= 12
   links: objectives, scoring, dense eval, field eval). Each link's bounding
   sphere (from its natural parameters; exact primitive SDFs are >= |p - c| - r)
   decides per point whether the link can change the running value P
   (UNION / SMOOTH_UNION: bound > P + k; SUBTRACT: bound > k - P); only the
   points that pass are gathered and evaluated, one BatchEvaluator per link
   shape. Bit-identical to BatchEvaluator (forward, loss, gradient; tested
   on random chains of 40-120 links incl. smooth ops and intersect).
   Speed-up on 12k random points: 2.2x at 12 links, 2.5x at 32, 3.5x at 64,
   4.6x at 128 (hard; smooth 1.6x / 1.8x / 2.5x / 3.5x).
2. **GPU chain mode** (`src/shaders/fit-eval.wgsl`, jobs with
   `chainCount > 0`; `src/fit-gpu/pack.ts` `chainLayout` /
   `packChainProgram`; used for left-deep chains of >= `CHAIN_MIN_LINKS` = 25
   links, so budgets <= 24 keep the interpreter path). No new opcode: the
   job's code is a link table plus each link compiled on its own, so the
   private tape (slots / frames / gradient) is one link long whatever the
   chain length (MAX_P 16 in this mode). Each workgroup computes all link
   bounding spheres into workgroup memory (<= 256 links) and skips culled
   links in the forward. Backward is streaming: pass 1 (the forward) keeps
   the last link z where dP/dP_prev = 0 and the sum of log a_i after it;
   pass 2 re-runs the chain from z and gives each link's coefficient
   b_j prod_{i>j} a_i (a hard chain has one nonzero owner; smooth blends keep
   at most 16, the largest). Per-link gradients are reduced across the
   workgroup in rounds over the links any thread touched (deterministic
   order) into the workgroup's partials row. Adam for jobs above 1024
   parameters runs `fit-adam-large.wgsl` (group per thread, no size-
   dependent workgroup arrays).
3. **Two phases.** A large budget first runs the small-budget extension
   unchanged (global refine of every accepted fit, `extendGain` 0.003) up
   to `scale.from` = 24 primitives or its first failure, so it starts from
   what a budget-24 fit builds; then the local mode below. (Without this,
   teapot at 128 stopped at 32 primitives with Chamfer 0.143 vox on seed 1,
   no better than budget 24: local refines do not move the early, large
   primitives enough.)
4. **Local joint refinement + batched accepts** (`scaleAccept` in
   `greedy.ts`). The frozen candidate fits are unchanged (one primitive
   against per-sample clamp bounds / smooth base: O(samples) per job,
   independent of n). The best fits are grouped into up to `batch` =
   round(maxPrimitives / 32) spatially separated regions (bounding-sphere
   gap > margin = 4 vox); each candidate is then refined together with the
   `neighbours` nearest existing links (all other parameters masked) on the
   samples it can affect (`pointsNear`: within |model| + margin of a free
   link's sphere; `neighbours` 12, `localIterations` 200), re-scored exactly in f64 on all samples, and the best per
   region is accepted; regions are merged when the merge beats the best
   single one. A global refine (`polishIterations` 60) runs every
   `polishEvery` = 16 added primitives and the usual smooth / polish stages
   run at the end.
5. **Proposals at scale**: more residual-peak seeds per op
   (`seeds`, default max(24, 3 batch)); a lower acceptance threshold
   (`extendGain` of the local mode default min(0.003, 0.0064 / maxPrimitives)); when no
   region passes, the next-ranked fits are tried (3 rounds), then one global
   refine and fresh proposals, before the extension stops. Mirror pairs
   count as two primitives everywhere (room, gain per primitive, budget of a
   merged accept).
6. **UI / worker cap**: `MAX_FIT_PRIMITIVES` 256 (index.html input max 256).
   Progress is one 'extend' event per accepted fit, so the event rate does
   not grow with n.

**Small budgets are unchanged.** `scale` is off for maxPrimitives <= 24, and
`scripts/fit-baseline.ts` prints the same fingerprint as HEAD on the same
host (mac1, Node 20; the last digits differ from the lines above, which were
made on another machine: HEAD gives the same digits there).

**Results, CPU backend** (GPU results below). 32^3 grid, default options
(farWeight 0.1), 3 sampling seeds, mean (± sd over seeds); Chamfer /
Hausdorff in 32^3 voxels and the mean normal angle from `evaluateFitDense`
(128^3 dense evaluation), wRMS32 the full-grid weighted RMS (farWeight 1).
Wall time on mac1 (M1 Max, shared, often loaded: ±30%).

| mesh | budget | prims used | time s | wRMS32 | Chamfer | Hausdorff | normal deg |
|---|---|---|---|---|---|---|---|
| suzanne | 24 (old path) | 24 | 68 | 0.217 | 0.161±0.004 | 1.02±0.05 | 24.3 |
| suzanne | 32 | 32 | 89 | 0.201 | 0.142±0.008 | 1.07±0.09 | 23.5 |
| suzanne | 64 | 64 | 190 | 0.168 | 0.117±0.009 | 0.82±0.04 | 22.3 |
| suzanne | 128 | 117 | 275 | 0.150 | 0.111±0.008 | 0.85±0.04 | 21.8 |
| suzanne | 256 (1 seed) | 175 | 431 | 0.135 | 0.094 | 0.78 | 20.2 |
| teapot | 24 (old path) | 15 | 37 | 0.253 | 0.143±0.013 | 0.94±0.13 | 16.0 |
| teapot | 32 | 27 | 53 | 0.234 | 0.120±0.012 | 0.97±0.14 | 14.3 |
| teapot | 64 | 40 | 66 | 0.189 | 0.102±0.014 | 0.93±0.12 | 14.0 |
| teapot | 128 | 63 | 93 | 0.193 | 0.114±0.030 | 0.94±0.16 | 14.5 |
| bunny | 24 (old path) | 24 | 92 | 0.314 | 0.171±0.009 | 1.63±0.01 | 17.5 |
| bunny | 32 | 32 | 117 | 0.258 | 0.144±0.004 | 1.63±0.01 | 15.9 |
| bunny | 64 | 64 | 201 | 0.205 | 0.111±0.002 | 1.64±0.01 | 14.2 |
| bunny | 128 | 128 | 312 | 0.152 | 0.091±0.002 | 1.64±0.01 | 12.9 |
| bunny | 256 (1 seed) | 126 | 401 | 0.144 | 0.096 | 1.65 | 13.3 |

(32 = scale mode with `from` 24, i.e. 8 local primitives on top of the
budget-24 result.) Error falls with the budget on suzanne and bunny
(Chamfer -31% / -47% from 24 to 128, normal angle -2.5 / -4.6 deg).
Bunny's Hausdorff is pinned at 1.63 by one thin feature at every budget.
Teapot runs dry: the extension stops at 40-100 primitives (nothing gains
the threshold) and 128 is within the seed noise of 64.

**Time vs primitive count** (CPU, seconds per added primitive in the local
mode, from the progress curve; both extension modes, hard chain and
smooth, run one after the other on the CPU): 0.5-1.5 s per primitive,
flat in n (suzanne / bunny 128: 0.5-0.9 s in the hard chain, 0.8-1.6 s in
smooth mode), against about 2-3 s per accepted primitive of the old path
at 24 (a full refine each, growing with n). Total time is search (12-30 s) + linear extension +
final smooth / polish (5-20 s): 24 -> 64 -> 128 is 68 -> 190 -> 275 s on
suzanne and 92 -> 201 -> 312 s on bunny. The global polish every 16
primitives is the only O(n) per-step part (O(n^2 / 16) total, a few
percent at 128).

**Sweeps behind the defaults** (CPU, budget 64, suzanne + bunny (+ teapot),
3 seeds, Chamfer):

| variant | suzanne | bunny | teapot |
|---|---|---|---|
| first version, before the retry (6 seeds, gain 0.0011, 6 neighbours x 100 it., stop at first failed round) | 0.124 | 0.137 (46 prims) | - |
| + retry next fits / polish before stopping | 0.122 | 0.131 (51) | - |
| 12 seeds (no retry) | 0.122 | 0.125 (56) | - |
| 12 seeds, gain 0.0004 (no retry) | 0.116 | 0.121 (64) | - |
| 24 seeds, gain 0.0004 | 0.116 | 0.111 | 0.107 (32) |
| 48 seeds, gain 0.0004 | 0.116 | 0.113 | 0.107 (32) |
| 24 seeds, gain 0.0001 | 0.120 | 0.111 | 0.101 (46) |
| 24 seeds, gain 0.0004, 12 neighbours x 200 it. | 0.116 | 0.110 | 0.106 (37) |
| + two phases (from 24), gain 0.0064 / n (final) | 0.117 | 0.111 | 0.102 (40) |

More proposals and a lower threshold mattered most (the extension was
stopping early, not running out of budget). Not kept / no effect: batch 1
(no batched accepts; same quality, about the same time on the CPU, where
the batch does not parallelise), a polish every 8 primitives with 150
iterations (0.120 vs 0.116 on one seed), more than 24 seeds (the peak list
is exhausted before), and running only the smooth extension mode (it
stopped at 45 primitives on suzanne 64 where the hard chain went on).

**GPU** (mac2, M3 Max, Node + Dawn; ran after the CPU sweeps once the
queue's GPU slot freed up). Parity (`tests/gpu/fit-chain.gpu.test.ts`):
chain mode vs BatchEvaluator on chains of 16-200 links (hard, smooth,
mixed with intersect), every loss shape, worst relative errors distance
2.9e-7, loss 3.8e-7, gradient 3.6e-7; chain and interpreter modes agree;
Adam on a 48-link chain matches the CPU refine. The step-for-step check of
the large-job Adam kernel (160 links, > 1024 parameters) matched the loss
history (1e-4) but not the whole final raw vector (1e-2): Adam's
m / sqrt(v) turns round-off-sized gradients (e.g. the rotation of a sphere
link, which has no effect) into full steps of random sign, on either side.
The test now compares the raw vectors on parameters with a real gradient
(> 1e-6 of the largest) and uses hard ops (chain mode keeps at most
CMAX = 16 blend contributions per sample; that truncation is below 4e-7 of
the gradient, parity above); it passes.
`fit-gpu` / `fit-backend` GPU suites: unchanged, pass.

Chain vs interpreter mode (`scripts/bench-chain-gpu.ts`, 16k samples, 100
Adam iterations, random chains; ms, 1 job / 8 jobs; same final losses):

| links | hard: chain | hard: interpreter | smooth: chain | smooth: interpreter |
|---|---|---|---|---|
| 16 | 34 / 109 | 43 / 171 | 46 / 208 | 50 / 193 |
| 32 | 47 / 182 | 110 / 484 | 103 / 412 | 129 / 508 |
| 64 | 73 / 295 | 204 / 905 | 148 / 743 | 234 / 1151 |
| 128 | 122 / 452 | 439 / 2118 | 319 / 1302 | 607 / 2410 |
| 200 | 364 / 753 | 945 / 3667 | 642 / 2278 | 1017 / 3927 |

Chain mode is 2.3-4.9x faster on hard chains from 32 links, 1.2-1.9x on
smooth ones; break-even near 16 links. `CHAIN_MIN_LINKS` stays 25.

GPU fits (`fit-scale-bench`, default options, 3 seeds; wall time includes
compiling; Chamfer / Hausdorff in 32^3 voxels):

| mesh | budget | prims | time s | wRMS32 | Chamfer | Hausdorff | normal deg |
|---|---|---|---|---|---|---|---|
| suzanne 32^3 | 24 / 32 / 64 / 128 | 24 / 32 / 64 / 125 | 6 / 9 / 21 / 28 | .224 / .208 / .176 / .156 | .157 / .143 / .126 / .106 | .96 / 1.00 / .92 / .81 | 24.6 / 24.0 / 22.8 / 21.3 |
| teapot 32^3 | 24 / 32 / 64 / 128 | 24 / 31 / 56 / 94 | 3 / 4 / 8 / 10 | .197 / .182 / .158 / .145 | .115 / .108 / .085 / .085 | .93 / .87 / .92 / .89 | 14.8 / 14.2 / 13.1 / 13.3 |
| bunny 32^3 | 24 / 32 / 64 / 128 | 24 / 32 / 64 / 128 | 6 / 15 / 38 / 71 | .311 / .255 / .198 / .141 | .178 / .148 / .112 / .090 | 1.64 / 1.64 / 1.64 / 1.63 | 18.1 / 16.9 / 14.5 / 12.9 |
| suzanne 48^3 | 24 / 64 / 128 | 24 / 64 / 128 | 11 / 37 / 59 | - | .150 / .115 / .094 | .95 / .85 / .82 | 24.4 / 22.3 / 21.0 |
| teapot 48^3 | 24 / 64 / 128 | 24 / 63 / 114 | 7 / 27 / 55 | - | .100 / .080 / .065 | .87 / .66 / .67 | 14.9 / 13.7 / 12.8 |
| bunny 48^3 | 24 / 64 / 128 | 24 / 64 / 128 | 11 / 62 / 109 | - | .167 / .105 / .089 | 1.64 / 1.63 / 1.61 | 17.3 / 14.1 / 13.3 |

128 primitives take 10-110 s on the GPU (target: a few minutes), about
linear in the count (bunny 32^3: 6 / 15 / 38 / 71 s at 24 / 32 / 64 / 128).
Error falls with the budget everywhere except teapot 32^3 64 -> 128 (flat:
the extension runs dry at 56-107 primitives); at 48^3 teapot keeps
improving (Chamfer 0.100 -> 0.065, Hausdorff 0.87 -> 0.67). GPU and CPU
quality agree within the seed noise.

**Limits / not done.**
- Item 5 (new primitive kinds: ellipsoid, rounded box, capsule): not tried.
  It needs a new opcode in the tree, encoder, CPU and GPU evaluators,
  parity tests and the render / codegen side, and should only go in if it
  beats more spheres / boxes at equal count. Nothing was changed there.
- Residuals are not maintained incrementally: each round still evaluates
  the whole tree on the proposal grid and the search samples. With culling
  this costs O(n) cheap sphere tests per point (a few percent of a round
  at 128).
- The frozen candidate fits still run on all search samples (O(samples)
  per candidate, independent of n); only the local joint refines use
  local samples.
- Teapot stops early: the residual is thin (spout, handle, lid seam), and
  peak proposals there gain less than the threshold.

## 2026-11-28: SDF-to-shader compiler and exporter (status)

`src/rpn/codegen.ts` compiles an SDF tree into straight-line `map(p)` (plus
`map_owner` / `map_prim` for the 3D view) in WGSL or GLSL ES 3.00. It folds
transforms into per-leaf rigid frames and scaled parameters, splits code into
sub-functions of 24 leaves, culls exactly with bounding spheres (the output
equals the uncut evaluation up to f32 rounding) and offers 'inline' literals or
'buffer' parameters (structure-keyed, so edits need no recompile). It also has
grow-in and prefix-visibility hooks. `src/rpn/export-shader.ts` exports a bare
WGSL / GLSL `map()`, a Shadertoy Image-tab shader (orbit camera) and a
single-file HTML page (WebGPU, or WebGL2 that runs the Shadertoy shader).
`src/ui/export-panel.ts` adds the "Export shader" card (WGSL, GLSL Shadertoy,
WebGPU HTML). `src/viz/compiled-raymarch.ts` is a render view and GPU probe
for compiled programs. It is not yet used by the app.

**Verified.**
- Node, `tests/codegen-exec.test.ts`: the generated source text, run by a small
  WGSL / GLSL-subset interpreter (`tests/shader-interp.ts`), matches
  `evaluateRPN` / `evaluateWithOwner`. It covers both languages and both
  parameter modes, table and straight-line owner passes, random trees and
  chains of up to 300 primitives, owner / owner2 / blend, highlight distance,
  grow, prefix visibility and the exported function / Shadertoy sources. The
  relative error is below 1e-5, and a tampered source fails.
- `tests/codegen.test.ts`: plan mirror vs `evaluateTree`, and culling changes
  nothing.
- Dawn on mac2 (M3 Max), `tests/gpu/codegen.gpu.test.ts`, 15/15 pass. Compiled
  vs the frozen raymarch interpreter on 24 random trees x 4096 points and on
  chains of 8 / 24 / 128 / 300 in both modes: max relative |d| error 6.6e-7,
  0 owner / owner2 mismatches, blend weight within 1.3e-5. `map()` matches
  `sdf-eval.wgsl` on a 20^3 grid, packParams edits match a fresh compile, and
  prefix visibility matches prefixTree. The exported WebGPU page's WGSL
  compiles and renders a non-empty image offscreen.
- Compile time (Dawn / Metal, cache defeated): the interpreter pipeline takes
  58 ms. The compiled pipeline takes 66 / 94 / 183 / 288 / 579 ms (inline) or
  57 / 98 / 185 / 330 / 706 ms (buffer) at 8 / 24 / 64 / 128 / 300 primitives.
  Codegen itself takes at most 19 ms.

**Benchmark** (`scripts/bench-codegen-gpu.ts`, mac2 M3 Max, 512x512 compute
sphere trace, up to 160 steps, ~10 mean steps, synthetic fit-like chains;
hit / miss agreement with the interpreter = 1.0 in every row):

| prims | interpreter ms | inline ms (x) | buffer ms (x) |
| ---: | ---: | ---: | ---: |
| 8 | 3.16 | 0.15 (21.6x) | 0.15 (21.7x) |
| 24 | 9.25 | 0.24 (38.8x) | 0.29 (32.3x) |
| 64 | 24.5 | 0.67 (36.5x) | 0.98 (24.9x) |
| 128 | 48.6 | 0.79 (61.5x) | 1.14 (42.8x) |
| 200 | 82.3 | 2.08 (39.5x) | 2.85 (28.9x) |
| 300 | 111.0 | 4.11 (27.0x) | 5.17 (21.5x) |

The speedup comes from two things: there is no per-instruction interpretation
or stack, and the bounding-sphere culling (which the interpreter does not have)
skips far operands. The interpreter's sdf_d rows are the frozen copy
(`tests/gpu/interp-ref.wgsl`), not the live raymarch.wgsl, which is being
reworked for grid culling.

**Unverified (browser only).** The export buttons and downloads in the app,
the exported HTML pages in a real browser (WebGPU and WebGL2), pasting into
Shadertoy, and any GLSL compile: no GLSL compiler is available here (no
glslang). The GLSL is only checked structurally and by the Node interpreter.
The WebGL2 page ignores wheel zoom because the Shadertoy camera distance is a
constant.

## 2026-11-28: render scaling for 100-300 primitive fits (status)

The 3D view (`RaymarchView`, `raymarch.wgsl`) now culls space. `src/viz/raymarch-cull.ts` holds the algorithm, its
exactness argument and a float64 CPU mirror. `src/shaders/raymarch-grid.wgsl` builds the grid on the GPU in one compute
dispatch, and does it again whenever the program, grow state or style changes.
- The program is first flattened: transforms are folded into per-leaf affine maps, and values are kept in world units.
- A 32^3 grid then covers the clip box. For each cell, interval arithmetic drops the operands that provably lose
  everywhere in that cell, and the result is stored as an instruction bitmask plus [lo, hi] bounds.
- The interpreters walk only the masked instructions. These give exactly the same f32 operations as the full program.
- Distance-only queries in far cells (lo >= 0.5 scene radii) return lo.

The highlight x-ray now interprets a small extracted program instead of tracking `hd` in the main interpreter.
Highlight and grow accept primitive ranges. Off-screen targets (`{width, height}` + `readPixels()`) make the view usable
under Node + Dawn. New style options: `culling`, `gridResolution`, `flatProgram`, `farCells` and `debugHits` (hit / owner
output for parity tests).

**Verified** on Dawn / mac2 (M3 Max), `tests/gpu/raymarch-cull.gpu.test.ts`, 10/10 pass. The full GPU suite also passes,
111/111.
- Probe tests: on 8 / 64 / 200-primitive chains, masked evaluation matches plain interpretation to float rounding, with
  owners at least 99.9% equal, and far cells are lower bounds. The GPU grid matches the CPU mirror's far cells. The
  highlight-range distance matches the CPU, and unflattenable programs fall back to the raw interpreter.
- Full rendered frames (192x144, plain and grow + highlight range) at 24 / 128 / 300 primitives:
  - grid without far cells vs the flat interpreter: identical pixels (byte compare);
  - flat vs the raw interpreter: hit and owner agreement 1.0;
  - culled with far cells vs raw: hit agreement >= 0.99978 and owner agreement >= 0.9946. Owners flip only on
    boundary pixels, because the far bound changes sphere-tracing step sizes and the hit point moves within tolerance;
  - shaded image mean |diff| <= 0.24/255, and at most 0.18% of pixels differ by more than 24/255.
- Node: `tests/raymarch-cull.test.ts` checks the CPU mirror. The masked program is bit-exact inside every cell, and
  intervals bound the value.

**Benchmark** (`scripts/bench-raymarch-cull.ts`). Setup: mac2 M3 Max, 1024x768, full shading (shadows, AO, ground),
synthetic fit-like chains, GPU frame time over 12 frames.

| prims | raw ms | flat ms | culled ms | speedup | prims kept per surface cell | grid build ms | build-up anim frame raw / culled ms | hit / owner agree |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 24 | 21.3 | 6.2 | 1.48 | 14x | 3.1 | 0.39 | 21.8 / 1.55 | 0.99999 / 0.9999 |
| 64 | 52.4 | 15.3 | 1.71 | 31x | 4.1 | 0.54 | 51.5 / 1.91 | 1.0 / 0.99999 |
| 128 | 153.8 | 45.1 | 6.12 | 25x | 10.1 | 0.87 | 171.8 / 6.77 | 0.99999 / 0.9991 |
| 300 | ~646 | 101.9 | 8.53 | 76x | 14.9 | 1.86 | ~638 / 8.48 | 0.99998 / 0.9989 |

- At 300 primitives, a full-size raw frame hangs the GPU: the Metal watchdog fires and the device is lost. Raw is
  therefore timed at 512x384 and multiplied by 4 (marked ~).
- Flattening alone gives about 3.3x.
- In the build-up animation frames, the grid is rebuilt every frame.
- Far cells make no measurable difference here (8.53 ms vs 8.34 ms without them). They are kept because they are
  conservative.
- The compiled-shader renderer (`compiled-raymarch.ts`, 300 primitives 4-5 ms at 512x512 in a bare compute trace) is not
  used by the app. A shader compile takes 0.3-0.7 s per structure change, and the animation changes structure every
  step. The culled interpreter needs no compiles.

**UI scaling (pure logic, Node-tested).**
- `tree-layout.ts`: above 40 primitives, layout is compact by default (shorter boxes, chips only in tooltips) and the
  chain spine is folded into segments of 20 primitives. Each folded segment is a 'group' box whose summary lists its
  primitives and op counts. A 300-primitive chain becomes 15 boxes, and any set of expanded segments lays out without
  overlaps (`tests/tree-layout.test.ts`).
- `tree-view.ts`: clicking a group expands it, clicking an op of an expanded segment folds it again, and the segment
  holding the highlight expands automatically. Highlights can be ranges.
- `animation-plan.ts`: above 48 primitives, primitives grow in batches (`primitivesPerStep`, about 40 steps). 100
  primitives build in 34 steps of 3 and 300 in 38 steps of 8, about 12 s instead of 105 s. `makeFrameApplier` grows
  and highlights the whole batch with one prefix program per step. This is covered by `tests/animation-plan.test.ts`,
  including a mock-view test of the applier.
- A "Primitives per step" input was added to the animation card.

**Unverified (browser only).** The following were not checked in a browser (Chrome is never used):
- the folded and compact tree in the DOM: click, keyboard and scroll behaviour, and how it looks;
- the new animation input and summary text;
- on-page frame rates;
- the canvas path of RaymarchView. Only the offscreen path ran under Dawn, though both share the same pipeline and
  shader.

## 2026-11-28: physics fly-in build-up animation (status)

The build-up animation has a second style, "Fly-in (physics)", next to "Grow in place". Primitives fly in from
off-screen, push the pieces already in place (which spring back) and merge with a short widening of the blend width
("goo"). The style is picked in the animation card; preset (Rain, Spiral galaxy, Magnetic, Gooey blobs, Heavy drop),
seed and sliders sit in a folded "Physics settings" box.

- `src/anim/physics.ts` (pure, seeded, 240 Hz fixed-step simulation, sampled at 60 Hz and interpolated). It was ported
  from an older worktree and extended:
  - launches go in groups of `batchSize`, `launchGap` apart;
  - a launch can be checked against the spinning camera at its own launch time (`spin`);
  - starts within a launch group do not overlap;
  - flight wrappers are correct for primitives inside transformed sub-expressions (e.g. a rotated, scaled capsule of
    two spheres). Before this fix they were moved in the wrong frame, and one showed on screen at frame 0.

  Each launched primitive is wrapped in translate/rotate/scale scopes. At rest these are exact identities, so the last
  frame evaluates bit-identically to the fitted tree.
- `src/anim/fly-in.ts` maps the panel settings onto the physics:
  - "primitives per step" sets the launch group size (the batching above 48 primitives);
  - seconds + hold set the launch gap; final hold sets the settle time;
  - spin and elevation drive the camera.

  It also sets the ray clip volume used during flight (fitting volume grown to hold the launch points, capped at 10
  scene radii, x/z centred, min.y kept) and the frame times (last frame = end of simulation).
- `fit-view.ts` `makeFlyInApplier` draws a frame by index: the physics program with `reframe: false`, or the exact
  fitted program on the last frame. Frames can be drawn in any order, so the WebCodecs export works. The panel uses it
  for preview and recording; the on-page and offscreen views share one trajectory (launches are hidden for the wider of
  the page and output aspect).

**Verified (Node).** `tests/anim-physics.test.ts`, `tests/anim-fly-in.test.ts` and `tests/anim-ui-controls.test.ts`
cover:
- batching and launch gaps (300 primitives: 38 groups of 8, about 15 s);
- off-screen starts, and pairwise disjoint starts within each group, for every preset;
- exact convergence of the final frame, and that it draws the fitted program;
- determinism by seed;
- identical frames under reversed, shuffled or repeated frame requests, matching a fresh encode;
- 60 fps frame 2k matching 30 fps frame k;
- the rigid world-space motion of primitives inside a transformed capsule.

**Verified (Dawn, mac2 M3 Max, offscreen, `scripts/render-fly-in.ts`).** Synthetic fit-like chains at 640x360 with
shadows, AO and ground:

| case | groups | ms per frame in flight | screen hits at frame 0 | last frame vs plain fitted render |
| --- | --- | --- | --- | --- |
| n = 24, Rain | 24 of 1 | 1.9 | 0 | 0 differing bytes |
| n = 300, Rain | 38 of 8 | 8.3 | 0 | 0 differing bytes |
| n = 100, Gooey blobs | 34 of 3 | 9.3 | 0 | 0 differing bytes |

Frame time in flight includes the program upload and the culling grid rebuilt every frame.

**Unverified (browser only).** The following were not checked in a browser (Chrome is never used):
- the style and preset controls in the DOM and their layout;
- on-page playback and pause/resume;
- recording through the canvas path;
- frame rates on the page.

## 2026-11-29: new primitive kinds (rounded box, capsule, ellipsoid) (status)

Item 5 of the fit-scaling list. Question: at an equal primitive budget, do
extra primitive kinds improve the fit? **Answer: yes at budget 24, mixed at
budget 64; they stay opt-in** (`FitOptions.primitives`), because the budget-24
path must keep its exact fingerprint and at 64 they do not win everywhere.

**What was added** (end to end, default behaviour unchanged):
- Opcodes `ROUND_BOX` 0x06 (hx, hy, hz, r: `box(p, h) - r`), `CAPSULE` 0x07
  (r, halfHeight on Y), `ELLIPSOID` 0x08 (rx, ry, rz); `LAST_LEAF_OP`. Tree
  builders, encoder, `evaluateRPN` / `evaluateTree` / `evaluateLeafOp`,
  `prefix.ts`, describe / tree view / fly-in physics.
- Ellipsoid: there is no cheap exact distance. It uses iq's first-order
  estimate `k0 (k0 - 1) / k1` (k0 = |p/r|, k1 = |p/r^2|), clamped to
  `>= -min(r)` inside (continuous at the centre). Measured: exact zero set,
  never above the true distance outside (safe for sphere tracing), 2-4 %
  relative RMS error in the near band, but **not 1-Lipschitz** (gradient up
  to 5x at 5:1 eccentricity) and below `|p - c| - r` far away. So it is
  treated as unbounded wherever exact bounds are needed: chain culling
  (`linkSphere`, fit-eval.wgsl `linkBound`: never culled; `nodeSphere` gives
  the geometric sphere for the large-budget heuristics, which re-score
  exactly), codegen culling (radius Infinity), and the render cull grid
  (`flattenProgram` returns null -> raw interpreter fallback). Rounded box and
  capsule are exact and get normal bounding spheres (|h| + r, hh + r).
- Fitter: `nodeLayout` (all log parameters), `BatchEvaluator` forward and
  analytic adjoints (round box = box + dr; capsule; ellipsoid incl. the
  clamped branch), GPU `fit-eval.wgsl` forward / backward / bounds,
  `sdf-eval.wgsl`, `raymarch.wgsl`, `raymarch-grid.wgsl`, the test
  reference `interp-ref.wgsl`, codegen (WGSL / GLSL, inline / buffer /
  tables; helpers only emitted when the kind is present, so older shaders and
  the snapshots are byte-identical).
- Seeding (`src/fit/kinds.ts`): extra kinds are derived from the existing
  proposals, which already estimate pose and extents: every box proposal also
  yields a rounded box (same outer extents, r = 0.25 min h) and an ellipsoid
  (radii = half extents), every cylinder proposal a capsule (same radius and
  length). The greedy proposer is wrapped only when an extra kind is listed;
  anneal's change-kind / grow / shrink moves know the new kinds.
- Checks: `tests/extra-kinds.test.ts` (formulas vs brute force / exact
  ellipsoid distance; RPN == tree; analytic gradient == central finite
  differences at 30 random poses and in a kitchen-sink tree; ChainEvaluator
  bit-identical to BatchEvaluator on 60-link chains with the new kinds;
  codegen plan (culled) and the generated WGSL / GLSL text (Node shader
  interpreter) == evaluateRPN; cull grid exact with round boxes / capsules,
  ellipsoid falls back; proposal variants; a capsule target is fitted with a
  capsule at < half the loss). GPU parity cases were added to
  `rpn.gpu.test.ts`, `fit-gpu-cases.ts`, `fit-chain.gpu.test.ts`,
  `codegen.gpu.test.ts` (see "unverified" below).
- `scripts/fit-baseline.ts` prints the same fingerprint as HEAD (same host,
  checked before / after). `npm test` and `npm run typecheck` pass.

**Benchmark** (`scripts/fit-scale-bench.ts`, grid 32^3, default options,
3 seeds; **CPU backend on the laptop**: the queue's GPU slot on mac2 was
taken by higher-priority hulk jobs for the whole session, the GPU job never
started). Variants: default kinds, default + one extra kind, default + all
three. Chamfer / Hausdorff in 32^3 voxels, normal = mean angle (deg) from
`evaluateFitDense`, wRMS32 the full-grid weighted RMS. Default rows
reproduce the CPU table of the fit-scaling section.

| mesh | budget | kinds | prims | time s | wRMS32 | Chamfer | Hausdorff | Haus99 | normal deg |
|---|---|---|---|---|---|---|---|---|---|
| suzanne | 24 | default | 24 | 28 | 0.217 | 0.161±0.004 | 1.02 | 0.65 | 24.3 |
| suzanne | 24 | +roundBox | 24 | 33 | 0.226 | 0.156±0.008 | 1.12 | 0.61 | 24.2 |
| suzanne | 24 | +capsule | 24 | 34 | 0.211 | 0.149±0.003 | 0.96 | 0.60 | 24.1 |
| suzanne | 24 | +ellipsoid | 24 | 34 | 0.232 | 0.153±0.005 | 1.01 | 0.60 | 24.0 |
| suzanne | 24 | +all | 24 | 40 | 0.230 | 0.153±0.006 | 0.99 | 0.61 | 23.8 |
| suzanne | 64 | default | 64 | 66 | 0.165 | 0.110±0.002 | 0.82 | 0.48 | 21.7 |
| suzanne | 64 | +roundBox | 63.7 | 72 | 0.173 | 0.114±0.008 | 0.90 | 0.48 | 21.8 |
| suzanne | 64 | +capsule | 64 | 72 | 0.172 | 0.119±0.005 | 0.91 | 0.51 | 22.1 |
| suzanne | 64 | +ellipsoid | 64 | 81 | 0.186 | 0.122±0.004 | 0.82 | 0.49 | 22.0 |
| suzanne | 64 | +all | 64 | 95 | 0.180 | 0.115±0.006 | 0.95 | 0.50 | 21.9 |
| teapot | 24 | default | 15.3 | 14 | 0.253 | 0.143±0.013 | 0.94 | 0.62 | 16.0 |
| teapot | 24 | +roundBox | 18.7 | 20 | 0.190 | 0.110±0.024 | 0.96 | 0.49 | 14.5 |
| teapot | 24 | +capsule | 22.0 | 26 | 0.200 | 0.100±0.008 | 0.94 | 0.49 | 13.9 |
| teapot | 24 | +ellipsoid | 23.0 | 24 | 0.211 | 0.109±0.017 | 1.29 | 0.48 | 13.8 |
| teapot | 24 | +all | 17.3 | 27 | 0.161 | 0.099±0.018 | 1.22 | 0.48 | 13.6 |
| teapot | 64 | default | 39.7 | 27 | 0.190 | 0.103±0.015 | 0.93 | 0.45 | 14.2 |
| teapot | 64 | +roundBox | 51.0 | 43 | 0.165 | 0.094±0.018 | 0.93 | 0.49 | 13.8 |
| teapot | 64 | +capsule | 47.7 | 46 | 0.172 | 0.089±0.007 | 0.81 | 0.45 | 13.3 |
| teapot | 64 | +ellipsoid | 47.3 | 49 | 0.185 | 0.085±0.005 | 1.37 | 0.47 | 13.0 |
| teapot | 64 | +all | 50.7 | 56 | 0.137 | 0.078±0.009 | 1.10 | 0.44 | 12.8 |
| bunny | 24 | default | 24 | 34 | 0.314 | 0.171±0.009 | 1.63 | 0.75 | 17.5 |
| bunny | 24 | +roundBox | 24 | 36 | 0.295 | 0.169±0.003 | 1.64 | 0.70 | 16.7 |
| bunny | 24 | +capsule | 24 | 46 | 0.272 | 0.165±0.006 | 1.64 | 0.66 | 16.5 |
| bunny | 24 | +ellipsoid | 24 | 40 | 0.294 | 0.175±0.007 | 1.64 | 0.77 | 17.6 |
| bunny | 24 | +all | 24 | 48 | 0.251 | 0.152±0.012 | 1.64 | 0.67 | 16.0 |
| bunny | 64 | default | 64 | 78 | 0.207 | 0.112±0.003 | 1.64 | 0.51 | 14.1 |
| bunny | 64 | +roundBox | 64 | 82 | 0.207 | 0.111±0.003 | 1.63 | 0.50 | 14.1 |
| bunny | 64 | +capsule | 64 | 87 | 0.194 | 0.110±0.003 | 1.64 | 0.49 | 13.6 |
| bunny | 64 | +ellipsoid | 64 | 124 | 0.184 | 0.105±0.001 | 1.63 | 0.47 | 13.7 |
| bunny | 64 | +all | 64 | 113 | 0.173 | 0.104±0.009 | 1.63 | 0.47 | 13.2 |

Kinds used (mean per fit): capsules are taken often (suzanne 24: 7.7 of 24,
bunny 64: 17 of 64), ellipsoids less (4-18), mostly in place of boxes and
cylinders.

**Reading.**
- Budget 24: every variant except +ellipsoid on bunny lowers Chamfer and the
  normal error. +capsule is the most consistent (suzanne -7 %, bunny -4 %,
  teapot -30 %, Hausdorff never worse, normals -0.2 to -2.1 deg). The teapot
  gain is partly **not at equal count**: with the default kinds the
  extension runs dry at 15 primitives, the extra variants give it more
  candidates that pass the gain threshold (17-23 primitives).
- Budget 64: mixed. Bunny and teapot improve with +all / +ellipsoid
  (bunny Chamfer -7 %, teapot -24 %, the latter again with more primitives),
  but every variant is worse on suzanne (+0.004 to +0.012 Chamfer; within
  the noise for +roundBox / +all, 2-6 default sd for +capsule / +ellipsoid),
  and the ellipsoid raises teapot's Hausdorff (0.93 -> 1.37 at 64, 0.94 ->
  1.29 at 24; Haus99 is unchanged, so it is a few far points; not
  inspected further).
- The ellipsoid's distance is an estimate, which shows up as a worse wRMS32
  on suzanne even where its Chamfer is better; the dense mesh -> model
  metric reads |model| at mesh points and so slightly favours it (its
  values are <= the true distance).
- Cost: more proposals (each box / cylinder proposal gets variants) and
  ellipsoid links are never culled: 1.1-1.6x wall time.

**Decision.** Not turned on by default anywhere. The budget where they help
clearly (24) is the small-budget path whose fit-baseline fingerprint must
stay identical, and at 64 no kind wins on all three meshes. Recommended
opt-in: `primitives: [...DEFAULT_KINDS, 'capsule']` for small budgets (the
most robust gain), all three for organic meshes at larger budgets.

**Unverified.**
- GPU: the new parity cases (sdf-eval / raymarch probe `extra_kinds`,
  fit-eval forward + gradient `round_box` / `capsule` / `ellipsoid` /
  `extra_mixed`, chain mode with extra kinds, codegen vs interpreter with
  extra kinds) and the GPU benchmark (`sh scripts/kinds-bench.sh default
  roundBox capsule ellipsoid all` through the queue on mac2) never ran: queue
  job 113030 (the whole GPU suite) was still queued behind hulk jobs when
  this was written. The WGSL mirrors the CPU code line by line and the
  Node shader interpreter checks the generated codegen WGSL, but the
  hand-written shaders (fit-eval, sdf-eval, raymarch, raymarch-grid) have
  not been compiled under Dawn.
- Rendering of the new kinds in the browser (tree-view icons, raymarch view)
  was not looked at.

## 2026-11-29: smooth look as the large-budget default (status)

Question: make variant e of the smooth-look experiment (`primitives`
sphere / cylinder / torus / plane / roundBox, `extendSmooth: 1`,
`smoothUnion: [1.5, 3]`) the default for budgets above `SCALE_AUTO_BUDGET`
(24)? Suzanne at budget 100 (3 seeds, e vs default): Chamfer 0.118 vs 0.126,
normal 22.1 vs 23.2 deg, Hausdorff 1.05 vs 0.99 (noise), 3x faster, visibly
less blocky. **Decision: yes, for budgets > 24 only**, after checking that it
does not hurt other meshes.

**Cross-mesh check** (`scripts/fit-smooth-look.ts --mesh M --variants a,e
--seeds 1,2,3 --budget 64`, GPU backend under Node + Dawn on the laptop's
Metal, mesh-driven hybrid sampling, 48^3 reference field, dense metric at
128^3; Chamfer / Hausdorff in 32^3 voxels, mean over 3 seeds; a = defaults
before this change, e = smooth look):

| mesh | variant | prims | time s | Chamfer | Hausdorff | normal deg |
|---|---|---|---|---|---|---|
| teapot | a (old default) | 53 | 11.3 | 0.082 | 0.97 | 14.0 |
| teapot | e | 49 | 5.0 | 0.094 | 1.00 | 13.7 |
| bunny | a (old default) | 64 | 26.1 | 0.125 | 1.66 | 15.7 |
| bunny | e | 64 | 10.2 | 0.119 | 1.64 | 15.1 |

Per seed (a / e, Chamfer): teapot 0.082, 0.084, 0.081 / 0.076, 0.110, 0.095
(seed 2 of both stopped early, 33 / 37 primitives); bunny 0.122, 0.129,
0.125 / 0.121, 0.119, 0.118. Stills (seed 1, `build/smooth3/{teapot,bunny}/sheet-all.png`,
top row a, bottom row e; front and 40 degree views): on both meshes e has no
hard boxes sticking out of the surface; the bunny's ears and the teapot's
handle loop and spout are better formed, while the teapot lid / body junction
is a bit lumpier. Bunny is better or equal on every metric and 2.5x faster;
teapot is 15 % worse in Chamfer (about 0.012 voxel, seed-dependent: 2 of 3
seeds are within 0.01 of the default), equal in Hausdorff, slightly better in
normals, and 2.2x faster. Not clearly worse, so the default changes globally
for large budgets. Fallback for a teapot-like regression: pass
`primitives: [...DEFAULT_KINDS]` or `extendSmooth: [0, 1]` explicitly.

**Change**: `resolveLargeBudgetDefaults` (`src/fit/greedy.ts`, called first
thing in `fitMeshCore`, so the CPU, GPU and coarse-to-fine paths all see it)
fills `primitives`, `extendSmooth` and `smoothUnion` only when the caller left
that option `undefined`, only when `maxPrimitives > SCALE_AUTO_BUDGET`; other
budgets get the very same options object. UI / worker: `resolveFitSettings`
leaves `primitives` undefined and `runFitRequest` forwards it unset, and the UI
has no controls for the other two, so the app gets the default with no further
change. Verification: `tests/fit-ui-logic.test.ts` (resolution of each option,
explicit values kept including `smoothUnion: false` and `extendSmooth: 0`,
budgets <= 24 return the identical object); `scripts/fit-baseline.ts`
fingerprint identical before / after (same host); a default suzanne budget-100
seed-1 fit now equals the earlier variant-e row exactly (Chamfer 0.118,
Hausdorff 1.074, normal 22.06). `npm test` and `npm run typecheck` pass.
Unverified: the browser app itself (no Chrome by rule).

## 2026-11-29: removal moves in the large-budget extension (status)

Question: the extension only appends links to a left-deep UNION / SUBTRACT
(smooth) chain, so a later union can fill what an earlier subtract carved and
joint refines can leave earlier primitives without effect. Are there dead
primitives, and does removing them (and re-using the slots) help?
**Answer: yes on both counts; `FitOptions.prune` is on by default for budgets
> 24** (budgets <= 24 run the exact old path).

**Measurement** (`scripts/fit-prune-probe.ts`, fits made with the defaults
before this change: GPU under Node + Dawn on the laptop, hybrid samples, 48^3
field, seeds 1-3, sums over the 3 seeds). Each link of the final chain is
removed on its own (chain re-linked, see below) and the full tree re-scored
exactly on the fit's sample set, then again after a 100-iteration local
refine of its 12 nearest links (kept if better). Dead = removal raises the
loss by < 0.5 %; harmful = removal lowers it.

| mesh, budget | prims | union | dead union | harmful | subtract | dead subtract | harmful | removal changes nothing at all |
|---|---|---|---|---|---|---|---|---|
| suzanne 64 | 192 | 114 | 16 (14 %) | 1 | 78 | 29 (37 %) | 1 | 30 |
| suzanne 100 | 298 | 174 | 48 (28 %) | 1 | 124 | 60 (48 %) | 0 | 80 |
| teapot 64 | 148 | 110 | 33 (30 %) | 1 | 38 | 24 (63 %) | 0 | 50 |
| teapot 100 | 182 | 133 | 44 (33 %) | 1 | 49 | 37 (76 %) | 0 | 69 |
| bunny 64 | 192 | 122 | 9 (7 %) | 0 | 70 | 17 (24 %) | 0 | 23 |
| bunny 100 | 300 | 176 | 32 (18 %) | 0 | 124 | 51 (41 %) | 0 | 66 |

About a quarter of a budget-100 fit is dead, and a third of it (one in
four to five links) has exactly zero effect on every sample (culled
everywhere, or overridden by later links). Subtracts are dead about twice as
often as unions (41-76 % of subtracts at budget 100), which matches the
suspicion that later unions refill earlier cuts. The neighbour refine never
turned a live link into a dead one (the dead counts with and without it are
identical), so dead links are dead outright, not "almost redundant".
Harmful links are rare (0-1 per 3 fits).

**What was added.**
- `src/fit/prune.ts`: `removeLinks` (drop links, re-link: the first remaining
  link becomes the base with op UNION and k 0, leading SUBTRACTs that are
  left with nothing to cut are dropped as well; works for hard and smooth
  ops), `mirrorGroups` (mirrored pairs: same op and kind, bounding spheres
  mirror images within 1.5 voxels + 20 % of the radius; removed together or
  not at all), `removalCosts` (exact loss change of each removal: a link can
  only change the chain where the culling `ChainEvaluator` did not skip it, new
  `ChainEvaluator.activeIndices(j)`, so each removal is re-evaluated on that
  subset only), `linkMask` / `removalNeighbours` for the local refine.
- `greedy.ts`, local (scale) mode only: every `every` = 8 added primitives and
  whenever the budget is full, removals are taken cheapest first while the
  cost per removed primitive is <= `tolerance` (default: the local
  extendGain, i.e. less than any accepted add must gain, so a removed link
  cannot be re-added and the loop cannot cycle); if none qualifies, the 4
  cheapest (cost <= 8 tolerance) get a local refine of their 12 neighbours
  (one job batch) and the best is taken if it then qualifies. At a full budget
  with nothing dead, a swap removes the cheapest group if its cost is below
  the median recent add gain per primitive; the freed slot is refilled by the
  normal add step and the swap is undone unless the loss ends below the start
  (up to 4 swaps). The extension returns its lowest-loss state, then drops
  links whose removal is free (cost <= 1e-6). Removals at most
  round(maxPrimitives / 2) per extension. Progress: a `prune` event, history
  entries `remove:<kind>`.

**Benchmark** (`scripts/fit-scale-bench.ts --mode hybrid --res 48`, GPU under
Node + Dawn on the laptop, 3 seeds, defaults, `prune` on vs `prune: false`;
Chamfer / Hausdorff in 32^3 voxels, dense metric at 128^3; lossVox = sqrt of
the fit loss in 48^3 voxels; time includes compiling):

| mesh | budget | prune | prims | removed | time s | lossVox | Chamfer | Hausdorff | normal deg |
|---|---|---|---|---|---|---|---|---|---|
| suzanne | 64 | off | 64.0 | 0 | 6.3 | 0.219 | 0.128±0.001 | 1.06 | 22.77 |
| suzanne | 64 | on | 64.0 | 16.3 | 8.5 | 0.210 | 0.124±0.002 | 1.09 | 22.40 |
| suzanne | 100 | off | 99.3 | 0 | 9.1 | 0.197 | 0.118±0.002 | 1.05 | 22.13 |
| suzanne | 100 | on | 94.7 | 19.0 | 12.9 | 0.193 | 0.117±0.002 | 1.04 | 22.14 |
| teapot | 64 | off | 49.3 | 0 | 4.7 | 0.176 | 0.094±0.014 | 1.00 | 13.68 |
| teapot | 64 | on | 47.0 | 12.0 | 6.0 | 0.168 | 0.092±0.014 | 1.01 | 13.67 |
| teapot | 100 | off | 60.7 | 0 | 5.9 | 0.163 | 0.088±0.015 | 1.00 | 13.60 |
| teapot | 100 | on | 45.0 | 15.0 | 6.4 | 0.168 | 0.090±0.014 | 0.93 | 13.48 |
| bunny | 64 | off | 64.0 | 0 | 9.8 | 0.213 | 0.120±0.001 | 1.64 | 15.06 |
| bunny | 64 | on | 61.7 | 8.7 | 12.0 | 0.210 | 0.117±0.002 | 1.65 | 14.74 |
| bunny | 100 | off | 100.0 | 0 | 14.5 | 0.192 | 0.110±0.003 | 1.64 | 14.75 |
| bunny | 100 | on | 98.3 | 21.0 | 22.0 | 0.171 | 0.100±0.004 | 1.64 | 13.88 |

Per seed (Chamfer off / on): suzanne 64 0.128 / 0.124, 0.127 / 0.122,
0.129 / 0.127; suzanne 100 0.118 / 0.120, 0.116 / 0.114, 0.120 / 0.117;
bunny 100 0.106 / 0.104, 0.114 / 0.101, 0.110 / 0.095; teapot 100
0.077 / 0.081, 0.109 / 0.110, 0.078 / 0.081 (with 42 / 38, 40 / 31,
100 / 66 primitives).

**Reading.**
- Where the budget binds (suzanne 64, bunny 64 / 100) the freed slots are
  refilled with useful primitives: Chamfer -3 % (suzanne 64), -2.5 % (bunny
  64), -9 % (bunny 100, every seed better, normal error -0.9 deg). Hausdorff is
  unchanged (bunny's is pinned by one thin feature as before).
- Where the extension runs dry before the budget (suzanne 100 ends at 90-99,
  teapot at 31-66 primitives) pruning mostly compacts: equal Chamfer / normals
  within the seed noise with 5 % (suzanne) to 26 % (teapot 100: 45 vs 61)
  fewer primitives. Teapot 100's loss and Chamfer are 2-3 % worse on average,
  within the seed sd (0.014); its Hausdorff is a little better.
- Cost: 1.1-1.5x wall time (the exact ranking is CPU work: one culled chain
  evaluation plus one subset evaluation per group, per removal).
- Swaps were not counted separately (the `removed` column includes them);
  the budget is full only on bunny and suzanne 64, where dead links already
  free slots at every full-budget check, so swaps can only have run late.
- Stills (suzanne 100, seed 1, `scripts/fit-smooth-look.ts --variants p,q`,
  `build/prune/sheet-all.png`; top prune, bottom no prune): the same overall
  shape; the pruned fit (90 primitives) has smoother, less cut-up ears (the
  dead ear-hole subtracts are gone) and otherwise the same eye / brow
  cylinders. This seed is its worst case in normals (23.0 vs 22.1 deg); the
  other two seeds are equal or better (22.06 vs 22.04, 21.35 vs 22.29).

**Decision.** On by default for maxPrimitives > SCALE_AUTO_BUDGET (it never
loses beyond the seed noise, wins clearly where the budget binds, and always
gives fewer or equal primitives); `prune: false` restores the old extension.
Budgets <= 24 are untouched (prune needs the scale mode): `scripts/fit-baseline.ts`
prints the same fingerprint as HEAD (checked in a worktree of HEAD on the same
host). `npm test` (incl. `tests/fit-prune.test.ts`: re-linking of hard and
smooth chains, leading SUBTRACTs, `linkMask`, mirror pairs removed together,
exact removal costs on random 40-link hard / smooth chains, a budget-28 CPU
fit seeded with 24 dead links: removals happen, budget respected, loss
within 2 % of the fit without prune) and `npm run typecheck` pass.

**Unverified / not done.** The browser app (progress text for the new event)
was not looked at (no Chrome by rule). Only the GPU backend was benchmarked
(the CPU path runs the same generator). The hard-chain extension mode
(`extendSmooth: 0`) is covered by the unit test only, not benchmarked. The
"dead on the samples" test can remove a link that shapes the surface between
samples; the dense metric shows no systematic effect.

## 2026-11-29: clean fits for 16-48 primitives (status)

User complaint: suzanne fits at small and medium budgets are lumpy and do not
read as Suzanne (floating cylinders on the brow, plates, odd and unequal ears,
100-200 tiny pieces at large budgets). Goal: fewer, larger, cleaner,
mirror-symmetric shapes at budgets 12-48, judged by looking at neutral-shaded
stills and by new shape-quality measures rather than Chamfer alone.
**Result: a "clean recipe" (ellipsoid init + organic kinds + roughness / size /
mirror priors) is now the default for 16 <= maxPrimitives <= 48.** It looks
clearly better on suzanne, bunny and teapot at 16-24 and on suzanne / bunny at
32-48, is 2-3x faster at 16-24, and wins on Chamfer up to 24 but loses 5-25 %
of Chamfer at 32-48 on suzanne / teapot (it stops early, with fewer
primitives).

**New measures** (`evaluateQuality` in `src/fit/dense-eval.ts`, also
`evaluateFitDense(..., { quality })`, ~2-4 s per fit; all in vox32 units):
precision / recall Chamfer (fit surface -> mesh, mesh -> fit; the existing
`modelToMesh` / `meshToModel`), normal angle p90, surface-area ratio,
6-connected inside components (all / >= 0.2 % of the volume), volume outside
the mesh and missing volume (sampled on a 65^3 sub-lattice; suzanne's eye
shells overlap the head, so the divergence-theorem volume was not usable),
curvature error and roughness (Laplacian of the distance at 4000 mesh points,
step 1 vox32; roughness = mean |k - mean k of 12 neighbours|, "excess" = fit
minus mesh where the mesh's own variation is below its median), mirror
asymmetry mean |f(p) - f(mirror p)| at mesh points, and 8 orthographic views
(azimuth 45 deg steps, 128^2, mesh ray-traced through the BVH, fit
sphere-traced on the CPU): silhouette XOR / union, depth error, normal error.

Which measures agree with the eye (calibrated on ~30 stills: rounds r1-r8 in
`build/clean/`; my visual order e.g. at 24: old default << search with soft
kinds < ellipsoid init < ellipsoid init + min size / roughness):
- **roughness (roughFit / roughEx): the best single correlate.** The old
  default is 0.18-0.24 at every budget and mesh, clean fits 0.06-0.15, and
  within the clean variants it ranks the knobbier ones higher.
- **components (significant)**: a reliable detector of floating pieces (old
  default seed 2: 3 components at 16-32; ellipsoid init with too many
  clusters: 2-4; the clean recipe 1 except teapot 48).
- **asymmetry**: ranks the old default and the plain search worse (0.11-0.15
  vs 0.06-0.09) and caught lopsided ears; misses one-sided small features (a
  single eye socket) because those sit behind the mesh points.
- Chamfer / precision / recall / depth / image normals: separate the old
  default from clean fits at 16-24 only; at 32-48 the old default has the best
  Chamfer while looking worst. Within the clean variants Chamfer is
  anti-correlated with the look (more small primitives = lower Chamfer).
- silhouette error favours the old default at 32-48 (coverage, not look);
  area ratio (0.83-0.87 for everything on suzanne) and outside volume barely
  move: not useful here.

**What was added (all opt-in options; the recipe turns them on):**
- `FitOptions.init: 'ellipsoids'` + `initPrimitives` (`src/fit/ellipsoid-init.ts`):
  k-means (k-means++ seeded) of the field's inside voxels on one side of the
  mirror plane, one ellipsoid per cluster from its covariance (semi-axes
  sqrt(5 lambda)); a cluster reaching the plane whose centre is within half the
  extent of (cluster + reflection) becomes one on-plane symmetric ellipsoid,
  every other cluster a mirrored pair; largest first, then refined and extended
  like `initialTree`. More than ~18 clusters fragment thin parts (suzanne's
  ears became 2-3 floating ellipsoids at 24-36 clusters), hence the cap.
- `roughnessWeight` (`src/fit/roughness.ts`): score = loss + w voxel^2
  roughness on a 384-point near-surface probe (7 forward evaluations per point,
  no backward pass), used for the extension's acceptance and ranking (global
  pick and `scaleAccept`, incl. the batched merge). Not in the Adam loss, prune
  or replace pass. At 0.1 it changed nothing; at 0.3 it stops the extension
  earlier (suzanne 48: 26-33 instead of 48 primitives) and drops knobby adds.
- `minPrimitiveSize` (voxels, bounding radius): extension candidates below it
  are dropped.
- `mirrorPairsOnly`: with a mirror plane the extension adds off-plane
  primitives only as mirrored pairs.
- `clean` / `resolveCleanDefaults` (greedy.ts, applied before
  `resolveLargeBudgetDefaults` in `fitMeshCore`): for 16 <= budget <= 48 fills,
  each only when undefined, primitives sphere / ellipsoid / capsule, init
  'ellipsoids' with min(18, round(0.75 budget)), extendSmooth 1, smoothUnion
  [1.5, 3], replacePasses 0, roughnessWeight 0.3, minPrimitiveSize 2,
  mirrorPairsOnly true. `clean: false` restores the previous defaults (the
  large-budget smooth look + prune for 25-48, the old path for 16-24).
- `scripts/fit-smooth-look.ts`: `--ref` (mesh reference row), `--from`
  (re-evaluate saved fits), fixed framing (mesh bounds) for every row, the
  quality measures, variants `old` and the s / e / f / g rounds.
  `scripts/render-fit-video.ts --colors 0` renders videos in one neutral
  material instead of the rainbow owner colours.

**Rounds** (suzanne, seed 1, GPU under Node + Dawn on the laptop, hybrid
samples, 48^3 field; sheets `build/clean/r*/sheet-all.png`, rows = mesh, then
variants in the order run): r1 soft kinds via the search (s1, s2 no subtract,
s4 conservativeWeight 20): smoother but still asymmetric plates and odd ears;
r2 ellipsoid init (e1, e2): symmetric round cranium and real ears at once;
roundBoxes from the replace pass made plates -> organic kinds only,
replacePasses 0 (r3: e3-e7, s5); min size 2 removed the knobs (e6, e7 best);
r4 at 16 / 32 / 48: more init clusters fragment the ears (2-4 components), so
the init is capped at 18 (r5: f1-f4); wider blends ([3, 6], f2) fill the budget
with eye sockets but one-sided ones; r6 mirrorPairsOnly (g1, g2); r7 teapot /
bunny; r8 seed 2. g1 became the recipe.

**Comparison** (defaults after vs before, `scripts/fit-smooth-look.ts
--variants old,a`, sheets `build/clean/final-<mesh>-b<budget>/sheet-all.png`,
rows mesh / old / new; Chamfer, Hausdorff, precision P, recall R, roughness in
vox32, normal in deg; suzanne seeds 1 and 2, teapot / bunny seed 1):

| mesh | budget | defaults | prims | time s | Chamfer | Hausdorff | P | R | normal mean / p90 | comps | rough | asym |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| suzanne | 16 | old | 16 / 16 | 5.9 / 5.1 | 0.210 / 0.193 | 1.40 / 1.56 | 0.200 / 0.185 | 0.220 / 0.201 | 28.4 / 60.8, 27.5 / 57.9 | 1 / 3 | 0.236 / 0.183 | 0.154 / 0.116 |
| suzanne | 16 | clean | 16 / 16 | 1.5 / 1.6 | 0.187 / 0.184 | 1.70 / 1.65 | 0.167 / 0.167 | 0.207 / 0.202 | 24.8 / 51.2, 24.9 / 50.5 | 1 / 1 | 0.111 / 0.112 | 0.066 / 0.082 |
| suzanne | 24 | old | 24 / 24 | 9.3 / 8.7 | 0.194 / 0.179 | 1.23 / 1.65 | 0.192 / 0.174 | 0.197 / 0.184 | 28.1 / 60.4, 26.7 / 57.3 | 1 / 3 | 0.230 / 0.216 | 0.130 / 0.125 |
| suzanne | 24 | clean | 24 / 24 | 3.2 / 3.0 | 0.168 / 0.164 | 1.69 / 1.27 | 0.152 / 0.149 | 0.184 / 0.179 | 24.0 / 49.6, 24.0 / 48.6 | 1 / 1 | 0.109 / 0.124 | 0.067 / 0.067 |
| suzanne | 32 | old | 32 / 32 | 4.4 / 4.5 | 0.151 / 0.143 | 1.20 / 1.01 | 0.145 / 0.133 | 0.158 / 0.152 | 24.4 / 52.5, 24.1 / 53.5 | 1 / 3 | 0.201 / 0.215 | 0.118 / 0.074 |
| suzanne | 32 | clean | 28 / 32 | 5.3 / 5.0 | 0.161 / 0.148 | 1.76 / 1.06 | 0.146 / 0.134 | 0.176 / 0.162 | 23.5 / 48.3, 23.1 / 46.1 | 1 / 1 | 0.123 / 0.149 | 0.076 / 0.076 |
| suzanne | 48 | old | 48 / 48 | 7.3 / 6.2 | 0.134 / 0.132 | 1.08 / 1.11 | 0.128 / 0.126 | 0.139 / 0.138 | 23.2 / 49.5, 23.2 / 50.3 | 1 / 2 | 0.217 / 0.216 | 0.109 / 0.072 |
| suzanne | 48 | clean | 33 / 48 | 6.0 / 10.5 | 0.158 / 0.137 | 1.52 / 1.22 | 0.145 / 0.127 | 0.170 / 0.148 | 23.8 / 48.7, 22.8 / 47.8 | 1 / 1 | 0.133 / 0.159 | 0.095 / 0.086 |
| teapot | 24 | old | 24 | 5.6 | 0.107 | 0.95 | 0.101 | 0.112 | 15.1 / 37.9 | 1 | 0.125 | 0.074 |
| teapot | 24 | clean | 24 | 3.2 | 0.098 | 1.71 | 0.085 | 0.111 | 14.2 / 33.3 | 1 | 0.065 | 0.036 |
| teapot | 48 | old | 46 | 7.0 | 0.076 | 0.98 | 0.072 | 0.081 | 13.1 / 32.5 | 1 | 0.114 | 0.040 |
| teapot | 48 | clean | 37 | 6.3 | 0.095 | 1.51 | 0.084 | 0.107 | 14.0 / 32.7 | 2 | 0.074 | 0.049 |
| bunny | 24 | old | 24 | 15.6 | 0.178 | 1.64 | 0.187 | 0.169 | 17.9 / 37.2 | 1 | 0.181 | - |
| bunny | 24 | clean | 24 | 4.6 | 0.161 | 1.64 | 0.163 | 0.158 | 17.4 / 36.1 | 1 | 0.086 | - |
| bunny | 48 | old | 48 | 11.2 | 0.135 | 1.65 | 0.140 | 0.129 | 15.5 / 31.5 | 1 | 0.170 | - |
| bunny | 48 | clean | 44 | 81.9* | 0.121 | 1.69 | 0.124 | 0.118 | 14.2 / 28.4 | 1 | 0.120 | - |

(* the same fit took 10.5 s in round r7; the 82 s is laptop load, not the
recipe.) "old" at 16-24 is the small-budget path (hard boxes / cylinders, the
search); at 32-48 the large-budget smooth look with prune.

**Reading.**
- Looks (stills): at 16 and 24 the clean fits read as Suzanne: one round
  cranium, two equal flat ears, brow / eye ellipsoids, snout and chin, no
  plates or floating parts; the old default has boxes on the brow, a square
  chin column and unequal ears (or floating ear pieces, seed 2). Bunny
  improves the same way (smooth ears and feet instead of plates). Teapot: no
  plates on the lid rim and a smooth spout, but the handle is an open crescent
  at 24 and has a gap at 48, and the lid knob is a ring at 24.
- At 32-48 the clean fits are still far cleaner than the old default
  (roughness 0.12-0.16 vs 0.20-0.22, 1 component), but they are lumpier than
  at 24 (eye balls and a knobby chin appear) and not perfectly symmetric
  (asymmetric small features after the unconstrained refines). With fewer
  primitives (28-33 of 32-48 on suzanne seed 1) Chamfer is 5-18 % worse on
  suzanne and 25 % worse on teapot 48 (spout shorter, a handle gap: 2
  components). Hausdorff is worse in most clean rows (a missed thin tip: ear
  rim, spout), Haus99 not inspected.
- Not tried / left: a symmetric parameterisation (tied pair parameters in the
  refine), so symmetry would hold exactly; roughness inside the Adam loss;
  genetic / memetic search (item 4 of the brief; the objective and init gave
  the big jump, so it was not started); budgets 12-15 (the recipe starts at
  16, the fit-baseline budgets 4 / 6 / 12 are untouched).

**Checks.** `tests/fit-clean.test.ts` (k-means, init ellipsoids recovered
within a voxel, mirror pairs / on-plane singles and an exactly symmetric init
tree, `init: 'ellipsoids'` fit, roughness of sphere vs box vs lumpy union,
roughnessWeight 0 bit-identical, minPrimitiveSize, mirrorPairsOnly, the
quality measures on sphere.obj, `resolveCleanDefaults` ranges and explicit
values). `npm test` and `npm run typecheck` pass; `scripts/fit-baseline.ts`
prints the same fingerprint as HEAD (checked in a worktree of HEAD on the same
host). Unverified: the browser app (no Chrome by rule); the app fits at
<= 32^3, where minPrimitiveSize 2 voxels is 1.5x larger in world units than
in these 48^3 runs.

## 2026-11-29: hybrid importance sampling of the surface shells (status)

Question (user): the shells are area-uniform, so small high-curvature
features (suzanne eyes / snout / brow / ear rims, teapot spout / handle, bunny
ears) get few samples; sample also where the normal changes fast and where the
current fit is wrong, with 1 / density weights so the loss stays unbiased.
**Answer: implemented (opt-in), it moves samples as intended, but unbiased
importance sampling does not change the look; no default changed.** The one
clear win is a *biased* variant on the teapot (Hausdorff 1.46 -> 1.09 at 24,
spout and handle captured), which is not consistent across meshes.

**What was added** (`src/fit/surface-samples.ts`, all off by default):
- density per unit area on triangle t: `m_t = areaWeight + curvatureWeight *
  min(kappa_t / mean kappa, featureClamp) + residualWeight * min(r_t / mean r,
  featureClamp)` (means area-weighted, clamp `FEATURE_CLAMP` 6, area term
  floored so m_t > 0). Shell points are drawn along cumulative A_t m_t (same
  jittered stratification) and carry M / m_t in place of the total area A, so
  the shell estimator stays exactly unbiased (`triangleDensity`). With the
  defaults (1 / 0 / 0) the code path and the samples are bit-identical.
- curvature `triangleCurvature(mesh, cell)`: each interior edge adds
  |e| |theta_e| / 2 (dihedral angle, vertices welded by position) at its
  midpoint; per triangle = sum over the 3x3x3 hash cells around its centroid /
  triangle area there (cell = `FEATURE_CELL` 0.5 shell length scales, ~0.8
  voxel at 48^3). ~(|k1| + |k2|) / 2 on smooth meshes (sphere 1/R within
  20 %), saddles count, creases are spread over their cell neighbourhood. The
  Hessian of the exact SDF was the alternative; at one probe per triangle it
  is 19 BVH queries x 69k triangles on the bunny, so the O(T) dihedral version
  won on cost.
- residual `triangleResidual(mesh, set, model, cell)`: weighted mean
  |model - ref| of the shell samples in the same cell neighbourhood.
- `importanceBias` (0 default = unbiased; 1 = weights as area-uniform, i.e.
  the dense regions also weigh more in the loss: a deliberate bias, the
  control for "is it the sample count or the weighting").
- `SampleOptions` (`fitMesh` `sampling`) forwards `areaWeight`,
  `curvatureWeight`, `residualWeight`, `featureClamp`, `importanceBias` and
  `residualEvery` (default 8). With `residualWeight > 0` the fit (greedy.ts
  `redraw`) redraws the full and search sets from the current tree's residual
  after the start tree (init or search; the start is then refined on the new
  set) and, with one extension mode, every `residualEvery` added primitives
  (local mode: the current loss and the best-seen state are re-scored on the
  new set; global mode: one refine). Proposals are rebuilt on the new set;
  restarts start from the initial set and are compared on it. The roughness
  probe is drawn from an area-uniform set when importance sampling is on
  (otherwise it would crowd onto curved features and change the prior).
  Progress: a `stage: 'resample'` event.
- `scripts/sampling-regions.ts` (sample share per feature region, density
  renders), `scripts/fit-smooth-look.ts` variants c1 / c2 / cr1 / r1 / c1b /
  cr1b.

**Did the sampling change?** Share of the kept shell samples whose triangle is
in a region, and in brackets that share / the region's area share
(`scripts/sampling-regions.ts --curv 1 --fit build/sampling/<mesh>-b24/a-s1.json`,
seed 1, 48^3 bounds; residual from the default budget-24 fit; renders
`build/sampling/density-{suzanne,teapot,bunny}.png`, rows area / curvature /
curvature + residual / residual, blue 1/4x .. red 4x):

| mesh | region | area only | curvature 1 | curvature 1 + residual 1 | residual 1 |
|---|---|---|---|---|---|
| suzanne | ear rims | 6.1 % (0.90x) | 9.2 % (1.38x) | 9.4 % (1.41x) | 6.8 % (1.01x) |
| suzanne | eyes | 2.7 % (0.49x) | 4.2 % (0.75x) | 4.3 % (0.77x) | 3.9 % (0.69x) |
| suzanne | brow | 1.7 % (0.56x) | 2.1 % (0.69x) | 2.5 % (0.83x) | 2.5 % (0.83x) |
| suzanne | snout | 14.8 % (0.88x) | 17.2 % (1.02x) | 16.6 % (0.98x) | 15.2 % (0.90x) |
| teapot | spout | 3.9 % (0.72x) | 6.6 % (1.22x) | 7.6 % (1.41x) | 6.5 % (1.21x) |
| teapot | handle | 2.6 % (0.62x) | 5.5 % (1.30x) | 5.6 % (1.32x) | 4.9 % (1.15x) |
| teapot | lid knob | 1.1 % (0.66x) | 2.3 % (1.33x) | 2.4 % (1.43x) | 2.0 % (1.20x) |
| bunny | ears | 7.2 % (0.92x) | 7.9 % (1.00x) | 10.0 % (1.28x) | 10.3 % (1.31x) |

Two findings here: (1) even area-uniform draws leave the features
*under*-sampled after the own-prism test (suzanne eyes 0.49x, teapot spout /
handle 0.6-0.7x: points on thin or embedded parts are owned by another
triangle and dropped); curvature sampling brings them to ~0.75-1.4x. (2) On
the scanned bunny the dihedral curvature is high everywhere (scan noise;
kappa p90 / median 1.5), so curvature sampling barely moves the ears; the
residual does (1.3x). Suzanne's low-poly faceting has the same effect in a
milder form (curvature range p90 / median 1.65): the curvature term mostly
picks out the ears, nose, eyes and brow edges (see the render).

**Fits** (`scripts/fit-smooth-look.ts --variants a,c1,cr1,c1b,cr1b --seeds
1,2,3 --ref`, current defaults otherwise: clean recipe at 16 / 24, smooth look
+ prune at 64; GPU under Node + Dawn on the laptop's Metal, hybrid samples,
48^3 field, dense metric at 128^3; Chamfer / Hausdorff / P / R / roughness /
asymmetry in vox32, normals in degrees; mean of 3 seeds, Chamfer ± sd; a =
area only, c1 = curvatureWeight 1, cr1 = curvature 1 + residual 1, *b =
importanceBias 1. Times are noisy: another project's renders kept the laptop
at load 16-28 throughout):

| mesh | budget | variant | prims | time s | Chamfer | Haus | P | R | normal | p90 | rough | comps | asym |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| suzanne | 16 | a (n=3) | 16.0 | 2.4 | 0.182±0.005 | 1.60 | 0.165 | 0.200 | 24.9 | 50.4 | 0.107 | 1.0 | 0.074 |
| suzanne | 16 | c1 (n=3) | 15.7 | 3.1 | 0.180±0.004 | 1.43 | 0.170 | 0.190 | 25.5 | 51.7 | 0.112 | 1.0 | 0.083 |
| suzanne | 16 | cr1 (n=3) | 16.0 | 1.6 | 0.182±0.001 | 1.45 | 0.168 | 0.196 | 25.2 | 51.6 | 0.112 | 1.0 | 0.059 |
| suzanne | 16 | c1b (n=3) | 16.0 | 1.8 | 0.178±0.005 | 1.41 | 0.165 | 0.191 | 25.0 | 50.2 | 0.118 | 1.0 | 0.071 |
| suzanne | 16 | cr1b (n=3) | 16.0 | 1.8 | 0.179±0.004 | 1.55 | 0.165 | 0.193 | 24.7 | 49.8 | 0.103 | 1.0 | 0.069 |
| suzanne | 24 | a (n=3) | 24.0 | 3.5 | 0.167±0.002 | 1.60 | 0.152 | 0.182 | 24.2 | 49.2 | 0.114 | 1.0 | 0.069 |
| suzanne | 24 | c1 (n=3) | 22.0 | 2.4 | 0.173±0.005 | 1.70 | 0.155 | 0.190 | 24.5 | 50.0 | 0.107 | 1.0 | 0.078 |
| suzanne | 24 | cr1 (n=3) | 23.7 | 3.4 | 0.168±0.004 | 1.59 | 0.154 | 0.184 | 24.2 | 49.1 | 0.109 | 1.0 | 0.096 |
| suzanne | 24 | c1b (n=3) | 23.3 | 3.8 | 0.166±0.000 | 1.63 | 0.152 | 0.180 | 24.1 | 48.6 | 0.111 | 1.0 | 0.081 |
| suzanne | 24 | cr1b (n=3) | 23.0 | 4.0 | 0.165±0.003 | 1.53 | 0.152 | 0.179 | 24.1 | 47.8 | 0.113 | 1.0 | 0.096 |
| suzanne | 64 | a (n=3) | 64.0 | 10.9 | 0.124±0.002 | 1.09 | 0.118 | 0.129 | 22.4 | 48.3 | 0.224 | 1.0 | 0.087 |
| suzanne | 64 | c1 (n=3) | 62.3 | 9.8 | 0.121±0.001 | 1.05 | 0.114 | 0.129 | 21.9 | 47.5 | 0.212 | 1.0 | 0.084 |
| suzanne | 64 | cr1 (n=3) | 64.0 | 11.8 | 0.118±0.003 | 0.99 | 0.112 | 0.123 | 21.9 | 46.6 | 0.218 | 1.0 | 0.082 |
| suzanne | 64 | c1b (n=3) | 64.0 | 11.1 | 0.124±0.004 | 1.09 | 0.119 | 0.128 | 22.3 | 47.3 | 0.212 | 1.0 | 0.081 |
| suzanne | 64 | cr1b (n=3) | 64.0 | 12.1 | 0.120±0.004 | 0.88 | 0.115 | 0.123 | 22.3 | 46.7 | 0.216 | 1.0 | 0.087 |
| teapot | 16 | a (n=3) | 15.3 | 2.0 | 0.113±0.001 | 1.74 | 0.101 | 0.125 | 14.8 | 35.2 | 0.066 | 1.7 | 0.056 |
| teapot | 16 | c1 (n=3) | 15.7 | 1.6 | 0.117±0.003 | 1.37 | 0.103 | 0.131 | 14.9 | 33.9 | 0.058 | 1.7 | 0.062 |
| teapot | 16 | cr1 (n=3) | 16.0 | 2.3 | 0.114±0.002 | 1.41 | 0.100 | 0.129 | 14.8 | 33.8 | 0.058 | 1.3 | 0.057 |
| teapot | 16 | c1b (n=3) | 15.7 | 2.0 | 0.109±0.007 | 0.98 | 0.100 | 0.118 | 14.2 | 31.5 | 0.057 | 2.3 | 0.062 |
| teapot | 16 | cr1b (n=3) | 16.0 | 2.2 | 0.108±0.002 | 0.99 | 0.100 | 0.116 | 14.2 | 31.1 | 0.052 | 1.7 | 0.057 |
| teapot | 24 | a (n=3) | 22.7 | 3.7 | 0.099±0.003 | 1.46 | 0.086 | 0.112 | 14.3 | 35.0 | 0.070 | 2.0 | 0.039 |
| teapot | 24 | c1 (n=3) | 22.0 | 3.9 | 0.096±0.002 | 1.02 | 0.087 | 0.106 | 14.2 | 33.4 | 0.067 | 2.3 | 0.050 |
| teapot | 24 | cr1 (n=3) | 23.3 | 3.2 | 0.097±0.003 | 1.25 | 0.085 | 0.108 | 14.0 | 32.4 | 0.060 | 2.0 | 0.036 |
| teapot | 24 | c1b (n=3) | 21.7 | 3.4 | 0.097±0.002 | 0.97 | 0.089 | 0.104 | 14.0 | 31.4 | 0.061 | 1.7 | 0.054 |
| teapot | 24 | cr1b (n=3) | 23.7 | 4.1 | 0.098±0.002 | 1.09 | 0.090 | 0.107 | 13.9 | 30.7 | 0.059 | 2.3 | 0.043 |
| teapot | 64 | a (n=3) | 47.0 | 7.4 | 0.091±0.014 | 1.01 | 0.087 | 0.096 | 13.7 | 33.3 | 0.119 | 1.3 | 0.043 |
| teapot | 64 | c1 (n=3) | 36.7 | 7.0 | 0.100±0.009 | 0.94 | 0.097 | 0.104 | 14.2 | 34.2 | 0.121 | 1.3 | 0.058 |
| teapot | 64 | cr1 (n=3) | 54.0 | 10.3 | 0.091±0.012 | 1.01 | 0.088 | 0.095 | 13.8 | 32.9 | 0.116 | 1.7 | 0.044 |
| teapot | 64 | c1b (n=3) | 37.0 | 7.3 | 0.094±0.012 | 0.94 | 0.091 | 0.097 | 13.7 | 31.6 | 0.115 | 2.0 | 0.048 |
| teapot | 64 | cr1b (n=3) | 52.0 | 10.9 | 0.083±0.007 | 0.92 | 0.079 | 0.086 | 13.4 | 32.5 | 0.123 | 1.0 | 0.052 |
| bunny | 16 | a (n=3) | 16.0 | 2.4 | 0.197±0.003 | 1.73 | 0.198 | 0.197 | 19.1 | 40.1 | 0.073 | 1.3 | 0.000 |
| bunny | 16 | c1 (n=3) | 16.0 | 3.0 | 0.190±0.004 | 1.80 | 0.190 | 0.190 | 18.8 | 40.4 | 0.076 | 1.3 | 0.000 |
| bunny | 16 | cr1 (n=3) | 16.0 | 4.3 | 0.184±0.007 | 1.71 | 0.182 | 0.185 | 18.2 | 37.9 | 0.079 | 1.3 | 0.000 |
| bunny | 16 | c1b (n=3) | 16.0 | 3.3 | 0.194±0.001 | 1.80 | 0.196 | 0.192 | 18.8 | 39.6 | 0.079 | 1.3 | 0.000 |
| bunny | 16 | cr1b (n=3) | 16.0 | 4.2 | 0.192±0.004 | 1.72 | 0.195 | 0.189 | 18.4 | 37.2 | 0.077 | 1.0 | 0.000 |
| bunny | 24 | a (n=3) | 24.0 | 4.1 | 0.159±0.004 | 1.65 | 0.159 | 0.159 | 16.8 | 34.9 | 0.092 | 1.3 | 0.000 |
| bunny | 24 | c1 (n=3) | 24.0 | 4.2 | 0.164±0.009 | 1.70 | 0.166 | 0.161 | 17.1 | 35.3 | 0.092 | 1.3 | 0.000 |
| bunny | 24 | cr1 (n=3) | 24.0 | 5.6 | 0.157±0.009 | 1.66 | 0.157 | 0.157 | 16.7 | 34.4 | 0.093 | 1.0 | 0.000 |
| bunny | 24 | c1b (n=3) | 24.0 | 5.0 | 0.162±0.007 | 1.68 | 0.165 | 0.159 | 17.1 | 35.4 | 0.098 | 1.0 | 0.000 |
| bunny | 24 | cr1b (n=3) | 24.0 | 6.2 | 0.154±0.003 | 1.70 | 0.155 | 0.154 | 16.3 | 33.7 | 0.108 | 1.0 | 0.000 |
| bunny | 64 | a (n=3) | 61.7 | 14.2 | 0.117±0.002 | 1.65 | 0.122 | 0.112 | 14.7 | 29.7 | 0.184 | 1.0 | 0.000 |
| bunny | 64 | c1 (n=3) | 64.0 | 14.0 | 0.117±0.003 | 1.73 | 0.122 | 0.111 | 15.0 | 30.3 | 0.195 | 1.0 | 0.000 |
| bunny | 64 | cr1 (n=3) | 64.0 | 22.6 | 0.109±0.002 | 1.63 | 0.113 | 0.105 | 14.6 | 29.5 | 0.193 | 1.0 | 0.000 |
| bunny | 64 | c1b (n=3) | 63.7 | 16.5 | 0.118±0.002 | 1.62 | 0.123 | 0.112 | 15.1 | 30.6 | 0.195 | 1.0 | 0.000 |
| bunny | 64 | cr1b (n=3) | 64.0 | 25.3 | 0.109±0.004 | 1.63 | 0.114 | 0.104 | 14.4 | 28.8 | 0.191 | 1.0 | 0.000 |

Sheets (seed 1; rows mesh, a, c1, cr1, c1b, cr1b; front and 40 degrees):
`build/sampling/<mesh>-b<budget>/sheet-all.png`, all seeds as
`<variant>-s<seed>-sheet.png` there.

**Reading.**
- Unbiased (c1, cr1): within the seed noise at 16-24 on every mesh
  (Chamfer ±0.005, same roughness and components). cr1 is better at budget 64
  on suzanne (Chamfer 0.118 vs 0.124, Hausdorff 0.99 vs 1.09, normal p90 46.6
  vs 48.3) and bunny (0.109 vs 0.117, every seed), equal on teapot; it costs
  1.1x (suzanne) to 1.6x (bunny) time for the redraws. c1 alone is neutral or
  slightly worse (teapot 64 stops at 37 vs 47 primitives, Chamfer +10 %).
  This is what unbiasedness predicts: the expected loss is unchanged, so only
  the proposals (which see more points at features) and the estimator
  variance change.
- Looks: no variant fixes suzanne's soft eyes and snout or the lumpy neck at
  16-24; the eyes stay one ellipsoid each and the chin / neck shape changes
  from run to run in every variant (path noise, not the sampling). At 64 all
  variants have the same cylinders / plates on the brow and ears.
- Biased (c1b, cr1b): the teapot is the one clear win: Hausdorff 1.74 ->
  0.98-0.99 at 16 and 1.46 -> 0.97-1.09 at 24, normal p90 -4 deg, roughness
  lower; the stills show a long thin spout with its tip and (cr1b at 24) a
  closed handle loop, where the default has a stubby spout and an open
  crescent handle (seed 1). But cr1b is the worst variant on bunny roughness
  at 24 (0.108 vs 0.092), gives teapot 16 / 64 extra components on some seeds
  (c1b 2.3 at 16), and is equal elsewhere. Not a uniform improvement.
- Ear rims (suzanne) and bunny ears: the rims are not thinner in any variant;
  bunny ears come out as flatter paddles under c1 / c1b on seed 1 (better
  look), but not on the metrics.

**Decision: no default change.** Nothing wins on look across the three
meshes; cr1's Chamfer gain only shows at budget 64 and costs up to 1.6x.
`scripts/fit-baseline.ts` (grid sampling) prints the same fingerprint before
and after; the hybrid defaults are bit-identical by construction (density
null -> old code path; `tests/surface-importance.test.ts`). Candidates for a
later default: `sampling: { curvatureWeight: 1, residualWeight: 1 }` for
budgets > 24, and the biased `importanceBias: 1` for thin-feature meshes like
the teapot (needs a guard against extra components).
Tests: `tests/surface-importance.test.ts` (defaults bit-identical; weighted
sums of the curvature- / residual-weighted shells match the area-only
estimator within 2 % on the torus; hybrid totals match; curvature ~1/R and
near-uniform density on the sphere; samples per area at the edges of a
subdivided box > 3x the area-only ratio; residual feature and density follow
a shifted sphere's error; importanceBias 1 keeps the per-point weight; a fit
with curvature + residual redraws runs and emits `resample`). `npm test` and
`npm run typecheck` pass. Unverified: the browser app (no UI control added).

## 2026-11-29: tied mirror pairs in the refines (status)

User complaint: small features (eye sockets, brow pieces) come out
one-sided because only the extension's pair fits were tied; every refine
after that moved the two halves independently on the (slightly asymmetric)
samples. **Result: `FitOptions.tieMirror` ties mirrored links exactly in
every all-parameter and local refine (CPU and GPU); it is now on in the clean
recipe (all links from 24 primitives, pairs only at 16-23).** Fits are
exactly symmetric per link and Chamfer is equal or better at 16-48.

**How** (`src/fit/mirror-ties.ts`): the mirror plane maps the parameter
vector to another one by an affine involution M x = S x + o (pair blocks
swapped; translation t_a -> 2c - t_a; quaternion q -> s e_a q e_k, a signed
permutation, with k any local axis the primitive is symmetric under; sizes
and the pair's blend widths copied; on-plane links map to themselves). S is
symmetric, so P = (I + M) / 2 is the orthogonal projection onto the
symmetric parameters. The start, every gradient (g -> (g + S g) / 2) and
every Adam step are projected; per-coordinate Adam then is exactly Adam on
the shared parameters (tied coordinates have equal |g|, so equal moments).
Pairs are detected from the current values (same op and structure,
translation within 1.5 voxels of the reflection, size log-ratio < 0.4,
|<q', q>| >= 0.95), so the projection of the start snaps nearly mirrored
pairs. Local refines (scale mode, prune) add each neighbour's partner to the
free set and its region to the sample subset; masks are expanded to
partners. GPU: info-word bits 9-31 hold the tie (flag, sign, partner) and
PState word 7 the offset; `fit-adam.wgsl` and `fit-adam-large.wgsl` project
the gradient and the step (the large kernel now runs in phases with storage
barriers). Note: a smooth chain is only nearly symmetric off the surface even
with exactly mirrored links (the polynomial blends are not associative).

**Comparison** (suzanne, `scripts/fit-smooth-look.ts --variants t0,t1[,t2]
--seeds 1,2,3 --ref`, clean recipe otherwise, GPU under Node + Dawn, 48^3,
hybrid samples; vox32; mean of 3 seeds; t0 = untied (before), t1 = all
links tied, t2 = pairs only; sheets `build/ties/suzanne-b<budget>[p]/`):

| budget | variant | prims | time s | Chamfer | Haus | P | R | normal p90 | rough | comps | asym |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 16 | t0 | 16.0 | 2.7 | 0.182±0.005 | 1.60 | 0.165 | 0.200 | 50.4 | 0.107 | 1.0 | 0.074 |
| 16 | t1 | 16.0 | 1.8 | 0.185±0.004 | 1.55 | 0.167 | 0.205 | 53.2 | 0.120 | 2.3 | 0.009 |
| 16 | t2 | 15.7 | 1.9 | 0.179±0.003 | 1.64 | 0.162 | 0.196 | 49.6 | 0.112 | 1.0 | 0.042 |
| 24 | t0 | 24.0 | 5.4 | 0.167±0.002 | 1.60 | 0.152 | 0.182 | 49.2 | 0.114 | 1.0 | 0.069 |
| 24 | t1 | 22.3 | 3.0 | 0.161±0.008 | 1.47 | 0.146 | 0.175 | 48.6 | 0.116 | 1.0 | 0.000 |
| 24 | t2 | 23.7 | 2.6 | 0.166±0.005 | 1.55 | 0.151 | 0.181 | 49.8 | 0.115 | 1.0 | 0.020 |
| 48 | t0 | 37.3 | 9.8 | 0.151±0.010 | 1.41 | 0.140 | 0.162 | 48.5 | 0.141 | 1.0 | 0.088 |
| 48 | t1 | 34.0 | 7.0 | 0.141±0.007 | 1.09 | 0.129 | 0.152 | 47.0 | 0.132 | 1.0 | 0.000 |
| 48 | t2 | 37.7 | 6.5 | 0.143±0.005 | 1.07 | 0.134 | 0.153 | 47.4 | 0.140 | 1.0 | 0.022 |

**Reading.**
- 24 and 48: full ties win on every measure that matters: Chamfer -4 / -7 %,
  Hausdorff -8 / -23 %, roughness equal / lower, asymmetry 0, and ~1.4-1.8x
  faster (fewer, more decisive accepts). The stills are visibly symmetric
  (both brows, both cheeks, ears equal); at 48 the brow becomes two
  symmetric horn-like capsules instead of one-sided blobs.
- 16: full ties lost an ear on seed 1 (each ear split into two floating
  ellipsoids: 5 components). Untied, the init's on-plane ellipsoids drift
  sideways (one moved 0.43 off the plane) and patch features; tied to the
  plane they cannot, and the fit compensated badly. Pairs only (t2) avoids
  it and is the best variant at 16 (Chamfer -2 %, 1 component).
- The asymmetry measure is 0 with full ties and 0.02-0.04 with pairs only
  (vs 0.07-0.09 untied).

**Decision.** Clean recipe default: `tieMirror: true` for 24..48,
`'pairs'` for 16..23 (`CLEAN_TIE_ALL_BUDGET`). Not on for budgets > 48
(large-budget path, not measured here) or < 16 (fit-baseline fingerprint
unchanged by construction: ties are only built when the option is set).
Checks: `tests/fit-mirror-ties.test.ts` (quaternion map involutive and equal
to mirrorNode; pair / on-plane detection, projection exact and idempotent;
refine keeps pairs mirrored on asymmetric samples while the untied refine
drifts; the projected gradient equals central differences along tied
directions; mask expansion; a tied fit is exactly symmetric per link; the
defaults), `tests/gpu/mirror-ties.gpu.test.ts` (Dawn: tied Adam matches the
CPU step for step in the small kernel, and keeps ties in the large kernel
with 60 pairs / > 1024 parameters); `npm test`, `npm run test:gpu`,
`npm run typecheck` pass. Unverified: the browser app.

## 2026-11-29: round cone and rounded cylinder kinds (status)

Question: do sharper primitive kinds help the soft eyes / snout / ear rims?
**Answer: implemented end to end (opt-in), but in the clean recipe the fitter
hardly uses them (0-2 of 24 primitives) and the quality suite shows no clear
win without extra primitives; they stay opt-in.**

**What was added** (free opcodes 0x09 / 0x0a, `LAST_LEAF_OP` 0x0a):
- `ROUND_CONE` r1, r2, halfHeight (tapered capsule on Y: spheres r1 at
  y = -hh and r2 at +hh and their hull; iq's sdRoundCone, centred). Exact;
  when one sphere contains the other (|r1 - r2| >= 2 hh) it is that sphere
  (min of both), which keeps it continuous. Bounding radius hh + max(r1, r2).
- `ROUND_CYLINDER` r, halfHeight, rr (cylinder(p, r, hh) - rr: a rounded
  disc / puck / lens-like plate). Exact; radius hypot(r, hh) + rr.
- Both exact, so normal culling everywhere (chain links, fit-eval
  `linkBound`, codegen plan, render cull grid). Wired through tree builders,
  encoder, `evaluateTree` / `evaluateRPN` / `evaluateLeafOp`, params
  (all log), `BatchEvaluator` forward + analytic adjoints incl. point
  gradients (`roundConeGrad`), GPU `fit-eval.wgsl` (forward / backward /
  bounds), `sdf-eval.wgsl`, `raymarch.wgsl`, `raymarch-grid.wgsl`, the test
  `interp-ref.wgsl`, codegen WGSL / GLSL (helpers only when present),
  describe / tree view / fly-in physics / anneal moves, mirror ties (the cone
  is tied only with x / z local flips: it is not symmetric along its axis).
- Seeding (`kinds.ts`): every cylinder proposal also yields a roundCone (a
  capsule of the same length tapered to 0.6 r at +Y; the refine picks the
  taper and direction) and a roundCylinder (same outer size, edges rounded by
  0.25 min(r, hh)).

**Checks.** `tests/sharp-kinds.test.ts`: round cone vs swept spheres
(outside within 2e-5, inside at least as deep), capsule and degenerate cases;
round cylinder = cylinder - rr; RPN == tree; decode; analytic gradient ==
central differences (also at 40 random poses incl. scale); ChainEvaluator
bit-identical on 60-link chains with the new kinds; link spheres are lower
bounds; codegen plan (culled) and generated WGSL / GLSL (Node interpreter)
== `evaluateRPN`; cull grid exact; proposal variants; mirror ties for cones;
a tapered target fitted with a round cone at < half the capsule loss.
**Dawn parity** (`npm run test:gpu`, all 131 pass): fit-eval forward +
gradient (`round_cone`, `round_cone_degenerate`, `round_cylinder`,
`sharp_mixed`), chain mode with the new kinds (hard 64, smooth 96),
sdf-eval / raymarch probe (`sharp_kinds`), codegen vs interpreter (random
trees and chains with the new kinds, inline + buffer).

**Comparison** (`scripts/fit-smooth-look.ts --variants a,k1,k2,k3 --seeds
1,2 --ref`, defaults = clean recipe with mirror ties; k1 + roundCone, k2 +
roundCylinder, k3 both; GPU under Node + Dawn, 48^3; vox32; sheets
`build/kinds/<mesh>-b<budget>/`):

| mesh | budget | variant | prims | time s | Chamfer | Haus | P | R | normal p90 | rough | comps |
|---|---|---|---|---|---|---|---|---|---|---|---|
| suzanne | 24 | a | 24.0 | 3.5 | 0.155±0.001 | 1.36 | 0.142 | 0.168 | 48.2 | 0.123 | 1.0 |
| suzanne | 24 | k1 | 24.0 | 2.7 | 0.155±0.001 | 1.35 | 0.142 | 0.168 | 48.3 | 0.121 | 1.0 |
| suzanne | 24 | k2 | 24.0 | 2.8 | 0.154±0.002 | 1.34 | 0.142 | 0.167 | 47.9 | 0.122 | 1.0 |
| suzanne | 24 | k3 | 24.0 | 2.8 | 0.158±0.004 | 1.33 | 0.144 | 0.171 | 48.1 | 0.126 | 1.0 |
| bunny | 24 | a | 24.0 | 3.9 | 0.157±0.004 | 1.66 | 0.157 | 0.157 | 35.1 | 0.094 | 1.5 |
| bunny | 24 | k1 | 24.0 | 4.2 | 0.159±0.006 | 1.67 | 0.160 | 0.158 | 36.0 | 0.093 | 1.5 |
| bunny | 24 | k2 | 24.0 | 3.8 | 0.161±0.003 | 1.68 | 0.162 | 0.160 | 36.5 | 0.093 | 1.0 |
| bunny | 24 | k3 | 23.0 | 3.8 | 0.162±0.003 | 1.68 | 0.163 | 0.161 | 35.7 | 0.093 | 1.5 |
| teapot | 24 | a | 22.0 | 3.4 | 0.096±0.000 | 1.31 | 0.087 | 0.106 | 33.9 | 0.066 | 2.0 |
| teapot | 24 | k1 | 22.0 | 3.4 | 0.093±0.004 | 1.22 | 0.084 | 0.102 | 31.6 | 0.066 | 2.0 |
| teapot | 24 | k2 | 23.0 | 3.2 | 0.095±0.002 | 1.79 | 0.084 | 0.105 | 35.0 | 0.076 | 2.0 |
| teapot | 24 | k3 | 23.0 | 3.3 | 0.095±0.002 | 1.79 | 0.084 | 0.105 | 35.0 | 0.076 | 2.0 |
| suzanne | 48 | a | 27.0 | 4.2 | 0.146±0.002 | 1.12 | 0.135 | 0.157 | 47.6 | 0.128 | 1.0 |
| suzanne | 48 | k1 | 28.5 | 5.0 | 0.144±0.001 | 1.14 | 0.134 | 0.155 | 47.1 | 0.131 | 1.0 |
| suzanne | 48 | k2 | 37.5 | 11.2 | 0.141±0.005 | 1.08 | 0.130 | 0.151 | 46.5 | 0.132 | 1.0 |
| suzanne | 48 | k3 | 41.5 | 7.8 | 0.134±0.001 | 1.04 | 0.125 | 0.143 | 46.0 | 0.148 | 1.0 |

**Reading.** The ellipsoid init places most of the shape; the new kinds can
only enter through the extension, where they won 0-2 slots at 24 (bunny
uses a disc or two, teapot seed 2 four discs). At 24 every difference is
within the seed noise except teapot k1 (Chamfer -3 %, Hausdorff -7 %, normal
p90 -2.3 deg) and teapot k2 / k3 (Hausdorff +37 %, rougher). At 48 the
discs let the extension continue (37-42 instead of 27 primitives), so
Chamfer drops (-3 to -8 %) but roughness rises (0.128 -> 0.148 for k3): the
stills show eye sockets and an ear-cup hollow cut with discs, i.e. more
detail and more pieces, not cleaner shapes. **Decision: opt-in**
(`primitives: [...CLEAN_KINDS, 'roundCone']` is the safe addition; discs are
for budgets where more pieces are wanted). To make them matter for eyes /
snout the init would have to propose them (e.g. fit a cone / disc to a
k-means cluster when its covariance says so); not tried.
Unverified: the browser app (tree-view icons for the new kinds, the raymarch
view in a browser, exported pages with the new kinds; the Shadertoy GLSL is
only checked by the Node interpreter).

## 2026-11-29: hybrid sampling as a large-budget default? (status)

Question: turn on `sampling: { curvatureWeight: 1, residualWeight: 1 }`
(unbiased, "cr1") for budgets above 24, re-measured with mirror ties and the
new kinds in the code. **Answer: no; it stays opt-in** (pinned by
`tests/surface-importance.test.ts` "importance sampling defaults").

`scripts/fit-smooth-look.ts --variants a,cr1 --seeds 1,2,3 --ref`, current
defaults (32: clean recipe with full mirror ties; 64: large-budget smooth
look, no ties), GPU under Node + Dawn, 48^3, vox32, mean of 3 seeds; sheets
`build/samp/<mesh>-b<budget>/`:

| mesh | budget | variant | prims | time s | Chamfer | Haus | P | R | normal p90 | rough | comps |
|---|---|---|---|---|---|---|---|---|---|---|---|
| suzanne | 32 | a | 29.3 | 6.1 | 0.151±0.008 | 1.41 | 0.139 | 0.164 | 47.4 | 0.127 | 1.0 |
| suzanne | 32 | cr1 | 31.0 | 4.2 | 0.144±0.007 | 1.21 | 0.134 | 0.153 | 49.7 | 0.141 | 1.0 |
| bunny | 32 | a | 29.3 | 6.2 | 0.147±0.003 | 1.63 | 0.148 | 0.147 | 32.3 | 0.105 | 1.3 |
| bunny | 32 | cr1 | 32.0 | 8.7 | 0.136±0.007 | 1.66 | 0.136 | 0.135 | 31.3 | 0.118 | 1.0 |
| teapot | 32 | a | 30.3 | 4.7 | 0.092±0.002 | 1.26 | 0.082 | 0.102 | 32.6 | 0.071 | 1.7 |
| teapot | 32 | cr1 | 29.7 | 4.5 | 0.089±0.006 | 1.19 | 0.081 | 0.099 | 32.1 | 0.070 | 1.7 |
| suzanne | 64 | a | 64.0 | 9.6 | 0.124±0.002 | 1.09 | 0.118 | 0.129 | 48.3 | 0.224 | 1.0 |
| suzanne | 64 | cr1 | 64.0 | 10.3 | 0.118±0.003 | 0.99 | 0.112 | 0.123 | 46.6 | 0.218 | 1.0 |
| bunny | 64 | a | 61.7 | 13.1 | 0.117±0.002 | 1.65 | 0.122 | 0.112 | 29.7 | 0.184 | 1.0 |
| bunny | 64 | cr1 | 64.0 | 23.6 | 0.109±0.002 | 1.63 | 0.113 | 0.105 | 29.5 | 0.193 | 1.0 |
| teapot | 64 | a | 47.0 | 6.9 | 0.091±0.014 | 1.01 | 0.087 | 0.096 | 33.3 | 0.119 | 1.3 |
| teapot | 64 | cr1 | 54.0 | 10.9 | 0.091±0.012 | 1.01 | 0.088 | 0.095 | 32.9 | 0.116 | 1.7 |

(The 64 rows reproduce the earlier "hybrid importance sampling" table to the
last digit: neither the ties, which are off above 48, nor the opt-in kinds
touch that path, and the GPU fits are deterministic.)

**Reading.** cr1 lowers Chamfer at 32 (suzanne -5 %, bunny -7 %, teapot
-3 %) and at 64 on suzanne / bunny (-5 / -7 %), but:
- at 32 it is rougher on suzanne and bunny (0.141 vs 0.127, 0.118 vs 0.105,
  +11-12 %; roughness is the measure that tracks the eye) and the suzanne
  still shows bumpy cheeks and a knobbier chin; it also fills more of the
  budget (31-32 vs 29 primitives), so part of the Chamfer gain is extra
  primitives, not better ones;
- at 64 the teapot gains nothing, takes 7 more primitives and has more
  components (1.7 vs 1.3); bunny is rougher (0.193 vs 0.184) and 1.8x
  slower.
This fails the "wins without extra components / pieces" bar. **No default
change.** It remains a good opt-in for Chamfer at budget 64 on organic
meshes.

## 2026-11-29: roughness in the loss, thin-part guards, feature fits (status)

User complaint: at 16-48 primitives suzanne's eyes and snout are soft blobs,
the brow has thin horn-like capsules and a thin bar, and the neck (the jaw
column) is lumpy, even with the ellipsoid init and exact mirror ties. The
user wants fewer, larger, cleaner shapes and no tiny or thin pieces.

**Result:** the clean recipe now turns on a roughness term inside the Adam
loss, as a final CPU polish with two guards: the sizes of thin primitives
and the smooth-cut widths are kept. It lowers roughness on every mesh,
budget and resolution measured (-10 to -30 %) and adds no components. Chamfer
is 0-7 % worse (one cell +11 %). It does not remove the brow horns or make
eyes. A minimum primitive thickness does remove the horns, but it costs
6-10 % Chamfer and detaches the teapot handle at 32^3, so it stays opt-in.

**Where the error is.** `scripts/fit-residual-map.ts` colours the mesh by the
fit's signed distance (vox32). On the default budget-48 suzanne fit every
region is within ~0.2 vox32 on average, and the eyes are only mildly short of
material. So the blobs, horns and neck lumps are not distance errors the loss
sees. They are curvature and normal errors (normal p90 is 47-48 deg). That is
why the loss-driven options (sampling, kinds, the extension) did not change
the look, and why a smoothness term in the loss is the lever.

**What was added.** All are opt-in options; the clean recipe turns on the
first group.
- `RoughnessObjective` (`src/fit/roughness.ts`) computes
  weight x mean over a probe of rho(k_i - mean k of its 8 probe neighbours).
  Here k is the Laplacian of the tree's distance (7 evaluations per probe
  point, step 1 voxel), and rho(x) = sqrt(x^2 + 0.05^2) - 0.05. k is linear in
  the probe values, so the gradient is one vjp. `RefineOptions.roughnessTerm`
  adds it to the CPU objective (`makeObjective`).
- `FitOptions.roughnessPolish` (a weight, times voxel^2) runs after the final
  polish. It is a CPU refine of all parameters: 150 iterations, lr / 2, a
  1024-point probe from area-uniform samples, mirror ties kept. It runs on
  the CPU under the GPU backend too, which adds ~2-3 s at 16-48 primitives.
  - Guards: the result is rejected if the significant inside components on
    the field grid increase (`insideComponents`), or if the p99 near-surface
    error grows by more than 15 % plus 0.1 voxel
    (`nearSurfaceErrorQuantile`).
  - `roughnessPolishKeepThin` (voxels) keeps the size parameters of
    primitives thinner than that. Thickness comes from `primitiveThickness`
    (the ellipsoid's smallest semi-axis, the capsule's radius, ...).
  - `roughnessPolishKeepCuts` keeps the SMOOTH_SUBTRACT widths.
  - `roughnessPolishParams: 'blends'` moves only the smooth-union widths.
- `FitOptions.minPrimitiveThickness` (voxels): the extension drops candidates
  whose `primitiveThickness` is below it, to stop thin bars and horns. The
  existing `minPrimitiveSize` tests the bounding radius, which a long thin
  capsule passes.
- Clean recipe: `roughnessPolish` `CLEAN_ROUGHNESS_POLISH` 0.3,
  `roughnessPolishKeepThin` 3, `roughnessPolishKeepCuts` true.

**Exploration rounds** (seed 1, 48^3, GPU under Node + Dawn, sheets in
`build/feat/`):
- h1-h6 tried the existing knobs: wider blends [3, 6], no subtracts,
  roughnessWeight 1, 12 init clusters, minPrimitiveSize 3. None gave a clean
  fit. Without subtracts, and with 12 clusters, the ears float (3-5
  components). Wider blends grow eye balls but make the face lumpier.
  roughnessWeight 1 changes nothing at 24, because it only gates the
  extension.
- rp1-rp4 tried roughnessPolish 0.3 / 1 / 3 / 10 on all parameters. 0.3 is
  the best weight on suzanne: at 24, roughness goes 0.114 -> 0.081 and Chamfer
  0.156 -> 0.150, and the snout crease and neck lumps smooth out. At 1 and
  above the ears become pointed funnels (wide blends), and at 10 the face
  melts.
- n1-n6 tried sphere / ellipsoid only, adding a torus, and roughnessWeight 1.
  Without capsules the horns go, but the eyes become large blobs and the neck
  forms rings. The fitter never takes a torus.
- m2-m4 tried minPrimitiveThickness 2 / 2.5 / 3 with rp1. None has horns. At
  2.5-3 the eyes come out as round balls, the closest to Suzanne so far. But
  the extension then fills the jaw with stacked spheres: a ring-like neck,
  up to 44 primitives.
- The first 81-fit sweep exposed a failure: **rp1 detached the teapot handle**
  (components 1.7 -> 2.3 at budget 48). A per-link comparison showed the
  handle ellipsoid thinned by 13 % and the smooth cuts widened.
  - The grid component guard alone is too coarse. The default fit's handle is
    already split on the 48^3 and 96^3 grids; it is attached only at 128^3.
  - Moving only the blend widths (bp*) is safe but barely smooths suzanne.
  - Keeping thin sizes alone (kt3) still detached the handle. Keeping thin
    sizes **and** cut widths (kc3) kept it.

**Comparison.** The runs used `build/feat/sweep.sh`, which calls
`scripts/fit-smooth-look.ts --variants ... --seeds 1,2,3 --ref` for suzanne,
bunny and teapot at budgets 16 / 24 / 48 (GPU under Node + Dawn). Units are
vox32; each row is the mean of 3 seeds; sil is the silhouette XOR error.
Variants:
- a: the defaults before this change
- rp1: roughnessPolish 0.3 on all parameters
- kc3: rp1 + keepThin 3 + keepCuts (**the new default**)
- kc3m2: kc3 + minPrimitiveThickness 2

48^3 field:

| mesh | budget | variant | prims | time s | Chamfer | Haus | normal p90 | rough | comps | sil |
|---|---|---|---|---|---|---|---|---|---|---|
| suzanne | 16 | a | 15.7 | 1.9 | 0.179±0.004 | 1.64 | 49.6 | 0.112 | 1.0 | 0.072 |
| suzanne | 16 | rp1 | 15.7 | 3.5 | 0.178±0.003 | 1.62 | 51.0 | 0.074 | 1.0 | 0.089 |
| suzanne | 16 | kc3 | 15.7 | 3.5 | 0.180±0.003 | 1.62 | 49.8 | 0.095 | 1.0 | 0.073 |
| suzanne | 16 | kc3m2 | 16.0 | 3.0 | 0.186±0.003 | 1.49 | 50.0 | 0.089 | 1.0 | 0.081 |
| suzanne | 24 | a | 22.3 | 3.5 | 0.161±0.010 | 1.47 | 48.6 | 0.116 | 1.0 | 0.072 |
| suzanne | 24 | rp1 | 22.3 | 6.0 | 0.160±0.013 | 1.25 | 49.8 | 0.078 | 1.0 | 0.087 |
| suzanne | 24 | kc3 | 22.3 | 5.5 | 0.162±0.011 | 1.38 | 48.4 | 0.096 | 1.0 | 0.073 |
| suzanne | 24 | kc3m2 | 21.3 | 5.2 | 0.171±0.004 | 1.51 | 50.3 | 0.093 | 1.0 | 0.075 |
| suzanne | 48 | a | 34.0 | 6.3 | 0.141±0.009 | 1.09 | 47.0 | 0.132 | 1.0 | 0.058 |
| suzanne | 48 | rp1 | 34.0 | 8.2 | 0.145±0.004 | 1.20 | 48.2 | 0.087 | 1.0 | 0.073 |
| suzanne | 48 | kc3 | 34.0 | 8.0 | 0.146±0.006 | 1.08 | 47.0 | 0.105 | 1.0 | 0.059 |
| suzanne | 48 | kc3m2 | 38.7 | 8.1 | 0.156±0.015 | 1.35 | 47.7 | 0.108 | 1.0 | 0.064 |
| bunny | 16 | a | 16.0 | 2.4 | 0.197±0.004 | 1.73 | 40.1 | 0.073 | 1.3 | 0.073 |
| bunny | 16 | rp1 | 16.0 | 4.0 | 0.196±0.004 | 1.71 | 39.6 | 0.062 | 1.3 | 0.076 |
| bunny | 16 | kc3 | 16.0 | 3.8 | 0.199±0.004 | 1.76 | 39.8 | 0.064 | 1.3 | 0.074 |
| bunny | 16 | kc3m2 | 16.0 | 3.3 | 0.200±0.005 | 1.74 | 39.9 | 0.065 | 1.3 | 0.074 |
| bunny | 24 | a | 24.0 | 4.2 | 0.159±0.005 | 1.65 | 34.9 | 0.092 | 1.3 | 0.058 |
| bunny | 24 | rp1 | 24.0 | 6.1 | 0.161±0.004 | 1.64 | 34.7 | 0.073 | 1.3 | 0.063 |
| bunny | 24 | kc3 | 24.0 | 6.8 | 0.161±0.005 | 1.64 | 34.6 | 0.076 | 1.3 | 0.060 |
| bunny | 24 | kc3m2 | 24.0 | 6.7 | 0.162±0.004 | 1.65 | 34.5 | 0.075 | 1.3 | 0.061 |
| bunny | 48 | a | 45.0 | 11.7 | 0.121±0.006 | 1.63 | 27.8 | 0.124 | 1.0 | 0.039 |
| bunny | 48 | rp1 | 43.7 | 14.9 | 0.128±0.003 | 1.64 | 28.9 | 0.098 | 1.0 | 0.044 |
| bunny | 48 | kc3 | 45.0 | 15.0 | 0.127±0.005 | 1.63 | 28.5 | 0.103 | 1.0 | 0.042 |
| bunny | 48 | kc3m2 | 42.7 | 17.5 | 0.136±0.006 | 1.66 | 29.9 | 0.099 | 1.0 | 0.046 |
| teapot | 16 | a | 15.7 | 1.9 | 0.110±0.004 | 1.49 | 34.6 | 0.051 | 1.7 | 0.075 |
| teapot | 16 | rp1 | 15.7 | 4.0 | 0.111±0.005 | 1.46 | 35.4 | 0.045 | 1.3 | 0.077 |
| teapot | 16 | kc3 | 15.7 | 3.8 | 0.112±0.005 | 1.47 | 34.9 | 0.047 | 1.3 | 0.076 |
| teapot | 16 | kc3m2 | 15.3 | 3.9 | 0.119±0.009 | 1.52 | 34.2 | 0.049 | 1.0 | 0.074 |
| teapot | 24 | a | 21.3 | 3.0 | 0.096±0.000 | 1.41 | 34.8 | 0.066 | 1.7 | 0.062 |
| teapot | 24 | rp1 | 21.3 | 5.8 | 0.097±0.001 | 1.37 | 35.4 | 0.046 | 2.0 | 0.069 |
| teapot | 24 | kc3 | 21.3 | 6.2 | 0.097±0.001 | 1.41 | 34.5 | 0.058 | 1.0 | 0.062 |
| teapot | 24 | kc3m2 | 22.7 | 5.8 | 0.098±0.004 | 1.42 | 33.8 | 0.053 | 1.3 | 0.065 |
| teapot | 48 | a | 35.3 | 6.1 | 0.093±0.003 | 1.24 | 32.5 | 0.071 | 1.7 | 0.060 |
| teapot | 48 | rp1 | 35.3 | 8.6 | 0.094±0.002 | 1.19 | 33.0 | 0.050 | 2.3 | 0.064 |
| teapot | 48 | kc3 | 35.3 | 9.1 | 0.094±0.004 | 1.35 | 32.6 | 0.063 | 1.7 | 0.059 |
| teapot | 48 | kc3m2 | 39.3 | 9.3 | 0.094±0.007 | 1.48 | 32.4 | 0.067 | 1.3 | 0.058 |

32^3 field (the app's resolution):

| mesh | budget | variant | prims | time s | Chamfer | Haus | normal p90 | rough | comps | sil |
|---|---|---|---|---|---|---|---|---|---|---|
| suzanne | 16 | a | 15.0 | 1.5 | 0.189±0.005 | 1.37 | 52.2 | 0.105 | 1.0 | 0.083 |
| suzanne | 16 | kc3 | 15.0 | 3.4 | 0.194±0.007 | 1.39 | 52.3 | 0.083 | 1.0 | 0.086 |
| suzanne | 16 | kc3m2 | 15.0 | 3.3 | 0.195±0.005 | 1.48 | 51.0 | 0.076 | 1.0 | 0.083 |
| suzanne | 24 | a | 22.0 | 2.5 | 0.177±0.000 | 1.73 | 50.0 | 0.108 | 1.0 | 0.078 |
| suzanne | 24 | kc3 | 22.0 | 5.5 | 0.185±0.002 | 1.53 | 49.6 | 0.076 | 1.0 | 0.079 |
| suzanne | 24 | kc3m2 | 22.3 | 5.4 | 0.181±0.009 | 1.49 | 49.0 | 0.077 | 1.0 | 0.080 |
| suzanne | 48 | a | 30.0 | 5.2 | 0.168±0.006 | 1.49 | 49.2 | 0.119 | 1.0 | 0.071 |
| suzanne | 48 | kc3 | 30.0 | 8.2 | 0.180±0.006 | 1.40 | 49.5 | 0.085 | 1.0 | 0.076 |
| suzanne | 48 | kc3m2 | 31.3 | 7.8 | 0.177±0.007 | 1.47 | 49.6 | 0.090 | 1.0 | 0.073 |
| bunny | 16 | a | 16.0 | 2.3 | 0.194±0.002 | 1.82 | 39.5 | 0.087 | 2.0 | 0.071 |
| bunny | 16 | kc3 | 16.0 | 3.9 | 0.197±0.002 | 1.85 | 39.4 | 0.065 | 2.0 | 0.074 |
| bunny | 16 | kc3m2 | 16.0 | 4.0 | 0.197±0.002 | 1.85 | 39.4 | 0.065 | 2.0 | 0.074 |
| bunny | 24 | a | 23.0 | 3.5 | 0.164±0.011 | 1.66 | 34.8 | 0.093 | 1.7 | 0.056 |
| bunny | 24 | kc3 | 23.0 | 6.5 | 0.168±0.009 | 1.64 | 34.6 | 0.067 | 1.7 | 0.060 |
| bunny | 24 | kc3m2 | 23.0 | 6.3 | 0.173±0.005 | 1.68 | 35.5 | 0.071 | 1.7 | 0.062 |
| bunny | 48 | a | 37.7 | 12.6 | 0.130±0.018 | 1.66 | 29.3 | 0.107 | 1.0 | 0.043 |
| bunny | 48 | kc3 | 37.7 | 15.8 | 0.144±0.014 | 1.64 | 31.0 | 0.078 | 1.0 | 0.050 |
| bunny | 48 | kc3m2 | 30.0 | 9.5 | 0.158±0.008 | 1.62 | 33.1 | 0.079 | 1.3 | 0.056 |
| teapot | 16 | a | 15.3 | 1.7 | 0.119±0.003 | 1.66 | 35.2 | 0.059 | 1.0 | 0.070 |
| teapot | 16 | kc3 | 15.3 | 3.8 | 0.124±0.001 | 1.42 | 36.7 | 0.047 | 1.0 | 0.077 |
| teapot | 16 | kc3m2 | 15.7 | 3.5 | 0.136±0.008 | 1.61 | 45.1 | 0.050 | 2.0 | 0.080 |
| teapot | 24 | a | 21.3 | 2.6 | 0.104±0.010 | 1.55 | 38.9 | 0.062 | 2.0 | 0.066 |
| teapot | 24 | kc3 | 21.3 | 6.1 | 0.110±0.008 | 1.48 | 38.7 | 0.048 | 1.7 | 0.071 |
| teapot | 24 | kc3m2 | 20.0 | 5.7 | 0.117±0.001 | 1.65 | 43.1 | 0.045 | 2.0 | 0.076 |
| teapot | 48 | a | 25.0 | 4.5 | 0.103±0.008 | 1.57 | 37.4 | 0.066 | 2.3 | 0.065 |
| teapot | 48 | kc3 | 25.0 | 8.0 | 0.109±0.007 | 1.31 | 36.9 | 0.049 | 2.0 | 0.071 |
| teapot | 48 | kc3m2 | 27.3 | 7.8 | 0.111±0.008 | 1.50 | 37.5 | 0.047 | 2.0 | 0.072 |

Contact sheets show seed 1; rows are the mesh, then the variants in the
order listed:
- 48^3: `build/feat/sw48/<mesh>-b<budget>/sheet-all.png` (a, rp1, rp5) and
  `build/feat/sw48k/...` (kc3, kc3m2, kc3m)
- 32^3: `build/feat/sw32/...` (a, kc3, kc3m2)
- exploration rounds: `build/feat/{h,rp,n,m,bp,kc}-*`

**Reading.**
- kc3 (the new default):
  - Roughness drops 10-30 % in all 18 mesh / budget / resolution cells.
    Significant components never go up (teapot 24 at 48^3: 1.7 -> 1.0).
    Normal p90 and Hausdorff are equal or better in most cells.
  - Chamfer is 0-4 % worse at 48^3 (bunny 48: +5 %) and 3-7 % worse at 32^3
    (bunny 48: +11 %, within its seed spread). Each fit costs 2-3 s more CPU.
  - Stills: at 48^3 the snout, cheeks and jaw are smoother, and the handle and
    spout stay intact. At 32^3 the change is subtler. The brow horns stay
    (they are thin, so their sizes are kept), and the eyes stay blobs.
- rp1 (all parameters) gives the smoothest suzanne (roughness -33 %), but it
  thins or cuts off thin parts such as the teapot handle, so it is not a
  default.
- kc3m2 (kc3 plus a 2-voxel minimum thickness):
  - It is the only variant without the horns or the brow bar on suzanne at
    48^3. The eyes come out round (balls at 2.5-3 voxels), and it is the
    cleanest-looking suzanne of the session.
  - But Chamfer is 6-10 % worse on suzanne and 7-17 % worse on bunny 48. At
    32^3 a 2-voxel minimum is 1.5x thicker in world units, and the teapot
    handle becomes a floating blob at 24 (2 components, normal p90 +4-9 deg).
  - Not a default. It is a candidate for suzanne-like organic meshes at 48^3
    (`minPrimitiveThickness: 2`).
- Feature fits (idea b: a second pass of local mirrored-pair fits at high
  residual) were not built. The residual map shows the eyes are not a
  distance error that the loss would reward fixing, and the thickness filter
  already makes the extension place eye balls. The budget-48 fits still stop
  at 30-45 primitives.

**Checks.**
- `tests/fit-clean.test.ts` covers:
  - the RoughnessObjective gradient against central differences
  - a polish that lowers roughness without lowering the distance fit
  - roughnessPolish 0 being bit-identical, and keepThin keeping sizes
  - insideComponents and the p99 quantile
  - primitiveThickness, and minPrimitiveThickness dropping thin additions
  - resolveCleanDefaults including the polish
- `npm test` (597 pass) and `npm run typecheck` pass. Budgets < 16 are
  unchanged (they are not in the clean recipe).
- Unverified: the browser app. The polish runs on the CPU in the fit worker,
  and its 2-3 s were not timed in a browser.


## 2026-11-30: adaptive thickness floor (status)

Problem: `minPrimitiveThickness: 2` (kc3m2) removes suzanne's brow horns and
gives eye balls, but costs suzanne 3-7 % Chamfer and bunny-48 6-10 %, and at
32^3 floats the teapot handle off (budget 16 / 24: 2 components, Chamfer
+7-10 %). Goal: let thin parts that really exist through (handle, spout,
ears) and keep rejecting thin bars on blob-like regions.

**Result:** a new opt-in `thinPartOpenness` (0.7) fixes the teapot side: with
it the 2-voxel floor never changes the teapot at 32^3 (handle kept, results
identical to the default) and costs at most 0-3 % Chamfer at 32^3 on every
mesh. But at 48^3 suzanne still loses 3-7 % and bunny-48 6.5 %, which is the
price of removing the brow capsules themselves, and at 32^3 the brow nubs
come from the ellipsoid init (which the filter does not touch), so the
suzanne look at 32^3 is unchanged. It fails the "<= ~3 % on all meshes"
rule and is **not** a default.

**What did not separate the cases.** `scripts/thin-diag.ts` prints, for every
leaf of a saved fit, its thickness and measures of the reference around it.
- Local medial radius (project to the surface, march along the inward normal,
  keep the deepest point): the brow capsules (thickness 1.7 vox48) sit in a
  ridge of radius ~1.1 vox48 = 0.75 vox32, as thin as the teapot spout
  (0.6 vox32) in world units. The brow ridge is a real thin feature of the
  mesh, so a floor of min(floor, c x local radius) allowed the horns at
  every c tried (first pilot, `build/adapt/p-suz-b48`).
- Maximum depth near the primitive and the fraction of material the leaf
  adds that the rest of the fit misses (0.87 for the horns, 0.8-1.0 for the
  handle / spout) did not separate either. The horn capsules lie fully inside
  the mesh (0 % of their voxels outside), so "protrusion" is not it.

**What did: openness.** The fraction of reference voxels outside the shape in
a ball of radius 2 x thickness + 1 voxel around the primitive's core
(median over up to 12 core voxels; `src/fit/local-thickness.ts`):

| leaf | thickness (vox) | openness |
|---|---|---|
| teapot handle ellipsoid (32^3) | 1.82 | 0.83 |
| teapot spout tip (32^3) | 1.77 | 0.81 |
| suzanne ear ellipsoids (48^3) | 2.76 | 0.84-0.85 |
| suzanne brow capsules (48^3) | 1.71 | 0.57-0.62 |
| teapot lid knob (32^3) | 1.32 | 0.61 |
| suzanne brow-nub ellipsoids (32^3, init) | 1.87 | 0.47-0.50 |

A free-standing part has air on all sides; a ridge on a body has the body on
one side. `thinPartOpenness: 0.7` keeps a candidate below
`minPrimitiveThickness` when its openness is >= 0.7 (cuts use the same test).

**Thickening instead of dropping (`thickenThin`).** At 48^3 the floor
sometimes ends the extension early (suzanne-48 seed 1: 24 primitives, Chamfer
+17 %), because the top candidates are all dropped and the rest do not pass
the gain test. `thickenThin` raises a rejected candidate's thin half-extents
to the floor (`thickenTo`) and keeps it. The first version let the refine thin
it straight back into a horn (`build/adapt/p3-suz-b48`, row 4), so a refine
that leaves more links below the floor is now rejected (`thinGrew`). That
version recovers Chamfer at 48^3 (bunny-48 -2.3 %, teapot -2 %) but brings
back lumpy brows on suzanne, floats the teapot knob at 48 (seed 1) and the
handle at 32^3 budget 24 (+10.6 %). Not useful as is.

**Sweep** (`build/adapt/sweep.sh`, `scripts/fit-smooth-look.ts --variants
a,kc3m2,m2o7,m2o7t --seeds 1,2,3 --ref`, GPU under Node + Dawn, 216 fits,
units vox32, mean of 3 seeds, "vs a" = Chamfer change against the default):
- a: the current default (clean recipe with the guarded roughness polish)
- kc3m2: a + `minPrimitiveThickness: 2` (fixed floor)
- m2o7: kc3m2 + `thinPartOpenness: 0.7`
- m2o7t: m2o7 + `thickenThin`

48^3 field:

| mesh | budget | variant | prims | Chamfer | vs a | Haus | normal p90 | rough | comps | asym | sil |
|---|---|---|---|---|---|---|---|---|---|---|---|
| suzanne | 16 | a | 15.7 | 0.180±0.003 | 0.0% | 1.62 | 49.8 | 0.095 | 1.0 | 0.044 | 0.073 |
| suzanne | 16 | kc3m2 | 16.0 | 0.186±0.002 | 3.1% | 1.49 | 50.0 | 0.089 | 1.0 | 0.042 | 0.081 |
| suzanne | 16 | m2o7 | 16.0 | 0.186±0.002 | 3.1% | 1.49 | 50.0 | 0.089 | 1.0 | 0.042 | 0.081 |
| suzanne | 16 | m2o7t | 15.7 | 0.182±0.004 | 0.7% | 1.51 | 49.8 | 0.094 | 1.0 | 0.039 | 0.074 |
| suzanne | 24 | a | 22.3 | 0.162±0.009 | 0.0% | 1.38 | 48.4 | 0.096 | 1.0 | 0.000 | 0.073 |
| suzanne | 24 | kc3m2 | 21.3 | 0.171±0.003 | 5.1% | 1.51 | 50.3 | 0.093 | 1.0 | 0.000 | 0.075 |
| suzanne | 24 | m2o7 | 21.3 | 0.171±0.003 | 5.1% | 1.51 | 50.3 | 0.093 | 1.0 | 0.000 | 0.075 |
| suzanne | 24 | m2o7t | 21.3 | 0.171±0.003 | 5.1% | 1.51 | 50.3 | 0.093 | 1.0 | 0.000 | 0.075 |
| suzanne | 48 | a | 34.0 | 0.146±0.004 | 0.0% | 1.08 | 47.0 | 0.105 | 1.0 | 0.000 | 0.059 |
| suzanne | 48 | kc3m2 | 38.7 | 0.156±0.013 | 6.8% | 1.35 | 47.7 | 0.108 | 1.0 | 0.003 | 0.064 |
| suzanne | 48 | m2o7 | 37.3 | 0.156±0.013 | 6.8% | 1.39 | 48.0 | 0.106 | 1.0 | 0.003 | 0.064 |
| suzanne | 48 | m2o7t | 40.0 | 0.156±0.010 | 6.6% | 1.33 | 49.1 | 0.106 | 1.0 | 0.000 | 0.063 |
| bunny | 16 | a | 16.0 | 0.199±0.003 | 0.0% | 1.76 | 39.8 | 0.064 | 1.3 | 0.000 | 0.074 |
| bunny | 16 | kc3m2 | 16.0 | 0.200±0.004 | 0.3% | 1.74 | 39.9 | 0.065 | 1.3 | 0.000 | 0.074 |
| bunny | 16 | m2o7 | 16.0 | 0.199±0.003 | 0.0% | 1.76 | 39.8 | 0.064 | 1.3 | 0.000 | 0.074 |
| bunny | 16 | m2o7t | 16.0 | 0.196±0.007 | -1.5% | 1.76 | 39.3 | 0.062 | 1.0 | 0.000 | 0.072 |
| bunny | 24 | a | 24.0 | 0.161±0.004 | 0.0% | 1.64 | 34.6 | 0.076 | 1.3 | 0.000 | 0.060 |
| bunny | 24 | kc3m2 | 24.0 | 0.162±0.003 | 0.6% | 1.65 | 34.5 | 0.075 | 1.3 | 0.000 | 0.061 |
| bunny | 24 | m2o7 | 24.0 | 0.162±0.003 | 0.6% | 1.65 | 34.5 | 0.075 | 1.3 | 0.000 | 0.061 |
| bunny | 24 | m2o7t | 24.0 | 0.162±0.002 | 0.6% | 1.65 | 35.4 | 0.074 | 1.3 | 0.000 | 0.058 |
| bunny | 48 | a | 43.7 | 0.128±0.003 | 0.0% | 1.64 | 28.7 | 0.102 | 1.0 | 0.000 | 0.042 |
| bunny | 48 | kc3m2 | 42.7 | 0.136±0.005 | 6.0% | 1.66 | 29.9 | 0.099 | 1.0 | 0.000 | 0.046 |
| bunny | 48 | m2o7 | 43.0 | 0.136±0.007 | 6.5% | 1.63 | 30.3 | 0.096 | 1.0 | 0.000 | 0.046 |
| bunny | 48 | m2o7t | 46.7 | 0.125±0.005 | -2.3% | 1.66 | 28.8 | 0.103 | 1.0 | 0.000 | 0.043 |
| teapot | 16 | a | 15.7 | 0.112±0.004 | 0.0% | 1.47 | 34.9 | 0.047 | 1.3 | 0.023 | 0.076 |
| teapot | 16 | kc3m2 | 15.3 | 0.119±0.007 | 6.6% | 1.52 | 34.2 | 0.049 | 1.0 | 0.037 | 0.074 |
| teapot | 16 | m2o7 | 15.7 | 0.113±0.004 | 1.2% | 1.56 | 34.1 | 0.048 | 1.0 | 0.031 | 0.072 |
| teapot | 16 | m2o7t | 15.7 | 0.113±0.004 | 0.9% | 1.61 | 34.1 | 0.049 | 1.0 | 0.032 | 0.072 |
| teapot | 24 | a | 21.3 | 0.097±0.001 | 0.0% | 1.41 | 34.5 | 0.058 | 1.0 | 0.001 | 0.062 |
| teapot | 24 | kc3m2 | 22.7 | 0.098±0.003 | 0.7% | 1.42 | 33.8 | 0.053 | 1.3 | 0.003 | 0.065 |
| teapot | 24 | m2o7 | 22.3 | 0.099±0.003 | 1.4% | 1.46 | 34.8 | 0.059 | 1.0 | 0.002 | 0.063 |
| teapot | 24 | m2o7t | 21.3 | 0.096±0.004 | -1.7% | 1.54 | 34.2 | 0.062 | 1.0 | 0.000 | 0.064 |
| teapot | 48 | a | 35.3 | 0.094±0.003 | 0.0% | 1.35 | 32.6 | 0.063 | 1.7 | 0.001 | 0.059 |
| teapot | 48 | kc3m2 | 39.3 | 0.094±0.006 | 0.0% | 1.48 | 32.4 | 0.067 | 1.3 | 0.002 | 0.058 |
| teapot | 48 | m2o7 | 35.0 | 0.096±0.005 | 2.8% | 1.53 | 33.2 | 0.067 | 1.3 | 0.001 | 0.060 |
| teapot | 48 | m2o7t | 38.3 | 0.092±0.004 | -1.8% | 1.50 | 32.1 | 0.064 | 1.3 | 0.000 | 0.058 |

32^3 field (the app's resolution):

| mesh | budget | variant | prims | Chamfer | vs a | Haus | normal p90 | rough | comps | asym | sil |
|---|---|---|---|---|---|---|---|---|---|---|---|
| suzanne | 16 | a | 15.0 | 0.194±0.006 | 0.0% | 1.39 | 52.3 | 0.083 | 1.0 | 0.040 | 0.086 |
| suzanne | 16 | kc3m2 | 15.0 | 0.195±0.004 | 0.7% | 1.48 | 51.0 | 0.076 | 1.0 | 0.033 | 0.083 |
| suzanne | 16 | m2o7 | 15.0 | 0.195±0.004 | 0.7% | 1.48 | 51.0 | 0.076 | 1.0 | 0.033 | 0.083 |
| suzanne | 16 | m2o7t | 15.3 | 0.195±0.005 | 0.3% | 1.38 | 51.9 | 0.082 | 1.0 | 0.039 | 0.085 |
| suzanne | 24 | a | 22.0 | 0.185±0.001 | 0.0% | 1.53 | 49.6 | 0.076 | 1.0 | 0.000 | 0.079 |
| suzanne | 24 | kc3m2 | 22.3 | 0.181±0.007 | -1.8% | 1.49 | 49.0 | 0.077 | 1.0 | 0.000 | 0.080 |
| suzanne | 24 | m2o7 | 22.3 | 0.180±0.006 | -2.5% | 1.51 | 49.4 | 0.077 | 1.0 | 0.000 | 0.079 |
| suzanne | 24 | m2o7t | 22.7 | 0.183±0.002 | -1.1% | 1.55 | 50.0 | 0.076 | 1.0 | 0.000 | 0.080 |
| suzanne | 48 | a | 30.0 | 0.180±0.005 | 0.0% | 1.40 | 49.5 | 0.085 | 1.0 | 0.000 | 0.076 |
| suzanne | 48 | kc3m2 | 31.3 | 0.177±0.006 | -1.7% | 1.47 | 49.6 | 0.090 | 1.0 | 0.000 | 0.073 |
| suzanne | 48 | m2o7 | 28.7 | 0.176±0.009 | -2.4% | 1.39 | 49.0 | 0.088 | 1.0 | 0.000 | 0.073 |
| suzanne | 48 | m2o7t | 27.3 | 0.180±0.005 | -0.2% | 1.41 | 50.2 | 0.086 | 1.0 | 0.000 | 0.078 |
| bunny | 16 | a | 16.0 | 0.197±0.001 | 0.0% | 1.85 | 39.4 | 0.065 | 2.0 | 0.000 | 0.074 |
| bunny | 16 | kc3m2 | 16.0 | 0.197±0.001 | 0.0% | 1.85 | 39.4 | 0.065 | 2.0 | 0.000 | 0.074 |
| bunny | 16 | m2o7 | 16.0 | 0.197±0.001 | 0.0% | 1.85 | 39.4 | 0.065 | 2.0 | 0.000 | 0.074 |
| bunny | 16 | m2o7t | 15.3 | 0.205±0.007 | 3.9% | 1.80 | 40.0 | 0.060 | 2.0 | 0.000 | 0.077 |
| bunny | 24 | a | 23.0 | 0.168±0.007 | 0.0% | 1.64 | 34.6 | 0.067 | 1.7 | 0.000 | 0.060 |
| bunny | 24 | kc3m2 | 23.0 | 0.173±0.004 | 2.8% | 1.68 | 35.5 | 0.071 | 1.7 | 0.000 | 0.062 |
| bunny | 24 | m2o7 | 23.0 | 0.173±0.004 | 2.8% | 1.68 | 35.5 | 0.071 | 1.7 | 0.000 | 0.062 |
| bunny | 24 | m2o7t | 22.3 | 0.173±0.007 | 3.0% | 1.69 | 35.9 | 0.069 | 1.3 | 0.000 | 0.063 |
| bunny | 48 | a | 37.7 | 0.144±0.011 | 0.0% | 1.64 | 31.0 | 0.078 | 1.0 | 0.000 | 0.050 |
| bunny | 48 | kc3m2 | 30.0 | 0.159±0.007 | 10.4% | 1.62 | 33.4 | 0.080 | 1.3 | 0.000 | 0.057 |
| bunny | 48 | m2o7 | 35.7 | 0.141±0.006 | -1.9% | 1.61 | 30.8 | 0.085 | 1.0 | 0.000 | 0.049 |
| bunny | 48 | m2o7t | 37.0 | 0.147±0.009 | 2.1% | 1.64 | 31.3 | 0.076 | 1.3 | 0.000 | 0.053 |
| teapot | 16 | a | 15.3 | 0.124±0.001 | 0.0% | 1.42 | 36.7 | 0.047 | 1.0 | 0.042 | 0.077 |
| teapot | 16 | kc3m2 | 15.7 | 0.136±0.006 | 9.7% | 1.61 | 45.1 | 0.050 | 2.0 | 0.039 | 0.080 |
| teapot | 16 | m2o7 | 15.3 | 0.124±0.001 | 0.0% | 1.42 | 36.7 | 0.047 | 1.0 | 0.042 | 0.077 |
| teapot | 16 | m2o7t | 15.3 | 0.125±0.003 | 1.1% | 1.45 | 37.5 | 0.049 | 1.0 | 0.039 | 0.078 |
| teapot | 24 | a | 21.3 | 0.110±0.006 | 0.0% | 1.48 | 38.7 | 0.048 | 1.7 | 0.000 | 0.071 |
| teapot | 24 | kc3m2 | 20.0 | 0.117±0.001 | 7.0% | 1.65 | 43.1 | 0.045 | 2.0 | 0.000 | 0.076 |
| teapot | 24 | m2o7 | 21.3 | 0.110±0.006 | 0.0% | 1.48 | 38.7 | 0.048 | 1.7 | 0.000 | 0.071 |
| teapot | 24 | m2o7t | 19.7 | 0.121±0.011 | 10.6% | 2.06 | 40.9 | 0.046 | 2.0 | 0.000 | 0.074 |
| teapot | 48 | a | 25.0 | 0.109±0.006 | 0.0% | 1.31 | 36.9 | 0.049 | 2.0 | 0.002 | 0.071 |
| teapot | 48 | kc3m2 | 27.3 | 0.111±0.007 | 1.5% | 1.50 | 37.5 | 0.047 | 2.0 | 0.001 | 0.072 |
| teapot | 48 | m2o7 | 25.0 | 0.109±0.006 | 0.0% | 1.31 | 36.9 | 0.049 | 2.0 | 0.002 | 0.071 |
| teapot | 48 | m2o7t | 31.7 | 0.106±0.001 | -2.4% | 1.40 | 34.8 | 0.054 | 1.3 | 0.002 | 0.069 |

Contact sheets (seed 1, rows: ref, a, kc3m2, m2o7, m2o7t):
`build/adapt/sw48/<mesh>-b<budget>/sheet-all.png`,
`build/adapt/sw32/<mesh>-b<budget>/sheet-all.png`; pilots in
`build/adapt/p*-*`.

**Reading.**
- Teapot: m2o7 is the default at 32^3 in every cell (handle and spout kept),
  where kc3m2 floated the handle at 16 / 24. At 48^3 it is +1-3 %, and the lid
  knob becomes a solid nub instead of the default's ring.
- Bunny: m2o7 is equal to the default at 16 / 24 and at 32^3 budget 48
  (-1.9 %, where kc3m2 was +10 %). At 48^3 budget 48 it is still +6.5 %.
- Suzanne 48^3: m2o7 looks like kc3m2 (no horns, round eye balls; the
  cleanest suzanne so far) and costs the same 3-7 % Chamfer. The openness test
  rescues nothing on suzanne: the brow is a ridge, not a free-standing part.
- Suzanne 32^3: Chamfer is 0-2 % better than the default, but the look is the
  default's: the brow nubs are init ellipsoids (1.87 vox, openness 0.5), and
  the floor only filters the extension.
- m2o7t: see above; worse on teapot-24 at 32^3 and visually lumpier.

**Not tried / next.**
- Apply the openness floor to the ellipsoid init (where the 32^3 brow nubs
  come from).
- A thickness floor that is enforced in the refine (a lower bound on the log
  radii, CPU and GPU), so thickened candidates stay thick without the
  thinGrew rejection.
- A gentler floor on ridges only (e.g. 1.5 voxels when openness < 0.7) to
  trade some horn removal for Chamfer.

**Checks.** `tests/local-thickness.test.ts`: openness 0 / 1 deep inside / far
outside, core voxels inside the primitive, a rod on a sphere (> 0.75) vs a bar
along a sphere (< 0.7), `thickenTo`, the fixed floor dropping a thin
free-standing part that `thinPartOpenness` keeps (with a lower loss),
`thickenThin` leaving no link below the floor, and `thinPartOpenness: 0`
being bit-identical. `npm test` (604 pass) and `npm run typecheck` pass.
Defaults are unchanged (both new options default off). Unverified: the
browser app (options not exposed in the UI).


## 2026-11-30: openness floor on the ellipsoid init (status)

Problem: at the app's 32^3 resolution suzanne's brow nubs / horns are ellipsoids
of the k-means init (`ellipsoid-init.ts`). The adaptive thickness floor
(`minPrimitiveThickness` + `thinPartOpenness`, previous section) only filters
primitives that the extension adds, so it cannot remove them.

**Result:** new opt-in `initMinThickness` (voxels), `initThinOpenness`
(default 0.7), `initThinMode` ('drop' | 'thicken' | 'recluster') and
`initThinGuard`. With the guard (`if2g`) the floor leaves the teapot handle and
spout intact and turns suzanne's two brow nubs into one continuous brow ridge at
32^3 budget 24. But it costs suzanne +2.6-3.3 % Chamfer and bunny-48 +6.5 % at
32^3, and it does nothing at 48^3. It fails the "Chamfer no more than ~3 %
worse on every mesh / budget" rule, so it is **not** a default.

**The raw init ellipsoids are not thin.** `scripts/init-thin-diag.ts` prints
every init ellipsoid's semi-axes and openness. For suzanne at 32^3 (count 12 /
18, seeds 1 / 2) the smallest semi-axis is >= 2.2 voxels. The only thinner one
is the ear pair (about 1.05 voxels, openness 0.80-0.82). The brow nub
(1.87 voxels, openness 0.47-0.50 in the final fit) starts as an init pair with
radii (3.70, 2.91, 2.53) voxels at openness 0.48, and **the first refine of the
init thins it**. So a filter on the k-means output (reject, merge, inflate)
would not see it. The floor has to run after the init's first refine.

**What was added** (`src/fit/greedy.ts`, `src/fit/local-thickness.ts`):
- `thinClosedLinks(field, nodes, floor, openMin, mirror, thickness)` returns
  the links thinner than the floor whose openness is below `openMin`. It also
  returns their mirrored partners (reflected bounding sphere within half a
  voxel and 10 % of the radius), so a tied pair is never split.
- `initMinThickness` runs after the refine of the ellipsoid init. For up to 3
  rounds it handles the thin closed links and refines again:
  - 'drop' removes them;
  - 'thicken' applies `thickenTo` in round 0, then drops;
  - 'recluster' rebuilds the k-means init with that many fewer primitives in
    round 0, then drops.
- `initThinGuard` keeps the previous init when a round raises the significant
  inside components on the field grid, or grows the p99 near-surface error by
  more than 15 % + 0.1 voxel. These are the roughness-polish guards.

**Pilots** (seed 1, 32^3, local Dawn; `build/init-floor/p-*`):
- suzanne b24:
  - if2 (drop) drops 1 + 2 links, and the nubs become a continuous brow ridge.
  - if2t (thicken) gives the same result as if2, because the refine thins
    the thickened link again and round 1 drops it.
  - if2r (recluster) gives longer, horn-like brows: worse.
  - if2m (if2 plus the extension floor m2o7) gives rounder brow / eye bumps.
- teapot b24: if2 closes the handle into a full ring and gives a separate
  knob ball, at -4 % Chamfer.
- if25 (2.5-voxel floor) broke the handle into a hook: rejected.

**Sweeps** (`scripts/init-floor-sweep.sh`: `fit-smooth-look.ts`; suzanne /
bunny / teapot; budgets 16 / 24 / 48; seeds 1-3; `--ref`; GPU on the remote
queue). Units are vox32. Each row is the mean of 3 seeds, and "vs a" is the
Chamfer change against the default **from the same job** (see the variance
note). Variants:
- a: the current default
- if2: `initMinThickness: 2` (drop, no guard)
- if2m: if2 + `minPrimitiveThickness: 2, thinPartOpenness: 0.7`
- if2g: if2 + `initThinGuard`
- if2gm: if2m + `initThinGuard`

Unguarded, 32^3 (job 115287, studio):

| mesh | budget | variant | prims | Chamfer | vs a | Haus | normal p90 | rough | comps | asym |
|---|---|---|---|---|---|---|---|---|---|---|
| suzanne | 16 | a | 15.0 | 0.196±0.005 | 0.0% | 1.47 | 51.0 | 0.077 | 1.0 | 0.039 |
| suzanne | 16 | if2 | 15.0 | 0.197±0.005 | 0.2% | 1.47 | 50.6 | 0.073 | 1.0 | 0.027 |
| suzanne | 24 | a | 21.3 | 0.181±0.003 | 0.0% | 1.44 | 50.3 | 0.077 | 1.0 | 0.000 |
| suzanne | 24 | if2 | 19.3 | 0.191±0.003 | 5.7% | 1.63 | 51.3 | 0.081 | 1.0 | 0.000 |
| suzanne | 48 | a | 32.3 | 0.177±0.001 | 0.0% | 1.23 | 49.8 | 0.090 | 1.0 | 0.001 |
| suzanne | 48 | if2 | 28.3 | 0.184±0.003 | 4.0% | 1.53 | 51.0 | 0.086 | 1.0 | 0.000 |
| bunny | 24 | a | 23.0 | 0.171±0.005 | 0.0% | 1.64 | 35.0 | 0.069 | 1.7 | 0.000 |
| bunny | 24 | if2 | 21.7 | 0.174±0.007 | 2.1% | 1.64 | 35.8 | 0.071 | 1.7 | 0.000 |
| bunny | 48 | a | 33.3 | 0.152±0.005 | 0.0% | 1.62 | 33.2 | 0.077 | 1.3 | 0.000 |
| bunny | 48 | if2 | 32.0 | 0.149±0.009 | -2.2% | 1.62 | 32.4 | 0.081 | 1.0 | 0.000 |
| bunny | 48 | if2m | 34.0 | 0.142±0.011 | -7.0% | 1.64 | 31.5 | 0.089 | 1.0 | 0.000 |
| teapot | 16 | a | 15.0 | 0.127±0.005 | 0.0% | 1.49 | 37.5 | 0.047 | 1.0 | 0.041 |
| teapot | 16 | if2 | 12.7 | 0.150±0.002 | 18.1% | 1.63 | 34.9 | 0.040 | 1.0 | 0.017 |
| teapot | 24 | a | 21.7 | 0.114±0.006 | 0.0% | 1.58 | 39.3 | 0.047 | 2.0 | 0.000 |
| teapot | 24 | if2 | 20.3 | 0.104±0.001 | -8.8% | 1.40 | 33.0 | 0.050 | 1.7 | 0.006 |
| teapot | 48 | a | 24.7 | 0.109±0.005 | 0.0% | 1.32 | 37.9 | 0.050 | 2.0 | 0.001 |
| teapot | 48 | if2 | 26.0 | 0.101±0.002 | -7.4% | 1.14 | 32.4 | 0.051 | 1.7 | 0.004 |

(bunny 16 is identical in every variant.) Unguarded at 48^3 (job 115288,
mac2), if2 changes only suzanne: +0.2 % / +3.7 % / +7.7 % at 16 / 24 / 48.
The suzanne-48 seed-1 fit is +15 %; it loses the thin brow capsules and gets
round blobs. if2m is +1.5 % / +7.0 % / +4.3 % on suzanne, +6.5 % on bunny-48,
and +1-3 % on teapot.

Guarded, 32^3 (job 115289, mac2):

| mesh | budget | variant | prims | Chamfer | vs a | per seed | Haus | normal p90 | rough | comps |
|---|---|---|---|---|---|---|---|---|---|---|
| suzanne | 16 | a | 15.0 | 0.194±0.006 | 0.0% | 0.198 / 0.198 / 0.186 | 1.39 | 52.3 | 0.083 | 1.0 |
| suzanne | 16 | if2g | 15.7 | 0.200±0.013 | 3.3% | 0.198 / 0.217 / 0.186 | 1.50 | 53.2 | 0.080 | 1.0 |
| suzanne | 24 | a | 22.0 | 0.185±0.001 | 0.0% | 0.185 / 0.183 / 0.186 | 1.53 | 49.6 | 0.076 | 1.0 |
| suzanne | 24 | if2g | 21.0 | 0.191±0.002 | 3.2% | 0.189 / 0.193 / 0.190 | 1.39 | 51.2 | 0.074 | 1.0 |
| suzanne | 48 | a | 30.0 | 0.180±0.005 | 0.0% | 0.187 / 0.177 / 0.177 | 1.40 | 49.5 | 0.085 | 1.0 |
| suzanne | 48 | if2g | 24.7 | 0.185±0.004 | 2.6% | 0.185 / 0.190 / 0.180 | 1.38 | 50.8 | 0.079 | 1.0 |
| suzanne | 48 | if2gm | 27.7 | 0.184±0.004 | 2.2% | 0.183 / 0.190 / 0.180 | 1.38 | 50.5 | 0.084 | 1.0 |
| bunny | 24 | a | 23.0 | 0.168±0.007 | 0.0% | 0.167 / 0.160 / 0.178 | 1.64 | 34.6 | 0.067 | 1.7 |
| bunny | 24 | if2g | 23.0 | 0.171±0.008 | 1.8% | 0.176 / 0.160 / 0.178 | 1.67 | 35.0 | 0.069 | 1.3 |
| bunny | 48 | a | 37.7 | 0.144±0.011 | 0.0% | 0.130 / 0.157 / 0.145 | 1.64 | 31.0 | 0.078 | 1.0 |
| bunny | 48 | if2g | 33.0 | 0.153±0.006 | 6.5% | 0.158 / 0.157 / 0.145 | 1.64 | 32.4 | 0.078 | 1.0 |
| bunny | 48 | if2gm | 31.7 | 0.151±0.008 | 4.6% | 0.161 / 0.143 / 0.148 | 1.61 | 32.2 | 0.080 | 1.0 |
| teapot | 16 | a / if2g | 15.3 | 0.124±0.001 | 0.0% | identical | 1.42 | 36.7 | 0.047 | 1.0 |
| teapot | 24 | a | 21.3 | 0.110±0.006 | 0.0% | 0.108 / 0.118 / 0.103 | 1.48 | 38.7 | 0.048 | 1.7 |
| teapot | 24 | if2g | 21.0 | 0.112±0.006 | 2.4% | 0.104 / 0.118 / 0.115 | 1.42 | 38.3 | 0.047 | 1.3 |
| teapot | 48 | a | 25.0 | 0.109±0.006 | 0.0% | 0.111 / 0.115 / 0.101 | 1.31 | 36.9 | 0.049 | 2.0 |
| teapot | 48 | if2g | 30.3 | 0.106±0.007 | -3.1% | 0.099 / 0.115 / 0.103 | 1.16 | 35.6 | 0.051 | 1.3 |

(bunny 16 is identical. if2gm equals if2g except where shown.)

Guarded at 48^3 (job 115290, studio): the guard rejected every round, so if2g is
bit-identical to a in all 9 cells. if2gm is the m2o7 extension floor with its
known cost there (suzanne +3.0 / +4.8 / -2.4 %, bunny-48 +6.5 %).

Contact sheets (seed 1; rows: ref, then the variants in order):
- unguarded: `build/init-floor/sw32/<mesh>-b<budget>/sheet-all.png` and
  `build/init-floor/sw48/...` (a, if2, if2m)
- guarded: `build/init-floor/guard/sw32/...` and `build/init-floor/guard/sw48/...`
  (a, if2g, if2gm)
- pilots: `build/init-floor/p-*`

**Reading the stills.**
- Suzanne 32^3:
  - b24: the default's two pointed brow nubs become one continuous brow ridge
    with a dip in the middle (if2 / if2g). This is closer to the mesh, but it
    is still a bump, not a clean brow.
  - b48: in the unguarded studio run, if2 makes the brows **larger horn-like
    bumps** than the default's nubs. if2m rounds them into blobs.
  - b16: the look is unchanged.
  - So the brow bumps are reshaped rather than removed.
- Teapot:
  - Unguarded if2 detached the handle at 32^3 budget 16 (a floating hook and
    knob, +18 %), because the handle / body junction link is thin and closed.
  - At 24 / 48, if2 closes the handle into a full ring (-7 to -9 %).
  - The guard prevents the b16 failure. With it the handle and spout are
    intact in every 32^3 sheet.
- Bunny 32^3 b48 seed 1: if2g loses the front paws (+21 % on that seed).

**Seed and host variance.** Within a cell, seeds spread 1-8 % (bunny-48 at
32^3: 0.130 / 0.157 / 0.145). Single seeds can jump 10-20 % (suzanne-48
48^3 seed 1 if2: +15 %; bunny-48 seed 1 if2g: +21 %).
- The default itself is **not reproducible across queue hosts**. The same
  code and seeds give suzanne-24 at 32^3: 0.181 on studio vs 0.185 on mac2,
  and suzanne-48 at 32^3 seed 1 differs visibly (nubs vs a ridge).
- So every "vs a" above compares within one job. Differences under ~3 % are
  within this noise.

**Not tried / next.**
- Running the floor at the end of the fit as well. Thin links come back in
  the extension and the final polish, and on the synthetic tests the floor
  never fired after the first refine.
- A floor enforced inside the refine (lower bound on the log radii).
- Pinning GPU fits to one host for sweeps.

**Checks.** `tests/local-thickness.test.ts` covers:
- `thinClosedLinks`: thin links on the body are picked and a free-standing
  rod is not; a mirrored partner goes with its link; a lower floor picks
  nothing.
- A thin free-standing part is kept under `initMinThickness`.
- `initMinThickness: 0` is bit-identical to the default.

`npm test` and `npm run typecheck` pass.

**Unverified:**
- The browser app (the options are not in the UI).
- A synthetic fixture where the init floor actually fires: it fires on
  suzanne / teapot / bunny in the sweeps (56 stage messages), but in none of
  the small synthetic targets tried.


## 2026-11-30: normal-aware polish and feature pass (status)

Goal: recognisable Suzanne features at 24 / 48 primitives (eyes, brow, snout),
fewer lumps, no tiny primitives. Earlier rounds showed the distance error is
~0.2 vox32 everywhere and the remaining error is in the normals (p90 ~47-50
deg), so this round puts the normals into the loss.

**Result:** two opt-in options, **no default change**.
- `normalPolish` adds weight x voxel^2 x mean(1 - n_ref . n_fit) over
  near-surface samples to the existing guarded roughness polish. It is the
  largest metric gain of recent rounds: Chamfer -5 to -11 % on suzanne, -3 to
  -10 % on bunny, -2 to +1 % on teapot, normal p90 1-4 deg lower in every
  cell, no new components at 48^3. At 32^3 it closes the teapot handle into a
  ring where the default leaves a hook, and Suzanne's ears become cupped. But
  roughness rises 5-27 % (neck rings, bumpier brows). The Suzanne face is more
  defined, not clearly better: the brow bumps stay bumps and there are no
  eyes. It fails "Suzanne looks clearly better", so it stays opt-in. It is the
  best default candidate so far if the user prefers definition over
  smoothness; `normalPolish: 1` gives about half the gain for about a third of
  the roughness rise.
- `featurePass` (`src/fit/feature-pass.ts`) clusters the samples whose fit
  normal is off by more than 35 deg (one side of the mirror plane). It seeds a
  torus, an ellipsoid bump and an ellipsoid cut there (a mirrored pair off the
  plane, minimum radius 1.5 voxels), fits only the new links with distance +
  normal + roughness terms, and keeps the best candidate if the normal loss
  drops >= 3 %, the distance loss rises <= 3 %, the probe roughness rises
  <= 5 % and the polish guards pass. Then it polishes again. On top of
  normalPolish 3 it adds little (suzanne-48 a further -2.4 %, teapot-48
  components 2.0 -> 1.3) at 1.5-4x the fit time. With `featureReserve`
  (budget held back for it) it is worse: +12-14 % Chamfer at budget 16, and a
  lumpy suzanne at 24.

**Why there are still no eyes.** `scripts/fit-residual-map.ts --normal`
paints the normal error on the mesh. After the polish the error sits on the
eye-ring rims, the underside of the brow and the ear rims, in bands about one
vox32 wide; the eye centres agree. At 32^3 these rims are sub-voxel, and
matching them needs primitives thinner than the 1.5-voxel floor, which is the
"tiny primitives" look the user does not want. The feature pass's torus
pairs land on the eye rings (in the suzanne-48 pilot they turned the two brow
nubs into one brow arc), but they cannot make an eyeball inside a ring at
this size.

**The unmasked feature refine broke the teapot.** The first version refined
the whole tree with the normal term after seeding. Suzanne-48 Chamfer went
-12 %, but on teapot-48 the handle was cut and the knob floated, and the
32^3 component guard did not catch it. Now only the new links move, and the
polish that follows uses the usual thin-size and cut masks and guards. With
the normal term on, the component guard runs on a grid of at least 64^3
(`POLISH_GUARD_MIN_RES`), because the normal term sharpens junctions such as
a bunny's ear base: bunny-48 seed 3 at 32^3 went from 1 to 2 significant
components under np3 on studio.

**Variants** (`scripts/fit-smooth-look.ts`):
- a: the default
- np1 / np3: `normalPolish` 1 / 3
- np3k0: np3 with `roughnessPolishKeepThin: 0`
- fp4: np3 + `featurePass: 4`
- fp4r: fp4 + `featureReserve: 4`

Means of seeds 1-3, units vox32, "vs a" against the default from the same run.

normalPolish, 32^3 (queue job 115409, studio):

| mesh | budget | variant | prims | time s | Chamfer | vs a | per seed | Haus | normal p90 | rough | comps |
|---|---|---|---|---|---|---|---|---|---|---|---|
| suzanne | 16 | a | 15.0 | 3.9 | 0.196±0.005 | +0.0% | 0.198 / 0.201 / 0.190 | 1.47 | 51.0 | 0.077 | 1.0 |
| suzanne | 16 | np1 | 15.0 | 4.8 | 0.186±0.001 | -5.3% | 0.185 / 0.188 / 0.185 | 1.43 | 49.7 | 0.081 | 1.0 |
| suzanne | 16 | np3 | 15.0 | 4.9 | 0.181±0.001 | -7.8% | 0.181 / 0.180 / 0.182 | 1.44 | 48.8 | 0.087 | 1.0 |
| suzanne | 16 | np3k0 | 15.0 | 5.0 | 0.179±0.002 | -9.0% | 0.182 / 0.176 / 0.178 | 1.41 | 48.5 | 0.087 | 1.0 |
| suzanne | 24 | a | 21.3 | 6.0 | 0.181±0.003 | +0.0% | 0.177 / 0.183 / 0.183 | 1.44 | 50.3 | 0.077 | 1.0 |
| suzanne | 24 | np1 | 21.3 | 7.4 | 0.169±0.003 | -6.4% | 0.166 / 0.173 / 0.169 | 1.45 | 49.3 | 0.085 | 1.0 |
| suzanne | 24 | np3 | 21.3 | 7.8 | 0.162±0.005 | -10.7% | 0.156 / 0.168 / 0.161 | 1.54 | 48.2 | 0.098 | 1.0 |
| suzanne | 24 | np3k0 | 21.3 | 7.9 | 0.159±0.004 | -12.3% | 0.153 / 0.164 / 0.159 | 1.50 | 47.8 | 0.100 | 1.0 |
| suzanne | 48 | a | 32.3 | 8.7 | 0.177±0.001 | +0.0% | 0.177 / 0.178 / 0.175 | 1.23 | 49.8 | 0.090 | 1.0 |
| suzanne | 48 | np1 | 32.3 | 9.9 | 0.163±0.002 | -7.7% | 0.163 / 0.161 / 0.165 | 1.32 | 48.2 | 0.098 | 1.0 |
| suzanne | 48 | np3 | 32.3 | 10.7 | 0.157±0.002 | -11.3% | 0.155 / 0.156 / 0.159 | 1.31 | 47.2 | 0.113 | 1.0 |
| suzanne | 48 | np3k0 | 32.3 | 10.7 | 0.155±0.000 | -12.5% | 0.154 / 0.155 / 0.155 | 1.18 | 46.2 | 0.116 | 1.0 |
| bunny | 16 | a | 16.0 | 4.6 | 0.199±0.000 | +0.0% | 0.199 / 0.198 / 0.199 | 1.86 | 39.1 | 0.065 | 2.0 |
| bunny | 16 | np1 | 16.0 | 5.7 | 0.194±0.000 | -2.5% | 0.194 / 0.193 / 0.194 | 1.79 | 38.6 | 0.072 | 2.0 |
| bunny | 16 | np3 | 16.0 | 5.7 | 0.190±0.004 | -4.4% | 0.194 / 0.184 / 0.192 | 1.70 | 36.8 | 0.072 | 2.0 |
| bunny | 16 | np3k0 | 16.0 | 4.8 | 0.189±0.003 | -4.7% | 0.189 / 0.193 / 0.186 | 1.78 | 37.2 | 0.079 | 2.0 |
| bunny | 24 | a | 23.0 | 6.9 | 0.171±0.005 | +0.0% | 0.169 / 0.165 / 0.178 | 1.64 | 35.0 | 0.069 | 1.7 |
| bunny | 24 | np1 | 23.0 | 7.9 | 0.165±0.006 | -3.3% | 0.163 / 0.159 / 0.173 | 1.63 | 34.1 | 0.074 | 1.7 |
| bunny | 24 | np3 | 23.0 | 8.2 | 0.162±0.005 | -4.9% | 0.160 / 0.158 / 0.169 | 1.63 | 33.2 | 0.086 | 1.7 |
| bunny | 24 | np3k0 | 23.0 | 7.8 | 0.159±0.007 | -6.6% | 0.158 / 0.152 / 0.168 | 1.64 | 32.5 | 0.087 | 1.7 |
| bunny | 48 | a | 33.3 | 13.6 | 0.152±0.005 | +0.0% | 0.148 / 0.160 / 0.149 | 1.62 | 33.2 | 0.077 | 1.3 |
| bunny | 48 | np1 | 33.3 | 15.3 | 0.142±0.008 | -6.6% | 0.137 / 0.153 / 0.137 | 1.64 | 31.8 | 0.092 | 1.7 |
| bunny | 48 | np3 | 33.3 | 16.1 | 0.142±0.008 | -6.8% | 0.136 / 0.153 / 0.137 | 1.64 | 31.4 | 0.100 | 1.7 |
| bunny | 48 | np3k0 | 33.3 | 16.2 | 0.137±0.009 | -10.1% | 0.127 / 0.149 / 0.135 | 1.61 | 29.6 | 0.096 | 1.0 |
| teapot | 16 | a | 15.0 | 4.8 | 0.127±0.005 | +0.0% | 0.134 / 0.124 / 0.124 | 1.49 | 37.5 | 0.047 | 1.0 |
| teapot | 16 | np1 | 15.0 | 5.8 | 0.126±0.005 | -1.0% | 0.133 / 0.123 / 0.122 | 1.37 | 34.6 | 0.047 | 1.0 |
| teapot | 16 | np3 | 15.0 | 5.7 | 0.124±0.007 | -2.4% | 0.134 / 0.123 / 0.116 | 1.41 | 34.0 | 0.052 | 1.0 |
| teapot | 16 | np3k0 | 15.0 | 6.0 | 0.121±0.006 | -4.7% | 0.129 / 0.120 / 0.115 | 1.49 | 32.3 | 0.048 | 1.3 |
| teapot | 24 | a | 21.7 | 6.6 | 0.114±0.006 | +0.0% | 0.111 / 0.122 / 0.109 | 1.58 | 39.3 | 0.047 | 2.0 |
| teapot | 24 | np1 | 21.7 | 7.4 | 0.111±0.009 | -2.9% | 0.105 / 0.123 / 0.104 | 1.45 | 37.5 | 0.048 | 1.7 |
| teapot | 24 | np3 | 21.7 | 7.0 | 0.112±0.009 | -1.8% | 0.107 / 0.125 / 0.104 | 1.23 | 35.8 | 0.050 | 1.3 |
| teapot | 24 | np3k0 | 21.7 | 7.1 | 0.106±0.009 | -7.0% | 0.100 / 0.119 / 0.099 | 1.27 | 35.2 | 0.051 | 2.0 |
| teapot | 48 | a | 24.7 | 7.9 | 0.109±0.005 | +0.0% | 0.109 / 0.115 / 0.102 | 1.32 | 37.9 | 0.050 | 2.0 |
| teapot | 48 | np1 | 24.7 | 9.2 | 0.106±0.007 | -2.1% | 0.105 / 0.116 / 0.098 | 1.25 | 36.4 | 0.052 | 2.3 |
| teapot | 48 | np3 | 24.7 | 8.3 | 0.109±0.009 | +0.6% | 0.109 / 0.121 / 0.098 | 1.14 | 35.2 | 0.054 | 1.7 |
| teapot | 48 | np3k0 | 24.7 | 9.4 | 0.101±0.005 | -6.7% | 0.102 / 0.107 / 0.095 | 1.24 | 32.3 | 0.055 | 2.3 |

normalPolish, 48^3 (queue job 115410, studio):

| mesh | budget | variant | prims | time s | Chamfer | vs a | per seed | Haus | normal p90 | rough | comps |
|---|---|---|---|---|---|---|---|---|---|---|---|
| suzanne | 16 | a | 15.7 | 2.6 | 0.180±0.003 | +0.0% | 0.179 / 0.184 / 0.178 | 1.62 | 49.8 | 0.095 | 1.0 |
| suzanne | 16 | np1 | 15.7 | 3.1 | 0.175±0.002 | -3.1% | 0.172 / 0.178 / 0.174 | 1.62 | 48.6 | 0.096 | 1.0 |
| suzanne | 16 | np3 | 15.7 | 3.3 | 0.170±0.002 | -5.5% | 0.168 / 0.171 / 0.172 | 1.59 | 47.7 | 0.100 | 1.0 |
| suzanne | 16 | np3k0 | 15.7 | 3.3 | 0.169±0.002 | -6.3% | 0.166 / 0.170 / 0.171 | 1.59 | 47.5 | 0.103 | 1.0 |
| suzanne | 24 | a | 22.3 | 4.1 | 0.162±0.009 | +0.0% | 0.155 / 0.157 / 0.175 | 1.38 | 48.4 | 0.096 | 1.0 |
| suzanne | 24 | np1 | 22.3 | 4.9 | 0.158±0.008 | -2.9% | 0.153 / 0.151 / 0.169 | 1.36 | 47.2 | 0.100 | 1.0 |
| suzanne | 24 | np3 | 22.3 | 4.6 | 0.154±0.009 | -5.3% | 0.148 / 0.147 / 0.166 | 1.26 | 46.6 | 0.106 | 1.0 |
| suzanne | 24 | np3k0 | 22.3 | 4.6 | 0.151±0.008 | -6.8% | 0.146 / 0.145 / 0.163 | 1.22 | 46.5 | 0.109 | 1.0 |
| suzanne | 48 | a | 34.0 | 6.2 | 0.146±0.004 | +0.0% | 0.149 / 0.150 / 0.140 | 1.08 | 47.0 | 0.105 | 1.0 |
| suzanne | 48 | np1 | 34.0 | 7.4 | 0.141±0.005 | -3.6% | 0.144 / 0.145 / 0.134 | 1.07 | 46.0 | 0.112 | 1.0 |
| suzanne | 48 | np3 | 34.0 | 7.4 | 0.137±0.005 | -6.2% | 0.140 / 0.142 / 0.130 | 1.03 | 45.2 | 0.121 | 1.0 |
| suzanne | 48 | np3k0 | 34.0 | 7.6 | 0.136±0.005 | -7.3% | 0.139 / 0.140 / 0.128 | 1.08 | 44.7 | 0.120 | 1.0 |
| bunny | 16 | a | 16.0 | 2.6 | 0.199±0.003 | +0.0% | 0.202 / 0.201 / 0.195 | 1.76 | 39.8 | 0.064 | 1.3 |
| bunny | 16 | np1 | 16.0 | 3.6 | 0.193±0.001 | -3.2% | 0.194 / 0.194 / 0.191 | 1.69 | 38.6 | 0.063 | 1.3 |
| bunny | 16 | np3 | 16.0 | 3.7 | 0.193±0.005 | -3.2% | 0.193 / 0.199 / 0.187 | 1.74 | 38.2 | 0.067 | 1.3 |
| bunny | 16 | np3k0 | 16.0 | 3.9 | 0.191±0.006 | -4.0% | 0.189 / 0.199 / 0.186 | 1.70 | 38.1 | 0.067 | 1.3 |
| bunny | 24 | a | 24.0 | 4.5 | 0.161±0.004 | +0.0% | 0.161 / 0.156 / 0.165 | 1.64 | 34.6 | 0.076 | 1.3 |
| bunny | 24 | np1 | 24.0 | 5.4 | 0.156±0.003 | -2.7% | 0.156 / 0.153 / 0.160 | 1.65 | 33.3 | 0.079 | 1.3 |
| bunny | 24 | np3 | 24.0 | 5.6 | 0.154±0.002 | -3.9% | 0.156 / 0.152 / 0.155 | 1.66 | 32.4 | 0.086 | 1.3 |
| bunny | 24 | np3k0 | 24.0 | 5.5 | 0.153±0.001 | -4.8% | 0.153 / 0.152 / 0.154 | 1.63 | 32.1 | 0.088 | 1.3 |
| bunny | 48 | a | 43.7 | 11.0 | 0.128±0.003 | +0.0% | 0.125 / 0.127 / 0.132 | 1.64 | 28.7 | 0.102 | 1.0 |
| bunny | 48 | np1 | 43.7 | 12.6 | 0.122±0.002 | -4.9% | 0.119 / 0.121 / 0.125 | 1.64 | 26.9 | 0.106 | 1.0 |
| bunny | 48 | np3 | 43.7 | 12.8 | 0.119±0.004 | -7.0% | 0.115 / 0.117 / 0.125 | 1.63 | 26.2 | 0.115 | 1.0 |
| bunny | 48 | np3k0 | 43.7 | 12.8 | 0.117±0.004 | -8.6% | 0.114 / 0.115 / 0.122 | 1.64 | 25.8 | 0.116 | 1.0 |
| teapot | 16 | a | 15.7 | 3.1 | 0.112±0.004 | +0.0% | 0.117 / 0.109 / 0.109 | 1.47 | 34.9 | 0.047 | 1.3 |
| teapot | 16 | np1 | 15.7 | 3.6 | 0.110±0.003 | -1.5% | 0.114 / 0.108 / 0.108 | 1.45 | 33.7 | 0.046 | 1.7 |
| teapot | 16 | np3 | 15.7 | 3.6 | 0.111±0.003 | -0.6% | 0.115 / 0.110 / 0.108 | 1.49 | 32.8 | 0.044 | 1.3 |
| teapot | 16 | np3k0 | 15.7 | 3.6 | 0.109±0.004 | -2.7% | 0.114 / 0.105 / 0.107 | 1.52 | 32.2 | 0.044 | 1.7 |
| teapot | 24 | a | 21.3 | 4.3 | 0.097±0.001 | +0.0% | 0.098 / 0.098 / 0.096 | 1.41 | 34.5 | 0.058 | 1.0 |
| teapot | 24 | np1 | 21.3 | 5.1 | 0.097±0.001 | -0.3% | 0.097 / 0.098 / 0.096 | 1.31 | 33.4 | 0.052 | 1.0 |
| teapot | 24 | np3 | 21.3 | 4.5 | 0.099±0.000 | +1.4% | 0.099 / 0.099 / 0.098 | 1.28 | 32.8 | 0.054 | 1.0 |
| teapot | 24 | np3k0 | 21.3 | 4.9 | 0.096±0.000 | -1.0% | 0.096 / 0.097 / 0.096 | 1.40 | 33.1 | 0.058 | 2.0 |
| teapot | 48 | a | 35.3 | 6.5 | 0.094±0.003 | +0.0% | 0.097 / 0.094 / 0.090 | 1.35 | 32.6 | 0.063 | 1.7 |
| teapot | 48 | np1 | 35.3 | 7.6 | 0.093±0.002 | -1.1% | 0.095 / 0.093 / 0.090 | 1.25 | 31.2 | 0.061 | 1.7 |
| teapot | 48 | np3 | 35.3 | 7.6 | 0.093±0.003 | -0.4% | 0.097 / 0.093 / 0.090 | 1.26 | 30.9 | 0.063 | 1.7 |
| teapot | 48 | np3k0 | 35.3 | 7.8 | 0.093±0.002 | -1.1% | 0.096 / 0.092 / 0.090 | 1.30 | 30.8 | 0.062 | 1.7 |

Feature pass, 32^3 (local laptop under Dawn; a and np3 rerun here, so compare within this table):

| mesh | budget | variant | prims | time s | Chamfer | vs a | per seed | Haus | normal p90 | rough | comps |
|---|---|---|---|---|---|---|---|---|---|---|---|
| suzanne | 16 | a | 15.0 | 3.4 | 0.194±0.006 | +0.0% | 0.198 / 0.198 / 0.186 | 1.39 | 52.3 | 0.083 | 1.0 |
| suzanne | 16 | np3 | 15.0 | 4.3 | 0.180±0.000 | -7.0% | 0.181 / 0.180 / 0.180 | 1.39 | 49.9 | 0.093 | 1.0 |
| suzanne | 16 | fp4 | 15.7 | 8.2 | 0.180±0.001 | -7.2% | 0.181 / 0.179 / 0.180 | 1.46 | 49.6 | 0.093 | 1.0 |
| suzanne | 16 | fp4r | 13.3 | 21.4 | 0.220±0.018 | +13.6% | 0.243 / 0.198 / 0.220 | 2.00 | 59.9 | 0.092 | 1.0 |
| suzanne | 24 | a | 22.0 | 5.8 | 0.185±0.001 | +0.0% | 0.185 / 0.183 / 0.186 | 1.53 | 49.6 | 0.076 | 1.0 |
| suzanne | 24 | np3 | 22.0 | 6.5 | 0.168±0.000 | -8.8% | 0.168 / 0.168 / 0.169 | 1.63 | 47.7 | 0.094 | 1.0 |
| suzanne | 24 | fp4 | 22.0 | 9.3 | 0.168±0.000 | -8.8% | 0.168 / 0.168 / 0.169 | 1.63 | 47.7 | 0.094 | 1.0 |
| suzanne | 24 | fp4r | 23.3 | 35.1 | 0.158±0.006 | -14.3% | 0.152 / 0.156 / 0.167 | 1.54 | 47.3 | 0.103 | 1.0 |
| suzanne | 48 | a | 30.0 | 8.4 | 0.180±0.005 | +0.0% | 0.187 / 0.177 / 0.177 | 1.40 | 49.5 | 0.085 | 1.0 |
| suzanne | 48 | np3 | 30.0 | 9.5 | 0.162±0.006 | -10.2% | 0.170 / 0.156 / 0.160 | 1.28 | 47.0 | 0.102 | 1.0 |
| suzanne | 48 | fp4 | 30.7 | 19.6 | 0.158±0.002 | -12.6% | 0.157 / 0.156 / 0.160 | 1.24 | 46.8 | 0.104 | 1.0 |
| suzanne | 48 | fp4r | 30.7 | 19.5 | 0.158±0.002 | -12.6% | 0.157 / 0.156 / 0.160 | 1.24 | 46.8 | 0.104 | 1.0 |
| bunny | 16 | a | 16.0 | 3.9 | 0.197±0.001 | +0.0% | 0.195 / 0.198 / 0.198 | 1.85 | 39.4 | 0.065 | 2.0 |
| bunny | 16 | np3 | 16.0 | 4.7 | 0.190±0.004 | -3.4% | 0.194 / 0.185 / 0.192 | 1.71 | 37.2 | 0.072 | 2.0 |
| bunny | 16 | fp4 | 16.0 | 4.8 | 0.190±0.004 | -3.4% | 0.194 / 0.185 / 0.192 | 1.71 | 37.2 | 0.072 | 2.0 |
| bunny | 16 | fp4r | 14.0 | 29.4 | 0.206±0.007 | +4.6% | 0.209 / 0.213 / 0.196 | 1.84 | 38.1 | 0.076 | 1.0 |
| bunny | 24 | a | 23.0 | 6.4 | 0.168±0.007 | +0.0% | 0.167 / 0.160 / 0.178 | 1.64 | 34.6 | 0.067 | 1.7 |
| bunny | 24 | np3 | 23.0 | 7.1 | 0.158±0.009 | -5.9% | 0.158 / 0.148 / 0.169 | 1.63 | 32.5 | 0.083 | 1.7 |
| bunny | 24 | fp4 | 23.3 | 11.2 | 0.156±0.006 | -7.1% | 0.158 / 0.148 / 0.163 | 1.63 | 32.2 | 0.086 | 1.3 |
| bunny | 24 | fp4r | 22.0 | 39.6 | 0.159±0.005 | -5.7% | 0.154 / 0.165 / 0.157 | 1.63 | 32.7 | 0.087 | 1.0 |
| bunny | 48 | a | 37.7 | 15.4 | 0.144±0.011 | +0.0% | 0.130 / 0.157 / 0.145 | 1.64 | 31.0 | 0.078 | 1.0 |
| bunny | 48 | np3 | 37.7 | 17.0 | 0.131±0.012 | -9.0% | 0.116 / 0.145 / 0.132 | 1.64 | 27.8 | 0.093 | 1.0 |
| bunny | 48 | fp4 | 38.3 | 26.4 | 0.129±0.010 | -10.4% | 0.116 / 0.139 / 0.132 | 1.64 | 27.5 | 0.094 | 1.0 |
| bunny | 48 | fp4r | 37.0 | 25.8 | 0.133±0.005 | -7.6% | 0.128 / 0.139 / 0.132 | 1.63 | 28.0 | 0.095 | 1.3 |
| teapot | 16 | a | 15.3 | 4.0 | 0.124±0.001 | +0.0% | 0.125 / 0.124 / 0.123 | 1.42 | 36.7 | 0.047 | 1.0 |
| teapot | 16 | np3 | 15.3 | 4.3 | 0.124±0.002 | -0.3% | 0.122 / 0.123 / 0.126 | 1.32 | 32.9 | 0.050 | 1.0 |
| teapot | 16 | fp4 | 15.3 | 4.3 | 0.124±0.002 | -0.3% | 0.122 / 0.123 / 0.126 | 1.32 | 32.9 | 0.050 | 1.0 |
| teapot | 16 | fp4r | 13.7 | 27.8 | 0.139±0.001 | +12.4% | 0.138 / 0.139 / 0.141 | 1.90 | 38.9 | 0.050 | 1.3 |
| teapot | 24 | a | 21.3 | 7.4 | 0.110±0.006 | +0.0% | 0.108 / 0.118 / 0.103 | 1.48 | 38.7 | 0.048 | 1.7 |
| teapot | 24 | np3 | 21.3 | 9.5 | 0.107±0.007 | -2.4% | 0.106 / 0.116 / 0.099 | 1.43 | 34.3 | 0.055 | 1.7 |
| teapot | 24 | fp4 | 21.3 | 18.7 | 0.107±0.007 | -2.4% | 0.106 / 0.116 / 0.099 | 1.43 | 34.3 | 0.055 | 1.7 |
| teapot | 24 | fp4r | 20.7 | 23.5 | 0.105±0.004 | -4.6% | 0.108 / 0.107 / 0.099 | 1.53 | 32.9 | 0.051 | 1.7 |
| teapot | 48 | a | 25.0 | 8.3 | 0.109±0.006 | +0.0% | 0.111 / 0.115 / 0.101 | 1.31 | 36.9 | 0.049 | 2.0 |
| teapot | 48 | np3 | 25.0 | 9.0 | 0.109±0.010 | +0.0% | 0.109 / 0.121 / 0.097 | 1.31 | 35.4 | 0.054 | 2.0 |
| teapot | 48 | fp4 | 26.3 | 36.6 | 0.108±0.009 | -0.9% | 0.109 / 0.118 / 0.097 | 1.31 | 34.6 | 0.059 | 1.3 |
| teapot | 48 | fp4r | 26.3 | 40.1 | 0.108±0.009 | -0.9% | 0.109 / 0.118 / 0.097 | 1.31 | 34.6 | 0.059 | 1.3 |

**Reading the stills** (`build/gorgeous/`):
- Suzanne:
  - np3 gives more defined brow and cheek forms and cupped ears.
  - The brow nubs (32^3) and horns (48^3) remain, the neck gets rings, and
    there are no eyes.
  - np3k0 is slightly better on Chamfer, but it floats the teapot knob
    (32^3, budget 24), so the thin-size mask stays.
  - fp4 at budget 48 turns the brow nubs into one brow arc on some seeds.
  - fp4r at budget 24 is lumpy (extra small bumps): rejected.
- Teapot at 32^3: np3 closes the handle at budgets 24 and 48 (the default
  leaves an open hook).
- Bunny: np3 gives a sharper haunch and head. One studio seed (b48 s3)
  thinned an ear base into a second component; this is why the guard grid
  is now finer.
- Hosts differ again: the local suzanne-24 default is 0.185 vs 0.181 on
  studio, and the seed-1 looks differ (nubs vs bulges). Seeds spread 1-8 %.

**Not done: (a) radius lower bound in the refine, (d) budget use.**
- (a): the normal map puts the missing detail below the thickness floor, so
  a hard floor would remove feature detail, not add it.
- (d): budget 48 stops at 25-35 primitives because the extension's 0.3 %
  per primitive gain test sees no distance gain. The feature pass is the
  normal-error-driven way to use the rest of the budget, and its gain was
  small.

**Checks.** `tests/fit-feature-pass.test.ts` covers:
- per-sample normal angles: ~0 on the target, large near missing bumps
- clusters on the kept side of the mirror plane, with the right normal
- candidates above the minimum radius
- a feature pass on a ball with two bumps: it adds one mirrored pair that
  lowers the normal loss, with the first link frozen
- room 0 or a failing guard returns the start unchanged
- normalPolish 0 and featurePass 0 are bit-identical to the default
- normalPolish lowers the normal loss
- featurePass stays within the budget

The normal term's gradient against finite differences is covered by
`tests/fit-normal-loss.test.ts`. `npm test` (618 pass) and
`npm run typecheck` pass.

**Unverified.**
- The browser app: the options are not in the UI. The polish runs on the CPU
  and adds about 1 s per fit; the feature pass adds 5-30 s.
- The 64^3 guard was added after the queue sweeps, and part-way through the
  local feature-pass sweep, so the later cells of that sweep (bunny, teapot)
  ran with it. It can only reject a polish.
