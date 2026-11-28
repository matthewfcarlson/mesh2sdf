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
