# Project journal

Dated notes on what went wrong, what the user did not like, and what we learned. Add an entry whenever something fails, a result disappoints, or the user pushes back, so the same mistake is not repeated. `RESEARCH.md` holds the benchmark tables; this file holds the judgement calls.

## 2026-11-28 / 29: scaling to 100+ primitives, shaders, fly-in, videos

### What the user did not like
- **3 primitives for Suzanne** ("Surely Suzanne should be more than 3 primitives"). Early greedy fits stopped far too early.
- **Blobby fits with no normals.** Led to the normal-aware proposals and normal loss.
- **Boxes stuck on the surface.** At 24-100 primitives the hard boxes read as blocky plates ("the cubes really don't do us many favors").
- **The 100- and 200-primitive Suzanne videos** (second batch, smooth defaults): the final model is lumpy and does not read as Suzanne. Floating cylinders on the brow, a neck-like blob under the chin, plates or odd ears, and too many tiny primitives that read as noise. The per-primitive rainbow colours also make the end result look like a patchwork. Lesson: more primitives lowered Chamfer (suzanne 128: 0.106 vs 0.157 at 24) but did NOT look better. Chamfer, Hausdorff and mean normal error do not measure "looks clean"; the user wants fewer, larger, cleaner shapes and a penalty for lumpiness where the mesh has none.
- **Fly-in frame 0** still shows the soft ground shadow of off-screen primitives.
- **The laptop was overloaded** (load average 31-60) by parallel agents and Chrome. Fixes: no Chrome for tests (standing rule), one agent at a time, git worktrees for agents, heavy jobs through the job queue.
- **Asking to push after being told to.** The user had approved pushes several times and said "Why do you need to ask whether to push? You already committed." Push verified commits without asking (saved to memory).
- **Opus for a scripting task.** The first video render did not need Opus. Match the model to the task (Sonnet or Haiku for scripting and experiments, Opus for changes to the search algorithm).

### What went wrong (process)
- **I stated GPU benchmarks had not come back; they had.** The results were already in `RESEARCH.md`. Check the record before saying something is missing.
- **Queue starvation.** Our jobs run at priority -10 and mac2's and studio's single GPU slots were held by other projects' jobs for 4-5 hours, so GPU jobs never started. `studio` also had no Node until 2026-11-29 (installed to `~/.local`), so jobs routed there failed or waited 2 h. When the queue is starved, run one GPU process locally under Node + Dawn instead of waiting.
- **Stale agent reports.** A finished-but-"waiting" agent re-sent the same blocked report many times, waking the lead each time. Stop such agents (`TaskStop`) instead of ignoring them.
- **Agents edited files after being committed.** The fit agent resumed on a queue result and changed `CHAIN_MIN_LINKS` and a test after its files were committed. Commit by path and re-check `git status` before the next step.
- **Shared working tree.** Partial uncommitted work from stopped agents sat in the main tree for hours. Worktrees plus committing each finished task by path avoids this.
- **First video batch bugs:** the debug hit image was encoded instead of shaded frames (`debugHits` must be cleared explicitly; `setStyle` merges), the default start azimuth ended on the back of the head, and the GPU queue run first went to a host without Node.

### What we learned
- Grid resolution was not the cap on fit quality; far-field weighting was (default `farWeight` 0.1).
- Annealing gains are small (off by default).
- About a quarter of a 100-primitive fit is dead, and subtracts are dead about twice as often as unions (later unions refill earlier cuts). Removal and swap moves are on above 24 primitives.
- The smooth look (rounded boxes, smooth-only extension, wider blends) lowers Chamfer slightly, is ~3x faster and removes hard boxes, but teapot Chamfer got ~15% worse (seed dependent).
- Culled raymarching makes 300 primitives render in ~8.5 ms (vs ~650 ms raw); compiled shaders are 21-62x faster than the interpreter.
- The on-screen "RMS ... vox" readout is a full-grid number and reads worse for hybrid sampling than surface Chamfer would.
- Surface samples are area-uniform, so small high-curvature features (ear rims, brow, nostrils) get few samples relative to large flat faces. Not yet measured as the cause of the lumpiness; next experiment is residual- and curvature-driven importance sampling.

### Still unverified (needs a browser, which we do not use)
Folded tree view, fly-in controls, export buttons, recording, on-page frame rates, the Shadertoy GLSL (no GLSL compiler available), and how the 4096-wide exported HTML pages behave.

## 2026-11-29 (later): clean fits at 16-48 primitives, and papers to read

### What we did and what we saw
- Built quality measures that go beyond Chamfer (`evaluateQuality` in `src/fit/dense-eval.ts`): precision and recall Chamfer, normal p90, connected components, curvature roughness (excess over the mesh where the mesh is smooth), mirror asymmetry, 8-view silhouette/depth/normal error. **Roughness was the best single match to the eye**; component count flags floating pieces; Chamfer, depth error and silhouette error did not (at 32-48 the old default had the best Chamfer while looking worst).
- The big lever was **algorithmic initialisation**, not search: k-means of the interior voxels on one side of the mirror plane into ~18 ellipsoids (`init: 'ellipsoids'`), mirrored. That gives a round cranium and two real ears immediately. Recipe is the default for budgets 16-48 (`clean: false` to turn off); see `RESEARCH.md`.
- Still not good: at 16-24 the head and ears read as Suzanne, but the eyes and snout are soft blobs and the neck is lumpy; at 32-48 eyeballs and a knobby chin come back and Chamfer is worse (18% on one seed); thin tips (ear rims, teapot spout) are missed so Hausdorff is worse; teapot handle opens up; small features can come out one-sided because refines do not tie mirrored pairs.
- Not tried yet: tied (exactly symmetric) pair parameters, roughness inside the Adam loss, curvature/residual importance sampling, genetic/memetic search, budgets 12-15.
- The app fits at 32^3 or coarser, so `minPrimitiveSize: 2` voxels is 1.5x larger in world units there; browser app unchecked.

### Papers and prior art found (web search snippets only; full papers not read)
Curvature and error-driven sampling (the user's idea: sample where the normal changes fast, not only by area; the derivative of the normal is the shape operator / curvature):
- Novello et al., *Exploring Differential Geometry in Neural Implicits* (arXiv 2201.09263): uniform batch sampling picks mostly smooth points; sample by curvature (shape operator known at sample points). https://ar5iv.labs.arxiv.org/html/2201.09263
- Sang et al., *Enhancing Surface Neural Implicits with Curvature-Guided Sampling and Uncertainty-Augmented Representations* (arXiv 2306.02099): estimates mean curvature from depth images to guide sampling; cites earlier work grouping points by |k1|+|k2|. https://arxiv.org/html/2306.02099v4
- Miao et al., adaptive curvature-aware point sampling with an isophotic error metric (SMI 2009). https://www.ics.uci.edu/~gopi/PAPERS/SMI09.pdf
- Diaz-Gutierrez and Gopi, feature-preserving mesh sampling via the Gaussian sphere (CGI 2009). https://files.ifi.uzh.ch/vmml/SummerSeminars2010/PaperWriting/papers/CGI09.pdf
- Error-aware sampling in adaptive shells for neural surface reconstruction (IJCAI 2024; ray sampling, not surface points). https://ijcai.org/proceedings/2024/0153.pdf
- Result cited in that literature: sample count for shape approximation scales with the integral of |Gaussian curvature|.

Few smooth primitives (closest to what we do):
- Thiery, Guy, Boubekeur, *Sphere-Meshes* (spherical quadric error metric, medial axis transform). https://www.telecom-paristech.fr/~boubek/papers/SphereMeshes/SphereMeshes.pdf
- Simari, approximating dense meshes with few ellipsoids; notes ellipsoids cannot represent saddle regions. https://www.cs.princeton.edu/courses/archive/spring11/cos598A/pdfs/Simari05.pdf
- *Residual Primitive Fitting of 3D Shapes with SuperFrusta* (arXiv 2512.09201): smooth union applied recursively over primitives, close to our chain. https://arxiv.org/pdf/2512.09201
- Superquadric decomposition work (Light-SQ, geometric-aware inlier refinement, arXiv 2609.35725) reports the same failure modes we saw: overlap and fragmentation. Armadillo as a smooth union of 18 superquadric SDFs.
- *Medial Skeletal Diagram* (arXiv 2310.09395): local enveloping primitives on medial elements, expansion vs smoothness weight. https://arxiv.org/pdf/2310.09395

Next experiment this suggests: hybrid sample density = a * area + b * area * |mean curvature| + c * current residual, weighted by 1/density so the loss stays unbiased; and a curvature prior for lumpiness (penalise bumps where the mesh is smooth).

## 2026-11-29 (evening): curvature / residual importance sampling

### What we did and what we saw
- Implemented the user's hybrid sampling idea (density ~ area + curvature + residual, weights 1 / density) as opt-in `sampling` options; see `RESEARCH.md` "hybrid importance sampling". 135 fits (3 meshes x budgets 16 / 24 / 64 x 5 variants x 3 seeds), judged by stills and the quality suite.
- **It moved the samples but did not change the look.** Ear rims got 1.4x, teapot spout / handle 1.3-1.4x their area share, yet suzanne's eyes, snout and neck look the same (soft blobs, path-dependent chin). Unbiased reweighting keeps the expected loss the same, so this was the likely outcome; the gain is only in proposals and variance (Chamfer -5 to -7 % at budget 64 with residual redraws, nothing at 16-24).
- **Biasing the loss toward features** (`importanceBias: 1`) is what changed the teapot: thin spout with its tip, closed handle, Hausdorff -30 %. It did not help suzanne and made the bunny slightly rougher, so it is not a default.
- Surprise: even area-uniform shells under-sample thin / embedded features (suzanne eyes 0.5x, teapot spout 0.7x of their area share) because points owned by another triangle are dropped.
- The dihedral curvature estimate is nearly flat on the scanned bunny (scan noise) and on low-poly suzanne (faceting): a fixed-scale curvature (e.g. SDF Hessian at 1 voxel) would discriminate better; the residual term is more useful on the bunny.
- Process: the roughness probe was first drawn from the importance-sampled set, which would have changed the roughness prior; caught before the runs, killed and restarted the batch. The laptop was at load 16-28 from another project during the runs, so the times are noisy.

### Not tried
- Fixed-scale (Hessian) curvature, feature emphasis only in the proposals (not the loss), larger clamps, redraw only the search subset.

## 2026-11-29 (night): tied mirror pairs

### What worked
- Exact mirror ties (one parameter set per pair, partner by reflection, as a projection inside Adam on CPU and GPU) made suzanne fits at 24 and 48 symmetric and better on Chamfer (-4 / -7 %) and Hausdorff, and faster.

### What did not
- Tying the on-plane primitives to the plane as well broke a budget-16 fit (seed 1): the ears split into floating ellipsoids. Untied, the init's "on-plane" ellipsoids had been drifting sideways to patch features; forced onto the plane they could not. Pairs-only ties at 16-23 avoid it. One seed, so the 16 / 24 split is a judgement call on thin data.
- First version of the tests asserted that the whole smooth chain is exactly symmetric; it is not (polynomial smooth unions are not associative), only the links are. Test fixed to check per link.

### What the user would still dislike
- At 48 the brow comes out as two symmetric horn-like capsules: symmetric now, but still not a clean brow. Eyes and snout are still soft blobs (task 2 looks at sharper kinds).

## 2026-11-29 (night): round cone and rounded cylinder

### What worked
- Two exact kinds (tapered capsule, rounded disc) end to end, CPU and GPU, with Dawn parity on the first try after the CPU tests passed.

### What did not
- They barely change the fits: the clean recipe's ellipsoid init decides the shape and the extension only takes 0-2 of the new kinds at 24 primitives. At 48 the discs let the fit carve eye sockets and ear cups, which lowers Chamfer but adds pieces and roughness: exactly the "more small primitives" look the user dislikes. Kept opt-in.
- Two test expectations were wrong on the first run (the inside comparison against swept spheres had the inequality backwards; a seeded cone's end position was off by its rounding radius). The code was right; the tests were fixed.

### What the user would still dislike
- Suzanne's eyes and snout are still soft ellipsoid blobs; sharper kinds alone do not fix this without an init that proposes them.

## 2026-11-29 (night): hybrid sampling as a default, re-measured

### What happened
- Curvature + residual sampling again lowers Chamfer (-3 to -7 %) at 32 and 64, but at 32 it makes suzanne and the bunny rougher (+11-12 % roughness, bumpier cheeks / chin in the stills) and at 64 the teapot gains nothing while gaining primitives and a floating component. Left off; a test pins it off.
- The 64 numbers matched the earlier run exactly, a useful check that tasks 1 and 2 did not change the large-budget path.

### What the user would dislike
- Chamfer keeps rewarding "more pieces"; the sampling change would have been an easy metric win that looks worse. Judge by roughness and the stills first.

## 2026-11-29 (late night): roughness in the loss, thin-part guards

### What worked
- A residual map (fit distance painted on the mesh) showed that the soft eyes, brow horns and lumpy jaw are not distance errors (all within ~0.2 vox32). They are curvature / normal errors that the loss cannot see. A roughness term in the Adam loss (a final CPU polish) is the first change that smooths the snout crease and the jaw without losing Chamfer on suzanne. With guards it is now the clean-recipe default: roughness -10 to -30 % on every mesh, budget and resolution.

### What failed
- The unguarded polish cut the teapot handle off (components 1.7 -> 2.3), because the roughness prior thins and blends away thin parts. A grid component check could not catch it (the handle is only attached at 128^3). Freezing thin sizes alone did not fix it either; freezing thin sizes and the smooth-cut widths did. The kept version is therefore weaker on suzanne than the unguarded one.
- Banning thin primitives (minPrimitiveThickness) removes the horns and gives eye balls, the best-looking suzanne so far. But it costs 6-10 % Chamfer and at 32^3 turns the teapot handle into a floating blob, so it is opt-in only.
- Existing knobs did not help: wider blends, no subtracts, fewer init clusters, a larger minimum size, torus. Several of them floated the ears.
- The worktree guard refused several multi-line inline commands, and one sweep was killed mid-run to change the guard. Each 81-fit sweep took ~35 min on the laptop.

### What the user would still dislike
- At the app's 32^3 the change is subtle: the brow horns and blob eyes remain in the default, and Chamfer is 3-7 % worse. The budget-48 fit still stops at ~30-45 primitives.


## 2026-11-30: adaptive thickness floor

### What went wrong
- The first idea (allow thin primitives where the mesh's local medial radius is small) could not work: the suzanne brow is a real thin ridge, as thin as the teapot spout in world units, so the horns passed at every setting. A pilot run caught it; measuring per leaf (`scripts/thin-diag.ts`) before more sweeps was the useful step.
- Openness (air on all sides vs a ridge on a body) separates them cleanly and fixes the teapot handle at 32^3, but the remaining Chamfer cost on suzanne (3-7 % at 48^3) and bunny-48 (6.5 %) is the cost of removing the brow capsules themselves. It fails the 3 % rule, so it stays opt-in.
- Thickening rejected candidates instead of dropping them: the refine thinned them straight back into horns; with a guard it recovers Chamfer but makes lumpy brows and floats the teapot knob / handle on some seeds.
- I killed the first full sweep after ~25 minutes when partial results showed the floor ending the suzanne-48 extension early, to add the thicken option; editing the source while a sweep runs would have mixed code versions.
- At 32^3 the suzanne brow nubs come from the ellipsoid init, which the floor does not filter, so the user-visible look at the app's resolution does not change.

### What the user would still dislike
- No default change: the horns are still in the default at 48^3, and at 32^3 the brow nubs remain.

## 2026-11-30 (later): openness floor on the ellipsoid init

### What went wrong
- The plan was to reject, merge or inflate the k-means ellipsoids. That could not work: the raw init ellipsoids are not thin (>= 2.2 voxels on suzanne at 32^3). The first refine thins the brow pair (2.53 -> 1.87 voxels). The floor had to run after that refine instead, and the diagnostic (`scripts/init-thin-diag.ts`) found this before any sweep.
- The unguarded floor detached the teapot handle at 32^3 budget 16 (+18 % Chamfer), because the handle / body junction is thin and closed. A components / p99 guard fixed that, but the guard then rejects every change at 48^3.
- On suzanne the brow bumps were reshaped, not removed. At budget 24 they became a continuous ridge. At budget 48, in one run, they became bigger horn-like bumps. Chamfer is +2.6-3.3 % on suzanne and +6.5 % on bunny-48 at 32^3 (the bunny's front paws go on seed 1).
- The default fit is not reproducible across queue hosts (studio vs mac2: suzanne-24 at 32^3 is 0.181 vs 0.185, and the seed-1 look differs). Comparisons are valid only within one job.
- I could not build a small synthetic target on which the init floor fires, so the unit tests cover the link selection and the defaults, not a triggered fit.

### What the user would still dislike
- No default change again. At 32^3 the brow bumps are still visible, only reshaped, and the opt-in costs about 3-6 % Chamfer on suzanne / bunny.

## 2026-11-30 (later still): fly-in frame 0 shadow, Chamfer readout

### What went wrong
- Frame 0 of the fly-in showed a faint ground shadow: the first piece counts as launched at t=0 but is still off-screen, and its soft shadow lands on the visible ground. `makeFlyInApplier` now renders only the prefix up to the last launched piece that is on screen or has landed (`enteredCount`); frame 0 is a plain empty scene (checked under Dawn).
- The on-page "RMS ... vox" readout said little about the surface. It is replaced by surface Chamfer (`src/fit/surface-chamfer.ts`, reduced sampling, main thread) in the status line and the fit info. The page code is not verified in a browser.

## 2026-11-30 (evening): normals in the polish, feature pass

### What went wrong
- Still no Suzanne eyes. A normal-error map (`fit-residual-map.ts --normal`) shows why: the remaining error is on the eye-ring, brow and ear rims, bands about one vox32 wide. At the app's 32^3 they are sub-voxel, so fitting them needs thin primitives, which is the look the user rejected.
- The normal term in the polish (`normalPolish`) gave the best metrics in several rounds: Chamfer -5 to -11 % on suzanne, normal p90 lower everywhere, and at 32^3 the teapot handle closes into a ring. But it makes fits rougher (+5-27 %): neck rings and bumpier brows. Suzanne is more defined, not clearly better, so it stays opt-in. Chamfer rewarded it again; the stills did not.
- The first feature pass refined the whole tree after seeding. It cut the teapot handle and floated the knob, and the 32^3 component guard missed it. Fixed by moving only the new links. A studio seed also thinned a bunny ear base into a second component under the normal term, so the guard now runs on a grid of at least 64^3.
- I edited the guard while the local feature-pass sweep was running (the same mistake as before: mixed code versions in one sweep). It only affects the later bunny / teapot cells, and the guard can only reject. Noted in `RESEARCH.md`.
- Holding budget back for the feature pass (`featureReserve`) made budget 16 worse by 12-14 % and suzanne-24 lumpy.
- The queue's single GPU slot ran one sweep at a time (~35 min each), so I ran one sweep on the laptop (load ~4-6).

### What the user would still dislike
- No default change. The brow nubs and horns remain, there are no eyeballs, and the opt-in that sharpens features also adds lumps.
