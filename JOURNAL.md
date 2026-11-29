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
