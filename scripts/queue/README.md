# Remote job queue (`mq`)

Heavy mesh2sdf work (real-GPU tests, fit benchmarks and sweeps, offscreen Dawn renders, ffmpeg encodes) can run on the
remote Macs through the shared job queue of `~/git/hulk-ultimate-destruction-decomp` (`tools/jobq.py`). mesh2sdf is a
second submitter to the same queue and daemon, always under `--name mesh2sdf`. Nothing here installs anything on a host
or uses ssh directly. Chrome/Chromium/Playwright are never used.

## Usage

```sh
npm run q:test-gpu                              # whole GPU suite on a gpu host (mac2 or studio), report.json fetched
npm run q:test-gpu -- tests/gpu/rpn.gpu.test.ts # one file
npm run q:bench -- npx vite-node scripts/fit-sampling-bench.ts --out out/bench.json   # any command, --needs any
node scripts/queue/mq.mjs run --needs gpu --slots 2 --limit 3600 --out out -- npx vite-node scripts/bench-fit-gpu.ts

node scripts/queue/mq.mjs submit [opts] -- CMD...   # pack + submit, prints the job id
node scripts/queue/mq.mjs wait ID | result ID | status [--all] | cancel ID... | cancel --all
```

`run`/`submit` options: `--needs any|gpu` (default any), `--slots N` (default 1), `--limit S` wall clock per attempt
(default 900), `--prio N` (default -10, must be < 0), `--attempts N` (default 2), `--host H` (pin a host, for probes),
`--out PATH` (repeatable; repo-relative file or directory the job writes), `--include PATH` (ship a file over the size
limit), `--no-deps` (skip the node_modules cache, e.g. for plain shell commands).

What happens: `git ls-files --cached --others --exclude-standard` (tracked files at their current content, plus
untracked files, honouring .gitignore; skips node_modules, dist, build, .claude, .git, screenshots, symlinks; refuses
files over 3 MB unless named with `--include`) is packed into a deterministic `.tgz`, shipped as the single queue file
`m2s-src.tgz`, unpacked into `<job workspace>/m2s/` and run through `scripts/queue/remote.sh`. Outputs and the job log
are copied to `build/queue-out/ID/` (git-ignored; `job.log` is the log), and `mq run` prints the log tail, host, queue
wait and exit code. It does not check that HEAD is current: you run what is in your working tree.

## Host side (`remote.sh`)

- PATH: jobs get only ssh's system PATH plus the host's `hosts.json` `path`; `remote.sh` adds Homebrew, `/usr/local/bin`,
  `~/.local/bin`, volta, nvm, fnm, n. Override with `M2S_PATH`.
- node_modules: cached per host in `~/hulk-jobs/m2s-cache/<sha256 of package-lock.json>/node_modules` (outside the queue's
  `ws/` dir). First job for a lockfile hash runs `npm ci` under a `mkdir` lock into a temp dir, then renames it into
  place; concurrent jobs wait for the lock (stale after 30 min). Each job then APFS-clones it (`cp -Rc`, symlink
  fallback) into its workspace. The 2 most recently used hashes are kept, older ones deleted.

## Shared-host etiquette

The hosts are shared with the hulk project (default priority 0, higher runs first). Our jobs run at priority -10 with 1
slot by default; keep `--slots` small and `--limit` realistic. GPU jobs take the host's single `gpu` slot (`gpu_max` 1).

## Status and cancelling

`mq status` (our jobs, host slots and load), `mq status --all`. `mq cancel ID...` refuses ids that are not named
`mesh2sdf`; `mq cancel --all` cancels all unfinished `mesh2sdf` jobs only. Never cancel by another name.

## Host capabilities (probed)

| host | node | ffmpeg | Dawn / Metal | queue caps |
| --- | --- | --- | --- | --- |
| mac2 (M3 Max) | 22.x (`~/.local/bin`) | missing | yes, adapter `apple / metal-3 / apple-m3-max`, compute dispatch OK | any, gpu |
| mac1 (M1 Max) | 20.x (`/usr/local/bin`) | missing | not queue-gpu (no `gpu` cap) | any |
| studio (M2 Ultra) | 22.23.5 (`~/.local/bin`, tarball install 2026-11-29) | present (`~/.local/bin`) | yes, adapter `apple / metal-3 / apple-m2-ultra`, compute dispatch OK | any, gpu |

Probe again with `node scripts/queue/mq.mjs run --no-deps --host HOST -- sh scripts/queue/probe.sh` and, for Dawn,
`mq run --needs gpu --host HOST -- node scripts/queue/gpu-probe.mjs` (exits non-zero without an adapter).

## Failure modes

- `node not found` / `npm ci failed` (exit 70): the host lacks node or network; see the table. The `--needs gpu` job is
  retried elsewhere only on infrastructure failures (ssh drop, limit), not on a command failure.
- Long queue wait: the host's gpu slot is busy with a hulk job. `mq status` shows it.
- GPU suites skip (and pass) when no adapter exists; `gpu-probe.mjs` fails loudly instead.
- `gaveup`: infrastructure failed `--attempts` times (see `reason` in `mq result ID`).
- hulk checkout missing: set `HULK_REPO=/path/to/hulk-ultimate-destruction-decomp`.
- Only `jobq.py submit|wait|result|status|cancel` are ever invoked; the hulk repo and its `hosts.json` are read-only to us.
