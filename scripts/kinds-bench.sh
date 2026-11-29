#!/bin/sh
# Primitive-kind benchmark (RESEARCH.md, 2026-11-28 primitive kinds): one
# fit-scale-bench run per kind variant on suzanne / teapot / bunny, budgets
# 24 and 64, 3 seeds, GPU. Usage (from the repo root, through the queue):
#   node scripts/queue/mq.mjs run --needs gpu --host mac2 --limit 3600 --out out/kinds -- sh scripts/kinds-bench.sh VARIANT...
# VARIANT: default | roundBox | capsule | ellipsoid | all
set -e
mkdir -p out/kinds
for v in "$@"; do
  case "$v" in
    default) opts='{}' ;;
    roundBox) opts='{"primitives":["sphere","box","cylinder","torus","plane","roundBox"]}' ;;
    capsule) opts='{"primitives":["sphere","box","cylinder","torus","plane","capsule"]}' ;;
    ellipsoid) opts='{"primitives":["sphere","box","cylinder","torus","plane","ellipsoid"]}' ;;
    all) opts='{"primitives":["sphere","box","cylinder","torus","plane","roundBox","capsule","ellipsoid"]}' ;;
    *) echo "unknown variant $v" >&2; exit 2 ;;
  esac
  npx vite-node scripts/fit-scale-bench.ts -- --mesh suzanne,teapot,bunny --budget 24,64 --seeds 1,2,3 \
    --backend gpu --label "$v" --opts "$opts" --out "out/kinds/$v.jsonl"
done
