#!/bin/sh
# Sweep for the openness floor on the ellipsoid init (RESEARCH.md 2026-11-30 "openness floor on the ellipsoid init"):
# suzanne / bunny / teapot at budgets 16 / 24 / 48, seeds 1-3, at one field resolution.
#   sh scripts/init-floor-sweep.sh 32 out/init-floor a,if2,if2m
# (remotely: node scripts/queue/mq.mjs run --needs gpu --limit 5400 --out out/init-floor/sw32 -- sh scripts/init-floor-sweep.sh 32 out/init-floor a,if2,if2m)
set -e
RES=${1:-32}
OUT=${2:-out/init-floor}
VARIANTS=${3:-a,if2,if2m}
for m in suzanne bunny teapot; do
  for b in 16 24 48; do
    npx vite-node scripts/fit-smooth-look.ts -- --mesh "$m" --res "$RES" --budget "$b" --variants "$VARIANTS" \
      --seeds 1,2,3 --ref --out "$OUT/sw$RES/$m-b$b"
  done
done
