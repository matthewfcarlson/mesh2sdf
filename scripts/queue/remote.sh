#!/bin/sh
# Host-side entry point of a mesh2sdf queue job. Runs inside <job workspace>/m2s (the unpacked repo snapshot).
#   remote.sh [--no-deps] -- CMD...
# 1. extends PATH so node/npm/ffmpeg are found (ssh jobs get only the system PATH + the host's hosts.json `path`)
# 2. unless --no-deps: provides ./node_modules from a per-host cache keyed by sha256(package-lock.json)
#      $M2S_CACHE_ROOT (default ~/hulk-jobs/m2s-cache)/<hash>/node_modules   (`npm ci` once per hash, mkdir-lock + rename)
#    and APFS-clones it (cp -Rc) into the workspace (fallback: symlink). Keeps the 2 most recently used hashes.
# 3. exec CMD
# Nothing outside $M2S_CACHE_ROOT and the job workspace is written.
set -u

NO_DEPS=0
while [ $# -gt 0 ]; do
  case "$1" in
    --no-deps) NO_DEPS=1; shift ;;
    --) shift; break ;;
    *) break ;;
  esac
done

M2S_CACHE_ROOT="${M2S_CACHE_ROOT:-$HOME/hulk-jobs/m2s-cache}"
KEEP=2
LOCK_STALE_MIN=30
LOCK_WAIT_S=1800

# --- PATH: the usual places node/ffmpeg live on macOS hosts (homebrew, volta, nvm, fnm, n, MacPorts)
EXTRA=""
for d in /opt/homebrew/bin /opt/homebrew/sbin /usr/local/bin /opt/local/bin "$HOME/.volta/bin" "$HOME/.local/bin" "$HOME/n/bin" \
         "$HOME"/.nvm/versions/node/*/bin "$HOME"/.fnm/node-versions/*/installation/bin "$HOME/.local/share/fnm/aliases/default/bin" \
         /opt/homebrew/opt/node/bin /opt/homebrew/opt/node@*/bin /opt/homebrew/opt/ffmpeg/bin; do
  [ -d "$d" ] && EXTRA="$EXTRA:$d"
done
PATH="${M2S_PATH:+$M2S_PATH:}${EXTRA#:}:$PATH"
export PATH

log() { echo "[m2s $(hostname -s 2>/dev/null)] $*" >&2; }
die() { log "ERROR: $*"; exit 70; }

sha_of() { shasum -a 256 "$1" | cut -d' ' -f1; }

ensure_deps() {
  [ -f package-lock.json ] || { log "no package-lock.json, skipping deps"; return 0; }
  command -v node >/dev/null 2>&1 || die "node not found on PATH ($PATH)"
  command -v npm >/dev/null 2>&1 || die "npm not found on PATH"
  hash=$(sha_of package-lock.json)
  dir="$M2S_CACHE_ROOT/$hash"
  mkdir -p "$M2S_CACHE_ROOT" || die "cannot create $M2S_CACHE_ROOT"
  if [ ! -d "$dir/node_modules" ]; then
    lock="$M2S_CACHE_ROOT/.lock-$hash"
    waited=0
    have_lock=0
    while :; do
      if [ -d "$dir/node_modules" ]; then break; fi
      if mkdir "$lock" 2>/dev/null; then have_lock=1; break; fi
      # a crashed installer leaves its lock behind: break locks older than LOCK_STALE_MIN
      if [ -n "$(find "$lock" -maxdepth 0 -mmin +"$LOCK_STALE_MIN" 2>/dev/null)" ]; then
        log "removing stale lock $lock"; rmdir "$lock" 2>/dev/null; continue
      fi
      [ "$waited" -ge "$LOCK_WAIT_S" ] && die "timed out waiting for another job's npm ci ($lock)"
      [ $((waited % 60)) -eq 0 ] && log "waiting for another job's npm ci for $hash"
      sleep 5; waited=$((waited + 5))
    done
    if [ "$have_lock" -eq 1 ]; then
      trap 'rmdir "$lock" 2>/dev/null' EXIT INT TERM
      if [ ! -d "$dir/node_modules" ]; then
        tmp="$M2S_CACHE_ROOT/.tmp-$hash-$$"
        rm -rf "$tmp"; mkdir -p "$tmp"
        cp package.json package-lock.json "$tmp/"
        log "npm ci into cache $hash (first job on this host for this lockfile)"
        t0=$(date +%s)
        (cd "$tmp" && npm ci --no-audit --no-fund --loglevel=error) || { rm -rf "$tmp"; die "npm ci failed"; }
        mkdir "$dir" && mv "$tmp/node_modules" "$dir/node_modules" && cp package-lock.json "$dir/" && rm -rf "$tmp" \
          || { rm -rf "$tmp"; die "could not publish cache dir $dir"; }
        log "npm ci took $(( $(date +%s) - t0 ))s"
      fi
      rmdir "$lock" 2>/dev/null; trap - EXIT INT TERM
    fi
  fi
  touch "$dir" 2>/dev/null
  rm -rf ./node_modules
  if cp -Rc "$dir/node_modules" ./node_modules 2>/dev/null; then :; else
    rm -rf ./node_modules
    log "APFS clone failed, symlinking node_modules"
    ln -s "$dir/node_modules" ./node_modules || die "cannot link node_modules"
  fi
  # keep the KEEP most recently used hashes, drop the rest and stale temp dirs
  ls -1t "$M2S_CACHE_ROOT" 2>/dev/null | grep -E '^[0-9a-f]{64}$' | tail -n +$((KEEP + 1)) | while read -r old; do
    [ "$old" = "$hash" ] || { log "pruning old cache $old"; rm -rf "${M2S_CACHE_ROOT:?}/$old"; }
  done
  find "$M2S_CACHE_ROOT" -maxdepth 1 -name '.tmp-*' -mmin +1440 -exec rm -rf {} + 2>/dev/null
}

[ $# -gt 0 ] || die "no command"
if [ "$NO_DEPS" -eq 0 ]; then ensure_deps; fi
log "running: $*"
exec "$@"
