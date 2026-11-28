#!/bin/sh
# Tiny capability probe (run through the queue by `mq run --no-deps -- sh scripts/queue/probe.sh`).
# Reports tool versions, arch, writability of the node_modules cache root and disk space. Installs nothing.
# remote.sh has already extended PATH.
echo "host: $(hostname -s)"
echo "arch: $(uname -sm)  os: $(sw_vers -productVersion 2>/dev/null || uname -r)"
echo "PATH: $PATH"
for t in node npm npx ffmpeg git; do
  p=$(command -v "$t" 2>/dev/null)
  if [ -n "$p" ]; then
    case "$t" in
      ffmpeg) v=$("$t" -version 2>&1 | head -1) ;;
      *) v=$("$t" --version 2>&1 | head -1) ;;
    esac
    echo "$t: $v ($p)"
  else
    echo "$t: MISSING"
  fi
done
root="${M2S_CACHE_ROOT:-$HOME/hulk-jobs/m2s-cache}"
if mkdir -p "$root" 2>/dev/null && touch "$root/.probe-w" 2>/dev/null; then
  rm -f "$root/.probe-w"; echo "cache root writable: yes ($root)"
else
  echo "cache root writable: NO ($root)"
fi
echo "cache contents: $(ls "$root" 2>/dev/null | tr '\n' ' ')"
echo "df home:"; df -h "$HOME" | tail -1
echo "cpu: $(sysctl -n machdep.cpu.brand_string 2>/dev/null) cores=$(sysctl -n hw.ncpu 2>/dev/null) mem=$(( $(sysctl -n hw.memsize 2>/dev/null || echo 0) / 1073741824 ))GB"
