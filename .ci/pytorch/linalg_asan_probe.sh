#!/bin/bash
# Counts how often test_linalg crashes at interpreter exit with one library's
# solve skipped. The shard number selects the variant.
set -u -o pipefail

variants=("" scipy torch)
export LINALG_PROBE_SKIP="${variants[$(($1 % 3))]}"
workers="${PROBE_WORKERS:-3}"
single_seconds="${PROBE_SINGLE_SECONDS:-1200}"
full_seconds="${PROBE_FULL_SECONDS:-4800}"
single_test=test_triangular_solve_batched_broadcasting_cpu

cd "$(dirname "${BASH_SOURCE[0]}")/../../test" || exit 1
logs="$(mktemp -d)"
lscpu | grep -E 'Model name|^CPU\(s\)'

# Start no new run after the deadline, but let the last one finish.
probe() {
  local name="$1" filter="$2" deadline="$3" i=0 log rc
  while ((SECONDS < deadline)); do
    log="$logs/$name.$((i++))"
    timeout 2400 python -bb test_linalg.py --use-pytest -v -p no:xdist -k "$filter" >"$log" 2>&1
    rc=$?
    if ((rc == 0)); then
      echo "${name%.*} ok"
    elif grep -q 'AddressSanitizer: SEGV' "$log"; then
      echo "${name%.*} crash"
      { echo "=== crash $name"; grep -A45 'AddressSanitizer: SEGV' "$log"; } >&2
    else
      echo "${name%.*} other-rc$rc"
      { echo "=== rc=$rc $name"; tail -n 40 "$log"; } >&2
    fi
  done
}

run_phase() {
  local deadline=$((SECONDS + $3)) w
  for ((w = 0; w < workers; w++)); do probe "$1.$w" "$2" "$deadline" >>"$logs/results.$w" & done
  wait
}

run_phase single "$single_test" "$single_seconds"
run_phase full CPU "$full_seconds"

echo "PROBE RESULT skip=${LINALG_PROBE_SKIP:-none}"
sort "$logs"/results.* | uniq -c | sed 's/^/PROBE RESULT /'
! grep -q crash "$logs"/results.*
