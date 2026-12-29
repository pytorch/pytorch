#!/bin/bash
# Repeats test_linalg through run_test.py with a preloaded monitor that traps
# the instruction overwriting Python's memory.
set -u -o pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.." || exit 1
workers="${PROBE_WORKERS:-3}"
deadline="${PROBE_SECONDS:-2400}"
logs="$(mktemp -d)"

clang -O1 -g -fPIC -shared -o "$logs/monitor.so" .ci/pytorch/linalg_asan_monitor.c -ldl -lm -pthread || exit 1
export LINALG_MONITOR_DIR="$logs"
export LD_PRELOAD="${LD_PRELOAD:-}:$logs/monitor.so"

# Start no new run after the deadline, but let the last one finish.
repeat() {
  local i=0
  while ((SECONDS < deadline)); do
    timeout 5400 python test/run_test.py --exclude-distributed-tests --exclude-quantization-tests --verbose -i test_linalg >"$logs/run.$1.$i" 2>&1
    i=$((i + 1))
  done
}
for ((w = 0; w < workers; w++)); do repeat "$w" & done
wait

unset LD_PRELOAD
for log in "$logs"/run.*; do
  echo "PROBE RESULT $(basename "$log") passed=$(grep -c '= 1940 passed' "$log") crashed=$(grep -c 'ERROR: AddressSanitizer: SEGV' "$log")"
done
find "$logs" -name 'monitor.[0-9]*' -size +0 | while read -r m; do
  echo "=== $m"
  head -n 600 "$m"
done
! grep -q 'ERROR: AddressSanitizer: SEGV' "$logs"/run.*
