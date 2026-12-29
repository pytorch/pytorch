#!/bin/bash
# Runs test_linalg with a preloaded monitor that records what overwrites
# Python's memory. Shards 1, 4, 7, ... repeat test_linalg alone. The others run
# the real shard that contains test_linalg, then repeat test_linalg alone.
set -u -o pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.." || exit 1
num_shards="$2"
workers="${PROBE_WORKERS:-3}"
deadline="${PROBE_SECONDS:-6000}"
logs="$(mktemp -d)"
common=(python test/run_test.py --exclude-distributed-tests --exclude-quantization-tests --verbose)
real=("${common[@]}" --exclude inductor/test_torchinductor_opinfo)

find_shard() {
  local s
  for ((s = 1; s <= num_shards; s++)); do
    if timeout 600 "${real[@]}" --shard "$s" "$num_shards" --dry-run 2>&1 | grep -qE '^\s*test_linalg [0-9]+/'; then
      echo "$s"
      return
    fi
  done
}

target=
if (($1 % 3 != 1)); then
  target="$(find_shard)"
  echo "PROBE test_linalg is in shard ${target:-unknown}"
fi

clang -O1 -g -fPIC -shared -o "$logs/monitor.so" .ci/pytorch/linalg_asan_monitor.c -ldl -pthread || exit 1
export LINALG_MONITOR_DIR="$logs"
export LD_PRELOAD="${LD_PRELOAD:-}:$logs/monitor.so"

if [[ -n "$target" ]]; then
  timeout 5400 "${real[@]}" --shard "$target" "$num_shards" >"$logs/run.real" 2>&1
  echo "PROBE real shard rc=$?"
fi

repeat() {
  local i=0
  while ((SECONDS < deadline)); do
    timeout 5400 "${common[@]}" -i test_linalg >"$logs/run.$1.$i" 2>&1
    i=$((i + 1))
  done
}
for ((w = 0; w < workers; w++)); do repeat "$w" & done
wait

unset LD_PRELOAD
for log in "$logs"/run.*; do
  echo "PROBE RESULT $(basename "$log") passed=$(grep -c '= 1940 passed' "$log") crashed=$(grep -c 'ERROR: AddressSanitizer: SEGV' "$log")"
done
echo "PROBE RESULT monitored=$(cat "$logs"/monitor.[0-9]* | grep -c 'MONITOR active') corrupted=$(cat "$logs"/monitor.[0-9]* | grep -c 'region end')"
grep -l 'region end' "$logs"/monitor.[0-9]* | head -n 6 | while read -r m; do
  echo "=== $m"
  head -n 4000 "$m"
done
! grep -q 'ERROR: AddressSanitizer: SEGV' "$logs"/run.*
