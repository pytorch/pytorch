#!/bin/bash
# Counts test_linalg crashes with and without importing NumPy before torch
# loads its libraries with RTLD_GLOBAL. Even shards import NumPy first.
set -u -o pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.." || exit 1
workers="${PROBE_WORKERS:-3}"
deadline="${PROBE_SECONDS:-2400}"
logs="$(mktemp -d)"
variant=control
if (($1 % 2 == 0)); then
  variant=numpy-first
  export LINALG_PROBE_NUMPY_FIRST=1
fi
(cd test && python -c 'import torch, os; print("PROBE RTLD_GLOBAL:", os.getenv("TORCH_USE_RTLD_GLOBAL"), "NUMPY_FIRST:", os.getenv("LINALG_PROBE_NUMPY_FIRST"))')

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

passed=$(cat "$logs"/run.* | grep -c '= 1940 passed')
crashed=$(cat "$logs"/run.* | grep -c 'ERROR: AddressSanitizer: SEGV')
echo "PROBE RESULT variant=$variant sessions=$passed crashes=$crashed"
((crashed == 0))
