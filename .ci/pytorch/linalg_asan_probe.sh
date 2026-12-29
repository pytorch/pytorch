#!/bin/bash
# Counts test_linalg crashes at exit. The real shard runs afterwards.
# DO NOT MERGE: throwaway diagnostic.
set -uo pipefail

deadline=$((SECONDS + 600))
workers=3
logs=$(mktemp -d)
(cd test && python -c 'import torch, os, numpy, scipy; print("PROBE RTLD_GLOBAL:", os.getenv("TORCH_USE_RTLD_GLOBAL"), "numpy", numpy.__version__, "scipy", scipy.__version__)')

# Start no new run after the deadline, but let the last one finish.
repeat() {
  local i=0
  while ((SECONDS < deadline)); do
    python test/run_test.py --exclude-distributed-tests --exclude-quantization-tests --verbose -i test_linalg >"$logs/run.$1.$i" 2>&1
    echo $? >"$logs/rc.$1.$i"
    i=$((i + 1))
  done
}
for ((w = 0; w < workers; w++)); do repeat "$w" & done
wait

sessions=$(cat "$logs"/rc.* | wc -l)
failed=$(cat "$logs"/rc.* | grep -vcx 0)
crashes=$(cat "$logs"/run.* | grep -c 'ERROR: AddressSanitizer: SEGV')
echo "PROBE RESULT sessions=$sessions failed=$failed crashes=$crashes"
if ((failed > 0 || crashes > 0)); then
  tail -n 200 "$logs"/run.*
  exit 1
fi
