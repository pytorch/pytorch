#!/bin/bash
# Counts how often test_linalg crashes at interpreter exit under different
# setups. The shard number selects the variant; test.sh installs torchvision
# for every variant except no-torchvision.
set -u -o pipefail

variants=(control no-torchvision direct)
variant="${variants[$(($1 % 3))]}"
workers="${PROBE_WORKERS:-3}"
deadline="${PROBE_SECONDS:-6000}"

cd "$(dirname "${BASH_SOURCE[0]}")/../.." || exit 1
logs="$(mktemp -d)"
lscpu | grep -E 'Model name|^CPU\(s\)'
python -c 'import importlib.util as u; print("PROBE torchvision installed:", u.find_spec("torchvision") is not None)'

run_once() {
  if [[ "$variant" == direct ]]; then
    (cd test && timeout 2400 python -bb test_linalg.py --use-pytest -v -p no:xdist -k CPU)
  else
    # Same options as test_python_shard, without the artifact upload.
    timeout 5400 python test/run_test.py --exclude-distributed-tests --exclude-quantization-tests -i test_linalg --verbose
  fi
}

# Start no new run after the deadline, but let the last one finish.
probe() {
  local i=0 log rc
  while ((SECONDS < deadline)); do
    log="$logs/run.$1.$((i++))"
    run_once >"$log" 2>&1
    rc=$?
    # run_test.py retries, so a run that crashed can still exit with 0.
    if grep -q 'ERROR: AddressSanitizer: SEGV' "$log"; then
      echo crash
      { echo "=== crash $1.$i"; grep -m1 -A45 'ERROR: AddressSanitizer: SEGV' "$log"; } >&2
    elif ((rc == 0)); then
      echo ok
    else
      echo "other-rc$rc"
      { echo "=== rc=$rc $1.$i"; tail -n 40 "$log"; } >&2
    fi
  done
}

for ((w = 0; w < workers; w++)); do probe "$w" >"$logs/results.$w" & done
wait

echo "PROBE RESULT variant=$variant"
sort "$logs"/results.* | uniq -c | sed 's/^/PROBE RESULT /'
! grep -q crash "$logs"/results.*
