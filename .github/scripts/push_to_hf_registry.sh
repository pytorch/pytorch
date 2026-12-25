#!/usr/bin/env bash
# Push an already-published image to the Hugging Face container registry (cr.hf.co)
# with uncompressed layers. The registry is Xet-backed: uncompressed layers let it
# deduplicate, chunk by chunk, what an image shares with previous builds, so only
# the new parts are uploaded and stored.
#
#   push_to_hf_registry.sh SRC DST [TAG...]
#     SRC   image to copy, e.g. docker.io/pytorch/manylinux2_28-builder:cuda13.0-<sha>
#     DST   cr.hf.co/<namespace>/<repo>:<tag>
#     TAG   other tags of DST's repo to point at the pushed image (e.g. a floating tag)
#
# Env:
#   HF_TOKEN          Hugging Face token with write access to <namespace> (required)
#   PLATFORMS         buildx --platform value (default: the builder's platform)
#   SKIP_IF_EXISTS=1  don't push again when DST already exists (immutable tags); TAGs still move
#
# Expects `docker login cr.hf.co` to have been done (docker/login-action). Builds on
# the remote BuildKit pool through build_with_remote_buildkit.sh, which retries while
# the pool is cold; no host docker daemon is needed.
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 SRC DST [TAG...]" >&2
  exit 2
fi
: "${HF_TOKEN:?HF_TOKEN is required}"
src=$1
dst=$2
shift 2
repo=${dst%:*}             # cr.hf.co/<namespace>/<repo>
repo_path=${repo#*/}       # <namespace>/<repo>

# Callers run this with continue-on-error, so make a failure visible in the run summary.
ctx=
cleanup() {
  local rc=$?
  [[ -n "${ctx}" ]] && rm -rf "${ctx}"
  if [[ "${rc}" -ne 0 ]]; then
    echo "::warning::Hugging Face push of ${dst} failed (exit ${rc})"
  fi
}
trap cleanup EXIT

# Pushes don't create the repo. 409 means it already exists; anything else is reported.
status=$(curl -s -o /dev/null -w '%{http_code}' --max-time 60 -X POST \
  "https://huggingface.co/api/containers/${repo_path}" \
  -H "Authorization: Bearer ${HF_TOKEN}" -H "Content-Type: application/json" \
  -d '{"private": false}' || true)
case "${status}" in
  200|201|409) ;;
  *) echo "::warning::Could not create ${repo_path} on the Hugging Face Hub (HTTP ${status:-none}), pushing anyway" ;;
esac

# Only a clear "not found" means push: any other registry error is retried, then fails.
push=1
if [[ "${SKIP_IF_EXISTS:-0}" == "1" ]]; then
  for attempt in 1 2 3; do
    if err=$(docker buildx imagetools inspect "${dst}" 2>&1 >/dev/null); then
      echo "${dst} already exists, not pushing it again"
      push=0
      break
    fi
    if grep -qiE 'not found|manifest unknown' <<<"${err}"; then
      break
    fi
    echo "${err}" >&2
    if (( attempt == 3 )); then
      echo "::error::Could not tell whether ${dst} exists"
      exit 1
    fi
    sleep $((attempt * 15))
  done
fi

if [[ "${push}" == "1" ]]; then
  platform=()
  if [[ -n "${PLATFORMS:-}" ]]; then
    platform=(--platform "${PLATFORMS}")
  fi
  ctx=$(mktemp -d)
  echo "FROM ${src}" > "${ctx}/Dockerfile"
  bash "$(dirname "$0")/build_with_remote_buildkit.sh" \
    docker buildx build "${ctx}" \
      --builder remote-buildkit \
      "${platform[@]}" \
      --provenance=false \
      --output "type=image,name=${dst},push=true,compression=uncompressed,force-compression=true"
fi

for tag in "$@"; do
  docker buildx imagetools create -t "${repo}:${tag}" "${dst}"
done
