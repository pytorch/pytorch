#!/bin/bash
# Copies a trusted CI image (ECR_DOCKER_IMAGE) to pytorch/ci-image:IMAGE_TAG in
# ECR and GHCR. Tags that already exist are not overwritten: jobs may be using
# them, and a rewrite would change the image under them.
set -euo pipefail

tags=()
for target in "${ECR_REGISTRY}/pytorch/ci-image:${IMAGE_TAG}" "ghcr.io/pytorch/ci-image:${IMAGE_TAG}"; do
  if err=$(docker buildx imagetools inspect "${target}" 2>&1 > /dev/null); then
    echo "::notice::${target} already exists, not overwriting it"
  elif grep -qiE 'not found|manifest unknown' <<< "${err}"; then
    tags+=(-t "${target}")
  else
    echo "${err}" >&2
    echo "::error::Could not tell whether ${target} exists, so not copying to it"
    exit 1
  fi
done

if (( ${#tags[@]} > 0 )); then
  # Server-side cross-registry copy, no local pull/push round-trip
  docker buildx imagetools create "${tags[@]}" "${ECR_DOCKER_IMAGE}"
fi
