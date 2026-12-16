#!/bin/bash

set -ex

source "$(dirname "${BASH_SOURCE[0]}")/common_utils.sh"

function install_huggingface() {
  pip_install -r huggingface-requirements.txt
}

function install_timm() {
  local commit
  commit=$(get_pinned_commit timm)

  pip_install --no-deps "git+https://github.com/huggingface/pytorch-image-models@${commit}"
}

function install_torchbench() {
  local commit
  commit=$(get_pinned_commit torchbench)
  mkdir torchbench && chown jenkins torchbench
  as_jenkins git clone https://github.com/pytorch/benchmark torchbench
  pushd torchbench
  as_jenkins git checkout "$commit"

  env_run python install.py --continue_on_fail

  echo "Print all dependencies after TorchBench is installed"
  env_run python -mpip freeze
  popd
}

# Pango is needed for weasyprint which is needed for doctr
sudo apt-get update
sudo apt-get install -y libpango-1.0-0 libpangocairo-1.0-0

# The index must match the toolkit: wheels from a different CUDA minor leave
# component libraries in site-packages that torch preloads ahead of
# /usr/local/cuda, which breaks symbol resolution. Prefer nightly so new CUDA
# minors work before their stable wheel index is published.
# DESIRED_CUDA is set as ENV in the Dockerfile (e.g., "13.2.2")
if [[ "${DESIRED_CUDA}" =~ ^[0-9]+\.[0-9]+ ]]; then
  CUDA_SHORT=$(echo "${DESIRED_CUDA}" | cut -f1-2 -d'.' | tr -d '.')
  CUDA_INDEX_URL="https://download.pytorch.org/whl/nightly/cu${CUDA_SHORT}"
  if ! curl -fsI "${CUDA_INDEX_URL}/torch/" > /dev/null; then
    CUDA_INDEX_URL="https://download.pytorch.org/whl/cu${CUDA_SHORT}"
  fi
else
  CUDA_INDEX_URL="https://download.pytorch.org/whl/cu132"
fi
echo "DESIRED_CUDA=${DESIRED_CUDA}, using ${CUDA_INDEX_URL}"

# These packages are only installed to satisfy the TorchBench check.
pip_install torch torchvision torchaudio --index-url "${CUDA_INDEX_URL}"

# Pin setuptools<82 to avoid breaking visdom install (setuptools 82 removed
# pkg_resources which visdom's setup.py depends on)
pip_install 'setuptools<82'

install_torchbench
install_huggingface
install_timm

# Clean up
# NS: It's very important to uninstall some of the system dependencies
# Otherwise torchnbench test might start to fail with hard to detect errors
# Especially if cudnn/nccl version are different between nightly and last release
# Same for nvshmem, where a stale wheel breaks `import torch` outright
env_run pip uninstall -y torch torchvision torchaudio triton torchao
# Remove both CUDA majors' variants: images without DESIRED_CUDA (CPU, aarch64,
# ROCm, XPU) install from the cu132 fallback above, so which variants are present
# does not follow DESIRED_CUDA. pip only warns about a package that is not installed.
for cuda_major in cu12 cu13; do
  env_run pip uninstall -y "nvidia-nccl-${cuda_major}" "nvidia-cudnn-${cuda_major}" "nvidia-nvshmem-${cuda_major}"
done
