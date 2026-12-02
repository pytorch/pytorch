#!/bin/bash
# Bake pinned forward-compatibility libraries into the CUDA 13.5 CI image.
# Test jobs opt in through LD_LIBRARY_PATH; do not change the default loader path.

set -ex

targetarch=${TARGETARCH:-$(uname -m)}
case "${targetarch}" in
  amd64|x86_64)
    arch_path=x86_64
    compat_package=cuda-compat-13-5_620.70.06-1ubuntu1_amd64.deb
    compat_sha256=27141970a149dc70b925243368206d0affc92da017e8b6237772ff0ad1777406
    ;;
  arm64|aarch64)
    arch_path=sbsa
    compat_package=cuda-compat-13-5_620.70.06-1ubuntu1_arm64.deb
    compat_sha256=eead9673186a18108b9cdf20c1d6af3325ed788a8cbf2e25e0961709cd6444a2
    ;;
  *)
    echo "Unsupported CUDA compatibility package architecture: ${targetarch}" >&2
    exit 1
    ;;
esac

tmp_dir=$(mktemp -d)
pushd "${tmp_dir}"
curl -fL --retry 3 "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/${arch_path}/${compat_package}" -o "${compat_package}"
echo "${compat_sha256}  ${compat_package}" | sha256sum --check
# Extract only (no postinst/ldconfig): the compat libs must stay off the default
# loader path and be opted into via LD_LIBRARY_PATH, same as the package intends.
dpkg-deb --extract "${compat_package}" /
popd
rm -rf "${tmp_dir}"
echo "CUDA 13.5 compat package installed to /usr/local/cuda-13.5/compat."
