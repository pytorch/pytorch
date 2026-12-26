#!/bin/bash
set -xe
# Script used in CI and CD pipeline

# Intel® software for general purpose GPU capabilities.
# Refer to https://www.intel.com/content/www/us/en/developer/articles/tool/pytorch-prerequisites-for-intel-gpus.html

# Users should update to the latest version as it becomes available

function install_ubuntu_omix() {
    . /etc/os-release
    if [[ ! " jammy noble " =~ " ${VERSION_CODENAME} " ]]; then
        echo "OMIX: Ubuntu version ${VERSION_CODENAME} not supported"
        exit 1
    fi

    apt-get update -y
    apt-get install -y gpg-agent wget

    # Add Intel GPG key
    wget -qO - https://repositories.intel.com/gpu/intel-graphics.key \
        | gpg --yes --dearmor --output /usr/share/keyrings/intel-graphics.gpg

    # Select OMIX repo: intel-omix-pvc for LTS driver (CI), intel-omix for rolling/client (CD)
    if [[ "${XPU_DRIVER_TYPE,,}" == "lts" ]]; then
        OMIX_REPO="intel-omix-pvc"
    else
        OMIX_REPO="intel-omix"
    fi
    echo "deb [arch=amd64 signed-by=/usr/share/keyrings/intel-graphics.gpg] \
        https://repositories.intel.com/gpu/ubuntu ${VERSION_CODENAME}/${OMIX_REPO}/${OMIX_VERSION} unified" \
        | tee /etc/apt/sources.list.d/intel-gpu-${VERSION_CODENAME}.list
    apt-get update

    # Install OMIX (includes GPU driver + oneAPI DLE components)
    apt-get install -y intel-omix-dev

    # Cleanup
    apt-get autoclean && apt-get clean
    rm -rf /var/lib/apt/lists/* /tmp/* /var/tmp/*
}

function install_rhel_omix() {
    . /etc/os-release
    if [[ ! " 8.10 " =~ " ${VERSION_ID} " ]]; then
        echo "OMIX: RHEL version ${VERSION_ID} not supported"
        exit 1
    fi

    dnf install -y 'dnf-command(config-manager)'
    dnf config-manager --add-repo \
        https://repositories.intel.com/gpu/rhel/${VERSION_ID}/intel-omix/${OMIX_VERSION}/unified/intel-gpu-${VERSION_ID}.repo

    # Install OMIX (includes GPU driver + oneAPI DLE components)
    dnf install -y --refresh intel-omix-devel

    # Cleanup
    dnf clean all
    rm -rf /var/cache/yum
    rm -rf /var/lib/yum/yumdb
    rm -rf /var/lib/yum/history
}

if [[ -z "$OMIX_VERSION" ]]; then
    echo "OMIX_VERSION must be set"
    exit 1
fi

ID=$(grep -oP '(?<=^ID=).+' /etc/os-release | tr -d '"')
case "$ID" in
    ubuntu)
        install_ubuntu_omix
    ;;
    rhel|almalinux)
        install_rhel_omix
    ;;
    *)
        echo "OMIX: OS $ID not supported"
        exit 1
    ;;
esac
