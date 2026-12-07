#!/bin/bash
# Helper dependencies build script for s390x
# Script used only in CD pipeline

# Stop at any error, show all commands
set -ex

# Function to retry functions that sometimes timeout or have flaky failures
retry () {
    $*  || (sleep 1 && $*) || (sleep 2 && $*) || (sleep 4 && $*) || (sleep 8 && $*)
}

retry pip-3.12 install virtualenv
retry pip-3.12 install typing_extensions

# install test dependencies:
# - grpcio requires system openssl, bundled crypto fails to build
retry dnf install -y \
  hdf5-devel \
  python3-h5py \
  git

retry env GRPC_PYTHON_BUILD_SYSTEM_OPENSSL=True pip3 install grpcio

# cmake-3.28.4 from pip for onnxruntime
retry python3 -mpip install cmake==3.28.4

# protobuf with fix from https://github.com/protocolbuffers/protobuf/pull/25363
retry wget https://files.pythonhosted.org/packages/ba/25/7c72c307aafc96fa87062aa6291d9f7c94836e43214d43722e86037aac02/protobuf-6.33.5.tar.gz
tar xzvf protobuf-6.33.5.tar.gz
cd protobuf-6.33.5
retry wget https://github.com/protocolbuffers/protobuf/pull/25363.patch
patch -p1 < 25363.patch
python3 setup.py bdist_wheel
pip3 install dist/protobuf-*.whl
cd ..
/bin/rm -rf ./protobuf-6.33.5 ./protobuf-6.33.5.tar.gz
