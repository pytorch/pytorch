#!/bin/bash
set -ex -o pipefail

SCRIPT_PARENT_DIR=$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )
# shellcheck source=./common.sh
source "$SCRIPT_PARENT_DIR/common.sh"

test_openreg() (
    echo Running OpenReg tests...
    cd test
    python -m pip install "pytest-rerunfailures>=10.3" "pytest-flakefinder==1.1.0" "pytest-xdist==3.3.1"
    DISTUTILS_USE_SDK=1 python run_test.py --openreg --verbose
)

run_tests() {
    echo Running smoke_test.py...
    python ./.ci/pytorch/smoke_test/smoke_test.py --package torchonly

    pushd test
    for t in test_autograd.py test_nn.py test_modules.py; do
        echo "Running test: $t"
        python "$t" --verbose --save-xml --use-pytest -vvvv -rfEsxXP -p no:xdist
    done
    popd

    # Git Bash can put its own link.exe ahead of the linker selected by vcvarsall.
    local msvc_tools
    msvc_tools=$(cygpath -u "${VCToolsInstallDir:?MSVC environment is not initialized}")
    local PATH="${msvc_tools%/}/bin/Host${VSCMD_ARG_HOST_ARCH:?}/${VSCMD_ARG_TGT_ARCH:?}:$PATH"
    test_openreg

    local torch_dir
    torch_dir=$(python -P -c 'import torch; print(torch.__path__[0])')
    "$SCRIPT_PARENT_DIR"/win-test-helpers/test_custom_script_ops.bat "$torch_dir"
    "$SCRIPT_PARENT_DIR"/win-test-helpers/test_custom_backend.bat "$torch_dir"
}

run_tests
echo "TEST PASSED"
