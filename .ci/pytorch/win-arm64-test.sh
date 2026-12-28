#!/bin/bash
set -ex -o pipefail

SCRIPT_PARENT_DIR=$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )
# shellcheck source=./common.sh
source "$SCRIPT_PARENT_DIR/common.sh"

run_tests() {
    echo Running smoke_test.py...
    python ./.ci/pytorch/smoke_test/smoke_test.py --package torchonly

    echo Running test_autograd.oy, test_nn.py, test_torch.py...
    cd test

    CORE_TEST_LIST=("test_autograd.py" "test_nn.py" "test_modules.py")

    for t in "${CORE_TEST_LIST[@]}"; do
        echo "Running test: $t"
        python "$t" --verbose --save-xml --use-pytest -vvvv -rfEsxXP -p no:xdist
    done

    echo Running OpenReg tests...
    python -m pip install "pytest-rerunfailures>=10.3" "pytest-flakefinder==1.1.0" "pytest-xdist==3.3.1"

    # Git Bash can put its own link.exe ahead of the linker selected by vcvarsall.
    local msvc_tools
    msvc_tools=$(cygpath -u "${VCToolsInstallDir:?MSVC environment is not initialized}")
    PATH="${msvc_tools%/}/bin/Host${VSCMD_ARG_HOST_ARCH:?}/${VSCMD_ARG_TGT_ARCH:?}:$PATH" \
        DISTUTILS_USE_SDK=1 python run_test.py --openreg --verbose
}

run_tests
echo "TEST PASSED"
