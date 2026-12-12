#!/bin/bash
set -ex -o pipefail

SCRIPT_PARENT_DIR=$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )
# shellcheck source=./common.sh
source "$SCRIPT_PARENT_DIR/common.sh"

# Git Bash can put its own link.exe ahead of the linker selected by vcvarsall.
msvc_tools=$(cygpath -u "${VCToolsInstallDir:?MSVC environment is not initialized}")
export PATH="${msvc_tools%/}/bin/Host${VSCMD_ARG_HOST_ARCH:?}/${VSCMD_ARG_TGT_ARCH:?}:$PATH"

run_tests() {
    if [[ "$TEST_CONFIG" == "openreg" ]]; then
        "$SCRIPT_PARENT_DIR"/win-arm64-test-helpers/test_openreg.bat
        return
    fi

    echo Running smoke_test.py...
    python ./.ci/pytorch/smoke_test/smoke_test.py --package torchonly

    echo Running test_autograd.oy, test_nn.py, test_torch.py...
    cd test

    CORE_TEST_LIST=("test_autograd.py" "test_nn.py" "test_modules.py")

    for t in "${CORE_TEST_LIST[@]}"; do
        echo "Running test: $t"
        python "$t" --verbose --save-xml --use-pytest -vvvv -rfEsxXP -p no:xdist
    done
}

run_tests
echo "TEST PASSED"
