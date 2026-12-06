#!/bin/bash
set -ex -o pipefail

SCRIPT_PARENT_DIR=$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )
# shellcheck source=./common.sh
source "$SCRIPT_PARENT_DIR/common.sh"

test_vec_all_types() {
    local torch_lib_dir
    torch_lib_dir=$(cd test && python -c "from pathlib import Path; import torch._C; print(Path(torch._C.__file__).parent / 'lib')")
    torch_lib_dir=$(cygpath -u "$torch_lib_dir")
    local package_dir
    package_dir=$(cygpath -u "$PYTORCH_FINAL_PACKAGE_DIR")
    local test_filter
    test_filter='NeonDtypes/*.*:NeonIntegers/*.*:NeonInt64.*:NeonUint8.*:ReciprocalReducedFloat/*.*:Nan/*.OrNanIf:VecConvertTests8Bit/*.ToFloat'
    mkdir -p test/test-reports/vec_test_all_types_DEFAULT
    PATH="$torch_lib_dir:$PATH" "$package_dir/build/bin/vec_test_all_types_DEFAULT.exe" \
        --gtest_filter="$test_filter" \
        --gtest_output=xml:test/test-reports/vec_test_all_types_DEFAULT/results.xml
}

run_tests() {
    echo Running smoke_test.py...
    python ./.ci/pytorch/smoke_test/smoke_test.py --package torchonly

    test_vec_all_types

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
