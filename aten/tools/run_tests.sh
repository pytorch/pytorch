#!/bin/bash
set -x
set -e

VALGRIND_SUP="${PWD}/`dirname $0`/valgrind.sup"
export CPP_TESTS_DIR=$1

VALGRIND=${VALGRIND:=ON}
python test/run_test.py --cpp --verbose -i \
  cpp/basic \
  cpp/atest \
  cpp/scalar_test \
  cpp/broadcast_test \
  cpp/wrapdim_test \
  cpp/apply_utils_test \
  cpp/dlconvertor_test \
  cpp/native_test \
  cpp/scalar_tensor_test \
  cpp/undefined_tensor_test \
  cpp/extension_backend_test \
  cpp/lazy_tensor_test \
  cpp/tensor_iterator_test \
  cpp/Dict_test \
  cpp/cpu_generator_test \
  cpp/legacy_vmap_test \
  cpp/operators_test \
  cpp/cuda_tunable_ld_rules_test

run_if_exists() {
  local test_name="$1"
  if [[ -x "${CPP_TESTS_DIR}/${test_name}" ]]; then
    python test/run_test.py --cpp --verbose -i "cpp/${test_name}"
  else
    echo "Warning: $test_name does not exist."
  fi
}

run_if_exists tensor_interop_test
run_if_exists ivalue_test
run_if_exists cudnn_test
run_if_exists cuda_generator_test
run_if_exists apply_test
# ROCm builds rename hip_* test targets to cuda_* (caffe2/CMakeLists.txt); run
# the ROCm ApplyTest here. NVIDIA selection is unchanged. Python runs unpiped,
# so a failing probe stops the script; only the last line of its output counts.
is_rocm=$(cd "${CPP_TESTS_DIR}" && python -c 'import torch; print(torch.version.hip is not None)')
if [[ "${is_rocm##*$'\n'}" == "True" ]]; then run_if_exists cuda_apply_test; fi
run_if_exists stream_test
run_if_exists cuda_half_test
run_if_exists cuda_vectorized_test
run_if_exists cuda_distributions_test
run_if_exists cuda_optional_test
run_if_exists cuda_tensor_interop_test
run_if_exists cuda_complex_test
run_if_exists cuda_complex_math_test
run_if_exists cuda_cub_test
run_if_exists cuda_atomic_ops_test
run_if_exists cuda_allocator_test
run_if_exists cuda_event_test
run_if_exists cuda_cublas_handle_pool_test
run_if_exists cuda_tunable_load_results_test
# ROCm builds the hipified copy as hip_tunable_nearest_test (the ^cuda_ rename
# in aten/src/ATen/test/CMakeLists.txt), so exactly one of these exists per
# build. The kill switches are read once into function-local statics, so they
# need a process started with them set and every other case needs them unset.
for t in cuda_tunable_nearest_test hip_tunable_nearest_test; do
  [[ -x "${CPP_TESTS_DIR}/$t" ]] || continue
  python test/run_test.py --cpp --verbose -i "cpp/$t"
  PYTORCH_TUNABLEOP_NEAREST_MATCH_ENABLED=0 PYTORCH_TUNABLEOP_RECORD_BORROWED_ENABLED=0 \
    "${CPP_TESTS_DIR}/$t" --gtest_filter='*EnvKillSwitch*'
done
run_if_exists tunableop_execution_test
run_if_exists cuda_tunableop_test
run_if_exists cuda_tunableop_legacy_test

if [ "$VALGRIND" == "ON" ]; then
  # NB: As these tests are invoked by valgrind, let's leave them for now as it's
  # unclear if valgrind -> python -> gtest would work
  export LD_LIBRARY_PATH="${CPP_TESTS_DIR}:${LD_LIBRARY_PATH}"
  valgrind --suppressions="$VALGRIND_SUP" --error-exitcode=1 "${CPP_TESTS_DIR}/basic" --gtest_filter='-*CUDA'
  if [[ -x ${CPP_TESTS_DIR}/tensor_interop_test ]]; then
    valgrind --suppressions="$VALGRIND_SUP" --error-exitcode=1 "${CPP_TESTS_DIR}/tensor_interop_test"
  fi
fi
