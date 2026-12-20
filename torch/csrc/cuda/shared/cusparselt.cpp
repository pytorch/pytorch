#include <torch/csrc/utils/pybind.h>

#if defined(USE_CUSPARSELT) || defined(USE_HIPSPARSELT)
#include <ATen/native/sparse/cuda/cuSPARSELtOps.h>
#ifdef USE_HIPSPARSELT
#include <hipsparselt/hipsparselt-version.h>
#endif

namespace {

#ifdef USE_CUSPARSELT
size_t getCusparseltVersionInt() {
  return CUSPARSELT_VERSION;
}
#elif defined(USE_HIPSPARSELT)
size_t getCusparseltVersionInt() {
  return hipsparseltVersionMajor * 100000 + hipsparseltVersionMinor * 100 +
      hipsparseltVersionPatch;
}
#endif

std::tuple<int64_t, int64_t, int64_t, int64_t> mmSearch(
    const at::Tensor& compressed_A,
    const at::Tensor& dense_B,
    const std::optional<at::Tensor>& bias_opt,
    const std::optional<at::Tensor>& alpha_opt,
    const std::optional<c10::ScalarType> out_dtype_opt,
    bool transpose_result) {
  int alg_id_int = 0;
  int split_k = 1;
  int split_k_mode = -1;
  auto result = at::native::_cslt_sparse_mm_impl(
      compressed_A,
      dense_B,
      bias_opt,
      alpha_opt,
      out_dtype_opt,
      transpose_result,
      alg_id_int,
      split_k,
      split_k_mode,
      true);
  return {
      (int64_t)std::get<1>(result),
      (int64_t)std::get<2>(result),
      (int64_t)std::get<3>(result),
      (int64_t)std::get<4>(result)};
}

} // namespace

namespace torch::cuda::shared {

void initCusparseltBindings(PyObject* module) {
  auto m = py::handle(module).cast<py::module>();
  auto cusparselt = m.def_submodule("_cusparselt", "libcusparselt.so bindings");
  cusparselt.def("getVersionInt", getCusparseltVersionInt);
  cusparselt.def("mm_search", mmSearch);
}

} // namespace torch::cuda::shared
#endif
