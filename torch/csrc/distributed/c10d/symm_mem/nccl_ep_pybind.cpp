// Standalone Python extension (torch._nccl_ep) for the NCCL EP bindings.
//
// The EP code lives in this optional extension -- which NEEDED-links libnccl_ep
// -- rather than in libtorch_cuda / libtorch_python's init.cpp. It is imported
// lazily by torch/distributed/_token_switch/__init__.py, so the normal Python
// extension-import machinery loads libnccl_ep (and raises ImportError if the
// optional nccl-extensions wheel that provides it is absent). libtorch_cuda
// never references ncclEp* and torch imports with or without nccl-extensions.
#include <torch/csrc/distributed/c10d/symm_mem/nccl_ep.hpp>
#include <torch/csrc/utils/pybind.h>

#include <pybind11/pybind11.h>

#include <cstdlib>

namespace py = pybind11;

PYBIND11_MODULE(_nccl_ep, m) {
  using namespace c10d::nccl_ep;
  // Locked native teardown can drop the last reference to Python tensors.
  using ReleaseGil = py::call_guard<py::gil_scoped_release>;

#ifdef NCCL_EP_JIT_HOME
  // Point nccl-ep's runtime JIT at the in-tree headers baked at build time
  // (NCCL_EP_HOME -> include/nccl_ep, NCCL_HOME -> include/nccl.h, both under
  // this dir). overwrite=0 so an explicit user setting wins.
  setenv("NCCL_EP_HOME", NCCL_EP_JIT_HOME, /*overwrite=*/0);
  setenv("NCCL_HOME", NCCL_EP_JIT_HOME, /*overwrite=*/0);
#endif

  py::enum_<NcclEpLayout>(m, "Layout")
      .value("FLAT", NcclEpLayout::Flat)
      .value("EXPERT_MAJOR", NcclEpLayout::ExpertMajor)
      .value("RANK_MAJOR", NcclEpLayout::RankMajor);

  py::enum_<NcclEpHtFlow>(m, "HtFlow")
      .value("AUTO", NcclEpHtFlow::Auto)
      .value("PUSH_PULL", NcclEpHtFlow::PushPull)
      .value("PULL_PUSH", NcclEpHtFlow::PullPush);

  py::class_<NcclEpGroup, c10::intrusive_ptr<NcclEpGroup>>(m, "_NcclEpGroup")
      .def("close", &NcclEpGroup::close, ReleaseGil())
      .def_static(
          "create",
          &nccl_ep_create_group,
          py::arg("pg").none(false),
          py::arg("num_experts"),
          py::arg("max_dispatch_tokens_per_rank"),
          py::arg("max_recv_tokens_per_rank"),
          py::arg("max_token_bytes"),
          py::arg("ht_flow") = NcclEpHtFlow::Auto,
          ReleaseGil());

  py::class_<NcclEpHandle, c10::intrusive_ptr<NcclEpHandle>>(m, "_NcclEpHandle")
      .def_static(
          "create",
          &nccl_ep_create_handle,
          py::arg("group").none(false),
          py::arg("topk_idx"),
          py::arg("recv_expert_counter") = py::none(),
          py::arg("layout"),
          py::arg("alignment") = 1,
          ReleaseGil())
      .def(
          "get_num_recv_tokens",
          &nccl_ep_handle_get_num_recv_tokens,
          ReleaseGil());

  m.def(
      "_release_process_group",
      &nccl_ep_release_process_group,
      py::arg("pg").none(false),
      py::arg("abort"),
      ReleaseGil());

  m.def(
      "_nccl_ep_update_handle",
      &nccl_ep_update_handle,
      py::arg("handle").none(false),
      py::arg("topk_idx"),
      py::arg("recv_expert_counter") = py::none(),
      ReleaseGil());

  m.def(
      "_nccl_ep_dispatch",
      &nccl_ep_dispatch,
      py::arg("handle").none(false),
      py::arg("tokens"),
      py::arg("topk_weights"),
      py::arg("out_tokens"),
      py::arg("out_topk_weights"),
      py::arg("out_topk_idx"),
      ReleaseGil());

  m.def(
      "_nccl_ep_dispatch_backward",
      &nccl_ep_dispatch_backward,
      py::arg("handle").none(false),
      py::arg("grad_tokens"),
      py::arg("out_tokens"),
      ReleaseGil());

  m.def(
      "_nccl_ep_combine",
      &nccl_ep_combine,
      py::arg("handle").none(false),
      py::arg("expert_tokens"),
      py::arg("out_tokens"),
      ReleaseGil());

  m.def(
      "_nccl_ep_combine_backward",
      &nccl_ep_combine_backward,
      py::arg("handle").none(false),
      py::arg("grad_tokens"),
      py::arg("grad_topk_weights"),
      py::arg("out_tokens"),
      py::arg("out_topk_weights"),
      ReleaseGil());

  py::class_<
      NcclEpCommBorrowForTesting,
      std::shared_ptr<NcclEpCommBorrowForTesting>>(
      m, "_NcclEpCommBorrowForTesting")
      .def("release", &NcclEpCommBorrowForTesting::release, ReleaseGil());

  m.def(
      "_borrow_comm_for_testing",
      &nccl_ep_borrow_comm_for_testing,
      py::arg("pg").none(false),
      ReleaseGil());

  m.def(
      "_set_pre_destroy_hook_for_testing",
      [](std::optional<py::function> fn) {
        if (!fn.has_value()) {
          nccl_ep_set_pre_destroy_hook_for_testing(nullptr);
          return;
        }
        auto py_fn = std::shared_ptr<py::function>(
            new py::function(std::move(*fn)), [](py::function* p) {
              if (Py_IsInitialized() &&
#if PY_VERSION_HEX >= 0x030D0000
                  !Py_IsFinalizing()
#else
                  !_Py_IsFinalizing()
#endif
              ) {
                py::gil_scoped_acquire gil;
                delete p;
              }
            });
        nccl_ep_set_pre_destroy_hook_for_testing([py_fn = std::move(py_fn)]() {
          py::gil_scoped_acquire gil;
          (*py_fn)();
        });
      },
      py::arg("hook") = py::none());

  m.def(
      "_nccl_ep_dispatch_quantized",
      &nccl_ep_dispatch_quantized,
      py::arg("handle").none(false),
      py::arg("tokens"),
      py::arg("scales"),
      py::arg("topk_weights"),
      py::arg("out_tokens"),
      py::arg("out_scales"),
      py::arg("out_topk_weights"),
      py::arg("out_topk_idx"),
      ReleaseGil());

  m.def(
      "_nccl_ep_dispatch_backward_quantized",
      &nccl_ep_dispatch_backward_quantized,
      py::arg("handle").none(false),
      py::arg("grad_tokens"),
      py::arg("scales"),
      py::arg("out_tokens"),
      py::arg("out_scales"),
      ReleaseGil());

  m.def(
      "_nccl_ep_combine_quantized",
      &nccl_ep_combine_quantized,
      py::arg("handle").none(false),
      py::arg("expert_tokens"),
      py::arg("out_tokens"),
      ReleaseGil());

  m.def(
      "_nccl_ep_combine_backward_quantized",
      &nccl_ep_combine_backward_quantized,
      py::arg("handle").none(false),
      py::arg("grad_tokens"),
      py::arg("grad_topk_weights"),
      py::arg("out_tokens"),
      py::arg("out_topk_weights"),
      ReleaseGil());
}
