#include <torch/csrc/python_headers.h>

#include <c10/util/intrusive_ptr.h>
#include <torch/csrc/distributed/c10d/FakeStore.hpp>
#include <torch/csrc/distributed/c10d/FileStore.hpp>
#include <torch/csrc/distributed/c10d/FlightRecorder.hpp>
#include <torch/csrc/distributed/c10d/Functional.hpp>
#include <torch/csrc/distributed/c10d/GroupRegistry.hpp>
#include <torch/csrc/distributed/c10d/TCPStore.hpp>
#include <torch/csrc/distributed/c10d/Utils.hpp>
#include <torch/csrc/distributed/c10d/control_plane/WorkerServer.hpp>
#include <torch/csrc/distributed/c10d/hooks/FlightRecorderHook.hpp>
#include <torch/csrc/distributed/c10d/hooks/HealthCheckHook.hpp>
#include <torch/csrc/distributed/c10d/hooks/NanCheckHook.hpp>
#include <string_view>
#include <utility>
#include <vector>
#ifndef _WIN32
#include <torch/csrc/distributed/c10d/HashStore.hpp>
#endif
#include <torch/csrc/distributed/c10d/FakeProcessGroup.hpp>
#include <torch/csrc/distributed/c10d/ProcessGroup.hpp>
#include <torch/csrc/distributed/c10d/py/IntrusivePtrNoGilDestructor.hpp>
#include <torch/csrc/distributed/c10d/py/PyBackend.hpp>
#include <torch/csrc/distributed/c10d/py/PyProcessGroup.hpp>
#include <torch/csrc/distributed/c10d/python_callback_work.hpp>
#include <torch/csrc/utils/pyobject_preservation.h>

#ifdef USE_C10D_GLOO
#include <torch/csrc/distributed/c10d/ProcessGroupGloo.hpp>
#include <torch/csrc/distributed/c10d/ProcessGroupWrapper.hpp>
#endif

#ifdef USE_C10D_XCCL
#include <torch/csrc/distributed/c10d/ProcessGroupXCCL.hpp>
#endif

#ifdef USE_C10D_NCCL
#include <torch/csrc/distributed/c10d/NCCLCommon.hpp>
#include <torch/csrc/distributed/c10d/NCCLUtils.hpp>
#include <torch/csrc/distributed/c10d/nccl/NCCLXStub.hpp>
#include <torch/csrc/distributed/c10d/nccl2/ProcessGroupNCCL.hpp>
#include <torch/csrc/distributed/c10d/nccl2/ProcessGroupNCCLLazy.hpp>
#include <torch/csrc/distributed/c10d/symm_mem/NCCLSymmetricMemory.hpp>
#include <torch/csrc/distributed/c10d/symm_mem/intra_node_comm.hpp>
#include <torch/csrc/distributed/c10d/symm_mem/nccl_devcomm_manager.hpp>
#endif

#ifdef USE_C10D_MPI
#include <torch/csrc/distributed/c10d/ProcessGroupMPI.hpp>
#endif

#ifdef USE_C10D_UCC
#include <torch/csrc/distributed/c10d/ProcessGroupUCC.hpp>
#endif

#include <fmt/format.h>
#include <pybind11/chrono.h>
#include <pybind11/functional.h>
#include <torch/csrc/distributed/c10d/PrefixStore.hpp>
#include <torch/csrc/distributed/c10d/symm_mem/DMAConnectivity.hpp>
#include <torch/csrc/distributed/c10d/symm_mem/SymmetricMemory.hpp>

#ifdef USE_NVSHMEM
#include <torch/csrc/distributed/c10d/symm_mem/nvshmem_extension.hpp>
#endif
#include <torch/csrc/distributed/c10d/init_bindings.h>
#include <torch/csrc/utils/pybind.h>

namespace torch::distributed::c10d {

#ifdef USE_C10D_NCCL_LEGACY
// Binds the legacy ProcessGroupNCCL ("nccl-legacy"); defined in fb/.
void initNCCLLegacyBindings(py::module& module);
#endif // USE_C10D_NCCL_LEGACY

namespace {

// Implements Backend.Options.__copy__ (memo is None) and __deepcopy__. C++
// options are copied via clone(). For a Python subclass, this creates the same
// type without calling its __init__ and (deep) copies the instance __dict__
// and set __slots__. Unlike copy.copy, __getstate__/__setstate__ are not used.
py::object copyBackendOptions(const py::object& self, const py::object& memo) {
  auto opts = self.cast<c10::intrusive_ptr<::c10d::Backend::Options>>();
  if (dynamic_cast<::c10d::PyBackendOptions*>(opts.get()) == nullptr) {
    // Raises for C++ subclasses without a clone() override and for Python
    // subclasses of C++ subclasses, which clone() would slice.
    auto copy = py::cast(opts->clone());
    ::c10d::PyBackendOptions::checkCopy(self, copy);
    return copy;
  }
  auto cls = py::type::of(self);
  auto copy = cls.attr("__new__")(cls);
  py::type::of<::c10d::Backend::Options>().attr("__init__")(copy, self);
  if (!memo.is_none()) {
    memo[py::int_(reinterpret_cast<uintptr_t>(self.ptr()))] = copy;
  }
  auto copyValue = [&](const py::object& value) -> py::object {
    if (memo.is_none()) {
      return value;
    }
    return py::module_::import("copy").attr("deepcopy")(value, memo);
  };
  if (py::hasattr(self, "__dict__")) {
    copy.attr("__dict__").attr("update")(copyValue(self.attr("__dict__")));
  }
  for (auto name : py::module_::import("copyreg").attr("_slotnames")(cls)) {
    if (py::hasattr(self, name)) {
      py::setattr(copy, name, copyValue(py::getattr(self, name)));
    }
  }
  return copy;
}

} // namespace

py::object initBackendBindings(py::module& module) {
  // Getter for a Backend property that is backed by a virtual method. C++
  // subclasses (ProcessGroupNCCL, ...) don't rebind these properties, so for
  // them the getter must dispatch virtually to reach their override. For a
  // Python subclass (PyBackend), reaching Backend's own property means the
  // subclass doesn't override it or is calling super(); both want Backend's
  // implementation, and dispatching virtually would go through the trampoline
  // back into Python. This assumes PyBackend is the only trampoline below
  // Backend.
#define BACKEND_VIRTUAL_PROPERTY(method)                      \
  [](::c10d::Backend& self) {                                 \
    return dynamic_cast<::c10d::PyBackend*>(&self) != nullptr \
        ? self.::c10d::Backend::method()                      \
        : self.method();                                      \
  }

  // TODO: The collection definitions handles direct instantiation of
  // ProcessGroup subclasses (e.g. dist.ProcessGroupGloo). This is not supported
  // and should be removed once all tests are transitioned
  auto backend =
      intrusive_ptr_no_gil_destructor_trampoline_class_<
          ::c10d::Backend,
          ::c10d::PyBackend>(module, "Backend")
          .def(
              py::init(
                  [](int rank,
                     int size) -> c10::intrusive_ptr<::c10d::Backend> {
                    py::gil_scoped_release nogil{};
                    return c10::make_intrusive<::c10d::PyBackend>(rank, size);
                  }),
              py::arg("rank"),
              py::arg("size"))
          .def("rank", &::c10d::Backend::getRank)
          .def("size", &::c10d::Backend::getSize)
          .def("name", &::c10d::Backend::getBackendName)
          .def(
              "abort",
              &::c10d::Backend::abort,
              py::call_guard<py::gil_scoped_release>(),
              "abort all operations and connections if supported by the backend")
          .def(
              "shutdown",
              &::c10d::Backend::shutdown,
              py::call_guard<py::gil_scoped_release>(),
              "shutdown the backend")
          .def(
              "setUsePgForSymmMemRendezvous",
              &::c10d::Backend::setUsePgForSymmMemRendezvous,
              py::arg("value"))
          .def_property_readonly(
              "supports_splitting",
              BACKEND_VIRTUAL_PROPERTY(supportsSplitting),
              "(test whether the backend supports splitting)")
          .def_property_readonly(
              "supports_coalescing",
              BACKEND_VIRTUAL_PROPERTY(supportsCoalescing),
              "(test whether the backend supports coalescing)")
          .def_property_readonly(
              "_supports_time_estimate",
              BACKEND_VIRTUAL_PROPERTY(supportsTimeEstimation),
              R"(Test whether the backend supports collective time estimation.

This API is experimental and subject to change.)")
          .def(
              "_start_time_estimate",
              &::c10d::Backend::startTimeEstimate,
              R"(Start estimating the duration of subsequent collectives.

This API is experimental and subject to change.)")
          .def(
              "_end_time_estimate",
              &::c10d::Backend::endTimeEstimate,
              R"(Stop estimating collectives and return their duration in microseconds.

This API is experimental and subject to change.)")
          .def_property_readonly(
              "supports_shrinking",
              BACKEND_VIRTUAL_PROPERTY(supportsShrinking),
              "(test whether the backend supports communicator shrinking)")
          .def_property_readonly(
              "supports_reconfigure",
              BACKEND_VIRTUAL_PROPERTY(supportsReconfigure),
              "(test whether the backend supports reconfigure for fault tolerance)")
          .def(
              "set_timeout",
              &::c10d::Backend::setTimeout,
              py::arg("timeout"),
              py::call_guard<py::gil_scoped_release>(),
              R"(Sets the default timeout for all future operations.)")
          .def(
              "_add_ephemeral_timeout",
              &::c10d::Backend::addEphemeralTimeout,
              py::arg("timeout"),
              py::call_guard<py::gil_scoped_release>(),
              R"(Temporarily extends timeouts for subsequently issued work.

Unsupported backends ignore this call. This API is experimental and subject to change.)")
          .def(
              "shrink",
              &::c10d::Backend::shrink,
              py::arg("ranks_to_exclude"),
              py::arg("shrink_flags") = 0,
              py::arg("opts_override") = nullptr,
              py::call_guard<py::gil_scoped_release>())
          .def(
              "get_reconfigure_handle",
              &::c10d::Backend::get_reconfigure_handle,
              py::call_guard<py::gil_scoped_release>(),
              "Get an opaque reconfigure handle used to (re)initialize peers for fault tolerance")
          .def(
              "reconfigure",
              &::c10d::Backend::reconfigure,
              py::arg("opts"),
              py::call_guard<py::gil_scoped_release>(),
              "Reconfigure the backend with a new set of peers for fault tolerance")
          .def_property_readonly(
              "supports_window",
              BACKEND_VIRTUAL_PROPERTY(supportsWindow),
              "(test whether the backend supports one-sided window operations)")
          .def(
              "new_window",
              &::c10d::Backend::new_window,
              py::arg("tensor") = std::nullopt,
              py::call_guard<py::gil_scoped_release>(),
              "Collectively create a one-sided communication window; all ranks must call in the same order")
          .def_property_readonly(
              "supports_abort_hooks",
              BACKEND_VIRTUAL_PROPERTY(supportsAbortHooks),
              "Whether ``register_abort_hook`` is supported.")
          .def(
              "register_abort_hook",
              &::c10d::Backend::registerAbortHook,
              py::arg("hook_id"),
              py::arg("hook"),
              R"(
Register ``hook``, a callable taking no arguments, to run before the backend
aborts on a timeout or error, e.g. to capture debug state. Only some backends
support abort hooks (see ``supports_abort_hooks``); others raise.

A single failure may run the hook more than once, possibly concurrently from
different threads, so it must be idempotent. A hook that should only run once
must block on later calls until the first one finishes rather than return
early, since the process may be terminated once it returns. Hooks run in no
particular order, typically on a background thread; exceptions they raise are
logged and ignored.

Args:
    hook_id (int): Identifier for ``unregister_abort_hook``. Registering an
        existing id keeps the existing hook; unregister it first to replace it.
    hook (Callable[[], None]): The hook.
)")
          .def(
              "unregister_abort_hook",
              &::c10d::Backend::unregisterAbortHook,
              py::arg("hook_id"),
              "Remove the abort hook registered with ``hook_id``.")
          .def(
              "broadcast",
              &::c10d::Backend::broadcast,
              py::arg("tensors"),
              py::arg("opts") = ::c10d::BroadcastOptions(),
              py::call_guard<py::gil_scoped_release>())
          .def(
              "broadcast",
              [](const c10::intrusive_ptr<::c10d::Backend>& self,
                 at::Tensor& x,
                 int rootRank,
                 std::optional<std::chrono::milliseconds> timeout) {
                ::c10d::BroadcastOptions opts;
                opts.rootRank = rootRank;
                opts.timeout = timeout.value_or(::c10d::kUnsetTimeout);
                std::vector<at::Tensor> xs = {x};
                return self->broadcast(xs, opts);
              },
              py::arg("tensor"),
              py::arg("root"),
              py::arg("timeout") = std::nullopt,
              py::call_guard<py::gil_scoped_release>())
          .def(
              "allreduce",
              &::c10d::Backend::allreduce,
              py::arg("tensors"),
              py::arg("opts") = ::c10d::AllreduceOptions(),
              py::call_guard<py::gil_scoped_release>())
          .def(
              "allreduce",
              [](const c10::intrusive_ptr<::c10d::Backend>& self,
                 std::vector<at::Tensor>& xs,
                 const ::c10d::ReduceOp& op,
                 std::optional<std::chrono::milliseconds> timeout) {
                ::c10d::AllreduceOptions opts;
                opts.reduceOp = op;
                opts.timeout = timeout.value_or(::c10d::kUnsetTimeout);
                return self->allreduce(xs, opts);
              },
              py::arg("tensors"),
              py::arg("op") = ::c10d::ReduceOp::SUM,
              py::arg("timeout") = std::nullopt,
              py::call_guard<py::gil_scoped_release>())
          .def(
              "allreduce",
              [](const c10::intrusive_ptr<::c10d::Backend>& self,
                 at::Tensor& x,
                 const ::c10d::ReduceOp& op,
                 std::optional<std::chrono::milliseconds> timeout) {
                ::c10d::AllreduceOptions opts;
                opts.reduceOp = op;
                opts.timeout = timeout.value_or(::c10d::kUnsetTimeout);
                std::vector<at::Tensor> xs = {x};
                return self->allreduce(xs, opts);
              },
              py::arg("tensor"),
              py::arg("op") = ::c10d::ReduceOp::SUM,
              py::arg("timeout") = std::nullopt,
              py::call_guard<py::gil_scoped_release>())
          .def(
              "allreduce_coalesced",
              &::c10d::Backend::allreduce_coalesced,
              py::arg("tensors"),
              py::arg("opts") = ::c10d::AllreduceCoalescedOptions(),
              py::call_guard<py::gil_scoped_release>())
          .def(
              "reduce",
              &::c10d::Backend::reduce,
              py::arg("tensors"),
              py::arg("opts") = ::c10d::ReduceOptions(),
              py::call_guard<py::gil_scoped_release>())
          .def(
              "reduce",
              [](const c10::intrusive_ptr<::c10d::Backend>& self,
                 at::Tensor& x,
                 int rootRank,
                 const ::c10d::ReduceOp& op,
                 std::chrono::milliseconds timeout) {
                ::c10d::ReduceOptions opts;
                opts.reduceOp = op;
                opts.rootRank = rootRank;
                opts.timeout = timeout;
                std::vector<at::Tensor> xs = {x};
                return self->reduce(xs, opts);
              },
              py::arg("tensor"),
              py::arg("root"),
              py::arg("op") = ::c10d::ReduceOp::SUM,
              py::arg("timeout") = ::c10d::kUnsetTimeout,
              py::call_guard<py::gil_scoped_release>())
          .def(
              "allgather",
              &::c10d::Backend::allgather,
              py::arg("output_tensors"),
              py::arg("input_tensors"),
              py::arg("opts") = ::c10d::AllgatherOptions(),
              py::call_guard<py::gil_scoped_release>())
          .def(
              "all_gather_single",
              &::c10d::Backend::all_gather_single,
              py::arg("output"),
              py::arg("input"),
              py::arg("opts") = ::c10d::AllgatherOptions(),
              py::call_guard<py::gil_scoped_release>())
          // Deprecated alias of all_gather_single, kept for backward
          // compatibility. Bound to all_gather_single to avoid referencing the
          // deprecated C++ method.
          .def(
              "_allgather_base",
              &::c10d::Backend::all_gather_single,
              py::arg("output"),
              py::arg("input"),
              py::arg("opts") = ::c10d::AllgatherOptions(),
              py::call_guard<py::gil_scoped_release>())
          .def(
              "allgather",
              [](const c10::intrusive_ptr<::c10d::Backend>& self,
                 std::vector<at::Tensor>& output,
                 at::Tensor& input,
                 std::chrono::milliseconds timeout) {
                std::vector<std::vector<at::Tensor>> outputs = {output};
                std::vector<at::Tensor> inputs = {input};
                ::c10d::AllgatherOptions opts;
                opts.timeout = timeout;
                return self->allgather(outputs, inputs, opts);
              },
              py::arg("output_tensors"),
              py::arg("input_tensor"),
              py::arg("timeout") = ::c10d::kUnsetTimeout,
              py::call_guard<py::gil_scoped_release>())
          .def(
              "allgather_coalesced",
              &::c10d::Backend::allgather_coalesced,
              py::arg("output_lists"),
              py::arg("input_list"),
              py::arg("opts") = ::c10d::AllgatherOptions(),
              py::call_guard<py::gil_scoped_release>())
          .def(
              "gather",
              &::c10d::Backend::gather,
              py::arg("output_tensors"),
              py::arg("input_tensors"),
              py::arg("opts") = ::c10d::GatherOptions(),
              py::call_guard<py::gil_scoped_release>())
          .def(
              "gather",
              [](const c10::intrusive_ptr<::c10d::Backend>& self,
                 std::vector<at::Tensor>& output,
                 at::Tensor& input,
                 int rootRank,
                 std::chrono::milliseconds timeout) {
                ::c10d::GatherOptions opts;
                opts.rootRank = rootRank;
                opts.timeout = timeout;
                std::vector<std::vector<at::Tensor>> outputs{};
                if (!output.empty()) {
                  outputs.push_back(output);
                }
                std::vector<at::Tensor> inputs = {input};
                return self->gather(outputs, inputs, opts);
              },
              py::arg("output_tensors"),
              py::arg("input_tensor"),
              py::arg("root"),
              py::arg("timeout") = ::c10d::kUnsetTimeout,
              py::call_guard<py::gil_scoped_release>())
          .def(
              "gather_single",
              &::c10d::Backend::gather_single,
              py::arg("output"),
              py::arg("input"),
              py::arg("opts") = ::c10d::GatherOptions(),
              py::call_guard<py::gil_scoped_release>())
          // Deprecated alias of gather_single, kept for backward
          // compatibility. Bound to gather_single to avoid referencing the
          // deprecated C++ method.
          .def(
              "gather_into_tensor",
              &::c10d::Backend::gather_single,
              py::arg("output"),
              py::arg("input"),
              py::arg("opts") = ::c10d::GatherOptions(),
              py::call_guard<py::gil_scoped_release>())
          .def(
              "scatter",
              &::c10d::Backend::scatter,
              py::arg("output_tensors"),
              py::arg("input_tensors"),
              py::arg("opts") = ::c10d::ScatterOptions(),
              py::call_guard<py::gil_scoped_release>())
          .def(
              "scatter",
              [](const c10::intrusive_ptr<::c10d::Backend>& self,
                 at::Tensor& output,
                 std::vector<at::Tensor>& input,
                 int rootRank,
                 std::chrono::milliseconds timeout) {
                ::c10d::ScatterOptions opts;
                opts.rootRank = rootRank;
                opts.timeout = timeout;
                std::vector<std::vector<at::Tensor>> inputs{};
                if (!input.empty()) {
                  inputs.push_back(input);
                }
                std::vector<at::Tensor> outputs = {output};
                return self->scatter(outputs, inputs, opts);
              },
              py::arg("output_tensor"),
              py::arg("input_tensors"),
              py::arg("root"),
              py::arg("timeout") = ::c10d::kUnsetTimeout,
              py::call_guard<py::gil_scoped_release>())
          .def(
              "reduce_scatter",
              &::c10d::Backend::reduce_scatter,
              py::arg("output_tensors"),
              py::arg("input_tensors"),
              py::arg("opts") = ::c10d::ReduceScatterOptions(),
              py::call_guard<py::gil_scoped_release>())
          .def(
              "reduce_scatter",
              [](const c10::intrusive_ptr<::c10d::Backend>& self,
                 at::Tensor& output,
                 std::vector<at::Tensor>& input,
                 const ::c10d::ReduceOp& op,
                 std::chrono::milliseconds timeout) {
                std::vector<at::Tensor> outputs = {output};
                std::vector<std::vector<at::Tensor>> inputs = {input};
                ::c10d::ReduceScatterOptions opts;
                opts.reduceOp = op;
                opts.timeout = timeout;
                return self->reduce_scatter(outputs, inputs, opts);
              },
              py::arg("output_tensors"),
              py::arg("input_tensor"),
              py::arg("op") = ::c10d::ReduceOp::SUM,
              py::arg("timeout") = ::c10d::kUnsetTimeout,
              py::call_guard<py::gil_scoped_release>())
          .def(
              "reduce_scatter_single",
              &::c10d::Backend::reduce_scatter_single,
              py::arg("outputTensor"),
              py::arg("inputTensor"),
              py::arg("opts") = ::c10d::ReduceScatterOptions(),
              py::call_guard<py::gil_scoped_release>())
          // Deprecated alias of reduce_scatter_single, kept for backward
          // compatibility. Bound to reduce_scatter_single to avoid referencing
          // the deprecated C++ method.
          .def(
              "_reduce_scatter_base",
              &::c10d::Backend::reduce_scatter_single,
              py::arg("outputTensor"),
              py::arg("inputTensor"),
              py::arg("opts") = ::c10d::ReduceScatterOptions(),
              py::call_guard<py::gil_scoped_release>())
          .def(
              "all_to_all_single",
              &::c10d::Backend::all_to_all_single,
              py::arg("output_tensor"),
              py::arg("input_tensor"),
              py::arg("output_split_sizes"),
              py::arg("input_split_sizes"),
              py::arg("opts") = ::c10d::AllToAllOptions(),
              py::call_guard<py::gil_scoped_release>())
          // Deprecated alias of all_to_all_single, kept for backward
          // compatibility. Bound to all_to_all_single to avoid referencing the
          // deprecated C++ method.
          .def(
              "alltoall_base",
              &::c10d::Backend::all_to_all_single,
              py::arg("output_tensor"),
              py::arg("input_tensor"),
              py::arg("output_split_sizes"),
              py::arg("input_split_sizes"),
              py::arg("opts") = ::c10d::AllToAllOptions(),
              py::call_guard<py::gil_scoped_release>())
          .def(
              "alltoall_base",
              [](::c10d::Backend& self,
                 at::Tensor& output,
                 at::Tensor& input,
                 std::vector<int64_t>& outputSplitSizes,
                 std::vector<int64_t>& inputSplitSizes,
                 std::chrono::milliseconds timeout) {
                ::c10d::AllToAllOptions opts;
                opts.timeout = timeout;
                return self.all_to_all_single(
                    output, input, outputSplitSizes, inputSplitSizes, opts);
              },
              py::arg("output"),
              py::arg("input"),
              py::arg("output_split_sizes"),
              py::arg("input_split_sizes"),
              py::arg("timeout") = ::c10d::kUnsetTimeout,
              py::call_guard<py::gil_scoped_release>())
          .def(
              "alltoall",
              &::c10d::Backend::alltoall,
              py::arg("output_tensor"),
              py::arg("input_tensor"),
              py::arg("opts") = ::c10d::AllToAllOptions(),
              py::call_guard<py::gil_scoped_release>())
          .def(
              "send",
              &::c10d::Backend::send,
              py::arg("tensors"),
              py::arg("dstRank"),
              py::arg("tag"),
              py::call_guard<py::gil_scoped_release>())
          .def(
              "recv",
              &::c10d::Backend::recv,
              py::arg("tensors"),
              py::arg("srcRank"),
              py::arg("tag"),
              py::call_guard<py::gil_scoped_release>())
          .def(
              "recv_anysource",
              &::c10d::Backend::recvAnysource,
              py::call_guard<py::gil_scoped_release>())
          .def(
              "barrier",
              [](const c10::intrusive_ptr<::c10d::Backend>& self,
                 const ::c10d::BarrierOptions& opts) {
                return self->barrier(opts);
              },
              py::arg("opts") = ::c10d::BarrierOptions(),
              py::call_guard<py::gil_scoped_release>())
          .def(
              "_set_sequence_number_for_group",
              &::c10d::Backend::setSequenceNumberForGroup,
              py::call_guard<py::gil_scoped_release>())
          .def(
              "_get_sequence_number_for_group",
              &::c10d::Backend::getSequenceNumberForGroup,
              py::call_guard<py::gil_scoped_release>())
          .def(
              "monitored_barrier",
              [](const c10::intrusive_ptr<::c10d::Backend>& self,
                 const std::chrono::milliseconds& timeout,
                 bool waitAllRanks) {
                ::c10d::BarrierOptions opts;
                opts.timeout = timeout;
                self->monitoredBarrier(opts, waitAllRanks);
              },
              py::arg("timeout") = ::c10d::kUnsetTimeout,
              py::arg("wait_all_ranks") = false,
              py::call_guard<py::gil_scoped_release>())
          .def(
              "eager_connect_single_device",
              &::c10d::Backend::eagerConnectSingleDevice,
              py::call_guard<py::gil_scoped_release>())
          .def(
              "_get_backend_name",
              &::c10d::Backend::getBackendName,
              py::call_guard<py::gil_scoped_release>())
          .def(
              "_start_coalescing",
              &::c10d::Backend::startCoalescing,
              py::call_guard<py::gil_scoped_release>())
          .def(
              "_end_coalescing",
              &::c10d::Backend::endCoalescing,
              py::call_guard<py::gil_scoped_release>())
          .def(
              "supports_tensor_alloc",
              [](::c10d::Backend& self, c10::Device device) {
                return self.supportsTensorAlloc(device.index());
              },
              py::arg("device"),
              py::call_guard<py::gil_scoped_release>())
          .def(
              "allocate_tensor",
              [](::c10d::Backend& self,
                 long size,
                 c10::ScalarType dtype,
                 c10::Device device) {
                return self.allocateTensor(
                    size, at::TensorOptions().dtype(dtype).device(device));
              },
              py::arg("size"),
              py::kw_only(),
              py::arg("dtype"),
              py::arg("device"),
              py::call_guard<py::gil_scoped_release>())
          .def_property_readonly(
              "mem_allocator", &::c10d::Backend::getMemAllocator)
          .def("suspend", &::c10d::Backend::suspend)
          .def("resume", &::c10d::Backend::resume)
          .def("memory_stats", &::c10d::Backend::getMemoryStats, R"(
            Get the memory statistics of the backend.

            Returns:
              A dictionary containing the memory statistics.
            )")
          .def(
              "allreduce_sparse",
              &::c10d::Backend::allreduce_sparse,
              py::arg("tensors"),
              py::arg("opts") = ::c10d::AllreduceOptions(),
              py::call_guard<py::gil_scoped_release>())
          .def(
              "all_gather_single_coalesced",
              &::c10d::Backend::all_gather_single_coalesced,
              py::arg("outputs"),
              py::arg("inputs"),
              py::arg("opts") = ::c10d::AllgatherOptions(),
              py::call_guard<py::gil_scoped_release>())
          .def(
              "reduce_scatter_single_coalesced",
              &::c10d::Backend::reduce_scatter_single_coalesced,
              py::arg("outputs"),
              py::arg("inputs"),
              py::arg("opts") = ::c10d::ReduceScatterOptions(),
              py::call_guard<py::gil_scoped_release>())
          .def(
              "_register_on_completion_hook",
              [](const c10::intrusive_ptr<::c10d::Backend>& self,
                 py::object hook) {
                self->registerOnCompletionHook(
                    [hookWrapper =
                         ::c10d::PythonOnCompletionHook(std::move(hook))](
                        const std::shared_ptr<::c10d::WorkInfo>& workInfo) {
                      hookWrapper(workInfo);
                    });
              },
              py::arg("hook"),
              py::call_guard<py::gil_scoped_acquire>())
          .def(
              "_wait_for_pending_works",
              &::c10d::Backend::waitForPendingWorks,
              py::call_guard<py::gil_scoped_release>())
          .def(
              "_enable_collectives_timing",
              &::c10d::Backend::enableCollectivesTiming,
              py::call_guard<py::gil_scoped_acquire>())
          .def(
              "split",
              &::c10d::Backend::split,
              py::arg("store"),
              py::arg("ranks"),
              py::arg("opts"),
              py::call_guard<py::gil_scoped_release>())
          .def(
              "merge",
              &::c10d::Backend::merge,
              py::arg("store"),
              py::arg("opts"),
              py::arg("rank"),
              py::arg("size"),
              py::call_guard<py::gil_scoped_release>())
          .def(
              "_set_group_uid",
              &::c10d::Backend::setGroupUid,
              py::arg("pg_uid"),
              py::call_guard<py::gil_scoped_release>())
          .def_property(
              "bound_device_id",
              &::c10d::Backend::getBoundDeviceId,
              &::c10d::Backend::setBoundDeviceId)
          .def_property_readonly(
              "options",
              BACKEND_VIRTUAL_PROPERTY(getBackendOptions),
              R"(The backend's ``Backend.Options``.

Python subclasses may override this property and return ``None`` if they have no
backend-specific options. ``split()`` and ``merge()`` then receive a plain
``Backend.Options`` named after the backend, except that ``split()`` on the
group's default backend receives a copy of the ``opts`` passed to
``ProcessGroup.split_group`` (``pg_options`` for ``dist.split_group``), if any.
A ``timeout`` passed to ``split_group`` or ``merge_remote_group`` overrides the
received options' timeout.)")
          .def(
              "get_error",
              &::c10d::Backend::getError,
              py::call_guard<py::gil_scoped_release>());

#undef BACKEND_VIRTUAL_PROPERTY

  // base Backend::Options binding
  // TODO: Maybe we can consider how to merge this with
  // `DistributedBackendOptions`.
  auto backendOptions =
      py::class_<
          ::c10d::Backend::Options,
          c10::intrusive_ptr<::c10d::Backend::Options>,
          ::c10d::PyBackendOptions>(
          backend,
          "Options",
          R"(
Base class for all backend options implementations, such as the nccl
options :class:`~torch.distributed.ProcessGroupNCCL.Options`).

Python subclasses of this class are supported. Copies made by ``copy.copy``
and by ``split_group``/``merge_remote_group`` keep the subclass and a shallow
copy of its instance ``__dict__`` and ``__slots__``; ``copy.deepcopy`` deep
copies them. To customize copies made by ``copy.copy``, ``split_group`` and
``merge_remote_group``, override ``__copy__`` and start from
``super().__copy__()`` so the base fields are kept; ``copy.deepcopy`` does not
call ``__copy__``. Python subclasses of other backends' options classes are not
supported.
)")
          .def(
              init_nogil<
                  ::c10d::Backend::Options,
                  ::c10d::PyBackendOptions,
                  const std::string&,
                  const std::chrono::milliseconds&>(),
              py::arg("backend"),
              py::arg("timeout") = kProcessGroupDefaultTimeout)
          // On GIL builds, holding the GIL serializes with Python writes to
          // the source.
          .def(
              py::init(
                  [](const ::c10d::Backend::Options& other) {
                    return c10::make_intrusive<::c10d::Backend::Options>(other);
                  },
                  [](const ::c10d::Backend::Options& other)
                      -> c10::intrusive_ptr<::c10d::Backend::Options> {
                    return c10::make_intrusive<::c10d::PyBackendOptions>(other);
                  }),
              py::arg("other"),
              py::pos_only(),
              "Copy constructor; copies only the base Options fields.")
          .def(
              "__copy__",
              [](const py::object& self) {
                return copyBackendOptions(self, py::none());
              })
          .def(
              "__deepcopy__",
              [](const py::object& self, const py::dict& memo) {
                return copyBackendOptions(self, memo);
              },
              py::arg("memo"))
          .def_readonly("backend", &::c10d::Backend::Options::backend)
          .def_readwrite("_timeout", &::c10d::Backend::Options::timeout)
          .def_readwrite(
              "global_ranks_in_group",
              &::c10d::Backend::Options::global_ranks_in_group)
          .def_readwrite("group_name", &::c10d::Backend::Options::group_name)
          .def_readwrite("group_desc", &::c10d::Backend::Options::group_desc)
          .def_readwrite(
              "enable_reconfigure",
              &::c10d::Backend::Options::enable_reconfigure);

#ifdef USE_C10D_GLOO
  auto processGroupGloo =
      intrusive_ptr_no_gil_destructor_class_<::c10d::ProcessGroupGloo>(
          module, "ProcessGroupGloo", backend);

  // NOLINTNEXTLINE(bugprone-unused-raii)
  shared_ptr_class_<::gloo::transport::Device>(processGroupGloo, "Device");

  intrusive_ptr_class_<::c10d::ProcessGroupGloo::Options>(
      processGroupGloo, "_Options", backendOptions)
      .def(py::init<>())
      .def_readwrite("_devices", &::c10d::ProcessGroupGloo::Options::devices)
      .def_readwrite("_threads", &::c10d::ProcessGroupGloo::Options::threads);

  processGroupGloo
      .def_static(
          "create_device",
          [](const std::string& hostname,
             const std::string& interface,
             std::optional<bool> lazyInit_)
              -> std::shared_ptr<::gloo::transport::Device> {
            bool lazyInit =
                lazyInit_.value_or(::c10d::getDefaultGlooLazyInit());

            if (!hostname.empty()) {
              return ::c10d::ProcessGroupGloo::createDeviceForHostname(
                  hostname, lazyInit);
            }
            if (!interface.empty()) {
              return ::c10d::ProcessGroupGloo::createDeviceForInterface(
                  interface, lazyInit);
            }
            TORCH_CHECK_VALUE(
                false, "Specify either `hostname` or `interface` argument.");
          },
          py::arg("hostname") = "",
          py::arg("interface") = "",
          py::arg("lazy_init") = std::nullopt)
      .def_static(
          "create_default_device",
          [](std::optional<bool> lazyInit_) {
            bool lazyInit =
                lazyInit_.value_or(::c10d::getDefaultGlooLazyInit());

            return ::c10d::ProcessGroupGloo::createDefaultDevice(lazyInit);
          },
          py::arg("lazy_init") = std::nullopt);

  processGroupGloo
      .def(
          py::init(
              [](const c10::intrusive_ptr<::c10d::Store>& store,
                 int rank,
                 int size,
                 const c10::intrusive_ptr<::c10d::ProcessGroupGloo::Options>&
                     options) {
                // gil_scoped_release is not safe as a call_guard in init.
                // https://github.com/pybind/pybind11/issues/5473
                py::gil_scoped_release nogil{};

                return c10::make_intrusive<::c10d::ProcessGroupGloo>(
                    store, rank, size, options);
              }),
          py::arg("store"),
          py::arg("rank"),
          py::arg("size"),
          py::arg("options"),
          R"(Create a new ProcessGroupGloo instance.)")
      .def(
          py::init([](const c10::intrusive_ptr<::c10d::Store>& store,
                      int rank,
                      int size,
                      std::chrono::milliseconds timeout,
                      bool enable_reconfigure) {
            // gil_scoped_release is not safe as a call_guard in init.
            // https://github.com/pybind/pybind11/issues/5473
            py::gil_scoped_release nogil{};

            auto options =
                ::c10d::ProcessGroupGloo::Options::create_default(timeout);
            options->enable_reconfigure = enable_reconfigure;
            return c10::make_intrusive<::c10d::ProcessGroupGloo>(
                store, rank, size, options);
          }),
          py::arg("store"),
          py::arg("rank"),
          py::arg("size"),
          py::arg("timeout") = kProcessGroupDefaultTimeout,
          py::arg("enable_reconfigure") = false,
          R"(Create a new ProcessGroupGloo instance.)")
      .def(
          "_set_default_timeout",
          &::c10d::ProcessGroupGloo::setTimeout,
          py::arg("timeout"),
          py::call_guard<py::gil_scoped_release>())
      .def(
          "get_error",
          &::c10d::ProcessGroupGloo::getError,
          py::call_guard<py::gil_scoped_release>())
      .def_property_readonly(
          "options",
          &::c10d::ProcessGroupGloo::getOptions,
          R"(Return the options used to create this ProcessGroupGloo instance.)");

  // ProcessGroupWrapper is a wrapper pg that includes a helper gloo process
  // group. It can be used to validate collective calls across processes by
  // checking the op type and input tensor shapes.
  auto processGroupWrapper =
      intrusive_ptr_no_gil_destructor_class_<::c10d::ProcessGroupWrapper>(
          module, "_ProcessGroupWrapper", backend)
          .def(
              py::init(
                  [](const c10::intrusive_ptr<::c10d::Backend>& backend,
                     const c10::intrusive_ptr<::c10d::Backend>& gloo_backend) {
                    // Keep the backend's Python object alive while the wrapper
                    // holds it.
                    ::c10d::PyBackend::initSlotAndCast(py::cast(backend));
                    // gil_scoped_release is not safe as a call_guard in init.
                    // https://github.com/pybind/pybind11/issues/5473
                    py::gil_scoped_release nogil{};
                    return c10::make_intrusive<::c10d::ProcessGroupWrapper>(
                        backend, gloo_backend);
                  }),
              py::arg("backend"),
              py::arg("gloo_backend"))
          .def_property_readonly(
              "wrapped_pg", &::c10d::ProcessGroupWrapper::getWrappedPg)
          .def_property_readonly(
              "options", &::c10d::ProcessGroupWrapper::getBackendOptions)
          .def(
              "get_error",
              &::c10d::ProcessGroupWrapper::getError,
              py::call_guard<py::gil_scoped_release>());
#endif

#ifdef USE_C10D_NCCL
  auto processGroupNCCL2 =
      intrusive_ptr_no_gil_destructor_class_<::c10d::nccl2::ProcessGroupNCCL>(
          module, "ProcessGroupNCCL2", backend);
  processGroupNCCL2
      .def_static(
          "get_build_nccl_version",
          [] { return std::make_tuple(NCCL_MAJOR, NCCL_MINOR, NCCL_PATCH); })
      .def_static("get_runtime_nccl_version", [] {
        return ::c10d::getNcclVersionTuple();
      });

#ifdef NCCL_HAS_CTA_POLICY
  processGroupNCCL2.def_property_readonly_static(
      "NCCL_CTA_POLICY_DEFAULT",
      [](const py::object&) { return NCCL_CTA_POLICY_DEFAULT; });
  processGroupNCCL2.def_property_readonly_static(
      "NCCL_CTA_POLICY_EFFICIENCY",
      [](const py::object&) { return NCCL_CTA_POLICY_EFFICIENCY; });
#ifdef NCCL_CTA_POLICY_ZERO // requires NCCL version >= 2.28
  processGroupNCCL2.def_property_readonly_static(
      "NCCL_CTA_POLICY_ZERO",
      [](const py::object&) { return NCCL_CTA_POLICY_ZERO; });
#endif // NCCL_CTA_POLICY_ZERO
#endif // NCCL_HAS_CTA_POLICY

  module.def(
      "_get_intra_node_comm_usage_counter",
      &::c10d::intra_node_comm::getIntraNodeCommUsageCounter);

  py::class_<ncclConfig_t>(
      processGroupNCCL2,
      "NCCLConfig",
      R"(
ncclConfig_t data type for configuring NCCL communicators.
See https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/api/types.html#ncclconfig-t
for details.
)")
      .def(py::init([]() {
        ncclConfig_t defaultCfg = NCCL_CONFIG_INITIALIZER;
        return std::make_unique<ncclConfig_t>(defaultCfg);
      }))
      .def_readwrite("blocking", &ncclConfig_t::blocking)
      .def_readwrite("cga_cluster_size", &ncclConfig_t::cgaClusterSize)
      .def_readwrite("min_ctas", &ncclConfig_t::minCTAs)
      .def_readwrite("max_ctas", &ncclConfig_t::maxCTAs)
      .def_readwrite("split_share", &ncclConfig_t::splitShare)
#ifdef NCCL_HAS_QOS
      .def_readwrite("traffic_class", &ncclConfig_t::trafficClass)
#endif
#ifdef NCCL_HAS_COLLNET
      .def_readwrite("collnet_enable", &ncclConfig_t::collnetEnable)
#endif
#ifdef NCCL_HAS_CTA_POLICY
      .def_readwrite("cta_policy", &ncclConfig_t::CTAPolicy)
#endif
#ifdef NCCL_HAS_NVLS_CTAS
      .def_readwrite("nvls_ctas", &ncclConfig_t::nvlsCTAs)
#endif
#ifdef NCCL_HAS_NVLS_HOST_MODE
      .def_readwrite("nvls_host_mode", &ncclConfig_t::nvlsHostMode)
#endif
#ifdef NCCL_HAS_MAX_P2P_PEERS
      .def_readwrite("max_p2p_peers", &ncclConfig_t::maxP2pPeers)
#endif
#ifdef NCCL_HAS_COMM_NAME
      .def_property(
          "comm_name",
          [](const ncclConfig_t& self) { return self.commName; },
          [](ncclConfig_t& self, const char* tmp) {
            self.commName = strdup(tmp);
          })
#endif
#ifdef NCCL_HAS_HOST_CFT_MODE
      .def_readwrite(
          "host_cft_mode",
          &ncclConfig_t::hostCftMode,
          "Whether NCCL creates CFT (Compute Fabric Transport) logical "
          "endpoints for this communicator (ncclHostCftMode_t): 1 = enable "
          "(fail communicator init if the stack cannot support them), 2 = "
          "disable, 3 = fallback (create them if possible, silently proceed "
          "without otherwise). Defaults to disable: the endpoints are a "
          "limited per-device resource, so host-side CFT is opt-in. Must be "
          "identical on every rank and set before the communicator is "
          "created. Requires NCCL >= 2.31.2 built with CUDA >= 13.3, a "
          "driver reporting CUDA >= 13.3, and a GPU with logical-endpoint "
          "support (sm_100+); NCCL_CFT_ENABLE=0 disables CFT globally.")
#endif
      .def(
          "unsafe_get_ptr",
          [](const ncclConfig_t& self) {
            return reinterpret_cast<uintptr_t>(&self);
          })
      .def_property(
          "net_name",
          [](const ncclConfig_t& self) { return self.netName; },
          // Note: NCCL calls free on the netName pointer
          // when destroying the communicator. So memory
          // shouldn't leak because of allocation in strdup.
          [](ncclConfig_t& self, const char* tmp) {
            self.netName = strdup(tmp);
          })
      .def(
          "__copy__",
          [](const ncclConfig_t& self) { return ncclConfig_t(self); })
      .def(
          "__deepcopy__",
          [](const ncclConfig_t& self, const py::dict& /*memo*/) {
            return ncclConfig_t(self);
          },
          py::arg("memo"));

  intrusive_ptr_class_<::c10d::NCCLOptions>(
      processGroupNCCL2,
      "Options",
      backendOptions,
      R"(
ProcessGroup options for the NCCL backend

Arguments:
    is_high_priority_stream (bool, optional): flag to enable/disable process
            group to pick up high priority cuda streams. It lets CUDA driver
            to prioritize NCCL kernels when there are compute kernels waiting.
            Default is False.

Attributes:
    config (NCCLConfig): configures NCCL communicators (only available for
            builds using NCCL 2.17+). This can be used to improve
            communication-computation overlap for NCCL kernels by tuning
            available parameters in the config. See
            https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/api/types.html#ncclconfig-t
            for details.
    lazy_init (bool): nccl2 only. Create the communicator on the first
            operation instead of when the group is bound to a device, so a
            group that never communicates allocates no NCCL resources. Such a
            group can't be split from until its first operation. Default is
            False.
    encryption_psk (str, optional): nccl2 only. Pre-shared key NCCL uses to
            encrypt and authenticate its built-in TCP sockets (bootstrap,
            proxy, RAS, socket transport and InfiniBand connection setup)
            with TLS 1.3. GPU data paths, external net plugins and the c10d
            Store are not encrypted. The key is process-global and applies to
            every NCCL user in the process: set it on the first nccl2 group,
            identically on every rank, before any other NCCL communicator
            exists (only earlier nccl2 groups are checked). Later groups must
            pass the same key or none. Ranks with mismatched keys may hang
            rather than error. NCCL requires at least 32 bytes; use a
            uniformly random secret (e.g. ``secrets.token_hex(32)``), not a
            passphrase. Requires NCCL 2.32.3+ built with
            ``TLS_BACKEND=OPENSSL3`` with ``libcrypto.so.3`` and
            ``libssl.so.3`` available at runtime; otherwise group or
            communicator creation fails. On ROCm, the same applies to RCCL
            2.32.3+ (ROCm 10.2+). Groups must not
            be constructed concurrently while a key is being set. If None and
            no key has been applied yet, the ``TORCH_NCCL_ENCRYPTION_PSK``
            environment variable is used when non-empty, so setting it after
            a keyless first group makes later group creation fail. The key
            persists for the life of the process, across
            ``destroy_process_group``. Default is None.

Example::
    >>> import torch.distributed as dist
    >>>
    >>> nccl_options = dist.ProcessGroupNCCL.Options(is_high_priority_stream=True)
    >>> # For builds using NCCL 2.17+, configure communicators
    >>> nccl_options.config.cga_cluster_size = 2
    >>> nccl_options.config.max_ctas = 4
    >>> nccl_options.config.min_ctas = 2
    >>> nccl_options.config.split_share = 1
    >>> # initialize a nccl process group with the options just created
    >>> dist.init_process_group("nccl", pg_options=nccl_options)
      )")
      .def(py::init<bool>(), py::arg("is_high_priority_stream") = false)
      .def_readwrite("config", &::c10d::NCCLOptions::config)
      .def_readwrite(
          "is_high_priority_stream",
          &::c10d::NCCLOptions::is_high_priority_stream)
      .def_readwrite("split_from", &::c10d::NCCLOptions::split_from)
      .def_readwrite("split_color", &::c10d::NCCLOptions::split_color)
      .def_readwrite("lazy_init", &::c10d::NCCLOptions::lazy_init)
      .def_readwrite("encryption_psk", &::c10d::NCCLOptions::encryption_psk)
      .def_readwrite(
          "use_pg_for_symm_mem_rendezvous",
          &::c10d::NCCLOptions::use_pg_for_symm_mem_rendezvous)
      .def(
          "__copy__",
          [](const ::c10d::NCCLOptions& self) {
            return ::c10d::NCCLOptions(self);
          })
      .def(
          "__deepcopy__",
          [](const ::c10d::NCCLOptions& self, const py::dict& /*memo*/) {
            return ::c10d::NCCLOptions(self);
          },
          py::arg("memo"));

#ifdef USE_C10D_NCCL_LEGACY
  initNCCLLegacyBindings(module);
#else
  module.attr("ProcessGroupNCCL") = processGroupNCCL2;
#endif // USE_C10D_NCCL_LEGACY

#endif

#ifdef USE_C10D_MPI
  auto processGroupMPI =
      intrusive_ptr_no_gil_destructor_class_<::c10d::ProcessGroupMPI>(
          module, "ProcessGroupMPI", backend);

  // Define static create function instead of a constructor, because
  // this function may return null. This happens if this process is not
  // part of a sub group that is to be created.
  processGroupMPI.def_static(
      "create",
      [](std::vector<int> ranks) {
        return ::c10d::ProcessGroupMPI::createProcessGroupMPI(std::move(ranks));
      },
      py::call_guard<py::gil_scoped_release>());
#endif

#ifdef USE_C10D_XCCL
  auto processGroupXCCL =
      intrusive_ptr_no_gil_destructor_class_<::c10d::ProcessGroupXCCL>(
          module, "ProcessGroupXCCL", backend)
          .def(
              py::init([](const c10::intrusive_ptr<::c10d::Store>& store,
                          int rank,
                          int size,
                          c10::intrusive_ptr<::c10d::ProcessGroupXCCL::Options>
                              options) {
                // gil_scoped_release is not safe as a call_guard in init.
                // https://github.com/pybind/pybind11/issues/5473
                py::gil_scoped_release nogil{};
                return c10::make_intrusive<::c10d::ProcessGroupXCCL>(
                    store, rank, size, std::move(options));
              }),
              py::arg("store"),
              py::arg("rank"),
              py::arg("size"),
              py::arg("options"),
              R"(Create a new ProcessGroupXCCL instance.)")
          .def(
              py::init([](const c10::intrusive_ptr<::c10d::Store>& store,
                          int rank,
                          int size) {
                // gil_scoped_release is not safe as a call_guard in init.
                // https://github.com/pybind/pybind11/issues/5473
                py::gil_scoped_release nogil{};

                auto options = ::c10d::ProcessGroupXCCL::Options::create();
                options->is_high_priority_stream = false;
                return c10::make_intrusive<::c10d::ProcessGroupXCCL>(
                    store, rank, size, options);
              }),
              py::arg("store"),
              py::arg("rank"),
              py::arg("size"),
              R"(Create a new ProcessGroupXCCL instance.)")
          .def_property_readonly(
              "options",
              &::c10d::ProcessGroupXCCL::getOptions,
              R"(Return the options used to create this ProcessGroupXCCL instance.)")
          .def_property_readonly(
              "uid", &::c10d::ProcessGroupXCCL::getUid, R"(Return the uid.)")
          .def(
              "_set_enable_nan_check",
              [](const c10::intrusive_ptr<::c10d::ProcessGroupXCCL>& self,
                 bool enable_nan_check) {
                self->setEnableNanCheck(enable_nan_check);
              },
              py::arg("enable_nan_check"),
              py::call_guard<py::gil_scoped_release>())
          .def(
              "_is_initialized",
              &::c10d::ProcessGroupXCCL::isInitialized,
              py::call_guard<py::gil_scoped_release>())
          .def(
              "_set_default_timeout",
              &::c10d::ProcessGroupXCCL::setTimeout,
              py::arg("timeout"),
              py::call_guard<py::gil_scoped_release>());

  intrusive_ptr_class_<::c10d::ProcessGroupXCCL::Options>(
      processGroupXCCL, "Options", backendOptions)
      .def(py::init<bool>(), py::arg("is_high_priority_stream") = false)
      .def_readwrite(
          "is_high_priority_stream",
          &::c10d::ProcessGroupXCCL::Options::is_high_priority_stream);
  module
      .def(
          "_dump_xccl_trace",
          [](std::optional<bool> includeCollectives,
             std::optional<bool> includeStackTraces,
             std::optional<bool> onlyActive) {
            return py::bytes(::c10d::dump_xccl_trace(
                includeCollectives.value_or(true),
                includeStackTraces.value_or(true),
                onlyActive.value_or(false)));
          },
          py::arg("includeCollectives") = std::optional<bool>(),
          py::arg("includeStackTraces") = std::optional<bool>(),
          py::arg("onlyActive") = std::optional<bool>(),
          R"(
Arguments:
    includeCollectives(bool, optional): Whether to include collective work traces. Default is True.
    includeStackTraces(bool, optional): Whether to include stacktraces in the collective work traces. Default is True.
    onlyActive (bool, optional): Whether to only include active collective work traces. Default is False.
Returns:
    Stringified pickle work traces.
    Default settings return everything - i.e. contains XCCL comm dumps and collective traces.
      )")
      .def(
          "_dump_xccl_trace_json",
          [](std::optional<bool> includeCollectives,
             std::optional<bool> onlyActive) {
            return py::bytes(::c10d::dump_xccl_trace_json(
                includeCollectives.value_or(true), onlyActive.value_or(false)));
          },
          py::arg("includeCollectives") = std::optional<bool>(),
          py::arg("onlyActive") = std::optional<bool>(),
          R"(
Arguments:
    includeCollectives(bool, optional): Whether to include collective work traces. Default is True.
    onlyActive (bool, optional): Whether to only include active collective work traces. Default is False.
Returns:
    Stringified json work traces.
    Default settings return everything - i.e. contains comm dumps and collective traces.)")
      .def("get_xccl_version", [] { return ::c10d::getXcclVersion(); });
  module.def(
      "_reset_fr_recording_xccl",
      []() { ::c10d::reset_xccl_trace(); },
      "API to reset Flight recorder recording when it comes to fault tolerance.");

#endif

#ifdef USE_C10D_NCCL
  processGroupNCCL2
      .def(
          py::init(
              [](const c10::intrusive_ptr<::c10d::Store>& store,
                 int rank,
                 int size,
                 c10::intrusive_ptr<::c10d::nccl2::ProcessGroupNCCL::Options>
                     options,
                 std::optional<at::Device> device_id) {
                // gil_scoped_release is not safe as a call_guard in init.
                // https://github.com/pybind/pybind11/issues/5473
                py::gil_scoped_release nogil{};
                auto backend =
                    c10::make_intrusive<::c10d::nccl2::ProcessGroupNCCL>(
                        store, rank, size, std::move(options));
                backend->setBoundDeviceId(device_id);
                return backend;
              }),
          py::arg("store"),
          py::arg("rank"),
          py::arg("size"),
          py::arg("options"),
          py::arg("device_id") = std::nullopt,
          R"(Create a new ProcessGroupNCCL2 instance.)")
      .def(
          py::init([](const c10::intrusive_ptr<::c10d::Store>& store,
                      int rank,
                      int size) {
            py::gil_scoped_release nogil{};
            auto options = ::c10d::nccl2::ProcessGroupNCCL::Options::create();
            auto backend = c10::make_intrusive<::c10d::nccl2::ProcessGroupNCCL>(
                store, rank, size, options);
            backend->setBoundDeviceId(std::nullopt);
            return backend;
          }),
          py::arg("store"),
          py::arg("rank"),
          py::arg("size"),
          R"(Create a new ProcessGroupNCCL2 instance.)")
      .def(
          "get_error",
          &::c10d::nccl2::ProcessGroupNCCL::getError,
          py::call_guard<py::gil_scoped_release>())
      .def(
          "register_mem_pool",
          &::c10d::nccl2::ProcessGroupNCCL::registerMemPool,
          py::arg("pool"),
          py::arg("symm") = false,
          R"(Register ``pool``'s segments with this communicator. With ``symm=True``, its segments also get symmetric windows; this is collective, as are later allocations from the pool. Call :meth:`deregister_mem_pool` before re-registering with a different ``symm``.)")
      .def(
          "deregister_mem_pool",
          &::c10d::nccl2::ProcessGroupNCCL::deregisterMemPool,
          py::arg("pool"),
          R"(Deregister ``pool`` from this communicator and tear down its segment windows.)")
      .def(
          "perform_nocolor_split",
          &::c10d::nccl2::ProcessGroupNCCL::performNocolorSplit)
      .def("_comm_ptr", &::c10d::nccl2::ProcessGroupNCCL::getCommPtr)
      .def_property_readonly(
          "comm_ptr",
          &::c10d::nccl2::ProcessGroupNCCL::getCommPtr,
          R"(
            This process group's ``ncclComm_t``, as an opaque handle.

            The process group holds a single communicator, created in its
            constructor, so the value does not depend on the current device.

            .. warning ::
                The communicator is owned by the process group. Do not modify
                or free it. Collectives launched into it from outside the
                process group are not monitored by the watchdog, so check the
                communicator's readiness before launching any.
            )")
      .def_property_readonly(
          "options",
          &::c10d::nccl2::ProcessGroupNCCL::getBackendOptions,
          R"(Return the options used to create this ProcessGroupNCCL2 instance.)");

  intrusive_ptr_no_gil_destructor_class_<::c10d::nccl2::ProcessGroupNCCLLazy>(
      module, "ProcessGroupNCCLLazy", backend)
      .def(
          py::init([](const c10::intrusive_ptr<::c10d::Store>& store,
                      int rank,
                      int size,
                      const c10::intrusive_ptr<
                          ::c10d::nccl2::ProcessGroupNCCL::Options>& options,
                      std::optional<at::Device> device_id) {
            py::gil_scoped_release nogil{};
            auto backend =
                c10::make_intrusive<::c10d::nccl2::ProcessGroupNCCLLazy>(
                    store, rank, size, options);
            backend->setBoundDeviceId(device_id);
            return backend;
          }),
          py::arg("store"),
          py::arg("rank"),
          py::arg("size"),
          py::arg("options"),
          py::arg("device_id") = std::nullopt,
          R"(Create a new ProcessGroupNCCLLazy instance.)")
      .def(
          py::init([](const c10::intrusive_ptr<::c10d::Store>& store,
                      int rank,
                      int size) {
            py::gil_scoped_release nogil{};
            auto options = ::c10d::nccl2::ProcessGroupNCCL::Options::create();
            auto backend =
                c10::make_intrusive<::c10d::nccl2::ProcessGroupNCCLLazy>(
                    store, rank, size, options);
            backend->setBoundDeviceId(std::nullopt);
            return backend;
          }),
          py::arg("store"),
          py::arg("rank"),
          py::arg("size"),
          R"(Create a new ProcessGroupNCCLLazy instance.)")
      .def(
          "get_error",
          &::c10d::nccl2::ProcessGroupNCCLLazy::getError,
          py::call_guard<py::gil_scoped_release>())
      .def(
          "_num_active_channels",
          &::c10d::nccl2::ProcessGroupNCCLLazy::numActiveChannels,
          py::call_guard<py::gil_scoped_release>())
      .def(
          "perform_nocolor_split",
          [](::c10d::nccl2::ProcessGroupNCCLLazy& self, at::Device device) {
            self.getPrimary()->performNocolorSplit(device);
          })
      .def(
          "register_mem_pool",
          [](::c10d::nccl2::ProcessGroupNCCLLazy& self,
             at::cuda::MemPool* pool,
             bool symm) { self.getPrimary()->registerMemPool(pool, symm); },
          py::arg("pool"),
          py::arg("symm") = false,
          R"(Register ``pool``'s segments with the primary communicator. With ``symm=True``, its segments also get symmetric windows; this is collective, as are later allocations from the pool. Call :meth:`deregister_mem_pool` before re-registering with a different ``symm``.)")
      .def(
          "deregister_mem_pool",
          [](::c10d::nccl2::ProcessGroupNCCLLazy& self,
             at::cuda::MemPool* pool) {
            self.getPrimary()->deregisterMemPool(pool);
          },
          py::arg("pool"),
          R"(Deregister ``pool`` from the primary communicator and tear down its segment windows.)")
      .def(
          "_comm_ptr",
          [](::c10d::nccl2::ProcessGroupNCCLLazy& self) {
            return self.getPrimary()->getCommPtr();
          })
      .def_property_readonly(
          "comm_ptr",
          [](::c10d::nccl2::ProcessGroupNCCLLazy& self) {
            return self.getPrimary()->getCommPtr();
          },
          R"(The primary communicator's ``ncclComm_t``, as an opaque handle.)")
      .def_property_readonly(
          "options",
          [](::c10d::nccl2::ProcessGroupNCCLLazy& self) {
            return c10::static_intrusive_pointer_cast<
                ::c10d::nccl2::ProcessGroupNCCL::Options>(
                self.getBackendOptions());
          },
          R"(Return the options used to create this ProcessGroupNCCLLazy instance.)");
#endif

#ifdef USE_C10D_UCC
  auto processGroupUCC =
      intrusive_ptr_no_gil_destructor_class_<::c10d::ProcessGroupUCC>(
          module, "ProcessGroupUCC", backend)
          .def(
              py::init([](const c10::intrusive_ptr<::c10d::Store>& store,
                          int rank,
                          int size,
                          const std::chrono::milliseconds& timeout) {
                // gil_scoped_release is not safe as a call_guard in init.
                // https://github.com/pybind/pybind11/issues/5473
                py::gil_scoped_release nogil{};

                return c10::make_intrusive<::c10d::ProcessGroupUCC>(
                    store, rank, size, timeout);
              }),
              py::arg("store"),
              py::arg("rank"),
              py::arg("size"),
              py::arg("timeout") = kProcessGroupDefaultTimeout);
#endif

  return backend;
}

} // namespace torch::distributed::c10d
