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

#include <torch/csrc/distributed/c10d/comm.hpp>
#include <torch/csrc/distributed/c10d/debug.h>
#include <torch/csrc/distributed/c10d/logger.hpp>
#include <torch/csrc/distributed/c10d/reducer.hpp>

#include <torch/csrc/Exceptions.h>
#include <torch/csrc/distributed/c10d/python_comm_hook.h>
#include <torch/csrc/jit/python/pybind_utils.h>
#include <torch/csrc/utils/object_ptr.h>
#include <torch/csrc/utils/pybind.h>

#include <torch/custom_class.h>

namespace {

#ifdef USE_C10D_NCCL

bool acquire_gil() {
  // basically if this function can acquire the gil, it will return quickly.
  // if not, it will hang forever.  The idea is to call this from a thread
  // wrapped in a future, and then check the future after a timeout, to
  // determine whether we're facing gil contention.
  if (Py_IsInitialized()) {
    pybind11::gil_scoped_acquire gil;
    return true;
  }

  // If we end up here, its probably still a "pass" from the perspective of
  // checking whether python is stuck. but currently we don't check the return
  // value of this function anyway, just check whether it returned quickly vs
  // timing out.  Taking a long time is the main sign of trouble.  Fast return
  // with true or with false is both OK from the perspective of debugging python
  // hangs.
  return false;
}

bool registerGilChecker() {
  c10d::get_gil_checker() = &acquire_gil;
  return true;
}

static bool registered = registerGilChecker();
#endif // USE_C10D_NCCL

#ifdef USE_C10D_GLOO

std::optional<std::array<int64_t, 3>> get_python_gc_counts() {
  if (!Py_IsInitialized()) {
    return std::nullopt;
  }
  pybind11::gil_scoped_acquire gil;
  py::tuple counts =
      py::module_::import("gc").attr("get_count")().cast<py::tuple>();
  return std::array<int64_t, 3>{
      counts[0].cast<int64_t>(),
      counts[1].cast<int64_t>(),
      counts[2].cast<int64_t>()};
}

bool registerGcCountGetter() {
  c10d::get_gc_count_getter() = &get_python_gc_counts;
  return true;
}

static bool registered_gc_count_getter = registerGcCountGetter();
#endif // USE_C10D_GLOO

} // anonymous namespace

namespace torch::distributed::c10d {

namespace {

template <typename Options>
py::object getCollectiveConfig(const Options& options) {
  if (!options.config.has_value()) {
    return py::none();
  }
  return torch::jit::toPyObject(options.config.value());
}

template <typename Options>
void setCollectiveConfig(Options& options, const py::object& config) {
  if (config.is_none()) {
    options.config = std::nullopt;
    return;
  }
  // Generic Python configs are passed as their attribute dictionaries.
  TORCH_CHECK_TYPE(
      py::isinstance<py::dict>(config) || py::hasattr(config, "__dict__"),
      "Collective config must be a dict or an object with __dict__, got ",
      std::string(py::str(py::type::of(config).attr("__name__"))));
  auto values =
      py::isinstance<py::dict>(config) ? config : config.attr("__dict__");
  static const auto type =
      c10::DictType::create(c10::StringType::get(), c10::AnyType::get());
  options.config = torch::jit::toIValue(values, type)
                       .to<c10::Dict<std::string, c10::IValue>>();
}

using SymmetricMemoryPtr =
    c10::intrusive_ptr<::c10d::symmetric_memory::SymmetricMemory>;

// Host-side CFT (Compute Fabric Transport) logical-endpoint coordinates for a
// symmetric memory buffer, as the `(le_id, le_offset)` pair that the
// device-side `ncclCft` put/get/red family takes. Returned as plain ints so
// they can be handed straight to a custom kernel; `le_offset` is a byte
// offset, so advancing into the buffer is just `le_offset + n`.
//
// Spelled as two complementary `#if` blocks rather than `#if`/`#else`: an
// `#else` anywhere in this file sends clang-format down the alternate branch,
// where it then reformats unrelated code thousands of lines below.
#if defined(USE_C10D_NCCL) && defined(NCCL_HAS_SYMMEM_SUPPORT)
::c10d::symmetric_memory::NCCLSymmetricMemory* asNcclSymmetricMemory(
    const SymmetricMemoryPtr& symm_mem) {
  auto* mem = dynamic_cast<::c10d::symmetric_memory::NCCLSymmetricMemory*>(
      symm_mem.get());
  TORCH_CHECK(
      mem != nullptr,
      "CFT handles are only available on the NCCL symmetric memory backend");
  return mem;
}

// Both queries raise on their own when the build predates the host-side CFT
// API, so there is nothing extra to check here.
std::tuple<int64_t, int64_t> getPeerCftHandle(
    const SymmetricMemoryPtr& symm_mem,
    int64_t peer) {
  auto* mem = asNcclSymmetricMemory(symm_mem);
  const auto handle = mem->get_peer_cft_handle(static_cast<int>(peer));
  return {handle.le_id, static_cast<int64_t>(handle.le_offset)};
}

std::tuple<int64_t, int64_t> getMultimemCftHandle(
    const SymmetricMemoryPtr& symm_mem) {
  auto* mem = asNcclSymmetricMemory(symm_mem);
  const auto handle = mem->get_multimem_cft_handle();
  return {handle.le_id, static_cast<int64_t>(handle.le_offset)};
}
#endif

#if !defined(USE_C10D_NCCL) || !defined(NCCL_HAS_SYMMEM_SUPPORT)
constexpr const char* kNoNcclSymmMem =
    "CFT handles require a build with NCCL symmetric memory support";

std::tuple<int64_t, int64_t> getPeerCftHandle(
    const SymmetricMemoryPtr& /* symm_mem */,
    int64_t /* peer */) {
  TORCH_CHECK(false, kNoNcclSymmMem);
}

std::tuple<int64_t, int64_t> getMultimemCftHandle(
    const SymmetricMemoryPtr& /* symm_mem */) {
  TORCH_CHECK(false, kNoNcclSymmMem);
}
#endif

// Called from DDP's Python API to create a c10d Python comm hook object.
// The input state and callable comm_hook are Python objects. It later calls
// register_comm_hook function of the reducer input to register the hook.
void _register_comm_hook(
    ::c10d::Reducer& reducer,
    py::object state,
    py::object comm_hook) {
  reducer.register_comm_hook(std::make_unique<::c10d::PythonCommHook>(
      std::move(state), std::move(comm_hook)));
}

// Called from DDP's Python API to create a c10d C++ comm hook.
// The input is an enum hook type. It later calls register_builtin_comm_hook
// function of the reducer input to set the hook type.
void _register_builtin_comm_hook(
    ::c10d::Reducer& reducer,
    ::c10d::BuiltinCommHookType comm_hook_type) {
  reducer.register_builtin_comm_hook(comm_hook_type);
}

// Customize the metaclass of ::c10d::ReduceOp for the backward compatibility.
// https://github.com/pytorch/pytorch/pull/84243 changed ::c10d::ReduceOp to
// struct from enum, sacrificing some of the Python built-in function supports
// such as `isinstance` (see https://github.com/pytorch/pytorch/issues/87191)
// and `copy` (see
// https://github.com/pytorch/pytorch/pull/87303#discussion_r1002879700). Below,
// we define a custom `isinstance` in CPython/pybind11
// (`reduceopmeta___instancecheck__`) and modify the default metaclass of
// pybind11 (`GetReduceOpMetaclass`) so that
// `isinstance(torch.distributed.ReduceOp.SUM, torch.distributed.ReduceOp)`
// returns :obj:`True` as if `ReduceOp` is enum.
// Ref:
//   - https://docs.python.org/3/extending/newtypes_tutorial.html
//   - https://docs.python.org/3/c-api/typeobj.html?highlight=tp_methods
//   - https://github.com/pybind/pybind11/issues/2696
static PyObject* reduceopmeta___instancecheck__(
    PyObject* self,
    PyObject* args) {
  if (Py_TYPE(self) == Py_TYPE(args)) {
    Py_RETURN_TRUE;
  }
  if (std::string_view(args->ob_type->tp_name).find("RedOpType") !=
      std::string_view::npos) {
    Py_RETURN_TRUE;
  }
  Py_RETURN_FALSE;
}
// NOLINTNEXTLINE(*c-arrays)
static PyMethodDef reduceopmeta_methods[] = {
    {"__instancecheck__",
     reduceopmeta___instancecheck__,
     METH_O,
     "Custom `__instancecheck__` for ReduceOp"},
    {nullptr, nullptr}};
PyTypeObject* GetReduceOpMetaclass() {
  static auto* metaclass = [] {
    PyTypeObject* base_metaclass =
        pybind11::detail::get_internals().default_metaclass;
    // NOLINTNEXTLINE(*c-arrays)
    PyType_Slot slots[] = {
        {Py_tp_base, base_metaclass},
        {Py_tp_methods, reduceopmeta_methods},
        {0},
    };
    PyType_Spec spec = {};
    spec.name = "torch._C._distributed_c10d._ReduceOpMeta";
    // NOLINTNEXTLINE(*-narrowing-conversions)
    spec.basicsize = base_metaclass->tp_basicsize;
    spec.flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE;
    spec.slots = slots;
    PyTypeObject* metaclass =
        reinterpret_cast<PyTypeObject*>(PyType_FromSpec(&spec));
    if (!metaclass)
      throw py::error_already_set();
    return metaclass;
  }();
  return metaclass;
}

PyObject* c10d_init(PyObject* /*_unused*/, PyObject* /*noargs*/) {
  C10_LOG_API_USAGE_ONCE("c10d.python.import");

  auto c10d_module = THPObjectPtr(PyImport_ImportModule("torch.distributed"));
  TORCH_CHECK_PYTHON(c10d_module);

  auto torch_C_module = THPObjectPtr(PyImport_ImportModule("torch._C"));
  TORCH_CHECK_PYTHON(torch_C_module);

  auto torch_C_m = py::handle(torch_C_module).cast<py::module>();
  auto m =
      torch_C_m.def_submodule("_distributed_c10d", "distributed c10d bindings");

  auto module = py::handle(m).cast<py::module>();

  module
      .def(
          "_register_comm_hook",
          &_register_comm_hook,
          py::arg("reducer"),
          py::arg("state"),
          py::arg("comm_hook"),
          py::call_guard<py::gil_scoped_release>())
      .def(
          "_register_builtin_comm_hook",
          &_register_builtin_comm_hook,
          py::arg("reducer"),
          py::arg("comm_hook_type"));

  shared_ptr_class_<::c10d::GradBucket>(
      module,
      "GradBucket",
      R"(
This class mainly passes a flattened gradient tensor
(returned by :meth:`~torch.distributed.GradBucket.buffer`)
to DDP communication hook.
This tensor can be further decomposed into a list of per-parameter tensors within this bucket
(returned by :meth:`~torch.distributed.GradBucket.get_per_parameter_tensors`)
to apply layer-wise operations.
)")
      .def(
          "index",
          &::c10d::GradBucket::getIndex,
          py::call_guard<py::gil_scoped_release>(),
          R"(
.. warning::
    Since the buckets are rebuilt after the first iteration, should not rely on the indices at the beginning of training.

Returns:
    The index of a bucket that stores gradients of a few contiguous layers.
    All the gradients are bucketized.
)")
      .def(
          "buffer",
          &::c10d::GradBucket::getBuffer,
          py::call_guard<py::gil_scoped_release>(),
          R"(
Returns:
    A flattened 1D ``torch.Tensor`` buffer,
    which can be further decomposed into a list of per-parameter tensors within this bucket.
)")
      .def(
          "gradients",
          &::c10d::GradBucket::getGradients,
          py::call_guard<py::gil_scoped_release>(),
          R"(
Returns:
    A list of ``torch.Tensor``. Each tensor in the list corresponds to a gradient.
)")
      .def(
          "parameters",
          &::c10d::GradBucket::getParameters,
          py::call_guard<py::gil_scoped_release>(),
          R"(
Returns:
    A list of ``torch.Tensor``. Each tensor in the list corresponds to a model
    parameter.
)")
      .def(
          "is_last",
          &::c10d::GradBucket::isLast,
          py::call_guard<py::gil_scoped_release>(),
          R"(
Returns:
    Whether this bucket is the last bucket to allreduce in an iteration.
    This also means that this bucket corresponds to the first few layers in the forward pass.
)")
      .def(
          "set_buffer",
          &::c10d::GradBucket::setBuffer,
          py::arg("buffer"),
          py::call_guard<py::gil_scoped_release>(),
          R"(
Replaces the tensor in the bucket with the input tensor buffer.
)");

  py::enum_<::c10d::BuiltinCommHookType>(module, "BuiltinCommHookType", R"(
An enum-like class for built-in communication hooks: ``ALLREDUCE`` and ``FP16_COMPRESS``.)")
      .value("ALLREDUCE", ::c10d::BuiltinCommHookType::ALLREDUCE)
      .value("FP16_COMPRESS", ::c10d::BuiltinCommHookType::FP16_COMPRESS);

  shared_ptr_class_<::c10d::Reducer>(module, "Reducer")
      .def(
          py::init(
              [](std::vector<at::Tensor> params,
                 std::vector<std::vector<size_t>> bucket_indices,
                 const std::vector<size_t>& /*per_bucket_size_limits*/,
                 c10::intrusive_ptr<::c10d::ProcessGroup> process_group,
                 std::vector<bool> expect_sparse_gradients,
                 int64_t bucket_bytes_cap,
                 bool find_unused_parameters,
                 bool gradient_as_bucket_view,
                 std::unordered_map<size_t, std::string> param_to_name_mapping,
                 int64_t first_bucket_bytes_cap,
                 bool skip_all_reduce_unused_params,
                 bool use_python_reducer,
                 std::vector<int64_t> bucket_bytes_cap_list,
                 bool batched_grad_copy,
                 bool lazy_bucket_allocation) {
                // gil_scoped_release is not safe as a call_guard in init.
                // https://github.com/pybind/pybind11/issues/5473
                py::gil_scoped_release nogil{};

                return std::make_unique<::c10d::Reducer>(
                    std::move(params),
                    std::move(bucket_indices),
                    std::move(process_group),
                    std::move(expect_sparse_gradients),
                    bucket_bytes_cap,
                    find_unused_parameters,
                    gradient_as_bucket_view,
                    std::move(param_to_name_mapping),
                    first_bucket_bytes_cap,
                    skip_all_reduce_unused_params,
                    use_python_reducer,
                    std::move(bucket_bytes_cap_list),
                    batched_grad_copy,
                    lazy_bucket_allocation);
              }),
          py::arg("params"),
          py::arg("bucket_indices"),
          py::arg("per_bucket_size_limits"),
          py::arg("process_group"),
          py::arg("expect_sparse_gradients") = std::vector<bool>(),
          py::arg("bucket_bytes_cap") = ::c10d::kDefaultBucketBytesCap,
          py::arg("find_unused_parameters") = false,
          py::arg("gradient_as_bucket_view") = false,
          py::arg("param_to_name_mapping") =
              std::unordered_map<size_t, std::string>(),
          py::arg("first_bucket_bytes_cap") = ::c10d::kDefaultFirstBucketBytes,
          py::arg("skip_all_reduce_unused_params") = false,
          py::arg("use_python_reducer") = false,
          py::arg("bucket_bytes_cap_list") = std::vector<int64_t>(),
          py::arg("batched_grad_copy") = false,
          py::arg("lazy_bucket_allocation") = false)
      .def(
          "prepare_for_forward",
          &::c10d::Reducer::prepare_for_forward,
          py::call_guard<py::gil_scoped_release>())
      .def(
          "prepare_for_backward",
          &::c10d::Reducer::prepare_for_backward,
          py::call_guard<py::gil_scoped_release>())
      .def(
          "prepare_for_backward",
          [](::c10d::Reducer& reducer, const at::Tensor& output) -> void {
            reducer.prepare_for_backward({output});
          },
          py::call_guard<py::gil_scoped_release>())
      .def("get_backward_stats", &::c10d::Reducer::get_backward_stats)
      .def(
          "_install_post_backward_futures",
          [](::c10d::Reducer& reducer,
             const std::vector<std::shared_ptr<jit::PythonFutureWrapper>>&
                 futs) {
            c10::List<c10::intrusive_ptr<c10::ivalue::Future>> futures(
                c10::FutureType::create(c10::TensorType::get()));
            for (const auto& fut : futs) {
              futures.push_back(fut->fut);
            }
            reducer.install_futures(futures);
          },
          py::call_guard<py::gil_scoped_release>())
      .def(
          "_rebuild_buckets",
          &::c10d::Reducer::rebuild_buckets,
          py::call_guard<py::gil_scoped_release>())
      .def(
          "_get_zeros_like_grad_buckets",
          [](::c10d::Reducer& reducer) {
            return reducer.get_grad_buckets(/* return_zero_tensors */ true);
          },
          py::call_guard<py::gil_scoped_release>())
      .def(
          "_set_optimizer_in_backward",
          [](::c10d::Reducer& reducer) { reducer.set_optimizer_in_backward(); },
          py::call_guard<py::gil_scoped_release>())
      .def(
          "_set_sparse_metadata",
          &::c10d::Reducer::setSparseMetadata,
          py::call_guard<py::gil_scoped_release>())
      .def(
          "_set_mixed_precision_param_dtype",
          [](::c10d::Reducer& reducer, py::object data_type_obj) {
            auto scalar_type =
                reinterpret_cast<THPDtype*>(data_type_obj.ptr())->scalar_type;
            reducer.set_mixed_precision_param_dtype(scalar_type);
          },
          py::call_guard<py::gil_scoped_release>())
      .def(
          "_push_all_rebuilt_params",
          &::c10d::Reducer::push_rebuilt_params_for_all_indices,
          py::call_guard<py::gil_scoped_release>())
      .def(
          "_set_forward_pass_work_handle",
          &::c10d::Reducer::set_forward_pass_work_handle,
          py::call_guard<py::gil_scoped_release>())
      .def(
          "_get_local_used_map", &::c10d::Reducer::get_local_used_map_on_device)
      .def(
          "_set_ddp_runtime_logging_sample_rate",
          &::c10d::Reducer::set_ddp_runtime_logging_sample_rate,
          py::arg("sample_rate"),
          py::call_guard<py::gil_scoped_release>())
      .def(
          "_set_static_graph",
          &::c10d::Reducer::set_static_graph,
          py::call_guard<py::gil_scoped_release>())
      .def(
          "_ddp_graph_static",
          &::c10d::Reducer::ddp_graph_static,
          py::call_guard<py::gil_scoped_release>())
      .def(
          "_delay_all_reduce",
          &::c10d::Reducer::delay_all_reduce,
          py::call_guard<py::gil_scoped_release>())
      .def(
          "_run_comm_hook",
          [](::c10d::Reducer& reducer, ::c10d::GradBucket& bucket)
              -> std::shared_ptr<jit::PythonFutureWrapper> {
            c10::intrusive_ptr<c10::ivalue::Future> fut =
                reducer.run_comm_hook(bucket);
            return std::make_shared<jit::PythonFutureWrapper>(fut);
          },
          py::call_guard<py::gil_scoped_release>())
      .def(
          "_run_allreduce_hook",
          [](::c10d::Reducer& reducer, ::c10d::GradBucket& bucket)
              -> std::shared_ptr<jit::PythonFutureWrapper> {
            c10::intrusive_ptr<c10::ivalue::Future> fut =
                reducer.run_allreduce_hook(bucket);
            return std::make_shared<jit::PythonFutureWrapper>(fut);
          },
          py::call_guard<py::gil_scoped_release>())
      .def(
          "_autograd_hook",
          [](::c10d::Reducer& reducer, int index) -> void {
            reducer.autograd_hook(index);
          },
          py::call_guard<py::gil_scoped_release>())
      .def(
          "set_logger",
          [](::c10d::Reducer& reducer,
             const std::shared_ptr<::c10d::Logger>& logger) {
            std::weak_ptr<::c10d::Logger> logger_weakref = logger;
            reducer.set_logger(logger_weakref);
          })
      .def(
          "_remove_autograd_hooks",
          [](::c10d::Reducer& reducer) { reducer.remove_autograd_hooks(); },
          py::call_guard<py::gil_scoped_release>())
      .def(
          "_check_reducer_finalized",
          [](::c10d::Reducer& reducer) { reducer.check_finalized(); },
          py::call_guard<py::gil_scoped_release>())
      .def(
          "_reset_state",
          [](::c10d::Reducer& reducer) { reducer.reset_state(); },
          py::call_guard<py::gil_scoped_release>())
      .def(
          "_update_process_group",
          [](::c10d::Reducer& reducer,
             c10::intrusive_ptr<::c10d::ProcessGroup> new_process_group) {
            reducer.update_process_group(std::move(new_process_group));
          },
          py::call_guard<py::gil_scoped_release>())
      .def(
          "_set_manual_finalization_required",
          &::c10d::Reducer::set_manual_finalization_required,
          py::arg("required"),
          py::call_guard<py::gil_scoped_release>())
      .def(
          "_should_finalize_after_backward",
          &::c10d::Reducer::should_finalize_after_backward,
          py::call_guard<py::gil_scoped_release>())
      .def(
          "_finalize_backward_manual",
          &::c10d::Reducer::finalize_backward_manual,
          py::call_guard<py::gil_scoped_release>());

  shared_ptr_class_<::c10d::Logger>(module, "Logger")
      .def(
          py::init([](const std::shared_ptr<::c10d::Reducer>& reducer) {
            // gil_scoped_release is not safe as a call_guard in init.
            // https://github.com/pybind/pybind11/issues/5473
            py::gil_scoped_release nogil{};

            return std::make_unique<::c10d::Logger>(reducer);
          }),
          py::arg("reducer"))
      .def(
          "set_construction_data_and_log",
          &::c10d::Logger::set_construction_data_and_log,
          py::arg("module_name"),
          py::arg("device_ids"),
          py::arg("output_device"),
          py::arg("broadcast_buffers"),
          py::arg("has_sync_bn"),
          py::arg("static_graph"),
          py::call_guard<py::gil_scoped_release>())
      .def(
          "set_runtime_stats_and_log",
          &::c10d::Logger::set_runtime_stats_and_log,
          py::call_guard<py::gil_scoped_release>())
      .def(
          "set_error_and_log",
          [](::c10d::Logger& logger, const std::string& error) {
            logger.set_error_and_log(error);
          },
          py::call_guard<py::gil_scoped_release>())
      .def(
          "_get_ddp_logging_data",
          &::c10d::Logger::get_ddp_logging_data,
          py::call_guard<py::gil_scoped_release>())
      .def(
          "_set_comm_hook_name",
          &::c10d::Logger::set_comm_hook,
          py::arg("comm_hook"),
          py::call_guard<py::gil_scoped_release>())
      .def(
          "_set_uneven_input_join",
          &::c10d::Logger::set_uneven_input_join,
          py::call_guard<py::gil_scoped_release>())
      .def(
          "_set_static_graph",
          &::c10d::Logger::set_static_graph,
          py::call_guard<py::gil_scoped_release>());

  py::enum_<::c10d::DebugLevel>(module, "DebugLevel", R"(
      An enum whose values correspond to different debug levels of the
      torch.distributed package. Currently supporting OFF, INFO, and DETAIL,
      which can be set via the TORCH_DISTRIBUTED_DEBUG environment variable
      or via ``set_debug_level()`` function.
  )")
      .value("OFF", ::c10d::DebugLevel::Off)
      .value("INFO", ::c10d::DebugLevel::Info)
      .value("DETAIL", ::c10d::DebugLevel::Detail);

  module
      .def(
          "get_debug_level",
          ::c10d::debug_level,
          R"(Gets the debug level of the torch.distributed package.)")
      .def(
          "set_debug_level",
          ::c10d::setDebugLevel,
          R"(Sets the debug level of the torch.distributed package.)")
      .def(
          "set_debug_level_from_env",
          ::c10d::setDebugLevelFromEnvironment,
          R"(Sets the debug level of the torch.distributed package from the
          ``TORCH_DISTRIBUTED_DEBUG`` environment variable.)");

  py::class_<::c10d::ReduceOp> reduce_op(
      module,
      "ReduceOp",
      py::metaclass(reinterpret_cast<PyObject*>(GetReduceOpMetaclass())),
      R"(
An enum-like class for available reduction operations: ``SUM``, ``PRODUCT``,
``MIN``, ``MAX``, ``BAND``, ``BOR``, ``BXOR``, and ``PREMUL_SUM``.

``BAND``, ``BOR``, and ``BXOR`` reductions are not available when
using the ``NCCL`` backend.

``AVG`` divides values by the world size before summing across ranks.
``AVG`` is only available with the ``NCCL`` backend,
and only for NCCL versions 2.10 or later.

``PREMUL_SUM`` multiplies inputs by a given scalar locally before reduction.
``PREMUL_SUM`` is available with the ``NCCL`` backend (NCCL versions 2.11 or later)
and the ``XCCL`` backend. It can be used by calling ``ReduceOp.PREMUL_SUM(factor)``
where factor is a float or a single-element Tensor.

Additionally, ``MAX``, ``MIN`` and ``PRODUCT`` are not supported for complex tensors.

The values of this class can be accessed as attributes, e.g., ``ReduceOp.SUM``.
They are used in specifying strategies for reduction collectives, e.g.,
:func:`reduce`.

This class does not support ``__members__`` property.)");

  reduce_op.def(py::init<::c10d::ReduceOp::RedOpType>())
      .def_readwrite("op", &::c10d::ReduceOp::op_);
  // The following are for some kind of backward compatibility.
  // Since c10d::ReduceOp had been an `enum class`, users can do comparison and
  // take hash of `::c10d::ReduceOp`. To avoid losing these functionality, here
  // I define some member methods.
  reduce_op
      // todo(crcrpar): Support `RedOpType == ReduceOp`.
      .def(
          // This calls `operator==(const ReduceOp::RedOpType)`
          "__eq__",
          [](const ::c10d::ReduceOp& self,
             const ::c10d::ReduceOp::RedOpType& other) {
            return self == other;
          })
      .def(
          // This calls `operator==(const ReduceOp)` for the future support of
          // `PREMUL_SUM` comparison
          "__eq__",
          [](const ::c10d::ReduceOp& self, const ::c10d::ReduceOp& other) {
            return self == other;
          })
      .def(
          // With the above custom `__eq__`'s, I have to manually support the
          // other types.
          "__eq__",
          // NOLINTNEXTLINE(performance-unnecessary-value-param)
          [](const ::c10d::ReduceOp& /*self*/, py::object) { return false; })
      .def(
          "__hash__",
          [](const ::c10d::ReduceOp& self) {
            return static_cast<uint8_t>(self.op_);
          })
      .def(
          "__copy__",
          [](const ::c10d::ReduceOp& self) { return ::c10d::ReduceOp(self); })
      .def(
          "__deepcopy__",
          [](const ::c10d::ReduceOp& self, const py::dict& /*memo*/) {
            return ::c10d::ReduceOp(self);
          })
      .def(py::pickle(
          [](const ::c10d::ReduceOp& r) -> py::tuple {
            // __getstate__
            if (r.op_ != ::c10d::ReduceOp::RedOpType::PREMUL_SUM) {
              return py::make_tuple(r.op_, py::none());
            }
            TORCH_CHECK(r.supplement_.defined(), "Invalid PREMUL_SUM ReduceOp");
            const auto* preMulSupplement =
                reinterpret_cast<::c10d::PreMulSumSupplement*>(
                    r.supplement_.get());
            if (!preMulSupplement->tensor_factor.defined()) {
              return py::make_tuple(r.op_, preMulSupplement->double_factor);
            } else {
              return py::make_tuple(r.op_, preMulSupplement->tensor_factor);
            }
          },
          [](const py::tuple& t) {
            // __setstate__
            TORCH_CHECK(t.size() == 2, "Invalid state");
            const auto op =
                static_cast<::c10d::ReduceOp::RedOpType>(t[0].cast<uint8_t>());
            if (op != ::c10d::ReduceOp::RedOpType::PREMUL_SUM) {
              return ::c10d::ReduceOp(op);
            }
            const auto preMulSupplement_factor = t[1];
            if (py::isinstance<py::float_>(preMulSupplement_factor)) {
              return ::c10d::makePreMulSum(t[1].cast<double>());
            } else {
              return ::c10d::makePreMulSum(t[1].cast<at::Tensor>());
            }
          }))
      .def_property_readonly(
          "factor",
          [](const ::c10d::ReduceOp& self) -> py::object {
            TORCH_CHECK(
                self.op_ == ::c10d::ReduceOp::RedOpType::PREMUL_SUM,
                "Only PREMUL_SUM supports accessing factor");
            // `op` is writable, so a PREMUL_SUM may have no supplement.
            TORCH_CHECK(
                self.supplement_.defined(),
                "PREMUL_SUM ReduceOp has no factor");
            const auto* preMulSupplement =
                reinterpret_cast<::c10d::PreMulSumSupplement*>(
                    self.supplement_.get());
            if (!preMulSupplement->tensor_factor.defined()) {
              return py::cast(preMulSupplement->double_factor);
            }
            return py::cast(preMulSupplement->tensor_factor);
          },
          R"(The factor of the PREMUL_SUM ReduceOp.)")
      .def(
          "boxed",
          [](const ::c10d::ReduceOp& self) {
            return torch::jit::toPyObject(
                c10::IValue(c10::make_intrusive<::c10d::ReduceOp>(self)));
          })
      .def_static("unbox", [](py::object obj) {
        auto typePtr =
            torch::getCustomClass("__torch__.torch.classes.c10d.ReduceOp");
        auto ivalue = torch::jit::toIValue(std::move(obj), typePtr);
        return *ivalue.toCustomClass<::c10d::ReduceOp>();
      });

  py::enum_<::c10d::ReduceOp::RedOpType>(reduce_op, "RedOpType")
      .value("SUM", ::c10d::ReduceOp::RedOpType::SUM)
      .value("AVG", ::c10d::ReduceOp::RedOpType::AVG)
      .value("PRODUCT", ::c10d::ReduceOp::RedOpType::PRODUCT)
      .value("MIN", ::c10d::ReduceOp::RedOpType::MIN)
      .value("MAX", ::c10d::ReduceOp::RedOpType::MAX)
      .value("BAND", ::c10d::ReduceOp::RedOpType::BAND)
      .value("BOR", ::c10d::ReduceOp::RedOpType::BOR)
      .value("BXOR", ::c10d::ReduceOp::RedOpType::BXOR)
      .value("PREMUL_SUM", ::c10d::ReduceOp::RedOpType::PREMUL_SUM)
      .export_values()
      .def(
          "__call__",
          [](const ::c10d::ReduceOp::RedOpType& self,
             const py::object& factor) -> ::c10d::ReduceOp {
            TORCH_CHECK(
                self == ::c10d::ReduceOp::RedOpType::PREMUL_SUM,
                "Only PREMUL_SUM supports calling with a factor, got ",
                py::str(py::cast(self)).cast<std::string>());
            if (py::isinstance<py::float_>(factor) ||
                py::isinstance<py::int_>(factor)) {
              return ::c10d::makePreMulSum(factor.cast<double>());
            } else {
              return ::c10d::makePreMulSum(factor.cast<at::Tensor>());
            }
          },
          py::arg("factor"),
          R"(Create a PREMUL_SUM ReduceOp with the given factor.

Only ``PREMUL_SUM`` supports this callable interface. Other reduction
operations will raise an error if called.

Args:
    factor: A scalar (float, int) or a single-element Tensor to multiply
            inputs by before reduction.

Returns:
    A ReduceOp configured for PREMUL_SUM with the specified factor.

Example:
    >>> op = ReduceOp.PREMUL_SUM(2.0)
    >>> dist.all_reduce(tensor, op)
)");

  // note(crcrpar): This could be removed because users will not pass
  // `RedOpType` to reduce collective ops Ref: [Implicit
  // conversions](https://pybind11.readthedocs.io/en/stable/advanced/classes.html#implicit-conversions)
  // Let us skip the explicit construction of `c10d::ReduceOp` from
  // `c10d::ReduceOp::RedOpType` in Python.
  py::implicitly_convertible<::c10d::ReduceOp::RedOpType, ::c10d::ReduceOp>();

  module
      .def(
          "_make_nccl_premul_sum",
          &::c10d::makePreMulSum<double>,
          py::arg("factor").noconvert(),
          py::return_value_policy::copy, // seems safest
          py::call_guard<py::gil_scoped_release>())
      .def(
          "_make_nccl_premul_sum",
          &::c10d::makePreMulSum<at::Tensor>,
          py::arg("factor").noconvert(),
          py::return_value_policy::copy, // seems safest
          py::call_guard<py::gil_scoped_release>());

  module.def(
      "_set_thread_isolation_mode",
      &::c10d::set_thread_isolation_mode,
      py::arg("enable"));

  // Bindings for GroupRegistry.hpp
  //
  // Register a process group in the native registry. Process groups registered
  // via `_register_process_group` can be resolved from both Python and C++.
  module.def(
      "_register_process_group",
      [](const std::string& group_name,
         const c10::intrusive_ptr<::c10d::ProcessGroup>& group) {
        ::c10d::register_process_group(group_name, group);
      },
      py::arg("group_name"),
      py::arg("group"));

  // Resolve a process group from the native registry
  module.def(
      "_resolve_process_group",
      [](const std::string& group_name) {
        return ::c10d::resolve_process_group(group_name);
      },
      py::arg("group_name"));

  // Check the native registry without throwing on unknown group names
  module.def(
      "_is_process_group_registered",
      [](const std::string& group_name) {
        return ::c10d::is_process_group_registered(group_name);
      },
      py::arg("group_name"));

  module.def(
      "_register_work",
      [](const at::Tensor& tensor,
         const c10::intrusive_ptr<::c10d::Work>& work) {
        py::object obj = py::cast(work);
        auto holder = c10::make_intrusive<::c10d::PyProcessGroup::PyWorkHolder>(
            work, obj);
        ::c10d::register_work(tensor, holder);
      },
      py::arg("tensor"),
      py::arg("work"));

  module.def("_get_work_registry_size", []() {
    return ::c10d::get_work_registry_size();
  });

  module.def(
      "_set_allow_inflight_collective_as_graph_input",
      [](bool value) {
        ::c10d::set_allow_inflight_collective_as_graph_input(value);
      },
      py::arg("value"));

  module.def("_allow_inflight_collective_as_graph_input", []() {
    return ::c10d::allow_inflight_collective_as_graph_input();
  });

  // Remove a group from the native registry
  module.def(
      "_unregister_process_group",
      [](const std::string& group_name) {
        ::c10d::unregister_process_group(group_name);
      },
      py::arg("group_name"));

  // Remove all process groups from the native registry
  module.def("_unregister_all_process_groups", []() {
    ::c10d::unregister_all_process_groups();
  });

#ifdef USE_NVSHMEM
  // Initializes the device state in CUmodule so that it’s able to perform
  // NVSHMEM operations.
  module.def(
      "_nvshmemx_cumodule_init",
      ::c10d::nvshmem_extension::nvshmemx_cumodule_init,
      py::arg("module"));

  const auto shmem_ops = ::c10d::nvshmem_extension::shmem_ops();
  py::enum_<::c10d::nvshmem_extension::ShmemSignalOp>(module, "_ShmemSignalOp")
      .value("SET", shmem_ops.signal_set)
      .value("ADD", shmem_ops.signal_add);

  py::enum_<::c10d::nvshmem_extension::ShmemCompareOp>(
      module, "_ShmemCompareOp")
      .value("EQ", shmem_ops.cmp_eq)
      .value("NE", shmem_ops.cmp_ne)
      .value("GT", shmem_ops.cmp_gt)
      .value("GE", shmem_ops.cmp_ge)
      .value("LT", shmem_ops.cmp_lt)
      .value("LE", shmem_ops.cmp_le);

  // Check if NVSHMEM is available on current system.
  module.def(
      "_is_nvshmem_available", ::c10d::nvshmem_extension::is_nvshmem_available);

  module.def(
      "_release_nvshmem_team_pool",
      ::c10d::nvshmem_extension::release_nvshmem_team_pool,
      py::arg("group_name"));
#endif

  py::class_<::c10d::BroadcastOptions>(module, "BroadcastOptions")
      .def(py::init<>())
      .def_readwrite("rootRank", &::c10d::BroadcastOptions::rootRank)
      .def_readwrite("rootTensor", &::c10d::BroadcastOptions::rootTensor)
      .def_readwrite("timeout", &::c10d::BroadcastOptions::timeout)
      .def_readwrite("asyncOp", &::c10d::BroadcastOptions::asyncOp)
      .def_property(
          "config",
          &getCollectiveConfig<::c10d::BroadcastOptions>,
          &setCollectiveConfig<::c10d::BroadcastOptions>);

  py::class_<::c10d::AllreduceOptions>(module, "AllreduceOptions")
      .def(py::init<>())
      .def_readwrite("reduceOp", &::c10d::AllreduceOptions::reduceOp)
      .def_readwrite("timeout", &::c10d::AllreduceOptions::timeout)
      .def_readwrite("asyncOp", &::c10d::AllreduceOptions::asyncOp)
      .def_property(
          "config",
          &getCollectiveConfig<::c10d::AllreduceOptions>,
          &setCollectiveConfig<::c10d::AllreduceOptions>);

  py::class_<::c10d::AllreduceCoalescedOptions>(
      module, "AllreduceCoalescedOptions")
      .def(py::init<>())
      .def_readwrite("reduceOp", &::c10d::AllreduceCoalescedOptions::reduceOp)
      .def_readwrite("timeout", &::c10d::AllreduceCoalescedOptions::timeout)
      .def_readwrite("asyncOp", &::c10d::AllreduceCoalescedOptions::asyncOp)
      .def_property(
          "config",
          &getCollectiveConfig<::c10d::AllreduceCoalescedOptions>,
          &setCollectiveConfig<::c10d::AllreduceCoalescedOptions>);

  py::class_<::c10d::ReduceOptions>(module, "ReduceOptions")
      .def(py::init<>())
      .def_readwrite("reduceOp", &::c10d::ReduceOptions::reduceOp)
      .def_readwrite("rootRank", &::c10d::ReduceOptions::rootRank)
      .def_readwrite("rootTensor", &::c10d::ReduceOptions::rootTensor)
      .def_readwrite("timeout", &::c10d::ReduceOptions::timeout)
      .def_readwrite("asyncOp", &::c10d::ReduceOptions::asyncOp)
      .def_property(
          "config",
          &getCollectiveConfig<::c10d::ReduceOptions>,
          &setCollectiveConfig<::c10d::ReduceOptions>);

  py::class_<::c10d::AllgatherOptions>(module, "AllgatherOptions")
      .def(py::init<>())
      .def_readwrite("timeout", &::c10d::AllgatherOptions::timeout)
      .def_readwrite("asyncOp", &::c10d::AllgatherOptions::asyncOp)
      .def_property(
          "config",
          &getCollectiveConfig<::c10d::AllgatherOptions>,
          &setCollectiveConfig<::c10d::AllgatherOptions>);

  py::class_<::c10d::GatherOptions>(module, "GatherOptions")
      .def(py::init<>())
      .def_readwrite("rootRank", &::c10d::GatherOptions::rootRank)
      .def_readwrite("timeout", &::c10d::GatherOptions::timeout)
      .def_readwrite("asyncOp", &::c10d::GatherOptions::asyncOp)
      .def_property(
          "config",
          &getCollectiveConfig<::c10d::GatherOptions>,
          &setCollectiveConfig<::c10d::GatherOptions>);

  py::class_<::c10d::ScatterOptions>(module, "ScatterOptions")
      .def(py::init<>())
      .def_readwrite("rootRank", &::c10d::ScatterOptions::rootRank)
      .def_readwrite("timeout", &::c10d::ScatterOptions::timeout)
      .def_readwrite("asyncOp", &::c10d::ScatterOptions::asyncOp);

  py::class_<::c10d::ReduceScatterOptions>(module, "ReduceScatterOptions")
      .def(py::init<>())
      .def_readwrite("reduceOp", &::c10d::ReduceScatterOptions::reduceOp)
      .def_readwrite("timeout", &::c10d::ReduceScatterOptions::timeout)
      .def_readwrite("asyncOp", &::c10d::ReduceScatterOptions::asyncOp)
      .def_property(
          "config",
          &getCollectiveConfig<::c10d::ReduceScatterOptions>,
          &setCollectiveConfig<::c10d::ReduceScatterOptions>);

  py::class_<::c10d::BarrierOptions>(module, "BarrierOptions")
      .def(py::init<>())
      .def_readwrite("device_ids", &::c10d::BarrierOptions::device_ids)
      .def_readwrite("timeout", &::c10d::BarrierOptions::timeout)
      .def_readwrite("device", &::c10d::BarrierOptions::device)
      .def_readwrite("asyncOp", &::c10d::BarrierOptions::asyncOp);

  py::class_<::c10d::AllToAllOptions>(module, "AllToAllOptions")
      .def(py::init<>())
      .def_readwrite("timeout", &::c10d::AllToAllOptions::timeout)
      .def_readwrite("asyncOp", &::c10d::AllToAllOptions::asyncOp)
      .def_property(
          "config",
          &getCollectiveConfig<::c10d::AllToAllOptions>,
          &setCollectiveConfig<::c10d::AllToAllOptions>);

  py::class_<::c10d::ReconfigureOptions>(module, "ReconfigureOptions")
      .def(py::init<>())
      .def_readwrite("uuid", &::c10d::ReconfigureOptions::uuid)
      .def_readwrite("handles", &::c10d::ReconfigureOptions::handles)
      .def_readwrite("timeout", &::c10d::ReconfigureOptions::timeout)
      .def_readwrite("hints", &::c10d::ReconfigureOptions::hints);

  py::class_<::c10d::PutOptions>(module, "PutOptions", R"(
Options for :meth:`Window.put`.

Attributes:
    timeout (datetime.timedelta): Operation timeout. Defaults to a -1 ms
        sentinel, meaning the process group's timeout.
    hints (dict[str, str]): Backend-specific hints; the NCCL backends
        currently ignore them.
)")
      .def(py::init<>())
      .def_readwrite("timeout", &::c10d::PutOptions::timeout)
      .def_readwrite("hints", &::c10d::PutOptions::hints);

  py::class_<::c10d::SignalOptions>(module, "SignalOptions", R"(
Options for :meth:`Window.signal`.

Attributes:
    timeout (datetime.timedelta): Operation timeout. Defaults to a -1 ms
        sentinel, meaning the process group's timeout.
    hints (dict[str, str]): Backend-specific hints; the NCCL backends
        currently ignore them.
)")
      .def(py::init<>())
      .def_readwrite("timeout", &::c10d::SignalOptions::timeout)
      .def_readwrite("hints", &::c10d::SignalOptions::hints);

  py::class_<::c10d::WaitSignalOptions>(module, "WaitSignalOptions", R"(
Options for :meth:`Window.wait_signal`.

Attributes:
    timeout (datetime.timedelta): Operation timeout. Defaults to a -1 ms
        sentinel, meaning the process group's timeout.
    hints (dict[str, str]): Backend-specific hints; the NCCL backends
        currently ignore them.
)")
      .def(py::init<>())
      .def_readwrite("timeout", &::c10d::WaitSignalOptions::timeout)
      .def_readwrite("hints", &::c10d::WaitSignalOptions::hints);

  py::enum_<::c10d::WindowAccessType>(module, "WindowAccessType", R"(
How a rank accesses a peer's window: ``UNIFIED`` for a single coherent view,
``SEPARATE`` for separate copies that need explicit synchronization.
)")
      .value("UNIFIED", ::c10d::WindowAccessType::UNIFIED)
      .value("SEPARATE", ::c10d::WindowAccessType::SEPARATE);

  py::class_<::c10d::WindowAttr>(module, "WindowAttr", R"(
Window attributes returned by :meth:`Window.get_attr`.

Attributes:
    access_type (WindowAccessType): How the window is accessed.
)")
      .def(py::init<>())
      .def_readwrite("access_type", &::c10d::WindowAttr::access_type);

  intrusive_ptr_class_<::c10d::Window>(
      module,
      "Window",
      R"(
.. warning::
    The window API is experimental and may change without notice.

One-sided communication window returned by
:func:`~torch.distributed.distributed_c10d._new_window`. Each rank in the group
registers a tensor that peers can write into with :meth:`put`. Backends
implement a subset of these methods; unsupported methods raise
``RuntimeError``.
)")
      .def(
          "tensor_register",
          &::c10d::Window::tensor_register,
          py::arg("tensor"),
          py::arg("owning") = true,
          py::call_guard<py::gil_scoped_release>(),
          R"(
Register ``tensor`` as this rank's window memory.

This is collective: every rank in the group must call it, in the same order
relative to other collectives. Backends may register more than ``tensor``
itself (e.g. its whole allocation), in which case ranks must register
matching allocations. A window holds one tensor at a time: call
:meth:`tensor_deregister` before registering another.

Args:
    tensor (torch.Tensor): Tensor to expose to peers.
    owning (bool, optional): If ``True``, the window keeps ``tensor`` alive
        until :meth:`tensor_deregister`. If ``False``, the caller must keep
        it alive until then. Default: ``True``.
)")
      .def(
          "tensor_deregister",
          &::c10d::Window::tensor_deregister,
          py::call_guard<py::gil_scoped_release>(),
          R"(
Forget the registered tensor so another can be registered. This is
collective. Backends may keep the underlying memory registered until it is
freed; with NCCL, see :ref:`distributed-one-sided` for the teardown order.
)")
      .def(
          "put",
          &::c10d::Window::put,
          py::arg("tensor"),
          py::arg("dst_rank"),
          py::arg("target_offset_nelems"),
          py::arg("async_op"),
          py::arg_v("opts", ::c10d::PutOptions(), "PutOptions()"),
          py::call_guard<py::gil_scoped_release>(),
          R"(
Write ``tensor`` into the window of ``dst_rank``. Backends may also signal
``dst_rank`` on completion; such signals are indistinguishable from
:meth:`signal`, see :meth:`wait_signal`.

Args:
    tensor (torch.Tensor): Source tensor. Must match the destination's dtype
        and fit within its window. Backends may require it to be
        contiguous and to lie in an allocator segment that has a window
        on the same process group, e.g. a slice of this window's tensor
        or any tensor allocated from a pool after registering it with
        ``register_mem_pool(pool, symm=True)``.
    dst_rank (int): Destination rank in the group.
    target_offset_nelems (int): Element offset into the destination window.
    async_op (bool): Whether this op should be an async op.
    opts (PutOptions, optional): Options with ``timeout``
        (``datetime.timedelta``) and backend ``hints`` (``dict[str, str]``).

Returns:
    A ``Work`` handle.
)")
      .def(
          "map_remote_tensor",
          &::c10d::Window::map_remote_tensor,
          py::arg("rank"),
          py::call_guard<py::gil_scoped_release>(),
          R"(
Return the tensor registered with ``rank``'s window, not its whole allocator
segment. Backends may only support the local rank, and may require the tensor
to have been registered with ``owning=True``.

Args:
    rank (int): Rank whose window to map.

Returns:
    A ``torch.Tensor`` over the registered window memory.
)")
      .def(
          "signal",
          &::c10d::Window::signal,
          py::arg("peer_rank"),
          py::arg("async_op"),
          py::arg_v("opts", ::c10d::SignalOptions(), "SignalOptions()"),
          py::call_guard<py::gil_scoped_release>(),
          R"(
Send a signal to ``peer_rank``.

Args:
    peer_rank (int): Rank to signal.
    async_op (bool): Whether this op should be an async op.
    opts (SignalOptions, optional): Options with ``timeout``
        (``datetime.timedelta``) and backend ``hints`` (``dict[str, str]``).

Returns:
    A ``Work`` handle.
)")
      .def(
          "wait_signal",
          &::c10d::Window::wait_signal,
          py::arg("peer_rank"),
          py::arg("async_op"),
          py::arg_v("opts", ::c10d::WaitSignalOptions(), "WaitSignalOptions()"),
          py::call_guard<py::gil_scoped_release>(),
          R"(
Wait for one signal from ``peer_rank``, sent by :meth:`signal` or, on
backends where :meth:`put` signals, by :meth:`put`. Signals are counted:
call this once per signal or put from that peer. Signals and puts from the
same peer are not distinguished, so after a :meth:`signal` followed by a
:meth:`put` the first wait can return before the put's data arrives. With
NCCL, counts are shared by all windows of the process group, so a put to one
window can satisfy a wait on another.

Args:
    peer_rank (int): Rank to wait on.
    async_op (bool): Whether this op should be an async op.
    opts (WaitSignalOptions, optional): Options with ``timeout``
        (``datetime.timedelta``) and backend ``hints`` (``dict[str, str]``).

Returns:
    A ``Work`` handle.
)")
      .def(
          "get_attr",
          &::c10d::Window::get_attr,
          py::arg("peer_rank"),
          py::call_guard<py::gil_scoped_release>(),
          R"(
Return the attributes of ``peer_rank``'s window.

Args:
    peer_rank (int): Rank to query.

Returns:
    A ``WindowAttr`` whose ``access_type`` is ``WindowAccessType.UNIFIED``
    for a single coherent view of the window, or
    ``WindowAccessType.SEPARATE`` for separate copies that need explicit
    synchronization.
)");

  py::enum_<::c10d::HookOpName>(module, "HookOpName", R"(
The operation a pre/post hook is firing for. Values mostly follow the
dispatcher ops, so e.g. ``ALLGATHER_BASE`` (``all_gather_into_tensor``) is
distinct from ``ALLGATHER`` (``all_gather``), but some ops share a value, e.g.
``recv`` from any source reports ``RECV``. ``SPLIT``, ``NEW_WINDOW`` and
``RECONFIGURE`` fire with no tensors; the post-hook ``work`` is ``None`` for
``SPLIT`` and ``NEW_WINDOW``, which pass the new ``group`` or ``window``
instead.)")
      .value("SEND", ::c10d::HookOpName::SEND)
      .value("RECV", ::c10d::HookOpName::RECV)
      .value("BROADCAST", ::c10d::HookOpName::BROADCAST)
      .value("ALLREDUCE", ::c10d::HookOpName::ALLREDUCE)
      .value("REDUCE", ::c10d::HookOpName::REDUCE)
      .value("ALLGATHER", ::c10d::HookOpName::ALLGATHER)
      .value("REDUCE_SCATTER", ::c10d::HookOpName::REDUCE_SCATTER)
      .value("ALLTOALL", ::c10d::HookOpName::ALLTOALL)
      .value("BARRIER", ::c10d::HookOpName::BARRIER)
      .value("SCATTER", ::c10d::HookOpName::SCATTER)
      .value("GATHER", ::c10d::HookOpName::GATHER)
      .value("SPLIT", ::c10d::HookOpName::SPLIT)
      .value("NEW_WINDOW", ::c10d::HookOpName::NEW_WINDOW)
      .value("ALLREDUCE_COALESCED", ::c10d::HookOpName::ALLREDUCE_COALESCED)
      .value("ALLGATHER_BASE", ::c10d::HookOpName::ALLGATHER_BASE)
      .value("ALLGATHER_COALESCED", ::c10d::HookOpName::ALLGATHER_COALESCED)
      .value(
          "ALLGATHER_INTO_TENSOR_COALESCED",
          ::c10d::HookOpName::ALLGATHER_INTO_TENSOR_COALESCED)
      .value("REDUCE_SCATTER_BASE", ::c10d::HookOpName::REDUCE_SCATTER_BASE)
      .value(
          "REDUCE_SCATTER_TENSOR_COALESCED",
          ::c10d::HookOpName::REDUCE_SCATTER_TENSOR_COALESCED)
      .value("ALLTOALL_BASE", ::c10d::HookOpName::ALLTOALL_BASE)
      .value("RECONFIGURE", ::c10d::HookOpName::RECONFIGURE)
      .value("UNKNOWN", ::c10d::HookOpName::UNKNOWN);

  py::class_<::c10d::PreHookArgs>(
      module,
      "PreHookArgs",
      "Arguments passed to a pre-hook, see ``ProcessGroup.register_pre_hook``.")
      .def(py::init<>())
      .def_readwrite(
          "name",
          &::c10d::PreHookArgs::name,
          "The ``HookOpName`` of the operation.")
      .def_readwrite(
          "async_op",
          &::c10d::PreHookArgs::async_op,
          "Whether the operation is asynchronous.")
      .def_readwrite(
          "input_tensors",
          &::c10d::PreHookArgs::input_tensors,
          "Tensors the operation reads; nested lists are flattened. For in-place operations such as ``allreduce`` and ``broadcast`` these are also the tensors written.")
      .def_readwrite(
          "output_tensors",
          &::c10d::PreHookArgs::output_tensors,
          "Tensors the operation writes into, separate from ``input_tensors``; nested lists are flattened. Empty for in-place operations.")
      .def_readwrite(
          "root",
          &::c10d::PreHookArgs::root,
          "Root or peer rank in the group, or -1 if the operation has none.")
      .def_readwrite(
          "op_id",
          &::c10d::PreHookArgs::op_id,
          "Identifies the operation; the matching post-hook gets the same ``op_id``.")
      .def_readwrite(
          "device",
          &::c10d::PreHookArgs::device,
          "Device type (index unset) the operation was dispatched for, set only for ``barrier``; ``None`` otherwise, including tensorless lifecycle ops.");

  py::class_<::c10d::PostHookArgs>(
      module,
      "PostHookArgs",
#if PYBIND11_VERSION_MAJOR >= 3
      // A kept copy may hold the last reference to a group or work.
      py::release_gil_before_calling_cpp_dtor(),
#endif
      "Arguments passed to a post-hook, see ``ProcessGroup.register_post_hook``.")
      .def(py::init<>())
      .def_readwrite(
          "name",
          &::c10d::PostHookArgs::name,
          "The ``HookOpName`` of the operation.")
      .def_readwrite(
          "async_op",
          &::c10d::PostHookArgs::async_op,
          "Whether the operation is asynchronous.")
      .def_readwrite(
          "work",
          &::c10d::PostHookArgs::work,
          "``Work`` handle of the issued operation; ``None`` for ``SPLIT`` and "
          "``NEW_WINDOW`` and may be ``None`` for synchronous operations.")
      .def_readwrite(
          "op_id",
          &::c10d::PostHookArgs::op_id,
          "Same ``op_id`` as the matching pre-hook call.")
      .def_readwrite(
          "group",
          &::c10d::PostHookArgs::group,
          "New ``ProcessGroup`` for ``SPLIT``; ``None`` on ranks not in it and "
          "for other operations. When created by ``torch.distributed.split_group``, "
          "the hook runs before the group is registered, so lookups such as "
          "``get_rank(group)`` or ``get_process_group_ranks`` fail on it.")
      .def_readwrite(
          "window",
          &::c10d::PostHookArgs::window,
          "New window for ``NEW_WINDOW``; ``None`` for other operations.");

  py::class_<::c10d::DistributedBackendOptions>(
      module, "_DistributedBackendOptions")
      .def(py::init<>())
      .def_readwrite("store", &::c10d::DistributedBackendOptions::store)
      .def_readwrite(
          "group_rank", &::c10d::DistributedBackendOptions::group_rank)
      .def_readwrite(
          "group_size", &::c10d::DistributedBackendOptions::group_size)
      .def_readwrite("timeout", &::c10d::DistributedBackendOptions::timeout)
      .def_readwrite("group_id", &::c10d::DistributedBackendOptions::group_id)
      .def_readwrite(
          "group_desc", &::c10d::DistributedBackendOptions::group_desc)
      .def_readwrite(
          "global_ranks_in_group",
          &::c10d::DistributedBackendOptions::global_ranks_in_group)
      .def_readwrite(
          "process_group", &::c10d::DistributedBackendOptions::process_group)
      .def_readwrite(
          "split_from", &::c10d::DistributedBackendOptions::split_from)
      .def_readwrite(
          "enable_reconfigure",
          &::c10d::DistributedBackendOptions::enable_reconfigure);

  py::class_<
      ::c10d::DMAConnectivity,
      c10::intrusive_ptr<::c10d::DMAConnectivity>>(module, "_DMAConnectivity")
      .def_readonly("device_type", &::c10d::DMAConnectivity::device_type)
      .def_readonly(
          "connection_type", &::c10d::DMAConnectivity::connection_type)
      .def_readonly("matrix", &::c10d::DMAConnectivity::matrix);

  module.def("_detect_dma_connectivity", ::c10d::detect_dma_connectivity);
  module.def("_is_nccl_symmem_available", []() {
  // On ROCm this reports the device API; host-only symmetric memory is
  // available whenever NCCL_HAS_SYMMEM_SUPPORT is.
#if defined(USE_C10D_NCCL) && defined(NCCL_HAS_SYMMEM_SUPPORT) && \
    (!defined(USE_ROCM) || defined(NCCL_HAS_SYMMEM_DEVICE_SUPPORT))
    return true;
#else
    return false;
#endif
  });

  using SymmetricMemory = ::c10d::symmetric_memory::SymmetricMemory;
  py::class_<SymmetricMemory, c10::intrusive_ptr<SymmetricMemory>>(
      module, "_SymmetricMemory")
      .def_static("set_group_info", &::c10d::symmetric_memory::set_group_info)
      .def_static(
          "empty_strided_p2p",
          ::c10d::symmetric_memory::empty_strided_p2p,
          py::arg("size"),
          py::arg("stride"),
          py::arg("dtype"),
          py::arg("device"),
          py::arg("group_name") = py::none(),
          py::arg("alloc_id") = py::none())
      .def_static(
          "rendezvous",
          &::c10d::symmetric_memory::rendezvous,
          py::arg("tensor"),
          py::arg("group_name") = py::none())
      .def_static(
          "has_multicast_support",
          &::c10d::symmetric_memory::has_multicast_support)
      .def_static("set_backend", &::c10d::symmetric_memory::set_backend)
      .def_static("get_backend", &::c10d::symmetric_memory::get_backend)
      .def_static(
          "is_symm_mem_tensor",
          &::c10d::symmetric_memory::is_symm_mem_tensor,
          py::arg("tensor"))
      .def_property_static(
          "signal_pad_size",
          [](const py::object& /* self */) {
            return ::c10d::symmetric_memory::get_signal_pad_size();
          },
          [](const py::object& /* self */, size_t size) {
            ::c10d::symmetric_memory::set_signal_pad_size(size);
          })
      .def_static(
          "get_mempool_allocator",
          &::c10d::symmetric_memory::get_mempool_allocator)
      .def_property_readonly("rank", &SymmetricMemory::get_rank)
      .def_property_readonly("world_size", &SymmetricMemory::get_world_size)
      .def_property_readonly("group_name", &SymmetricMemory::get_group_name)
      .def_property_readonly(
          "buffer_ptrs",
          [](const c10::intrusive_ptr<SymmetricMemory>& symm_mem) {
            std::vector<uintptr_t> ret;
            for (auto ptr : symm_mem->get_buffer_ptrs()) {
              ret.push_back(reinterpret_cast<uintptr_t>(ptr));
            }
            return ret;
          })
      .def_property_readonly(
          "buffer_ptrs_dev",
          [](const c10::intrusive_ptr<SymmetricMemory>& symm_mem) {
            return reinterpret_cast<uintptr_t>(symm_mem->get_buffer_ptrs_dev());
          })
      .def_property_readonly(
          "signal_pad_ptrs",
          [](const c10::intrusive_ptr<SymmetricMemory>& symm_mem) {
            std::vector<uintptr_t> ret;
            for (auto ptr : symm_mem->get_signal_pad_ptrs()) {
              ret.push_back(reinterpret_cast<uintptr_t>(ptr));
            }
            return ret;
          })
      .def_property_readonly(
          "signal_pad_ptrs_dev",
          [](const c10::intrusive_ptr<SymmetricMemory>& symm_mem) {
            return reinterpret_cast<uintptr_t>(
                symm_mem->get_signal_pad_ptrs_dev());
          })
      .def_property_readonly(
          "multicast_ptr",
          [](const c10::intrusive_ptr<SymmetricMemory>& symm_mem) {
            return reinterpret_cast<uintptr_t>(symm_mem->get_multicast_ptr());
          })
      .def_property_readonly("buffer_size", &SymmetricMemory::get_buffer_size)
      .def_property_readonly("offset", &SymmetricMemory::get_offset)
      .def_property_readonly("device", &SymmetricMemory::get_device)
      // Convert the pybind `_SymmetricMemory` object into the TorchBind custom
      // class object (`__torch__.torch.classes.c10d.SymmetricMemory`) so it can
      // be passed to dispatcher ops that expect the TorchBind type.
      .def(
          "boxed",
          [](c10::intrusive_ptr<SymmetricMemory> self) {
            return torch::jit::toPyObject(c10::IValue(std::move(self)));
          })
      .def(
          "get_buffer",
          &SymmetricMemory::get_buffer,
          py::arg("rank"),
          py::arg("sizes"),
          py::arg("dtype"),
          py::arg("storage_offset") = 0)
      .def(
          "get_signal_pad",
          &SymmetricMemory::get_signal_pad,
          py::arg("rank"),
          py::arg("sizes") = py::list(),
          py::arg("dtype") = py::none(),
          py::arg("storage_offset") = 0)
      .def(
          "barrier",
          &SymmetricMemory::barrier,
          py::arg("channel") = 0,
          py::arg("timeout_ms") = 0)
      .def(
          "put_signal",
          &SymmetricMemory::put_signal,
          py::arg("dst_rank"),
          py::arg("channel") = 0,
          py::arg("timeout_ms") = 0)
      .def(
          "wait_signal",
          &SymmetricMemory::wait_signal,
          py::arg("src_rank"),
          py::arg("channel") = 0,
          py::arg("timeout_ms") = 0)
      .def(
          "get_remote_tensor",
          &SymmetricMemory::get_remote_tensor,
          py::arg("peer"),
          py::arg("sizes"),
          py::arg("dtype"))
      // A CFT handle is only valid for the group this SymmetricMemory was
      // rendezvoused with -- each group owns a separate set of logical
      // endpoints over the same allocation. Requires the group's communicator
      // to have been created with `host_cft_mode` enabled.
      .def(
          "get_peer_cft_handle",
          getPeerCftHandle,
          py::arg("peer"),
          "Return the (le_id, le_offset) CFT logical-endpoint coordinates "
          "addressing `peer`'s copy of this buffer, for use with the "
          "device-side ncclCft put/get/reduce API. NCCL backend only; the "
          "group's communicator must have been created with host_cft_mode "
          "enabled (see ncclConfig_t.host_cft_mode), and raises RuntimeError "
          "if the endpoints do not exist (unsupported GPU/driver/NCCL or "
          "host_cft_mode fallback on an unsupported stack).")
      .def(
          "get_multimem_cft_handle",
          getMultimemCftHandle,
          "Return the (le_id, le_offset) multicast CFT logical-endpoint "
          "coordinates for this buffer. Requires NVLS multicast support in "
          "addition to the get_peer_cft_handle requirements; the first call "
          "may be collective, so every rank of the group must reach it.")
      // Util functions that are often used together with symmetric memory but
      // not necessarily directly on symmetric memory.
      .def_static(
          "stream_write_value32",
          [](at::Tensor& input, int64_t offset, int64_t val) {
            // The range of `val` is checked inside the op
            auto op =
                c10::Dispatcher::singleton()
                    .findSchemaOrThrow("symm_mem::stream_write_value32_", "")
                    .typed<at::Tensor(at::Tensor&, int64_t, int64_t)>();
            return op.call(input, offset, val);
          },
          py::arg("input"),
          py::arg("offset"),
          py::arg("val"))
      .def_static(
          "memset32",
          [](at::Tensor& input, int64_t offset, int64_t val, int64_t count) {
            // The range of `val` is checked inside the op
            auto op = c10::Dispatcher::singleton()
                          .findSchemaOrThrow("symm_mem::memset32_", "")
                          .typed<at::Tensor(
                              at::Tensor&, int64_t, int64_t, int64_t)>();
            return op.call(input, offset, val, count);
          },
          py::arg("input"),
          py::arg("offset"),
          py::arg("val"),
          py::arg("count") = 1);

#ifdef USE_C10D_NCCL
#ifdef NCCL_HAS_SYMMEM_DEVICE_SUPPORT
  // Publish an externally-owned host ncclComm_t (passed as an opaque integer
  // pointer) into the per-device NCCLDevCommManager under `group_name`, so
  // NCCLSymmetricMemory can look it up by group name without the comm's
  // producer being a ProcessGroupNCCL. Producers that aren't ProcessGroupNCCL
  // (e.g. torchcomms backends) call this from Python to wire their comm into
  // symmetric memory. The caller retains ownership of the comm's lifetime;
  // pair this with `_unregister_external_nccl_comm` (see the
  // `_NcclCommRegistration` wrapper in torch.distributed._symmetric_memory).
  module.def(
      "_register_external_nccl_comm",
      [](const std::string& group_name, int64_t comm_ptr, c10::Device device) {
        TORCH_CHECK(
            comm_ptr != 0,
            "_register_external_nccl_comm: comm_ptr is null for group '",
            group_name,
            "'");
        ::c10d::symmetric_memory::NCCLDevCommManager::get(device).register_comm(
            group_name,
            // NOLINTNEXTLINE(performance-no-int-to-ptr)
            reinterpret_cast<ncclComm_t>(comm_ptr));
      },
      py::arg("group_name"),
      py::arg("comm_ptr"),
      py::arg("device"));

  // Drop the entry published by `_register_external_nccl_comm` so a successor
  // producer can register cleanly under the same `group_name`. Safe to call
  // when nothing is registered. Does not destroy the comm; lifetime stays with
  // the caller.
  module.def(
      "_unregister_external_nccl_comm",
      [](const std::string& group_name, c10::Device device) {
        ::c10d::symmetric_memory::NCCLDevCommManager::get(device)
            .unregister_comm(group_name);
      },
      py::arg("group_name"),
      py::arg("device"));
#endif // NCCL_HAS_SYMMEM_DEVICE_SUPPORT
#endif // USE_C10D_NCCL

  initStoreAndProcessGroupBindings(module);
  auto backend = initBackendBindings(module);
  initWorkBindings(module, backend);

  Py_RETURN_TRUE;
}

#undef PROCESS_GROUP_DEPRECATION_WARNING

} // namespace

// c10d methods on torch._C
static PyMethodDef methods[] = { // NOLINT
    {"_c10d_init", c10d_init, METH_NOARGS, nullptr},
    {nullptr, nullptr, 0, nullptr}};

// NOLINTNEXTLINE(misc-use-internal-linkage)
PyMethodDef* python_functions() {
  return methods;
}

} // namespace torch::distributed::c10d
