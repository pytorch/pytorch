#include <ATen/ThreadLocalState.h>

#if !defined(CAFFE2_IS_XPLAT_BUILD) && !defined(C10_MOBILE) && !defined(BUILD_LITE_INTERPRETER)
#include <ATen/autocast_mode.h>
#endif

#include <ATen/record_function.h>
#include <ATen/SavedTensorHooks.h>
#include <ATen/FunctionalTensorWrapper.h>
#include <ATen/DTensorState.h>
#include <c10/core/impl/FakeTensorModeTLS.h>

namespace at {

namespace {

bool isDefaultSavedTensorHooks(const impl::SavedTensorDefaultHooksTLS& hooks) {
  return hooks.stack.empty() && !hooks.disabled_error_message && !hooks.is_tracing;
}

std::optional<impl::SavedTensorDefaultHooksTLS> captureSavedTensorHooks() {
  const auto& hooks = SavedTensorDefaultHooks::get_tls_state();
  // Copying even an empty std::deque can allocate on every backward node.
  if (isDefaultSavedTensorHooks(hooks)) {
    return std::nullopt;
  }
  return hooks;
}

} // namespace

ThreadLocalState::ThreadLocalState()
    : dispatch_key_(c10::impl::tls_local_dispatch_key_set()),
      fake_tensor_mode_state_(c10::impl::FakeTensorModeTLS::get_state()),
      in_kernel_invocation_state_(c10::impl::FakeTensorModeTLS::in_kernel_invocation()),
      debug_info_(c10::ThreadLocalDebugInfo::current()),
      tunableop_binding_(GetTunableOpBinding()),
      rf_tls_(at::get_record_function_tls_()), functorch_tls_(functorch::getCopyOfFuncTorchTLS()),
      autograd_tls_(c10::AutogradState::get_tls_state()),
      graph_exec_group_state_(c10::GraphExecGroupState::get_tls_state()),
      torch_dispatch_mode_state_(c10::impl::TorchDispatchModeTLS::get_state()), python_dispatcher_state_(c10::impl::PythonDispatcherTLS::get_state()),
      python_torch_function_state_(at::impl::PythonTorchFunctionTLS::get_state()),
      saved_tensors_default_hooks_state_(captureSavedTensorHooks()),
      node_creation_hooks_state_(at::impl::NodeCreationHooks::get_tls_state()),
      functionalization_reapply_views_state_(at::functionalization::impl::getFunctionalizationReapplyViewsTLS()),
      dtensor_allow_implicit_replication_(at::get_dtensor_allow_implicit_replication()),
      deterministic_algorithms_override_(at::getDeterministicAlgorithmsOverride()),
      saved_objects_(at::impl::ThreadLocalPythonObjects::get_state()) {
#if !defined(CAFFE2_IS_XPLAT_BUILD) && !defined(C10_MOBILE) && !defined(BUILD_LITE_INTERPRETER)
  autocast_dtypes_ = at::autocast::detail::get_autocast_dtypes();
#endif
}

void ThreadLocalState::set_grad_mode(bool enabled) {
  autograd_tls_.set_grad_mode(enabled);
}

bool ThreadLocalState::get_grad_mode() const {
  return autograd_tls_.get_grad_mode();
}

void ThreadLocalState::set_multithreading_enabled(bool enabled) {
  autograd_tls_.set_multithreading_enabled(enabled);
}

/* static */
void ThreadLocalState::setThreadLocalState(
    const ThreadLocalState& state) {
  // Note that setting the InferenceMode TLS in this function is ONLY ok because we always
  // restore the dispatch key set TLS at the same time.
  c10::AutogradState::set_tls_state(state.autograd_tls_);
  c10::GraphExecGroupState::set_tls_state(state.graph_exec_group_state_);

  c10::impl::TorchDispatchModeTLS::set_state(state.torch_dispatch_mode_state_);

  at::impl::PythonTorchFunctionTLS::set_state(state.python_torch_function_state_);

  at::set_record_function_tls_(state.rf_tls_);

  if (const auto& hooks = state.saved_tensors_default_hooks_state_) {
    SavedTensorDefaultHooks::set_tls_state(*hooks);
  } else if (!isDefaultSavedTensorHooks(SavedTensorDefaultHooks::get_tls_state())) {
    SavedTensorDefaultHooks::set_tls_state({});
  }

  at::impl::NodeCreationHooks::set_tls_state(state.node_creation_hooks_state_);

  c10::impl::PythonDispatcherTLS::set_state(state.python_dispatcher_state_);

  // Released at the end, once the dispatch key set is restored
  auto prev_fake_tensor_mode_state =
      c10::impl::FakeTensorModeTLS::create_state(state.fake_tensor_mode_state_);
  c10::impl::FakeTensorModeTLS::set_in_kernel_invocation(state.in_kernel_invocation_state_);

  at::set_dtensor_allow_implicit_replication(state.dtensor_allow_implicit_replication_);

  at::setDeterministicAlgorithmsOverride(state.deterministic_algorithms_override_);

  c10::ThreadLocalDebugInfo::_forceCurrentDebugInfo(state.debug_info_);
  SetTunableOpBinding(state.tunableop_binding_);

  c10::impl::_force_tls_local_dispatch_key_set(state.dispatch_key_);

  functorch::setFuncTorchTLS(state.functorch_tls_);

  at::functionalization::impl::setFunctionalizationReapplyViewsTLS(state.functionalization_reapply_views_state_);

  at::impl::ThreadLocalPythonObjects::set_state(state.saved_objects_);
#if !defined(CAFFE2_IS_XPLAT_BUILD) && !defined(C10_MOBILE) && !defined(BUILD_LITE_INTERPRETER)
  at::autocast::detail::set_autocast_dtypes(state.autocast_dtypes_);
#endif
}

} // namespace at
