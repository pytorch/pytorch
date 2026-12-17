// Spliced after interface.cpp into models compiled with
// aot_inductor.cudagraphs=True: the entry points of the static-inputs CUDA
// graph I/O mode, AOTI_CUDA_GRAPH_IO_STATIC_INPUTS in interface.h. Models
// compiled without it don't export them.
#if defined(USE_CUDA) && defined(AOTI_CUDA_GRAPHS)

namespace {
torch::aot_inductor::AOTInductorModelContainer* cuda_graph_container(
    AOTInductorModelContainerHandle container_handle) {
  return reinterpret_cast<torch::aot_inductor::AOTInductorModelContainer*>(
      container_handle);
}
} // namespace

extern "C" {

AOTIRuntimeError AOTInductorModelContainerSetCudaGraphIOMode(
    AOTInductorModelContainerHandle container_handle,
    int32_t io_mode) AOTI_RUNTIME_TRY({
  cuda_graph_container(container_handle)->set_cuda_graph_io_mode(io_mode);
  return AOTI_RUNTIME_SUCCESS;
})

AOTIRuntimeError AOTInductorModelContainerCaptureCudaGraphsOnInstance(
    AOTInductorModelContainerHandle container_handle,
    size_t instance,
    AtenTensorHandle* input_handles, // array of input AtenTensorHandle; handles
                                     // are stolen; the array itself is borrowed
    size_t num_inputs,
    AOTInductorStreamHandle stream_handle,
    AOTIProxyExecutorHandle proxy_executor_handle) AOTI_RUNTIME_TRY({
  auto* container = cuda_graph_container(container_handle);
  AOTI_VECTOR_SIZE_CHECK(num_inputs, container->num_inputs(), "inputs");
  auto stream =
      reinterpret_cast<torch::aot_inductor::DeviceStreamType>(stream_handle);
  AOTINoGradGuard guard;
  container->capture_cuda_graphs_on_instance(
      instance, input_handles, stream, proxy_executor_handle);
  return AOTI_RUNTIME_SUCCESS;
})

AOTIRuntimeError AOTInductorModelContainerRunWithCudaGraphsOnInstanceBorrowedOutputs(
    AOTInductorModelContainerHandle container_handle,
    size_t instance,
    AtenTensorHandle* input_handles, // array of input AtenTensorHandle; handles
                                     // are stolen; the array itself is borrowed
    size_t num_inputs,
    AtenTensorHandle*
        output_handles, // array for writing output AtenTensorHandle; handles
                        // will be stolen by the caller; the array itself is
                        // borrowed
    size_t num_outputs,
    AOTInductorStreamHandle stream_handle,
    AOTIProxyExecutorHandle proxy_executor_handle) AOTI_RUNTIME_TRY({
  auto* container = cuda_graph_container(container_handle);
  AOTI_VECTOR_SIZE_CHECK(num_inputs, container->num_inputs(), "inputs");
  AOTI_VECTOR_SIZE_CHECK(num_outputs, container->num_outputs(), "outputs");
  auto stream =
      reinterpret_cast<torch::aot_inductor::DeviceStreamType>(stream_handle);
  AOTINoGradGuard guard;
  container->run_with_cuda_graphs_on_instance_borrowed_outputs(
      instance, input_handles, output_handles, stream, proxy_executor_handle);
  return AOTI_RUNTIME_SUCCESS;
})

} // extern "C"

#endif // defined(USE_CUDA) && defined(AOTI_CUDA_GRAPHS)
