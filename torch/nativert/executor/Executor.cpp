#include <algorithm>
#include <memory>
#include <optional>

#include <c10/util/Enumerate.h>
#include <c10/util/Synchronized.h>
#include <torch/nativert/executor/ExecutionFrame.h>
#include <torch/nativert/executor/Executor.h>
#include <torch/nativert/executor/ParallelGraphExecutor.h>
#include <torch/nativert/executor/SerialGraphExecutor.h>
#include <torch/nativert/executor/Weights.h>
#include <torch/nativert/kernels/C10Kernel.h>
#include <torch/nativert/kernels/KernelFactory.h>

namespace torch::nativert {

Executor::Executor(
    torch::nativert::ExecutorConfig executorConfig,
    std::shared_ptr<Graph> graph,
    const std::shared_ptr<Weights>& weights,
    const std::shared_ptr<caffe2::serialize::PyTorchStreamReader>&
        pytorchStreamReader)
    : executorConfig_(std::move(executorConfig)),
      graph_(std::move(graph)),
      constantFolder_(
          executorConfig_.runConstFolding
              ? std::optional<ConstantFolder>(*graph_)
              : std::nullopt),
      lastClearedTimestamp_(getCurrentTimestampSeconds()) {
  TORCH_CHECK(
      executorConfig_.maxNumConcurrentThreads > 0,
      "maxNumConcurrentThreads must be positive");
  if (weights) {
    initialize(weights, pytorchStreamReader);
  }
}

void Executor::initialize(
    const std::shared_ptr<Weights>& weights,
    const std::shared_ptr<caffe2::serialize::PyTorchStreamReader>&
        pytorchStreamReader) {
  auto start = std::chrono::high_resolution_clock::now();

  auto executionKernels = KernelFactory().initializeNodeKernels(
      *graph_, weights, executorConfig_, pytorchStreamReader);

  if (constantFolder_.has_value()) {
    constantFolder_->unlinkConstants(executionKernels.nodeKernels);
  }

  const auto& kernelSchemas = getKernelSchemas(executionKernels.nodeKernels);

  if (executorConfig_.maxParallelOps > 1) {
    graphExecutor_ = std::make_unique<ParallelGraphExecutor>(
        *graph_, std::move(executionKernels.nodeKernels), executorConfig_);
  } else {
    graphExecutor_ = std::make_unique<torch::nativert::SerialGraphExecutor>(
        *graph_, std::move(executionKernels.nodeKernels), executorConfig_);
  }

  delegateExecutors_ = std::move(executionKernels.delegateExecutors);
  constFoldingExecutions_ = std::move(executionKernels.constFoldingExecutions);

  initWeights(weights);

  if (executorConfig_.layoutPlannerSettings.enabled()) {
    layoutPlanner_ = std::make_unique<LayoutPlanner>(
        *graph_,
        kernelSchemas,
        ExecutionFrame::getPersistentValueMask(*graph_, weights.get()),
        executorConfig_.layoutPlannerSettings);
  }

  auto end = std::chrono::high_resolution_clock::now();
  LOG(INFO) << "Initialization completed in "
            << std::chrono::duration_cast<std::chrono::milliseconds>(
                   end - start)
                   .count()
            << " ms";
}

/* static */ c10::
    FastMap<std::string /* target */, torch::nativert::FunctionSchema>
    Executor::getKernelSchemas(
        const std::vector<std::unique_ptr<OpKernel>>& kernels) {
  c10::FastMap<std::string, torch::nativert::FunctionSchema> output;
  for (const auto& kernel : kernels) {
    if (const auto* casted = dynamic_cast<C10Kernel*>(kernel.get()); casted) {
      output.insert({std::string(kernel->node()->target()), casted->schema()});
    }
  }
  return output;
}

void Executor::atomicSwapWeights(std::shared_ptr<Weights> weights) {
  weights_.withLock([&](auto& w) { w = std::move(weights); });

  // update weights in delegate executors
  for (auto& delegateExecutor : delegateExecutors_) {
    delegateExecutor->commitWeights();
  }
}

void Executor::maybeRunConstantFolding(
    const std::shared_ptr<Weights>& weights) {
  for (auto& execution : constFoldingExecutions_) {
    ExecutionFrame constFoldingFrame(execution.executor->graph());
    std::vector<c10::IValue> inputs;
    inputs.reserve(graph_->signature().inputsToWeights().size());
    for (const auto& [_, name] : graph_->signature().inputsToWeights()) {
      inputs.emplace_back(weights->at(name));
    }

    auto outputs = execution.executor->execute(constFoldingFrame, inputs);
    for (const auto& [idx, value] :
         c10::enumerate(execution.executor->graph().outputs())) {
      weights->updateFoldedConst(value->name(), outputs.at(idx));
    }
  }
  // runtime constant folding after the run_const_graph HOPs, if applicable
  if (constantFolder_.has_value()) {
    constantFolder_->evaluate(*weights);
  }
}

void Executor::processWeights(const std::shared_ptr<Weights>& weights) {
  maybeRunConstantFolding(weights);
  for (auto& delegateExecutor : delegateExecutors_) {
    delegateExecutor->processWeights(weights);
  }
}

void Executor::initWeights(const std::shared_ptr<Weights>& weights) {
  maybeRunConstantFolding(weights);

  weights_.withLock([&](auto& w) { w = std::move(weights); });

  for (auto& delegateExecutor : delegateExecutors_) {
    delegateExecutor->initWeights(weights);
  }
}

namespace {
void validateInput(
    const std::string& inputName,
    const at::Tensor& inputTensor,
    const torch::nativert::TensorMeta& tensorValueMeta) {
  TORCH_CHECK(
      inputTensor.dtype() == tensorValueMeta.dtype(),
      "Input tensor dtype mismatch for ",
      inputName,
      ", expecting ",
      c10::toString(tensorValueMeta.dtype()),
      " but got ",
      inputTensor.dtype().name());

  TORCH_CHECK(
      inputTensor.device() == tensorValueMeta.device(),
      "Input tensor device mismatch for ",
      inputName,
      ", expecting ",
      tensorValueMeta.device().str(),
      " but got ",
      inputTensor.device().str());
}

} // namespace

// validate input tensor's dtype matches tensorMeta
void Executor::validateInputs(const std::vector<c10::IValue>& inputs) const {
  const auto& inputValues = graph_->userInputs();
  const auto& tensorValuesMeta = graph_->tensorValuesMeta();
  TORCH_CHECK(inputs.size() == inputValues.size(), "Input size mismatch");
  for (auto&& [i, actualInput] : c10::enumerate(inputs)) {
    if (actualInput.isTensor()) {
      const auto& inputName = std::string(inputValues[i]->name());
      auto it = tensorValuesMeta.find(inputName);
      TORCH_CHECK(
          it != tensorValuesMeta.end(),
          "Couldn't find ",
          inputName,
          " in tensorValuesMeta");
      validateInput(inputName, actualInput.toTensor(), it->second);
    }
  }
}

Executor::ExecutorFramePtr Executor::getExecutorFrameFromPool() {
  std::unique_ptr<ExecutionFrame> frame;
  bool shouldCreateFrame = false;

  {
    std::unique_lock<std::mutex> lock(poolMutex_);
    while (executionFrames_.empty() && inactiveExecutionFrames_.empty()) {
      const int64_t numFrames =
          numExecutionFrames_.load(std::memory_order_relaxed);
      if (numFrames < executorConfig_.maxNumConcurrentThreads) {
        numExecutionFrames_.store(numFrames + 1, std::memory_order_relaxed);
        shouldCreateFrame = true;
        break;
      }
      ++waitingThreads_;
      poolCv_.wait(lock);
      --waitingThreads_;
    }
    if (!shouldCreateFrame) {
      auto& freeFrames = executionFrames_.empty() ? inactiveExecutionFrames_
                                                  : executionFrames_;
      frame = std::move(freeFrames.front());
      freeFrames.pop_front();
    }
  }

  // Weights are read only after any wait on poolCv_, so a caller that waited
  // uses weights swapped in while it was waiting.
  if (shouldCreateFrame) {
    try {
      const auto weights = getWeights();
      frame = std::make_unique<ExecutionFrame>(
          *graph_, *weights, executorConfig_, layoutPlanner_.get());
    } catch (...) {
      {
        std::lock_guard<std::mutex> lock(poolMutex_);
        releaseFrameSlotLocked();
      }
      throw;
    }
    return ExecutorFramePtr{std::move(frame), *this};
  }

  ExecutorFramePtr ptr{std::move(frame), *this};
  const auto weights = getWeights();
  if (ptr->weightVersion() != weights->version()) {
    ptr->setWeights(*weights);
  }
  return ptr;
}

void Executor::releaseFrameSlotLocked() {
  numExecutionFrames_.fetch_sub(1, std::memory_order_relaxed);
  if (waitingThreads_ > 0) {
    poolCv_.notify_one();
  }
}

Executor::CleanupResult Executor::clearStaleExecutionFramesLocked(int64_t now) {
  lastClearedTimestamp_ = now;

  const size_t activeFramesSize = executionFrames_.size();
  const size_t inactiveFramesSize = inactiveExecutionFrames_.size();
  const size_t total = activeFramesSize + inactiveFramesSize;

  // If number of active frames is less than the configured min, transfer the
  // difference from inactive frames so they are kept across this pass.
  const size_t configuredMin = static_cast<size_t>(
      std::max<int64_t>(0, executorConfig_.minNumExecutionFrames));
  const size_t minFramesToKeep = std::min(configuredMin, total);
  const size_t framesToTransfer = activeFramesSize < minFramesToKeep
      ? minFramesToKeep - activeFramesSize
      : 0;
  for (size_t i = 0; i < framesToTransfer && !inactiveExecutionFrames_.empty();
       ++i) {
    executionFrames_.push_back(std::move(inactiveExecutionFrames_.front()));
    inactiveExecutionFrames_.pop_front();
  }

  // Clear remaining inactive frames (unused in the last interval). Swap them
  // out in O(1); the caller destroys them after releasing poolMutex_, and
  // their slots stay taken until then.
  std::deque<std::unique_ptr<ExecutionFrame>> framesToDestroy;
  framesToDestroy.swap(inactiveExecutionFrames_);

  // Move active frames to inactive so they are cleared next time if unused.
  inactiveExecutionFrames_.swap(executionFrames_);

  return CleanupResult{std::move(framesToDestroy), total};
}

void Executor::destroyStaleFrames(CleanupResult&& cleanup) {
  const size_t numCleared = cleanup.framesToDestroy.size();
  LOG(INFO) << "Cleared " << numCleared << " out of "
            << cleanup.totalBeforeCleanup
            << " ExecutionFrame instances in the pool";
  if (numCleared == 0) {
    return;
  }
  cleanup.framesToDestroy.clear();

  std::lock_guard<std::mutex> lock(poolMutex_);
  numExecutionFrames_.fetch_sub(
      static_cast<int64_t>(numCleared), std::memory_order_relaxed);
  if (waitingThreads_ > 0) {
    poolCv_.notify_all();
  }
}

void Executor::clearStaleExecutionFrames() {
  CleanupResult cleanup;
  {
    std::lock_guard<std::mutex> lock(poolMutex_);
    cleanup = clearStaleExecutionFramesLocked(getCurrentTimestampSeconds());
  }
  destroyStaleFrames(std::move(cleanup));
}

void Executor::returnExecutorFrameToPool(
    std::unique_ptr<ExecutionFrame> frame) {
  try {
    frame->destroyBorrowedIValues();
    // When tryFreeUnmanagedValuesAfterUse is false, intermediate values are
    // not freed during execution. Clear them here to prevent stale tensor
    // data from persisting across frame reuses (e.g. during rebatching with
    // varying batch sizes, stale tensors can cause out-of-bounds accesses).
    if (!executorConfig_.tryFreeUnmanagedValuesAfterUse) {
      frame->clearNonPersistentValues();
    }
  } catch (...) {
    {
      std::lock_guard<std::mutex> lock(poolMutex_);
      releaseFrameSlotLocked();
    }
    throw;
  }

  // Check if it's time to clean up stale frames
  // TODO: consider moving cleanup to a dedicated thread so it does not impact
  // p99 latency
  const int64_t now = executorConfig_.doExecutionFrameCleanup
      ? getCurrentTimestampSeconds()
      : 0;
  std::optional<CleanupResult> cleanup;
  {
    std::lock_guard<std::mutex> lock(poolMutex_);
    if (executorConfig_.doExecutionFrameCleanup &&
        now - lastClearedTimestamp_ >
            executorConfig_.executionFramePoolCleanupIntervalSec) {
      cleanup = clearStaleExecutionFramesLocked(now);
    }
    // Always return to active execution frame pool, indicating that frame was
    // used in the previous time interval
    executionFrames_.push_back(std::move(frame));
    if (waitingThreads_ > 0) {
      poolCv_.notify_one();
    }
  }

  if (cleanup) {
    destroyStaleFrames(std::move(*cleanup));
  }
}

std::vector<c10::IValue> Executor::execute(std::vector<c10::IValue> inputs) {
  if (executorConfig_.validateInputs) {
    validateInputs(inputs);
  }

  auto executionFrame = getExecutorFrameFromPool();
  return graphExecutor_->execute(*executionFrame, std::move(inputs));
}

std::vector<c10::IValue> Executor::execute(
    const std::vector<c10::IValue>& args,
    const std::unordered_map<std::string, c10::IValue>& kwargs,
    const ITreeSpec& inputTreeSpec) {
  auto executionFrame = getExecutorFrameFromPool();

  std::optional<std::vector<c10::IValue>> outputs;
  const auto userInputs = graph_->userInputs();
  const auto& tensorValuesMeta = graph_->tensorValuesMeta();
  TORCH_CHECK(userInputs.size() == inputTreeSpec.numIValues());

  auto executionFrameFillUserInputs = [&](const c10::IValue& leaf,
                                          const Value* value) {
    // validate input tensor's dtype and device matches tensorMeta
    if (executorConfig_.validateInputs && leaf.isTensor()) {
      const auto& inputName = std::string(value->name());
      auto it = tensorValuesMeta.find(inputName);
      TORCH_CHECK(
          it != tensorValuesMeta.end(),
          "Couldn't find ",
          inputName,
          " in tensorValuesMeta");
      validateInput(inputName, leaf.toTensor(), it->second);
    }
    executionFrame->setBorrowedIValue(
        value->id(), c10::MaybeOwnedTraits<c10::IValue>::createBorrow(leaf));
  };
  ivalueApplyFromArgs(
      executionFrameFillUserInputs, args, kwargs, inputTreeSpec);
  try {
    outputs = graphExecutor_->executeWithPrefilledFrame(*executionFrame);
  } catch (const std::exception& e) {
    LOG(ERROR) << "Exception during executeWithPrefilledFrame: " << e.what();
    throw;
  }

  return std::move(*outputs);
}

ProfileMetrics Executor::benchmarkIndividualNodes(
    const std::vector<std::vector<c10::IValue>>& inputsList,
    const uint32_t warmupRuns,
    const uint32_t mainRuns) {
  TORCH_CHECK(!inputsList.empty(), "Need at least one input to benchmark");
  TORCH_CHECK(warmupRuns >= 1 && mainRuns >= 1, "Need at least one run");

  for (const auto& inputs : inputsList) {
    if (executorConfig_.validateInputs) {
      validateInputs(inputs);
    }
  }
  auto executionFrame = getExecutorFrameFromPool();
  auto benchmarkResults = graphExecutor_->benchmarkIndividualNodes(
      *executionFrame, inputsList, warmupRuns, mainRuns);

  return benchmarkResults;
}

int64_t Executor::getCurrentTimestampSeconds() const {
  return std::chrono::duration_cast<std::chrono::seconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

std::vector<DelegateExecutor*> Executor::getDelegates() {
  std::vector<DelegateExecutor*> delegates;
  delegates.reserve(delegateExecutors_.size());
  for (const auto& delegateExecutor : delegateExecutors_) {
    delegates.emplace_back(delegateExecutor.get());
  }
  return delegates;
}

} // namespace torch::nativert
