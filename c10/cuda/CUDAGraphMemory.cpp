#include <c10/cuda/impl/CUDAGraphMemory.h>

#include <c10/util/Exception.h>

namespace c10::cuda::CUDAGraphMemory {

/*
Note [Balanced conditional capture teardown]

Before root capture_end() can proceed, end_capture_to_conditional_node() must
have been called for the root's child (nested conditional) captures. Similarly,
when a capture is abandoned and torn down via CUDAGraph::reset(), any remaining
child captures are unwound in LIFO order before the root capture ends.

end_capture_to_conditional_node() corresponds to
CUDAGraph::end_capture_to_conditional_node() in
aten/src/ATen/cuda/CUDAGraph.cpp. It calls markCaptureEnd, which forwards to
CaptureTracker::captureEnd(child_capture_id) for the native caching allocator.

Therefore, by the time CaptureTracker::captureEnd is called for a root capture,
its children's capture_tree_ and reuse_stream_aliases_ entries have been erased,
their surviving block_allocation_captures_ entries have been reparented to the
root, and invalid_capture_free_count from each child has been accumulated to the
root's invalid_capture_free_count.

If this expectation turns out to be too strict, and we encounter a use case
where captureEnd on a root capture must also tear down some nested capture
metadata, we can relax it.
*/

void CaptureTracker::captureBegin() {
  ++active_captures_;
}

void CaptureTracker::captureBegin(const CaptureRegistration& registration) {
  TORCH_INTERNAL_ASSERT(registration.capture_id != 0);
  TORCH_INTERNAL_ASSERT(!capture_tree_.count(registration.capture_id));

  CaptureId_t root_capture_id = registration.capture_id;
  if (registration.parent_capture_id.has_value()) {
    auto parent_it = capture_tree_.find(*registration.parent_capture_id);
    TORCH_INTERNAL_ASSERT(
        parent_it != capture_tree_.end(),
        "Conditional capture parent is not active");
    root_capture_id = parent_it->second.root_capture_id;
  }

  capture_tree_.emplace(
      registration.capture_id,
      CaptureTreeNode{
          registration.parent_capture_id,
          root_capture_id,
          registration.primary_stream});
  captureBegin();
  if (registration.parent_capture_id.has_value()) {
    reuse_stream_aliases_.emplace(
        registration.primary_stream,
        reuseStream(registration.parent_dependency_stream));
  }
}

void CaptureTracker::captureEnd() {
  TORCH_INTERNAL_ASSERT(
      active_captures_ > 0, "captureEnd called with no active capture");
  --active_captures_;
}

size_t CaptureTracker::captureEnd(CaptureId_t capture_id) {
  auto capture_it = capture_tree_.find(capture_id);
  TORCH_INTERNAL_ASSERT(
      capture_it != capture_tree_.end(),
      "Capture is not registered or has already ended");
  const CaptureTreeNode ended_capture = capture_it->second;

  if (ended_capture.parent_capture_id.has_value()) {
    auto parent_it = capture_tree_.find(*ended_capture.parent_capture_id);
    TORCH_INTERNAL_ASSERT(
        parent_it != capture_tree_.end(),
        "Conditional capture parent is not active");
    // Surviving child allocations now belong to the enclosing capture.
    for (auto& [_, allocation_capture_id] : block_allocation_captures_) {
      if (allocation_capture_id == capture_id) {
        allocation_capture_id = *ended_capture.parent_capture_id;
      }
    }
    parent_it->second.invalid_capture_free_count +=
        ended_capture.invalid_capture_free_count;
    reuse_stream_aliases_.erase(ended_capture.primary_stream);
  } else {
    // In this branch, capture_id is a root node.
    // See Note [Balanced conditional capture teardown] above.
    for (const auto& [id, node] : capture_tree_) {
      TORCH_INTERNAL_ASSERT(
          id == capture_id || node.root_capture_id != capture_id,
          "Root capture ended with an active conditional capture. "
          "Call end_capture_to_conditional_node() for each open conditional "
          "body before calling capture_end() on the parent graph.");
    }
    for (auto it = block_allocation_captures_.begin();
         it != block_allocation_captures_.end();) {
      if (it->second == capture_id) {
        it = block_allocation_captures_.erase(it);
      } else {
        ++it;
      }
    }
  }
  capture_tree_.erase(capture_it);
  captureEnd();
  return ended_capture.invalid_capture_free_count;
}

AllocationContext CaptureTracker::allocationContext(
    cudaStream_t request_stream) const {
  const auto info = c10::cuda::captureInfoMayInitCtx(request_stream);
  AllocationContext context{info.status != CaptureStatus::None, std::nullopt};
  if (info.status != CaptureStatus::Active) {
    return context;
  }

  auto capture_it = capture_tree_.find(info.id);
  if (capture_it == capture_tree_.end()) {
    return context;
  }
  context.tracked_capture_id = info.id;
  return context;
}

cudaStream_t CaptureTracker::reuseStream(cudaStream_t stream) const {
  auto it = reuse_stream_aliases_.find(stream);
  return it == reuse_stream_aliases_.end() ? stream : it->second;
}

void CaptureTracker::recordAllocation(
    const void* block,
    const AllocationContext& context) {
  if (!context.tracked_capture_id.has_value()) {
    return;
  }
  block_allocation_captures_.insert_or_assign(
      block, *context.tracked_capture_id);
}

void CaptureTracker::recordFree(const void* block, cudaStream_t free_stream) {
  TORCH_INTERNAL_ASSERT(hasActiveCaptures());
  auto allocation_it = block_allocation_captures_.find(block);
  if (allocation_it == block_allocation_captures_.end()) {
    return;
  }

  const AllocationContext free_context = allocationContext(free_stream);
  if (free_context.tracked_capture_id.has_value()) {
    const auto allocation_capture_it =
        capture_tree_.find(allocation_it->second);
    const auto free_capture_it =
        capture_tree_.find(*free_context.tracked_capture_id);
    if (allocation_capture_it != capture_tree_.end() &&
        free_capture_it != capture_tree_.end() &&
        allocation_capture_it->second.root_capture_id ==
            free_capture_it->second.root_capture_id &&
        !isFreeInAllocationCaptureOrAncestor(
            allocation_it->second, *free_context.tracked_capture_id)) {
      ++free_capture_it->second.invalid_capture_free_count;
    }
  }
  block_allocation_captures_.erase(allocation_it);
}

bool CaptureTracker::isFreeInAllocationCaptureOrAncestor(
    CaptureId_t allocation_capture_id,
    CaptureId_t free_capture_id) const {
  while (true) {
    if (allocation_capture_id == free_capture_id) {
      return true;
    }
    auto allocation_capture_it = capture_tree_.find(allocation_capture_id);
    if (allocation_capture_it == capture_tree_.end()) {
      return false;
    }
    const auto parent_capture_id =
        allocation_capture_it->second.parent_capture_id;
    if (!parent_capture_id.has_value()) {
      return false;
    }
    allocation_capture_id = *parent_capture_id;
  }
}

} // namespace c10::cuda::CUDAGraphMemory
