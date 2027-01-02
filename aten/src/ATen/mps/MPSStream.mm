//  Copyright © 2022 Apple Inc.

#include <ATen/mps/MPSActivityProfiler.h>
#include <ATen/mps/MPSAllocatorInterface.h>
#include <ATen/mps/MPSProfiler.h>
#include <ATen/mps/MPSStream.h>
#include <c10/metal/error.h>
#include <c10/util/CallOnce.h>
#include <c10/util/irange.h>

#include <array>
#include <atomic>

@interface MPSGraphExecutionDescriptor ()
@property(readwrite, atomic) BOOL enableCommitAndContinue;
@end

@interface MPSStreamCommandBuffer : MPSCommandBuffer
@property(nonatomic) std::function<void()> willCommitAndContinue;
@end
@implementation MPSStreamCommandBuffer
- (void)commitAndContinue {
  _willCommitAndContinue();
  [super commitAndContinue];
}
@end

namespace at::mps {
namespace {
// Returns true if the command buffer failed to execute (e.g. was aborted by the driver)
bool commandBufferFailed(id<MTLCommandBuffer> cb, bool& is_oom, int32_t& code, std::string& message) {
  if (cb.status != MTLCommandBufferStatusError) {
    return false;
  }
  NSError* error = cb.error;
  is_oom = [error.domain isEqualToString:MTLCommandBufferErrorDomain] && error.code == MTLCommandBufferErrorOutOfMemory;
  code = error ? static_cast<int32_t>(error.code) : 0;
  message = error ? std::string(error.localizedDescription.UTF8String) : std::string("unknown error");
  return true;
}
} // namespace

//-----------------------------------------------------------------
//  MPSStream
//-----------------------------------------------------------------

namespace {
// Key for dispatch_queue_set_specific(): each stream's serial queue stores its MPSStream* under this address.
// Per dispatch/queue.h keys are only compared as pointers and never dereferenced, and only NULL is reserved,
// so the value of the variable does not matter.
constexpr char kStreamQueueKey = 0;
} // namespace

MPSStream::MPSStream(Stream stream) : _stream(stream) {
  _queryEvent = [MPSDevice::getInstance()->device() newSharedEvent];
  _commandQueue = [MPSDevice::getInstance()->device() newCommandQueue];
  TORCH_CHECK(_stream.device_type() == DeviceType::MPS);
  _serialQueue = dispatch_queue_create("metal gpu stream", nullptr);
  dispatch_queue_set_specific(_serialQueue, &kStreamQueueKey, this, nullptr);
  _executionDescriptor = [MPSGraphExecutionDescriptor new];
  _compilationDescriptor = [MPSGraphCompilationDescriptor new];

  // disable commitAndContinue if Signpost tracing is enabled
  if (getMPSProfiler().isSignpostTracingEnabled() || getMPSProfiler().isCaptureEnabled()) {
    _enableCommitAndContinue = false;
  }
  _executionDescriptor.enableCommitAndContinue = _enableCommitAndContinue;

  // Choose level which optimizes for GPU
  _compilationDescriptor.optimizationLevel = MPSGraphOptimizationLevel0;
  _executionDescriptor.compilationDescriptor = _compilationDescriptor;

  _errorBuffer = [MPSDevice::getInstance()->device() newBufferWithLength:sizeof(c10::metal::ErrorMessages)
                                                                 options:MTLResourceStorageModeShared];
  std::memset([_errorBuffer contents], 0, 1024);

  _timingEvent = [device() newEvent];
  _timingScratchBuffer = [device() newBufferWithLength:4 options:MTLResourceStorageModePrivate];
}

MPSStream::~MPSStream() {
  [_timingEvent release];
  _timingEvent = nil;
  [_timingScratchBuffer release];
  _timingScratchBuffer = nil;
  [_queryEvent release];
  _queryEvent = nil;
  [_commandQueue release];
  _commandQueue = nil;
  [_executionDescriptor release];
  [_compilationDescriptor release];
  _executionDescriptor = nil;
  [_errorBuffer release];
  _errorBuffer = nil;
  _compilationDescriptor = nil;

  assert(_commandBuffer == nil);
}

MPSCommandBuffer* MPSStream::commandBuffer() {
  if (!_commandBuffer) {
    auto cb = [[MPSStreamCommandBuffer alloc] initWithCommandBuffer:[_commandQueue commandBuffer]];
    cb.willCommitAndContinue = [this] { addErrorHandler(); };
    _commandBuffer = cb;
  }
  return _commandBuffer;
}

id<MTLDevice> MPSStream::device() const {
  return [_commandQueue device];
}

bool MPSStream::isOnQueue() const {
  return dispatch_get_specific(&kStreamQueueKey) == this;
}

id<MTLComputeCommandEncoder> MPSStream::commandEncoder() {
  // endKernelCoalescing() ends and releases the encoder, and the serial queue is the only thing that orders it
  // against a kernel that is still encoding, so an encoder fetched outside of the queue can be released mid-use
  TORCH_CHECK(isOnQueue(),
              "MPSStream::commandEncoder() must be called from a block running on the stream's queue(), "
              "see https://github.com/pytorch/pytorch/issues/197805");
  if (!_commandEncoder) {
    _commandEncoder = [commandBuffer() computeCommandEncoder].retain;
  }
  ++_kernelsSinceCommit;
  markWorkEncoded();

  return _commandEncoder;
}

void MPSStream::commitIfNeeded() {
#ifdef USE_KINETO
  // Keep work without an endProfileKernel hook out of the next timed buffer.
  if (_kernelsSinceCommit && isMPSActivityProfilerEnabled()) {
    synchronize(SyncType::COMMIT);
    return;
  }
#endif
  // Encoded kernels only start running once their command buffer is committed, so commit every kKernelsPerCommit
  // of them. Metal blocks the creation of a command buffer while its queue has 64 uncompleted ones, which would
  // stall the caller, so skip the commit while kMaxCommandBuffersInFlight of the stream's own commits are in
  // flight (MPSGraph's are not counted).
  constexpr uint32_t kKernelsPerCommit = 16; // See https://github.com/pytorch/pytorch/pull/200181 for the sweep
  constexpr uint32_t kMaxCommandBuffersInFlight = 32;
  if (_enableCommitAndContinue && _kernelsSinceCommit >= kKernelsPerCommit &&
      _commandBuffersInFlight < kMaxCommandBuffersInFlight) {
    synchronize(SyncType::COMMIT);
  }
}

void MPSStream::synchronize(SyncType syncType) {
  endKernelCoalescing();
#ifdef USE_KINETO
  // Copies and MPSGraph can otherwise share a buffer with a timed kernel.
  if ((syncType == SyncType::NONE || syncType == SyncType::COMMIT_ADAPTIVE) && isMPSActivityProfilerEnabled()) {
    syncType = SyncType::COMMIT;
  }
#endif
  switch (syncType) {
    case SyncType::NONE:
      // typically in GPU to GPU copies we won't commit explicitly
      break;
    case SyncType::COMMIT:
      commit();
      break;
    case SyncType::COMMIT_ADAPTIVE:
      // the adaptive commit only commits if we hit the low watermark memory threshold
      if (getIMPSAllocator()->getLowWatermarkValue() <= 1) {
        commit();
      }
      break;
    case SyncType::COMMIT_AND_WAIT:
      commitAndWait();
      break;
    case SyncType::COMMIT_AND_CONTINUE:
      TORCH_INTERNAL_ASSERT_DEBUG_ONLY(_enableCommitAndContinue,
                                       "CommitAndContinue is called but it is disabled globally!");
      commitAndContinue();
      break;
  }
}

void MPSStream::commit() {
  _kernelsSinceCommit = 0;
  if (_enableCommitAndContinue) {
    [commandBuffer() commitAndContinue];
  } else {
    flush();
  }
}

void MPSStream::commitAndWait() {
  _kernelsSinceCommit = 0;
  if (_prevCommandBuffer) {
    // the previous command buffer (if exists) has already been committed,
    // so we just wait until it's completed and then dispose it.
    [_prevCommandBuffer waitUntilCompleted];
    CommandBufferError error;
    if (commandBufferFailed(_prevCommandBuffer, error.is_oom, error.code, error.message)) {
      recordCommandBufferError(std::move(error));
    }
    [_prevCommandBuffer release];
    _prevCommandBuffer = nil;
    checkLastError();
  }

  if (_commandBuffer) {
    [_commandBuffer commit];
    [_commandBuffer waitUntilCompleted];
    // check the status directly, as the completed handlers may not have run yet
    CommandBufferError error;
    if (commandBufferFailed(_commandBuffer, error.is_oom, error.code, error.message)) {
      recordCommandBufferError(std::move(error));
    }
    [_commandBuffer release];
    _commandBuffer = nil;
    checkLastError();
  }
  _hasWorkSinceQuerySignal = false;
}

void MPSStream::commitAndContinue() {
  assert(_commandBuffer);
  _kernelsSinceCommit = 0;
  [_commandBuffer commitAndContinue];
}

void MPSStream::endKernelCoalescing() {
  if (_commandEncoder) {
    [_commandEncoder endEncoding];
    [_commandEncoder release];
    _commandEncoder = nil;
  }
}

void MPSStream::flush() {
  if (_commandBuffer) {
    addErrorHandler();
    [_commandBuffer commit];
    if (!_enableCommitAndContinue) {
      // Keep only the latest buffer for the next synchronization.
      [_prevCommandBuffer release];
      _prevCommandBuffer = _commandBuffer;
    } else {
      [_commandBuffer release];
    }
    _commandBuffer = nil;
  }
}

void MPSStream::addErrorHandler() {
  // Metal reports execution errors (e.g. when the resources referenced by a command buffer
  // exceed the working set limit) only once the command buffer completes, and it skips
  // the whole command buffer, leaving its outputs unwritten. Record the first such error
  // so that checkLastError() raises it at the next synchronization point, rather than
  // silently returning garbage, similar to how CUDA reports asynchronous errors.
  ++_commandBuffersInFlight;
  [commandBuffer() addCompletedHandler:^(id<MTLCommandBuffer> cb) {
    --_commandBuffersInFlight;
    CommandBufferError error;
    if (commandBufferFailed(cb, error.is_oom, error.code, error.message)) {
      recordCommandBufferError(std::move(error));
    }
  }];
}

void MPSStream::recordCommandBufferError(CommandBufferError error) {
  std::lock_guard<std::mutex> lock(_commandBufferErrorMutex);
  // keep the first error, as the subsequent ones are likely caused by it
  if (!_commandBufferError) {
    _commandBufferError = std::move(error);
  }
}

void MPSStream::addCompletedHandler(MTLCommandBufferHandler block) {
  dispatch_sync(_serialQueue, ^() {
    @autoreleasepool {
      [commandBuffer() addCompletedHandler:block];
    }
  });
}

bool MPSStream::query() {
  // Metal has no built-in way to check if there is any unfinished enqueued
  // work. The strategy here is to enqueue an event, called a "query event". If
  // the query event ever finishes before any other work has been enqueued, then
  // we know that all enqueued work has finished.

  __block bool done;
  dispatch_sync_with_rethrow(_serialQueue, ^() {
    @autoreleasepool {
      if (encodeQuerySignalIfNeeded()) {
        // Commit now because `query` must be able to be called in a loop that
        // eventually finishes.
        synchronize(SyncType::COMMIT);
      }
      // If all the enqueued query events have signaled then all the work
      // enqueued before the event has finished.
      done = _queryEvent.signaledValue >= _querySignalCounter;
    }
  });
  return done;
}

bool MPSStream::encodeTimingMarker() {
  dispatch_assert_queue(_serialQueue);
  if (!_timingEvent || !_timingScratchBuffer) {
    return false;
  }

  // On macOS 27, a signal-only command buffer can report a later GPUEndTime
  // than the next compute buffer. Use a blit as the timing marker and bracket
  // it with barriers so independent work on the same queue cannot overlap it.
  id<MTLCommandBuffer> cb = commandBuffer();
  auto barrier = [&] {
    [cb encodeSignalEvent:_timingEvent value:++_timingSignalCounter];
    [cb encodeWaitForEvent:_timingEvent value:_timingSignalCounter];
  };
  barrier();
  id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
  if (!blit) {
    return false;
  }
  [blit fillBuffer:_timingScratchBuffer range:NSMakeRange(0, 4) value:0];
  [blit endEncoding];
  barrier();
  markWorkEncoded();
  return true;
}

bool MPSStream::encodeQuerySignalIfNeeded() {
  // `_hasWorkSinceQuerySignal` is set wherever work is encoded (see
  // `markWorkEncoded`). So if it is false, no new work has been enqueued.
  if (!_hasWorkSinceQuerySignal) {
    return false;
  }
  endKernelCoalescing();
  [commandBuffer() encodeSignalEvent:_queryEvent value:++_querySignalCounter];
  // Reset this flag since the newly encoded event marks the end of all
  // previously encoded work.
  _hasWorkSinceQuerySignal = false;
  return true;
}

void MPSStream::copy(id<MTLBuffer> srcBuffer,
                     id<MTLBuffer> dstBuffer,
                     size_t length,
                     size_t srcOffset,
                     size_t dstOffset,
                     uint64_t profileId,
                     SyncType syncType) {
  dispatch_sync_with_rethrow(_serialQueue, ^() {
    @autoreleasepool {
      endKernelCoalescing();
      id<MTLBlitCommandEncoder> blitEncoder = [commandBuffer() blitCommandEncoder];
      markWorkEncoded();

      // For some reason copyFromBuffer for 4Gb fails without returning an error
      // See https://github.com/pytorch/pytorch/issues/124335
      // Workaround by batching copy commands into 2Gb chunks
      constexpr size_t max_copy_size = 0x80000000; // 2GB
      size_t bytes_copied = 0;
      size_t bytes_remains = length;
      while (bytes_remains > 0) {
        NSUInteger bytes_to_copy = std::min(max_copy_size, bytes_remains);
        [blitEncoder copyFromBuffer:srcBuffer
                       sourceOffset:(NSUInteger)srcOffset + bytes_copied
                           toBuffer:dstBuffer
                  destinationOffset:(NSUInteger)dstOffset + bytes_copied
                               size:bytes_to_copy];
        bytes_copied += bytes_to_copy;
        bytes_remains -= bytes_to_copy;
      }
      [blitEncoder endEncoding];

      // profilerId has a value only if copy profiling is enabled
      if (profileId) {
        getMPSProfiler().endProfileCopy(profileId, syncType, this);
      } else {
        synchronize(syncType);
      }
    }
  });
}

void MPSStream::copy_and_sync(id<MTLBuffer> srcBuffer,
                              id<MTLBuffer> dstBuffer,
                              size_t length,
                              size_t srcOffset,
                              size_t dstOffset,
                              bool non_blocking,
                              uint64_t profileId) {
  copy(srcBuffer,
       dstBuffer,
       length,
       srcOffset,
       dstOffset,
       profileId,
       !non_blocking ? SyncType::COMMIT_AND_WAIT : SyncType::COMMIT);
}

void MPSStream::executeMPSGraph(MPSGraph* mpsGraph, NSDictionary* feeds, NSDictionary* results, SyncType syncType) {
  auto& profiler = getMPSProfiler();
  const bool isGraphProfilingEnabled = profiler.isOperationProfilingEnabled();

  dispatch_sync_with_rethrow(_serialQueue, ^() {
    endKernelCoalescing();
    if (isGraphProfilingEnabled) {
      // this function call is only relevant for interval-based Signposts
      // which exclude schedule time (only includes GPU run time)
      profiler.beginProfileGPUInterval(mpsGraph, this);
    }
    // note: CommitAndContinue feature is enabled/disabled via "_executionDescriptor"
    [mpsGraph encodeToCommandBuffer:commandBuffer()
                              feeds:feeds
                   targetOperations:nil
                  resultsDictionary:results
                executionDescriptor:_executionDescriptor];
    markWorkEncoded();

    SyncType _syncType = syncType;
    // if commitAndContinue is disabled, we need to always commit manually after encoding
    if (!_enableCommitAndContinue && syncType != SyncType::COMMIT_AND_WAIT) {
      _syncType = SyncType::COMMIT;
    }

    // check if graph execution profiling is enabled
    if (isGraphProfilingEnabled) {
      // with profiler enabled, we commit after adding the completedHandler in MPSProfiler
      profiler.endProfileKernel(mpsGraph, this, _syncType);
    } else {
      synchronize(_syncType);
    }
  });
}

id<MTLBuffer> MPSStream::getErrorBuffer() {
  return _errorBuffer;
}

void MPSStream::checkLastError() {
  std::optional<CommandBufferError> cb_error;
  {
    std::lock_guard<std::mutex> lock(_commandBufferErrorMutex);
    std::swap(cb_error, _commandBufferError);
  }
  if (cb_error) {
    const auto msg = "MPS command buffer execution failed: " + cb_error->message +
        ". This error may have been asynchronously reported, so the stack trace below might be incorrect.";
    TORCH_CHECK_WITH(OutOfMemoryError, !cb_error->is_oom, msg);
    throw c10::AcceleratorError({__func__, __FILE__, static_cast<uint32_t>(__LINE__)}, cb_error->code, msg);
  }
  auto msgs = reinterpret_cast<c10::metal::ErrorMessages*>([_errorBuffer contents]);
  if (!msgs) {
    return;
  }
  const auto& msg = msgs->msg[0];
  unsigned int count = 0;
  std::swap(count, msgs->count);
  if (!count) {
    return;
  }
  throw c10::AcceleratorError({msg.func, msg.file, msg.line}, 1, msg.message);
}

//-----------------------------------------------------------------
//  MPSStreamImpl
//-----------------------------------------------------------------

MPSStream* MPSStreamImpl::_stream = nullptr;

MPSStream* MPSStreamImpl::getInstance() {
  if (_stream == nullptr) {
    _stream = new MPSStream(Stream(Stream::UNSAFE, c10::Device(DeviceType::MPS, 0), 0));
  }
  return _stream;
}

MPSStreamImpl::MPSStreamImpl() {}

namespace {
thread_local MPSStream* current_stream = nullptr;
} // namespace

MPSStream* getCurrentMPSStream() {
  return current_stream ? current_stream : getDefaultMPSStream();
}

void setCurrentMPSStream(MPSStream* stream) {
  current_stream = stream;
}

MPSStream* getDefaultMPSStream() {
  return MPSStreamImpl::getInstance();
}

//-----------------------------------------------------------------
//  MPS stream pool
//-----------------------------------------------------------------

namespace {
constexpr int kMPSStreamsPerPool = 32;

std::array<MPSStream*, kMPSStreamsPerPool> stream_pool{};
c10::once_flag stream_pool_flag;
std::atomic<uint32_t> stream_pool_counter{0};
std::atomic<bool> stream_pool_initialized{false};

void initStreamPool() {
  // Pool ids start at 1; id 0 is reserved for the default stream.
  for (const auto i : c10::irange(kMPSStreamsPerPool)) {
    stream_pool[i] = new MPSStream(Stream(Stream::UNSAFE, c10::Device(DeviceType::MPS, 0), i + 1));
  }
  stream_pool_initialized.store(true, std::memory_order_release);
}
} // namespace

MPSStream* getStreamFromPool() {
  c10::call_once(stream_pool_flag, initStreamPool);
  return stream_pool[stream_pool_counter++ % kMPSStreamsPerPool];
}

MPSStream* getStreamByID(int64_t stream_id) {
  if (stream_id == 0) {
    return at::mps::getDefaultMPSStream();
  }
  TORCH_CHECK(stream_id >= 1 && stream_id <= kMPSStreamsPerPool, "stream_id=", stream_id, " not found");
  c10::call_once(stream_pool_flag, initStreamPool);
  return stream_pool[stream_id - 1];
}

void synchronizeAllMPSStreams(SyncType syncType) {
  auto sync = [syncType](MPSStream* stream) {
    dispatch_sync_with_rethrow(stream->queue(), ^() {
      stream->synchronize(syncType);
    });
  };
  sync(getDefaultMPSStream());
  // don't eagerly create the pool just to synchronize it
  if (stream_pool_initialized.load(std::memory_order_acquire)) {
    for (auto* stream : stream_pool) {
      sync(stream);
    }
  }
}

// Helper methods
void dispatch_sync_with_rethrow(dispatch_queue_t queue, void (^block)()) {
  __block std::optional<std::exception_ptr> block_exception;
  dispatch_sync(queue, ^() {
    try {
      block();
      if (auto stream = getCurrentMPSStream(); stream->queue() == queue) {
        stream->commitIfNeeded();
      }
    } catch (...) {
      block_exception = std::current_exception();
    }
  });
  if (block_exception) {
    std::rethrow_exception(*block_exception);
  }
}

} // namespace at::mps
