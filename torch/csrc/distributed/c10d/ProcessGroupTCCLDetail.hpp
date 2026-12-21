#pragma once

#ifdef USE_C10D_TCCL

// TCCL collective-algorithm engine and reduction-op templates

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <deque>
#include <limits>
#include <memory>
#include <vector>

#if defined(__aarch64__) && defined(__APPLE__)
#include <sys/sysctl.h>
#endif

#include <c10/util/BFloat16.h>
#include <c10/util/Half.h>

namespace c10d {

class TCCLConnection;
class TCCLSharedBuffer;
// TCCLEngine

class TCCLEngine {
 public:
  // Per-peer staging buffer size (hence its MR) and max bytes per
  // ibv_post_send. Larger messages split into a chunk loop and reduce
  // incrementally.
  static constexpr size_t kChunkSize = 512 * 1024;

  // Pipeline depth for the bidirectional ring: pieces in flight per stream,
  // with an equal number of double-buffered staging slots. 2 matches JACCL's
  // PIPELINE.
  static constexpr int kPipelineDepth = 2;
};

} // namespace c10d

#endif // USE_C10D_TCCL
