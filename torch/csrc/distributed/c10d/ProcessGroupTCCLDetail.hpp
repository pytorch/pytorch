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

  TCCLEngine(
      int rank,
      int size,
      std::vector<std::unique_ptr<TCCLConnection>>& connections,
      std::vector<TCCLSharedBuffer>& send_buffers,
      std::vector<TCCLSharedBuffer>& recv_buffers,
      std::vector<TCCLSharedBuffer>& pipe_send_buffers,
      std::vector<TCCLSharedBuffer>& pipe_recv_buffers,
      const std::chrono::milliseconds& timeout,
      bool ring_topology = false)
      : rank_(rank),
        size_(size),
        connections_(connections),
        pipe_send_buffers_(pipe_send_buffers),
        pipe_recv_buffers_(pipe_recv_buffers),
        ring_topology_(ring_topology) {}

  // True when this PG was brought up as a ring (sparse connections). Dispatch
  // reads it to force the ring path for every collective (see tcclUseRing).
  bool ringTopology() const {
    return ring_topology_;
  }

  // Point-to-point streams, advanced together: every (peer, direction) is an
  // ordered list of segments, cut into kChunkSize chunks with up to
  // kPipelineDepth in flight on double-buffered staging, so the copy of one
  // chunk overlaps the wire of the next. Segments can be added while it runs;
  // the i-th segment of a stream pairs with the peer's i-th segment in the
  // other direction. Zero-byte segments complete without traffic.
  class P2pStreams {
   public:
    explicit P2pStreams(TCCLEngine& engine)
        : e_(engine),
          send_(static_cast<std::size_t>(engine.size_)),
          recv_(static_cast<std::size_t>(engine.size_)) {}
    void addSend(int peer, const char* ptr, std::size_t bytes, std::size_t tag);
    void addRecv(int peer, char* ptr, std::size_t bytes, std::size_t tag);
    // Posts what it can, polls every busy peer once, and appends the tags of
    // the segments that completed to `done`. Returns whether a chunk
    // completed. Throws DistBackendError on a failed work completion.
    bool poll(std::vector<std::size_t>& done, const char* what);
    // True once every segment added so far has completed.
    bool empty() const;

   private:
    struct Seg {
      const char* src; // send
      char* dst; // recv
      std::size_t bytes;
      std::size_t tag;
    };
    struct Chunk {
      std::size_t seg; // absolute segment index
      std::size_t off;
      std::size_t len;
      int slot;
    };
    struct Stream {
      std::deque<Seg> segs; // segs[i] has absolute index base + i
      std::size_t base = 0;
      std::size_t next = 0; // absolute index of the segment being posted
      std::size_t next_off = 0; // bytes of it posted
      std::size_t front_done = 0; // bytes of segs.front() completed
      std::deque<Chunk> inflight;
      std::size_t chunks = 0; // chunks posted; chunk k uses slot k % depth
    };
    void post(int peer, bool isSend);
    static void retire(Stream& s, std::vector<std::size_t>& done);

    TCCLEngine& e_;
    std::vector<Stream> send_;
    std::vector<Stream> recv_;
  };

 private:
  int rank_;
  int size_;
  std::vector<std::unique_ptr<TCCLConnection>>& connections_;
  // Depth-indexed staging pools for the pipelined bidirectional ring, flat
  // [peer * kPipelineDepth + slot]. Separate from send_buffers_/recv_buffers_
  // (which stay one-per-peer for the PIPELINE=1 mesh/p2p/broadcast paths).
  std::vector<TCCLSharedBuffer>& pipe_send_buffers_;
  std::vector<TCCLSharedBuffer>& pipe_recv_buffers_;
  // True => mesh_exchange must never be reached
  const bool ring_topology_{false};
};

} // namespace c10d

// Template implementations. Separated for readability; included at the end
// of this header so consumers get the full definitions without a separate
// include.
#include <torch/csrc/distributed/c10d/ProcessGroupTCCLDetail.ipp>

#endif // USE_C10D_TCCL
