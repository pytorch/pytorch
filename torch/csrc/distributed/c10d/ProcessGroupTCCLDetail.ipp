#pragma once

// Template implementations for ProcessGroupTCCLDetail.hpp.

#ifdef USE_C10D_TCCL

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include <c10/util/Exception.h>
#include <fmt/format.h>

#include <torch/csrc/distributed/c10d/TCCLUtils.hpp>
#include <torch/csrc/distributed/c10d/exception.h>

// For ibv_wc, IBV_WC_SUCCESS
#include <infiniband/verbs.h>

namespace c10d {

// Work-request id encoding for completion-event demultiplexing.
//   bit 63          : 1 = send, 0 = recv
//   bits 40..33     : pipeline slot (0..kPipelineDepth-1)
//   bits 62..41, 32 : reserved
//   bits 31..0      : peer rank
//
// PIPELINE=1 callers omit the slot (defaults 0), so (direction, peer) still
// fully identifies their single in-flight chunk. The pipelined bidirectional
// ring keeps up to kPipelineDepth pieces in flight per (peer, direction) and
// uses the slot field to tell which staging buffer a completion refers to.
namespace tccl_wr {

constexpr uint64_t kSendBit = 1ULL << 63;
constexpr uint64_t kSlotShift = 33;
constexpr uint64_t kSlotMask = 0xFFULL;

inline uint64_t makeSend(int peer, int slot = 0) {
  return kSendBit | (static_cast<uint64_t>(slot) << kSlotShift) |
      static_cast<uint64_t>(peer);
}

inline uint64_t makeRecv(int peer, int slot = 0) {
  return (static_cast<uint64_t>(slot) << kSlotShift) |
      static_cast<uint64_t>(peer);
}

inline bool isSend(uint64_t wr_id) {
  return (wr_id & kSendBit) != 0;
}

inline int peer(uint64_t wr_id) {
  return static_cast<int>(wr_id & 0xFFFFFFFFULL);
}

inline int slot(uint64_t wr_id) {
  return static_cast<int>((wr_id >> kSlotShift) & kSlotMask);
}

} // namespace tccl_wr

inline void checkCompletion(const ibv_wc& wc, const char* what, int peer) {
  TORCH_CHECK_WITH(
      DistBackendError,
      wc.status == IBV_WC_SUCCESS,
      fmt::format(
          "{}: WC failed status={} (peer={}, wr_id={})",
          what,
          static_cast<int>(wc.status),
          peer,
          wc.wr_id));
}

[[noreturn]] inline void throwTimeout(
    const char* what,
    std::chrono::milliseconds timeout,
    const std::string& detail) {
  TORCH_CHECK_WITH(
      DistBackendError,
      false,
      fmt::format(
          "{}: timed out after {} ms{}. The poll bound is the process-group "
          "timeout; a persistent stall indicates a dropped UC packet (no "
          "hardware retransmission).",
          what,
          timeout.count(),
          detail));
}

// point-to-point send / recv
inline void TCCLEngine::P2pStreams::addSend(
    int peer, const char* ptr, std::size_t bytes, std::size_t tag) {
  send_[peer].segs.push_back({ptr, nullptr, bytes, tag});
}

inline void TCCLEngine::P2pStreams::addRecv(
    int peer, char* ptr, std::size_t bytes, std::size_t tag) {
  recv_[peer].segs.push_back({nullptr, ptr, bytes, tag});
}

inline void TCCLEngine::P2pStreams::post(int peer, bool isSend) {
  constexpr int D = kPipelineDepth;
  Stream& s = isSend ? send_[peer] : recv_[peer];
  while (s.inflight.size() < static_cast<std::size_t>(D) &&
         s.next - s.base < s.segs.size()) {
    const Seg& g = s.segs[s.next - s.base];
    if (s.next_off == g.bytes) {
      ++s.next;
      s.next_off = 0;
      continue;
    }
    const std::size_t L = std::min(kChunkSize, g.bytes - s.next_off);
    const int slot = static_cast<int>(s.chunks % D);
    const std::size_t idx = static_cast<std::size_t>(peer) * D + slot;
    if (isSend) {
      std::memcpy(e_.pipe_send_buffers_[idx].data(), g.src + s.next_off, L);
      e_.connections_[peer]->postSend(
          e_.pipe_send_buffers_[idx], L, tccl_wr::makeSend(peer, slot));
    } else {
      e_.connections_[peer]->postRecv(
          e_.pipe_recv_buffers_[idx], L, tccl_wr::makeRecv(peer, slot));
    }
    s.inflight.push_back({s.next, s.next_off, L, slot});
    s.next_off += L;
    ++s.chunks;
  }
}

inline void TCCLEngine::P2pStreams::retire(
    Stream& s, std::vector<std::size_t>& done) {
  while (!s.segs.empty() && s.front_done == s.segs.front().bytes) {
    done.push_back(s.segs.front().tag);
    s.segs.pop_front();
    ++s.base;
    s.front_done = 0;
  }
  // A retired zero-byte segment may not have been reached by post() yet.
  if (s.next < s.base) {
    s.next = s.base;
    s.next_off = 0;
  }
}

inline bool TCCLEngine::P2pStreams::poll(
    std::vector<std::size_t>& done, const char* what) {
  constexpr int D = kPipelineDepth;
  ibv_wc wcs[2 * D + 2];
  bool progress = false;
  for (int p = 0; p < e_.size_; ++p) {
    if (p == e_.rank_) continue;
    // UC discipline: recv posted before the matching send.
    post(p, /*isSend=*/false);
    post(p, /*isSend=*/true);
    retire(recv_[p], done);
    retire(send_[p], done);
    if (send_[p].inflight.empty() && recv_[p].inflight.empty()) continue;
    const int n = e_.connections_[p]->pollCq(2 * D + 2, wcs);
    for (int i = 0; i < n; ++i) {
      checkCompletion(wcs[i], what, p);
      const bool isSend = tccl_wr::isSend(wcs[i].wr_id);
      Stream& s = isSend ? send_[p] : recv_[p];
      // A QP completes each direction in post order, and finished segments
      // were retired, so this chunk belongs to the front segment.
      TORCH_CHECK_WITH(
          DistBackendError,
          !s.inflight.empty() &&
              s.inflight.front().slot == tccl_wr::slot(wcs[i].wr_id) &&
              s.inflight.front().seg == s.base,
          what, ": out-of-order completion (peer=", p, ").");
      const Chunk c = s.inflight.front();
      s.inflight.pop_front();
      if (!isSend) {
        std::memcpy(
            s.segs.front().dst + c.off,
            e_.pipe_recv_buffers_[static_cast<std::size_t>(p) * D + c.slot]
                .data(),
            c.len);
      }
      s.front_done += c.len;
      retire(s, done);
      progress = true;
    }
    if (n > 0) {
      post(p, /*isSend=*/false);
      post(p, /*isSend=*/true);
    }
  }
  return progress;
}

inline bool TCCLEngine::P2pStreams::empty() const {
  for (int p = 0; p < e_.size_; ++p) {
    if (!send_[p].segs.empty() || !recv_[p].segs.empty()) {
      return false;
    }
  }
  return true;
}

} // namespace c10d

#endif // USE_C10D_TCCL
