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

// mesh_exchange
//
// The one place the UC-ordering discipline and the WC-status /
// duplicate-completion / timeout-watchdog checks live. Recvs are posted in
// chunk order; a send that arrives before its recv is posted stalls the sender
// (Apple TN3205 sec. 12.3), which the 2-rank path relies on: it posts a chunk's
// recv only after its own send of that chunk. The mesh collectives are thin
// adapters over this; contract in the header.
template <bool Pipeline, typename SendSrc, typename WantRecv, typename OnRecv>
void TCCLEngine::mesh_exchange(
    std::size_t total_bytes,
    SendSrc send_src,
    WantRecv want_recv,
    OnRecv on_recv) {
  // Ring topology has null connection slots for all non-neighbor peers;
  // mesh_exchange indexes every peer, so reaching it here would null-deref.
  // Dispatch must force the ring path in ring mode - fail loud if it didn't.
  TORCH_CHECK(
      !ring_topology_,
      "TCCL: mesh_exchange invoked under ring topology - a collective's "
      "dispatch failed to select its ring variant (internal error).");
  if (size_ <= 1) {
    return;
  }

  // 2-node fast path: depth-kPipelineDepth pipeline over the single peer, so the
  // per-piece memcpy/reduce overlaps the wire (the PIPELINE=1 general path below
  // ran them serially - worst at N=2 where mesh is the only option and the reduce
  // sat on the critical path). Restricted to size_==2: with one peer there is no
  // round-robin, so a recv buffer briefly held by the reduce cannot starve other
  // peers' recvs. At size_>=3 that starvation deadlocks under UC drop semantics,
  // so the general path keeps its synchronized one-chunk-per-round discipline.
  if (size_ == 2) {
    const int peer = 1 - rank_;
    const bool do_send = (send_src(peer, 0) != nullptr);
    const bool do_recv = want_recv(peer);
    constexpr int D = kPipelineDepth;
    std::vector<ibv_wc> wcs(2 * D + 2);
    std::size_t send_off = 0, recv_off = 0, send_done = 0, recv_done = 0;
    int send_if = 0, recv_if = 0;
    std::size_t slen[D] = {0}, roff[D] = {0}, rlen[D] = {0};
    // In-place all_reduce sends from the buffer on_recv reduces into, so a
    // chunk's receive is posted only after fill_send has copied it out.
    auto fill_send = [&]() {
      if (!do_send) return;
      for (int s = 0; s < D; ++s) {
        const std::size_t idx = static_cast<std::size_t>(peer) * D + s;
        if (slen[s] == 0 && send_off < total_bytes) {
          const std::size_t L = std::min(kChunkSize, total_bytes - send_off);
          const void* src = send_src(peer, send_off);
          std::memcpy(pipe_send_buffers_[idx].data(), src, L);
          slen[s] = L;
          connections_[peer]->postSend(
              pipe_send_buffers_[idx], L, tccl_wr::makeSend(peer, s));
          send_off += L;
          ++send_if;
        }
      }
    };
    auto fill_recv = [&]() {
      if (!do_recv) return;
      for (int s = 0; s < D; ++s) {
        const std::size_t idx = static_cast<std::size_t>(peer) * D + s;
        if (rlen[s] == 0 && recv_off < total_bytes &&
            (!do_send || recv_off < send_off)) {
          const std::size_t L = std::min(kChunkSize, total_bytes - recv_off);
          roff[s] = recv_off;
          rlen[s] = L;
          connections_[peer]->postRecv(
              pipe_recv_buffers_[idx], L, tccl_wr::makeRecv(peer, s));
          recv_off += L;
          ++recv_if;
        }
      }
    };
    fill_send();
    fill_recv();
    auto deadline = std::chrono::steady_clock::now() + timeout_;
    while ((do_send && send_done < total_bytes) ||
           (do_recv && recv_done < total_bytes)) {
      int n = connections_[peer]->pollCq(
          static_cast<int>(wcs.size()), wcs.data());
      if (n == 0) {
        if (std::chrono::steady_clock::now() > deadline) {
          throwTimeout(
              "TCCL mesh(2-node)",
              timeout_,
              fmt::format(
                  " (send {}/{}, recv {}/{}, peer {})",
                  send_done,
                  do_send ? total_bytes : 0,
                  recv_done,
                  do_recv ? total_bytes : 0,
                  peer));
        }
        continue;
      }
      for (int i = 0; i < n; ++i) {
        checkCompletion(wcs[i], "TCCL mesh(2-node)", peer);
        const int s = tccl_wr::slot(wcs[i].wr_id);
        const std::size_t idx = static_cast<std::size_t>(peer) * D + s;
        if (tccl_wr::isSend(wcs[i].wr_id)) {
          send_done += slen[s];
          slen[s] = 0;
          --send_if;
          fill_send();
          // A completed send may unblock receives fill_recv held back.
          fill_recv();
        } else {
          on_recv(peer, pipe_recv_buffers_[idx].data(), roff[s], rlen[s]);
          recv_done += rlen[s];
          rlen[s] = 0;
          --recv_if;
          fill_recv();
        }
      }
      deadline = std::chrono::steady_clock::now() + timeout_;
    }
    return;
  }

  // Pipelined multi-peer path (Pipeline=true, size_>=3): depth-kPipelineDepth per
  // peer over the full mesh, so all N-1 links stay busy and the per-piece copy
  // overlaps the wire. Only enabled for copy-based collectives (all_gather): the
  // on_recv is a fast memcpy that frees the recv buffer promptly, so a peer cannot
  // starve while another is serviced. A slow on_recv (reduce) would deadlock here,
  // which is why reduce collectives use the depth-1 path below.
  if (Pipeline && size_ > 2) {
    constexpr int D = kPipelineDepth;
    std::vector<ibv_wc> wcs(2 * D + 2);
    std::vector<char> sends_to(size_, 0), recvs_from(size_, 0);
    for (int p = 0; p < size_; ++p) {
      if (p == rank_) continue;
      sends_to[p] = (send_src(p, 0) != nullptr) ? 1 : 0;
      recvs_from[p] = want_recv(p) ? 1 : 0;
    }
    std::vector<std::size_t> send_off(size_, 0), recv_off(size_, 0);
    std::vector<std::size_t> send_done(size_, 0), recv_done(size_, 0);
    std::vector<int> send_if(size_, 0), recv_if(size_, 0);
    const std::size_t NS = static_cast<std::size_t>(size_) * D;
    std::vector<std::size_t> slen(NS, 0), roff(NS, 0), rlen(NS, 0);
    auto fill_recv = [&](int p) {
      if (!recvs_from[p]) return;
      for (int s = 0; s < D; ++s) {
        const std::size_t idx = static_cast<std::size_t>(p) * D + s;
        if (rlen[idx] == 0 && recv_off[p] < total_bytes) {
          const std::size_t L = std::min(kChunkSize, total_bytes - recv_off[p]);
          roff[idx] = recv_off[p];
          rlen[idx] = L;
          connections_[p]->postRecv(
              pipe_recv_buffers_[idx], L, tccl_wr::makeRecv(p, s));
          recv_off[p] += L;
          ++recv_if[p];
        }
      }
    };
    auto fill_send = [&](int p) {
      if (!sends_to[p]) return;
      for (int s = 0; s < D; ++s) {
        const std::size_t idx = static_cast<std::size_t>(p) * D + s;
        if (slen[idx] == 0 && send_off[p] < total_bytes) {
          const std::size_t L = std::min(kChunkSize, total_bytes - send_off[p]);
          const void* src = send_src(p, send_off[p]);
          std::memcpy(pipe_send_buffers_[idx].data(), src, L);
          slen[idx] = L;
          connections_[p]->postSend(
              pipe_send_buffers_[idx], L, tccl_wr::makeSend(p, s));
          send_off[p] += L;
          ++send_if[p];
        }
      }
    };
    for (int p = 0; p < size_; ++p)
      if (p != rank_) fill_recv(p);
    for (int p = 0; p < size_; ++p)
      if (p != rank_) fill_send(p);
    auto all_done = [&]() {
      for (int p = 0; p < size_; ++p) {
        if (p == rank_) continue;
        if (recvs_from[p] && recv_done[p] < total_bytes) return false;
        if (sends_to[p] && send_done[p] < total_bytes) return false;
      }
      return true;
    };
    auto deadline = std::chrono::steady_clock::now() + timeout_;
    while (!all_done()) {
      bool made_progress = false;
      for (int p = 0; p < size_; ++p) {
        if (p == rank_) continue;
        if (send_if[p] == 0 && recv_if[p] == 0) continue;
        int n = connections_[p]->pollCq(static_cast<int>(wcs.size()), wcs.data());
        if (n == 0) continue;
        made_progress = true;
        for (int i = 0; i < n; ++i) {
          const ibv_wc& wc = wcs[i];
          checkCompletion(wc, "TCCL mesh(pipe)", p);
          const int s = tccl_wr::slot(wc.wr_id);
          const std::size_t idx = static_cast<std::size_t>(p) * D + s;
          if (tccl_wr::isSend(wc.wr_id)) {
            send_done[p] += slen[idx];
            slen[idx] = 0;
            --send_if[p];
            fill_send(p);
          } else {
            on_recv(p, pipe_recv_buffers_[idx].data(), roff[idx], rlen[idx]);
            recv_done[p] += rlen[idx];
            rlen[idx] = 0;
            --recv_if[p];
            fill_recv(p);
          }
        }
      }
      if (made_progress) {
        deadline = std::chrono::steady_clock::now() + timeout_;
      } else if (std::chrono::steady_clock::now() > deadline) {
        std::string outstanding;
        for (int p = 0; p < size_; ++p) {
          if (p == rank_) continue;
          if (sends_to[p] && send_done[p] < total_bytes)
            outstanding += " send->" + std::to_string(p);
          if (recvs_from[p] && recv_done[p] < total_bytes)
            outstanding += " recv<-" + std::to_string(p);
        }
        throwTimeout(
            "TCCL mesh(pipe)",
            timeout_,
            fmt::format(
                " (total_bytes={}). outstanding:{}", total_bytes, outstanding));
      }
    }
    return;
  }

  // Pre-allocated scratch for completion events; a few peers' worth per poll.
  std::vector<ibv_wc> wcs(8);

  std::size_t offset = 0;
  while (offset < total_bytes) {
    const std::size_t chunk_bytes =
        std::min(kChunkSize, total_bytes - offset);

    // Per-peer participation for this chunk.
    std::vector<char> want_send(size_, 0);
    std::vector<char> will_recv(size_, 0);
    int expected_completions = 0;

    // Step 1: pre-post recvs FIRST. UC requires the recv posted before the
    // matching send arrives (Apple TN3205 sec. 12.3 credit-based flow control);
    // post every recv before any send.
    for (int peer = 0; peer < size_; ++peer) {
      if (peer == rank_) continue;
      if (want_recv(peer)) {
        connections_[peer]->postRecv(
            recv_buffers_[peer], chunk_bytes, tccl_wr::makeRecv(peer));
        will_recv[peer] = 1;
        ++expected_completions;
      }
    }

    // Step 2: for every peer with a non-null source, copy this chunk into the
    // peer's send buffer and post a send. send_src is per-peer so
    // reduce_scatter can hand each peer a different slab of `in`; a null
    // source means "no send to this peer" (broadcast on a non-root rank).
    for (int peer = 0; peer < size_; ++peer) {
      if (peer == rank_) continue;
      const void* src = send_src(peer, offset);
      if (src == nullptr) continue;
      std::memcpy(send_buffers_[peer].data(), src, chunk_bytes);
      connections_[peer]->postSend(
          send_buffers_[peer], chunk_bytes, tccl_wr::makeSend(peer));
      want_send[peer] = 1;
      ++expected_completions;
    }

    // Step 3: busy-poll each participating peer's CQ until every posted WR
    // completes. on_recv fires once per recv completion (the recv buffer is
    // safe to read at that point).
    std::vector<char> send_done(size_, 0);
    std::vector<char> recv_done(size_, 0);
    int completions_seen = 0;

    auto deadline =
        std::chrono::steady_clock::now() + timeout_;

    while (completions_seen < expected_completions) {
      bool made_progress = false;
      for (int peer = 0; peer < size_; ++peer) {
        if (peer == rank_) continue;
        const bool send_pending = want_send[peer] && !send_done[peer];
        const bool recv_pending = will_recv[peer] && !recv_done[peer];
        if (!send_pending && !recv_pending) continue;

        int n = connections_[peer]->pollCq(
            static_cast<int>(wcs.size()), wcs.data());
        if (n == 0) continue;
        made_progress = true;

        for (int i = 0; i < n; ++i) {
          const ibv_wc& wc = wcs[i];
          checkCompletion(wc, "TCCL mesh", peer);

          const int wc_peer = tccl_wr::peer(wc.wr_id);
          TORCH_INTERNAL_ASSERT(
              wc_peer == peer,
              "TCCL mesh: completion peer mismatch ",
              wc_peer,
              " vs ",
              peer);

          if (tccl_wr::isSend(wc.wr_id)) {
            TORCH_CHECK_WITH(
                DistBackendError,
                want_send[peer] && !send_done[peer],
                "TCCL mesh: unexpected or duplicate send completion for peer ",
                peer);
            send_done[peer] = 1;
          } else {
            TORCH_CHECK_WITH(
                DistBackendError,
                will_recv[peer] && !recv_done[peer],
                "TCCL mesh: unexpected or duplicate recv completion for peer ",
                peer);
            recv_done[peer] = 1;
            // Recv complete - the peer's chunk is in recv_buffers_[peer].
            on_recv(peer, recv_buffers_[peer].data(), offset, chunk_bytes);
          }
          ++completions_seen;
        }
      }

      if (!made_progress &&
          std::chrono::steady_clock::now() > deadline) {
        std::string outstanding;
        for (int p = 0; p < size_; ++p) {
          if (p == rank_) continue;
          if (want_send[p] && !send_done[p])
            outstanding += " send->" + std::to_string(p);
          if (will_recv[p] && !recv_done[p])
            outstanding += " recv<-" + std::to_string(p);
        }
        throwTimeout(
            "TCCL mesh",
            timeout_,
            fmt::format(
                " waiting for completions at offset {} (total_bytes={}, "
                "chunk_bytes={}). Saw {}/{} completions; outstanding WRs:{}. "
                "Timeout set by init_process_group(timeout=) / set_timeout",
                offset,
                total_bytes,
                chunk_bytes,
                completions_seen,
                expected_completions,
                outstanding));
      }
    }

    offset += chunk_bytes;
  }
}

// all_reduce
template <typename T, typename ReduceOp>
void TCCLEngine::all_reduce(
    T* data,
    std::size_t count,
    ReduceOp reduce_op) {
  if (count == 0) {
    return;
  }
  TORCH_CHECK_WITH(
      DistBackendError,
      data != nullptr,
      "TCCL mesh: all_reduce called with null data pointer.");
  if (size_ <= 1) {
    return;
  }

  char* base = reinterpret_cast<char*>(data);
  mesh_exchange(
      count * sizeof(T),
      // Send every peer this rank's chunk at `offset`.
      [&](int /*peer*/, std::size_t offset) -> const void* {
        return base + offset;
      },
      // Receive from every peer.
      [](int /*peer*/) { return true; },
      // Reduce the peer's chunk into our output in place.
      [&](int /*peer*/,
          const void* recv_ptr,
          std::size_t offset,
          std::size_t chunk_bytes) {
        reduce_op(
            static_cast<const T*>(recv_ptr),
            reinterpret_cast<T*>(base + offset),
            chunk_bytes / sizeof(T));
      });
}

// broadcast
inline void TCCLEngine::broadcast(
    void* data,
    std::size_t total_bytes,
    int root) {
  if (total_bytes == 0) {
    return;
  }
  TORCH_CHECK_WITH(
      DistBackendError,
      data != nullptr,
      "TCCL mesh: broadcast called with null data pointer.");
  TORCH_CHECK_WITH(
      DistBackendError,
      root >= 0 && root < size_,
      "TCCL mesh: broadcast root ",
      root,
      " out of range [0, ",
      size_,
      ").");
  if (size_ <= 1) {
    return;
  }

  const bool is_root = (rank_ == root);
  char* base = reinterpret_cast<char*>(data);
  mesh_exchange(
      total_bytes,
      // Root sends its data to every peer; non-root sends nothing.
      [&](int /*peer*/, std::size_t offset) -> const void* {
        return is_root ? (base + offset) : nullptr;
      },
      // Only a non-root rank receives, and only from the root.
      [&](int peer) { return !is_root && peer == root; },
      // Copy the received chunk into our buffer (non-root path only).
      [&](int /*peer*/,
          const void* recv_ptr,
          std::size_t offset,
          std::size_t chunk_bytes) {
        std::memcpy(base + offset, recv_ptr, chunk_bytes);
      });
}

// all_gather
inline void TCCLEngine::all_gather(
    const void* in,
    const std::vector<void*>& out_ptrs,
    std::size_t per_rank_bytes) {
  if (per_rank_bytes == 0) {
    return;
  }
  TORCH_CHECK_WITH(
      DistBackendError,
      in != nullptr,
      "TCCL mesh: all_gather called with null input pointer.");
  TORCH_CHECK_WITH(
      DistBackendError,
      static_cast<int>(out_ptrs.size()) == size_,
      "TCCL mesh: all_gather expects ",
      size_,
      " output pointers, got ",
      out_ptrs.size());

  const char* in_base = reinterpret_cast<const char*>(in);

  // Self-placement: our own shard goes into our slot.
  std::memcpy(out_ptrs[rank_], in_base, per_rank_bytes);
  if (size_ <= 1) {
    return;
  }

  mesh_exchange<true>(
      per_rank_bytes,
      // Send every peer our whole shard at `offset`.
      [&](int /*peer*/, std::size_t offset) -> const void* {
        return in_base + offset;
      },
      // Receive from every peer.
      [](int /*peer*/) { return true; },
      // Place the peer's shard at its destination slot.
      [&](int peer,
          const void* recv_ptr,
          std::size_t offset,
          std::size_t chunk_bytes) {
        std::memcpy(
            reinterpret_cast<char*>(out_ptrs[peer]) + offset,
            recv_ptr,
            chunk_bytes);
      });
}

// gather (rooted): root collects each shard; non-root sends to root.
inline void TCCLEngine::gather(
    const void* in,
    const std::vector<void*>& out_ptrs,
    std::size_t per_rank_bytes,
    int root) {
  if (per_rank_bytes == 0) {
    return;
  }
  TORCH_CHECK_WITH(
      DistBackendError, in != nullptr,
      "TCCL mesh: gather called with null input pointer.");
  TORCH_CHECK_WITH(
      DistBackendError, root >= 0 && root < size_,
      "TCCL mesh: gather root ", root, " out of range [0, ", size_, ").");
  const bool is_root = (rank_ == root);
  const char* in_base = reinterpret_cast<const char*>(in);
  if (is_root) {
    TORCH_CHECK_WITH(
        DistBackendError, static_cast<int>(out_ptrs.size()) == size_,
        "TCCL mesh: gather expects ", size_, " output pointers on the root.");
    // Root's own shard.
    std::memcpy(out_ptrs[rank_], in_base, per_rank_bytes);
  }
  if (size_ <= 1) {
    return;
  }
  mesh_exchange<true>(
      per_rank_bytes,
      // Non-root sends its shard to root.
      [&](int peer, std::size_t offset) -> const void* {
        return (!is_root && peer == root) ? (in_base + offset) : nullptr;
      },
      // Only root receives.
      [&](int /*peer*/) { return is_root; },
      // Place each peer's shard.
      [&](int peer,
          const void* recv_ptr,
          std::size_t offset,
          std::size_t chunk_bytes) {
        std::memcpy(
            reinterpret_cast<char*>(out_ptrs[peer]) + offset,
            recv_ptr,
            chunk_bytes);
      });
}

// scatter (rooted): root sends each slice; non-root receives from root.
inline void TCCLEngine::scatter(
    const std::vector<const void*>& in_ptrs,
    void* out,
    std::size_t per_rank_bytes,
    int root) {
  if (per_rank_bytes == 0) {
    return;
  }
  TORCH_CHECK_WITH(
      DistBackendError, out != nullptr,
      "TCCL mesh: scatter called with null output pointer.");
  TORCH_CHECK_WITH(
      DistBackendError, root >= 0 && root < size_,
      "TCCL mesh: scatter root ", root, " out of range [0, ", size_, ").");
  const bool is_root = (rank_ == root);
  char* out_base = reinterpret_cast<char*>(out);
  if (is_root) {
    TORCH_CHECK_WITH(
        DistBackendError, static_cast<int>(in_ptrs.size()) == size_,
        "TCCL mesh: scatter expects ", size_, " input pointers on the root.");
    // Root's own slice.
    std::memcpy(out_base, in_ptrs[rank_], per_rank_bytes);
  }
  if (size_ <= 1) {
    return;
  }
  mesh_exchange<true>(
      per_rank_bytes,
      // Root sends each peer its slice.
      [&](int peer, std::size_t offset) -> const void* {
        return is_root
            ? (reinterpret_cast<const char*>(in_ptrs[peer]) + offset)
            : nullptr;
      },
      // Only non-root receives, from root.
      [&](int peer) { return !is_root && peer == root; },
      // Store the received slice.
      [&](int /*peer*/,
          const void* recv_ptr,
          std::size_t offset,
          std::size_t chunk_bytes) {
        std::memcpy(out_base + offset, recv_ptr, chunk_bytes);
      });
}

// reduce_scatter
template <typename T, typename ReduceOp>
void TCCLEngine::reduce_scatter(
    const std::vector<const T*>& in_chunks,
    T* out,
    std::size_t count_per_rank,
    ReduceOp reduce_op) {
  if (count_per_rank == 0) {
    return;
  }
  TORCH_CHECK_WITH(
      DistBackendError,
      static_cast<int>(in_chunks.size()) == size_ && out != nullptr,
      "TCCL mesh: reduce_scatter expects size_ input-chunk pointers and a "
      "non-null output.");

  // Seed our output with our own contribution - our chunk destined for rank_.
  // (Out-of-place, so we cannot rely on `out` already holding it the way an
  // in-place ring reduce-scatter would.)
  std::memcpy(
      out, in_chunks[rank_], count_per_rank * sizeof(T));
  if (size_ <= 1) {
    return;
  }

  const std::size_t per_rank_bytes = count_per_rank * sizeof(T);

  mesh_exchange(
      per_rank_bytes,
      // Send peer p the chunk of our input destined for it: in_chunks[p].
      [&](int peer, std::size_t offset) -> const void* {
        return reinterpret_cast<const char*>(in_chunks[peer]) + offset;
      },
      // Receive from every peer.
      [](int /*peer*/) { return true; },
      // Reduce the peer's contribution (their chunk destined for rank_) into
      // our output in place.
      [&](int /*peer*/,
          const void* recv_ptr,
          std::size_t offset,
          std::size_t chunk_bytes) {
        reduce_op(
            static_cast<const T*>(recv_ptr),
            reinterpret_cast<T*>(reinterpret_cast<char*>(out) + offset),
            chunk_bytes / sizeof(T));
      });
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

// all-to-all (mesh / direct)
inline void TCCLEngine::all_to_all(
    const char* send_base,
    char* recv_base,
    const std::vector<std::size_t>& send_off,
    const std::vector<std::size_t>& send_bytes,
    const std::vector<std::size_t>& recv_off,
    const std::vector<std::size_t>& recv_bytes) {
  // Self slot: local copy (no wire).
  if (send_bytes[rank_] > 0) {
    std::memcpy(
        recv_base + recv_off[rank_], send_base + send_off[rank_],
        send_bytes[rank_]);
  }
  if (size_ <= 1) {
    return;
  }

  std::vector<std::vector<SendSeg>> sends(size_);
  std::vector<std::vector<RecvSeg>> recvs(size_);
  for (int p = 0; p < size_; ++p) {
    if (p == rank_) continue;
    sends[p].push_back({send_base + send_off[p], send_bytes[p]});
    recvs[p].push_back({recv_base + recv_off[p], recv_bytes[p]});
  }
  exchange(sends, recvs, "TCCL alltoall(mesh)");
}

inline void TCCLEngine::exchange(
    const std::vector<std::vector<SendSeg>>& sends,
    const std::vector<std::vector<RecvSeg>>& recvs,
    const char* what) {
  P2pStreams streams(*this);
  for (int p = 0; p < size_; ++p) {
    if (p == rank_) continue;
    for (const SendSeg& g : sends[p]) {
      streams.addSend(p, g.ptr, g.bytes, 0);
    }
    for (const RecvSeg& g : recvs[p]) {
      streams.addRecv(p, g.ptr, g.bytes, 0);
    }
  }
  std::vector<std::size_t> done;
  auto deadline = std::chrono::steady_clock::now() + timeout_;
  while (!streams.empty()) {
    if (streams.poll(done, what)) {
      deadline = std::chrono::steady_clock::now() + timeout_;
    } else if (std::chrono::steady_clock::now() > deadline) {
      throwTimeout(what, timeout_, "");
    }
  }
}

} // namespace c10d

#endif // USE_C10D_TCCL
