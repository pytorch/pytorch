#pragma once

// Size-aware packing for coalesced all-gather / reduce-scatter.
//
// NCCL runs a coalesced group as one kernel and splits its channels across the
// collectives roughly by size. With very uneven sizes (per-parameter FSDP: a
// few large matrices plus small projections and norms) the small collectives
// share channels and each pays a full ring latency, so off the NVLink domain
// the group is much slower than one collective over the same bytes.
//
// CoalescedPacking evens the sizes out: collectives smaller than half the
// largest (per dtype) are copied into staging buffers of at most the largest
// size, each issued as one collective, and copied back afterwards. The large
// collectives still run directly on the caller's tensors.
//
// All-gather results are bitwise identical; reduce-scatter may reduce the
// packed elements in a different order.

#include <ATen/ATen.h>
#include <c10/util/irange.h>

#include <algorithm>
#include <map>
#include <string>
#include <vector>

namespace c10d {

static std::vector<std::string> TORCH_NCCL_COALESCED_PACKING = {
    "TORCH_NCCL_COALESCED_PACKING"};

class CoalescedPacking {
 public:
  // Rewrites (inputs, outputs) into the list to hand to NCCL. Construct and
  // call unpack() on the stream the collectives are issued on.
  CoalescedPacking(
      bool reduce_scatter,
      const std::vector<at::Tensor>& inputs,
      const std::vector<at::Tensor>& outputs,
      int64_t world_size)
      : reduce_scatter_(reduce_scatter),
        world_size_(world_size),
        outputs_(outputs) {
    // Per-rank shards: all-gather inputs / reduce-scatter outputs.
    const auto& shards = reduce_scatter ? outputs : inputs;
    std::map<at::ScalarType, std::vector<size_t>> by_dtype;
    for (const auto i : c10::irange(shards.size())) {
      by_dtype[shards[i].scalar_type()].push_back(i);
    }
    for (auto& [dtype, idx] : by_dtype) {
      std::stable_sort(idx.begin(), idx.end(), [&](size_t a, size_t b) {
        return shards[a].numel() > shards[b].numel();
      });
      // First-fit-decreasing of the small shards into bins of the largest size.
      const int64_t cap = shards[idx[0]].numel();
      std::vector<std::vector<size_t>> bins;
      std::vector<int64_t> fill;
      for (auto i : idx) {
        const int64_t n = shards[i].numel();
        if (2 * n >= cap) {
          bins.push_back({i});
          fill.push_back(cap);
          continue;
        }
        size_t b = 0;
        while (b < bins.size() && fill[b] + n > cap) {
          ++b;
        }
        if (b == bins.size()) {
          bins.emplace_back();
          fill.push_back(0);
        }
        bins[b].push_back(i);
        fill[b] += n;
      }
      for (const auto& bin : bins) {
        if (bin.size() == 1) {
          nccl_inputs.push_back(inputs[bin[0]]);
          nccl_outputs.push_back(outputs[bin[0]]);
        } else {
          pack(inputs, shards, bin);
        }
      }
    }
  }

  // Copies staged results into the caller's outputs.
  void unpack() {
    for (const auto& s : staged_) {
      std::vector<at::Tensor> dsts;
      for (auto i : s.members) {
        dsts.push_back(
            reduce_scatter_ ? outputs_[i].view(-1)
                            : outputs_[i].view({world_size_, -1}));
      }
      auto src = reduce_scatter_
          ? s.output.narrow(0, 0, s.total)
          : s.output.view({world_size_, -1}).narrow(1, 0, s.total);
      at::split_with_sizes_copy_out(
          dsts, src, s.sizes, reduce_scatter_ ? 0 : 1);
    }
  }

  std::vector<at::Tensor> nccl_inputs;
  std::vector<at::Tensor> nccl_outputs;

 private:
  struct Staged {
    std::vector<size_t> members;
    std::vector<int64_t> sizes; // per-rank numel of each member
    int64_t total = 0;
    at::Tensor output;
  };

  // Stages a bin as one collective. Each rank's chunk is padded to 16 bytes:
  // misaligned per-rank chunks make NCCL all-gather markedly slower.
  void pack(
      const std::vector<at::Tensor>& inputs,
      const std::vector<at::Tensor>& shards,
      const std::vector<size_t>& members) {
    Staged s;
    s.members = members;
    std::vector<at::Tensor> srcs;
    for (auto i : members) {
      s.sizes.push_back(shards[i].numel());
      s.total += shards[i].numel();
      srcs.push_back(inputs[i].view(-1));
    }
    const auto opts = inputs[members[0]].options();
    const int64_t align =
        std::max<int64_t>(1, 16 / inputs[members[0]].element_size());
    const int64_t per_rank = (s.total + align - 1) / align * align;
    at::Tensor input;
    if (reduce_scatter_) {
      // Rank-major: rank r's chunk holds every member's r-th shard.
      input = at::empty({world_size_, per_rank}, opts);
      if (per_rank > s.total) {
        srcs.push_back(at::zeros({world_size_ * (per_rank - s.total)}, opts));
      }
      at::_chunk_cat_out(input, srcs, 0, world_size_);
      s.output = at::empty({per_rank}, opts);
    } else {
      input = at::empty({per_rank}, opts);
      auto dst = input.narrow(0, 0, s.total);
      at::cat_out(dst, srcs, 0);
      s.output = at::empty({world_size_ * per_rank}, opts);
    }
    nccl_inputs.push_back(input.view(-1));
    nccl_outputs.push_back(s.output);
    staged_.push_back(std::move(s));
  }

  bool reduce_scatter_;
  int64_t world_size_;
  std::vector<at::Tensor> outputs_;
  std::vector<Staged> staged_;
};

} // namespace c10d
