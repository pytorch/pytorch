#pragma once

#include <c10/macros/Export.h>
#include <torch/csrc/distributed/c10d/checkpoint/ChunkBounds.hpp>
#include <torch/csrc/distributed/c10d/checkpoint/SpatialIndex.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace c10d::checkpoint {

// Packed rows contain destination and storage indices, then rank-sized
// destination offsets, storage offsets, and lengths.
class TORCH_API ReshardReadCursor {
 public:
  // Return null for metadata that must use the compatibility planner.
  static std::unique_ptr<ReshardReadCursor> create(
      std::span<const Chunk> saved,
      std::span<const Chunk> requested,
      bool collectStatistics = false);

  ~ReshardReadCursor();
  ReshardReadCursor(const ReshardReadCursor&) = delete;
  ReshardReadCursor& operator=(const ReshardReadCursor&) = delete;

  // An empty batch marks EOF. Calls on a cursor must be serialized.
  std::vector<int64_t> next(size_t maxRecords);
  QueryStatistics statistics() const;

 private:
  struct State;
  explicit ReshardReadCursor(std::unique_ptr<State> state);
  std::unique_ptr<State> state_;
};

// Materialized adapter for native callers and correctness benchmarks.
TORCH_API std::optional<std::vector<int64_t>> planReshardReads(
    std::span<const Chunk> saved,
    std::span<const Chunk> requested,
    QueryStatistics* statistics = nullptr);

} // namespace c10d::checkpoint
