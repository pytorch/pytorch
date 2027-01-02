#pragma once

#include <torch/csrc/distributed/c10d/checkpoint/ChunkBounds.hpp>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace c10d::checkpoint {

// Counts actual work independently of wall-clock timing.
struct QueryStatistics {
  size_t visitedNodes = 0;
  size_t candidateBoxes = 0;
};

// Immutable after construction. Branches own bounds along every tensor axis.
class SpatialIndex {
 public:
  explicit SpatialIndex(const ChunkBounds& chunks);
  void query(
      BoxView box,
      std::vector<size_t>& matches,
      QueryStatistics* statistics = nullptr) const;

 private:
  struct Node {
    size_t begin;
    size_t end;
    size_t rightChild = 0; // Zero identifies a leaf.
  };

  size_t build(size_t begin, size_t end);
  void queryNode(
      size_t node,
      BoxView box,
      std::vector<size_t>& matches,
      QueryStatistics* statistics) const;
  BoxView nodeBounds(size_t node) const;

  const ChunkBounds& chunks_;
  std::vector<size_t> indices_;
  std::vector<Node> nodes_;
  std::vector<int64_t> lower_;
  std::vector<int64_t> upper_;
};

} // namespace c10d::checkpoint
