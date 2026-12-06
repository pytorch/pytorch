#include <torch/csrc/distributed/c10d/checkpoint/SpatialIndex.hpp>

#include <algorithm>
#include <limits>
#include <numeric>
#include <span>

namespace c10d::checkpoint {
namespace {

constexpr size_t kLeafSize = 8;

int64_t center(BoxView box, size_t dim) {
  return box.lower[dim] + (box.upper[dim] - box.lower[dim]) / 2;
}

} // namespace

SpatialIndex::SpatialIndex(const ChunkBounds& chunks)
    : chunks_(chunks), indices_(chunks.size()) {
  std::iota(indices_.begin(), indices_.end(), size_t{0});
  if (!indices_.empty()) {
    build(0, indices_.size());
  }
}

size_t SpatialIndex::build(size_t begin, size_t end) {
  const auto index = nodes_.size();
  nodes_.push_back({begin, end});
  const auto dimensions = chunks_.dimensions();
  size_t axis = 0;
  int64_t widest = 0;
  // Choose on center spread. A long axis shared by every chunk gives no
  // pruning, even when its global extent is much larger than the sharded axis.
  for (size_t dim = 0; dim < dimensions; ++dim) {
    int64_t lo = std::numeric_limits<int64_t>::max();
    int64_t hi = 0;
    int64_t firstCenter = lo;
    int64_t lastCenter = 0;
    for (size_t position = begin; position < end; ++position) {
      const auto box = chunks_[indices_[position]];
      lo = std::min(lo, box.lower[dim]);
      hi = std::max(hi, box.upper[dim]);
      const int64_t midpoint = center(box, dim);
      firstCenter = std::min(firstCenter, midpoint);
      lastCenter = std::max(lastCenter, midpoint);
    }
    lower_.push_back(lo);
    upper_.push_back(hi);
    if (lastCenter - firstCenter > widest) {
      widest = lastCenter - firstCenter;
      axis = dim;
    }
  }
  if (end - begin <= kLeafSize || widest == 0) {
    return index;
  }

  const size_t mid = begin + (end - begin) / 2;
  auto compare = [&](size_t left, size_t right) {
    const int64_t lhs = center(chunks_[left], axis);
    const int64_t rhs = center(chunks_[right], axis);
    return lhs < rhs || (lhs == rhs && left < right);
  };
  std::nth_element(
      indices_.begin() + begin,
      indices_.begin() + mid,
      indices_.begin() + end,
      compare);
  build(begin, mid);
  const size_t right = build(mid, end);
  nodes_[index].rightChild = right;
  return index;
}

BoxView SpatialIndex::nodeBounds(size_t node) const {
  const size_t dimensions = chunks_.dimensions();
  const size_t offset = node * dimensions;
  return {
      std::span<const int64_t>(lower_).subspan(offset, dimensions),
      std::span<const int64_t>(upper_).subspan(offset, dimensions)};
}

void SpatialIndex::query(
    BoxView box,
    std::vector<size_t>& matches,
    QueryStatistics* statistics) const {
  matches.clear();
  if (!nodes_.empty()) {
    queryNode(0, box, matches, statistics);
  }
}

void SpatialIndex::queryNode(
    size_t nodeIndex,
    BoxView box,
    std::vector<size_t>& matches,
    QueryStatistics* statistics) const {
  if (statistics != nullptr) {
    ++statistics->visitedNodes;
  }
  if (!intersects(box, nodeBounds(nodeIndex))) {
    return;
  }
  const auto& node = nodes_[nodeIndex];
  if (node.rightChild != 0) {
    queryNode(nodeIndex + 1, box, matches, statistics);
    queryNode(node.rightChild, box, matches, statistics);
    return;
  }
  if (statistics != nullptr) {
    statistics->candidateBoxes += node.end - node.begin;
  }
  for (size_t position = node.begin; position < node.end; ++position) {
    const size_t index = indices_[position];
    if (intersects(box, chunks_[index])) {
      matches.push_back(index);
    }
  }
}

} // namespace c10d::checkpoint
