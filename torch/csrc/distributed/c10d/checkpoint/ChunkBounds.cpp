#include <torch/csrc/distributed/c10d/checkpoint/ChunkBounds.hpp>

#include <limits>

namespace c10d::checkpoint {

std::optional<ChunkBounds> ChunkBounds::make(
    std::span<const Chunk> chunks,
    size_t dimensions) {
  ChunkBounds bounds;
  bounds.size_ = chunks.size();
  bounds.dimensions_ = dimensions;
  if (dimensions > 0 && chunks.size() > bounds.lower_.max_size() / dimensions) {
    return std::nullopt;
  }
  const size_t coordinates = chunks.size() * dimensions;
  bounds.lower_.reserve(coordinates);
  bounds.upper_.reserve(coordinates);
  for (const auto& [offsets, sizes] : chunks) {
    if (offsets.size() != dimensions || sizes.size() != dimensions) {
      return std::nullopt;
    }
    for (size_t dim = 0; dim < dimensions; ++dim) {
      const auto offset = offsets[dim];
      const auto size = sizes[dim];
      // Let the compatibility implementation handle empty and nonstandard
      // metadata so the native index can use nonempty half-open boxes.
      if (offset < 0 || size <= 0 ||
          size > std::numeric_limits<int64_t>::max() - offset) {
        return std::nullopt;
      }
      bounds.lower_.push_back(offset);
      bounds.upper_.push_back(offset + size);
    }
  }
  return bounds;
}

BoxView ChunkBounds::operator[](size_t index) const {
  const auto offset = index * dimensions_;
  return {
      std::span<const int64_t>(lower_).subspan(offset, dimensions_),
      std::span<const int64_t>(upper_).subspan(offset, dimensions_)};
}

bool intersects(BoxView left, BoxView right) {
  for (size_t dim = 0; dim < left.lower.size(); ++dim) {
    if (left.lower[dim] >= right.upper[dim] ||
        right.lower[dim] >= left.upper[dim]) {
      return false;
    }
  }
  return true;
}

} // namespace c10d::checkpoint
