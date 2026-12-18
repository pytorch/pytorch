#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace c10d::checkpoint {

// Each chunk supplies its global offsets and its local sizes.
using Chunk = std::pair<std::vector<int64_t>, std::vector<int64_t>>;

struct BoxView {
  std::span<const int64_t> lower;
  std::span<const int64_t> upper;
};

bool intersects(BoxView left, BoxView right);

class ChunkBounds {
 public:
  static std::optional<ChunkBounds> make(
      std::span<const Chunk> chunks,
      size_t dimensions);

  BoxView operator[](size_t index) const;
  size_t size() const {
    return size_;
  }
  size_t dimensions() const {
    return dimensions_;
  }

 private:
  size_t size_ = 0;
  size_t dimensions_ = 0;
  std::vector<int64_t> lower_;
  std::vector<int64_t> upper_;
};

} // namespace c10d::checkpoint
