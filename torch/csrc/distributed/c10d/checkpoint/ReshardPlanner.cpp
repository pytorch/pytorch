#include <torch/csrc/distributed/c10d/checkpoint/ReshardPlanner.hpp>

#include <algorithm>
#include <cstddef>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace c10d::checkpoint {
namespace {

size_t legacySweepDimension(
    const ChunkBounds& saved,
    const ChunkBounds& requested) {
  size_t axis = 0;
  int64_t maxExtent = 0;
  for (size_t dim = 0; dim < requested.dimensions(); ++dim) {
    int64_t extent = 0;
    for (size_t i = 0; i < saved.size(); ++i) {
      extent = std::max(extent, saved[i].upper[dim]);
    }
    for (size_t i = 0; i < requested.size(); ++i) {
      extent = std::max(extent, requested[i].upper[dim]);
    }
    if (extent > maxExtent) {
      axis = dim;
      maxExtent = extent;
    }
  }
  return axis;
}

void appendRead(
    std::vector<int64_t>& plan,
    size_t target,
    size_t source,
    BoxView local,
    BoxView saved) {
  const size_t dims = local.lower.size();
  const size_t first = plan.size();
  plan.resize(first + 2 + 3 * dims);
  plan[first] = static_cast<int64_t>(target);
  plan[first + 1] = static_cast<int64_t>(source);
  for (size_t dim = 0; dim < dims; ++dim) {
    const int64_t begin = std::max(local.lower[dim], saved.lower[dim]);
    const int64_t end = std::min(local.upper[dim], saved.upper[dim]);
    plan[first + 2 + dim] = begin - local.lower[dim];
    plan[first + 2 + dims + dim] = begin - saved.lower[dim];
    plan[first + 2 + 2 * dims + dim] = end - begin;
  }
}

} // namespace

struct ReshardReadCursor::State {
  State(ChunkBounds source, ChunkBounds target, bool collect)
      : sources(std::move(source)),
        targets(std::move(target)),
        sweep(legacySweepDimension(sources, targets)),
        localOrder(targets.size()),
        collectStatistics(collect) {
    std::iota(localOrder.begin(), localOrder.end(), size_t{0});
    if (targets.dimensions() != 0) {
      std::stable_sort(
          localOrder.begin(), localOrder.end(), [&](size_t a, size_t b) {
            return targets[a].lower[sweep] < targets[b].lower[sweep];
          });
    }
    // Avoid building a tree for a handful of queries.
    if (targets.size() > 4) {
      index.emplace(sources);
    }
  }

  bool prepareMatches() {
    matches.clear();
    nextMatch = 0;
    while (position < localOrder.size()) {
      const auto destination = targets[localOrder[position]];
      if (index) {
        index->query(
            destination, matches, collectStatistics ? &statistics : nullptr);
      } else {
        if (collectStatistics) {
          statistics.candidateBoxes += sources.size();
        }
        for (size_t storage = 0; storage < sources.size(); ++storage) {
          if (intersects(destination, sources[storage])) {
            matches.push_back(storage);
          }
        }
      }
      if (matches.empty()) {
        ++position;
        continue;
      }

      // Loading order matters for repeated or overlapping stored chunks.
      // Preserve the reference sweep's end-bound and original-index tie breaks.
      if (targets.dimensions() != 0) {
        std::sort(matches.begin(), matches.end(), [&](size_t a, size_t b) {
          const auto lhs = sources[a].upper[sweep];
          const auto rhs = sources[b].upper[sweep];
          return lhs < rhs || (lhs == rhs && a < b);
        });
      }
      nextMatch = 0;
      return true;
    }
    return false;
  }

  ChunkBounds sources;
  ChunkBounds targets;
  size_t sweep;
  std::vector<size_t> localOrder;
  bool collectStatistics;
  std::optional<SpatialIndex> index;
  QueryStatistics statistics;
  size_t position = 0;
  std::vector<size_t> matches;
  size_t nextMatch = 0;
};

ReshardReadCursor::ReshardReadCursor(std::unique_ptr<State> state)
    : state_(std::move(state)) {}

ReshardReadCursor::~ReshardReadCursor() = default;

std::unique_ptr<ReshardReadCursor> ReshardReadCursor::create(
    std::span<const Chunk> saved,
    std::span<const Chunk> requested,
    bool collectStatistics) {
  // Keep the empty-list behavior, independently of the other list's metadata.
  if (saved.empty() || requested.empty()) {
    return std::unique_ptr<ReshardReadCursor>(new ReshardReadCursor(
        std::make_unique<State>(ChunkBounds{}, ChunkBounds{}, collectStatistics)));
  }
  constexpr auto maxIndex =
      static_cast<size_t>(std::numeric_limits<int64_t>::max());
  if (saved.size() > maxIndex || requested.size() > maxIndex) {
    return nullptr;
  }
  const size_t dims = requested.front().first.size();
  if (dims > (std::vector<int64_t>().max_size() - 2) / 3) {
    return nullptr;
  }
  auto sources = ChunkBounds::make(saved, dims);
  auto targets = ChunkBounds::make(requested, dims);
  if (!sources || !targets) {
    return nullptr;
  }
  return std::unique_ptr<ReshardReadCursor>(new ReshardReadCursor(
      std::make_unique<State>(
          std::move(*sources), std::move(*targets), collectStatistics)));
}

std::vector<int64_t> ReshardReadCursor::next(size_t maxRecords) {
  if (maxRecords == 0) {
    throw std::invalid_argument("Checkpoint planner batch size must be positive");
  }
  const size_t width = 2 + 3 * state_->targets.dimensions();
  std::vector<int64_t> result;
  const size_t limit = std::min(maxRecords, result.max_size() / width);
  for (size_t records = 0; records < limit; ++records) {
    if (state_->nextMatch == state_->matches.size() &&
        !state_->prepareMatches()) {
      break;
    }
    const size_t local = state_->localOrder[state_->position];
    const size_t storage = state_->matches[state_->nextMatch];
    appendRead(
        result, local, storage, state_->targets[local], state_->sources[storage]);
    ++state_->nextMatch;
    if (state_->nextMatch == state_->matches.size()) {
      ++state_->position;
    }
  }
  return result;
}

QueryStatistics ReshardReadCursor::statistics() const {
  return state_->statistics;
}

std::optional<std::vector<int64_t>> planReshardReads(
    std::span<const Chunk> saved,
    std::span<const Chunk> requested,
    QueryStatistics* statistics) {
  if (statistics != nullptr) {
    *statistics = {};
  }
  auto cursor = ReshardReadCursor::create(saved, requested, statistics != nullptr);
  if (!cursor) {
    return std::nullopt;
  }
  std::vector<int64_t> plan;
  for (auto batch = cursor->next(4096); !batch.empty(); batch = cursor->next(4096)) {
    if (batch.size() > plan.max_size() - plan.size()) {
      return std::nullopt;
    }
    plan.insert(plan.end(), batch.begin(), batch.end());
  }
  if (statistics != nullptr) {
    *statistics = cursor->statistics();
  }
  return plan;
}

} // namespace c10d::checkpoint
