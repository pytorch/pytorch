#include <torch/csrc/distributed/c10d/checkpoint/ReshardPlanner.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace c10d::checkpoint {
namespace {

TEST(NativeReshardPlannerTest, PreservesSweepOrderAndRelativeOffsets) {
  const std::vector<Chunk> saved{
      {{0, 3}, {100, 8}},
      {{0, 0}, {100, 5}},
      {{0, 5}, {100, 4}},
      {{0, 3}, {100, 8}},
  };
  const std::vector<Chunk> requested{
      {{11, 4}, {2, 3}},
      {{2, 8}, {2, 4}},
  };
  const auto plan = planReshardReads(saved, requested);
  ASSERT_TRUE(plan.has_value());
  EXPECT_EQ(*plan, (std::vector<int64_t>{
      1, 0, 0, 0, 2, 5, 2, 3,
      1, 2, 0, 0, 2, 3, 2, 1,
      1, 3, 0, 0, 2, 5, 2, 3,
      0, 0, 0, 0, 11, 1, 2, 3,
      0, 1, 0, 0, 11, 4, 2, 1,
      0, 2, 0, 1, 11, 0, 2, 2,
      0, 3, 0, 0, 11, 1, 2, 3,
  }));
}

TEST(NativeReshardPlannerTest, PreservesScalarReplicasAndEmptyLists) {
  const std::vector<Chunk> saved(2);
  const std::vector<Chunk> requested(3);
  EXPECT_EQ(planReshardReads(saved, requested),
            (std::vector<int64_t>{0, 0, 0, 1, 1, 0, 1, 1, 2, 0, 2, 1}));
  EXPECT_EQ(planReshardReads(saved, {}), std::vector<int64_t>{});
}

TEST(NativeReshardPlannerTest, DefersNonstandardMetadataToPython) {
  const std::vector<Chunk> saved{{{0}, {5}}};
  const std::vector<Chunk> zeroSize{{{2}, {0}}};
  const std::vector<Chunk> invalidRank{{{2, 0}, {1}}};
  const std::vector<Chunk> overflow{{{std::numeric_limits<int64_t>::max()}, {1}}};
  EXPECT_FALSE(planReshardReads(saved, zeroSize).has_value());
  EXPECT_FALSE(planReshardReads(saved, invalidRank).has_value());
  EXPECT_FALSE(planReshardReads(saved, overflow).has_value());
}

TEST(NativeReshardPlannerTest, StreamsAcrossPartialMatchesAndTrailingMisses) {
  const std::vector<Chunk> saved{{{0}, {4}}, {{2}, {4}}, {{4}, {4}}};
  const std::vector<Chunk> requested{{{1}, {6}}, {{10}, {2}}};
  auto cursor = ReshardReadCursor::create(saved, requested);
  ASSERT_NE(cursor, nullptr);
  EXPECT_THROW(cursor->next(0), std::invalid_argument);
  auto first = cursor->next(2);
  ASSERT_EQ(first.size(), 10);
  auto second = cursor->next(2);
  ASSERT_EQ(second.size(), 5);
  first.insert(first.end(), second.begin(), second.end());
  EXPECT_EQ(planReshardReads(saved, requested), first);
  EXPECT_TRUE(cursor->next(2).empty());
  EXPECT_TRUE(cursor->next(2).empty());
}

TEST(NativeReshardPlannerTest, PrunesAlongTheShardedAxis) {
  constexpr int64_t count = 16384;
  std::vector<Chunk> saved;
  std::vector<Chunk> requested;
  for (int64_t i = 0; i < count; ++i) {
    saved.push_back({{0, i * 4}, {1000000, 4}});
    requested.push_back({{1, i * 4 + 1}, {2, 2}});
  }
  QueryStatistics statistics;
  const auto plan = planReshardReads(saved, requested, &statistics);
  ASSERT_TRUE(plan.has_value());
  constexpr int64_t width = 8;
  ASSERT_EQ(plan->size(), count * width);
  EXPECT_LE(statistics.candidateBoxes, count * 8);
  for (int64_t i = 0; i < count; ++i) {
    const std::span<const int64_t> row(plan->data() + i * width, width);
    const int64_t expected[] = {i, i, 0, 0, 1, 1, 2, 2};
    ASSERT_TRUE(std::equal(row.begin(), row.end(), expected));
  }
}

} // namespace
} // namespace c10d::checkpoint
