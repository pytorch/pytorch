#include <gtest/gtest.h>

#include <c10/xpu/XPUDeviceAssertion.h>
#include <c10/xpu/XPUStream.h>

#include <cstdint>
#include <source_location>
#include <string>

namespace {

bool has_xpu() {
  return c10::xpu::device_count() > 0;
}

// c10 gtests are built with the host compiler, so no SYCL kernel can be
// launched here. The kernel side (dsa_record_failure from a real kernel on the
// device) is covered by test_xpu.py::test_device_assert_record. These tests
// write the shared-USM record from the host, exactly as a failing work-item
// would, and exercise the record layout and the registries.
class XPUDeviceAssertionTest : public ::testing::Test {
 protected:
  void SetUp() override {
    if (!has_xpu()) {
      GTEST_SKIP();
    }
    c10::xpu::set_dsa_enabled(true);
    // The stream is taken here (not in the constructor) so that the test is
    // skipped, not failed, on machines without an XPU.
    stream_ = c10::xpu::getStreamFromPool();
  }
  void TearDown() override {
    if (has_xpu()) {
      c10::xpu::set_dsa_enabled(false);
    }
  }

  // Records one failure on `stream` as a failing work-item would.
  static void fail(
      const c10::xpu::XPUStream& stream,
      int64_t value,
      uint64_t gid = 0) {
    auto id = c10::xpu::dsa_register_launch("GatherKernel", stream.id());
    auto* rec = c10::xpu::dsa_record_for(stream.queue(), stream.device_index());
    ASSERT_NE(rec, nullptr);
    c10::xpu::dsa_record_failure(
        *rec,
        id,
        "k >= 0 && k < n",
        std::source_location::current(),
        {gid, 1, 2},
        value,
        16);
  }

  c10::xpu::DeviceAssertionsData* record() {
    return c10::xpu::dsa_record_for(stream_.queue(), stream_.device_index());
  }

  c10::xpu::XPUStream stream_{
      c10::xpu::XPUStream::UNCHECKED,
      c10::Stream(c10::Stream::DEFAULT, c10::Device(c10::kXPU, 0))};
};

} // namespace

TEST_F(XPUDeviceAssertionTest, NewRecordIsEmpty) {
  auto* rec = record();
  ASSERT_NE(rec, nullptr);
  EXPECT_EQ(rec->count, 0u);
  EXPECT_EQ(rec->base, 0u);
}

TEST_F(XPUDeviceAssertionTest, FailureIsStoredInTheRecord) {
  fail(stream_, 99, 3);
  auto* rec = record();
  ASSERT_NE(rec, nullptr);
  EXPECT_EQ(rec->count, 1u);
  const auto& a = rec->assertions[0];
  EXPECT_EQ(a.ready, 1u); // sequence number + 1, written last
  EXPECT_EQ(a.value, 99);
  EXPECT_EQ(a.bound, 16);
  EXPECT_EQ(a.global_id[0], 3u);
  EXPECT_EQ(a.global_id[1], 1u);
  EXPECT_EQ(a.global_id[2], 2u);
  EXPECT_NE(a.launch_id, 0u);
  EXPECT_NE(a.line, 0u);
  EXPECT_EQ(std::string(a.what.data()), "k >= 0 && k < n");
}

TEST_F(XPUDeviceAssertionTest, FailuresBeyondTheWindowAreOnlyCounted) {
  constexpr uint32_t kExtra = 5;
  for (uint32_t i = 0; i < c10::xpu::kDSAMaxAssertions + kExtra; ++i) {
    fail(stream_, static_cast<int64_t>(i));
  }
  auto* rec = record();
  ASSERT_NE(rec, nullptr);
  EXPECT_EQ(rec->count, c10::xpu::kDSAMaxAssertions + kExtra);
  // The window is [base, base + N): the first N failures own their slots and
  // later ones do not overwrite them.
  for (uint32_t i = 0; i < c10::xpu::kDSAMaxAssertions; ++i) {
    EXPECT_EQ(rec->assertions[i].ready, i + 1u);
    EXPECT_EQ(rec->assertions[i].value, static_cast<int64_t>(i));
  }
}

TEST_F(XPUDeviceAssertionTest, LaunchIdsAreDistinctAndNeverZero) {
  const auto first = c10::xpu::dsa_register_launch("A", stream_.id());
  const auto second = c10::xpu::dsa_register_launch("B", stream_.id());
  EXPECT_NE(first, 0u);
  EXPECT_NE(second, 0u);
  EXPECT_NE(first, second);
}

TEST_F(XPUDeviceAssertionTest, PrepareLaunchReturnsTheRecordAndALaunchId) {
  const auto args = c10::xpu::dsa_prepare_launch(
      stream_.queue(), stream_.device_index(), "GatherKernel", stream_.id());
  EXPECT_EQ(args.record, record());
  EXPECT_NE(args.launch_id, 0u);
}

TEST_F(XPUDeviceAssertionTest, CopiedQueueMapsToSameRecord) {
  sycl::queue copy = stream_.queue(); // launchers often copy the queue
  auto* a = c10::xpu::dsa_record_for(stream_.queue(), stream_.device_index());
  auto* b = c10::xpu::dsa_record_for(copy, stream_.device_index());
  EXPECT_NE(a, nullptr);
  EXPECT_EQ(a, b);
}

TEST_F(XPUDeviceAssertionTest, DevicesHaveTheirOwnRecords) {
  if (c10::xpu::device_count() < 2) {
    GTEST_SKIP() << "needs 2 XPU devices";
  }
  c10::xpu::XPUStream s0 = c10::xpu::getStreamFromPool(false, 0);
  c10::xpu::XPUStream s1 = c10::xpu::getStreamFromPool(false, 1);
  auto* r0 = c10::xpu::dsa_record_for(s0.queue(), s0.device_index());
  auto* r1 = c10::xpu::dsa_record_for(s1.queue(), s1.device_index());
  EXPECT_NE(r0, nullptr);
  EXPECT_NE(r1, nullptr);
  EXPECT_NE(r0, r1);
}

TEST(XPUDeviceAssertionDisabledTest, NoRecordWhenDisabled) {
  if (!has_xpu()) {
    GTEST_SKIP();
  }
  c10::xpu::set_dsa_enabled(false);
  auto s = c10::xpu::getStreamFromPool();
  EXPECT_EQ(c10::xpu::dsa_record_for(s.queue(), s.device_index()), nullptr);
  EXPECT_EQ(c10::xpu::dsa_register_launch("k", 0), 0u);
  const auto args =
      c10::xpu::dsa_prepare_launch(s.queue(), s.device_index(), "k", s.id());
  EXPECT_EQ(args.record, nullptr);
  EXPECT_EQ(args.launch_id, 0u);
}
