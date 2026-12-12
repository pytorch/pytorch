#include <gtest/gtest.h>

#include <ATen/TunableOpExecution.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/tunable/Tunable.h>
#include <c10/util/env.h>

TEST(TunableOpLegacyTest, ProcessSettingsRemainAvailableWithoutManagedOptIn) {
  if (!at::cuda::is_available()) {
    GTEST_SKIP() << "requires a CUDA or HIP device";
  }
  // TuningContext reads these once, on first use, and they override the
  // setters checked below.
  c10::utils::unset_env("PYTORCH_TUNABLEOP_ENABLED");
  c10::utils::unset_env("PYTORCH_TUNABLEOP_TUNING");
  c10::utils::unset_env("PYTORCH_TUNABLEOP_WILDCARD_FALLBACK");
  EXPECT_FALSE(at::IsManagedTunableOp());
  at::cuda::tunable::TuningContext context;
  context.EnableTunableOp(false);
  EXPECT_FALSE(context.IsTunableOpEnabled());
  context.EnableTunableOp(true);
  EXPECT_TRUE(context.IsTunableOpEnabled());
  context.EnableTuning(false);
  EXPECT_FALSE(context.IsTuningEnabled());
  context.EnableTuning(true);
  EXPECT_TRUE(context.IsTuningEnabled());
  context.EnableWildcardFallback(false);
  EXPECT_FALSE(context.IsWildcardFallbackEnabled());
  context.EnableWildcardFallback(true);
  EXPECT_TRUE(context.IsWildcardFallbackEnabled());
}
