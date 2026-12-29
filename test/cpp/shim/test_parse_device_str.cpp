// Checks that the AOTI runtime's parse_device_str, which every generated model
// compiles in, parses each device string as its std::regex version did.

// First, to check that it needs nothing else.
#include <torch/csrc/inductor/aoti_runtime/model_base.h>

#include <gtest/gtest.h>

#include <optional>
#include <regex>
#include <string>
#include <utility>

namespace {

// parse_device_str as it was with std::regex, kept as the reference.
void regex_parse_device_str(
    const std::string& device_str,
    int32_t& device_type,
    int32_t& device_idx) {
  std::regex re("(cpu|cuda|xpu|mps|mtia)(:([0-9]+))?");
  std::smatch sm;
  bool matched = std::regex_match(device_str, sm, re);
#ifdef AOTI_USE_PRIVATEUSE1
  if (!matched) {
    uint32_t parsed_type = 0;
    const char* str = device_str.c_str();
    auto err = torch_parse_device_string(str, &parsed_type, &device_idx);
    const uint32_t pu1 = aoti_torch_device_type_privateuse1();
    AOTI_RUNTIME_CHECK(
        err == AOTI_TORCH_SUCCESS && parsed_type == pu1,
        "Invalid device: " + device_str);
    device_type = aoti_torch_device_type_privateuse1();
    return;
  }
#endif
  AOTI_RUNTIME_CHECK(matched, "Invalid device: " + device_str);

  if (sm[1].str() == "cpu") {
    device_type = aoti_torch_device_type_cpu();
  } else if (sm[1].str() == "cuda") {
    device_type = aoti_torch_device_type_cuda();
#ifdef USE_XPU
  } else if (sm[1].str() == "xpu") {
    device_type = aoti_torch_device_type_xpu();
#endif
#ifdef USE_MPS
  } else if (sm[1].str() == "mps") {
    device_type = aoti_torch_device_type_mps();
#endif
#if TORCH_FEATURE_VERSION >= TORCH_VERSION_2_16_0 && defined(USE_MTIA)
  } else if (sm[1].str() == "mtia") {
    device_type = aoti_torch_device_type_mtia();
#endif
  } else {
    AOTI_RUNTIME_CHECK(false, "Invalid device: " + device_str);
  }

  if (sm[3].matched) {
    device_idx = stoi(sm[3].str());
  } else {
    device_idx = -1;
  }
}

using Parse = void (*)(const std::string&, int32_t&, int32_t&);

// (type, index), or nullopt when the string is refused.
std::optional<std::pair<int32_t, int32_t>> parsed(
    Parse parse,
    const std::string& device_str) {
  int32_t type = -2;
  int32_t index = -2;
  try {
    parse(device_str, type, index);
  } catch (const std::exception&) {
    return std::nullopt;
  }
  return std::make_pair(type, index);
}

std::optional<std::pair<int32_t, int32_t>> parsed(
    const std::string& device_str) {
  return parsed(&torch::aot_inductor::parse_device_str, device_str);
}

// The message parse_device_str refuses `device_str` with, or "" if it parses.
std::string refusal(const std::string& device_str) {
  int32_t type = -2;
  int32_t index = -2;
  try {
    torch::aot_inductor::parse_device_str(device_str, type, index);
  } catch (const std::exception& e) {
    return e.what();
  }
  return "";
}

TEST(TestParseDeviceStr, ParsesTypeAndIndex) {
  const auto cpu = aoti_torch_device_type_cpu();
  const auto cuda = aoti_torch_device_type_cuda();
  EXPECT_EQ(parsed("cpu"), std::make_pair(cpu, -1));
  EXPECT_EQ(parsed("cpu:0"), std::make_pair(cpu, 0));
  EXPECT_EQ(parsed("cuda"), std::make_pair(cuda, -1));
  EXPECT_EQ(parsed("cuda:3"), std::make_pair(cuda, 3));
  EXPECT_EQ(parsed("cuda:007"), std::make_pair(cuda, 7));
  EXPECT_EQ(parsed("cuda:2147483647"), std::make_pair(cuda, 2147483647));
  EXPECT_EQ(refusal("cuda:"), "Invalid device: cuda:");
  EXPECT_EQ(refusal("gpu"), "Invalid device: gpu");
}

TEST(TestParseDeviceStr, RefusesAnIndexBeyondInt32AsAnInvalidDevice) {
  // The regex version let std::stoi throw std::out_of_range here.
  EXPECT_EQ(refusal("cuda:2147483648"), "Invalid device: cuda:2147483648");
  EXPECT_EQ(
      refusal("cuda:99999999999999999999"),
      "Invalid device: cuda:99999999999999999999");
}

TEST(TestParseDeviceStr, MatchesTheRegexVersion) {
  const std::string forms[] = {
      // Accepted by the grammar. xpu, mps and mtia parse only in builds with
      // USE_XPU, USE_MPS and USE_MTIA, and names outside the grammar only
      // with a PrivateUse1 backend (AOTI_USE_PRIVATEUSE1); in other builds
      // both versions refuse them, which is all this compares there.
      "cpu",
      "cpu:0",
      "cuda",
      "cuda:0",
      "cuda:1",
      "cuda:10",
      "cuda:007",
      "cuda:2147483647",
      "xpu",
      "xpu:0",
      "xpu:3",
      "mps",
      "mps:0",
      "mtia",
      "mtia:1",
      // Refused, or left to the PrivateUse1 backend's parser.
      "",
      ":0",
      "gpu",
      "CUDA",
      "Cpu",
      "cudax",
      "cpu0",
      " cuda",
      "cuda ",
      "cuda:",
      "cuda:-1",
      "cuda:+1",
      "cuda:1a",
      "cuda:a",
      "cuda: 1",
      "cuda:1:2",
      "cuda::1",
      "npu",
      "npu:0",
  };
  for (const std::string& form : forms) {
    EXPECT_EQ(parsed(form), parsed(&regex_parse_device_str, form))
        << "device string '" << form << "'";
  }
}

} // namespace
