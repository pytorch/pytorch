#include <ATen/ATen.h>
#include <benchmark/benchmark.h>
#include <c10/core/Allocator.h>
#include <c10/util/ThreadLocalDebugInfo.h>
#include <torch/csrc/jit/ir/irparser.h>
#include <torch/csrc/jit/runtime/static/impl.h>
#include <torch/csrc/jit/runtime/static/memory_planner.h>

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

#include "deep_wide_pt.h"

const int embedding_size = 32;
const int num_features = 50;

using namespace torch;

static void BM_deep_wide_base(benchmark::State& state) {
  std::shared_ptr<DeepAndWide> net =
      std::make_shared<DeepAndWide>(num_features);

  const int batch_size = state.range(0);
  auto ad_emb_packed = torch::randn({batch_size, 1, embedding_size});
  auto user_emb = torch::randn({batch_size, 1, embedding_size});
  auto wide = torch::randn({batch_size, num_features});
  // warmup
  net->forward(ad_emb_packed, user_emb, wide);
  for (auto _ : state) {
    net->forward(ad_emb_packed, user_emb, wide);
  }
}

static void BM_deep_wide_fast(benchmark::State& state) {
  std::shared_ptr<DeepAndWideFast> net =
      std::make_shared<DeepAndWideFast>(num_features);

  const int batch_size = state.range(0);
  auto ad_emb_packed = torch::randn({batch_size, 1, embedding_size});
  auto user_emb = torch::randn({batch_size, 1, embedding_size});
  auto wide = torch::randn({batch_size, num_features});
  // warmup
  net->forward(ad_emb_packed, user_emb, wide);
  for (auto _ : state) {
    net->forward(ad_emb_packed, user_emb, wide);
  }
}

static void BM_deep_wide_jit_graph_executor(benchmark::State& state) {
  auto mod = getDeepAndWideSciptModel();

  const int batch_size = state.range(0);
  auto ad_emb_packed = torch::randn({batch_size, 1, embedding_size});
  auto user_emb = torch::randn({batch_size, 1, embedding_size});
  auto wide = torch::randn({batch_size, num_features});

  std::vector<IValue> inputs({ad_emb_packed, user_emb, wide});

  TORCH_CHECK_EQ(setenv("TORCH_JIT_DISABLE_NEW_EXECUTOR", "1", 1), 0);

  mod.forward(inputs);
  for (auto _ : state) {
    mod.forward(inputs);
  }
}

static void BM_deep_wide_jit_profiling_executor(benchmark::State& state) {
  auto mod = getDeepAndWideSciptModel();

  const int batch_size = state.range(0);
  auto ad_emb_packed = torch::randn({batch_size, 1, embedding_size});
  auto user_emb = torch::randn({batch_size, 1, embedding_size});
  auto wide = torch::randn({batch_size, num_features});

  std::vector<IValue> inputs({ad_emb_packed, user_emb, wide});

  TORCH_CHECK_EQ(unsetenv("TORCH_JIT_DISABLE_NEW_EXECUTOR"), 0);

  mod.forward(inputs);
  for (auto _ : state) {
    mod.forward(inputs);
  }
}

static void BM_deep_wide_static(benchmark::State& state) {
  auto mod = getDeepAndWideSciptModel();
  torch::jit::StaticModule smod(mod);

  const int batch_size = state.range(0);
  auto ad_emb_packed = torch::randn({batch_size, 1, embedding_size});
  auto user_emb = torch::randn({batch_size, 1, embedding_size});
  auto wide = torch::randn({batch_size, num_features});

  std::vector<c10::IValue> inputs({ad_emb_packed, user_emb, wide});

  smod(inputs, {});
  for (auto _ : state) {
    smod(inputs, {});
  }
}

std::shared_ptr<torch::jit::StaticModule> getStaticModule() {
  static auto smod =
      std::make_shared<torch::jit::StaticModule>(getDeepAndWideSciptModel());
  return smod;
}

static void BM_deep_wide_static_threaded(benchmark::State& state) {
  auto sm = getStaticModule();
  torch::jit::StaticRuntime sr(*sm);

  const int batch_size = 1; // state.range(0);
  auto ad_emb_packed = torch::randn({batch_size, 1, embedding_size});
  auto user_emb = torch::randn({batch_size, 1, embedding_size});
  auto wide = torch::randn({batch_size, num_features});

  std::vector<c10::IValue> inputs({ad_emb_packed, user_emb, wide});

  sr(inputs, {});
  for (auto _ : state) {
    sr(inputs, {});
  }
}

static void BM_leaky_relu_const(benchmark::State& state) {
  auto mod = getLeakyReLUConstScriptModel();
  torch::jit::StaticModule smod(mod);

  const int batch_size = state.range(0);
  auto data = torch::randn({batch_size, num_features});
  std::vector<c10::IValue> inputs({data});

  smod(inputs, {});
  for (auto _ : state) {
    smod(inputs, {});
  }
}

static void BM_leaky_relu(benchmark::State& state) {
  auto mod = getLeakyReLUScriptModel();
  torch::jit::StaticModule smod(mod);

  const int batch_size = state.range(0);
  auto neg_slope = torch::randn(1);
  auto data = torch::randn({batch_size, num_features});
  std::vector<c10::IValue> inputs({data, neg_slope[0]});

  smod(inputs, {});
  for (auto _ : state) {
    smod(inputs, {});
  }
}

BENCHMARK(BM_leaky_relu)->RangeMultiplier(8)->Ranges({{1, 20}});
BENCHMARK(BM_leaky_relu_const)->RangeMultiplier(8)->Ranges({{1, 20}});

static void BM_signed_log1p(benchmark::State& state) {
  auto mod = getSignedLog1pModel();
  torch::jit::StaticModule smod(mod);

  const int num_elements = state.range(0);
  auto data = torch::randn({num_elements});
  std::vector<c10::IValue> inputs({data});

  smod(inputs, {});
  for (auto _ : state) {
    smod(inputs, {});
  }
}

BENCHMARK(BM_signed_log1p)->RangeMultiplier(8)->Ranges({{16, 65536}});

static void BM_long_static_memory_optimization(benchmark::State& state) {
  auto mod = getLongScriptModel();
  torch::jit::StaticModuleOptions opts;
  opts.optimize_memory = state.range(1);
  torch::jit::StaticModule smod(mod, false, opts);

  const auto N = state.range(0);
  auto a = torch::randn({N, N});
  auto b = torch::randn({N, N});
  auto c = torch::randn({N, N});
  std::vector<c10::IValue> inputs({a, b, c});

  smod(inputs, {});
  for (auto _ : state) {
    smod(inputs, {});
  }
}

BENCHMARK(BM_deep_wide_base)->RangeMultiplier(8)->Ranges({{1, 20}});
BENCHMARK(BM_deep_wide_fast)->RangeMultiplier(8)->Ranges({{1, 20}});

BENCHMARK(BM_deep_wide_jit_graph_executor)
    ->RangeMultiplier(8)
    ->Ranges({{1, 20}});

BENCHMARK(BM_deep_wide_jit_profiling_executor)
    ->RangeMultiplier(8)
    ->Ranges({{1, 20}});

BENCHMARK(BM_deep_wide_static)->RangeMultiplier(8)->Ranges({{1, 20}});
BENCHMARK(BM_deep_wide_static_threaded)->Threads(8);

BENCHMARK(BM_long_static_memory_optimization)
    ->Args({2 << 0, 0})
    ->Args({2 << 2, 0})
    ->Args({2 << 4, 0})
    ->Args({2 << 8, 0})
    ->Args({2 << 0, 1})
    ->Args({2 << 2, 1})
    ->Args({2 << 4, 1})
    ->Args({2 << 8, 1});

namespace {

constexpr char kGraph[] = R"IR(
  graph(%x : Tensor):
    %dtype : NoneType = prim::Constant()
    %square : Tensor = aten::mul(%x, %x)
    %positive : Tensor = aten::relu(%square)
    %output : Tensor = aten::sum(%positive, %dtype)
    return (%output)
)IR";

class BufferObserver final : public c10::MemoryReportingInfoBase {
 public:
  bool memoryProfilingEnabled() const override {
    return true;
  }

  void reportMemoryUsage(
      void*, int64_t bytes, size_t, size_t, c10::Device device) override {
    if (device.is_cpu() && bytes == planned_bytes) {
      ++allocations;
      live_bytes += bytes;
    } else if (device.is_cpu() && bytes == -planned_bytes) {
      live_bytes += bytes;
    }
  }

  int64_t planned_bytes{0};
  int64_t live_bytes{0};
  int allocations{0};
};

struct BufferSizes {
  int64_t planned;
  int64_t idle;
};

BufferSizes measureIdleBuffer(
    const torch::jit::StaticModule& module,
    const std::vector<c10::IValue>& largest_input) {
  auto observer = std::make_shared<BufferObserver>();
  c10::DebugInfoGuard guard(c10::DebugInfoKind::PROFILER_STATE, observer);
  BufferSizes sizes{};
  {
    torch::jit::StaticRuntime runtime(module);
    runtime(largest_input, {});
    observer->planned_bytes = runtime.get_memory_planner()->total_managed();
    TORCH_CHECK(observer->planned_bytes > 0);
    runtime(largest_input, {});
    TORCH_CHECK(observer->allocations == 1);
    sizes = {observer->planned_bytes, observer->live_bytes};
  }
  TORCH_CHECK(observer->live_bytes == 0);
  return sizes;
}

void BM_ManagedBuffer(
    benchmark::State& state,
    bool keep_buffer,
    int64_t first_size,
    int64_t second_size) {
  auto graph = std::make_shared<torch::jit::Graph>();
  torch::jit::parseIR(kGraph, graph.get());
  torch::jit::StaticModuleOptions options;
  options.keep_managed_buffer = keep_buffer;
  torch::jit::StaticModule module(graph, options);
  torch::jit::StaticRuntime runtime(module);
  const std::array inputs{
      std::vector<c10::IValue>{at::full({first_size}, 2.0, at::kFloat)},
      std::vector<c10::IValue>{at::full({second_size}, 2.0, at::kFloat)},
  };

  for (int i = 0; i < 100; ++i) {
    const auto output = runtime(inputs[i % 2], {}).toTensor();
    const int64_t elements = i % 2 == 0 ? first_size : second_size;
    TORCH_CHECK(output.item<float>() == 4.0f * elements);
  }

  size_t input = 0;
  for (auto _ : state) {
    auto output = runtime(inputs[input], {});
    benchmark::DoNotOptimize(output);
    input ^= 1;
  }

  const auto sizes = measureIdleBuffer(module, inputs[1]);
  TORCH_CHECK(sizes.idle == (keep_buffer ? sizes.planned : 0));
  state.counters["planned_buffer_bytes"] = sizes.planned;
  state.counters["idle_buffer_bytes"] = sizes.idle;
}

BENCHMARK_CAPTURE(BM_ManagedBuffer, small_off, false, 128, 128);
BENCHMARK_CAPTURE(BM_ManagedBuffer, small_on, true, 128, 128);
BENCHMARK_CAPTURE(BM_ManagedBuffer, mixed_off, false, 128, 8192);
BENCHMARK_CAPTURE(BM_ManagedBuffer, mixed_on, true, 128, 8192);
BENCHMARK_CAPTURE(BM_ManagedBuffer, large_off, false, 8192, 8192);
BENCHMARK_CAPTURE(BM_ManagedBuffer, large_on, true, 8192, 8192);

} // namespace

int main(int argc, char** argv) {
  ::benchmark::Initialize(&argc, argv);
  c10::ParseCommandLineFlags(&argc, &argv);
  ::benchmark::RunSpecifiedBenchmarks();
}
