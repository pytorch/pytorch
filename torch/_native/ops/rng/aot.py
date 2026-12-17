from __future__ import annotations

from pathlib import Path
from typing import Any

from torchgen.native_aot_decl import load_by_path, NativeCoverage


_CFG = load_by_path(
    "rng_aot_config", str(Path(__file__).parents[2] / "cutedsl/config.py")
)


_VIEWS = load_by_path(
    "cutedsl_aot_views", str(Path(__file__).parents[2] / "cutedsl/iteration_spec.py")
)


class Distribution(NativeCoverage):
    DISPATCH_KEY = "CUDA"
    KERNEL_MODULE = "cutedsl_kernels.py"
    STRUCTURED = False
    SPLITS_INPUTS = True
    ARCHS = _CFG.pointwise_aot_archs()

    def __init__(self, kind: str) -> None:
        self.kind: str = kind
        self.ATEN_OP: str = kind + "_"

    def kernel_precompile_grid(self) -> list[dict[str, Any]]:
        return [
            dict(
                kind=self.kind,
                capture=[False, True],
                strided=[False, True],
                eligible=True,
            )
        ]

    def cpp_includes(self) -> str:
        return "\n".join(
            (
                "#include <c10/util/env.h>",
                "#include <ATen/cuda/CUDAGeneratorImpl.h>",
                "#include <ATen/MemoryOverlap.h>",
                "#include <ATen/TensorIterator.h>",
                "#include <ATen/ops/empty_like.h>",
                "#include <ATen/ops/from_blob.h>",
                "#include <c10/cuda/CUDAGraphsC10Utils.h>",
                "#include <c10/core/impl/COW.h>",
                "#include <mutex>",
            )
        )

    def cpp_helpers(self) -> str:
        return _VIEWS.cpp_iterator_view(_CFG.ITERATION_DIMS)

    def _checks(self) -> str:
        common = (
            _CFG.pointwise_aot_arch_check()
            + """
if (!self.is_cuda() || self.scalar_type() != at::kFloat || self.layout() != at::kStrided ||
    self._is_zerotensor() ||
    (generator.has_value() && generator->defined() && !generator->device().is_cuda()) ||
    reinterpret_cast<uintptr_t>(self.const_data_ptr()) % 4) return false;
"""
        )
        if self.kind == "uniform":
            return (
                common
                + """
const double limit = std::numeric_limits<float>::max();
if (!(from >= -limit && from <= to && to <= limit && to - from <= limit)) return false;
"""
            )
        return common + "if (!(std >= 0.0)) return false;\n"

    def cpp_covers(self) -> str:
        return (
            self._checks()
            + "return at::has_internal_overlap(self) != at::MemOverlap::Yes;"
        )

    def cpp_dispatch_prelude(self) -> str:
        return (
            self._checks()
            + "at::assert_no_internal_overlap(self);\n"
            + "if (!self.numel()) { aot_result = self; return true; }\n"
            + "auto output = self.is_neg() ? at::empty_like(self) : self;\n"
            + "auto iterator = at::TensorIterator::borrowing_nullary_op(output);\n"
            + "const bool strided = !iterator.is_contiguous();\n"
            + "const bool capture = c10::cuda::currentStreamCaptureStatusMayInitCtx() == c10::cuda::CaptureStatus::Active;"
        )

    def cpp_dispatch(self, spec: dict[str, Any]) -> str:
        return ("capture" if spec["capture"] else "!capture") + (
            " && strided" if spec.get("strided", False) else " && !strided"
        )

    def cpp_launch(self, spec: dict[str, Any], launch_fn: str) -> str:
        if self.kind == "uniform":
            params = "const float b = float(from), c = float(to), a = c - b;"
        else:
            params = "const float a = float(std), b = float(mean), c = 0;"
        return f"""
auto* gen = at::get_generator_or_default<at::CUDAGeneratorImpl>(generator,
    at::cuda::detail::getDefaultCUDAGenerator(self.get_device()));
if (!iterator.can_use_32bit_indexing()) {{
  const int64_t grid = std::min<int64_t>((iterator.numel() + {_CFG.RNG_BLOCK - 1}) / {_CFG.RNG_BLOCK},
      _naot_props->multiProcessorCount * (_naot_props->maxThreadsPerMultiProcessor / {_CFG.RNG_BLOCK}));
  const uint64_t increment = uint64_t((iterator.numel() - 1) / (grid * {_CFG.RNG_BLOCK * 4}) + 1) * 4;
  std::lock_guard<std::mutex> lock(gen->mutex_);
  gen->philox_cuda_state(increment);
}}
for (auto& sub : iterator.with_32bit_indexing()) {{
const int64_t n = sub.numel();
auto target = cutedsl_aot_iteration_view(output, sub, 0, self.scalar_type());
if (!strided) target = target.as_strided({{n}}, {{1}});
const int32_t grid = std::min<int64_t>((n + {_CFG.RNG_BLOCK - 1}) / {_CFG.RNG_BLOCK},
    _naot_props->multiProcessorCount * (_naot_props->maxThreadsPerMultiProcessor / {_CFG.RNG_BLOCK}));
const int32_t iterations = (n - 1) / (int64_t(grid) * {_CFG.RNG_BLOCK * 4}) + 1;
at::PhiloxCudaState state;
{{
  std::lock_guard<std::mutex> lock(gen->mutex_);
  state = gen->philox_cuda_state(uint64_t(iterations) * 4);
}}
TORCH_INTERNAL_ASSERT(state.captured_ == capture);
auto options = at::TensorOptions().dtype(at::kLong).device(capture ? self.device() : at::Device(at::kCPU));
auto seed = at::from_blob(capture ? static_cast<void*>(state.seed_.ptr) : &state.seed_.val, {{1}}, options);
auto rng_offset = at::from_blob(capture ? static_cast<void*>(state.offset_.ptr) : &state.offset_.val, {{1}}, options);
{params}
{launch_fn}(target, seed, rng_offset,
    capture ? 0 : int64_t(state.seed_.val), capture ? 0 : int64_t(state.offset_.val),
    int64_t(state.offset_intragraph_), a, b, c, iterations, grid, int32_t(sub.ndim()), at::cuda::getCurrentCUDAStream());
}}
if (self.is_neg()) self.copy_(output);
aot_result = self;
"""


def declarations() -> list[Distribution]:
    return [Distribution("uniform"), Distribution("normal")]
