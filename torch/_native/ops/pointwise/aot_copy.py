from __future__ import annotations

from pathlib import Path
from typing import Any

from torchgen.native_aot_decl import load_by_path, NativeCoverage


_CFG = load_by_path(
    "copy_aot_config", str(Path(__file__).parents[2] / "cutedsl/config.py")
)
_META = load_by_path(
    "pointwise_export_metadata", str(Path(__file__).with_name("export_metadata.py"))
)


_VIEWS = load_by_path(
    "cutedsl_aot_views", str(Path(__file__).parents[2] / "cutedsl/iteration_spec.py")
)


class Copy(NativeCoverage):
    ATEN_OP = "copy_"
    DISPATCH_KEY = "CUDA"
    KERNEL_MODULE = "aot_kernels.py"
    STRUCTURED = False
    SPLITS_INPUTS = True
    ARCHS = _CFG.pointwise_aot_archs()
    LAYOUTS = _META.COPY_LAYOUTS
    LAYOUT_IDS: dict[str, int] = {name: i + 1 for i, name in enumerate(LAYOUTS)}

    def kernel_precompile_grid(self) -> list[dict[str, Any]]:
        return (
            [
                dict(
                    op=self.ATEN_OP,
                    word=word,
                    layout=layout,
                    full=full,
                    two_d=two_d,
                    **({"large": [False, True]} if layout == "payload" else {}),
                    eligible=True,
                )
                for word in dict.fromkeys(
                    size for _, size in _CFG.POINTWISE_AOT_DTYPES.values()
                )
                for layout, full, two_d in (
                    ("matrix", [False, True], False),
                    ("payload", [False, True], False),
                    ("vector", [False, True], [False, True]),
                    ("tma", True, False),
                )
            ]
            + [
                dict(
                    op=self.ATEN_OP,
                    word=size,
                    layout="convert",
                    src_dtype=src,
                    dst_dtype=dst,
                    eligible=True,
                )
                for src, (_, size) in _CFG.POINTWISE_AOT_DTYPES.items()
                for dst in _CFG.POINTWISE_AOT_DTYPES
                if src != dst
            ]
            + [
                dict(op=self.ATEN_OP, word=word, layout="generic", eligible=True)
                for word in (0, 2, 4)
            ]
            + [
                dict(
                    op=self.ATEN_OP,
                    word=word,
                    layout="dense",
                    full=full,
                    work_per_thread=work,
                    eligible=True,
                )
                for word in (2, 4)
                for full in (False, True)
                for work in (1, _CFG.COPY_DENSE_WORK_PER_THREAD)
            ]
        )

    def cpp_includes(self) -> str:
        return "#include <c10/util/env.h>\n#include <c10/core/impl/COW.h>\n#include <ATen/MemoryOverlap.h>\n#include <ATen/ExpandUtils.h>\n#include <ATen/TensorIterator.h>\n#include <vector>\n#include <array>\n#include <tuple>"

    def cpp_helpers(self) -> str:
        vector = _CFG.TRANSPOSE_VECTOR_MIN_BYTES
        tma = _CFG.TRANSPOSE_TMA_MIN_ELEMS
        layouts = self.LAYOUT_IDS
        types = " || ".join(
            f"src.scalar_type() == {ctype}"
            for ctype, _ in _CFG.POINTWISE_AOT_DTYPES.values()
        )
        return (
            _VIEWS.cpp_iterator_view(_CFG.ITERATION_DIMS)
            + f"""
struct TransposeAotMatch {{
  int layout=0, word=1, work_per_thread=1;
  bool full=false, large=false;
  int64_t outer=1, b=0, middle=1, a=0, inner=1;
}};
inline TransposeAotMatch transpose_aot_match(const at::Tensor& out, const at::Tensor& src, const cudaDeviceProp* props, at::TensorIterator& iterator) {{
  TransposeAotMatch p;
  if (!({types})) return p;
  if (!out.is_cuda() || src.device() != out.device() || out.layout() != at::kStrided ||
      src.layout() != at::kStrided || !out.is_contiguous() || src.is_contiguous() ||
      !src.is_non_overlapping_and_dense() ||
      out.sizes() != src.sizes() || out.scalar_type() != src.scalar_type() || src.dim() < 2 ||
      out.is_alias_of(src) || out.is_neg() || out.is_conj() || src.is_neg() || src.is_conj() ||
      out._is_zerotensor() || src._is_zerotensor() ||
      c10::impl::cow::is_cow_data_ptr(out.storage().data_ptr()) || src.numel() == 0) return p;
  const auto item = src.element_size();
  p.word = item;
  if (src.numel() > INT32_MAX) return p;
  if (src.dim() == 2 && src.stride(0) == 1 && src.stride(1) == src.size(0)) {{
    p.b = src.size(0); p.a = src.size(1);
  }} else {{
    iterator = at::TensorIteratorConfig().set_check_mem_overlap(false).resize_outputs(false)
        .check_all_same_dtype(false).check_all_same_device(false).add_output(out).add_const_input(src).build();
    const auto& iter = iterator;
    const auto shape = iter.shape();
    std::vector<int64_t> order(iter.ndim());
    for (int d = 0; d < iter.ndim(); ++d) order[d] = d;
    std::sort(order.begin(), order.end(), [&](int x, int y) {{ return iter.strides(1)[x] < iter.strides(1)[y]; }});
    int first = -1, second = -1;
    for (int d = 0; d < iter.ndim(); ++d) {{
      if (order[d] != d) {{ if (first < 0) first = d; else if (second < 0) second = d; else return p; }}
    }}
    if (first < 0 || second < 0 || order[first] != second || order[second] != first) return p;
    p.a = shape[first]; p.b = shape[second];
    for (int d = 0; d < first; ++d) p.inner *= shape[d];
    for (int d = first + 1; d < second; ++d) p.middle *= shape[d];
    for (int d = second + 1; d < iter.ndim(); ++d) p.outer *= shape[d];
  }}
  if (p.inner != 1) {{
    p.full = p.inner % (16 / item) == 0 &&
        (reinterpret_cast<uintptr_t>(out.const_data_ptr()) | reinterpret_cast<uintptr_t>(src.const_data_ptr())) % 16 == 0;
    p.large = p.inner / (p.full ? 16 / item : 1) > {_CFG.TRANSPOSE_PAYLOAD_CHUNK};
    p.layout = {layouts["payload"]}; return p;
  }}
  const auto tile = {_CFG.TRANSPOSE_TILE};
  if (p.outer * p.middle > {_CFG.TRANSPOSE_GRID_LIMIT}) return p;
  const bool aligned = reinterpret_cast<uintptr_t>(out.const_data_ptr()) % 16 == 0 &&
      reinterpret_cast<uintptr_t>(src.const_data_ptr()) % 16 == 0;
  const bool tiled = aligned && p.a % (16 / p.word) == 0 && p.b % (16 / p.word) == 0;
  const auto bytes = p.a * p.b * item;
  const bool vec = tiled && bytes >= (p.word == 2 ? {vector[2]} : {vector[4]});
  const bool use_tma = tiled && p.outer * p.middle > 1 && props->major == 10 &&
      p.outer * p.middle * p.a * p.b >= (p.word == 2 ? {tma[2]} : {tma[4]});
  if (((use_tma ? p.a : p.b) + tile - 1) / tile > {_CFG.TRANSPOSE_GRID_LIMIT}) return p;
  const int view_word = !use_tma && vec ? 4 : p.word;
  if (src.storage_offset() * item % view_word || out.storage_offset() * item % view_word) return p;
  const int pack = vec ? 4 / p.word : 1;
  const int actual_tile = vec && p.word < 4 ? {_CFG.TRANSPOSE_PACKED_TILE} : tile;
  p.full = aligned && p.a % (actual_tile * pack) == 0 && p.b % (actual_tile * pack) == 0;
  p.layout = use_tma ? {layouts["tma"]} : vec ? {layouts["vector"]} : {layouts["matrix"]};
  if (use_tma) p.full = true;
  return p;
}}
inline at::Tensor transpose_aot_words(const at::Tensor& t, int word) {{
  const auto dtype = word == 2 ? at::kUInt16 : at::kUInt32;
  auto view = at::empty({{0}}, t.options().dtype(dtype));
  return view.set_(t.storage(), t.storage_offset() * t.element_size() / word,
      {{t.numel() * t.element_size() / word}}, {{1}});
}}
"""
        )

    def _checks(self) -> str:
        types = " || ".join(
            f"self.scalar_type() == {ctype}"
            for ctype, _ in _CFG.POINTWISE_AOT_DTYPES.values()
        )
        inputs = " || ".join(
            f"src.scalar_type() == {ctype}"
            for ctype, _ in _CFG.POINTWISE_AOT_DTYPES.values()
        )
        return (
            _CFG.pointwise_aot_arch_check()
            + f"""
if (!self.is_cuda() || src.device() != self.device() || self.layout() != at::kStrided ||
    src.layout() != at::kStrided || !({types}) || !({inputs}) || self._is_zerotensor()) return false;
const bool same_data = self.is_alias_of(src) && self.storage_offset() == src.storage_offset() &&
    self.sizes() == src.sizes() && self.strides() == src.strides() && self.scalar_type() == src.scalar_type() &&
    self.is_neg() == src.is_neg() && self.is_conj() == src.is_conj();
if (!src._is_zerotensor()) {{
  if (!same_data) {{ at::assert_no_internal_overlap(self); at::assert_no_partial_overlap(self, src); }}
  if (at::IntArrayRef(at::infer_size(self.sizes(), src.sizes())) != self.sizes()) return false;
}}
"""
        )

    def cpp_covers(self) -> str:
        return (
            "try {\n"
            + self._checks()
            + "return true;\n} catch (const c10::Error&) { return false; }"
        )

    def cpp_dispatch_prelude(self) -> str:
        return (
            self._checks()
            + f"""
if (same_data || !self.numel()) {{ aot_result = self; return true; }}
at::TensorIterator iterator;
auto p = transpose_aot_match(self, src, _naot_props, iterator);
if (!p.layout) {{
  p.word = !src._is_zerotensor() && src.scalar_type() == self.scalar_type() ? self.element_size() : 0;
  p.layout = {self.LAYOUT_IDS["generic"]};
  p.full = !src._is_zerotensor() && (reinterpret_cast<uintptr_t>(src.const_data_ptr()) |
      reinterpret_cast<uintptr_t>(self.const_data_ptr())) % 16 == 0;
  const bool convert = !p.word && p.full && !src.is_neg() && !self.is_neg();
  const bool dense = (p.word || convert) && self.is_contiguous() && src.is_contiguous() && self.numel() == src.numel();
  if (!dense && !iterator.ntensors()) {{
    iterator = at::TensorIteratorConfig().add_output(self).add_const_input(src._is_zerotensor() ? self : src)
        .resize_outputs(false).check_all_same_dtype(false).set_check_mem_overlap(!src._is_zerotensor()).build();
  }}
  if ((p.word || convert) && (dense || iterator.is_contiguous())) {{
    p.layout = convert ? {self.LAYOUT_IDS["convert"]} : {self.LAYOUT_IDS["dense"]};
    const double fill = _naot_props->multiProcessorCount * _naot_props->maxThreadsPerMultiProcessor / double({_CFG.POINTWISE_REFERENCE_LANES});
    p.work_per_thread = self.nbytes() >= {_CFG.COPY_DENSE_MIN_BYTES} * fill ? {_CFG.COPY_DENSE_WORK_PER_THREAD} : 1;
  }}
}}
"""
        )

    def cpp_dispatch(self, spec: dict[str, Any]) -> str:
        mode = self.LAYOUT_IDS[spec["layout"]]
        if spec["layout"] == "convert":
            src, dst = (
                _CFG.POINTWISE_AOT_DTYPES[spec[key]][0]
                for key in ("src_dtype", "dst_dtype")
            )
            return f"p.layout == {mode} && src.scalar_type() == {src} && self.scalar_type() == {dst}"
        if spec["layout"] == "generic":
            return f"p.layout == {mode} && p.word == {spec['word']}"
        if spec["layout"] == "dense":
            return f"p.layout == {mode} && p.word == {spec['word']} && p.full == {str(spec['full']).lower()} && p.work_per_thread == {spec['work_per_thread']}"
        match = f"p.layout == {mode} && p.word == {spec['word']} && p.full == {str(spec['full']).lower()}"
        if spec["layout"] == "payload":
            match += f" && p.large == {str(spec['large']).lower()}"
        if spec["layout"] == "vector":
            match += f" && ((p.outer == 1 && p.middle == 1) == {str(spec.get('two_d', False)).lower()})"
        return match

    def cpp_launch(self, spec: dict[str, Any], launch_fn: str) -> str:
        if spec["layout"] in ("dense", "convert"):
            word = spec["word"]
            if spec["layout"] == "convert":
                word = max(word, _CFG.POINTWISE_AOT_DTYPES[spec["dst_dtype"]][1])
            return f"""
const float mask = float((src.is_neg() != self.is_neg()) ? uint64_t(1) << {word * 8 - 1} : 0);
const int64_t chunk_size = (int64_t(INT32_MAX) / 16) * (16 / {word});
if (self.numel() <= chunk_size) {{
  {launch_fn}(src, self, int32_t(self.numel()), mask, at::cuda::getCurrentCUDAStream());
}} else {{
  for (int64_t offset = 0; offset < self.numel(); offset += chunk_size) {{
    const int64_t count = std::min(chunk_size, self.numel() - offset);
    {launch_fn}(src.as_strided({{count}}, {{1}}, src.storage_offset() + offset),
        self.as_strided({{count}}, {{1}}, self.storage_offset() + offset),
        int32_t(count), mask, at::cuda::getCurrentCUDAStream());
  }}
}}
aot_result = self;
"""
        if spec["layout"] == "generic":
            word = spec["word"]
            dtype = (
                "tensor.scalar_type()"
                if word == 0
                else "at::kUInt16"
                if word == 2
                else "at::kUInt32"
            )
            mask = (
                f"float(negate ? uint64_t(1) << {word * 8 - 1} : 0)"
                if word
                else "float(negate)"
            )
            return f"""
if (!cutedsl_aot_offset_dims_ok(iterator)) return false;
std::vector<std::tuple<at::Tensor, at::Tensor, int32_t>> views;
for (auto& sub : iterator.with_32bit_indexing()) {{
  auto view = [&](const at::Tensor& tensor, int operand) {{
    return cutedsl_aot_iteration_view(tensor, sub, operand, {dtype});
  }};
  views.push_back({{view(src._is_zerotensor() ? self : src, 1), view(self, 0), int32_t(sub.ndim())}});
}}
const bool negate = (src.is_neg() && !src._is_zerotensor()) != self.is_neg();
for (const auto& view : views) {{
  {launch_fn}(std::get<0>(view), std::get<0>(view), std::get<0>(view), std::get<1>(view), {mask}, int64_t(0), int32_t(0),
      int32_t(src._is_zerotensor() ? 2 : src.scalar_type() == at::kBFloat16), 0, 0,
      int32_t(self.scalar_type() == at::kBFloat16), std::get<2>(view), at::cuda::getCurrentCUDAStream());
}}
aot_result = self;
"""
        word = spec["word"]
        if spec["layout"] == "payload":
            return f"{launch_fn}(transpose_aot_words(src, {word}), transpose_aot_words(self, {word}), p.b, p.middle, p.a, p.inner, src.numel(), at::cuda::getCurrentCUDAStream());\naot_result = self;"
        vector = spec["layout"] == "vector"
        setup = "auto a = p.a, b = p.b;\n"
        if vector:
            lanes = 4 // word
            setup += f"a /= {lanes}; b /= {lanes};\n"
            source = f"{{a * {lanes} * p.middle * b, 1, b, {lanes} * p.middle * b, p.middle * b}}"
            target = f"{{b * {lanes} * p.middle * a, {lanes} * p.middle * a, a, 1, p.middle * a}}"
            shape = f"{{p.outer, b, p.middle, a, {lanes}}}"
            word = 4
        else:
            source = "{a * p.middle * b, 1, b, p.middle * b, 1}"
            target = "{b * p.middle * a, p.middle * a, a, 1, 1}"
            shape = "{p.outer, b, p.middle, a, 1}"
        return (
            setup
            + f"auto input = transpose_aot_words(src, {word}).as_strided({shape}, {source});\nauto output = transpose_aot_words(self, {word}).as_strided({shape}, {target});\n{launch_fn}(input, output, at::cuda::getCurrentCUDAStream());\naot_result = self;"
        )
