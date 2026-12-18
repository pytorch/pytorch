from __future__ import annotations

from functools import cache
from pathlib import Path
from typing import Any, cast, Literal, TYPE_CHECKING

from torchgen.native_aot_decl import load_by_path, NativeCoverage


if TYPE_CHECKING:
    from torchgen.model import FunctionSchema, NativeFunction


_CFG = load_by_path(
    "pointwise_aot_config", str(Path(__file__).parents[2] / "cutedsl/config.py")
)
_META = load_by_path(
    "pointwise_export_metadata", str(Path(__file__).with_name("export_metadata.py"))
)
_DTYPES = _CFG.POINTWISE_AOT_DTYPES
_UNSTRUCTURED = {"abs", "deg2rad", "rad2deg", "angle", "rsub.Tensor"}
_SCALAR_OPS = {"add.Tensor", "sub.Tensor", "mul.Tensor", "div.Tensor"}


@cache
def _schema(op: str) -> FunctionSchema:
    from tools.native_aot.gen_aot_lib import _native_function

    return cast("NativeFunction", _native_function(op, structured=False)).func


_VIEWS = load_by_path(
    "cutedsl_aot_views", str(Path(__file__).parents[2] / "cutedsl/iteration_spec.py")
)


class Arithmetic(NativeCoverage):
    DISPATCH_KEY = "CUDA"
    KERNEL_MODULE = "aot_kernels.py"
    SPLITS_INPUTS = True
    ARCHS = _CFG.pointwise_aot_archs()

    def __init__(self, op: str, nin: int) -> None:
        self.ATEN_OP: str = op
        self.nin: int = nin
        self.STRUCTURED: bool = op not in _UNSTRUCTURED
        self.EXACT: bool = op == "round"

    def _presets(
        self, dtype: str, *, scalar: bool = False, host: bool = False
    ) -> tuple[tuple[int, int, int], ...]:
        bits = _DTYPES[dtype][1] * 8
        # CPU-denominator division launches multiplication by the reciprocal.
        op = "mul" if host and self.ATEN_OP == "div.Tensor" else self.ATEN_OP
        return _CFG.pointwise_presets(
            op, max(bits, 32), bits, 1 if scalar else self.nin, dtype=dtype
        )

    def kernel_precompile_grid(self) -> list[dict[str, Any]]:
        common: dict[str, Any] = {
            "op": self.ATEN_OP,
            "dtype": list(_DTYPES),
            "eligible": True,
        }
        grid: list[dict[str, Any]] = [
            dict(
                common,
                dtype=dtype,
                layout="dense",
                work_per_thread=work_per_thread,
                vec_bits=bits,
                transpose=0,
            )
            for dtype in _DTYPES
            for work_per_thread, bits in dict.fromkeys(
                (e, b) for _, e, b in self._presets(dtype)
            )
        ]
        if self.ATEN_OP == "add.Tensor":
            grid += [
                dict(spec, bf16_input=[0, 1])
                for spec in grid
                if spec["layout"] == "dense" and spec["dtype"] == "float32"
            ]
        if self.ATEN_OP in _SCALAR_OPS:
            grid += [
                dict(
                    common,
                    dtype=dtype,
                    layout="scalar",
                    scalar=index,
                    host=host,
                    work_per_thread=work,
                    vec_bits=bits,
                    transpose=0,
                )
                for dtype in _DTYPES
                for index in range(2)
                for host in ((False, True) if index == 1 else (False,))
                for work, bits in dict.fromkeys(
                    (w, b) for _, w, b in self._presets(dtype, scalar=True, host=host)
                )
            ]
        if self.ATEN_OP != "rsub.Tensor":
            for shape in range(len(_CFG.POINTWISE_TMA_SHAPES) + 1):
                first = int(
                    shape > 0
                    and _CFG.POINTWISE_TMA_SHAPES[shape - 1][0]
                    * _CFG.POINTWISE_TMA_SHAPES[shape - 1][1]
                    < _CFG.POINTWISE_PADDED_TMA_MIN
                )
                grid.append(
                    dict(
                        common,
                        dtype=[
                            dtype
                            for dtype in _DTYPES
                            if not (
                                shape
                                and self.ATEN_OP == "pow.Tensor_Tensor"
                                and dtype == "bfloat16"
                            )
                        ],
                        layout="tma",
                        work_per_thread=1,
                        vec_bits=128,
                        transpose=[
                            mask
                            for mask in range(first, 1 << self.nin)
                            if self.STRUCTURED or not (mask & 1)
                        ],
                        shape=shape,
                    )
                )
        grid.append(dict(common, layout="generic"))
        return grid

    def cpp_includes(self) -> str:
        return "#include <c10/util/env.h>\n#include <c10/util/bit_cast.h>\n#include <ATen/MemoryOverlap.h>\n#include <cmath>\n#include <initializer_list>\n#include <vector>\n#include <optional>\n#include <c10/core/impl/COW.h>\n#include <ATen/TensorIterator.h>\n#include <ATen/native/CanUse32BitIndexMath.h>\n#include <ATen/native/TypeProperties.h>\n#include <ATen/ops/empty_strided.h>"

    def cpp_helpers(self) -> str:
        shapes = "\n".join(
            f"  if (rows == {r} && cols == {c}) m.shape = {i + 1};"
            for i, (r, c) in enumerate(_CFG.POINTWISE_TMA_SHAPES)
        )
        return (
            _VIEWS.cpp_iterator_view(_CFG.ITERATION_DIMS)
            + f"""
struct PointwiseAotMatch {{
  enum Layout {{ Unmatched, Dense, Tma, Scalar, MixedDense }} layout = Unmatched;
  int work_per_thread=1, vec_bits=128, transpose=0, shape=0, scalar=0;
  bool host=false;
}};
struct PointwiseAotPreset {{ at::ScalarType dtype; int64_t min_n; int work_per_thread, vec_bits; }};
template <typename T> inline T pointwise_aot_scalar(const at::Tensor& t) {{
  return c10::fetch_and_cast<T>(t.scalar_type(), t.const_data_ptr());
}}
struct PointwiseAotScalar {{ int64_t bits; int32_t kind; }};
inline PointwiseAotScalar pointwise_aot_scalar_args(const at::Tensor& t, bool reciprocal=false) {{
  if (reciprocal || at::isFloatingType(t.scalar_type())) {{
    const double value = reciprocal ? double(float(1.0 / pointwise_aot_scalar<double>(t))) : pointwise_aot_scalar<double>(t);
    return {{c10::bit_cast<int64_t>(value), 0}};
  }}
  if (t.scalar_type() == at::kUInt64) return {{c10::bit_cast<int64_t>(pointwise_aot_scalar<uint64_t>(t)), 2}};
  return {{pointwise_aot_scalar<int64_t>(t), 1}};
}}
inline PointwiseAotMatch pointwise_aot_match(
    std::initializer_list<const at::Tensor*> ins, const at::Tensor* out,
    const cudaDeviceProp* props, std::initializer_list<PointwiseAotPreset> presets,
    std::initializer_list<PointwiseAotPreset> scalar_presets = {{}}, bool splitting=false, bool chosen_tma=false, bool mixed=false) {{
  const auto& ref = **ins.begin();
  PointwiseAotMatch m;
  if (scalar_presets.size() && ins.size() == 2) {{
    const auto& other = **(ins.begin() + 1);
    if (ref.dim() == 0 || other.dim() == 0) {{
      const int index = ref.dim() == 0 ? 0 : 1;
      const auto& scalar = **(ins.begin() + index);
      const auto& vector = **(ins.begin() + 1 - index);
      const auto dtype = scalar.scalar_type();
      if (vector.dim() == 0 || scalar.layout() != at::kStrided || scalar.is_neg() || scalar.is_conj()) return m;
      if (scalar.is_cpu()) {{
        if (index == 0) return m;
        if (!(dtype == at::kHalf || dtype == at::kBFloat16 || dtype == at::kFloat ||
              dtype == at::kDouble || dtype == at::kInt || dtype == at::kLong)) return m;
      }} else if (scalar.device() != vector.device() || dtype != vector.scalar_type() || scalar._is_zerotensor()) return m;
      if (out && out->is_alias_of(scalar) && at::get_overlap_status(*out, scalar) != at::MemOverlapStatus::No) return m;
      m = pointwise_aot_match({{&vector}}, out, props, scalar_presets);
      m.layout = m.layout == PointwiseAotMatch::Dense ? PointwiseAotMatch::Scalar : PointwiseAotMatch::Unmatched;
      m.scalar = index; m.host = scalar.is_cpu();
      return m;
    }}
  }}
  if (!ref.is_cuda() || ref.layout() != at::kStrided) return m;
  const auto n = ref.numel();
  if (n == 0 || (!splitting && n >= std::numeric_limits<int32_t>::max())) return m;
  const auto dtype = mixed ? at::kFloat : ref.scalar_type();
  if (out && (out->sizes() != ref.sizes() || out->scalar_type() != dtype ||
      out->device() != ref.device() || out->is_neg() || out->is_conj() || out->_is_zerotensor() ||
      c10::impl::cow::is_cow_data_ptr(out->storage().data_ptr()))) return m;
  bool dense = ref.is_non_overlapping_and_dense();
  if (out) dense = dense && out->is_non_overlapping_and_dense() && out->strides() == ref.strides();
  for (const auto* t : ins) {{
    if (t->layout() != at::kStrided || t->device() != ref.device() ||
        t->sizes() != ref.sizes() || (!mixed && t->scalar_type() != dtype) ||
        t->is_neg() || t->is_conj() || t->_is_zerotensor() ||
        reinterpret_cast<uintptr_t>(t->const_data_ptr()) % 16) return m;
    dense = dense && t->is_non_overlapping_and_dense() && t->strides() == ref.strides();
    if (out && out->is_alias_of(*t) && at::get_overlap_status(*out, *t) != at::MemOverlapStatus::No &&
        !(out->scalar_type() == t->scalar_type() && out->const_data_ptr() == t->const_data_ptr() && out->strides() == t->strides())) return m;
  }}
  if (out && reinterpret_cast<uintptr_t>(out->const_data_ptr()) % 16) return m;
  if (dense) {{
    const auto bits = c10::elementSize(dtype) * 8;
    const double fill = props->multiProcessorCount * props->maxThreadsPerMultiProcessor / double({_CFG.POINTWISE_REFERENCE_LANES});
    for (const auto& p : presets) if (p.dtype == dtype && n >= p.min_n * fill) {{
      m.work_per_thread = p.work_per_thread; m.vec_bits = p.vec_bits;
    }}
    if (n % (m.vec_bits / bits) == 0) m.layout = mixed ? PointwiseAotMatch::MixedDense : PointwiseAotMatch::Dense;
    return m;
  }}
  if (mixed || ref.dim() != 2 || (out ? !out->is_contiguous() : ref.stride(1) != 1)) return m;
  if (out) for (const auto* t : ins) if (out->is_alias_of(*t)) return m;
  const auto rows = ref.size(0), cols = ref.size(1), width = ref.element_size();
{shapes}
  if (rows % {_CFG.TMA_TILE} || cols % {_CFG.TMA_TILE}) return m;
  int index = 0, transposed = 0;
  for (const auto* t : ins) {{
    if (!splitting && !at::native::canUse32BitIndexMath(*t)) return m;
    const bool trans = t->stride(0) == 1 && t->stride(1) >= rows;
    if (!trans && !(t->stride(1) == 1 && t->stride(0) >= cols)) return m;
    const auto pitch = trans ? t->stride(1) : t->stride(0);
    if ((pitch * width) % 16 || reinterpret_cast<uintptr_t>(t->const_data_ptr()) % (trans ? 128 : 16)) return m;
    if (trans) {{ m.transpose |= 1 << index; ++transposed; }}
    ++index;
  }}
  if (!chosen_tma && transposed == 0 && !m.shape && n < {_CFG.POINTWISE_PADDED_TMA_MIN}) return m;
  if (transposed == 0 && n < {_CFG.POINTWISE_PADDED_TMA_MIN}) m.shape = 0;
  const bool rows_first = transposed > int(ins.size()) - transposed + 1;
  const auto groups = (cols + {_CFG.TMA_TILE * _CFG.TMA_STAGES - 1}) / {_CFG.TMA_TILE * _CFG.TMA_STAGES};
  if (!splitting && (rows_first ? groups : rows / {_CFG.TMA_TILE}) > 65535) return m;
  const auto smem = ins.size() * ({_CFG.TMA_STAGES * _CFG.TMA_TILE**2} * width + {_CFG.TMA_SMEM_ALIGNMENT}) + {_CFG.TMA_STAGES * 8};
  if (smem <= props->sharedMemPerBlockOptin) m.layout = PointwiseAotMatch::Tma;
  return m;
}}
struct PointwiseAotChunk {{ std::vector<at::Tensor> inputs; at::Tensor output; }};
struct PointwiseAotPlan {{ PointwiseAotMatch match; std::vector<PointwiseAotChunk> chunks; }};
inline PointwiseAotPlan pointwise_aot_plan(
    std::initializer_list<const at::Tensor*> ins, const at::Tensor* out,
    const cudaDeviceProp* props, std::initializer_list<PointwiseAotPreset> presets,
    std::initializer_list<PointwiseAotPreset> scalar_presets = {{}}, bool mixed_add=false) {{
  PointwiseAotPlan plan;
  const auto& ref = **ins.begin();
  bool mixed = false;
  if (mixed_add) {{
    const auto& rhs = **(ins.begin() + 1);
    mixed = ref.dim() && rhs.dim() &&
        ((ref.scalar_type() == at::kFloat && rhs.scalar_type() == at::kBFloat16) ||
         (ref.scalar_type() == at::kBFloat16 && rhs.scalar_type() == at::kFloat));
  }}
  plan.match = pointwise_aot_match(ins, out, props, presets, scalar_presets, true, false, mixed);
  if (!plan.match.layout) return plan;
  const auto& dst = out ? *out : ref;
  if (plan.match.layout == PointwiseAotMatch::Scalar) return plan;
  bool small = ref.numel() < std::numeric_limits<int32_t>::max();
  for (const auto* t : ins) small = small && at::native::canUse32BitIndexMath(*t, std::numeric_limits<int32_t>::max() / t->element_size());
  small = small && at::native::canUse32BitIndexMath(dst, std::numeric_limits<int32_t>::max() / dst.element_size());
  if (small) {{
    plan.match = pointwise_aot_match(ins, out, props, presets, scalar_presets, false, false, mixed);
    return plan;
  }}
  const bool dense = plan.match.layout == PointwiseAotMatch::Dense || plan.match.layout == PointwiseAotMatch::MixedDense;
  const auto unit = dense ? 16 / (mixed ? 2 : ref.element_size()) : {_CFG.TMA_TILE};
  auto unit_view = [&](const at::Tensor& t) {{
    return dense ? t.as_strided({{t.numel() / unit}}, {{unit}})
        : t.as_strided({{t.size(0) / unit, t.size(1) / unit}}, {{t.stride(0) * unit, t.stride(1) * unit}});
  }};
  at::TensorIteratorConfig cfg;
  cfg.set_check_mem_overlap(false).check_all_same_dtype(false).enforce_linear_iteration(true);
  for (const auto* t : ins) cfg.add_owned_const_input(unit_view(*t));
  cfg.add_owned_const_input(unit_view(dst));
  auto iterator = cfg.build();
  auto append = [&](const std::vector<int64_t>& shape, const std::vector<int64_t>& offsets) {{
    PointwiseAotChunk chunk;
    int i = 0;
    for (const auto* t : ins) {{
      chunk.inputs.push_back(t->as_strided(shape, dense ? std::vector<int64_t>{{1}} : t->strides().vec(),
          t->storage_offset() + offsets[i++]));
    }}
    chunk.output = dst.as_strided(shape, dense ? std::vector<int64_t>{{1}} : dst.strides().vec(),
        dst.storage_offset() + offsets[i]);
    const auto* target = out ? &chunk.output : nullptr;
    PointwiseAotMatch match;
    const auto preset = PointwiseAotPreset{{mixed ? at::kFloat : ref.scalar_type(), 0, plan.match.work_per_thread, plan.match.vec_bits}};
    if (ins.size() == 1) match = pointwise_aot_match({{&chunk.inputs[0]}}, target, props, {{preset}}, {{}}, false, true);
    else if (ins.size() == 2) match = pointwise_aot_match({{&chunk.inputs[0], &chunk.inputs[1]}}, target, props, {{preset}}, {{}}, false, true, mixed);
    else match = pointwise_aot_match({{&chunk.inputs[0], &chunk.inputs[1], &chunk.inputs[2]}}, target, props, {{preset}}, {{}}, false, true);
    if (match.layout != plan.match.layout || match.transpose != plan.match.transpose) return false;
    plan.chunks.push_back(std::move(chunk));
    return true;
  }};
  for (auto& sub : iterator.with_32bit_indexing()) {{
    if (!dense && sub.ndim() != 2) return PointwiseAotPlan{{}};
    std::vector<int64_t> shape(sub.shape().rbegin(), sub.shape().rend()), offsets;
    for (auto& size : shape) size *= unit;
    for (int i = 0; i < sub.ntensors(); ++i) {{
      offsets.push_back((static_cast<const char*>(sub.data_ptr(i)) -
          static_cast<const char*>(sub.tensor(i).const_data_ptr())) / sub.tensor(i).element_size());
    }}
    if (!append(shape, offsets)) return PointwiseAotPlan{{}};
  }}
  if (dense && ref.numel() % unit) {{
    const auto start = ref.numel() - ref.numel() % unit;
    if (!append({{ref.numel() % unit}}, std::vector<int64_t>(ins.size() + 1, start))) return PointwiseAotPlan{{}};
  }}
  if (!dense) plan.match.shape = 0;
  return plan;
}}
inline at::ScalarType pointwise_aot_common(std::initializer_list<const at::Tensor*> ins) {{
  at::native::ResultTypeState state;
  for (const auto* t : ins) state = at::native::update_result_type_state(*t, state);
  return at::native::result_type(state);
}}
inline std::optional<at::TensorIterator> pointwise_aot_generic(
    std::initializer_list<const at::Tensor*> ins, const at::Tensor* out, at::ScalarType common, bool metadata_only=false) {{
  const at::Tensor* device_ref = nullptr;
  for (const auto* t : ins) if (t->is_cuda()) {{ device_ref = t; break; }}
  if (!device_ref) return std::nullopt;
  const auto& ref = *device_ref;
  int cpu_scalars = 0;
  if (common != at::kFloat && common != at::kBFloat16) return std::nullopt;
  for (const auto* t : ins) {{
    const bool host = t->is_cpu() && t->dim() == 0;
    if (host && ++cpu_scalars > 1) return std::nullopt;
    if (t->layout() != at::kStrided) return std::nullopt;
    if (host) {{
      if (!at::isFloatingType(t->scalar_type()) && !at::isIntegralType(t->scalar_type(), true)) return std::nullopt;
    }} else if (t->device() != ref.device() ||
        (t->scalar_type() != at::kFloat && t->scalar_type() != at::kBFloat16) ||
        ( !t->_is_zerotensor() && reinterpret_cast<uintptr_t>(t->const_data_ptr()) % 2)) return std::nullopt;
  }}
  if (out) {{
    if (out->device() != ref.device() || out->layout() != at::kStrided ||
        (out->scalar_type() != at::kFloat && out->scalar_type() != at::kBFloat16) ||
        out->_is_zerotensor() ||
        reinterpret_cast<uintptr_t>(out->const_data_ptr()) % 2 ||
        at::has_internal_overlap(*out) == at::MemOverlap::Yes) return std::nullopt;
  }}
  try {{
    // Supplied outputs permit native overlap checks without allocation or dtype casts.
    if (out) {{
      at::assert_no_internal_overlap(*out);
      for (const auto* t : ins) at::assert_no_partial_overlap(*out, *t);
    }}
    const bool meta = metadata_only || !out;
    at::Tensor output = !out ? at::Tensor() : meta ?
        at::empty_strided(out->sizes(), out->strides(), out->options().device(at::kMeta)) : *out;
    auto config = at::TensorIteratorConfig();
    config.add_owned_output(output).check_all_same_dtype(false).check_all_same_device(false)
        .allow_cpu_scalars(true).set_check_mem_overlap(true).resize_outputs(false)
        .declare_static_dtype(common).declare_static_device(meta ? at::Device(at::kMeta) : out->device());
    for (const auto* t : ins) config.add_owned_const_input(meta ?
        at::empty_strided(t->sizes(), t->strides(), t->options().device(at::kMeta)) :
        t->_is_zerotensor() ? t->clone() : t->resolve_conj().resolve_neg());
    auto iter = config.build();
    return iter;
  }} catch (const c10::Error&) {{
    return std::nullopt;
  }}
}}
inline std::vector<PointwiseAotChunk> pointwise_aot_generic_chunks(
    at::TensorIterator& iterator, std::initializer_list<const at::Tensor*> ins,
    const at::Tensor* out) {{
  std::vector<PointwiseAotChunk> chunks;
  try {{
    for (auto& sub : iterator.with_32bit_indexing()) {{
      const at::DimVector shape(sub.shape().begin(), sub.shape().end());
      auto view = [&](const at::Tensor& tensor, int operand) {{
        if (tensor.is_cpu() && tensor.dim() == 0) return tensor;
        at::DimVector strides;
        for (const auto stride : sub.strides(operand)) strides.push_back(stride / tensor.element_size());
        int64_t offset = 0;
        if (sub.is_meta()) {{
          for (const auto d : c10::irange(sub.ndim())) offset += sub.view_offsets()[d] * sub.strides(operand)[d];
        }} else {{
          offset = reinterpret_cast<intptr_t>(sub.data_ptr(operand)) -
              reinterpret_cast<intptr_t>(sub.tensor(operand).const_data_ptr());
        }}
        offset /= tensor.element_size();
        return tensor.as_strided(shape, strides, tensor.storage_offset() + offset).squeeze();
      }};
      PointwiseAotChunk chunk;
      chunk.output = view(out ? *out : iterator.output(), 0);
      int operand = 1;
      for (const auto* tensor : ins) {{
        const auto& prepared = sub.tensor(operand);
        chunk.inputs.push_back(view(prepared.is_meta() ? *tensor : prepared, operand++));
      }}
      auto config = at::TensorIteratorConfig();
      config.add_owned_output(chunk.output).resize_outputs(false)
          .check_all_same_dtype(false).check_all_same_device(false).set_check_mem_overlap(false);
      for (const auto& tensor : chunk.inputs) config.add_owned_const_input(tensor);
      const auto launch = config.build();
      if (launch.ndim() > 32 || !launch.can_use_32bit_indexing()) return {{}};
      chunks.push_back(std::move(chunk));
    }}
  }} catch (const c10::Error&) {{
    return {{}};
  }}
  return chunks;
}}
"""
        )

    def _argument_names(self, kind: Literal["Tensor", "Scalar"]) -> list[str]:
        from torchgen.model import BaseTy, BaseType

        expected = BaseType(BaseTy[kind])
        return [
            arg.name
            for arg in _schema(self.ATEN_OP).arguments.flat_all
            if arg.type == expected
        ]

    def _plan_call(self, out: str) -> str:
        inputs = ", ".join("&" + n for n in self._argument_names("Tensor"))

        def table(*, scalar: bool = False, host: bool = False) -> str:
            entries = ", ".join(
                f"{{{ctype}, {n}, {w}, {b}}}"
                for dtype, (ctype, _) in _DTYPES.items()
                for n, w, b in self._presets(dtype, scalar=scalar, host=host)
            )
            return f"std::initializer_list<PointwiseAotPreset>{{{entries}}}"

        scalar_presets = table(scalar=True) if self.ATEN_OP in _SCALAR_OPS else "{}"
        if self.ATEN_OP == "div.Tensor":
            rhs = self._argument_names("Tensor")[1]
            scalar_presets = (
                f"{rhs}.is_cpu() ? {table(scalar=True, host=True)} : {scalar_presets}"
            )
        mixed = str(self.ATEN_OP == "add.Tensor").lower()
        return f"pointwise_aot_plan({{{inputs}}}, {out}, _naot_props, {table()}, {scalar_presets}, {mixed})"

    def _checks(self) -> str:
        names = self._argument_names("Tensor")
        ref = names[0]
        for name in names[1:]:
            ref = f"{name}.is_cuda() ? {name} : ({ref})"
        types = " || ".join(
            f"_naot_ref.scalar_type() == {v}" for v, _ in _DTYPES.values()
        )
        check = _CFG.pointwise_aot_arch_check()
        if self.ATEN_OP == "rsub.Tensor":
            check += "if (self.scalar_type() == at::kBool || other.scalar_type() == at::kBool) return false;\n"
        check += f"const auto& _naot_ref = {ref};\nif (!({types})) return false;\n"
        for scalar in self._argument_names("Scalar"):
            check += f"if ({scalar}.isComplex() || (std::isfinite({scalar}.to<double>()) && std::abs({scalar}.to<double>()) > std::numeric_limits<float>::max())) return false;\n"
            if self.ATEN_OP in ("add.Tensor", "sub.Tensor", "rsub.Tensor"):
                check += f"if ({scalar}.isBoolean()) return false;\n"
        return check

    def _generic_checks(self, out: str) -> str:
        names = self._argument_names("Tensor")
        same = self.ATEN_OP in {
            "neg",
            "abs",
            "sign",
            "floor",
            "ceil",
            "trunc",
            "round",
            "frac",
            "silu",
            "mish",
            "heaviside",
        }
        checks = ""
        host_inputs = _META.CPU_SCALAR_INPUTS
        if self.ATEN_OP in host_inputs:
            for index, name in enumerate(names):
                if index not in host_inputs[self.ATEN_OP]:
                    checks += f"if ({name}.is_cpu()) return false;\n"
        if same:
            for name in names[1:]:
                checks += f"if ({name}.scalar_type() != {names[0]}.scalar_type()) return false;\n"
        if same:
            dtype = f"{names[0]}.scalar_type()"
            checks += f"if ({out} && ({out})->scalar_type() != {dtype}) return false;\n"
        if self.ATEN_OP == "lerp.Tensor":
            x, y, w = names
            checks += f"if ({x}.scalar_type() != {y}.scalar_type() || ({w}.dim() != 0 && ({w}.scalar_type() != {x}.scalar_type() || ({out} && ({out})->scalar_type() != {x}.scalar_type())))) return false;\n"
        return checks

    def _generic_call(self, out: str, *, metadata_only: bool = False) -> str:
        inputs = ", ".join("&" + n for n in self._argument_names("Tensor"))
        return f"pointwise_aot_generic({{{inputs}}}, {out}, common_dtype, {str(metadata_only).lower()})"

    def cpp_covers(self) -> str:
        out = "out ? &*out : nullptr" if self.STRUCTURED else "nullptr"
        inputs = ", ".join("&" + n for n in self._argument_names("Tensor"))
        layouts = (
            "== PointwiseAotMatch::Dense"
            if self.ATEN_OP == "rsub.Tensor"
            else "!= PointwiseAotMatch::Unmatched"
        )
        return (
            self._checks()
            + f"if ({self._plan_call(out)}.match.layout {layouts}) return true;\n"
            + f"const auto common_dtype = pointwise_aot_common({{{inputs}}});\n"
            + f"const at::Tensor* generic_out = {out};\n"
            + self._generic_checks("generic_out")
            + f"auto generic = {self._generic_call('generic_out', metadata_only=True)};\n"
            + f"return generic && ((generic->ndim() <= 32 && generic->can_use_32bit_indexing()) || !pointwise_aot_generic_chunks(*generic, {{{inputs}}}, generic_out).empty());"
        )

    def cpp_dispatch_prelude(self) -> str:
        names = self._argument_names("Tensor")
        inputs = ", ".join("&" + n for n in names)
        prelude = (
            self._checks()
            + f"const auto common_dtype = pointwise_aot_common({{{inputs}}});\n"
        )
        if not self.STRUCTURED:
            order = list(reversed(names)) if self.ATEN_OP == "rsub.Tensor" else names
            owned = "".join(f".add_const_input({n})" for n in order)
            prelude += f"at::Tensor out;\nout = at::TensorIteratorConfig().add_output(out){owned}.check_all_same_dtype(false).allow_cpu_scalars(true).declare_static_dtype(common_dtype).build().output();\n"
        return (
            prelude
            + f"auto plan = {self._plan_call('&out')};\nauto match = plan.match;\n"
            + (
                "if (match.layout == PointwiseAotMatch::Tma) match.layout = PointwiseAotMatch::Unmatched;\n"
                if self.ATEN_OP == "rsub.Tensor"
                else ""
            )
            + "const at::Tensor* generic_out = &out;\n"
            + self._generic_checks("generic_out")
            + f"auto generic = match.layout ? std::nullopt : {self._generic_call('generic_out')};\n"
            + "if (!match.layout && !generic) return false;\n"
            + f"if (generic && !generic->numel()) {{ {'aot_result = out;' if not self.STRUCTURED else ''} return true; }}\n"
            + "if (generic && !cutedsl_aot_offset_dims_ok(*generic)) return false;\n"
            + f"if (generic && (generic->ndim() > 32 || !generic->can_use_32bit_indexing())) {{\n  plan.chunks = pointwise_aot_generic_chunks(*generic, {{{inputs}}}, generic_out);\n  if (plan.chunks.empty()) return false;\n}}"
        )

    def cpp_dispatch(self, spec: dict[str, Any]) -> str:
        if spec["layout"] == "generic":
            return f"!match.layout && generic && common_dtype == {_DTYPES[spec['dtype']][0]}"
        dtype = f"_naot_ref.scalar_type() == {_DTYPES[spec['dtype']][0]}"
        if spec["layout"] == "scalar":
            layout = f"match.layout == PointwiseAotMatch::Scalar && match.scalar == {spec['scalar']} && match.host == {str(spec['host']).lower()} && match.work_per_thread == {spec['work_per_thread']} && match.vec_bits == {spec['vec_bits']}"
        elif spec["layout"] == "dense":
            mixed = "bf16_input" in spec
            if mixed:
                operand = self._argument_names("Tensor")[spec["bf16_input"]]
                dtype = f"{operand}.scalar_type() == at::kBFloat16"
            kind = "MixedDense" if mixed else "Dense"
            layout = f"match.layout == PointwiseAotMatch::{kind} && match.work_per_thread == {spec['work_per_thread']} && match.vec_bits == {spec['vec_bits']}"
        else:
            layout = f"match.layout == PointwiseAotMatch::Tma && match.transpose == {spec['transpose']} && match.shape == {spec['shape']}"
        if (
            spec["layout"] == "tma"
            and self.ATEN_OP == "pow.Tensor_Tensor"
            and spec["dtype"] == "bfloat16"
        ):
            layout = f"match.layout == PointwiseAotMatch::Tma && match.transpose == {spec['transpose']}"
        return dtype + " && " + layout

    def cpp_launch(self, spec: dict[str, Any], launch_fn: str) -> str:
        result = "" if self.STRUCTURED else "\naot_result = out;"
        if spec["layout"] == "scalar":
            return self._single_launch(spec, launch_fn) + result
        names = self._argument_names("Tensor")
        if spec["layout"] == "generic":
            body = self._single_launch(spec, launch_fn)
        else:
            if spec["layout"] == "dense":
                vector = spec["vec_bits"] // (_DTYPES[spec["dtype"]][1] * 8)
                views = "".join(
                    f"auto input{k} = {name}.as_strided({{out.numel() / {vector}, {vector}}}, {{{vector}, 1}});\n"
                    for k, name in enumerate(names)
                )
                tensors = [f"input{k}" for k in range(len(names))]
                output = f"out.as_strided({{out.numel() / {vector}, {vector}}}, {{{vector}, 1}})"
            else:
                views = ""
                tensors = names.copy()
                output = "out.view({1, out.size(0), out.size(1)})"
            tensors += [tensors[0]] * (3 - len(tensors))
            scalars = [f"{s}.to<float>()" for s in self._argument_names("Scalar")]
            scalars += ["1.0f"] * (1 - len(scalars))
            body = (
                views
                + f"{launch_fn}({', '.join([*tensors, output, *scalars])}, at::cuda::getCurrentCUDAStream());"
            )
        params = ", ".join(f"const at::Tensor& {n}" for n in names + ["out"])
        chunks = [f"chunk.inputs[{k}]" for k in range(len(names))] + ["chunk.output"]
        return (
            f"auto launch_chunk = [&]({params}) {{\n{body}\n}};\n"
            + "if (plan.chunks.empty()) {\n"
            + f"  launch_chunk({', '.join(names + ['out'])});\n"
            + "} else for (const auto& chunk : plan.chunks) {\n"
            + f"  launch_chunk({', '.join(chunks)});\n}}"
            + result
        )

    def _single_launch(self, spec: dict[str, Any], launch_fn: str) -> str:
        names = self._argument_names("Tensor")
        args = names + [names[0]] * (3 - len(names))
        if spec["layout"] == "generic":
            input_views = [
                f"iter.tensor({k + 1}).is_cpu() ? output_view : cutedsl_aot_iteration_view(iter.tensor({k + 1}), iter, {k + 1}, iter.tensor({k + 1}).scalar_type())"
                for k, name in enumerate(names)
            ]
            views = "auto output_view = cutedsl_aot_iteration_view(out, iter, 0, out.scalar_type());\n"
            views += "".join(
                f"auto input{k} = {view};\n" for k, view in enumerate(input_views)
            )
            tensors = [f"input{k}" for k in range(len(names))]
            tensors += [tensors[0]] * (3 - len(names)) + ["output_view"]
        else:
            vector = spec["vec_bits"] // (_DTYPES[spec["dtype"]][1] * 8)
            index = spec["scalar"]
            ref = names[1 - index]
            views = f"auto input = {ref}.as_strided({{{ref}.numel() / {vector}, {vector}}}, {{{vector}, 1}});\n"
            inputs = ["input", "input"]
            if not spec["host"]:
                views += f"auto scalar = {names[index]}.as_strided({{1}}, {{1}});\n"
                inputs[index] = "scalar"
            if self.ATEN_OP == "div.Tensor" and spec["host"] and index == 1:
                inputs = ["input"]
            tensors = (
                inputs
                + ["input"] * (3 - len(inputs))
                + [
                    f"out.as_strided({{{ref}.numel() / {vector}, {vector}}}, {{{vector}, 1}})"
                ]
            )
        scalars = [f"{s}.to<float>()" for s in self._argument_names("Scalar")]
        scalars += ["1.0f"] * (1 - len(scalars))
        if spec["layout"] == "scalar" and spec["host"]:
            scalar = names[spec["scalar"]]
            if self.ATEN_OP == "div.Tensor" and spec["scalar"] == 1:
                views += f"const float inverse = static_cast<float>(1.0 / pointwise_aot_scalar<double>({scalar}));\n"
                scalars = ["inverse"]
            else:
                views += f"const auto host = pointwise_aot_scalar_args({scalar});\n"
                scalars += ["host.bits", "host.kind"]
        prelude = ""
        if spec["layout"] == "generic":
            inputs = "".join(f".add_const_input({n})" for n in names)
            prelude = f"auto iter = plan.chunks.empty() ? std::move(*generic) : at::TensorIteratorConfig().add_output(out){inputs}.resize_outputs(false).check_all_same_dtype(false).allow_cpu_scalars(true).set_check_mem_overlap(false).build();\nTORCH_INTERNAL_ASSERT(iter.ndim() <= 32 && iter.can_use_32bit_indexing());\n"
            prelude += "PointwiseAotScalar host{0, 1};\n"
            for index, name in enumerate(names):
                reciprocal = str(self.ATEN_OP == "div.Tensor" and index == 1).lower()
                prelude += f"const int32_t tag{index} = int32_t({name}.is_cpu() ? 2 : {name}.scalar_type() == at::kBFloat16);\n"
                prelude += f"if (tag{index} == 2) host = pointwise_aot_scalar_args(iter.tensor({index + 1}), {reciprocal});\n"
            scalars += ["host.bits", "host.kind"]
            scalars += [f"tag{names.index(name)}" for name in args]
            scalars += [
                "int32_t(out.scalar_type() == at::kBFloat16) + 2 * int32_t(out.is_neg())",
                "int32_t(iter.ndim())",
            ]
        return (
            prelude
            + views
            + f"{launch_fn}({', '.join([*tensors, *scalars])}, at::cuda::getCurrentCUDAStream());"
        )


def declarations() -> list[Arithmetic]:
    copy = load_by_path(
        "pointwise_aot_copy", str(Path(__file__).with_name("aot_copy.py"))
    )
    return [
        Arithmetic(spec.name, spec.nin) for spec in _META.ARITHMETIC_SPECS if spec.aot
    ] + [copy.Copy()]
