import contextlib
import functools
import itertools
import operator
import typing
from collections.abc import Callable, Sequence
from typing import Any

import torch
import torch._inductor.runtime.runtime_utils
from torch import Tensor
from torch._dynamo.utils import counters
from torch._higher_order_ops.flex_gemm import _PRESERVE_FLEX_GEMM_GEMM_OP
from torch._inductor import utils
from torch._inductor.autoheuristic.autoheuristic import (
    AHContext,
    AutoHeuristic,
    LocalFeedback,
)
from torch._inductor.autoheuristic.autoheuristic_utils import (
    context_add_strides,
    context_add_using_tf32,
    pad_mm_operations,
    pad_mm_precondition,
)
from torch._inductor.runtime.caching import encoders, memoizers
from torch._subclasses.fake_tensor import is_fake_tensor
from torch.fx.experimental.symbolic_shapes import statically_known_true
from torch.utils._mode_utils import no_dispatch

from ...utils._triton import has_triton_for_device
from ..pattern_matcher import (
    fwd_only,
    gen_register_replacement,
    joint_fwd_bwd,
    Match,
    ReplaceFn,
    SearchFn,
)


aten = torch.ops.aten


# This flag is only used for testing purpose.
# Changing it to True will ignore comparing do_bench times
# between original pattern and padded one.
_skip_do_bench_times = False


def fetch_fake_tensors(match: Match, kwarg_names: Sequence[str]) -> list[Tensor]:
    kwargs = match.kwargs
    return [kwargs[name].meta["val"] for name in kwarg_names]


def unwrap_fake_args(
    *arg_names: str,
) -> Callable[[Callable[..., Any]], Callable[[Match], Any]]:
    def decorator(func: Callable[..., Any]) -> Callable[[Match], Any]:
        def wrapper(match: Match) -> Any:
            fake_tensors = fetch_fake_tensors(match, arg_names)
            return func(*fake_tensors)

        return wrapper

    return decorator


def get_alignment_size(x: Tensor) -> int:
    return get_alignment_size_dtype(x.dtype)


def get_alignment_size_dtype(dtype: torch.dtype) -> int:
    if dtype == torch.float16 or dtype == torch.half or dtype == torch.bfloat16:
        return 8
    elif dtype == torch.float32 or dtype == torch.float:
        return 4
    else:
        return 0


def check_device(a: Tensor, b: Tensor) -> bool:
    # Any accelerator both operands agree on: cpu and meta can't run the padded
    # mm, while FakeTensor inputs already report their target device.
    a_device = a.device.type
    return a_device == b.device.type and a_device not in ("cpu", "meta")


def check_dtype(a: Tensor, b: Tensor) -> bool:
    return a.is_floating_point() and b.is_floating_point()


def _pad_pass_measured(device: torch.device) -> bool:
    """Whether pad_mm's benefit has been measured on this device's backend.

    A backend opts in by benchmarking the pass on its hardware and declaring
    DeviceInterface.supports_pad_mm, not by an entry here. is_triton_capable()
    alone is not enough: capability with no roofline data would silently turn
    benchmark-driven padding on for a backend nobody agreed to change.
    """
    from torch._dynamo.device_interface import get_interface_for_device

    try:
        interface = get_interface_for_device(device.type)
    except NotImplementedError:
        # No backend registers this device type: nothing was measured on it.
        return False
    return interface.supports_pad_mm(device)


def _bf16_large_k_needs_pad(device: torch.device) -> bool:
    """
    Large-K bf16 matmuls regress without padding on XPU and on NVIDIA GPUs
    older than Hopper (sm90); other accelerators have not shown the regression.

    device is the device the matmul is compiled for, so that we only ever probe
    the hardware we are deciding about. New backends: add an entry here only
    after measuring the regression on that device; absence from this table means
    no pad-forcing and lets the benchmark decide.
    """
    if device.type == "xpu":
        return True
    if device.type == "cuda":
        try:
            capability = torch.cuda.get_device_capability(device.index)
        except (AssertionError, IndexError, RuntimeError, ValueError):
            # The operand names a GPU this host can't resolve; there is no
            # measured regression to force a pad for, so let the decision go.
            return False
        return capability < (9, 0)
    return False


def hint_symbols(
    ds: Sequence[int | torch.SymInt],
) -> list[int]:
    """Helper to convert symbolic dimensions to their concrete hint values."""
    from torch.fx.experimental.symbolic_shapes import optimization_hint

    return [optimization_hint(d) for d in ds]


def can_pad(
    mat1: Tensor,
    mat2: Tensor,
    op: torch._ops.OpOverloadPacket,
    input: Tensor | None = None,
) -> bool:
    """
    Determines if an operation CAN be padded (safety checks).
    All logic related to whether it's safe to pad should be here.
    """

    # Can't pad if there is no static dims, we pad static dims only.
    def has_one_static_dim(t: Tensor) -> bool:
        """Return False if all dimensions are symbolic — nothing concrete to pad."""
        for x in t.size():
            if isinstance(x, int):
                return True
            elif not isinstance(x, torch.SymInt):
                raise RuntimeError("not expected size")
        return False

    # Basic safety checks
    if not torch._inductor.config.shape_padding:
        return False

    if not check_device(mat1, mat2):
        return False

    # Only backends whose interface declares supports_pad_mm reach the rest of
    # the pass: an unmeasured backend is never padded. In deterministic mode it
    # is rejected here too, so _should_pad never realizes the operands just to
    # drop them at the autoheuristic gate.
    if not _pad_pass_measured(mat1.device):
        return False

    if not check_dtype(mat1, mat2):
        return False

    # For padding to be vaible each tensor should have at least one static dim.
    tensors = [t for t in (mat1, mat2, input) if t is not None]
    if not all(has_one_static_dim(t) for t in tensors):
        return False

    # Skip zero-sized dimensions — padding would be wasteful (mm on empty tensors)
    from torch.fx.experimental.symbolic_shapes import optimization_hint

    if any(
        optimization_hint(dim) == 0 for dim in itertools.chain(mat1.shape, mat2.shape)
    ):
        return False

    # Calculate padding lengths to check if padding is needed
    with no_dispatch():
        if op is torch.ops.aten.mm or op is torch.ops.aten.addmm:
            m = mat1.shape[0]
            k = mat1.shape[1]
            n = mat2.shape[1]
        elif op is torch.ops.aten.bmm:
            m = mat1.shape[1]
            k = mat1.shape[2]
            n = mat2.shape[2]
        else:
            return False

        k_padded_length = get_padded_length(k, get_alignment_size(mat1))
        n_padded_length = get_padded_length(n, get_alignment_size(mat2))
        m_padded_length = get_padded_length(m, get_alignment_size(mat1))

        # No padding needed - can't pad if there's nothing to pad
        if m_padded_length == k_padded_length == n_padded_length == 0:
            return False

    # In deterministic mode, we can't safely benchmark - disallow padding
    # Check this after other basic checks so force_shape_pad/autoheuristic can override
    if (
        torch._inductor.config.deterministic_mode_enabled()
        and not torch._inductor.config.force_shape_pad
        and not torch._inductor.config.use_autoheuristic("pad_mm")
    ):
        return False

    # Triton availability check - required for padding to work, gated on the
    # operand's full device (index included) so another accelerator's Triton, or
    # another index of this one, does not pad tensors this operand cannot run.
    if not has_triton_for_device(mat1.device):
        return False

    return True


def get_padded_length(x: int | torch.SymInt, alignment_size: int) -> int:
    # we don't pad x if it is symbolic
    if isinstance(x, torch.SymInt) or alignment_size == 0 or x % alignment_size == 0:
        return 0

    # ignore dim that can be squeezed away
    if x == 1:
        return 0

    return int((x // alignment_size + 1) * alignment_size) - x


def pad_dim(x: Tensor, padded_length: int, dim: int) -> Tensor:
    if padded_length == 0:
        return x
    pad = x.new_zeros(*x.shape[:dim], padded_length, *x.shape[dim + 1 :])
    return torch.cat([x, pad], dim=dim)


def addmm_pattern(
    input: Tensor, mat1: Tensor, mat2: Tensor, beta: float, alpha: float
) -> Tensor:
    return aten.addmm(input, mat1, mat2, beta=beta, alpha=alpha)


def _is_statically_expandable_to(shape: torch.Size, desired: Sequence[Any]) -> bool:
    if len(shape) > len(desired):
        return False
    return all(
        statically_known_true(dim == desired_dim) or statically_known_true(dim == 1)
        for dim, desired_dim in zip(reversed(shape), reversed(desired))
    )


def should_pad_addmm(match: Match) -> bool:
    mat1, mat2, input = fetch_fake_tensors(match, ("mat1", "mat2", "input"))
    beta = match.kwargs["beta"]
    # Kept CUDA-scoped: xpu operands already reach this path, and widening
    # the guard would move their skip decisions -- dedicated follow-up.
    if (
        beta == 0
        and input.is_cuda
        and not _is_statically_expandable_to(
            input.shape, (mat1.shape[0], mat2.shape[1])
        )
    ):
        return False
    return should_pad(match, mat1, mat2, torch.ops.aten.addmm, input=input)


def pad_addmm(
    input: Tensor | None,
    mat1: Tensor,
    mat2: Tensor,
    m_padded_length: int,
    k_padded_length: int,
    n_padded_length: int,
    beta: float = 1.0,
    alpha: float = 1.0,
    mat1_pre_padded: bool = False,
    mat2_pre_padded: bool = False,
) -> Tensor:
    # for paddings, dim order is reversed for some reasons
    # and for every dim, we need to specify left and right padding
    if not mat1_pre_padded:
        mat1 = pad_mat1(
            mat1, m_padded_length=m_padded_length, k_padded_length=k_padded_length
        )
    if not mat2_pre_padded:
        mat2 = pad_mat2(
            mat2, k_padded_length=k_padded_length, n_padded_length=n_padded_length
        )

    # the add broadcasts, so we only pad if the dimension != 1
    if input is not None:
        if n_padded_length != 0:
            if input.dim() == 2 and input.shape[1] != 1:
                input = pad_dim(input, n_padded_length, 1)
            elif input.dim() == 1 and input.shape[0] != 1:
                input = pad_dim(input, n_padded_length, 0)
        if m_padded_length != 0 and input.dim() == 2 and input.shape[0] != 1:
            input = pad_dim(input, m_padded_length, 0)

    res = aten.addmm(input, mat1, mat2, beta=beta, alpha=alpha)

    if m_padded_length != 0:
        res = res[:-m_padded_length, :]
    if n_padded_length != 0:
        res = res[:, :-n_padded_length]
    return res


def addmm_replace(
    input: Tensor | None,
    mat1: Tensor,
    mat2: Tensor,
    beta: float = 1.0,
    alpha: float = 1.0,
) -> Tensor:
    k_padded_length = get_padded_length(mat1.shape[1], get_alignment_size(mat1))
    n_padded_length = get_padded_length(mat2.shape[1], get_alignment_size(mat2))
    m_padded_length = 0
    if _pad_m(mat1, mat1.shape[0], mat1.shape[1], mat2.shape[1]):
        m_padded_length = get_padded_length(mat1.shape[0], get_alignment_size(mat1))
    return pad_addmm(
        input,
        mat1,
        mat2,
        m_padded_length,
        k_padded_length,
        n_padded_length,
        beta,
        alpha,
    )


def is_mm_compute_bound(
    M: int, K: int, N: int, dtype: torch.dtype, device: torch.device
) -> bool:
    """Whether an M x K x N matmul of this dtype is compute bound on device.

    Roofline rates are looked up for device explicitly, index included; a
    device with no roofline info makes this return True and lets the measured
    benchmark decide about padding.
    """
    denominator = M * K + N * K + M * N
    if denominator == 0:
        return False
    arithmetic_intensity = (M * N * K) / denominator

    # we have experienced some large perf hits in this case, even in bandwidth bound regimes
    if (
        dtype is torch.bfloat16 and K > M and K > N and _bf16_large_k_needs_pad(device)
    ):  # doesn't repro on h100s:
        return True

    # Fails with AMD
    try:
        tflops = utils.get_device_tflops(dtype, device)
        dram_gbps = utils.get_device_dram_gbps(device)
        if dram_gbps is None:
            # No device-specific roofline info: let the benchmark decide.
            return True
        machine_balance = (1000 * tflops) / dram_gbps
    except Exception:
        return True

    # dram_gbps might be underestimating bandwidth because of cache.
    # if we estimate machine balance too low we might miss some speedups,
    # if we estimate too high there will be unnecessary compilation time increase.
    # TODO - finetune coefficient here. As a reference point, Triton mm model assumes
    # 80% of reads are in cache and cache is 4x faster than dram_gbps
    machine_balance = machine_balance * 0.5

    return arithmetic_intensity > machine_balance


def _m_contiguous(mat1: Tensor) -> bool:
    """M is the contiguous dim of mat1 (a transposed read, e.g. grad.t() in a
    grad-weight GEMM): the one place where cuBLAS alignment applies to M."""
    return statically_known_true(mat1.stride(-2) == 1)


def _pad_m(mat1: Tensor, m: int, k: int, n: int) -> bool:
    """Whether an odd M is padded. Always on the compute-bound (benchmarked
    copy) path and under force_shape_pad; a memory-bound GEMM whose pads fold
    into their producers pads M only when an operand reads M contiguously (the
    output is row-major, so its alignment depends on N alone)."""
    m_hint, k_hint, n_hint = hint_symbols((m, k, n))
    return (
        torch._inductor.config.force_shape_pad
        or is_mm_compute_bound(m_hint, k_hint, n_hint, mat1.dtype, mat1.device)
        or _m_contiguous(mat1)
    )


@functools.cache
def get_pad_cache() -> torch._inductor.codecache.LocalCache:
    return torch._inductor.codecache.LocalCache()


def get_cached_should_pad(key: str) -> bool:
    return get_pad_cache().lookup(key)  # type: ignore[return-value]


def set_cached_should_pad(key: str, value: bool) -> None:
    return get_pad_cache().set_value(key, value=value)


def get_cached_base_mm_benchmark_time(key: str) -> float:
    return get_pad_cache().lookup(key)  # type: ignore[return-value]


def set_cached_base_mm_benchmark_time(key: str, value: float) -> None:
    return get_pad_cache().set_value(key, value=value)


def _pad_device_key(device: torch.device) -> str:
    """Persistent-cache scope for the operand device: type plus hardware name.

    Ranks share cache_dir(), so the rank-local ordinal never enters the key;
    the hardware name separates GPU models, and an unresolvable name or an
    interface whose Worker cannot answer scopes the entry by device type.
    """
    try:
        name = utils._get_device_info_key(device)
    except NotImplementedError:
        # An interface whose Worker cannot answer is scoped by type alone.
        name = None
    if name is None:
        return device.type
    return f"{device.type}:{name}"


def should_pad_bench_key(
    match: Match,
    mat1: Tensor,
    mat2: Tensor,
    op: torch._ops.OpOverloadPacket,
    input: Tensor | None = None,
    is_base_time_key: bool = False,
    pre_padded: tuple[bool, bool] | None = None,
) -> str:
    def tensor_key(t: Tensor) -> tuple[torch.Size, tuple[int, ...], torch.dtype]:
        return (t.shape, t.stride(), t.dtype)

    fp32_precision = encoders.get_matmul_precision_for_cache(mat1)

    def fmt_pad(name: str, i: int) -> str | None:
        if is_base_time_key:
            return None
        if pre_padded is not None:
            return f"exclude_pad:{pre_padded[i]}"
        return f"exclude_pad:{should_exclude_padding_time(match, name)}"

    key = (
        _pad_device_key(mat1.device),
        tensor_key(mat1),
        tensor_key(mat2),
        fmt_pad("mat1", 0),
        fmt_pad("mat2", 1),
        op,
        input if input is None else tensor_key(input),
        fp32_precision,
    )

    key = str(key)
    if is_base_time_key:
        key = f"base mm time: {key}"
    return key


def get_non_view_def(node: torch.fx.Node) -> torch.fx.Node:
    if node.op == "call_function" and node.target is operator.getitem:
        return get_non_view_def(node.args[0])  # type: ignore[arg-type]

    if (
        node.op == "call_function"
        and isinstance(node.target, torch._ops.OpOverload)
        and utils.is_view(node.target)
    ):
        return get_non_view_def(node.all_input_nodes[0])

    return node


def should_exclude_padding_time(
    match: Match, arg_name: str, through_permute: bool = True
) -> bool:
    from torch._prims_common import is_contiguous_or_false

    node = match.kwargs[arg_name]
    node_def = get_non_view_def(node)

    # constant padding converts tensors to contiguous so even if the input tensor
    # can be planned layout transform is not free. TODO - way to pad and preserve layout ?
    # Use is_contiguous_or_false to avoid guarding on data-dependent expressions
    # with unbacked symints - returns False instead of raising an error.
    # A permute of a contiguous tensor is as plannable as the tensor: share_pads
    # moves the pad below the permute, so the producer writes the padded buffer.
    # through_permute=False is stock pad_mm's view, where that pad is a copy.
    if not is_contiguous_or_false(node.meta["val"]) and not (
        through_permute
        and node.op == "call_function"
        and node.target in _PERMUTE_OPS
        and is_contiguous_or_false(node.args[0].meta["val"])  # type: ignore[union-attr]
    ):
        return False

    # TODO - see issue https://github.com/pytorch/pytorch/issues/128889
    # We would only able to completely plan these out if we were only doing
    # first dimension padding. non-first we would still need a copy
    # because these outputs are fixed dense.
    cannot_plan_output = [
        aten.mm.default,
        aten.convolution.default,
        aten.convolution_backward.default,
        aten.bmm.default,
        aten.addmm.default,
        aten._scaled_dot_product_flash_attention.default,
        aten._scaled_dot_product_efficient_attention.default,
    ]

    if node_def.target in cannot_plan_output:
        return False

    if (
        node_def.target is aten.cat.default
        and len(node_def.all_input_nodes)
        > torch._inductor.config.max_pointwise_cat_inputs
    ):
        return False

    # optimistically assume we should be able to memory plan away
    # all non inputs
    return node_def.op != "placeholder"


def is_padded_faster(key: str, ori_time: float, pad_time: float) -> bool:
    """
    Determines if padding is beneficial by comparing benchmark times.
    Helper function that applies a multiplier to account for memory ops overhead.
    """
    multiplier = 1.1
    # Shape padding introduces additional memory ops. Based on microbenchmarks, 1.1x represents a reasonable
    # tradeoff between performance improvement from shape padding and overhead from additional memory ops
    # TODO: Build a learned model which would be better than this heuristic
    if "shape_padding_multiplier" in torch._inductor.config.post_grad_fusion_options:
        multiplier = torch._inductor.config.post_grad_fusion_options[
            "shape_padding_multiplier"
        ].get("value", 1.1)
        counters["inductor"]["shape_padding_multiplier"] += 1
    padded_is_faster = _skip_do_bench_times or ori_time > pad_time * multiplier
    set_cached_should_pad(key, padded_is_faster)
    return padded_is_faster


def should_pad_mm_bf16(
    dtype: torch.dtype, M: int, N: int, K: int, device: torch.device
) -> bool:
    # always force pad for mm with bf16 when the following are satisfied to avoid perf regression
    large_k_threshold_to_pad = torch._inductor.config.post_grad_fusion_options[
        "pad_aten_mm_pass"
    ].get("k_threshold_to_pad", 8388608)
    if (
        dtype is torch.bfloat16
        and K > M
        and K > N
        and N % 2 == 1
        and K >= large_k_threshold_to_pad
        and _bf16_large_k_needs_pad(device)
    ):  # doesn't repro on h100s:
        return True
    return False


def should_pad(
    match: Match,
    mat1: Tensor,
    mat2: Tensor,
    op: torch._ops.OpOverloadPacket,
    input: Tensor | None = None,
) -> bool:
    if match.output_node().meta.get(_PRESERVE_FLEX_GEMM_GEMM_OP):
        return False
    if not can_pad(mat1, mat2, op, input):
        return False

    # Force padding when explicitly requested - performance override
    if torch._inductor.config.force_shape_pad:
        return True

    # Small-K/N mm is lowered to a fused pointwise kernel in tuned_mm.
    # Leave those shapes unpadded and let the pointwise lowering handle them.
    if op is torch.ops.aten.mm:
        from ..kernel.mm_common import _use_small_mm_pointwise

        m, k, n = mat1.shape[0], mat1.shape[1], mat2.shape[1]
        if _use_small_mm_pointwise(
            m, k, n, mat1.device.type, statically_known_true=statically_known_true
        ):
            return False

    # Note that if you're tempted to insert a dynamo_timed call here, this function can
    # be called enough that the dynamo_timed overhead is not negligible.
    return _should_pad(match, mat1, mat2, op, input)


def get_do_bench(device_type: str) -> Callable[[Callable[[], Any]], float]:
    # A device *type*, not the operand's torch.device: benchmarking's
    # _normalize_gpu_device_type collapses any torch.device to its type. The
    # Inductor/TorchProfiler benchmarkers honor it (flush buffer, and timing events
    # or profiler activities);
    # TritonBenchmarker ignores device_type (not in its triton_do_bench
    # signature), so Triton timings are taken on the process's active device:
    # per-index benchmarking stays a caller-side concern here too.
    return functools.partial(
        # pyrefly: ignore [bad-argument-type]
        torch._inductor.runtime.benchmarking.benchmarker.benchmark_gpu,
        warmup=5,
        device_type=device_type,
    )


@memoizers.should_pad_memoizer.memoize(
    custom_params_encoder=encoders.should_pad_params_encoder
)
def _should_pad(
    match: Match,
    mat1: Tensor,
    mat2: Tensor,
    op: torch._ops.OpOverloadPacket,
    input: Tensor | None = None,
) -> bool:
    """
    Determines if an operation SHOULD be padded (performance checks).
    All logic related to whether padding would be performant should be here.
    """
    do_bench = get_do_bench(mat1.device.type)

    with no_dispatch():
        if op is torch.ops.aten.mm or op is torch.ops.aten.addmm:
            m = mat1.shape[0]
            k = mat1.shape[1]
            n = mat2.shape[1]
            k_padded_length = get_padded_length(k, get_alignment_size(mat1))
            n_padded_length = get_padded_length(n, get_alignment_size(mat2))
            m_padded_length = get_padded_length(m, get_alignment_size(mat1))
        elif op is torch.ops.aten.bmm:
            m = mat1.shape[1]
            k = mat1.shape[2]
            n = mat2.shape[2]
            k_padded_length = get_padded_length(k, get_alignment_size(mat1))
            m_padded_length = get_padded_length(m, get_alignment_size(mat1))
            n_padded_length = get_padded_length(n, get_alignment_size(mat2))
        else:
            return False

        # Resolve symbolic dims to concrete hints for heuristic checks below.
        # These are performance decisions, not correctness — optimization_hint is safe.
        m_concrete, k_concrete, n_concrete = hint_symbols((m, k, n))

        # Performance heuristic for bf16 large K scenarios
        if (
            "pad_aten_mm_pass" in torch._inductor.config.post_grad_fusion_options
            and should_pad_mm_bf16(
                mat1.dtype, m_concrete, n_concrete, k_concrete, mat1.device
            )
        ):
            return True

        mat1_pre_padded = should_exclude_padding_time(match, "mat1")
        mat2_pre_padded = should_exclude_padding_time(match, "mat2")
        if is_mm_compute_bound(
            m_concrete, k_concrete, n_concrete, mat1.dtype, mat1.device
        ):
            # Only add pads to stock's: a GEMM stock pad_mm pads, judged as stock
            # judges it (a permuted operand's pad timed as a contiguous copy), is
            # padded even if the share_pads view below benchmarks it as a loss.
            stock_pre = (
                should_exclude_padding_time(match, "mat1", through_permute=False),
                should_exclude_padding_time(match, "mat2", through_permute=False),
            )
            lengths = (m_padded_length, k_padded_length, n_padded_length)
            if _bench_should_pad(
                do_bench, match, mat1, mat2, op, input, *lengths, *stock_pre
            ):
                return True
            if stock_pre == (mat1_pre_padded, mat2_pre_padded):
                return False
        else:
            # A memory-bound GEMM can still win when every operand that needs
            # padding is written by a producer the pad folds into (the pad then
            # costs only its zero columns, and misaligned 16-bit operands run on
            # slower kernels). M matters only where it is read contiguously
            # (see _pad_m); a candidate that only needs an M pad elsewhere is done.
            if not _m_contiguous(mat1):
                m_padded_length = 0
            pads_absorbed = (
                mat1_pre_padded or not (m_padded_length or k_padded_length)
            ) and (mat2_pre_padded or not (k_padded_length or n_padded_length))
            if not pads_absorbed or not (
                m_padded_length or k_padded_length or n_padded_length
            ):
                return False
        lengths = (m_padded_length, k_padded_length, n_padded_length)
        pre_padded = (mat1_pre_padded, mat2_pre_padded)
        return _bench_should_pad(
            do_bench, match, mat1, mat2, op, input, *lengths, *pre_padded
        )


def _bench_should_pad(
    do_bench: Callable[[Callable[[], Any]], float],
    match: Match,
    mat1: Tensor,
    mat2: Tensor,
    op: torch._ops.OpOverloadPacket,
    input: Tensor | None,
    m_padded_length: int,
    k_padded_length: int,
    n_padded_length: int,
    mat1_pre_padded: bool,
    mat2_pre_padded: bool,
) -> bool:
    """Benchmark the padded GEMM against the original. A pre-padded operand's
    pad is folded into its producer, so only its zero fill is timed."""
    with no_dispatch():
        # We don't want to look up the cache for cases that are trivially false
        # since it does file io
        pre_padded = (mat1_pre_padded, mat2_pre_padded)
        key = should_pad_bench_key(match, mat1, mat2, op, input, pre_padded=pre_padded)

        cached_pad = get_cached_should_pad(key)
        if cached_pad is not None:
            return cached_pad

        def realize_tensor(t):
            if is_fake_tensor(t):
                size_hints = hint_symbols(t.size())
                # pyrefly: ignore [bad-argument-type]
                stride_hint = hint_symbols(t.stride())
                real_size = (
                    sum((d - 1) * s for d, s in zip(size_hints, stride_hint)) + 1
                )
                real_t = torch.randn(real_size, dtype=t.dtype, device=t.device)
                return torch.as_strided(real_t, size_hints, stride_hint)
            else:
                return torch.randn_like(t)

        mat1 = realize_tensor(mat1)
        mat2 = realize_tensor(mat2)

        # since we key on whether or not the inputs can be memory planned, set cache for the
        # original time which is unaffected by whether or not the input can be planned
        ori_time_key = should_pad_bench_key(
            match, mat1, mat2, op, input, is_base_time_key=True
        )
        ori_time = get_cached_base_mm_benchmark_time(ori_time_key)
        if ori_time is None and op is torch.ops.aten.addmm and input is not None:
            # realize bias for addmm
            input = realize_tensor(input)

        mat1_pad = mat1
        mat2_pad = mat2

        is_bmm = op is torch.ops.aten.bmm

        fns = []
        if mat1_pre_padded and (m_padded_length or k_padded_length):
            mat1_pad = _pad_keeping_layout(
                mat1_pad,
                pad_mat1,
                m_padded_length=m_padded_length,
                k_padded_length=k_padded_length,
                is_bmm=is_bmm,
            )

            def write_pad():
                if is_bmm:
                    mat1_pad[:, -m_padded_length:, -k_padded_length:].fill_(0)
                else:
                    mat1_pad[-m_padded_length:, -k_padded_length:].fill_(0)

            fns.append(write_pad)

        if mat2_pre_padded and (k_padded_length or n_padded_length):
            mat2_pad = _pad_keeping_layout(
                mat2_pad,
                pad_mat2,
                k_padded_length=k_padded_length,
                n_padded_length=n_padded_length,
                is_bmm=is_bmm,
            )

            def write_pad():
                if is_bmm:
                    mat2_pad[:, -k_padded_length:, -n_padded_length:].fill_(0)
                else:
                    mat2_pad[-k_padded_length:, -n_padded_length:].fill_(0)

            fns.append(write_pad)

        if op is torch.ops.aten.addmm:
            input_pad = None
            if input is not None and check_device(input, mat1):
                input_pad = torch.randn_like(input)
            fns.append(
                lambda: pad_addmm(
                    input_pad,
                    mat1_pad,
                    mat2_pad,
                    m_padded_length,
                    k_padded_length,
                    n_padded_length,
                    mat1_pre_padded=mat1_pre_padded,
                    mat2_pre_padded=mat2_pre_padded,
                )
            )
        elif op is torch.ops.aten.mm:
            fns.append(
                lambda: pad_mm(
                    mat1_pad,
                    mat2_pad,
                    m_padded_length,
                    k_padded_length,
                    n_padded_length,
                    mat1_pre_padded=mat1_pre_padded,
                    mat2_pre_padded=mat2_pre_padded,
                )
            )
        else:
            fns.append(
                lambda: pad_bmm(
                    mat1_pad,
                    mat2_pad,
                    m_padded_length,
                    k_padded_length,
                    n_padded_length,
                    mat1_pre_padded=mat1_pre_padded,
                    mat2_pre_padded=mat2_pre_padded,
                )
            )

        def orig_bench_fn():
            if op is torch.ops.aten.bmm or op is torch.ops.aten.mm:
                op(mat1, mat2)
            else:
                op(input, mat1, mat2)

        def pad_bench_fn():
            for fn in fns:
                fn()

        # AutoHeuristic's metadata comes from process-wide CUDA queries
        # (get_gpu_shared_memory() and torch.cuda.get_device_capability()):
        # that is how cuda and xpu operands are judged here, and any backend
        # that opts in through supports_pad_mm is judged the same way.
        if (
            torch._inductor.config.run_autoheuristic("pad_mm")
            and op is torch.ops.aten.mm
        ):
            ah_should_pad = run_autoheuristic(
                mat1,
                mat2,
                orig_bench_fn,
                pad_bench_fn,
                m_padded_length,
                k_padded_length,
                n_padded_length,
                do_bench,
                mat1_pre_padded,
                mat2_pre_padded,
                ori_time,
                ori_time_key,
                key,
            )
            if ah_should_pad is not None:
                return ah_should_pad

        # AH didn't make a decision, so if we're in deterministic mode, we should return false
        if torch._inductor.config.deterministic_mode_enabled():
            return False

        if ori_time is None:
            ori_time = do_bench(orig_bench_fn)
            set_cached_base_mm_benchmark_time(ori_time_key, ori_time)

        pad_time = do_bench(pad_bench_fn)

        counters["inductor"]["pad_mm_bench"] += 1
        return is_padded_faster(key, ori_time, pad_time)


def get_context(
    mat1: Tensor,
    mat2: Tensor,
    mat1_pre_padded: bool,
    mat2_pre_padded: bool,
    m_padded_length: int,
    k_padded_length: int,
    n_padded_length: int,
) -> AHContext:
    context = AHContext()

    context.add_feature("m", mat1.shape[0])
    context.add_feature("k", mat1.shape[1])
    context.add_feature("n", mat2.shape[1])

    context_add_strides(context, "mat1", mat1.stride())
    context_add_strides(context, "mat2", mat2.stride())

    context.add_feature("m_padded_length", m_padded_length)
    context.add_feature("k_padded_length", k_padded_length)
    context.add_feature("n_padded_length", n_padded_length)

    context.add_feature("mat1_align_size", get_alignment_size(mat1))
    context.add_feature("mat2_align_size", get_alignment_size(mat2))

    context.add_feature("mat1_dtype", mat1.dtype, is_categorical=True)
    context.add_feature("mat2_dtype", mat2.dtype, is_categorical=True)

    context.add_feature("prepadded_mat1", mat1_pre_padded, is_categorical=True)
    context.add_feature("prepadded_mat2", mat2_pre_padded, is_categorical=True)

    context_add_using_tf32(context, mat1.dtype)
    return context


def run_autoheuristic(
    mat1: Tensor,
    mat2: Tensor,
    orig_bench_fn: Callable[[], None],
    pad_bench_fn: Callable[[], None],
    m_padded_length: int,
    k_padded_length: int,
    n_padded_length: int,
    do_bench: Callable[[Callable[[], Any]], float],
    mat1_pre_padded: bool,
    mat2_pre_padded: bool,
    ori_time: float,
    ori_time_key: str,
    key: str,
) -> bool | None:
    def feedback_fn(
        choice: str,
    ) -> float | None:
        if choice == orig_choice:
            return do_bench(orig_bench_fn)
        elif choice == pad_choice:
            return do_bench(pad_bench_fn)
        return None

    def fallback() -> str:
        return "autotune"

    orig_choice = "orig"
    pad_choice = "pad"
    choices = [orig_choice, pad_choice]
    feedback = LocalFeedback(feedback_fn)  # type: ignore[arg-type]
    context = get_context(
        mat1,
        mat2,
        mat1_pre_padded,
        mat2_pre_padded,
        m_padded_length,
        k_padded_length,
        n_padded_length,
    )
    name = "pad_mm"
    autoheuristic = AutoHeuristic(
        fallback=fallback,
        choices=choices,
        feedback=feedback,
        context=context,
        name=name,
        augment_context=pad_mm_operations(),
        precondition=pad_mm_precondition,
    )
    choice = autoheuristic.get_choice()
    choice2should_pad = {orig_choice: False, pad_choice: True, "autotune": None}
    ah_should_pad = choice2should_pad.get(choice)

    if torch._inductor.config.collect_autoheuristic(name):
        ah_ori_time = autoheuristic.get_collected_feedback(orig_choice)
        ah_pad_time = autoheuristic.get_collected_feedback(pad_choice)

        # if precondition is not satisfied, autoheuristic does not collect data
        if ah_ori_time is not None and ah_pad_time is not None:
            if ori_time is None:
                set_cached_base_mm_benchmark_time(ori_time_key, ah_ori_time)
            return is_padded_faster(key, ah_ori_time, ah_pad_time)
    if ah_should_pad is not None:
        set_cached_should_pad(key, ah_should_pad)
    return ah_should_pad


def mm_pattern(mat1: Tensor, mat2: Tensor) -> Tensor:
    return aten.mm(mat1, mat2)


def should_pad_mm(match: Match) -> bool:
    mat1, mat2 = fetch_fake_tensors(match, ("mat1", "mat2"))
    return should_pad(match, mat1, mat2, torch.ops.aten.mm)


def pad_mat1(
    mat1: Tensor, *, m_padded_length: int, k_padded_length: int, is_bmm: bool = False
) -> Tensor:
    if k_padded_length != 0 or m_padded_length != 0:
        # dim order is reversed for constant_pad_nd, for every dim we specify right and left padding
        pad_arg = [0, k_padded_length, 0, m_padded_length]
        if is_bmm:
            pad_arg.extend((0, 0))
        return aten.constant_pad_nd(mat1, pad_arg)
    else:
        return mat1


def pad_mat2(
    mat2: Tensor, *, k_padded_length: int, n_padded_length: int, is_bmm: bool = False
) -> Tensor:
    if k_padded_length != 0 or n_padded_length != 0:
        # dim order is reversed for constant_pad_nd, for every dim we specify right and left padding
        pad_arg = [0, n_padded_length, 0, k_padded_length]
        if is_bmm:
            pad_arg.extend((0, 0))
        return aten.constant_pad_nd(mat2, pad_arg)
    else:
        return mat2


def pad_mm(
    mat1: Tensor,
    mat2: Tensor,
    m_padded_length: int,
    k_padded_length: int,
    n_padded_length: int,
    mat1_pre_padded: bool = False,
    mat2_pre_padded: bool = False,
) -> Tensor:
    if not mat1_pre_padded:
        mat1 = pad_mat1(
            mat1, m_padded_length=m_padded_length, k_padded_length=k_padded_length
        )
    if not mat2_pre_padded:
        mat2 = pad_mat2(
            mat2, k_padded_length=k_padded_length, n_padded_length=n_padded_length
        )
    res = aten.mm(mat1, mat2)
    if m_padded_length != 0:
        res = res[:-m_padded_length, :]
    if n_padded_length != 0:
        res = res[:, :-n_padded_length]
    return res


def mm_replace(mat1: Tensor, mat2: Tensor) -> Tensor:
    k_padded_length = get_padded_length(mat1.shape[1], get_alignment_size(mat1))
    n_padded_length = get_padded_length(mat2.shape[1], get_alignment_size(mat2))
    m_padded_length = 0
    if _pad_m(mat1, mat1.shape[0], mat1.shape[1], mat2.shape[1]):
        m_padded_length = get_padded_length(mat1.shape[0], get_alignment_size(mat1))
    return pad_mm(
        mat1,
        mat2,
        m_padded_length,
        k_padded_length,
        n_padded_length,
    )


def bmm_pattern(mat1: Tensor, mat2: Tensor) -> Tensor:
    return aten.bmm(mat1, mat2)


def should_pad_bmm(match: Match) -> bool:
    mat1, mat2 = fetch_fake_tensors(match, ("mat1", "mat2"))
    return should_pad(match, mat1, mat2, torch.ops.aten.bmm)


def pad_bmm(
    mat1: Tensor,
    mat2: Tensor,
    m_padded_length: int,
    k_padded_length: int,
    n_padded_length: int,
    mat1_pre_padded: bool = False,
    mat2_pre_padded: bool = False,
) -> Tensor:
    if not mat1_pre_padded:
        mat1 = pad_mat1(
            mat1,
            m_padded_length=m_padded_length,
            k_padded_length=k_padded_length,
            is_bmm=True,
        )
    if not mat2_pre_padded:
        mat2 = pad_mat2(
            mat2,
            k_padded_length=k_padded_length,
            n_padded_length=n_padded_length,
            is_bmm=True,
        )
    res = aten.bmm(mat1, mat2)
    if m_padded_length != 0:
        res = res[:, :-m_padded_length, :]
    if n_padded_length != 0:
        res = res[:, :, :-n_padded_length]
    return res


def bmm_replace(mat1: Tensor, mat2: Tensor) -> Tensor:
    k_padded_length = get_padded_length(mat1.shape[2], get_alignment_size(mat1))
    n_padded_length = get_padded_length(mat2.shape[2], get_alignment_size(mat2))
    m_padded_length = 0
    if _pad_m(mat1, mat1.shape[1], mat1.shape[2], mat2.shape[2]):
        m_padded_length = get_padded_length(mat1.shape[1], get_alignment_size(mat1))
    return pad_bmm(
        mat1,
        mat2,
        m_padded_length,
        k_padded_length,
        n_padded_length,
    )


_PERMUTE_OPS = (aten.permute.default, aten.t.default)


def _pad_keeping_layout(
    t: Tensor, pad_fn: Callable[..., Tensor], *, is_bmm: bool, **lengths: int
) -> Tensor:
    """Benchmark-side pad of a pre-padded operand in the layout the graph will
    have: share_pads moves the pad of a transposed operand below the permute,
    so pad the contiguous base and transpose back."""
    if is_bmm or t.stride(0) != 1 or t.stride(1) == 1:
        return pad_fn(t, is_bmm=is_bmm, **lengths)
    if pad_fn is pad_mat1:
        first, last = lengths["m_padded_length"], lengths["k_padded_length"]
    else:
        first, last = lengths["k_padded_length"], lengths["n_padded_length"]
    return aten.constant_pad_nd(t.t(), [0, first, 0, last]).t()


def _pad_through_permute(
    graph: torch.fx.Graph, pad: torch.fx.Node
) -> torch.fx.Node | None:
    """constant_pad_nd(permute(x)) -> permute(constant_pad_nd(x)), so the
    transposed operand of a grad-weight GEMM pads the same node as the forward
    GEMM's operand. Returns the new pad node, or None if pad does not read a
    permute."""
    from torch._guards import detect_fake_mode

    src = pad.args[0]
    if (
        not isinstance(src, torch.fx.Node)
        or src.op != "call_function"
        or src.target not in _PERMUTE_OPS
    ):
        return None
    base = src.args[0]
    if not isinstance(base, torch.fx.Node) or "val" not in base.meta:
        return None
    ndim = base.meta["val"].dim()
    permute_op = (
        aten.t.default if src.target is aten.t.default else aten.permute.default
    )
    if permute_op is aten.t.default:
        if ndim != 2:
            return None
        dims = [1, 0]
    else:
        dims = [d % ndim for d in src.args[1]]  # type: ignore[union-attr]
    padding = pad.args[1]
    if not isinstance(padding, (list, tuple)) or not all(
        isinstance(p, int) for p in padding
    ):
        return None
    # padding lists pairs from the last dim backwards; pair j of the permuted
    # tensor belongs to dim ndim-1-j, i.e. to base dim dims[ndim-1-j]
    pairs = list(zip(padding[::2], padding[1::2]))
    pairs += [(0, 0)] * (ndim - len(pairs))
    base_pairs = [(0, 0)] * ndim
    for j, pair in enumerate(pairs):
        base_pairs[ndim - 1 - dims[ndim - 1 - j]] = pair
    base_padding = [p for pair in base_pairs for p in pair]
    fake_mode = detect_fake_mode([base.meta["val"]]) or contextlib.nullcontext()
    with graph.inserting_before(pad):
        new_pad = graph.call_function(
            aten.constant_pad_nd.default, (base, base_padding, *pad.args[2:])
        )
        new_src = graph.call_function(permute_op, (new_pad, *src.args[1:]))
    with fake_mode:
        new_pad.meta.update(pad.meta)
        new_pad.meta["val"] = aten.constant_pad_nd.default(
            base.meta["val"], *new_pad.args[1:]
        )
        new_src.meta.update(src.meta)
        new_src.meta["val"] = permute_op(new_pad.meta["val"], *new_src.args[1:])
    for n in (new_pad, new_src):
        n.meta.pop("tensor_meta", None)
    pad.replace_all_uses_with(new_src)
    graph.erase_node(pad)
    if not src.users:
        graph.erase_node(src)
    return new_pad


def share_pads(graph: torch.fx.Graph) -> int:
    """pad_mm pads per GEMM, so a source read by several GEMMs (the forward,
    grad-input and grad-weight GEMMs of one linear) gets one pad node, and one
    padded buffer, per GEMM. Keep one constant_pad_nd per (source, padding,
    value) so the source is padded, and its producer run, once."""
    count = 0
    for pad in [n for n in graph.nodes if n.target is aten.constant_pad_nd.default]:
        # a transposed read may sit under several permutes (permute(permute(x)))
        while (moved := _pad_through_permute(graph, pad)) is not None:
            pad = moved
            count += 1
    first: dict[tuple[Any, ...], torch.fx.Node] = {}
    for node in [n for n in graph.nodes if n.target is aten.constant_pad_nd.default]:
        key = (node.args[0], tuple(node.args[1]), *node.args[2:], *node.kwargs.items())
        keep = first.setdefault(key, node)
        if keep is not node:
            node.replace_all_uses_with(keep)
            graph.erase_node(node)
            count += 1
    return count


@functools.cache
def _pad_mm_init(device: str) -> None:
    from .joint_graph import patterns

    # sizes/values don't actually matter for initial trace
    # once we get a possible match we re-trace with the actual values and verify the match still holds

    dim2a = functools.partial(torch.empty, (4, 4), device=device, requires_grad=True)
    dim2b = functools.partial(torch.empty, (4, 4), device=device, requires_grad=True)

    dim3a = functools.partial(torch.empty, (4, 4, 4), device=device, requires_grad=True)
    dim3b = functools.partial(torch.empty, (4, 4, 4), device=device, requires_grad=True)

    dim1a = functools.partial(torch.empty, (4), device=device, requires_grad=True)

    # workaround https://github.com/pytorch/pytorch/issues/97894
    # 0.113377 is a "magic" value that lets us recover the lost input arg relationship
    rep = {"beta": 0.213377, "alpha": 0.113377}

    for pattern, replacement, args, workaround, extra_check in [
        (
            typing.cast(SearchFn, mm_pattern),
            typing.cast(ReplaceFn, mm_replace),
            [dim2a(), dim2b()],
            {},
            should_pad_mm,
        ),
        (
            typing.cast(SearchFn, bmm_pattern),
            typing.cast(ReplaceFn, bmm_replace),
            [dim3a(), dim3b()],
            {},
            should_pad_bmm,
        ),
        (
            typing.cast(SearchFn, addmm_pattern),
            typing.cast(ReplaceFn, addmm_replace),
            [dim1a(), dim2a(), dim2b()],
            rep,
            should_pad_addmm,
        ),
    ]:
        if not isinstance(
            workaround, dict
        ):  # mypy is unable to infer the type properly
            raise AssertionError(
                f"expected workaround to be a dict, got {type(workaround)}"
            )
        name = pattern.__name__

        gen_register_replacement(
            f"{name}_training",
            pattern,
            replacement,
            args,
            # pyrefly: ignore [bad-argument-type]
            joint_fwd_bwd,
            # pyrefly: ignore [bad-argument-type]
            patterns,
            extra_check=extra_check,
            scalar_workaround=workaround,
            skip_duplicates=True,
        )

        gen_register_replacement(
            f"{name}_inference",
            pattern,
            replacement,
            args,
            # pyrefly: ignore [bad-argument-type]
            fwd_only,
            # pyrefly: ignore [bad-argument-type]
            patterns,
            extra_check=extra_check,
            scalar_workaround=workaround,
            skip_duplicates=True,
        )
