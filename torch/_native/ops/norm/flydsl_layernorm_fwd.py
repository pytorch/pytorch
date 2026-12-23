"""FlyDSL LayerNorm forward kernels and their PyTorch wrapper.

Two kernels, laid out like the RMSNorm forward ones: one row per block, and
several rows per block for short rows. Both read a row once, as 128-bit
vectors plus a scalar tail, keep it in registers and pass over the registers
three times: the sum, the squared deviations from the mean, the output.

The variance is the mean squared deviation from the row mean. The cheaper
E[x^2] - mean^2 needs one reduction instead of two, but in float32 it loses
the variance of a row whose mean is large against its spread.

The kernel builders are specialized per (N, dtype, arch) and compiled on first
dispatch; flydsl_layernorm_impl.py owns the dispatcher predicate that decides
when they are worth using over ATen.
"""

import math

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, math as fmath, range_constexpr

import torch
from torch._native.flydsl.compile_args import make_compile_arg, read_only_tensor
from torch._native.flydsl_utils import _resolve_rocm_arch
from torch._native.instrumentation import instrumented_flydsl_cache
from torch._native.ops.norm.flydsl_rmsnorm_fwd import (
    _dtype_config,
    _forward_block_threads,
    _get_warp_size,
    _load_vec,
    _small_n_geometry,
    _store_vec,
    _to_elem,
    _to_f32,
)
from torch._native.ops.norm.flydsl_rmsnorm_utils import (
    normalized_shape_1d,
    SUPPORTED_DTYPES,
)


# Rows of up to this many bytes use the small-N kernel, which puts several
# rows in a block. Wider rows get a block each. Measured on gfx950, the
# small-N kernel was faster for every 16-bit row from 4608 to 5632 bytes
# and slower for some from 6144. float32 is even at this limit.
SMALL_N_MAX_ROW_BYTES = 5632


def _make_two_reduction_storage(reduction_slots: int):
    """Shared storage for the two block reductions of one row.

    The second reduction starts with no barrier after the first one's result
    is read, so the two must not share a buffer.
    """

    @fx.struct
    class SharedStorage:
        sum_buffer: fx.Array[fx.Float32, reduction_slots, 16]
        sq_buffer: fx.Array[fx.Float32, reduction_slots, 16]

    return SharedStorage


def _dtype_str(dtype: torch.dtype) -> str:
    try:
        return SUPPORTED_DTYPES[dtype]
    except KeyError as exc:
        raise TypeError(f"unsupported LayerNorm dtype for FlyDSL: {dtype}") from exc


def _sum_lanes(vec, width: int):
    total = vec[0]
    for lane_i in range_constexpr(1, width):
        total = total + vec[lane_i]
    return total


def _build_layernorm_module(
    N: int,
    dtype_str: str,
    arch: str,
):
    """Forward with one row per block."""
    WARP_SIZE = _get_warp_size(arch)

    block_threads = _forward_block_threads(N)
    _, elem_bits = _dtype_config(dtype_str)
    vec_width = 128 // elem_bits
    reduction_slots = (block_threads + WARP_SIZE - 1) // WARP_SIZE
    # block_reduce_add's second stage reads slots through one masked wave.
    if reduction_slots > WARP_SIZE:
        raise AssertionError(
            f"block_reduce_add cannot combine {reduction_slots} partial sums "
            f"through one {WARP_SIZE}-lane wave"
        )

    SharedStorage = _make_two_reduction_storage(reduction_slots)

    @flyc.kernel(known_block_size=[block_threads, 1, 1])
    def layernorm_kernel(
        Input: fx.Tensor,
        Gamma: fx.Tensor,
        Beta: fx.Tensor,
        Output: fx.Tensor,
        Mean: fx.Tensor,
        Rstd: fx.Tensor,
        Eps: fx.Float32,
    ):
        bid = fx.block_idx.x
        tid = fx.thread_idx.x

        elem_dtype = _dtype_config(dtype_str)[0]
        n_float = float(N)

        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        slot_layout = fx.make_layout(reduction_slots, 1)
        sum_buffer = lds.sum_buffer.view(slot_layout)
        sq_buffer = lds.sq_buffer.view(slot_layout)

        def wave_reduce_add(x):
            w = x
            for _sh_exp in range_constexpr(int(math.log2(WARP_SIZE))):
                off = WARP_SIZE // (2 << _sh_exp)
                w += gpu.shuffle_xor(w, off, WARP_SIZE)
            return w

        def block_reduce_add(val, buffer):
            lane = tid % WARP_SIZE
            wave = tid // WARP_SIZE
            w = wave_reduce_add(val)
            if lane == 0:
                fx.memref_store(w, buffer, wave)
            gpu.barrier()
            if wave == 0:
                in_range = lane < reduction_slots
                lane_safe = in_range.select(lane, 0)
                v = buffer[lane_safe]
                ww = in_range.select(v, 0.0)
                ww = wave_reduce_add(ww)
                if lane == 0:
                    fx.memref_store(ww, buffer, 0)
            gpu.barrier()
            return buffer[0]

        Input_buf = fx.rocdl.make_buffer_tensor(Input)
        Output_buf = fx.rocdl.make_buffer_tensor(Output)
        Gamma_buf = fx.rocdl.make_buffer_tensor(Gamma)
        Beta_buf = fx.rocdl.make_buffer_tensor(Beta)

        row_in = Input_buf[bid, None]
        row_out = Output_buf[bid, None]

        full_vecs = N // vec_width
        vec_steps = (full_vecs + block_threads - 1) // block_threads
        scalar_tail_start = full_vecs * vec_width
        scalar_tail_elems = N - scalar_tail_start

        copy_atom_v = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), elem_bits)
        vec_layout = fx.make_layout(vec_width, 1)
        in_div = fx.logical_divide(row_in, vec_layout)
        out_vec_div = fx.logical_divide(row_out, vec_layout)
        gamma_vec_div = fx.logical_divide(Gamma_buf, vec_layout)
        beta_vec_div = fx.logical_divide(Beta_buf, vec_layout)

        c_zero_f = fx.Float32(0.0)
        # The row as float32, and its deviations from the mean.
        local = []
        centered = []
        tail_x = c_zero_f

        thread_sum = c_zero_f
        for step in range_constexpr(vec_steps):
            vec_idx = tid + step * block_threads
            is_valid = vec_idx < full_vecs
            vec_idx_safe = is_valid.select(vec_idx, 0)
            vec = _load_vec(copy_atom_v, vec_width, elem_dtype, in_div, vec_idx_safe)
            x = vec.to(fx.Float32)
            local.append(x)
            thread_sum = thread_sum + is_valid.select(
                _sum_lanes(x, vec_width), c_zero_f
            )

        if const_expr(scalar_tail_elems > 0):
            tail_valid = tid < scalar_tail_elems
            tail_idx = scalar_tail_start + tid
            tail_x_e = row_in[tail_valid.select(tail_idx, 0)]
            tail_x = _to_f32(dtype_str, tail_x_e)
            thread_sum = thread_sum + tail_valid.select(tail_x, c_zero_f)

        mean = block_reduce_add(thread_sum, sum_buffer) / n_float

        thread_sq = c_zero_f
        for step in range_constexpr(vec_steps):
            vec_idx = tid + step * block_threads
            is_valid = vec_idx < full_vecs
            d = local[step] - mean
            centered.append(d)
            thread_sq = thread_sq + is_valid.select(
                _sum_lanes(d * d, vec_width), c_zero_f
            )

        if const_expr(scalar_tail_elems > 0):
            tail_valid = tid < scalar_tail_elems
            tail_x = tail_x - mean
            thread_sq = thread_sq + tail_valid.select(tail_x * tail_x, c_zero_f)

        var = block_reduce_add(thread_sq, sq_buffer) / n_float
        rstd = fmath.rsqrt(var + Eps, fastmath="fast")

        # native_layer_norm returns both; ATen's backward reads them.
        if tid == 0:
            Mean[bid] = mean
            Rstd[bid] = rstd

        for step in range_constexpr(vec_steps):
            vec_idx = tid + step * block_threads
            if vec_idx < full_vecs:
                g = _load_vec(
                    copy_atom_v, vec_width, elem_dtype, gamma_vec_div, vec_idx
                ).to(fx.Float32)
                b = _load_vec(
                    copy_atom_v, vec_width, elem_dtype, beta_vec_div, vec_idx
                ).to(fx.Float32)
                y = (centered[step] * rstd) * g + b
                out_e = _to_elem(dtype_str, elem_dtype, y)
                _store_vec(
                    copy_atom_v, vec_width, elem_dtype, out_e, out_vec_div, vec_idx
                )

        if const_expr(scalar_tail_elems > 0):
            tail_valid = tid < scalar_tail_elems
            tail_idx = scalar_tail_start + tid
            if tail_valid:
                g = _to_f32(dtype_str, Gamma_buf[tail_idx])
                b = _to_f32(dtype_str, Beta_buf[tail_idx])
                y = (tail_x * rstd) * g + b
                row_out[tail_idx] = _to_elem(dtype_str, elem_dtype, y)

    @flyc.jit
    def launch_layernorm(
        Input: fx.Tensor,
        Gamma: fx.Tensor,
        Beta: fx.Tensor,
        Output: fx.Tensor,
        Mean: fx.Tensor,
        Rstd: fx.Tensor,
        m_in: fx.Int32,
        eps: fx.Float32,
        stream: fx.Stream = fx.Stream(None),
    ):
        launcher = layernorm_kernel(Input, Gamma, Beta, Output, Mean, Rstd, eps)
        launcher.launch(
            grid=(m_in, 1, 1),
            block=(block_threads, 1, 1),
            stream=stream,
        )

    return launch_layernorm


def _uses_small_n_kernel(n: int, dtype_str: str) -> bool:
    return n * (_dtype_config(dtype_str)[1] // 8) <= SMALL_N_MAX_ROW_BYTES


def _build_layernorm_small_n_module(
    N: int,
    dtype_str: str,
    arch: str,
):
    """Forward with several rows per block and one wave or less per row.

    Same three passes as the one-row-per-block kernel above. A row's threads
    all sit in one wave, so they reduce with wave shuffles alone and the kernel
    has no shared memory and no barrier.
    """
    WARP_SIZE = _get_warp_size(arch)
    rows_per_block, threads_per_row = _small_n_geometry(N, WARP_SIZE)
    block_threads = rows_per_block * threads_per_row

    _, elem_bits = _dtype_config(dtype_str)
    vec_width = 128 // elem_bits
    full_vecs = N // vec_width
    vec_steps = (full_vecs + threads_per_row - 1) // threads_per_row
    scalar_tail_start = full_vecs * vec_width
    # Fewer than vec_width elements, so one thread each is enough.
    scalar_tail_elems = N - scalar_tail_start

    @flyc.kernel(known_block_size=[block_threads, 1, 1])
    def layernorm_small_n_kernel(
        Input: fx.Tensor,
        Gamma: fx.Tensor,
        Beta: fx.Tensor,
        Output: fx.Tensor,
        Mean: fx.Tensor,
        Rstd: fx.Tensor,
        MIn: fx.Int32,
        Eps: fx.Float32,
    ):
        bid = fx.block_idx.x
        tid = fx.thread_idx.x
        lane = tid % threads_per_row
        row = bid * rows_per_block + tid // threads_per_row

        # The last block may hold fewer rows than rows_per_block.
        if row < MIn:
            elem_dtype = _dtype_config(dtype_str)[0]
            n_float = float(N)
            c_zero_f = fx.Float32(0.0)

            Input_buf = fx.rocdl.make_buffer_tensor(Input)
            Output_buf = fx.rocdl.make_buffer_tensor(Output)
            Gamma_buf = fx.rocdl.make_buffer_tensor(Gamma)
            Beta_buf = fx.rocdl.make_buffer_tensor(Beta)

            row_in = Input_buf[row, None]
            row_out = Output_buf[row, None]

            copy_atom_v = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), elem_bits)
            vec_layout = fx.make_layout(vec_width, 1)
            in_div = fx.logical_divide(row_in, vec_layout)
            out_vec_div = fx.logical_divide(row_out, vec_layout)
            gamma_vec_div = fx.logical_divide(Gamma_buf, vec_layout)
            beta_vec_div = fx.logical_divide(Beta_buf, vec_layout)

            def row_reduce_add(x):
                w = x
                for _sh_exp in range_constexpr(int(math.log2(threads_per_row))):
                    off = threads_per_row // (2 << _sh_exp)
                    w += gpu.shuffle_xor(w, off, threads_per_row)
                return w

            # The row as float32, and its deviations from the mean.
            local = []
            centered = []
            tail_x = c_zero_f

            thread_sum = c_zero_f
            for step in range_constexpr(vec_steps):
                vec_idx = lane + step * threads_per_row
                is_valid = vec_idx < full_vecs
                vec_idx_safe = is_valid.select(vec_idx, 0)
                vec = _load_vec(
                    copy_atom_v, vec_width, elem_dtype, in_div, vec_idx_safe
                )
                x = vec.to(fx.Float32)
                local.append(x)
                thread_sum = thread_sum + is_valid.select(
                    _sum_lanes(x, vec_width), c_zero_f
                )

            if const_expr(scalar_tail_elems > 0):
                tail_valid = lane < scalar_tail_elems
                tail_idx = scalar_tail_start + lane
                tail_x_e = row_in[tail_valid.select(tail_idx, 0)]
                tail_x = _to_f32(dtype_str, tail_x_e)
                thread_sum = thread_sum + tail_valid.select(tail_x, c_zero_f)

            mean = row_reduce_add(thread_sum) / n_float

            thread_sq = c_zero_f
            for step in range_constexpr(vec_steps):
                vec_idx = lane + step * threads_per_row
                is_valid = vec_idx < full_vecs
                d = local[step] - mean
                centered.append(d)
                thread_sq = thread_sq + is_valid.select(
                    _sum_lanes(d * d, vec_width), c_zero_f
                )

            if const_expr(scalar_tail_elems > 0):
                tail_valid = lane < scalar_tail_elems
                tail_x = tail_x - mean
                thread_sq = thread_sq + tail_valid.select(tail_x * tail_x, c_zero_f)

            var = row_reduce_add(thread_sq) / n_float
            rstd = fmath.rsqrt(var + Eps, fastmath="fast")

            # native_layer_norm returns both; ATen's backward reads them.
            if lane == 0:
                Mean[row] = mean
                Rstd[row] = rstd

            for step in range_constexpr(vec_steps):
                vec_idx = lane + step * threads_per_row
                if vec_idx < full_vecs:
                    g = _load_vec(
                        copy_atom_v, vec_width, elem_dtype, gamma_vec_div, vec_idx
                    ).to(fx.Float32)
                    b = _load_vec(
                        copy_atom_v, vec_width, elem_dtype, beta_vec_div, vec_idx
                    ).to(fx.Float32)
                    y = (centered[step] * rstd) * g + b
                    out_e = _to_elem(dtype_str, elem_dtype, y)
                    _store_vec(
                        copy_atom_v, vec_width, elem_dtype, out_e, out_vec_div, vec_idx
                    )

            if const_expr(scalar_tail_elems > 0):
                tail_valid = lane < scalar_tail_elems
                tail_idx = scalar_tail_start + lane
                if tail_valid:
                    g = _to_f32(dtype_str, Gamma_buf[tail_idx])
                    b = _to_f32(dtype_str, Beta_buf[tail_idx])
                    y = (tail_x * rstd) * g + b
                    row_out[tail_idx] = _to_elem(dtype_str, elem_dtype, y)

    @flyc.jit
    def launch_layernorm_small_n(
        Input: fx.Tensor,
        Gamma: fx.Tensor,
        Beta: fx.Tensor,
        Output: fx.Tensor,
        Mean: fx.Tensor,
        Rstd: fx.Tensor,
        m_in: fx.Int32,
        eps: fx.Float32,
        stream: fx.Stream = fx.Stream(None),
    ):
        launcher = layernorm_small_n_kernel(
            Input, Gamma, Beta, Output, Mean, Rstd, m_in, eps
        )
        launcher.launch(
            grid=((m_in + rows_per_block - 1) // rows_per_block, 1, 1),
            block=(block_threads, 1, 1),
            stream=stream,
        )

    return launch_layernorm_small_n


@instrumented_flydsl_cache(
    "aten::native_layer_norm",
    key_fn=lambda n, dtype, arch, backend, device_index, *a, **k: (
        f"fwd N={n} {dtype} {arch} backend={backend} device={device_index}"
    ),
)
def _compile_layernorm_fwd(
    n: int,
    dtype: str,
    arch: str,
    backend: str,
    device_index: int,
    *,
    compile_args,
) -> flyc.CompiledFunction:
    # These are explicit cache keys: FlyDSL reads the backend from its environment
    # and the device from the active HIP context. It reuses compiled artifacts
    # across devices, but the returned callable contains context-local
    # module/function handles and must be cached per device.
    del backend, device_index
    input_2d, weight, bias, output_2d, mean, rstd, rows_m, eps, stream = compile_args
    # The choice depends on (n, dtype) alone, which the cache key already holds.
    if _uses_small_n_kernel(n, dtype):
        launch = _build_layernorm_small_n_module(n, dtype, arch)
    else:
        launch = _build_layernorm_module(n, dtype, arch)
    return flyc.compile(
        launch,
        make_compile_arg(input_2d, read_only=True),
        flyc.from_torch_tensor(read_only_tensor(weight)),
        flyc.from_torch_tensor(read_only_tensor(bias)),
        make_compile_arg(output_2d),
        make_compile_arg(mean),
        make_compile_arg(rstd),
        rows_m,
        eps,
        stream,
    )


def layernorm_fwd(
    input: torch.Tensor,
    normalized_shape,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run FlyDSL forward and return ATen's (output, mean, rstd) triple."""
    n = normalized_shape_1d(normalized_shape)
    if n is None:
        raise ValueError("FlyDSL LayerNorm currently requires one normalized dimension")

    device_index = input.device.index
    arch: str = _resolve_rocm_arch(device_index)  # pyrefly: ignore[bad-assignment]

    rows_m = input.numel() // n
    input_shape = input.shape

    is_2d = input.ndim == 2
    input_2d = input if is_2d else input.reshape(rows_m, n)
    # Keep the launch buffers rank-stable: make_compile_arg bakes rank (and
    # every dim except 0) into the specialization, while the cache key is only
    # (N, dtype, arch, backend, device). View to the ATen stat shape on return.
    output_2d = torch.empty_like(input_2d)
    mean_flat = torch.empty(rows_m, device=input.device, dtype=torch.float32)
    rstd_flat = torch.empty(rows_m, device=input.device, dtype=torch.float32)

    def _launch(stream) -> None:
        compiled = _compile_layernorm_fwd(
            n,
            _dtype_str(input.dtype),
            arch,
            flyc.compile_backend_name(),
            device_index,
            compile_args=(
                input_2d,
                weight,
                bias,
                output_2d,
                mean_flat,
                rstd_flat,
                rows_m,
                float(eps),
                stream,
            ),
        )
        compiled(
            read_only_tensor(input_2d),
            read_only_tensor(weight),
            read_only_tensor(bias),
            output_2d,
            mean_flat,
            rstd_flat,
            rows_m,
            float(eps),
            stream,
        )

    # Same launch discipline as the RMSNorm forward: no device guard when the
    # tensors are on the current device, and the raw stream on hit and miss
    # paths so CUDA graph capture never constructs a Python Stream object.
    if torch.cuda.current_device() == device_index:
        _launch(torch._C._cuda_getCurrentRawStream(device_index))
    else:
        with torch.cuda.device(device_index):
            _launch(torch._C._cuda_getCurrentRawStream(device_index))

    stat_shape = (*input_shape[:-1], 1)
    output = output_2d if is_2d else output_2d.view(input_shape)
    return output, mean_flat.view(stat_shape), rstd_flat.view(stat_shape)


def clear_layernorm_caches() -> None:
    """Clear native-op-level compile caches (used by tests/benchmarks)."""

    # flydsl_jit_cache attaches cache_clear/cache_info at runtime and
    # instrument_flydsl_compile forwards them, so neither is on the declared
    # Callable type.
    _compile_layernorm_fwd.cache_clear()  # pyrefly: ignore[missing-attribute]


def layernorm_cache_info() -> dict[str, object]:
    """Return forward cache statistics for diagnostics."""

    return {
        "fwd": _compile_layernorm_fwd.cache_info(),  # pyrefly: ignore[missing-attribute]
    }
