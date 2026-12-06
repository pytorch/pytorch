"""FlyDSL plain RMSNorm backward kernels and their PyTorch wrapper.

The backward is two launches on one stream:

  * partial: a fixed number of persistent blocks walk the rows in a
    grid-stride loop. Each block writes dx for its rows and keeps the column
    sums of dy * x_hat in registers, then stores them as one fp32 row of a
    (num_programs, N) workspace.
  * reduce: sums the workspace over the programs and stores dweight in the
    weight dtype.

dweight is therefore reduced in a fixed order, without atomics. Rows of 16-bit
data that are at least 4096 wide and a multiple of eight elements move as
128-bit vectors and are read once; every other row moves one element per
thread and is read twice.

The kernels are specialized per (N, dtype, num_programs, arch) and compiled on
first dispatch; flydsl_rmsnorm_impl.py owns the dispatcher predicate that
decides when they are worth using over ATen.
"""

import math

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr

import torch
from torch._native.flydsl.compile_args import make_compile_arg, read_only_tensor
from torch._native.flydsl_utils import _resolve_rocm_arch
from torch._native.instrumentation import instrumented_flydsl_cache
from torch._native.ops.norm.flydsl_rmsnorm_fwd import (
    _dtype_config,
    _dtype_str,
    _get_warp_size,
    _load_vec,
    _make_single_reduction_storage,
    _store_vec,
    _to_elem,
    _to_f32,
)
from torch._native.ops.norm.flydsl_rmsnorm_utils import (
    compute_unit_count,
    normalized_shape_1d,
)


_PARTIAL_THREADS = 512
# Elements of a 16-bit dtype in one 128-bit transfer.
_VEC_WIDTH = 8
# The reduce kernel covers 64 columns per block, with four threads per column
# that each sum every fourth workspace row.
_REDUCE_COLS = 64
_REDUCE_ROW_LANES = 4
_REDUCE_THREADS = _REDUCE_COLS * _REDUCE_ROW_LANES


def _uses_vector_io(n: int, dtype_str: str) -> bool:
    """Whether every thread of the partial kernel has a whole vector to move."""
    return (
        dtype_str in ("f16", "bf16")
        and n >= _PARTIAL_THREADS * _VEC_WIDTH
        and n % _VEC_WIDTH == 0
    )


def _num_programs(rows_m: int, n: int, dtype_str: str, cu_count: int) -> int:
    """Persistent blocks of the partial kernel, as a multiple of the CU count.

    More programs hide more memory latency but leave each one fewer rows, so
    the multiple steps up with the row count. The vector kernel needs fewer.
    Only two values come out per (N, dtype), which bounds the specializations.
    """
    if _uses_vector_io(n, dtype_str):
        return cu_count if rows_m < 8 * cu_count else (3 * cu_count) // 2
    return cu_count if rows_m < 4 * cu_count else 2 * cu_count


def _sum_lanes(vec):
    # Pairwise, in a fixed order, so the result does not depend on fast-math.
    return ((vec[0] + vec[1]) + (vec[2] + vec[3])) + (
        (vec[4] + vec[5]) + (vec[6] + vec[7])
    )


def _build_rmsnorm_bwd_module(
    N: int,
    dtype_str: str,
    num_programs: int,
    arch: str,
):
    WARP_SIZE = _get_warp_size(arch)

    _, elem_bits = _dtype_config(dtype_str)
    use_vec = _uses_vector_io(N, dtype_str)
    io_width = _VEC_WIDTH if use_vec else 1
    io_tiles = (N + io_width - 1) // io_width
    io_steps = (io_tiles + _PARTIAL_THREADS - 1) // _PARTIAL_THREADS
    # Column sums one thread carries across the row loop.
    partial_acc_size = io_steps * io_width
    reduction_slots = (_PARTIAL_THREADS + WARP_SIZE - 1) // WARP_SIZE
    # block_reduce_add's second stage reads slots through one masked wave.
    if reduction_slots > WARP_SIZE:
        raise AssertionError(
            f"block_reduce_add cannot combine {reduction_slots} partial sums "
            f"through one {WARP_SIZE}-lane wave"
        )
    reduce_grid = (N + _REDUCE_COLS - 1) // _REDUCE_COLS

    SharedStorage = _make_single_reduction_storage(reduction_slots)
    ReduceStorage = _make_single_reduction_storage(_REDUCE_THREADS)

    @flyc.kernel(known_block_size=[_PARTIAL_THREADS, 1, 1])
    def rmsnorm_bwd_partial_kernel(
        Input: fx.Tensor,
        Gamma: fx.Tensor,
        DY: fx.Tensor,
        Rstd: fx.Tensor,
        DX: fx.Tensor,
        DWeightPartial: fx.Tensor,
        MIn: fx.Int32,
    ):
        bid = fx.block_idx.x
        tid = fx.thread_idx.x

        elem_dtype = _dtype_config(dtype_str)[0]
        n_float = float(N)
        c_zero_f = fx.Float32(0.0)

        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        reduction_buffer = lds.reduction_buffer.view(fx.make_layout(reduction_slots, 1))

        def wave_reduce_add(x):
            w = x
            for _sh_exp in range_constexpr(int(math.log2(WARP_SIZE))):
                off = WARP_SIZE // (2 << _sh_exp)
                w += gpu.shuffle_xor(w, off, WARP_SIZE)
            return w

        def block_reduce_add(val):
            lane = tid % WARP_SIZE
            wave = tid // WARP_SIZE
            w = wave_reduce_add(val)
            if lane == 0:
                fx.memref_store(w, reduction_buffer, wave)
            gpu.barrier()
            if wave == 0:
                in_range = lane < reduction_slots
                lane_safe = in_range.select(lane, 0)
                v = reduction_buffer[lane_safe]
                ww = in_range.select(v, 0.0)
                ww = wave_reduce_add(ww)
                if lane == 0:
                    fx.memref_store(ww, reduction_buffer, 0)
            gpu.barrier()
            return reduction_buffer[0]

        Input_buf = fx.rocdl.make_buffer_tensor(Input)
        Gamma_buf = fx.rocdl.make_buffer_tensor(Gamma)
        DY_buf = fx.rocdl.make_buffer_tensor(DY)
        Rstd_buf = fx.rocdl.make_buffer_tensor(Rstd)
        DX_buf = fx.rocdl.make_buffer_tensor(DX)
        Partial_buf = fx.rocdl.make_buffer_tensor(DWeightPartial)

        copy_atom_v = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), elem_bits)

        # Gamma is the same for every row, so the vector path keeps it in
        # registers for the whole row loop.
        gamma_local = []
        if const_expr(use_vec):
            gamma_div = fx.logical_divide(Gamma_buf, fx.make_layout(io_width, 1))
            for step in range_constexpr(io_steps):
                io_idx = tid + step * _PARTIAL_THREADS
                is_valid = io_idx < io_tiles
                io_idx_safe = is_valid.select(io_idx, 0)
                gamma_local.append(
                    _load_vec(
                        copy_atom_v, io_width, elem_dtype, gamma_div, io_idx_safe
                    ).to(fx.Float32)
                )

        dweight_partial = fx.Vector.filled(partial_acc_size, 0.0, fx.Float32)
        for row in range(bid, MIn, num_programs):
            row_x = Input_buf[row, None]
            row_dy = DY_buf[row, None]
            row_dx = DX_buf[row, None]
            rstd = Rstd_buf[row]

            if const_expr(use_vec):
                # The vector path addresses a row in tiles of io_width elements.
                tile = fx.make_layout(io_width, 1)
                row_x = fx.logical_divide(row_x, tile)
                row_dy = fx.logical_divide(row_dy, tile)
                row_dx = fx.logical_divide(row_dx, tile)

            # Pass 1: c1 = mean(x_hat * gamma * dy) over the row.
            thread_acc = c_zero_f
            x_local = []
            dy_local = []
            for step in range_constexpr(io_steps):
                io_idx = tid + step * _PARTIAL_THREADS
                is_valid = io_idx < io_tiles
                io_idx_safe = is_valid.select(io_idx, 0)
                if const_expr(use_vec):
                    x_e = _load_vec(
                        copy_atom_v, io_width, elem_dtype, row_x, io_idx_safe
                    )
                    dy_e = _load_vec(
                        copy_atom_v, io_width, elem_dtype, row_dy, io_idx_safe
                    )
                    x_local.append(x_e)
                    dy_local.append(dy_e)
                    gamma = gamma_local[step]
                else:
                    x_e = row_x[io_idx_safe]
                    dy_e = row_dy[io_idx_safe]
                    gamma = _to_f32(dtype_str, Gamma_buf[io_idx_safe])

                x_hat = _to_f32(dtype_str, x_e) * rstd
                wdy = _to_f32(dtype_str, dy_e) * gamma
                prod = x_hat * wdy
                if const_expr(use_vec):
                    prod = _sum_lanes(prod)
                thread_acc = thread_acc + is_valid.select(prod, c_zero_f)

            c1 = block_reduce_add(thread_acc) / n_float

            # Pass 2: dx for this row, and this row's term of every column sum.
            row_dweight = []
            for step in range_constexpr(io_steps):
                io_idx = tid + step * _PARTIAL_THREADS
                is_valid = io_idx < io_tiles
                io_idx_safe = is_valid.select(io_idx, 0)
                if const_expr(use_vec):
                    x_e = x_local[step]
                    dy_e = dy_local[step]
                    gamma = gamma_local[step]
                else:
                    x_e = row_x[io_idx_safe]
                    dy_e = row_dy[io_idx_safe]
                    gamma = _to_f32(dtype_str, Gamma_buf[io_idx_safe])

                dy = _to_f32(dtype_str, dy_e)
                x_hat = _to_f32(dtype_str, x_e) * rstd
                wdy = dy * gamma
                dx = (wdy - x_hat * c1) * rstd
                if io_idx < io_tiles:
                    dx_e = _to_elem(dtype_str, elem_dtype, dx)
                    if const_expr(use_vec):
                        _store_vec(
                            copy_atom_v, io_width, elem_dtype, dx_e, row_dx, io_idx
                        )
                    else:
                        row_dx[io_idx] = dx_e

                # A thread past the row's end sums a value it never stores.
                dw = dy * x_hat
                if const_expr(use_vec):
                    for lane in range_constexpr(io_width):
                        row_dweight.append(dw[lane])
                else:
                    row_dweight.append(dw)

            dweight_partial = dweight_partial + fx.Vector.from_elements(
                row_dweight, fx.Float32
            )
            # The next row's reduction reuses the LDS slots read above.
            gpu.barrier()

        for step in range_constexpr(io_steps):
            io_idx = tid + step * _PARTIAL_THREADS
            if io_idx < io_tiles:
                for lane in range_constexpr(io_width):
                    col = io_idx * io_width + lane
                    Partial_buf[bid * N + col] = dweight_partial[step * io_width + lane]

    @flyc.kernel(known_block_size=[_REDUCE_THREADS, 1, 1])
    def rmsnorm_bwd_dweight_reduce_kernel(
        DWeightPartial: fx.Tensor,
        DWeight: fx.Tensor,
    ):
        bid = fx.block_idx.x
        tid = fx.thread_idx.x
        col_lane = tid % _REDUCE_COLS
        row_lane = tid // _REDUCE_COLS
        col = bid * _REDUCE_COLS + col_lane
        is_valid = col < N
        col_safe = is_valid.select(col, 0)

        elem_dtype = _dtype_config(dtype_str)[0]
        c_zero_f = fx.Float32(0.0)

        Partial_buf = fx.rocdl.make_buffer_tensor(DWeightPartial)
        DWeight_buf = fx.rocdl.make_buffer_tensor(DWeight)

        lds = fx.SharedAllocator().allocate(ReduceStorage).peek()
        lane_sums = lds.reduction_buffer.view(fx.make_layout(_REDUCE_THREADS, 1))

        acc = c_zero_f
        for row_base in range(0, num_programs, _REDUCE_ROW_LANES):
            partial_row = row_base + row_lane
            row_valid = partial_row < num_programs
            partial_row_safe = row_valid.select(partial_row, 0)
            value = Partial_buf[partial_row_safe * N + col_safe]
            acc = acc + row_valid.select(value, c_zero_f)
        fx.memref_store(acc, lane_sums, tid)
        gpu.barrier()

        if row_lane == 0:
            if col < N:
                total = c_zero_f
                for lane in range_constexpr(_REDUCE_ROW_LANES):
                    total = total + lane_sums[lane * _REDUCE_COLS + col_lane]
                DWeight_buf[col] = _to_elem(dtype_str, elem_dtype, total)

    @flyc.jit
    def launch_rmsnorm_bwd(
        Input: fx.Tensor,
        Gamma: fx.Tensor,
        DY: fx.Tensor,
        Rstd: fx.Tensor,
        DX: fx.Tensor,
        DWeight: fx.Tensor,
        DWeightPartial: fx.Tensor,
        m_in: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        partial = rmsnorm_bwd_partial_kernel(
            Input, Gamma, DY, Rstd, DX, DWeightPartial, m_in
        )
        partial.launch(
            grid=(num_programs, 1, 1),
            block=(_PARTIAL_THREADS, 1, 1),
            stream=stream,
        )
        reduce = rmsnorm_bwd_dweight_reduce_kernel(DWeightPartial, DWeight)
        reduce.launch(
            grid=(reduce_grid, 1, 1),
            block=(_REDUCE_THREADS, 1, 1),
            stream=stream,
        )

    return launch_rmsnorm_bwd


@instrumented_flydsl_cache(
    "aten::_fused_rms_norm_backward",
    key_fn=lambda n, dtype, num_programs, arch, backend, device_index, *a, **k: (
        f"bwd N={n} {dtype} programs={num_programs} {arch} "
        f"backend={backend} device={device_index}"
    ),
)
def _compile_rmsnorm_bwd(
    n: int,
    dtype: str,
    num_programs: int,
    arch: str,
    backend: str,
    device_index: int,
    *,
    compile_args,
) -> flyc.CompiledFunction:
    # backend and device_index are explicit cache keys, as in the forward: the
    # returned callable holds context-local module/function handles.
    del backend, device_index
    (
        input_2d,
        weight,
        grad_out_2d,
        rstd,
        grad_input_2d,
        grad_weight,
        partial,
        rows_m,
        stream,
    ) = compile_args
    launch = _build_rmsnorm_bwd_module(n, dtype, num_programs, arch)
    return flyc.compile(
        launch,
        make_compile_arg(input_2d, read_only=True),
        flyc.from_torch_tensor(read_only_tensor(weight)),
        make_compile_arg(grad_out_2d, read_only=True),
        make_compile_arg(rstd, read_only=True),
        make_compile_arg(grad_input_2d),
        flyc.from_torch_tensor(grad_weight),
        flyc.from_torch_tensor(partial),
        rows_m,
        stream,
    )


def rmsnorm_bwd(
    grad_out: torch.Tensor,
    input: torch.Tensor,
    normalized_shape,
    rstd: torch.Tensor,
    weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run FlyDSL backward and return ATen's (grad_input, grad_weight) pair.

    ``rstd`` is the forward's second output: fp32, one value per row.
    """
    n = normalized_shape_1d(normalized_shape)
    if n is None:
        raise ValueError("FlyDSL RMSNorm currently requires one normalized dimension")

    device_index = input.device.index
    arch: str = _resolve_rocm_arch(device_index)  # pyrefly: ignore[bad-assignment]
    dtype_str = _dtype_str(input.dtype)

    rows_m = input.numel() // n
    num_programs = _num_programs(rows_m, n, dtype_str, compute_unit_count(device_index))

    # Keep the launch buffers rank-stable, as in the forward: every dim but the
    # first is baked into the specialization.
    is_2d = input.ndim == 2
    input_2d = input if is_2d else input.reshape(rows_m, n)
    grad_out_2d = grad_out if is_2d else grad_out.reshape(rows_m, n)
    rstd_flat = rstd.reshape(rows_m)
    grad_input_2d = torch.empty_like(input_2d)
    grad_weight = torch.empty_like(weight)
    # Written in full by the partial kernel and read only by the reduce kernel.
    partial = torch.empty(num_programs * n, device=input.device, dtype=torch.float32)

    def _launch(stream) -> None:
        compiled = _compile_rmsnorm_bwd(
            n,
            dtype_str,
            num_programs,
            arch,
            flyc.compile_backend_name(),
            device_index,
            compile_args=(
                input_2d,
                weight,
                grad_out_2d,
                rstd_flat,
                grad_input_2d,
                grad_weight,
                partial,
                rows_m,
                stream,
            ),
        )
        compiled(
            read_only_tensor(input_2d),
            read_only_tensor(weight),
            read_only_tensor(grad_out_2d),
            read_only_tensor(rstd_flat),
            grad_input_2d,
            grad_weight,
            partial,
            rows_m,
            stream,
        )

    # Same launch discipline as the forward: no device guard when the tensors
    # are on the current device, and the raw stream on hit and miss paths.
    if torch.cuda.current_device() == device_index:
        _launch(torch._C._cuda_getCurrentRawStream(device_index))
    else:
        with torch.cuda.device(device_index):
            _launch(torch._C._cuda_getCurrentRawStream(device_index))

    grad_input = grad_input_2d if is_2d else grad_input_2d.view(input.shape)
    return grad_input, grad_weight


def clear_rmsnorm_bwd_caches() -> None:
    """Clear native-op-level compile caches (used by tests/benchmarks)."""

    _compile_rmsnorm_bwd.cache_clear()  # pyrefly: ignore[missing-attribute]


def rmsnorm_bwd_cache_info() -> dict[str, object]:
    """Return backward cache statistics for diagnostics."""

    return {
        "bwd": _compile_rmsnorm_bwd.cache_info(),  # pyrefly: ignore[missing-attribute]
    }
