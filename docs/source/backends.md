```{eval-rst}
.. role:: hidden
    :class: hidden-section
```

# torch.backends

```{eval-rst}
.. automodule:: torch.backends
```

`torch.backends` controls the behavior of various backends that PyTorch supports.

These backends include:

- `torch.backends.cpu`
- `torch.backends.cuda`
- `torch.backends.cudnn`
- `torch.backends.cusparselt`
- `torch.backends.mha`
- `torch.backends.mps`
- `torch.backends.mkl`
- `torch.backends.mkldnn`
- `torch.backends.nnpack`
- `torch.backends.openmp`
- `torch.backends.opt_einsum`
- `torch.backends.python_native`
- `torch.backends.xeon`

## torch.backends.cpu

```{eval-rst}
.. automodule:: torch.backends.cpu
```

```{eval-rst}
.. autofunction::  torch.backends.cpu.get_cpu_capability
```

## torch.backends.cuda

```{eval-rst}
.. automodule:: torch.backends.cuda
```

```{eval-rst}
.. autofunction::  torch.backends.cuda.is_built
```

```{eval-rst}
.. currentmodule:: torch.backends.cuda.matmul
```

```{eval-rst}
.. attribute::  fp32_precision

    A :class:`str` that controls the internal computation precision of CUDA
    matrix multiplications with FP32 inputs and outputs. Supported values are
    ``"ieee"``, ``"tf32"``, and ``"bfx9"``. The ``"bfx9"`` value allows
    cuBLAS BF16x9 and requires a PyTorch build with CUDA 12.9 or newer. BF16x9
    emulation is available on NVIDIA GPUs with compute capability 10.0 or 10.3;
    cuBLAS uses native FP32 on other architectures. See :ref:`tf32_on_ampere`.
```

```{eval-rst}
.. attribute::  allow_tf32

    A :class:`bool` that controls whether TensorFloat-32 tensor cores may be used in matrix
    multiplications on Ampere or newer GPUs. allow_tf32 is going to be deprecated. See :ref:`tf32_on_ampere`.
```

```{eval-rst}
.. attribute::  allow_fp16_reduced_precision_reduction

    A :class:`bool` that controls whether reduced precision reductions (e.g.,
    with fp16 accumulation type) are allowed with fp16 GEMMs.
    For tuple assignment and split-k behavior, see
    :ref:`Reduced Precision Reduction in FP16 GEMMs <fp16reducedprecision>`.
```

```{eval-rst}
.. attribute::  allow_fp16_reduced_precision_reduction_split_k

    A readonly :class:`bool` that reports whether split-K heuristics may be used
    for fp16 GEMMs when dispatching to cuBLASLt. For how this value is
    controlled, see
    :ref:`Reduced Precision Reduction in FP16 GEMMs <fp16reducedprecision>`.
```

```{eval-rst}
.. attribute::  prefer_cublaslt_grouped_gemm

    A :class:`bool` that controls whether supported grouped GEMMs prefer the
    cuBLASLt backend.
```

```{eval-rst}
.. attribute::  allow_bf16_reduced_precision_reduction

    A :class:`bool` that controls whether reduced precision reductions are
    allowed with bf16 GEMMs.
    For tuple assignment and split-k behavior, see
    :ref:`Reduced Precision Reduction in BF16 GEMMs <bf16reducedprecision>`.
```

```{eval-rst}
.. attribute::  allow_bf16_reduced_precision_reduction_split_k

    A readonly :class:`bool` that reports whether split-K heuristics may be used
    for bf16 GEMMs when dispatching to cuBLASLt. For how this value is
    controlled, see
    :ref:`Reduced Precision Reduction in BF16 GEMMs <bf16reducedprecision>`.
```

```{eval-rst}
.. currentmodule:: torch.backends.cuda
```

```{eval-rst}
.. attribute::  cufft_plan_cache

    ``cufft_plan_cache`` contains the cuFFT plan caches for each CUDA device.
    Query a specific device `i`'s cache via `torch.backends.cuda.cufft_plan_cache[i]`.

    .. currentmodule:: torch.backends.cuda.cufft_plan_cache
    .. attribute::  size

        A readonly :class:`int` that shows the number of plans currently in a cuFFT plan cache.

    .. attribute::  max_size

        A :class:`int` that controls the capacity of a cuFFT plan cache.

    .. method::  clear()

        Clears a cuFFT plan cache.
```

```{eval-rst}
.. autofunction:: torch.backends.cuda.preferred_blas_library
```

```{eval-rst}
.. autofunction:: torch.backends.cuda.cublas_workspace_size
```

```{eval-rst}
.. autofunction:: torch.backends.cuda.cublaslt_workspace_size
```

```{eval-rst}
.. autofunction:: torch.backends.cuda.blas_workspace_size
```

```{eval-rst}
.. autofunction:: torch.backends.cuda.preferred_rocm_fa_library
```

```{eval-rst}
.. autofunction:: torch.backends.cuda.is_ck_sdpa_available
```

```{eval-rst}
.. autofunction:: torch.backends.cuda.preferred_linalg_library
```

```{eval-rst}
.. autoclass:: torch.backends.cuda.SDPAParams
```

```{eval-rst}
.. autofunction:: torch.backends.cuda.flash_sdp_enabled
```

```{eval-rst}
.. autofunction:: torch.backends.cuda.enable_mem_efficient_sdp
```

```{eval-rst}
.. autofunction:: torch.backends.cuda.mem_efficient_sdp_enabled
```

```{eval-rst}
.. autofunction:: torch.backends.cuda.enable_flash_sdp
```

```{eval-rst}
.. autofunction:: torch.backends.cuda.math_sdp_enabled
```

```{eval-rst}
.. autofunction:: torch.backends.cuda.enable_math_sdp
```

```{eval-rst}
.. autofunction:: torch.backends.cuda.fp16_bf16_reduction_math_sdp_allowed
```

```{eval-rst}
.. autofunction:: torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp
```

```{eval-rst}
.. autofunction:: torch.backends.cuda.cudnn_sdp_enabled
```

```{eval-rst}
.. autofunction:: torch.backends.cuda.enable_cudnn_sdp
```

```{eval-rst}
.. autofunction:: torch.backends.cuda.is_flash_attention_available
```

```{eval-rst}
.. autofunction:: torch.backends.cuda.can_use_flash_attention
```

```{eval-rst}
.. autofunction:: torch.backends.cuda.can_use_efficient_attention
```

```{eval-rst}
.. autofunction:: torch.backends.cuda.can_use_cudnn_attention
```

```{eval-rst}
.. autofunction:: torch.backends.cuda.sdp_kernel
```

## torch.backends.cudnn

```{eval-rst}
.. automodule:: torch.backends.cudnn
```

```{eval-rst}
.. autofunction:: torch.backends.cudnn.version
```

```{eval-rst}
.. autofunction:: torch.backends.cudnn.is_available
```

```{eval-rst}
.. attribute::  enabled

    A :class:`bool` that controls whether cuDNN is enabled.
```

```{eval-rst}
.. attribute::  allow_tf32

    A :class:`bool` that controls where TensorFloat-32 tensor cores may be used in cuDNN
    convolutions on Ampere or newer GPUs. allow_tf32 is going to be deprecated. See :ref:`tf32_on_ampere`.
```

```{eval-rst}
.. attribute::  deterministic

    A :class:`bool` that, if True, causes cuDNN to only use deterministic convolution algorithms.
    See also :func:`torch.are_deterministic_algorithms_enabled` and
    :func:`torch.use_deterministic_algorithms`.
```

```{eval-rst}
.. attribute::  benchmark

    A :class:`bool` that, if True, causes cuDNN to benchmark multiple convolution algorithms
    and select the fastest.
```

```{eval-rst}
.. attribute::  benchmark_limit

    A :class:`int` that specifies the maximum number of cuDNN convolution algorithms to try when
    `torch.backends.cudnn.benchmark` is True. Set `benchmark_limit` to zero to try every
    available algorithm. Note that this setting only affects convolutions dispatched via the
    cuDNN v8 API.
```

```{eval-rst}
.. py:module:: torch.backends.cudnn.rnn
```

## torch.backends.cusparselt

```{eval-rst}
.. automodule:: torch.backends.cusparselt
```

```{eval-rst}
.. autofunction:: torch.backends.cusparselt.version
```

```{eval-rst}
.. autofunction:: torch.backends.cusparselt.is_available
```

```{eval-rst}
.. autofunction:: torch.backends.cusparselt.get_max_alg_id
```

## torch.backends.mha

```{eval-rst}
.. automodule:: torch.backends.mha
```

```{eval-rst}
.. autofunction::  torch.backends.mha.get_fastpath_enabled
```

```{eval-rst}
.. autofunction::  torch.backends.mha.set_fastpath_enabled

```

## torch.backends.miopen

```{eval-rst}
.. automodule:: torch.backends.miopen
```

```{eval-rst}
.. attribute::  immediate

    A :class:`bool` that, if True, causes MIOpen to use Immediate Mode
    (https://rocm.docs.amd.com/projects/MIOpen/en/latest/how-to/find-and-immediate.html).
```

## torch.backends.mps

```{eval-rst}
.. automodule:: torch.backends.mps
```

```{eval-rst}
.. autofunction::  torch.backends.mps.is_available
```

```{eval-rst}
.. autofunction::  torch.backends.mps.is_built

```

```{eval-rst}
.. autofunction::  torch.backends.mps.is_mpp_available
```

```{eval-rst}
.. autofunction::  torch.backends.mps.get_core_count
```

```{eval-rst}
.. autofunction::  torch.backends.mps.get_name
```

```{eval-rst}
.. autofunction::  torch.backends.mps.is_macos13_or_newer
```

```{eval-rst}
.. autofunction::  torch.backends.mps.is_macos_or_newer
```

## torch.backends.mkl

```{eval-rst}
.. automodule:: torch.backends.mkl
```

```{eval-rst}
.. autofunction::  torch.backends.mkl.is_available
```

```{eval-rst}
.. autoclass::  torch.backends.mkl.verbose

```

## torch.backends.mkldnn

```{eval-rst}
.. automodule:: torch.backends.mkldnn
```

```{eval-rst}
.. autofunction::  torch.backends.mkldnn.is_available
```

```{eval-rst}
.. autoclass::  torch.backends.mkldnn.verbose
```

## torch.backends.nnpack

```{eval-rst}
.. automodule:: torch.backends.nnpack
```

```{eval-rst}
.. autofunction::  torch.backends.nnpack.is_available
```

```{eval-rst}
.. autofunction::  torch.backends.nnpack.flags
```

```{eval-rst}
.. autofunction::  torch.backends.nnpack.set_flags
```

## torch.backends.openmp

```{eval-rst}
.. automodule:: torch.backends.openmp
```

```{eval-rst}
.. autofunction::  torch.backends.openmp.is_available
```

% Docs for other backends need to be added here.
% Automodules are just here to ensure checks run but they don't actually
% add anything to the rendered page for now.

```{eval-rst}
.. py:module:: torch.backends.quantized
```

```{eval-rst}
.. py:module:: torch.backends.xnnpack
```

```{eval-rst}
.. py:module:: torch.backends.kleidiai

.. autofunction:: torch.backends.kleidiai.is_available
```

## torch.backends.opt_einsum

```{eval-rst}
.. automodule:: torch.backends.opt_einsum
```

```{eval-rst}
.. autofunction:: torch.backends.opt_einsum.is_available
```

```{eval-rst}
.. autofunction:: torch.backends.opt_einsum.get_opt_einsum
```

```{eval-rst}
.. attribute::  enabled

    A :class:`bool` that controls whether opt_einsum is enabled (``True`` by default). If so,
    torch.einsum will use opt_einsum (https://optimized-einsum.readthedocs.io/en/stable/path_finding.html)
    if available to calculate an optimal path of contraction for faster performance.

    If opt_einsum is not available, torch.einsum will fall back to the default contraction path
    of left to right.
```

```{eval-rst}
.. attribute::  strategy

    A :class:`str` that specifies which strategies to try when ``torch.backends.opt_einsum.enabled``
    is ``True``. By default, torch.einsum will try the "auto" strategy, but the "greedy" and "optimal"
    strategies are also supported. Note that the "optimal" strategy is factorial on the number of
    inputs as it tries all possible paths. See more details in opt_einsum's docs
    (https://optimized-einsum.readthedocs.io/en/stable/path_finding.html).

```

## torch.backends.python_native

```{eval-rst}
.. automodule:: torch.backends.python_native
```

The `torch.backends.python_native` module provides user control over native operators implemented in python
via. DSLs (Domain Specific Languages) that are defined in `torch._native`. This allows users to selectively
enable or disable high-performance implementations from various DSLs like Triton and CuteDSL.

CuTeDSL pointwise, conversion/factory, transpose and RNG JIT overrides register
during `import torch` when supported dependencies and versions are installed.
Eligible SM10.x calls use them by default; floating-point results may differ from
ATen within operator tolerances. Set `TORCH_DISABLE_NATIVE_JIT=1` before import to
skip DSL JIT registration; native Python overrides are unaffected. The flag
accepts numeric `0`/`1`.

When embedded pointwise AOT kernels are present, eligible SM10.x arithmetic,
transpose and RNG calls also use them by default, without requiring the CuTeDSL
runtime. They use the same scalar math as the JIT kernels.
Eligible `quint4x2`/`quint2x4` transpose copies also work with JIT disabled or
CuTeDSL absent; stock ATen does not support these copies.

DSL, operation and dispatch-key controls affect JIT overrides only. Operation
symbols match exact entries from `get_dsl_operations`: `add.Tensor`, `add_.Tensor`
and `add.out` are separate variants. `disabled()` also masks all optional native
AOT kernels while active. Set `TORCH_DISABLE_NATIVE_AOT=1` before import to disable
that layer for the process.

### Module-level Functions

```{eval-rst}
.. autofunction:: torch.backends.python_native.get_dsl_operations
```

```{eval-rst}
.. autofunction:: torch.backends.python_native.disable_operations
```

```{eval-rst}
.. autofunction:: torch.backends.python_native.enable_operations
```

```{eval-rst}
.. autofunction:: torch.backends.python_native.disable_dispatch_keys
```

```{eval-rst}
.. autofunction:: torch.backends.python_native.enable_dispatch_keys
```

```{eval-rst}
.. autofunction:: torch.backends.python_native.operations_disabled
```

### Module-level Properties

```{eval-rst}
.. attribute:: available_dsls

    A :class:`list` of :class:`str` containing the names of DSLs that are available at runtime.
    This is a subset of :attr:`all_dsls` that have their runtime dependencies satisfied.
```

```{eval-rst}
.. attribute:: all_dsls

    A :class:`list` of :class:`str` containing the names of all registered DSLs, whether
    available at runtime or not.
```

### DSL Controllers

For each registered DSL (e.g., `triton`, `cutedsl`), auto-populated controller modules are available:

```{eval-rst}
.. currentmodule:: torch.backends.python_native
```

#### DSL Properties

Each DSL controller (e.g., `torch.backends.python_native.triton`) provides the following properties:

| Property | Type | Description |
|----------|------|-------------|
| `name` | `str` | The name of the DSL |
| `available` | `bool` | Whether the DSL's runtime dependencies are available |
| `enabled` | `bool` | Enables or disables this DSL's JIT overrides; native AOT is unchanged |
| `version` | `Version` or `None` | The version of the DSL runtime, if available. Returns `None` if the DSL is not available |

#### DSL Methods

Each DSL controller provides the following methods:

**disable()**
    Disable this DSL's JIT overrides, except unconditional implementations.

**enable()**
    Re-enable this DSL's JIT overrides.

**disabled()**
    Temporarily disable this DSL's JIT overrides and all optional native AOT
    kernels. Restore their prior state on exit; unconditional implementations
    remain active.

    Example::

        with torch.backends.python_native.triton.disabled():
            # Triton operations are disabled here
            result = model(input)
        # Triton operations restored here

### Usage Examples

```{eval-rst}
.. code-block:: python

    import torch.backends.python_native as pn

    # Query available DSLs
    print(pn.available_dsls)  # ['triton', 'cutedsl']

    # Disable Triton JIT overrides
    pn.triton.enabled = False

    # Temporarily disable CuteDSL operations
    with pn.cutedsl.disabled():
        result = model(input)  # CuteDSL ops disabled

    # Disable these JIT override variants across all DSLs
    pn.disable_operations('add.Tensor', 'add_.Tensor', 'add.out')

    # Query operations for a specific DSL
    triton_ops = pn.get_dsl_operations('triton')
```

## torch.backends.xeon

```{eval-rst}
.. automodule:: torch.backends.xeon
```

```{eval-rst}
.. py:module:: torch.backends.xeon.run_cpu

.. autofunction:: torch.backends.xeon.run_cpu.create_args
```
