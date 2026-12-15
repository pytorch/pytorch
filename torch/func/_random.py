"""Stateless PRNG APIs.

These are a prototype and subject to change without notice.
Access via ``torch.func._random``.
"""

from collections.abc import Sequence

import torch


# Inclusive lower and exclusive upper bound of each dtype randint() supports.
_RANDINT_DTYPE_RANGE = {
    torch.uint8: (0, 2**8),
    torch.uint16: (0, 2**16),
    torch.uint32: (0, 2**32),
    torch.uint64: (0, 2**64),
    torch.int8: (-(2**7), 2**7),
    torch.int16: (-(2**15), 2**15),
    torch.int32: (-(2**31), 2**31),
    torch.int64: (-(2**63), 2**63),
}


def _as_int64(value: int) -> int:
    # Bounds are passed to ATen as int64; reinterpret wider values so the
    # kernel's unsigned arithmetic recovers the intended range.
    return ((value + 2**63) % 2**64) - 2**63


def _wrap_scalar_as_float64(
    value: float | torch.Tensor, device: torch.device
) -> torch.Tensor:
    # Wrap as float64 to match the scalar overloads. torch.full fills on device,
    # avoiding torch.tensor's host-to-device copy.
    if isinstance(value, torch.Tensor):
        return value
    return torch.full((), value, dtype=torch.float64, device=device)


def key(
    seed: int, *, device: torch.device | None = None, impl: str = "philox4x32-10"
) -> torch.Tensor:
    r"""Create a PRNG key from a seed.

    A key is a tensor that encodes the state needed to deterministically
    produce random values. Keys are consumed by generation functions to produce
    reproducible random tensors without any global state. The internal
    representation of the key depends on the chosen PRNG algorithm.

    Args:
        seed (int): The seed value for the PRNG.
        device (:class:`torch.device`, optional): The desired device for the
            returned key. Default: the current default device (see
            :func:`torch.set_default_device`).
        impl (str): PRNG algorithm. Currently only ``"philox4x32-10"`` is
            supported.

    Returns:
        A tensor representing the PRNG key.

    .. note::

        For the ``"philox4x32-10"`` algorithm, the key is a uint64 tensor of
        shape ``(2,)`` encoding a ``(seed, offset)`` pair. The offset determines
        the starting position in the Philox output stream.

        Each Philox call on a ``(seed, offset)`` pair produces 128 random bits,
        which yield ``E = 4`` values for dtypes of 32 bits or fewer, or ``E = 2``
        for 64-bit dtypes. Each value of :func:`uniform`, :func:`randint`, and
        :func:`bits` comes from its own ``128 / E`` bits, while :func:`normal`
        derives each pair of values from each pair's worth of bits via the
        Box-Muller transform. Element ``i`` (in row-major order) of a key's
        output, or of each slice a batched key generates, is value ``i % E`` of
        the call at ``(offset + i // E) % 2**64``. Thus the key
        ``torch.tensor([seed, offset + k], dtype=torch.uint64)`` skips the
        first ``k * E`` elements, generating a contiguous range of the output
        starting there (e.g. a row shard of a parameter) directly. Such keys
        share counters with :func:`split` and :func:`fold_in` children of the
        original key, so don't both shift and derive from the same key.

    Example::

        >>> key = torch.func._random.key(42, device="cuda")  # doctest: +SKIP
    """
    if impl != "philox4x32-10":
        raise NotImplementedError(f"key() does not support PRNG impl '{impl}'")

    # (seed, offset)
    return torch.tensor([seed, 0], dtype=torch.uint64, device=device)


def split(key: torch.Tensor, num: int = 2) -> torch.Tensor:
    r"""Split a PRNG key into ``num`` new independent keys.

    Each returned key produces a different, deterministic random sequence.
    This is the primary mechanism for deriving multiple independent keys from
    a single parent key without mutating any state.

    Supports batched keys: if ``key`` has shape ``(*batch, K)``, each key in the
    batch is split independently and the result has shape ``(num, *batch, K)``.

    Args:
        key (Tensor): A PRNG key returned by :func:`key`, :func:`split`, or
            :func:`fold_in`.
        num (int): Number of keys to produce. Default: ``2``.

    Returns:
        A tensor of shape ``(num, *key.shape)`` containing the derived keys.

    Example::

        >>> key = torch.func._random.key(42, device="cuda")  # doctest: +SKIP
        >>> k1, k2 = torch.func._random.split(key)  # doctest: +SKIP
    """
    return torch.ops.aten._philox_key_split(key, num)


def fold_in(key: torch.Tensor, data: int | torch.Tensor) -> torch.Tensor:
    r"""Deterministically derive a new key by folding in an integer value.

    ``data`` may be a Python ``int`` or a single-item ``uint64`` or ``int64``
    tensor on the same device as ``key``. Note that passing ``data`` as a
    tensor prevents it from being baked into a captured CUDA graph, so the graph
    can be replayed with a different value without recapture.

    Equivalent to ``split(key, data + 1)[data]``, but more efficient when
    only a single derived key is needed. Useful for associating a key with
    a loop iteration, layer index, or other integer identifier.

    Supports batched keys: if ``key`` has shape ``(*batch, K)``, ``data`` is
    folded into each key independently.

    Args:
        key (Tensor): A PRNG key returned by :func:`key`, :func:`split`, or
            :func:`fold_in`.
        data (int or Tensor): The value to fold in, within
            ``[-2**63, 2**64 - 1]``. A value gives the same key whether passed
            as an ``int``, ``uint64``, or ``int64``; negative values are
            treated as ``2**64 + data``.

    Returns:
        A new key tensor with the same shape as ``key``.

    Example::

        >>> key = torch.func._random.key(42, device="cuda")  # doctest: +SKIP
        >>> k0 = torch.func._random.fold_in(key, 0)  # doctest: +SKIP
        >>> k1 = torch.func._random.fold_in(key, 1)  # doctest: +SKIP
        >>> # Equivalent to split:
        >>> keys = torch.func._random.split(key, 2)  # doctest: +SKIP
        >>> assert torch.equal(k0, keys[0])  # doctest: +SKIP
        >>> assert torch.equal(k1, keys[1])  # doctest: +SKIP
    """
    if isinstance(data, torch.Tensor):
        return torch.ops.aten._philox_key_fold_in.Tensor(key, data)
    data = int(data)
    if not -(1 << 63) <= data <= (1 << 64) - 1:
        raise ValueError(
            f"fold_in: int data must be in [-2**63, 2**64 - 1], got {data}"
        )
    # Reinterpret as signed int64 due to ATen op schema; kernel will cast back
    if data >= (1 << 63):
        data -= 1 << 64
    return torch.ops.aten._philox_key_fold_in(key, data)


def normal_(
    key: torch.Tensor,
    result: torch.Tensor,
    *,
    mean: float | torch.Tensor = 0.0,
    std: float | torch.Tensor = 1.0,
) -> torch.Tensor:
    r"""Fill ``result`` in-place with normal random values from a PRNG key.

    The values are drawn from a normal distribution with the specified ``mean``
    and ``std``. The output is fully determined by the key, so calling with the
    same key always produces the same result.

    Supports batched keys: if ``key`` has shape ``(*batch, K)``, the leading
    dimensions of ``result`` must be broadcastable with ``*batch`` and each key
    independently generates its slice of the output.

    Gradients flow to tensor ``mean`` / ``std`` as for a reparameterized sample
    (like :meth:`torch.distributions.Distribution.rsample`).

    Args:
        key (Tensor): A PRNG key returned by :func:`key`, :func:`split`, or
            :func:`fold_in`.
        result (Tensor): The output tensor to fill in-place.
        mean (float or Tensor): Mean of the normal distribution. A
            floating-point tensor must broadcast to ``result`` and gives a mean
            per element. Default: ``0.0``.
        std (float or Tensor): Standard deviation of the normal distribution.
            A floating-point tensor must broadcast to ``result`` and gives a
            standard deviation per element. Default: ``1.0``.

    Returns:
        ``result``, filled with normal random values.

    Example::

        >>> key = torch.func._random.key(42, device="cuda")  # doctest: +SKIP
        >>> result = torch.empty(1000, device="cuda")  # doctest: +SKIP
        >>> torch.func._random.normal_(key, result)  # doctest: +SKIP
    """
    if not isinstance(mean, torch.Tensor) and not isinstance(std, torch.Tensor):
        return torch.ops.aten._philox_normal_(result, key, mean, std)

    mean = _wrap_scalar_as_float64(mean, result.device)
    std = _wrap_scalar_as_float64(std, result.device)
    return torch.ops.aten._philox_normal_.Tensor(result, key, mean, std)


def normal(
    key: torch.Tensor,
    *shape: tuple[int, ...],
    mean: float | torch.Tensor = 0.0,
    std: float | torch.Tensor = 1.0,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    r"""Generate normally distributed random values from a PRNG key.

    Produces a tensor of the given shape filled with values drawn from a normal
    distribution with the specified ``mean`` and ``std``. The output is fully
    determined by the key, so calling with the same key always returns the same
    result. The output is placed on the same device as ``key``.

    Supports batched keys: if ``key`` has shape ``(*batch, K)``, the leading
    dimensions of ``shape`` must be broadcastable with ``*batch`` and each key
    independently generates its slice of the output.

    Gradients flow to tensor ``mean`` / ``std`` as for a reparameterized sample
    (like :meth:`torch.distributions.Distribution.rsample`).

    Args:
        key (Tensor): A PRNG key returned by :func:`key`, :func:`split`, or
            :func:`fold_in`.
        *shape (int): The desired output shape.
        mean (float or Tensor): Mean of the normal distribution. A
            floating-point tensor must broadcast to ``shape`` and gives a mean
            per element. Default: ``0.0``.
        std (float or Tensor): Standard deviation of the normal distribution.
            A floating-point tensor must broadcast to ``shape`` and gives a
            standard deviation per element. Default: ``1.0``.
        dtype (:class:`torch.dtype`, optional): The desired dtype. Default: ``torch.float32``.

    Returns:
        A tensor of the given shape filled with normal random values.

    Example::

        >>> key = torch.func._random.key(42, device="cuda")  # doctest: +SKIP
        >>> torch.func._random.normal(key, (1000,))  # doctest: +SKIP
    """
    if len(shape) == 1 and isinstance(shape[0], Sequence):
        # pyrefly: ignore [bad-argument-type]
        shape = tuple(shape[0])
    if dtype is None:
        dtype = torch.float32
    # pyrefly: ignore [no-matching-overload]
    result = torch.empty(shape, dtype=dtype, device=key.device)
    return normal_(key, result, mean=mean, std=std)


def normal_like(
    key: torch.Tensor,
    input: torch.Tensor,
    *,
    mean: float | torch.Tensor = 0.0,
    std: float | torch.Tensor = 1.0,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
    memory_format: torch.memory_format = torch.preserve_format,
) -> torch.Tensor:
    r"""Generate normal random values with the same size as ``input`` from a PRNG key.

    ``normal_like(key, input, ...)`` is equivalent to
    ``normal_(key, torch.empty_like(input, ...), ...)``.
    Values depend only on each element's logical position, not on the output's
    strides, so the result equals :func:`normal` called with ``input.shape``
    and the same dtype.

    Args:
        key (Tensor): A PRNG key returned by :func:`key`, :func:`split`, or
            :func:`fold_in`.
        input (Tensor): The size of ``input`` determines the output size.
        mean (float or Tensor): Mean of the normal distribution. See
            :func:`normal_`. Default: ``0.0``.
        std (float or Tensor): Standard deviation of the normal distribution.
            See :func:`normal_`. Default: ``1.0``.
        dtype (:class:`torch.dtype`, optional): The desired dtype. Default: the
            dtype of ``input``.
        device (:class:`torch.device`, optional): The desired device. Must match
            the device of ``key``. Default: the device of ``input``.
        memory_format (:class:`torch.memory_format`, optional): The desired
            memory format. Default: ``torch.preserve_format``.

    Returns:
        A tensor with the size of ``input`` filled with normal random values.
    """
    fmt = memory_format
    result = torch.empty_like(input, dtype=dtype, device=device, memory_format=fmt)
    return normal_(key, result, mean=mean, std=std)


def uniform_(
    key: torch.Tensor,
    result: torch.Tensor,
    *,
    low: float | torch.Tensor = 0.0,
    high: float | torch.Tensor = 1.0,
) -> torch.Tensor:
    r"""Fill ``result`` in-place with uniform random values from a PRNG key.

    The values are drawn uniformly from the interval ``[low, high)``. The output
    is fully determined by the key, so calling with the same key always produces
    the same result.

    Supports batched keys: if ``key`` has shape ``(*batch, K)``, the leading
    dimensions of ``result`` must be broadcastable with ``*batch`` and each key
    independently generates its slice of the output.

    Gradients flow to tensor ``low`` / ``high`` as for a reparameterized sample
    (like :meth:`torch.distributions.Distribution.rsample`).

    Args:
        key (Tensor): A PRNG key returned by :func:`key`, :func:`split`, or
            :func:`fold_in`.
        result (Tensor): The output tensor to fill in-place.
        low (float or Tensor): Lower bound (inclusive) of the uniform
            distribution. A floating-point tensor must broadcast to ``result``
            and gives a bound per element. Default: ``0.0``.
        high (float or Tensor): Upper bound (exclusive) of the uniform
            distribution. A floating-point tensor must broadcast to ``result``
            and gives a bound per element. Default: ``1.0``.

    Returns:
        ``result``, filled with uniform random values.

    Example::

        >>> key = torch.func._random.key(42, device="cuda")  # doctest: +SKIP
        >>> result = torch.empty(1000, device="cuda")  # doctest: +SKIP
        >>> torch.func._random.uniform_(key, result)  # doctest: +SKIP
    """
    if not isinstance(low, torch.Tensor) and not isinstance(high, torch.Tensor):
        return torch.ops.aten._philox_uniform_(result, key, low, high)

    low = _wrap_scalar_as_float64(low, result.device)
    high = _wrap_scalar_as_float64(high, result.device)
    return torch.ops.aten._philox_uniform_.Tensor(result, key, low, high)


def uniform(
    key: torch.Tensor,
    *shape: tuple[int, ...],
    low: float | torch.Tensor = 0.0,
    high: float | torch.Tensor = 1.0,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    r"""Generate uniformly distributed random values from a PRNG key.

    Produces a tensor of the given shape filled with values drawn uniformly
    from the interval ``[low, high)``. The output is fully determined by the
    key, so calling with the same key always returns the same result. The output
    is placed on the same device as ``key``.

    Supports batched keys: if ``key`` has shape ``(*batch, K)``, the leading
    dimensions of ``shape`` must be broadcastable with ``*batch`` and each key
    independently generates its slice of the output.

    Gradients flow to tensor ``low`` / ``high`` as for a reparameterized sample
    (like :meth:`torch.distributions.Distribution.rsample`).

    Args:
        key (Tensor): A PRNG key returned by :func:`key`, :func:`split`, or
            :func:`fold_in`.
        *shape (int): The desired output shape.
        low (float or Tensor): Lower bound (inclusive) of the uniform
            distribution. A floating-point tensor must broadcast to ``shape``
            and gives a bound per element. Default: ``0.0``.
        high (float or Tensor): Upper bound (exclusive) of the uniform
            distribution. A floating-point tensor must broadcast to ``shape``
            and gives a bound per element. Default: ``1.0``.
        dtype (:class:`torch.dtype`, optional): The desired dtype. Default: ``torch.float32``.

    Returns:
        A tensor of the given shape filled with uniform random values.

    Example::

        >>> key = torch.func._random.key(42, device="cuda")  # doctest: +SKIP
        >>> torch.func._random.uniform(key, (1000,))  # doctest: +SKIP
    """
    if len(shape) == 1 and isinstance(shape[0], Sequence):
        # pyrefly: ignore [bad-argument-type]
        shape = tuple(shape[0])
    if dtype is None:
        dtype = torch.float32
    # pyrefly: ignore [no-matching-overload]
    result = torch.empty(shape, dtype=dtype, device=key.device)
    return uniform_(key, result, low=low, high=high)


def uniform_like(
    key: torch.Tensor,
    input: torch.Tensor,
    *,
    low: float | torch.Tensor = 0.0,
    high: float | torch.Tensor = 1.0,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
    memory_format: torch.memory_format = torch.preserve_format,
) -> torch.Tensor:
    r"""Generate uniform random values with the same size as ``input`` from a PRNG key.

    ``uniform_like(key, input, ...)`` is equivalent to
    ``uniform_(key, torch.empty_like(input, ...), ...)``.
    Values depend only on each element's logical position, not on the output's
    strides, so the result equals :func:`uniform` called with ``input.shape``
    and the same dtype.

    Args:
        key (Tensor): A PRNG key returned by :func:`key`, :func:`split`, or
            :func:`fold_in`.
        input (Tensor): The size of ``input`` determines the output size.
        low (float or Tensor): Lower bound (inclusive). See :func:`uniform_`.
            Default: ``0.0``.
        high (float or Tensor): Upper bound (exclusive). See :func:`uniform_`.
            Default: ``1.0``.
        dtype (:class:`torch.dtype`, optional): The desired dtype. Default: the
            dtype of ``input``.
        device (:class:`torch.device`, optional): The desired device. Must match
            the device of ``key``. Default: the device of ``input``.
        memory_format (:class:`torch.memory_format`, optional): The desired
            memory format. Default: ``torch.preserve_format``.

    Returns:
        A tensor with the size of ``input`` filled with uniform random values.
    """
    fmt = memory_format
    result = torch.empty_like(input, dtype=dtype, device=device, memory_format=fmt)
    return uniform_(key, result, low=low, high=high)


def shard_normal_(
    key: torch.Tensor,
    result: torch.Tensor,
    global_shape: Sequence[int | torch.SymInt],
    global_offset: Sequence[int | torch.SymInt],
    *,
    mean: float = 0.0,
    std: float = 1.0,
) -> torch.Tensor:
    r"""Fill ``result`` in-place with its region of a global normal tensor.

    ``result`` is treated as the region at ``global_offset`` of a tensor of
    shape ``global_shape`` (e.g. a shard of a parameter), and is filled with
    exactly the values that
    ``normal(key, global_shape, mean=mean, std=std, dtype=result.dtype)``
    would produce there, without generating the rest of the global tensor.

    ``result`` must be a single rectangular region of the global tensor. For a
    placement that gives a rank several separate chunks (e.g. a strided shard),
    call this once per chunk.

    Args:
        key (Tensor): An unbatched PRNG key returned by :func:`key`,
            :func:`split`, or :func:`fold_in`.
        result (Tensor): The output tensor to fill in-place.
        global_shape (sequence of int): Shape of the global tensor.
        global_offset (sequence of int): Index of ``result``'s first element
            within the global tensor, one entry per dim.
        mean (float): Mean of the normal distribution. Default: ``0.0``.
        std (float): Standard deviation of the normal distribution.
            Default: ``1.0``.

    Returns:
        ``result``, filled with normal random values.

    Example::

        >>> key = torch.func._random.key(42, device="cuda")  # doctest: +SKIP
        >>> # Rows 512:1024 of a (1024, 4096) parameter.
        >>> shard = torch.empty(512, 4096, device="cuda")  # doctest: +SKIP
        >>> torch.func._random.shard_normal_(  # doctest: +SKIP
        ...     key, shard, (1024, 4096), (512, 0)
        ... )
    """
    return torch.ops.aten._philox_normal_shard_(
        result, key, global_shape, global_offset, mean, std
    )


def shard_uniform_(
    key: torch.Tensor,
    result: torch.Tensor,
    global_shape: Sequence[int | torch.SymInt],
    global_offset: Sequence[int | torch.SymInt],
    *,
    low: float = 0.0,
    high: float = 1.0,
) -> torch.Tensor:
    r"""Fill ``result`` in-place with its region of a global uniform tensor.

    ``result`` is treated as the region at ``global_offset`` of a tensor of
    shape ``global_shape`` (e.g. a shard of a parameter), and is filled with
    exactly the values that
    ``uniform(key, global_shape, low=low, high=high, dtype=result.dtype)``
    would produce there, without generating the rest of the global tensor.

    ``result`` must be a single rectangular region of the global tensor. For a
    placement that gives a rank several separate chunks (e.g. a strided shard),
    call this once per chunk.

    Args:
        key (Tensor): An unbatched PRNG key returned by :func:`key`,
            :func:`split`, or :func:`fold_in`.
        result (Tensor): The output tensor to fill in-place.
        global_shape (sequence of int): Shape of the global tensor.
        global_offset (sequence of int): Index of ``result``'s first element
            within the global tensor, one entry per dim.
        low (float): Lower bound (inclusive) of the uniform distribution.
            Default: ``0.0``.
        high (float): Upper bound (exclusive) of the uniform distribution.
            Default: ``1.0``.

    Returns:
        ``result``, filled with uniform random values.

    Example::

        >>> key = torch.func._random.key(42, device="cuda")  # doctest: +SKIP
        >>> # Columns 2048:4096 of a (1024, 4096) parameter.
        >>> shard = torch.empty(1024, 2048, device="cuda")  # doctest: +SKIP
        >>> torch.func._random.shard_uniform_(  # doctest: +SKIP
        ...     key, shard, (1024, 4096), (0, 2048)
        ... )
    """
    return torch.ops.aten._philox_uniform_shard_(
        result, key, global_shape, global_offset, low, high
    )


def randint_(
    key: torch.Tensor,
    result: torch.Tensor,
    *,
    low: int | None = 0,
    high: int | None = None,
) -> torch.Tensor:
    r"""Fill ``result`` in-place with uniform random integers in ``[low, high)``.

    ``low`` defaults to ``0`` and ``high`` to the dtype's largest value plus one.
    Passing ``None`` for either selects the corresponding limit of the dtype, so
    ``randint_(key, result, low=None, high=None)`` draws from the dtype's full
    range.

    .. warning::

        The two in-place analogues in core PyTorch both take bounds
        positionally, while these are keyword-only. Versus
        :func:`torch.randint` with ``out=``, which needs the size even though
        ``out`` already fixes it::

            torch.randint(10, (2, 3), out=result)  # -> [0, 10)
            randint_(key, result, high=10)  # size comes from result

            torch.randint(1, 5, (2, 3), out=result)  # -> [1, 5)
            randint_(key, result, low=1, high=5)

        Versus :meth:`torch.Tensor.random_`, which names the bounds ``from`` /
        ``to`` and treats a lone bound as the upper one::

            result.random_(10)  # -> [0, 10)
            randint_(key, result, high=10)

            result.random_(1, 5)  # -> [1, 5)
            randint_(key, result, low=1, high=5)

            result.random_()  # -> [0, DTYPE_MAX]
            randint_(key, result)

            result.random_(DTYPE_MIN, None)  # whole dtype range
            randint_(key, result, low=None, high=None)

        The bound defaults agree: both fill ``[0, DTYPE_MAX]`` when given no
        bounds, and both need an explicit lower bound to reach negative values.
        The spelling differs in that ``None`` here means the dtype's limit for
        either bound, so ``low=None`` replaces ``random_``'s ``DTYPE_MIN``.

    The output is fully determined by the key, so calling with the same key
    always produces the same result.

    Supports batched keys: if ``key`` has shape ``(*batch, K)``, the leading
    dimensions of ``result`` must be broadcastable with ``*batch`` and each key
    independently generates its slice of the output.

    Args:
        key (Tensor): A PRNG key returned by :func:`key`, :func:`split`, or
            :func:`fold_in`.
        result (Tensor): The output tensor to fill in-place. Must have an
            integer dtype other than ``torch.bool``.
        low (int, optional): Lower bound (inclusive) of the range. ``None`` means
            the dtype's smallest value. Default: ``0``.
        high (int, optional): Upper bound (exclusive) of the range. ``None`` means
            the dtype's largest value plus one. For 32-bit dtypes,
            ``high - low`` must be a power of two or less than ``2 ** 28``;
            see the note below.
            Default: ``None``.

    Returns:
        ``result``, filled with random integers.

    .. note::

        Values are reduced into ``[low, high)`` with a modulo, which is exactly
        uniform only when ``high - low`` is a power of two. Other ranges of
        ``2 ** 28`` or more are rejected for 32-bit dtypes; use a 64-bit dtype if
        you need a range that large. See :func:`randint` for the bias in detail.

    Example::

        >>> key = torch.func._random.key(42, device="cuda")  # doctest: +SKIP
        >>> result = torch.empty(1000, dtype=torch.int64, device="cuda")  # doctest: +SKIP
        >>> torch.func._random.randint_(key, result, high=10)  # doctest: +SKIP
    """
    dtype_range = _RANDINT_DTYPE_RANGE.get(result.dtype)
    if dtype_range is None:
        # Unsupported dtype; let the kernel report it.
        return torch.ops.aten._philox_randint_(result, key)
    dtype_low, dtype_high = dtype_range
    lo = dtype_low if low is None else low
    hi = dtype_high if high is None else high
    if hi <= lo:
        raise ValueError(
            f"randint: high must be greater than low, got low={lo}, high={hi}"
        )
    if lo < dtype_low or hi > dtype_high:
        raise ValueError(
            f"randint: [low, high) = [{lo}, {hi}) is out of range for dtype "
            f"{result.dtype}, which covers [{dtype_low}, {dtype_high})"
        )
    # The dtype's exclusive upper limit is not always representable as int64, so
    # the kernel takes it as None.
    high_arg = None if hi == dtype_high else _as_int64(hi)
    return torch.ops.aten._philox_randint_(result, key, _as_int64(lo), high_arg)


def randint(
    key: torch.Tensor,
    *shape: tuple[int, ...],
    low: int | None = 0,
    high: int | None = None,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    r"""Generate uniform random integers in ``[low, high)`` from a PRNG key.

    Produces a tensor of the given shape filled with integers drawn uniformly
    from ``[low, high)``. The output is fully determined by the key, so calling
    with the same key always returns the same result. The output is placed on the
    same device as ``key``.

    ``low`` defaults to ``0`` and ``high`` to the dtype's largest value plus
    one. Passing ``None`` for either selects the corresponding limit of
    ``dtype``, so ``low=None`` with no ``high`` draws from the full range.

    .. warning::

        The signature differs from :func:`torch.randint`. Bounds are
        keyword-only and follow the shape, matching :func:`uniform` and
        :func:`normal` in this module, whereas :func:`torch.randint` takes them
        positionally before the size::

            torch.randint(10, (2, 3))  # -> [0, 10)
            randint(key, (2, 3), high=10)

            torch.randint(1, 5, (2, 3))  # -> [1, 5)
            randint(key, (2, 3), low=1, high=5)

        Note that a positional integer is a shape dimension here, not a bound,
        so ``randint(key, 10, high=5)`` produces ten values in ``[0, 5)`` rather
        than the ``[0, 10)`` that :func:`torch.randint` would give.

        This function also accepts ``None`` bounds for the dtype's limits, which
        :func:`torch.randint` does not.

    Supports batched keys: if ``key`` has shape ``(*batch, K)``, the leading
    dimensions of ``shape`` must be broadcastable with ``*batch`` and each key
    independently generates its slice of the output.

    Args:
        key (Tensor): A PRNG key returned by :func:`key`, :func:`split`, or
            :func:`fold_in`.
        *shape (int): The desired output shape.
        low (int, optional): Lower bound (inclusive) of the range. ``None`` means
            the dtype's smallest value. Default: ``0``.
        high (int, optional): Upper bound (exclusive) of the range. ``None`` means
            the dtype's largest value plus one. For 32-bit dtypes,
            ``high - low`` must be a power of two or less than ``2 ** 28``;
            see the note below.
            Default: ``None``.
        dtype (:class:`torch.dtype`, optional): The desired dtype: any integer
            dtype other than ``torch.bool``. Default: ``torch.int32``.

    Returns:
        A tensor of the given shape filled with random integers.

    .. note::

        **Sampling width.** Each element draws a fixed ``nbits`` of randomness:
        64 for the 8-byte dtypes (``torch.int64`` / ``torch.uint64``) and 32 for
        every narrower one. Dtypes smaller than 32 bits are *not* packed several
        to a word; each element still consumes a full 32-bit sample, the range
        reduction is done at 32 bits, and only the final store narrows to the
        output dtype (keeping the low bits). Sampling ``torch.int8`` therefore
        matches sampling ``torch.int32`` and casting down with
        :meth:`~torch.Tensor.to`, and its bias is measured against ``2 ** 32``
        rather than ``2 ** 8``.

        **Sampling bias.** The ``nbits`` sample is reduced into ``[low, high)``
        with a modulo. That is exactly uniform only when ``high - low`` divides ``2 ** nbits``,
        i.e. when the range is a power of two; otherwise the lowest
        ``2 ** nbits % (high - low)`` values of the range are returned slightly
        more often than the rest.

        With ``q = 2 ** nbits // (high - low)``, the most frequent value occurs
        ``1 + 1 / q`` times as often as the least frequent, so the worst case
        grows with the range::

            q = 2**nbits // (high - low)
            bias = 0.0 if 2**nbits % (high - low) == 0 else 1.0 / q

        Away from the exact cases this is close to ``(high - low) / 2 ** nbits``.
        It is a step function of the range, changing only where ``q`` does.
        Exact powers of two are unbiased, so the figures below bound every range
        up to the listed size, for a 32-bit dtype:

        ==============  ==================
        Range up to     Max relative bias
        ==============  ==================
        ``2 ** 8``      0.000006%
        ``2 ** 16``     0.0015%
        ``2 ** 20``     0.024%
        ``2 ** 24``     0.39%
        ``2 ** 26``     1.6%
        ``2 ** 27``     3.1%
        ``2 ** 28``     6.25%
        ==============  ==================

        Ranges of ``2 ** 28`` or more are rejected for dtypes sampled at 32 bits,
        to keep the bias under roughly 6%; use a 64-bit dtype if you need a range
        that large. Ranges that divide ``2 ** 32`` evenly (powers of two) are
        exact at any size and are always allowed. Dtypes narrower than 32 bits can never reach that limit, since
        their ranges cap at ``2 ** 16``, so their bias stays below 0.0015%.
        64-bit dtypes are not restricted, since the same formula over
        ``2 ** 64`` keeps the bias near ``2e-10`` even at a range of ``2 ** 32``.

        Using the dtype's full range (omitting both bounds) is always exactly
        uniform, since that range is a power of two and no reduction is applied.

    Example::

        >>> # doctest: +SKIP
        >>> r = torch.func._random
        >>> key = r.key(42, device="cuda")
        >>> r.randint(key, (1000,), high=10)  # [0, 10)
        >>> r.randint(key, (1000,), low=-5, high=5)  # [-5, 5)
        >>> r.randint(key, 2, 3, high=10, dtype=torch.int64)  # shape (2, 3)
        >>> r.randint(key, (1000,), low=None)  # the dtype's full range
    """
    if len(shape) == 1 and isinstance(shape[0], Sequence):
        # pyrefly: ignore [bad-argument-type]
        shape = tuple(shape[0])
    if dtype is None:
        dtype = torch.int32
    # pyrefly: ignore [no-matching-overload]
    result = torch.empty(shape, dtype=dtype, device=key.device)
    return randint_(key, result, low=low, high=high)


def randint_like(
    key: torch.Tensor,
    input: torch.Tensor,
    *,
    low: int | None = 0,
    high: int | None = None,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
    memory_format: torch.memory_format = torch.preserve_format,
) -> torch.Tensor:
    r"""Generate random integers with the same size as ``input`` from a PRNG key.

    ``randint_like(key, input, ...)`` is equivalent to
    ``randint_(key, torch.empty_like(input, ...), ...)``.
    Values depend only on each element's logical position, not on the output's
    strides, so the result equals :func:`randint` called with ``input.shape``
    and the same dtype.

    Unlike :func:`torch.randint_like`, the bounds are keyword-only and the
    dtype must be an integer dtype other than ``torch.bool``.

    Args:
        key (Tensor): A PRNG key returned by :func:`key`, :func:`split`, or
            :func:`fold_in`.
        input (Tensor): The size of ``input`` determines the output size.
        low (int, optional): Lower bound (inclusive). ``None`` means the dtype's
            smallest value. Default: ``0``.
        high (int, optional): Upper bound (exclusive). ``None`` means the dtype's
            largest value plus one. See :func:`randint` for range limits.
            Default: ``None``.
        dtype (:class:`torch.dtype`, optional): The desired dtype. Default: the
            dtype of ``input``.
        device (:class:`torch.device`, optional): The desired device. Must match
            the device of ``key``. Default: the device of ``input``.
        memory_format (:class:`torch.memory_format`, optional): The desired
            memory format. Default: ``torch.preserve_format``.

    Returns:
        A tensor with the size of ``input`` filled with random integers.
    """
    fmt = memory_format
    result = torch.empty_like(input, dtype=dtype, device=device, memory_format=fmt)
    return randint_(key, result, low=low, high=high)


def bits_(key: torch.Tensor, result: torch.Tensor) -> torch.Tensor:
    r"""Fill ``result`` in-place with raw random bits from a PRNG key.

    Equivalent to :func:`randint_` over the full range of ``result``'s dtype.
    That range is a power of two, so unlike a bounded draw this is exactly
    uniform. Signed dtypes receive negative values as well.

    Supports batched keys: if ``key`` has shape ``(*batch, K)``, the leading
    dimensions of ``result`` must be broadcastable with ``*batch`` and each key
    independently generates its slice of the output.

    Args:
        key (Tensor): A PRNG key returned by :func:`key`, :func:`split`, or
            :func:`fold_in`.
        result (Tensor): The output tensor to fill in-place. Must have an
            integer dtype other than ``torch.bool``.

    Returns:
        ``result``, filled with raw random bits.

    Example::

        >>> key = torch.func._random.key(42, device="cuda")  # doctest: +SKIP
        >>> result = torch.empty(1000, dtype=torch.uint32, device="cuda")  # doctest: +SKIP
        >>> torch.func._random.bits_(key, result)  # doctest: +SKIP
    """
    return randint_(key, result, low=None, high=None)


def bits(
    key: torch.Tensor,
    *shape: tuple[int, ...],
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    r"""Generate raw random bits from a PRNG key.

    Equivalent to :func:`randint` over the full range of ``dtype``. That range
    is a power of two, so unlike a bounded draw this is exactly uniform. Signed
    dtypes receive negative values as well.

    Dtypes narrower than 32 bits take the low bits of a full 32-bit sample, so
    ``bits(key, shape, dtype=torch.int8)`` matches ``bits(key, shape,
    dtype=torch.int32).to(torch.int8)``.

    Supports batched keys: if ``key`` has shape ``(*batch, K)``, the leading
    dimensions of ``shape`` must be broadcastable with ``*batch`` and each key
    independently generates its slice of the output.

    Args:
        key (Tensor): A PRNG key returned by :func:`key`, :func:`split`, or
            :func:`fold_in`.
        *shape (int): The desired output shape.
        dtype (:class:`torch.dtype`, optional): The desired dtype: any integer
            dtype other than ``torch.bool``. Default: ``torch.int32``.

    Returns:
        A tensor of the given shape filled with raw random bits.

    Example::

        >>> key = torch.func._random.key(42, device="cuda")  # doctest: +SKIP
        >>> torch.func._random.bits(key, (1000,), dtype=torch.uint64)  # doctest: +SKIP
    """
    if dtype is None:
        dtype = torch.int32
    return randint(key, *shape, low=None, high=None, dtype=dtype)


def bits_like(
    key: torch.Tensor,
    input: torch.Tensor,
    *,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
    memory_format: torch.memory_format = torch.preserve_format,
) -> torch.Tensor:
    r"""Generate raw random bits with the same size as ``input`` from a PRNG key.

    ``bits_like(key, input, ...)`` is equivalent to
    ``bits_(key, torch.empty_like(input, ...))``.
    Values depend only on each element's logical position, not on the output's
    strides, so the result equals :func:`bits` called with ``input.shape``
    and the same dtype.

    Args:
        key (Tensor): A PRNG key returned by :func:`key`, :func:`split`, or
            :func:`fold_in`.
        input (Tensor): The size of ``input`` determines the output size.
        dtype (:class:`torch.dtype`, optional): The desired dtype: any integer
            dtype other than ``torch.bool``. Default: the dtype of ``input``.
        device (:class:`torch.device`, optional): The desired device. Must match
            the device of ``key``. Default: the device of ``input``.
        memory_format (:class:`torch.memory_format`, optional): The desired
            memory format. Default: ``torch.preserve_format``.

    Returns:
        A tensor with the size of ``input`` filled with raw random bits.
    """
    fmt = memory_format
    result = torch.empty_like(input, dtype=dtype, device=device, memory_format=fmt)
    return bits_(key, result)


def dropout(
    key: torch.Tensor, input: torch.Tensor, *, p: float = 0.5, training: bool = True
) -> torch.Tensor:
    r"""Randomly zero elements of ``input`` with probability ``p`` using a PRNG key.

    Surviving elements are scaled by ``1 / (1 - p)``, as in
    :func:`torch.nn.functional.dropout`. The mask is fully
    determined by the key and the shape of ``input``: an element is kept iff
    the matching element of ``uniform(key, input.shape, dtype=dtype)`` is
    ``>= p``, where ``dtype`` is ``torch.float64`` for float64 inputs and
    ``torch.float32`` otherwise. Inputs of the same shape thus share a mask
    regardless of dtype, apart from float64.

    Supports batched keys: if ``key`` has shape ``(*batch, K)``, the leading
    dimensions of ``input`` must be broadcastable with ``*batch`` and each key
    independently generates the mask for its slice.

    Args:
        key (Tensor): A PRNG key returned by :func:`key`, :func:`split`, or
            :func:`fold_in`.
        input (Tensor): The floating point input tensor.
        p (float): Probability of an element being zeroed. Default: ``0.5``.
        training (bool): Apply dropout if ``True``; otherwise return ``input``
            unchanged. Default: ``True``.

    Returns:
        A new tensor with the same shape, dtype and device as ``input``, or
        ``input`` itself if ``training`` is ``False``.

    Example::

        >>> key = torch.func._random.key(42, device="cuda")  # doctest: +SKIP
        >>> x = torch.randn(8, 1024, device="cuda")  # doctest: +SKIP
        >>> torch.func._random.dropout(key, x, p=0.1)  # doctest: +SKIP
    """
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"dropout probability has to be between 0 and 1, but got {p}")
    if not training:
        return input
    return torch.ops.aten._philox_dropout(input, key, p)
