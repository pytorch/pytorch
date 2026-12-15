"""Private stateless PRNG APIs.

These are a prototype and subject to change without notice. The public APIs
live in ``torch.func.random`` and are re-exported here for backward
compatibility.
"""

from collections.abc import Sequence

import torch
from torch.func.random import (
    bits,
    bits_,
    bits_like,
    fold_in,
    key,
    normal,
    normal_,
    normal_like,
    randint,
    randint_,
    randint_like,
    split,
    uniform,
    uniform_,
    uniform_like,
)


__all__ = [
    "bits",
    "bits_",
    "bits_like",
    "dropout",
    "fold_in",
    "key",
    "normal",
    "normal_",
    "normal_like",
    "randint",
    "randint_",
    "randint_like",
    "shard_normal_",
    "shard_uniform_",
    "split",
    "uniform",
    "uniform_",
    "uniform_like",
]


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
        key (Tensor): An unbatched PRNG key returned by :func:`~torch.func.random.key`,
            :func:`~torch.func.random.split`, or :func:`~torch.func.random.fold_in`.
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

        >>> key = torch.func.random.key(42, device="cuda")  # doctest: +SKIP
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
        key (Tensor): An unbatched PRNG key returned by :func:`~torch.func.random.key`,
            :func:`~torch.func.random.split`, or :func:`~torch.func.random.fold_in`.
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

        >>> key = torch.func.random.key(42, device="cuda")  # doctest: +SKIP
        >>> # Columns 2048:4096 of a (1024, 4096) parameter.
        >>> shard = torch.empty(1024, 2048, device="cuda")  # doctest: +SKIP
        >>> torch.func._random.shard_uniform_(  # doctest: +SKIP
        ...     key, shard, (1024, 4096), (0, 2048)
        ... )
    """
    return torch.ops.aten._philox_uniform_shard_(
        result, key, global_shape, global_offset, low, high
    )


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
        key (Tensor): A PRNG key returned by :func:`~torch.func.random.key`, :func:`~torch.func.random.split`, or
            :func:`~torch.func.random.fold_in`.
        input (Tensor): The floating point input tensor.
        p (float): Probability of an element being zeroed. Default: ``0.5``.
        training (bool): Apply dropout if ``True``; otherwise return ``input``
            unchanged. Default: ``True``.

    Returns:
        A new tensor with the same shape, dtype and device as ``input``, or
        ``input`` itself if ``training`` is ``False``.

    Example::

        >>> key = torch.func.random.key(42, device="cuda")  # doctest: +SKIP
        >>> x = torch.randn(8, 1024, device="cuda")  # doctest: +SKIP
        >>> torch.func._random.dropout(key, x, p=0.1)  # doctest: +SKIP
    """
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"dropout probability has to be between 0 and 1, but got {p}")
    if not training:
        return input
    return torch.ops.aten._philox_dropout(input, key, p)
