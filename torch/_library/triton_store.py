import triton
import triton.language as tl


@triton.jit
def fusible_store(
    base: tl.tensor,
    shape: list[tl.tensor],
    strides: list[tl.tensor],
    block_shape: list[int],
    offsets: list[tl.tensor],
    value: tl.tensor,
):
    """Store a tile of an output tensor, allowing torch.compile to fuse consumers of that output into the kernel."""
    tl.static_assert(len(shape) == len(block_shape))
    tl.static_assert(len(strides) == len(block_shape))
    tl.static_assert(len(offsets) == len(block_shape))
    if len(block_shape) == 1:
        i = offsets[0] + tl.arange(0, block_shape[0])
        tl.store(base + i * strides[0], value, mask=i < shape[0])
    elif len(block_shape) == 2:
        i = offsets[0] + tl.arange(0, block_shape[0])[:, None]
        j = offsets[1] + tl.arange(0, block_shape[1])[None, :]
        tl.store(
            base + i * strides[0] + j * strides[1],
            value,
            mask=(i < shape[0]) & (j < shape[1]),
        )
    elif len(block_shape) == 3:
        i = offsets[0] + tl.arange(0, block_shape[0])[:, None, None]
        j = offsets[1] + tl.arange(0, block_shape[1])[None, :, None]
        k = offsets[2] + tl.arange(0, block_shape[2])[None, None, :]
        tl.store(
            base + i * strides[0] + j * strides[1] + k * strides[2],
            value,
            mask=(i < shape[0]) & (j < shape[1]) & (k < shape[2]),
        )
    else:
        tl.static_assert(False, "fusible_store supports ranks 1 to 3")
