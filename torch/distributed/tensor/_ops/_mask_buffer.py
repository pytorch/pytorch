# mypy: allow-untyped-defs
# Copyright (c) Meta Platforms, Inc. and affiliates
from dataclasses import dataclass

import torch
from torch.distributed._local_tensor import maybe_run_for_local_tensor
from torch.fx.experimental.symbolic_shapes import statically_known_true


@maybe_run_for_local_tensor
def _apply_mask_with_ndim(
    tensor: torch.Tensor, mask: torch.Tensor, mask_ndim: int
) -> None:
    if (
        mask_ndim <= tensor.ndim
        and mask_ndim == mask.ndim
        and all(
            statically_known_true(a == b)
            for a, b in zip(tensor.shape[:mask_ndim], mask.shape)
        )
    ):
        if tensor.ndim == mask.ndim:
            tensor[mask] = 0.0
        else:
            tensor[mask, :] = 0.0
        return
    if mask_ndim > tensor.ndim:
        raise IndexError(
            f"Mask rank {mask_ndim} exceeds tensor rank {tensor.ndim} "
            f"(tensor shape {tuple(tensor.shape)}, mask shape {tuple(mask.shape)})"
        )
    view_shape = tensor.shape[:mask_ndim] + (1,) * (tensor.ndim - mask_ndim)
    tensor.masked_fill_(mask.reshape(view_shape), 0)


@dataclass
class MaskBuffer:
    data: torch.Tensor | None = None
    # refcount allows shared usage of the MaskBuffer, as long as all users have the same data
    refcount: int = 0

    def materialize_mask(self, mask):
        if self.refcount == 0:
            self.data = mask
        else:
            if self.data is None:
                raise AssertionError
            if not torch.equal(self.data, mask):
                raise RuntimeError(
                    "MaskBuffer has been materialized with conflicting data"
                )
        self.refcount += 1

    def release_mask(self):
        if self.refcount == 0 or self.data is None:
            raise RuntimeError("MaskBuffer has not been materialized")
        self.refcount -= 1
        if self.refcount == 0:
            self.data = None

    def apply_mask(self, tensor: torch.Tensor, mask_ndim: int | None = None) -> None:
        if self.refcount == 0 or self.data is None:
            raise RuntimeError("MaskBuffer has not been materialized")

        if mask_ndim is not None:
            _apply_mask_with_ndim(tensor, self.data, mask_ndim)
            return

        # NOTE: MaskPartial is being used by the embedding op and the gather op.
        # For gather, the mask has the same dimension as the output tensor, whereas
        # the output of the embedding op has an additional dimension compare to the input,
        # hence the output masking logic below having two different cases.
        if tensor.ndim == self.data.ndim:
            tensor[self.data] = 0.0
        else:
            tensor[self.data, :] = 0.0
