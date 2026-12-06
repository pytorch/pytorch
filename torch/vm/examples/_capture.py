"""The general part of the rewrites in rewrite_stores: nothing here names a model.

Each function is one construct that torch.vm does not move into a caller's region as a model writes it, in a
form it does; each runs the SAME operations as the construct it stands for and falls back to the construct
itself where the two are not the same. Imports torch and the standard library only.

    assign_(t, index, value)        t[index] = value
    imul_(t, index, other)          t[index] *= other
    S[..., :2]                      the index object, as numpy.s_
    cell_grid(rows, cols, device)   a grid that depends on sizes alone, as a value
    runs_forward_only(m, cls, f)    would m(...) do nothing but f(m, ...)?
"""

import torch
import torch.nn.modules.module as _nnm


__all__: list[str] = []


class _IndexExpression:
    def __getitem__(self, index):
        return index


S = _IndexExpression()


def _is_basic(index):
    """True if `index` is made of ints, slices, `...` and None only: then t[index] is a VIEW of t."""
    if not isinstance(index, tuple):
        index = (index,)
    for i in index:
        if isinstance(i, bool) or not (
            i is None or i is Ellipsis or isinstance(i, (int, slice))
        ):
            return False
    return True


def assign_(t, index, value):
    """`t[index] = value`, as the view and the in-place copy Tensor.__setitem__ runs for it. For a basic
    index and a tensor value with no more dimensions than the slice the two are the same operations on
    the same memory; every other case runs the statement itself. Returns t."""
    if isinstance(value, torch.Tensor) and _is_basic(index):
        view = t[index]
        if value.dim() <= view.dim():
            view.copy_(value)
            return t
    t[index] = value
    return t


def imul_(t, index, other):
    """`t[index] *= other`: Python runs it as `v = t[index]; v *= other; t[index] = v`; when t[index] is a
    view and `*=` worked in place, the last store copies the view onto itself and is left out. Returns t."""
    if _is_basic(index):
        view = t[index]
        result = view
        result *= other
        if result is not view:
            t[index] = result
        return t
    t[index] *= other
    return t


def cell_grid(rows, cols, device):
    """Where each cell of a rows x cols map is: a float tensor of shape [rows, cols, 1, 2] whose entry [r, c, 0]
    is (c, r). A function of two sizes and a device alone, so a value to compute where it is used, not state
    a forward needs on its module."""
    across = torch.arange(cols, device=device, dtype=torch.float32)
    down = torch.arange(rows, device=device, dtype=torch.float32)
    across, down = across.expand(rows, cols), down.unsqueeze(1).expand(rows, cols)
    return torch.stack((across, down), dim=-1).unsqueeze(2)


def runs_forward_only(module, cls, forward):
    """True if `module(*args)` would do nothing but `forward(module, *args)`: the class is `cls` itself,
    `cls.forward` is `forward`, no `forward` on the instance, and no hook on the module or globally."""
    if (
        type(module) is not cls
        or cls.forward is not forward
        or "forward" in module.__dict__
    ):
        return False
    if (
        module._forward_hooks
        or module._forward_pre_hooks
        or module._backward_hooks
        or module._backward_pre_hooks
    ):
        return False
    if (
        _nnm._global_forward_hooks
        or _nnm._global_forward_pre_hooks
        or _nnm._global_backward_hooks
        or _nnm._global_backward_pre_hooks
    ):
        return False
    return True
