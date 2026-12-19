# mypy: ignore-errors

import itertools

import torch
import torch._subclasses
import torch.utils._pytree as pytree
from torch._subclasses.fake_tensor import FakeTensorMode, UnsupportedFakeTensorException
from torch.utils._python_dispatch import is_traceable_wrapper_subclass


def is_builtin(op):
    return op.namespace in ('aten', 'prims', 'prim')


def fake_check(op, args, kwargs):
    with torch._subclasses.CrossRefFakeMode(ignore_op_fn=is_builtin):
        op(*args, **kwargs)


def symbolic_fake_check(op, args, kwargs):
    if (
        is_builtin(op)
        or not torch._C._dispatch_has_kernel_for_dispatch_key(op.name(), "Meta")
        or torch.Tag.dynamic_output_shape in op.tags
        or torch.Tag.inplace_view in op.tags
        or torch.Tag.data_dependent_output in op.tags
    ):
        return
    if pytree.tree_any_only(
        torch.Tensor, is_traceable_wrapper_subclass, (args, kwargs)
    ):
        return

    from torch._dynamo.source import LocalSource
    from torch._dispatch.python import enable_python_dispatcher
    from torch.fx.experimental.symbolic_shapes import (
        DimDynamic,
        GuardOnDataDependentSymNode,
        ShapeEnv,
        StatelessSymbolicContext,
    )

    counter = itertools.count()
    with FakeTensorMode(shape_env=ShapeEnv()) as fake_mode:
        def to_fake(t):
            ctx = StatelessSymbolicContext(
                dynamic_sizes=[DimDynamic.UNBACKED] * t.dim()
            )
            return fake_mode.from_tensor(
                t,
                source=LocalSource(f"arg{next(counter)}"),
                symbolic_context=ctx,
            )

        try:
            fake_args, fake_kwargs = pytree.tree_map_only(
                torch.Tensor, to_fake, (args, kwargs)
            )
            with enable_python_dispatcher():
                try:
                    op(*fake_args, **fake_kwargs)
                except GuardOnDataDependentSymNode as e:
                    raise RuntimeError(
                        "the Meta/Fake kernel guarded on a symbolic size; express size "
                        f"constraints with torch._check or TORCH_SYM_CHECK.\n{e}"
                    ) from e
        except UnsupportedFakeTensorException:
            return
