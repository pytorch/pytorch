# Propagation of real tensors through fake tensor dispatch, enabled by
# torch._functorch.config.fake_tensor_propagate_real_tensors: run each op on the
# real tensors behind its fake arguments, check the fake kernel's outputs against
# the real ones and infer a fake kernel from the real outputs where needed.
# Shared by FakeTensorMode and the C++ fake mode, which calls run_real_op,
# propagate_real_tensors and infer_fake_from_real_out through
# torch._subclasses.fake_tensor.
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, TYPE_CHECKING, TypeVar

import torch
import torch._library.utils as library_utils
from torch import SymFloat, SymInt, Tensor
from torch._library.fake_class_registry import FakeScriptObject
from torch._logging import dtrace_structured
from torch._subclasses.fake_tensor import (
    is_fake_tensor,
    log,
    maybe_get_real_tensor,
    maybe_set_real_tensor,
    MetadataMismatchError,
    unset_fake_temporarily,
)
from torch.types import py_sym_types
from torch.utils import _pytree as pytree
from torch.utils._pytree import keystr, tree_map, tree_map_


if TYPE_CHECKING:
    from torch._ops import OpOverload
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.utils._pytree import KeyPath


T = TypeVar("T")


def maybe_to_real_tensor(t: T, shape_env: Any) -> T | Tensor | None:
    # Recover the real value shadowing a fake tensor / symbolic value under
    # propagate_real_tensors. Shared by FakeTensorMode._dispatch_impl and the
    # C++ fallback (via propagate_real_tensors).
    if is_fake_tensor(t):
        return maybe_get_real_tensor(t)
    elif isinstance(t, py_sym_types):
        if shape_env is None:
            raise AssertionError("shape_env must not be None for symbolic types")
        return t.node.pytype(
            t.node.expr.xreplace(shape_env.backed_var_to_val).xreplace(
                shape_env.real_tensor_prop_unbacked_vals
            )
        )
    elif isinstance(t, FakeScriptObject):
        return t.real_obj
    else:
        return t


def propagate_real_tensor(t: object, real_t: object, shape_env: Any) -> None:
    # Stamp `real_t` onto fake tensor `t` (recursing through sizes/strides/
    # storage_offset) and record unbacked-symbol -> real-value hints in the
    # ShapeEnv. Shared by FakeTensorMode._dispatch_impl and the C++ fallback.
    import sympy

    from torch.fx.experimental.symbolic_shapes import free_unbacked_symbols

    if is_fake_tensor(t):
        # NB: unconditionally overwrite
        log.debug("maybe_propagate_real_tensors %s -> %s", id(t), id(real_t))
        maybe_set_real_tensor(t, real_t)  # type: ignore[arg-type]
        for s, real_s in zip(t.size(), real_t.size()):  # type: ignore[attr-defined]
            propagate_real_tensor(s, real_s, shape_env)
        if t.layout == torch.strided:  # type: ignore[attr-defined]
            for s, real_s in zip(t.stride(), real_t.stride()):  # type: ignore[attr-defined]
                propagate_real_tensor(s, real_s, shape_env)
            propagate_real_tensor(
                t.storage_offset(),  # type: ignore[attr-defined]
                real_t.storage_offset(),  # type: ignore[attr-defined]
                shape_env,
            )
    elif isinstance(t, py_sym_types) and free_unbacked_symbols(t):
        if isinstance(t.node.expr, sympy.Symbol):
            if shape_env is None:
                raise AssertionError("shape_env must not be None for symbolic Symbol")
            shape_env.set_real_tensor_prop_unbacked_vals(t.node.expr, real_t)
        elif (
            isinstance(s := t.node.expr, sympy.Eq)
            and isinstance(s.lhs, sympy.Symbol)
            and s.rhs == 1
        ):
            if shape_env is None:
                raise AssertionError("shape_env must not be None for symbolic Eq")
            shape_env.set_real_tensor_prop_unbacked_vals(s, real_t)


@dataclass(frozen=True)
class RealOpResult:
    args: tuple[Any, ...]
    kwargs: dict[str, Any]
    real_args: tuple[Any, ...]
    real_kwargs: dict[str, Any]
    real_out: object


def run_real_op(
    fake_mode: Any,
    func: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> RealOpResult | None:
    """Under propagate_real_tensors, run `func` on the real tensors behind its
    fake args before any fake kernel runs. Returns None if a fake arg has no
    real tensor, an unbacked symbol has no real value yet, or the real op
    raises ZeroDivisionError.
    """
    from torch.fx.experimental.symbolic_shapes import free_unbacked_symbols

    shape_env = fake_mode.shape_env
    flat_args, args_spec = pytree.tree_flatten((args, kwargs))
    flat_arg_fake_tensors = [a for a in flat_args if is_fake_tensor(a)]
    if not all(
        maybe_get_real_tensor(e) is not None for e in flat_arg_fake_tensors
    ) or any(
        (
            isinstance(a, py_sym_types)
            and (syms := free_unbacked_symbols(a))
            and shape_env is not None
            and any(s not in shape_env.real_tensor_prop_unbacked_vals for s in syms)
        )
        for a in flat_args
    ):
        # This can happen occasionally legitimately, specifically when you
        # are inside the meta of a data dependent operation and you create
        # a tensor on an unbacked SymInt; at this point in time we don't
        # know what the unbacked SymInt is, but we will know later.
        # However, if there's a bug in the condition above, this condition
        # will also trigger.
        log.debug(
            "SKIPPED propagate_real_tensors %s(%s, %s) %s",
            func,
            flat_arg_fake_tensors,
            flat_args,
            shape_env.real_tensor_prop_unbacked_vals if shape_env else None,
        )
        return None

    log.debug("propagate_real_tensors %s", func)
    real_flat_args = [maybe_to_real_tensor(a, shape_env) for a in flat_args]
    real_args, real_kwargs = pytree.tree_unflatten(real_flat_args, args_spec)

    missing = object()
    real_out = missing
    with unset_fake_temporarily():
        is_builtin = library_utils.is_builtin(func)
        if not is_builtin:
            mutation_checker = library_utils.MutationChecker(
                func, real_flat_args, args_spec
            )
        try:
            real_out = func(*real_args, **real_kwargs)
        except ZeroDivisionError as exc:
            # we shouldn't broadly catch all errors here;
            # some come from real-kernel mutation/aliasing checks we want to run.
            # add more exception types as needed.
            log.debug(
                "real-tensor fallback failed for %s: %s; silently ignoring",
                func,
                exc,
            )
        if not is_builtin:
            mutation_checker.check()  # type: ignore[possibly-undefined]
            library_utils.check_aliasing_constraint(func._name, flat_args, real_out)
    if real_out is missing:
        return None
    return RealOpResult(args, kwargs, real_args, real_kwargs, real_out)


def _maybe_infer_fake(
    fake_mode: FakeTensorMode,
    func: OpOverload,
    path: KeyPath,
    fake: object,
    real: object,
) -> tuple[object | None, bool]:
    """
    Helper to cross-check fake/real output properties & values,
    and create new fake vals if mismatched.
    Returns tuple of object & boolean, for whether or not it was overwrriten
    """
    import sympy

    from torch._subclasses.fake_utils import _check_fake_real_tensors

    def _check_fake_real_vals(fake: Any, real: Any) -> None:
        # use real values + ShapeEnv to check mismatches between potentially symbolic values
        if isinstance(fake, (SymInt, SymFloat)):
            # symbolic expression, ask ShapeEnv to substitute known backed/unbacked values
            if fake_mode.shape_env is None:
                raise AssertionError(
                    "self.shape_env must not be None for symbolic values"
                )
            if (
                not fake.node.expr.free_symbols
                - fake_mode.shape_env.backed_var_to_val.keys()
                - fake_mode.shape_env.real_tensor_prop_unbacked_vals.keys()
            ):
                if (
                    fake_mode.shape_env._maybe_evaluate_static(
                        sympy.Eq(fake.node.expr, real), compute_hint=True
                    )
                    is not sympy.S.true
                ):
                    raise MetadataMismatchError(
                        f"mismatch between fake value {fake} and real value {real} "
                    )
        elif isinstance(
            fake, (int, float, bool)
        ):  # concrete value, check direct equality
            if fake != real:
                raise MetadataMismatchError(
                    f"mismatch between fake value {fake} and real value {real} "
                )

    if isinstance(fake, torch.Tensor):
        try:
            _check_fake_real_tensors(
                real,  # type: ignore[arg-type]
                fake,  # type: ignore[arg-type]
                context="Real tensor propagation found",
                sizes=False,  # manual check below
                strides=False,  # skip strides
                storage_offset=True,
                requires_grad=False,  # issues with FakeTensorConverter preserving requires_grad
            )
        except MetadataMismatchError as exc:
            if torch._functorch.config.generate_fake_kernels_from_real_mismatches:
                dtrace_structured(
                    "mismatched_fake_kernel",
                    metadata_fn=lambda: {
                        "op": str(func),
                        "reason": exc.reason,  # noqa: F821
                    },
                )
                return _infer_fake_from_real_tensor(fake_mode, func, real), True  # type: ignore[arg-type]
            raise MetadataMismatchError(
                f"Real tensor propagation found a metadata mismatch between "
                f"fake tensor {fake} and real tensor {real}, "
                f" at output{keystr(path)}, for func: {func}"
            ) from exc

        for j, (s_fake, s_real) in enumerate(zip(fake.size(), real.size())):  # type: ignore[attr-defined]
            try:
                _check_fake_real_vals(s_fake, s_real)
            except MetadataMismatchError as exc:
                if torch._functorch.config.generate_fake_kernels_from_real_mismatches:
                    dtrace_structured(
                        "mismatched_fake_kernel",
                        metadata_fn=lambda: {
                            "op": str(func),
                            "reason": exc.reason,  # noqa: F821
                        },
                    )
                    return _infer_fake_from_real_tensor(fake_mode, func, real), True  # type: ignore[arg-type]
                raise MetadataMismatchError(
                    f"Real tensor propagation found an output size mismatch between "
                    f"fake shape {s_fake} and real shape {s_real}, "
                    f"at output{keystr(path)}.size({j}), for func: {func}"
                ) from exc
    elif fake is None and real is not None:
        if torch._functorch.config.generate_fake_kernels_from_real_mismatches:
            dtrace_structured(
                "mismatched_fake_kernel",
                metadata_fn=lambda: {
                    "op": str(func),
                    "reason": f"mismatch between fake value {fake} and real value {real}",
                },
            )
            return _infer_fake_from_real_tensor(fake_mode, func, real), True  # type: ignore[arg-type]
        raise MetadataMismatchError(
            f"Real tensor propagation found a metadata mismatch between "
            f"fake tensor {fake} and real tensor {real}, "
            f" at output{keystr(path)}, for func: {func}"
        )
    else:
        try:
            _check_fake_real_vals(fake, real)
        except MetadataMismatchError as exc:
            raise MetadataMismatchError(
                f"Real tensor propagation found an output value mismatch between "
                f"fake output value {fake} and real output value {real}, "
                f"at output{keystr(path)}, for func: {func}"
            ) from exc
    return fake, False


def _maybe_infer_fake_kernel_from_pytree_out(
    fake_mode: FakeTensorMode,
    func: OpOverload,
    fake_in: object,
    real_in: object,
    fake_out: object,
    real_out: object,
) -> object | None:
    """
    Helper to cross-check fake/real output properties & values,
    and create new fake vals if mismatched, but at the kernel level.
    Means this handles pytree outputs & checks aliasing.
    """
    from torch._subclasses.fake_utils import _check_alias_info

    # we might have to clear pending unbacked symbols, if we override the kernel
    pending_unbacked = None
    if fake_mode.shape_env:
        pending_unbacked = list(fake_mode.shape_env.pending_fresh_unbacked_symbols)

    def _clear_pending_unbacked() -> None:
        fake_mode.shape_env.pending_fresh_unbacked_symbols = list(  # type: ignore[union-attr]
            set(fake_mode.shape_env.pending_fresh_unbacked_symbols).difference(  # type: ignore[union-attr]
                pending_unbacked  # type: ignore[arg-type]
            )
        )

    fake_paths_leaves, fake_spec = pytree.tree_flatten_with_path(fake_out)
    real_leaves, _ = pytree.tree_flatten(real_out)
    try:
        # catch aliasing mismatches between fake/real tensors
        _check_alias_info(
            "Real tensor propagation found", real_out, real_in, fake_out, fake_in
        )
    except MetadataMismatchError as exc:
        # if mismatch found, optionally infer fake kernel
        if torch._functorch.config.generate_fake_kernels_from_real_mismatches:
            dtrace_structured(
                "mismatched_fake_kernel",
                metadata_fn=lambda: {
                    "op": str(func),
                    "reason": (
                        f"Mismatched aliasing spec between fake kernel and real kernel: {exc.reason}"  # noqa: F821
                    ),
                },
            )
            # if aliasing mismatches are found, it's likely that the fake tensor impl
            # is incorrectly aliasing, since we don't support aliasing custom ops.
            # in this case we can default to inferring non-aliasing fake kernels from the real outputs.
            _clear_pending_unbacked()
            return tree_map(
                lambda x: _infer_fake_from_real_tensor(fake_mode, func, x), real_out
            )
        else:
            raise MetadataMismatchError(
                f"Real tensor propagation found an aliasing mismatch between "
                f"fake output {fake_out} and real output {real_out}, "
                f" for func: {func}"
            ) from exc

    # if no errors raised, run cross checks on fake/real tensors,
    # optionally overriding individual fake tensors, if individual meta kernel output is incorrect.
    fake_leaves, overrides = zip(
        *[
            fake_mode._maybe_infer_fake(func, _fake_path, _fake_out, _real_out)
            for (_fake_path, _fake_out), _real_out in zip(
                fake_paths_leaves, real_leaves
            )
        ]
    )
    if any(overrides) and pending_unbacked:  # only keep new pending unbacked symbols
        _clear_pending_unbacked()
    return pytree.tree_unflatten(fake_leaves, fake_spec)


def propagate_real_tensors(
    fake_mode: Any, func: Any, real: RealOpResult, fake_out: T
) -> T:
    """Cross-check the fake kernel's outputs against the real outputs from
    run_real_op, attach the reals to the fake outputs and record real values
    for their unbacked symbols.
    """
    from torch.fx.experimental.symbolic_shapes import compute_unbacked_bindings

    log.debug("maybe_propagate_real_tensors %s", func)
    shape_env = fake_mode.shape_env
    real_out = real.real_out

    # cross check fake/real outputs, and optionally override fake kernel mismatches
    inferred_out = fake_mode._maybe_infer_fake_kernel_from_pytree_out(
        func,
        (real.args, real.kwargs),
        (real.real_args, real.real_kwargs),
        fake_out,
        real_out,
    )
    if torch._functorch.config.generate_fake_kernels_from_real_mismatches:
        # this can override the output only when the flag is True
        fake_out = inferred_out

    def go(t: object, real_t: Tensor) -> None:
        propagate_real_tensor(t, real_t, shape_env)

    # populate real_tensor_prop_unbacked_vals
    if (
        not isinstance(fake_out, Tensor)
        and not isinstance(real_out, Tensor)
        and type(fake_out) is not type(real_out)
    ):
        # This can happen when decompositions have different return types,
        # e.g. namedtuple vs. tuple vs. list.
        tree_map_(
            go,
            tuple(pytree.tree_flatten(fake_out)),
            tuple(pytree.tree_flatten(real_out)),
        )
    else:
        tree_map_(go, fake_out, real_out)

    # If a data-dependent op is used in a decomposition, we
    # may need to get the unbacked settings "early"
    # TODO: Is this really needed?
    compute_unbacked_bindings(shape_env, fake_out, peek=True)
    return fake_out


def can_infer_fake_from_real_out(fake_mode: Any, func: Any) -> bool:
    # Inferring a fake kernel from the real output only applies to custom ops,
    # and needs a ShapeEnv for the output sizes.
    return not library_utils.is_builtin(func) and fake_mode.shape_env is not None


def infer_fake_from_real_out(fake_mode: Any, func: Any, real: RealOpResult) -> Any:
    fake_out = inferred_fake_kernel_from_real_out(fake_mode, func, real.real_out)
    dtrace_structured("missing_fake_kernel", metadata_fn=lambda: {"op": str(func)})
    return fake_out


def _infer_fake_from_real_tensor(
    mode: FakeTensorMode, op: torch._ops.OpOverload, real_out: torch.Tensor
) -> torch.Tensor:
    def unsupported(reason: str) -> None:
        raise RuntimeError(
            f"propagate_real_tensors: we cannot infer a Fake kernel "
            f"(meta kernel) for operator {op._name} because {reason}. "
            f"Please use torch.library.register_fake to add a Fake kernel."
        )

    if real_out.storage_offset() != 0:
        unsupported(
            f"a return has a non-zero storage offset {real_out.storage_offset()}"
        )

    # Since PT2 is rank specialized, there's no such thing as a symbolic
    # output rank. So we can assume the fake tensor has the same number of
    # dimensions as the real tensor output.
    #
    # We shouldn't assume the Fake sizes/strides are exactly what we see on
    # the real tensor output (perhaps we should give users a lever to toggle
    # this). This is because there's a good amount of operators that return
    # outputs with data-dependent output shape.
    # So we infer the output sizes to all be unbacked symints
    fake_shape = [
        torch._library.fake_impl.allocate_size(mode.shape_env)
        for _ in range(real_out.dim())
    ]

    # We infer what the strides are. We had a couple of options for this:
    # - assume the strides are computable from the sizes
    # - use new fresh unbacked symints in the strides
    #   This doesn't work that well (PT2 doesn't support unbacked symint strides well)
    # - use the real strides
    #   This can only be used if we assume the strides are static.
    # We went with the first option.
    fake_strides = [-1] * real_out.dim()
    strides = [(s, idx) for idx, s in enumerate(real_out.stride())]
    strides.sort(key=lambda x: (x[0], -x[1]))
    expected = 1
    fake_stride = expected
    for s, idx in strides:
        if s != expected:
            unsupported(
                f"a return was not dense in memory (sizes {real_out.shape} strides {real_out.stride()})"
            )
        fake_strides[idx] = fake_stride
        expected = expected * real_out.shape[idx]
        fake_stride = fake_stride * fake_shape[idx]

    with mode:
        return torch.empty_strided(
            fake_shape,
            fake_strides,
            device=real_out.device,
            dtype=real_out.dtype,
            layout=real_out.layout,
        )


def inferred_fake_kernel_from_real_out(
    mode: FakeTensorMode, op: torch._ops.OpOverload, real_out: Any
) -> Any:
    if mode.shape_env is None:
        raise AssertionError("mode.shape_env must not be None")

    # Only support operators that have all Tensor outputs
    # This is a general limitation on custom ops that we impose for PT2
    # to avoid baking non-symbolic float/int outputs into the graph.
    real_flat_out, spec = pytree.tree_flatten(real_out)
    if not all(isinstance(t, torch.Tensor) for t in real_flat_out):
        raise RuntimeError(
            f"propagate_real_tensors: we don't support operators that return "
            f"non-Tensors. Got {op._schema}"
        )

    fake_flat_out = [_infer_fake_from_real_tensor(mode, op, t) for t in real_flat_out]
    return pytree.tree_unflatten(fake_flat_out, spec)
