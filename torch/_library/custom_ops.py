# mypy: allow-untyped-defs
import collections
import inspect
import logging
import operator
import threading
import warnings
import weakref
from collections.abc import Callable, Iterable, Sequence
from contextlib import contextmanager
from typing import Any, overload, TYPE_CHECKING, TypeAlias, Union

import torch
from torch import _C, _ops, Tensor
from torch.types import _dtype
from torch.utils._exposed_in import exposed_in

from . import autograd, utils
from .effects import EffectType
from .opaque_object import _resolve_opaque_type_names_in_schema


device_types_t: TypeAlias = str | Sequence[str] | None  # noqa: PYI042
tags_t: TypeAlias = _C.Tag | Sequence[_C.Tag] | None  # noqa: PYI042
log = logging.getLogger(__name__)


def _normalize_tags(tags: tags_t) -> tuple[_C.Tag, ...]:
    if tags is None:
        return ()
    if isinstance(tags, _C.Tag):
        tags = (tags,)
    return tuple(dict.fromkeys(tags))


def _with_pt2_compliant_tag(tags: Sequence[_C.Tag]) -> list[_C.Tag]:
    return [
        _C.Tag.pt2_compliant_tag,
        *(tag for tag in tags if tag != _C.Tag.pt2_compliant_tag),
    ]


@overload
def custom_op(
    name: str,
    fn: None = None,
    /,
    *,
    mutates_args: str | Iterable[str],
    device_types: device_types_t = None,
    schema: str | None = None,
    tags: tags_t = None,
) -> Callable[[Callable[..., object]], "CustomOpDef"]: ...


@overload
def custom_op(
    name: str,
    fn: Callable[..., object],
    /,
    *,
    mutates_args: str | Iterable[str],
    device_types: device_types_t = None,
    schema: str | None = None,
    tags: tags_t = None,
) -> "CustomOpDef": ...


@exposed_in("torch.library")
def custom_op(
    name: str,
    fn: Callable | None = None,
    /,
    *,
    mutates_args: str | Iterable[str],
    device_types: device_types_t = None,
    schema: str | None = None,
    tags: tags_t = None,
) -> Union[Callable[[Callable[..., object]], "CustomOpDef"], "CustomOpDef"]:
    """Wraps a function into custom operator.

    Reasons why you may want to create a custom op include:
    - Wrapping a third-party library or custom kernel to work with PyTorch
    subsystems like Autograd.
    - Preventing torch.compile/export/FX tracing from peeking inside your function.

    This API is used as a decorator around a function (please see examples).
    The provided function must have type hints; these are needed to interface
    with PyTorch's various subsystems.

    Args:
        name (str): A name for the custom op that looks like "{namespace}::{name}",
            e.g. "mylib::my_linear". The name is used as the op's stable identifier
            in PyTorch subsystems (e.g. torch.export, FX graphs).
            To avoid name collisions, please use your project name as the namespace;
            e.g. all custom ops in pytorch/fbgemm use "fbgemm" as the namespace.
        mutates_args (Iterable[str] or "unknown"): The names of args that the function mutates.
            This MUST be accurate, otherwise, the behavior is undefined. When the schema
            is inferred, "unknown" assumes that all Tensor inputs are mutated. With an
            explicit schema, pass the names of the mutated arguments.
        device_types (str | None | Sequence[str]): The device type(s) the function
            is valid for. If no device type is provided, then the function
            is used as the default implementation for all device types.
            Examples: "cpu", "cuda".
            When registering a device-specific implementation for an operator that accepts no Tensors,
            we require the operator to have a "device: torch.device argument".
        schema (str | None): A schema string for the operator. If None
            (recommended) we'll infer a schema for the operator from its type
            annotations. We recommend letting us infer a schema unless you
            have a specific reason not to.
            Example: "(Tensor x, int y) -> (Tensor, Tensor)".
        tags (Tag | Sequence[Tag] | None): one or more tags to apply to the
            operator. Use ``torch.Tag.inplace`` for operators that mutate their
            first Tensor argument and return it. Use ``torch.Tag.out`` for
            operators that mutate keyword-only output tensors and return them.
            Like PyTorch's built-in ``out=`` operators, ``torch.Tag.out``
            custom ops do not support autograd.

    The following types are supported for the wrapped function's input parameters:

        - Scalars: ``int``, ``float``, ``bool``, ``str``, ``torch.types.Number``
        - Tensors: ``torch.Tensor``
        - Enums/devices: ``torch.dtype``, ``torch.device``
        - Flat list of the same type: ``list[torch.Tensor]``,
          ``list[int]``, ``list[float]``, ``list[bool]``,
          ``list[torch.types.Number]``
        - Optionals: ``Optional`` of any of the above scalar/tensor types
        - Types registered via :func:`torch.library.register_custom_class`

    The following types are supported for the return value:

        ``torch.Tensor``, ``list[torch.Tensor]``, ``int``, ``float``,
        ``bool``, ``torch.types.Number``.

    .. note::
        We recommend not passing in a ``schema`` arg and instead letting us infer
        it from the type annotations. It is error-prone to write your own schema.
        You may wish to provide your own schema if our interpretation of
        the type annotation is not what you want.
        For more info on how to write a schema string, see
        `here <https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/README.md#func>`_

    Examples::
        >>> import torch
        >>> from torch import Tensor
        >>> from torch.library import custom_op
        >>> import numpy as np
        >>>
        >>> @custom_op("mylib::numpy_sin", mutates_args=())
        >>> def numpy_sin(x: Tensor) -> Tensor:
        >>>     x_np = x.cpu().numpy()
        >>>     y_np = np.sin(x_np)
        >>>     return torch.from_numpy(y_np).to(device=x.device)
        >>>
        >>> x = torch.randn(3)
        >>> y = numpy_sin(x)
        >>> assert torch.allclose(y, x.sin())
        >>>
        >>> # Example of a custom op that only works for one device type.
        >>> @custom_op("mylib::numpy_sin_cpu", mutates_args=(), device_types="cpu")
        >>> def numpy_sin_cpu(x: Tensor) -> Tensor:
        >>>     x_np = x.numpy()
        >>>     y_np = np.sin(x_np)
        >>>     return torch.from_numpy(y_np)
        >>>
        >>> x = torch.randn(3)
        >>> y = numpy_sin_cpu(x)
        >>> assert torch.allclose(y, x.sin())
        >>>
        >>> # Example of a custom op that mutates an input
        >>> @custom_op("mylib::numpy_sin_inplace", mutates_args={"x"}, device_types="cpu")
        >>> def numpy_sin_inplace(x: Tensor) -> None:
        >>>     x_np = x.numpy()
        >>>     np.sin(x_np, out=x_np)
        >>>
        >>> x = torch.randn(3)
        >>> expected = x.sin()
        >>> numpy_sin_inplace(x)
        >>> assert torch.allclose(x, expected)
        >>>
        >>> # Example of a custom op with inplace semantics
        >>> @custom_op(
        >>>     "mylib::numpy_sin_",
        >>>     mutates_args={"x"},
        >>>     device_types="cpu",
        >>>     tags=torch.Tag.inplace,
        >>> )
        >>> def numpy_sin_(x: Tensor) -> Tensor:
        >>>     x_np = x.numpy()
        >>>     np.sin(x_np, out=x_np)
        >>>     return x
        >>>
        >>> x = torch.randn(3)
        >>> expected = x.sin()
        >>> result = numpy_sin_(x)
        >>> assert result is x
        >>> assert torch.allclose(x, expected)
        >>>
        >>> # Example of a custom op with out= semantics
        >>> @custom_op(
        >>>     "mylib::numpy_sin_out",
        >>>     mutates_args={"out"},
        >>>     device_types="cpu",
        >>>     tags=torch.Tag.out,
        >>> )
        >>> def numpy_sin_out(x: Tensor, *, out: Tensor) -> Tensor:
        >>>     x_np = x.numpy()
        >>>     out_np = out.numpy()
        >>>     np.sin(x_np, out=out_np)
        >>>     return out
        >>>
        >>> x = torch.randn(3)
        >>> out = torch.empty_like(x)
        >>> result = numpy_sin_out(x, out=out)
        >>> assert result is out
        >>> assert torch.allclose(out, x.sin())
        >>>
        >>> # Example of a factory function
        >>> @torch.library.custom_op("mylib::bar", mutates_args={}, device_types="cpu")
        >>> def bar(device: torch.device) -> Tensor:
        >>>     return torch.ones(3)
        >>>
        >>> bar("cpu")
        >>>
        >>> # Example of a custom op with list inputs
        >>> @custom_op("mylib::weighted_sum", mutates_args=())
        >>> def weighted_sum(
        >>>     tensors: list[Tensor],
        >>>     weights: list[float],
        >>> ) -> Tensor:
        >>>     return sum(t * w for t, w in zip(tensors, weights))
        >>>
        >>> x = torch.randn(3)
        >>> y = torch.randn(3)
        >>> out = weighted_sum([x, y], [0.3, 0.7])

    """

    stacklevel = 2 if fn is None else 3

    def inner(fn: Callable[..., object]) -> CustomOpDef:
        import torch

        normalized_tags = _normalize_tags(tags)
        if schema is None:
            schema_str = torch.library.infer_schema(
                fn,
                mutates_args=mutates_args,
                tags=normalized_tags,
            )
        else:
            if isinstance(mutates_args, str) and mutates_args == "unknown":
                raise ValueError(
                    '`mutates_args="unknown"` cannot be used with an explicit schema. '
                    "Pass the names of the mutated arguments in `mutates_args` instead."
                )
            schema_str = _resolve_opaque_type_names_in_schema(schema)

        namespace, opname = name.split("::")
        cpp_schema = _C.parse_schema(opname + schema_str)
        if schema is not None:
            # Check that schema's alias annotations match those of `mutates_args`.
            expected = set()
            for arg in cpp_schema.arguments:
                if arg.alias_info is not None and arg.alias_info.is_write:
                    expected.add(arg.name)
            if expected != set(mutates_args):
                raise ValueError(
                    f"Attempted to create a custom op with `mutates_args={mutates_args}` "
                    f"and `schema={schema}. The schema suggests that the op mutates {expected}"
                    f"which is different from what was provided to us in `mutates_args`. "
                    f"Please make these consistent."
                )
        opdef_cls = (
            _TorchBindCustomOpDef
            if _ops._has_script_object_arg(cpp_schema)
            else CustomOpDef
        )
        result = opdef_cls(
            namespace,
            opname,
            schema_str,
            fn,
            normalized_tags,
            _stacklevel=stacklevel,
        )
        try:
            result.register_kernel(device_types)(fn)
            # The op's own kernel, not one the module running custom_op overrides it with.
            if isinstance(module := getattr(fn, "__module__", None), str):
                result._backend_fn_callers = dict.fromkeys(
                    result._backend_fn_callers, module
                )
            result._opoverload._enable_pyobj_dispatch(True)
        except Exception:
            result._rollback_registration()
            raise
        return result

    if fn is None:
        return inner
    return inner(fn)


_CUSTOM_OP_DEF_SIGNATURE = inspect.Signature(
    [
        inspect.Parameter("args", inspect.Parameter.VAR_POSITIONAL),
        inspect.Parameter("kwargs", inspect.Parameter.VAR_KEYWORD),
    ]
)
_CUSTOM_OP_DEF_CALL = property(operator.attrgetter("_opoverload._op"))


class CustomOpDef:
    """CustomOpDef is a wrapper around a function that turns it into a custom op.

    It has various methods for registering additional behavior for this
    custom op.

    You should not instantiate CustomOpDef directly; instead, use the
    :func:`torch.library.custom_op` API.
    """

    def __init__(
        self,
        namespace: str,
        name: str,
        schema: str,
        fn: Callable,
        tags: tags_t = None,
        *,
        _stacklevel: int = 1,
    ) -> None:
        # Fields used to interface with the PyTorch dispatcher
        self._namespace = namespace
        self._name = name
        self._schema = schema
        self._tags = _normalize_tags(tags)

        self._init_fn = fn
        # Without PyObject dispatch, _opoverload._op is a pybind11 builtin with
        # no __text_signature__, so inspect.signature(op) raises ValueError.
        # Keep this on the instance so inspect.signature(CustomOpDef) still
        # reflects __init__.
        self.__signature__ = _CUSTOM_OP_DEF_SIGNATURE
        # Runs instead of a kernel disabled with set_kernel_enabled. The lambda
        # keeps _disable_dynamo from unwrapping fn or setting attributes on it.
        self._init_fn_without_dynamo: Callable[..., object] = torch._disable_dynamo(
            lambda *args, **kwargs: fn(*args, **kwargs)
        )

        self._backend_fns: dict[str | None, Callable] = {}
        # Keeps a stub from replacing itself after register_kernel replaced it.
        self._backend_fns_lock = threading.Lock()
        # The utils.caller_module() of each register_kernel call, by dispatch key,
        # as the dispatcher records only this file.
        self._backend_fn_callers: dict[str, str] = {}
        self._abstract_fn: Callable | None = None
        self._setup_context_fn: Callable | None = None
        self._backward_fn: Callable | None = None
        self._torch_dispatch_fns: dict[type, Callable] = {}
        self._vmap_fn: Callable | None = None
        self._autocast_dtype: dict[str, _dtype | None] = {}
        self._is_inplace = False
        self._is_out = False
        self._out_kwarg_names: tuple[str, ...] = ()

        schema_str = self._name + self._schema
        cpp_schema = _C.parse_schema(schema_str)
        self._validate_schema(cpp_schema, schema_str)
        utils.warn_unsupported_schema_types(
            cpp_schema, qualname=self._qualname, stacklevel=_stacklevel + 1
        )
        self._lib = get_library_allowing_overwrite(self._namespace, self._name)
        try:
            self._register_to_dispatcher(schema_str, self._tags, cpp_schema=cpp_schema)
        except Exception:
            self._rollback_registration()
            raise
        self._disabled_kernel: set = set()
        self._used_triton_kernels: list[Any] = list()
        OPDEFS[self._qualname] = self
        # Rebind any live CustomOpDefs previously created for this qualname so
        # callers still holding them use the new OpOverload instead of one
        # whose OperatorDef was destroyed by get_library_allowing_overwrite.
        all_opdefs = _ALL_OPDEFS.setdefault(self._qualname, weakref.WeakSet())
        for old in list(all_opdefs):
            old._opoverload = self._opoverload
            if (
                type(old) is not type(self)
                and type(old) in (CustomOpDef, _TorchBindCustomOpDef)
                and type(self) in (CustomOpDef, _TorchBindCustomOpDef)
            ):
                old.__class__ = type(self)
        all_opdefs.add(self)

    def _rollback_registration(self) -> None:
        self._lib._destroy()
        if OPDEF_TO_LIB.get(self._qualname) is self._lib:
            del OPDEF_TO_LIB[self._qualname]
        OPDEFS.pop(self._qualname, None)
        existing = _ALL_OPDEFS.get(self._qualname)
        if existing is not None:
            existing.discard(self)
            destroyed = _DestroyedOpOverload(self._qualname)
            for old in list(existing):
                old._opoverload = destroyed  # type: ignore[assignment]
            if not existing:
                _ALL_OPDEFS.pop(self._qualname, None)

    @property
    def _qualname(self) -> str:
        return f"{self._namespace}::{self._name}"

    def __repr__(self) -> str:
        return f"<CustomOpDef({self._qualname})>"

    @contextmanager
    def set_kernel_enabled(self, device_type: str, enabled: bool = True):
        """
        Disable or re-enable an already registered kernel for this custom operator.

        If the kernel is already disabled/enabled, this is a no-op.

        Note:
            If a kernel is first disabled and then registered, it is disabled until enabled again.

        Args:
            device_type (str): The device type to disable/enable the kernel for.
            disable (bool): Whether to disable or enable the kernel.

        Example:
            >>> inp = torch.randn(1)
            >>>
            >>> # define custom op `f`.
            >>> @custom_op("mylib::f", mutates_args=())
            >>> def f(x: Tensor) -> Tensor:
            >>>     return torch.zeros(1)
            >>>
            >>> print(f(inp))  # tensor([0.]), default kernel
            >>>
            >>> @f.register_kernel("cpu")
            >>> def _(x):
            >>>     return torch.ones(1)
            >>>
            >>> print(f(inp))  # tensor([1.]), CPU kernel
            >>>
            >>> # temporarily disable the CPU kernel
            >>> with f.set_kernel_enabled("cpu", enabled = False):
            >>>     print(f(inp))  # tensor([0.]) with CPU kernel disabled

        """
        action = "enable" if enabled else "disable"
        originally_disabled = device_type in self._disabled_kernel
        if device_type not in self._backend_fns:
            log.warning(
                "Attempted to %s kernel for %s but no kernel was registered for this device type.",
                action,
                device_type,
            )

        if not enabled:
            if originally_disabled:
                log.warning(
                    "Attempted to disable kernel for %s but it was already disabled.",
                    device_type,
                )
            else:
                self._disabled_kernel.add(device_type)
        else:  # enable the kernel
            if not originally_disabled:
                log.warning(
                    "Attempted to enable kernel for %s but it was already enabled.",
                    device_type,
                )
            else:
                self._disabled_kernel.remove(device_type)

        try:
            yield
        finally:
            # restore original state
            if originally_disabled:
                self._disabled_kernel.add(device_type)
            else:
                self._disabled_kernel.discard(device_type)

    def _make_backend_fn(
        self, device_type: str | None, fn: Callable[..., object]
    ) -> Callable[..., object]:
        """Makes a stand-in for fn in _backend_fns. Its first call replaces it
        with fn wrapped to disable Dynamo. Building that wrapper needs
        torch._dynamo, which can't be imported while torch is being imported,
        and some custom ops are defined then.
        """

        def stub(*args: object, **kwargs: object) -> object:
            from torch._dynamo.eval_frame import _disabled_wrapper

            wrapper = _disabled_wrapper(fn, wrapping=False, explicit_signature=True)
            with self._backend_fns_lock:
                if self._backend_fns.get(device_type) is stub:
                    self._backend_fns[device_type] = wrapper
            return wrapper(*args, **kwargs)

        return stub

    def _make_backend_impl(self, device_type: str | None) -> Callable[..., object]:
        """Makes the dispatcher kernel for device_type, which runs the function
        registered for it and checks the result against the schema."""

        def get_module():
            if device_type in self._disabled_kernel:
                fn = self._init_fn
            else:
                fn = self._backend_fns[device_type]
            fn = getattr(fn, "_torchdynamo_orig_callable", fn)
            return inspect.getmodule(fn) or getattr(fn, "__qualname__", fn)

        is_inplace = self._is_inplace
        is_out = self._is_out
        out_kwarg_names = self._out_kwarg_names
        schema = self._opoverload._schema
        check_aliasing = not (is_inplace or is_out or schema._is_view_op())
        any_output_is_alias = _C._any_output_is_alias_to_input_or_output

        def backend_impl(*args, **kwargs):
            if device_type in self._disabled_kernel:
                result = self._init_fn_without_dynamo(*args, **kwargs)
            else:
                result = self._backend_fns[device_type](*args, **kwargs)

            if check_aliasing:
                if any_output_is_alias(args, kwargs, result):
                    raise utils._aliasing_constraint_error(self._name, get_module)
            elif is_inplace:
                if result is not args[0]:
                    raise RuntimeError(
                        f"{self._name} (with implementation in {get_module()}): "
                        "An operator tagged with torch.Tag.inplace must "
                        "return its first argument."
                    )
            elif is_out:
                if len(out_kwarg_names) == 1:
                    returns_out_args = result is kwargs[out_kwarg_names[0]]
                else:
                    returns_out_args = (
                        isinstance(result, tuple)
                        and len(result) == len(out_kwarg_names)
                        and all(
                            result[i] is kwargs[name]
                            for i, name in enumerate(out_kwarg_names)
                        )
                    )
                if not returns_out_args:
                    raise RuntimeError(
                        f"{self._name} (with implementation in {get_module()}): "
                        "An operator tagged with torch.Tag.out must "
                        "return its mutable keyword-only arguments."
                    )
            return result

        return backend_impl

    def register_kernel(
        self, device_types: device_types_t, fn: Callable | None = None, /
    ) -> Callable:
        """Register an implementation for a device type for this operator.

        Some valid device_types are: "cpu", "cuda", "xla", "mps", "ipu", "xpu".
        This API may be used as a decorator.

        Args:
            fn (Callable): The function to register as the implementation for
                the given device types.
            device_types (str | Sequence[str]): The device device_types to register an impl to.

        Examples::
            >>> # xdoctest: +REQUIRES(env:TORCH_DOCTEST_CUDA)
            >>> import torch
            >>> from torch import Tensor
            >>> from torch.library import custom_op
            >>> import numpy as np
            >>>
            >>> # Create a custom op that works on cpu
            >>> @custom_op("mylib::numpy_sin", mutates_args=(), device_types="cpu")
            >>> def numpy_sin(x: Tensor) -> Tensor:
            >>>     x_np = x.numpy()
            >>>     y_np = np.sin(x_np)
            >>>     return torch.from_numpy(y_np)
            >>>
            >>> # Add implementations for the cuda device
            >>> @numpy_sin.register_kernel("cuda")
            >>> def _(x):
            >>>     x_np = x.cpu().numpy()
            >>>     y_np = np.sin(x_np)
            >>>     return torch.from_numpy(y_np).to(device=x.device)
            >>>
            >>> x_cpu = torch.randn(3)
            >>> x_cuda = x_cpu.cuda()
            >>> assert torch.allclose(numpy_sin(x_cpu), x_cpu.sin())
            >>> assert torch.allclose(numpy_sin(x_cuda), x_cuda.sin())

        """

        def inner(fn):
            if device_types is None or isinstance(device_types, str):
                dtypes: list[str | None] = [device_types]
            else:
                dtypes = list(device_types)
            for device_type in dtypes:
                key = "CompositeExplicitAutograd"
                if device_type is not None:
                    key = _C._dispatch_key_for_device(device_type)
                if device_type not in self._backend_fns:
                    backend_impl = self._make_backend_impl(device_type)
                    self._lib.impl(self._name, backend_impl, key)

                backend_fn = self._make_backend_fn(device_type, fn)
                with self._backend_fns_lock:
                    self._backend_fns[device_type] = backend_fn
                self._backend_fn_callers[key] = utils.caller_module()
            return fn

        if device_types is not None and not utils.has_tensor_arg(
            self._opoverload._schema
        ):
            device_arg_index = utils.get_device_arg_index(self._opoverload._schema)
            if device_arg_index is None:
                raise ValueError(
                    "Functions without tensor inputs are required to have a `device: torch.device` argument"
                )
            self._register_backend_select_dispatcher(device_arg_index)

        # See NOTE: [Supporting decorator and non-decorator usage]
        if fn is None:
            return inner
        return inner(fn)

    def register_fake(self, fn: Callable, /) -> Callable:
        r"""Register a FakeTensor implementation for this custom op.

        This is necessary to get the operator to work efficiently with torch.compile.

        The Fake impl (sometimes also known as a meta kernel or abstract impl)
        specifies the behavior of this operator on Tensors that carry no data.
        Given some input Tensors with certain properties
        (sizes/strides/storage_offset/device), it specifies what the properties of
        the output Tensors are.

        Please see :func:`torch.library.register_fake` for more details.

        Args:
            fn (Callable): The function to register as the FakeTensor
                implementation.

        Examples:
            >>> import torch
            >>> import numpy as np
            >>> from torch import Tensor
            >>>
            >>> # Example 1: an operator without data-dependent output shape
            >>> @torch.library.custom_op("mylib::linear", mutates_args=())
            >>> def linear(x: Tensor, weight: Tensor, bias: Tensor) -> Tensor:
            >>>     return (x @ weight.t()) + bias
            >>>
            >>> @linear.register_fake
            >>> def _(x, weight, bias):
            >>>     assert x.dim() == 2
            >>>     assert weight.dim() == 2
            >>>     assert bias.dim() == 1
            >>>     assert x.shape[1] == weight.shape[1]
            >>>     assert weight.shape[0] == bias.shape[0]
            >>>     assert x.device == weight.device
            >>>     return x.new_empty(x.size(0), weight.size(0))
            >>>
            >>> x = torch.randn(2, 2)
            >>> weight = torch.randn(2, 2)
            >>> bias = torch.randn(2)
            >>> # xdoctest: +SKIP("Requires Python <= 3.11")
            >>> out = torch.compile(linear, fullgraph=True)(x, weight, bias)
            >>> # xdoctest: +SKIP("Requires Python <= 3.11")
            >>> assert torch.allclose(out, torch.nn.functional.linear(x, weight, bias))
            >>>
            >>> # Example 2: an operator with data-dependent output shape
            >>> @torch.library.custom_op("mylib::nonzero", mutates_args=())
            >>> def nonzero(x: Tensor) -> Tensor:
            >>>     x_np = x.cpu().numpy()
            >>>     res = np.stack(np.nonzero(x_np), axis=1)
            >>>     return torch.tensor(res, device=x.device)
            >>>
            >>> @nonzero.register_fake
            >>> def _(x):
            >>> # Number of nonzero-elements is data-dependent.
            >>> # Since we cannot peek at the data in an abstract impl,
            >>> # we use the ctx object to construct a new symint that
            >>> # represents the data-dependent size.
            >>>     ctx = torch.library.get_ctx()
            >>>     nnz = ctx.new_dynamic_size()
            >>>     shape = [nnz, x.dim()]
            >>>     result = x.new_empty(shape, dtype=torch.int64)
            >>>     return result
            >>>
            >>> x = torch.tensor([0, 1, 2, 0, 0, 1])
            >>> # xdoctest: +SKIP("Requires Python <= 3.11")
            >>> out = torch.compile(nonzero, fullgraph=True)(x)
            >>> # xdoctest: +SKIP("Requires Python <= 3.11")
            >>> assert torch.allclose(out, x.nonzero())

        """
        if self._is_inplace or self._is_out:
            tag = "torch.Tag.inplace" if self._is_inplace else "torch.Tag.out"
            warnings.warn(
                f"The fake registration for {self} is unnecessary. Custom ops "
                f"tagged with {tag} already get an autogenerated fake kernel. "
                "The provided fake impl will be used instead.",
                stacklevel=2,
            )
        self._abstract_fn = fn
        return fn

    def register_effect(self, effect: EffectType | None) -> None:
        self._lib._register_effectful_op(self._qualname, effect)

    def register_torch_dispatch(
        self, torch_dispatch_class: Any, fn: Callable | None = None, /
    ) -> Callable:
        r"""Registers a torch_dispatch rule for the given operator and ``torch_dispatch_class``.

        This allows for open registration to specify the behavior between the operator
        and the ``torch_dispatch_class`` without needing to modify the ``torch_dispatch_class``
        or the operator directly.

        Please see :func:`torch.library.register_torch_dispatch` for examples and more details.
        """

        def register(fn):
            if torch_dispatch_class not in self._torch_dispatch_fns:

                def inner(*args, **kwargs):
                    return self._torch_dispatch_fns[torch_dispatch_class](
                        *args, **kwargs
                    )

                self._lib._register_torch_dispatch_rule(
                    self._name, torch_dispatch_class, inner
                )
            self._torch_dispatch_fns[torch_dispatch_class] = fn
            return fn

        if fn is None:
            return register
        else:
            return register(fn)

    def register_autograd(
        self,
        backward: Callable,
        /,
        *,
        setup_context: Callable | None = None,
    ) -> None:
        r"""Register a backward formula for this custom op.

        In order for an operator to work with autograd, you need to register
        a backward formula:
        1. You must tell us how to compute gradients during the backward pass
        by providing us a "backward" function.
        2. If you need any values from the forward to compute gradients, you can
        use `setup_context` to save values for backward.

        ``backward_fn`` runs during the backward pass. It accepts ``(ctx, *grads)``:
        - ``grads`` is one or more gradients. The number of gradients matches
        the number of outputs of the operator.
        The ``ctx`` object is `the same ctx object <context_method_mixins>`_ used by
        :class:`torch.autograd.Function`. The semantics of ``backward_fn`` are the
        same as :meth:`torch.autograd.Function.backward`.

        .. warning::
            The strides of the gradients passed to ``backward_fn`` are undefined:
            they may not match the strides of the corresponding forward outputs
            (for example, the backward of :func:`torch.cat` produces gradients
            that are non-contiguous views into a larger tensor). If
            ``backward_fn`` calls a kernel that assumes a particular memory
            layout (such as a raw Triton or CUDA kernel), it must call
            :meth:`~torch.Tensor.contiguous` on the gradients or handle their
            strides explicitly. Backward formulas composed of PyTorch operations
            handle arbitrary strides automatically.

        ``setup_context(ctx, inputs, output)`` runs during the forward pass.
        Please save quantities needed for backward onto the ``ctx`` object via
        either :meth:`torch.autograd.function.FunctionCtx.save_for_backward`
        or assigning them as attributes of ``ctx``. If your custom op has
        kwarg-only arguments, we expect the signature of ``setup_context``
        to be ``setup_context(ctx, inputs, keyword_only_inputs, output)``.

        Both ``setup_context_fn`` and ``backward_fn`` must be traceable. That is,
        they may not directly access :meth:`torch.Tensor.data_ptr` and they must
        not depend on or mutate global state. If you need a non-traceable backward,
        you can make it a separate custom_op that you call inside ``backward_fn``.

        If you need different autograd behavior on different devices, then we
        recommend creating two different custom operators, one for each device
        that needs different behavior, and switching between them at runtime.

        Examples:
            >>> import torch
            >>> import numpy as np
            >>> from torch import Tensor
            >>>
            >>> @torch.library.custom_op("mylib::numpy_sin", mutates_args=())
            >>> def numpy_sin(x: Tensor) -> Tensor:
            >>>     x_np = x.cpu().numpy()
            >>>     y_np = np.sin(x_np)
            >>>     return torch.from_numpy(y_np).to(device=x.device)
            >>>
            >>> def setup_context(ctx, inputs, output) -> Tensor:
            >>>     x, = inputs
            >>>     ctx.save_for_backward(x)
            >>>
            >>> def backward(ctx, grad):
            >>>     x, = ctx.saved_tensors
            >>>     return grad * x.cos()
            >>>
            >>> numpy_sin.register_autograd(backward, setup_context=setup_context)
            >>>
            >>> x = torch.randn(3, requires_grad=True)
            >>> y = numpy_sin(x)
            >>> (grad_x,) = torch.autograd.grad(y, x, torch.ones_like(y))
            >>> assert torch.allclose(grad_x, x.cos())
            >>>
            >>> # Example with a keyword-only arg
            >>> @torch.library.custom_op("mylib::numpy_mul", mutates_args=())
            >>> def numpy_mul(x: Tensor, *, val: float) -> Tensor:
            >>>     x_np = x.cpu().numpy()
            >>>     y_np = x_np * val
            >>>     return torch.from_numpy(y_np).to(device=x.device)
            >>>
            >>> def setup_context(ctx, inputs, keyword_only_inputs, output) -> Tensor:
            >>>     ctx.val = keyword_only_inputs["val"]
            >>>
            >>> def backward(ctx, grad):
            >>>     return grad * ctx.val
            >>>
            >>> numpy_mul.register_autograd(backward, setup_context=setup_context)
            >>>
            >>> x = torch.randn(3, requires_grad=True)
            >>> y = numpy_mul(x, val=3.14)
            >>> (grad_x,) = torch.autograd.grad(y, x, torch.ones_like(y))
            >>> assert torch.allclose(grad_x, torch.full_like(x, 3.14))

        """
        schema = self._opoverload._schema
        if utils.is_out(self._opoverload):
            raise RuntimeError(
                f"Cannot register autograd formula for operator tagged with "
                f"torch.Tag.out: {self}. Out variants do not support autograd."
            )
        if not utils.is_functional_schema(schema, allow_valid_view=True):
            raise RuntimeError(
                f"Cannot register autograd formula for non-functional operator "
                f"{self} with schema {schema}. Please create "
                f"a functional operator and register an autograd formula for that."
            )

        self._backward_fn = backward
        self._setup_context_fn = setup_context

    def _register_to_dispatcher(
        self,
        schema_str: str,
        tags: Sequence[_C.Tag],
        *,
        cpp_schema: _C.FunctionSchema,
    ) -> None:
        self._define_dispatcher_op(schema_str, tags, cpp_schema=cpp_schema)
        self._is_inplace = utils.is_inplace(self._opoverload)
        self._is_out = utils.is_out(self._opoverload)
        if self._is_out:
            _, out_kwarg_names = utils.mutated_args_kwargs(self._opoverload._schema)
            self._out_kwarg_names = tuple(out_kwarg_names)
        self._register_fake_dispatcher_impl()
        self._register_autograd_dispatcher_impl()
        self._register_adinplaceorview_dispatcher_impl()

    def _validate_schema(self, schema: _C.FunctionSchema, schema_str: str) -> None:
        if utils.has_kwarg_only_tensors(schema) and torch.Tag.out not in self._tags:
            # If you want to support this, the progression is:
            # - supporting kwarg-only Tensors that are non-differentiable
            # - supporting kwarg-only Tensors (regardless of differentiability)
            raise NotImplementedError(
                f"custom_op with kwarg-only Tensor args. Please make your "
                f"tensors not kwarg-only. Got: {schema_str}"
            )

    def _define_dispatcher_op(
        self,
        schema_str: str,
        tags: Sequence[_C.Tag],
        *,
        cpp_schema: _C.FunctionSchema | None = None,
    ) -> None:
        self._lib._define(
            schema_str,
            tags=_with_pt2_compliant_tag(tags),
            _warn_unsupported_types=False,
            _parsed_schema=cpp_schema,
        )
        self._opoverload = utils.lookup_op(self._qualname)

    def _register_fake_dispatcher_impl(self) -> None:
        def fake_impl(*args, **kwargs):
            if self._abstract_fn is None:
                if utils.can_generate_trivial_fake_impl(self._opoverload):
                    return utils.generate_trivial_fake_impl(
                        self._opoverload, *args, **kwargs
                    )
                raise RuntimeError(
                    f"There was no fake impl registered for {self}. "
                    f"This is necessary for torch.compile/export/fx tracing to work. "
                    f"Please use `{self._init_fn.__name__}.register_fake` to add an "
                    f"fake impl."
                )
            return self._abstract_fn(*args, **kwargs)

        self._lib._register_fake(self._name, fake_impl, _stacklevel=5)

    def _register_autograd_dispatcher_impl(self) -> None:
        autograd_impl = autograd.make_autograd_impl(self._opoverload, self)
        # When no input needs grad, autograd_impl only redispatches below
        # Autograd (redispatch_no_grad), which the dispatcher can do itself.
        # See Note [Skipping custom_op's Autograd kernel].
        self._lib._impl_with_options(
            self._name,
            autograd_impl,
            "Autograd",
            with_keyset=True,
            skip_if_no_grad=True,
        )

    def _register_adinplaceorview_dispatcher_impl(self) -> None:
        schema = self._opoverload._schema
        if not (schema._is_view_op() or schema.is_mutable):
            return

        if not schema._is_view_op():
            # Bumps the version of each mutated argument, then redispatches
            # past ADInplaceOrView, in C++.
            self._lib.m.register_mutation_version_bump(self._name)  # type: ignore[union-attr]
            return

        self._lib.m.register_ad_inplace_or_view_fallback(self._name)  # type: ignore[union-attr]

        if schema.is_mutable:
            self._register_view_mutation_version_bump(schema)

    def _register_view_mutation_version_bump(self, schema: _C.FunctionSchema) -> None:
        # For a mutable view op; see _register_adinplaceorview_dispatcher_impl.
        mutated_idxs, mutated_keys = utils.mutated_args_kwargs(schema)
        original_kernel = torch._C._dispatch_get_computed_kernel_for_dispatch_key(
            f"{self._lib.ns}::{self._name}", "ADInplaceOrView"
        )

        def adinplaceorview_impl(keyset, *args, **kwargs):
            # The dispatcher normalizes non-keyword-only arguments into args.
            # Avoid filling defaults for every schema argument on this hot path.
            for idx in mutated_idxs:
                if idx < len(args):
                    increment_version(args[idx])
            for key in mutated_keys:
                if key in kwargs:
                    increment_version(kwargs[key])
            # View ops need the C++ fallback for aliasing tracking
            return original_kernel.call_boxed(keyset, *args, **kwargs)

        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="Warning only once for all operators",
                category=UserWarning,
            )
            self._lib.impl(
                self._name,
                adinplaceorview_impl,
                "ADInplaceOrView",
                with_keyset=True,
            )

    def _register_backend_select_dispatcher(self, device_arg_index: int):
        """
        Switch on the device argument to select the correct backend to dispatch to.
        """

        device_arg = self._opoverload._schema.arguments[device_arg_index]
        device_arg_name = device_arg.name
        default_value = device_arg.default_value
        default_device_type = default_value.type if default_value is not None else None

        def backend_select(keyset, *args, **kwargs):
            if device_arg_index < len(args):
                device = args[device_arg_index].type
            elif device_arg_name in kwargs:
                device = kwargs[device_arg_name].type
            elif default_device_type is not None:
                # The dispatcher drops trailing arguments equal to their
                # default, so an omitted or default device is not passed.
                device = default_device_type
            else:
                raise RuntimeError(
                    f"{self._name} requires a `{device_arg_name}` argument."
                )
            if device not in self._backend_fns:
                raise RuntimeError(
                    f"{self._name} does not have a kernel registered for {device}. "
                    "Please use register_kernel to do so."
                )
            # pyrefly: ignore [bad-argument-type]
            dispatch_key = _C._dispatch_key_for_device(device)
            dispatch_key = getattr(_C.DispatchKey, dispatch_key)
            return self._opoverload.redispatch(
                _C.DispatchKeySet(dispatch_key), *args, **kwargs
            )

        self._lib.impl(self._name, backend_select, "BackendSelect", with_keyset=True)

    if TYPE_CHECKING:

        def __call__(self, *args: Any, **kwargs: Any) -> Any: ...

    else:
        # Python looks up __call__ on the type. With a C getter, calling a
        # CustomOpDef calls the OpOverload's _op (the PyObject dispatch fast
        # path) with the caller's arguments, without a Python frame.
        # OpOverload.__call__ only calls _op; TorchBindOpOverload's doesn't (see
        # _TorchBindCustomOpDef). Dynamo traces the call as a call to the
        # OpOverload (see UserDefinedObjectVariable.call_function).
        __call__ = _CUSTOM_OP_DEF_CALL

    def register_vmap(
        self,
        func: Callable | None = None,
    ):
        r"""Register a vmap implementation to support :func:`torch.vmap` for this custom op.

        This API may be used as a decorator.

        In order for an operator to work with :func:`torch.vmap`, you may need to register a
        vmap implementation in the following signature:

            ``vmap_func(info, in_dims: Tuple[Optional[int]], *args, **kwargs)``,

        where ``*args`` and ``**kwargs`` are the arguments and kwargs for ``op``.

        It specifies how do we compute the batched version of ``op`` given inputs with an additional
        dimension (specified by ``in_dims``).

        For each arg in ``args``, ``in_dims`` has a corresponding ``Optional[int]``. It is ``None``
        if the arg is not a Tensor or if the arg is not being vmapped over, otherwise, it is an integer
        specifying what dimension of the Tensor is being vmapped over.

        ``info`` is a collection of additional metadata that may be helpful:
        ``info.batch_size`` specifies the size of the dimension being vmapped over, while
        ``info.randomness`` is the ``randomness`` option that was passed to :func:`torch.vmap`.

        The return of the function ``func`` is a tuple of ``(output, out_dims)``. Similar to ``in_dims``,
        ``out_dims`` should be of the same structure as ``output`` and contain one ``out_dim``
        per output that specifies if the output has the vmapped dimension and what index it is in.

        Examples:
            >>> import torch
            >>> import numpy as np
            >>> from torch import Tensor
            >>> from typing import Tuple
            >>>
            >>> def to_numpy(tensor):
            >>>     return tensor.cpu().numpy()
            >>>
            >>> lib = torch.library.Library("mylib", "FRAGMENT")
            >>> @torch.library.custom_op("mylib::numpy_cube", mutates_args=())
            >>> def numpy_cube(x: Tensor) -> Tuple[Tensor, Tensor]:
            >>>     x_np = to_numpy(x)
            >>>     dx = torch.tensor(3 * x_np ** 2, device=x.device)
            >>>     return torch.tensor(x_np ** 3, device=x.device), dx
            >>>
            >>> def numpy_cube_vmap(info, in_dims, x):
            >>>     result = numpy_cube(x)
            >>>     return result, (in_dims[0], in_dims[0])
            >>>
            >>> numpy_cube.register_vmap(numpy_cube_vmap)
            >>>
            >>> x = torch.randn(3)
            >>> torch.vmap(numpy_cube)(x)
            >>>
            >>> @torch.library.custom_op("mylib::numpy_mul", mutates_args=())
            >>> def numpy_mul(x: Tensor, y: Tensor) -> Tensor:
            >>>     return torch.tensor(to_numpy(x) * to_numpy(y), device=x.device)
            >>>
            >>> @numpy_mul.register_vmap
            >>> def numpy_mul_vmap(info, in_dims, x, y):
            >>>     x_bdim, y_bdim = in_dims
            >>>     x = x.movedim(x_bdim, -1) if x_bdim is not None else x.unsqueeze(-1)
            >>>     y = y.movedim(y_bdim, -1) if y_bdim is not None else y.unsqueeze(-1)
            >>>     result = x * y
            >>>     result = result.movedim(-1, 0)
            >>>     return result, 0
            >>>
            >>>
            >>> x = torch.randn(3)
            >>> y = torch.randn(3)
            >>> torch.vmap(numpy_mul)(x, y)
        """
        from torch._functorch.autograd_function import custom_function_call_vmap_helper
        from torch._functorch.pyfunctorch import retrieve_current_functorch_interpreter

        def register(func):
            need_register = self._vmap_fn is None
            self._vmap_fn = func

            if need_register:

                def wrapped_func(keyset, *args, **kwargs):
                    interpreter = retrieve_current_functorch_interpreter()
                    return custom_function_call_vmap_helper(
                        # pyrefly: ignore[bad-argument-type]
                        interpreter,
                        # pyrefly: ignore[bad-argument-type]
                        self._vmap_fn,
                        self._opoverload,
                        *args,
                        **kwargs,
                    )

                self._lib.impl(
                    self._name, wrapped_func, "FuncTorchBatched", with_keyset=True
                )

        if func is None:
            return register
        else:
            return register(func)

    def register_autocast(
        self,
        device_type: str,
        cast_inputs: _dtype,
    ):
        r"""Register an autocast dispatch rule for this custom op.

        Valid ``device_type`` values include any device type that supports autocast.
        See :func:`torch.amp.is_autocast_available` for details.

        Args:
            op (str | OpOverload): The operator to register an autocast dispatch rule to.
            device_type(str):  Device type to use. 'cuda', 'cpu', 'xpu', or any other device type that supports autocast.
                The type is the same as the `type` attribute of a :class:`torch.device`.
                Thus, you may obtain the device type of a tensor using `Tensor.device.type`.
            cast_inputs (:class:`torch.dtype`): When custom op runs in an autocast-enabled region,
                casts incoming floating-point Tensors to the target dtype (non-floating-point Tensors
                are not affected), then executes custom op with autocast disabled.
            lib (Optional[Library]): If provided, the lifetime of this registration

        Examples::
            >>> # xdoctest: +REQUIRES(env:TORCH_DOCTEST_CUDA)
            >>> import torch
            >>> from torch import Tensor
            >>> from torch.library import custom_op
            >>>
            >>> # Create a custom op that works on cuda
            >>> @torch.library.custom_op("mylib::my_sin", mutates_args=())
            >>> def my_sin(x: Tensor) -> Tensor:
            >>>     return torch.sin(x)
            >>>
            >>> # Register autocast dispatch rule for the cuda device
            >>> torch.library.register_autocast("mylib::my_sin", "cuda", torch.float16)
            >>>
            >>> x = torch.randn(3, dtype=torch.float32, device="cuda")
            >>> with torch.autocast("cuda", dtype=torch.float16):
            >>>     y = torch.ops.mylib.my_sin(x)
            >>> assert y.dtype == torch.float16

        """
        if not isinstance(device_type, str):
            raise ValueError(
                f"Expected `device_type` of type `str`, got: `{type(device_type)}`"
            )
        if not torch._C._is_autocast_available(device_type):
            raise ValueError(f"Device type '{device_type}' does not support autocast.")

        need_register = self._autocast_dtype.get(device_type) is None
        if need_register:
            self._autocast_dtype[device_type] = cast_inputs
        autocast_key = "Autocast" + torch._C._dispatch_key_for_device(device_type)
        autocast_dispatch_key = getattr(torch._C.DispatchKey, autocast_key)

        def kernel(_, *args, **kwargs):
            if len(kwargs) != 0:
                raise AssertionError(
                    f"Custom ops do not support kwargs yet, got {list(kwargs.keys())}"
                )
            with torch._C._ExcludeDispatchKeyGuard(
                torch._C.DispatchKeySet(autocast_dispatch_key)
            ):
                return self._opoverload(*_cast(args, device_type, cast_inputs))

        if need_register:
            self._lib.impl(self._name, kernel, autocast_key, with_keyset=True)

        return kernel


class _DestroyedOpOverload:
    def __init__(self, qualname: str) -> None:
        self._qualname = qualname

    def _op(self, *args: Any, **kwargs: Any) -> Any:
        raise RuntimeError(
            f"Operator '{self._qualname}' doesn't have a schema registered"
        )

    __call__ = _op


class _TorchBindCustomOpDef(CustomOpDef):
    # An op with a torchbind object argument has a TorchBindOpOverload, whose
    # __call__ dispatches FakeScriptObject arguments in Python; the C++
    # Dispatcher can't take them.
    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._opoverload(*args, **kwargs)


# TODO: Merge this function with torch.amp.autocast_mode._cast, and refactor it
# into a utility function once custom ops support arbitrary input types.
def _cast(value, device_type: str, dtype: _dtype):
    if isinstance(value, torch.Tensor):
        is_eligible = (
            value.is_floating_point()
            and value.device.type == device_type
            and (value.dtype is not torch.float64)
        )
        return value.to(dtype) if is_eligible else value
    elif isinstance(value, (str, bytes)):
        return value
    elif isinstance(value, collections.abc.Iterable):
        iterable = (_cast(v, device_type, dtype) for v in value)
        if isinstance(value, (list, tuple)):
            return type(value)(iterable)
        else:
            return iterable
    else:
        return value


def increment_version(val: Any) -> None:
    if isinstance(val, Tensor):
        torch.autograd.graph.increment_version(val)
    elif isinstance(val, (tuple, list)):
        for v in val:
            if isinstance(v, Tensor):
                torch.autograd.graph.increment_version(v)


# NOTE: [Supporting decorator and non-decorator usage]
#
# Some APIs may be both used as a decorator and not as a decorator.
# For example:
#
# >>> def fn(x):
# >>>     return x.sin()
# >>>
# >>> # Usage 1: not as a decorator
# >>> numpy_sin.register_kernel("cuda", fn)
# >>>
# >>> # Usage 2: as a decorator
# >>> @numpy_sin.register_kernel("cuda")
# >>> def fn2(x):
# >>>     return x.sin
#
# The way we support this is that `register_kernel` accepts an optional `fn`.
# If `fn` is provided (Usage 1), then we know that the user is using it not
# as a decorator.
# If `fn` is not provided (Usage 2), then `register_kernel` needs to return a
# decorator.


OPDEF_TO_LIB: dict[str, "torch.library.Library"] = {}
OPDEFS: weakref.WeakValueDictionary = weakref.WeakValueDictionary()
_ALL_OPDEFS: dict[str, weakref.WeakSet["CustomOpDef"]] = {}


def get_library_allowing_overwrite(
    namespace: str, name: str
) -> "torch.library.Library":
    qualname = f"{namespace}::{name}"

    if qualname in OPDEF_TO_LIB:
        OPDEF_TO_LIB[qualname]._destroy()
        del OPDEF_TO_LIB[qualname]

    lib = torch.library.Library(namespace, "FRAGMENT")
    OPDEF_TO_LIB[qualname] = lib
    return lib


def _maybe_get_opdef(
    op: CustomOpDef | _ops.OpOverload | str,
) -> CustomOpDef | None:
    if isinstance(op, CustomOpDef):
        return op
    if isinstance(op, _ops.OpOverload):
        op = op._name
    if not isinstance(op, str):
        raise AssertionError(f"op must be str, got {type(op)}")
    if op in OPDEFS:
        return OPDEFS[op]
    return None
