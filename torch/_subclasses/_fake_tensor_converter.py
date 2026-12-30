# Conversion of real tensors, and of meta tensors with a device, into fake
# tensors, for both FakeTensorMode and the C++ fake mode.
from __future__ import annotations

import functools
import math
import sys
import weakref
from typing import cast, overload, TYPE_CHECKING
from weakref import ReferenceType

import torch
from torch import Tensor
from torch._C._functorch import is_functorch_wrapped_tensor, is_legacy_batchedtensor
from torch._subclasses.fake_tensor import (
    CppFakeTensorMode,
    FakeTensor,
    is_fake,
    is_fake_tensor,
    is_python_fake_tensor,
    maybe_set_fake_dispatch_keys,
    maybe_set_item_memo,
    UnsupportedFakeTensorException,
)
from torch._subclasses.meta_utils import MetaConverter
from torch.multiprocessing.reductions import StorageWeakRef
from torch.utils._mode_utils import no_dispatch


if TYPE_CHECKING:
    from collections.abc import Callable

    from torch._guards import Source
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.symbolic_shapes import ShapeEnv, SymbolicContext


@functools.cache
def _non_traceable_tensor_types() -> tuple[type[Tensor], ...]:
    # Shared with Dynamo. These subclasses reject metadata reads through
    # __torch_function__. Import lazily to avoid a cycle with torch.nn.
    from torch.nn.utils._expanded_weights import ExpandedWeight

    return (
        torch.nn.parameter.UninitializedBuffer,
        torch.nn.parameter.UninitializedParameter,
        ExpandedWeight,
    )


def _check_fakifiable(t: Tensor) -> None:
    if type(t) is Tensor or type(t) is torch.nn.Parameter:
        return

    from torch.utils.dlpack import ReadOnlyTensorWrapper

    if torch.nn.parameter.is_lazy(t):
        raise ValueError(
            "Attempted to use an uninitialized parameter or buffer. "
            "Run a forward pass to initialize the module before conversion."
        )

    # Avoid importing distributed, including on builds without it.
    sharded = sys.modules.get("torch.distributed._shard.sharded_tensor")
    if isinstance(
        t,
        (
            _non_traceable_tensor_types(),
            ReadOnlyTensorWrapper,
            getattr(sharded, "ShardedTensor", ()),
        ),
    ):
        raise RuntimeError(f"Cannot convert {type(t).__name__} to a fake tensor")


def _is_plain_tensor(t: object) -> bool:
    return (
        type(t) is Tensor
        and t.layout == torch.strided
        and not (
            t.is_sparse
            or t.is_nested
            or is_functorch_wrapped_tensor(t)
            or is_legacy_batchedtensor(t)
            or torch._is_functional_tensor(t)
        )
    )


def _copy_grad_dtype_and_backend_meta(t: Tensor, out: Tensor) -> None:
    # Propagate grad_dtype here rather than in meta_converter because
    # meta tensors don't carry autograd metadata.
    # Unwrap FunctionalTensor because accessing is_leaf/grad_fn on a
    # FunctionalTensor view whose base was mutated (e.g. via set_())
    # triggers lazy view replay through __torch_dispatch__, which
    # errors without an active FunctionalTensorMode.
    inner_t = (
        torch._from_functional_tensor(t.elem)
        if isinstance(t, torch._subclasses.functional_tensor.FunctionalTensor)
        else t
    )
    if (
        inner_t.requires_grad
        and inner_t.is_leaf
        and inner_t.grad_dtype != inner_t.dtype
        and out.is_leaf
    ):
        out.grad_dtype = inner_t.grad_dtype

    # Propagate backend-specific metadata (e.g. PrivateUse1 BackendMeta) from
    # the (unwrapped) real tensor onto the fake tensor. for_fake lets the
    # backend drop data that is invalid on a fake; a no-op when there is none.
    torch._utils.copy_backend_meta(inner_t, out, for_fake=True)


# Similar to `MetaConverter`, this is a class for converting
# multiple tensors into fake tensors which share the same view/storage
# structure. Like `MetaConverter`, it uses `WeakIdRef` to
# hold a weak reference for all memoized tensors.
class FakeTensorConverter:
    @property
    def tensor_memo(
        self,
    ) -> weakref.WeakValueDictionary[torch._subclasses.meta_utils.MetaTensorId, Tensor]:
        return self.meta_converter.tensor_memo

    # Holds FakeTensors, or C++ fakes for a C++ mode's converter (cpp_fakes)
    meta_converter: MetaConverter[Tensor]
    constant_storage_mapping: dict[StorageWeakRef, list[ReferenceType[FakeTensor]]]
    export: bool

    def __init__(
        self, *, copy_data: bool = False, export: bool = False, cpp_fakes: bool = False
    ) -> None:
        self.meta_converter = MetaConverter(copy_data=copy_data, cpp_fakes=cpp_fakes)
        # Wrapper attributes, gradients and view bases are described recursively
        # without passing through from_real_tensor again.
        self.meta_converter.describer.check_tensor = _check_fakifiable
        self.export = export

        # map from to storage to corresponding constant tensors
        self.constant_storage_mapping = {}

    def add_constant_storage_mapping(self, fake_tensor: FakeTensor) -> None:
        # when you have a constant, aliased tensor:
        # const_tensor.add_(torch.rand([1]))
        # all aliases of it must become no longer const
        if not is_python_fake_tensor(fake_tensor) or fake_tensor.constant is None:
            raise AssertionError("fake_tensor must be a FakeTensor with a constant")
        weak_st = StorageWeakRef(fake_tensor.constant._typed_storage())

        # we need a map from a weak storage to all of its corresponding
        # constant tensors. python doesn't have the weak value equivalent
        # of defaultdict(list), so we are using a WeakValueDictionary as one
        if weak_st not in self.constant_storage_mapping:
            self.constant_storage_mapping[weak_st] = []
        self.constant_storage_mapping[weak_st].append(weakref.ref(fake_tensor))

    def invalidate_constant_aliases(self, tensor: Tensor) -> None:
        if is_python_fake_tensor(tensor):
            raise AssertionError("Expected a real tensor, not a FakeTensor")

        weak_st = StorageWeakRef(tensor._typed_storage())
        if weak_st not in self.constant_storage_mapping:
            return

        for weak_tensor_ref in self.constant_storage_mapping[weak_st]:
            ten = weak_tensor_ref()
            if ten is not None:
                # pyrefly: ignore [missing-attribute]
                ten._fix_weakref()
                ten.constant = None

        del self.constant_storage_mapping[weak_st]

    def clear_non_cpu_constants(self) -> None:
        """Clear non-CPU constants while keeping cheap CPU constants for folding."""
        for weak_st, weak_tensor_refs in list(self.constant_storage_mapping.items()):
            live_tensor_refs: list[ReferenceType[FakeTensor]] = []
            constant: Tensor | None = None
            for weak_tensor_ref in weak_tensor_refs:
                ten = weak_tensor_ref()
                if ten is None or ten.constant is None:
                    continue

                live_tensor_refs.append(weak_tensor_ref)
                if constant is None:
                    constant = ten.constant

            if constant is None:
                del self.constant_storage_mapping[weak_st]
            elif constant.device.type == "cpu":
                self.constant_storage_mapping[weak_st] = live_tensor_refs
            else:
                self.invalidate_constant_aliases(constant)

    def _check_mode_kind(self, fake_mode: FakeTensorMode | CppFakeTensorMode) -> None:
        # A converter makes one kind of fake, which the casts to FakeTensor in
        # this class rely on
        if isinstance(fake_mode, CppFakeTensorMode) != self.meta_converter.cpp_fakes:
            kind = type(fake_mode).__name__
            raise AssertionError(
                f"this converter's cpp_fakes does not match the {kind}; use the "
                "mode's own fake_tensor_converter"
            )

    def _get_memo(self, t: Tensor) -> Tensor | None:
        tid = self.meta_converter.describer.lookup_tensor.get(t)
        if tid is None:
            return None
        return self.tensor_memo.get(tid)

    def set_tensor_memo(self, t: Tensor, v: Tensor) -> None:
        tid = self.meta_converter.describer.get_tensor_id(t)
        self.meta_converter.tensor_memo[tid] = v

    # You can have a real tensor that you need to convert into a fake tensor.
    # If you have a meta tensor already, call from_meta_and_device.
    #
    # You're allowed to pass a meta tensor to be turned into a fake
    # tensor; although an odd thing to do, this can occur if you're doing
    # cross ref testing and the inner test is already operating on meta tensors.
    @overload
    def from_real_tensor(
        self,
        fake_mode: FakeTensorMode,
        t: Tensor,
        make_constant: bool = False,
        shape_env: ShapeEnv | None = None,
        *,
        source: Source | None = None,
        symbolic_context: SymbolicContext | None = None,
        trace: bool = True,
    ) -> FakeTensor: ...

    @overload
    def from_real_tensor(
        self,
        fake_mode: CppFakeTensorMode,
        t: Tensor,
        make_constant: bool = False,
        shape_env: ShapeEnv | None = None,
        *,
        source: Source | None = None,
        symbolic_context: SymbolicContext | None = None,
        trace: bool = True,
    ) -> Tensor: ...

    def from_real_tensor(
        self,
        fake_mode: FakeTensorMode | CppFakeTensorMode,
        t: Tensor,
        make_constant: bool = False,
        shape_env: ShapeEnv | None = None,
        *,
        source: Source | None = None,
        symbolic_context: SymbolicContext | None = None,
        trace: bool = True,
    ) -> Tensor:
        self._check_mode_kind(fake_mode)
        cpp_fakes = self.meta_converter.cpp_fakes
        # see note [Tensor Fakification and Symbol Caching]
        if not symbolic_context and not source and shape_env:
            if tracing_context := torch._guards.TracingContext.try_get():
                if t in tracing_context.tensor_to_context:
                    symbolic_context = tracing_context.tensor_to_context[t]
                    from torch.fx.experimental.symbolic_shapes import (
                        StatefulSymbolicContext,
                    )

                    if not isinstance(symbolic_context, StatefulSymbolicContext):
                        raise AssertionError(
                            f"Expected StatefulSymbolicContext, got {type(symbolic_context)}"
                        )
                    source = symbolic_context.tensor_source

        # Non-strict export can bypass Dynamo. Reject unsupported subclasses
        # before disabling the __torch_function__ checks they rely on.
        _check_fakifiable(t)

        # Converting a real tensor to a fake must not run a subclass's
        # __torch_function__ (gh-205666): the conversion reads metadata such as
        # `_base` and property getters (`is_quantized`, `is_mkldnn`,
        # `requires_grad`, `is_leaf`), and an override that runs ops would
        # otherwise run them on real tensors while a FakeTensorMode is active.
        # The guard also covers the meta conversion and metadata propagation,
        # so user hooks invoked there (__tensor_flatten__ and
        # __tensor_unflatten__ of traceable wrapper subclasses) see
        # torch._C._is_torch_function_enabled() return False. TorchFunctionModes
        # and __torch_dispatch__ still run.
        with torch._C.DisableTorchFunctionSubclass():
            # A memo hit preserves the existing fake, including its constant status.
            maybe_memo = self._get_memo(t)
            if maybe_memo is not None:
                if t.is_mkldnn and not maybe_memo.is_mkldnn:
                    maybe_set_fake_dispatch_keys(maybe_memo, torch._C._dispatch_keys(t))
                return maybe_memo
            # not yet supported in metatensors
            if t.is_quantized:
                raise UnsupportedFakeTensorException(
                    "quantized nyi in meta tensors", quantized_input=True
                )
            if type(t) is torch.nn.Parameter:
                if make_constant:
                    raise AssertionError("make_constant must be False for nn.Parameter")
            # The C++ mode records a constant on the fake itself, which a wrapper of
            # C++ fakes is not, and only for a real constant, on a memo miss.
            if make_constant and cpp_fakes and not _is_plain_tensor(t):
                msg = "constants that are not plain tensors nyi in C++ fake tensors"
                raise UnsupportedFakeTensorException(msg)
            if make_constant and cpp_fakes and is_fake_tensor(t):
                msg = "fake constants nyi in C++ fake tensors"
                raise UnsupportedFakeTensorException(msg)

            constant = t if make_constant else None

            # This callback is used by both subclass and inner tensors. Require the
            # caller to explicitly specify the device in case outer and inner tensors
            # have different devices.
            def mk_fake_tensor(
                make_meta_t: Callable[[], Tensor], device: torch.device | str
            ) -> Tensor:
                # NB: don't use in_kernel_invocation_manager. to
                # ensure FakeTensor can internally do constant computation
                # as necessary.  Invocation manager is "more correct" as
                # it works for more operators in make_meta_t, but
                # invariant is that make_meta_t only calls factories
                # for which it is not strictly necessary to use the
                # invocation manager (I think!)
                with no_dispatch():
                    if isinstance(fake_mode, CppFakeTensorMode):
                        return torch._C._from_meta_and_device(
                            make_meta_t(), torch.device(device), fake_mode
                        )
                    return FakeTensor(
                        fake_mode,
                        make_meta_t(),
                        # pyrefly: ignore [bad-argument-type]
                        device,
                        # TODO: callback might be used in recursive contexts, in
                        # which case using t is wrong!  BUG!
                        constant=constant,
                    )

            out = self.meta_converter(
                t,
                shape_env=shape_env,
                callback=mk_fake_tensor,
                source=source,
                symbolic_context=symbolic_context,
                trace=trace,
            )
            if out is NotImplemented:
                raise UnsupportedFakeTensorException("meta converter nyi")
            if t.is_mkldnn:
                maybe_set_fake_dispatch_keys(out, torch._C._dispatch_keys(t))

            _copy_grad_dtype_and_backend_meta(t, out)

        self._maybe_memoize_item(fake_mode, t, out, shape_env, source, symbolic_context)
        if make_constant:
            if cpp_fakes:
                # The C++ mode records the constant's storage aliases itself.
                torch._C._set_fake_constant(out, constant)
            else:
                self.add_constant_storage_mapping(cast(FakeTensor, out))
        # NB: meta_converter set the memo
        return out

    # Memoizes item() of a real 0-d CPU tensor on its fake: the value itself for
    # plain FakeTensorMode use, or a fresh symbol when the tensor has a source.
    def _maybe_memoize_item(
        self,
        fake_mode: FakeTensorMode | CppFakeTensorMode,
        t: Tensor,
        out: Tensor,
        shape_env: ShapeEnv | None,
        source: Source | None,
        symbolic_context: SymbolicContext | None,
    ) -> None:
        from torch._dynamo.source import RandomValueSource

        value = None
        if (
            not self.export
            and _is_plain_tensor(t)  # mostly, we want to know if item() works
            and not is_fake(t)
            and t.dim() == 0
            and t.device.type == "cpu"
            # All integer types are fair game, because signed overflow is UB
            # (and even int64 can overflow, since integers in Python are
            # arbitrary precision). But only float64 is OK for float, because
            # switching between float32 and float64 changes semantics in an
            # observable way without hitting UB.
            and t.dtype
            in [torch.int64, torch.int32, torch.int16, torch.int8, torch.float64]
            # Dynamo may pass shape_env=None for static fakification while
            # the mode still owns a ShapeEnv. In that case, do not install a
            # concrete Python scalar where Dynamo expects a SymNode-like memo.
            #
            # Similarly, compiler tracing can use a FakeTensorMode without a
            # ShapeEnv; keep concrete memos limited to truly manual/plain
            # FakeTensorMode usage so _local_scalar_dense tracing semantics do
            # not change under AOT/Inductor.
            and (
                source is not None
                or (
                    fake_mode.shape_env is None
                    and torch._guards.TracingContext.try_get() is None
                )
            )
            # Impede setting up item() on things coming from random.  These
            # are not "real" item() calls, instead UnspecializedPythonVariable
            # is unsafely pretending an int is a tensor, which can sometimes
            # implicitly cause an item call.  The problem is this is pretty
            # unsound: there's no reason substituting an int with a Tensor is
            # going to give the same results.  Today, you mostly get around
            # this by typically not having capture_scalar_outputs on and graph
            # breaking when someone tries to use the unspec variable in an
            # int-y context.  But allowing it through here would break that.
            # So don't.
            #
            # Once random values are setup to be represented as
            # SymNodeVariable, this condition can be removed.  To check if
            # you've done it right, this is a good test:
            #
            #   PYTORCH_TEST_WITH_DYNAMO=1 python test/test_reductions.py -k
            #   TestReductionsDeviceCPU.test_dim_reduction_fns_fn_name_amax_cpu_bfloat16
            and (source is None or not isinstance(source, RandomValueSource))
            # In Dynamo, shape_env is never none (even with static shapes).
            # However, FakeTensorMode can be used by hand and in some cases
            # ShapeEnv is not allocated.
            and (source is None or shape_env is not None)
        ):
            from torch._dynamo.source import CallMethodItemSource, FloatTensorSource
            from torch.fx.experimental.symbolic_shapes import DimDynamic

            with no_dispatch():
                value = t.item()
            if not math.isnan(value) and not math.isinf(value):
                if source is None:
                    # Plain FakeTensorMode may not have a ShapeEnv. Preserve
                    # the concrete scalar memo for real 0-D tensor inputs.
                    maybe_set_item_memo(out, value)
                else:
                    if shape_env is None:
                        raise AssertionError("shape_env unexpectedly missing")
                    # Peephole strip out unnecessary torch.as_tensor(x).item()
                    if isinstance(source, FloatTensorSource):
                        item_source = source.base
                    else:
                        item_source = CallMethodItemSource(source)
                    symbol = shape_env.create_unspecified_symbol(
                        value,
                        source=item_source,
                        dynamic_dim=DimDynamic.DYNAMIC,
                        symbolic_context=symbolic_context,
                    )
                    # NB: reusing item_memo here ensures that we invalidate on
                    # mutation
                    if t.dtype == torch.int64:
                        maybe_set_item_memo(
                            out,
                            shape_env.create_symintnode(
                                symbol,
                                hint=value,
                                source=item_source,
                            ),
                        )
                    elif t.dtype == torch.float64:
                        maybe_set_item_memo(
                            out,
                            shape_env.create_symfloatnode(
                                symbol,
                                hint=value,
                                source=item_source,
                            ),
                        )

    # If you specify the device, it MUST be a meta tensor that is not fake.
    @overload
    def from_meta_and_device(
        self,
        fake_mode: FakeTensorMode,
        t: Tensor,
        device: torch.device,
        pytype: type[torch.Tensor] | None = None,
        dispatch_keys: torch.DispatchKeySet | None = None,
    ) -> FakeTensor: ...

    @overload
    def from_meta_and_device(
        self,
        fake_mode: CppFakeTensorMode,
        t: Tensor,
        device: torch.device,
        pytype: type[torch.Tensor] | None = None,
        dispatch_keys: torch.DispatchKeySet | None = None,
    ) -> Tensor: ...

    def from_meta_and_device(
        self,
        fake_mode: FakeTensorMode | CppFakeTensorMode,
        t: Tensor,
        device: torch.device,
        pytype: type[torch.Tensor] | None = None,
        dispatch_keys: torch.DispatchKeySet | None = None,
    ) -> Tensor:
        self._check_mode_kind(fake_mode)
        if t.device.type != "meta":
            raise AssertionError(
                f"tensor's device must be `meta`, got {t.device.type} instead"
            )
        # A fake also reports meta on the meta device or inside a kernel
        if is_fake_tensor(t):
            raise AssertionError(
                "expected a plain meta tensor that is not fake; use an existing "
                "fake directly, or make a new meta tensor outside the fake mode, "
                "e.g. under torch._subclasses.fake_tensor.unset_fake_temporarily()"
            )
        # This is a bit abusive (this is not the "real" tensor) but whatever,
        # the meta tensor should be fresh so there's no way to get it wrong
        maybe_memo = self._get_memo(t)
        if maybe_memo is not None:
            return maybe_memo
        out = fake_mode._make_fake_tensor(
            t, device, pytype=pytype, dispatch_keys=dispatch_keys
        )
        self.set_tensor_memo(t, out)
        return out
