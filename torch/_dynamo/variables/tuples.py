"""
Variable tracking for tuples (`TupleVariable`), `torch.Size` (`SizeVariable`)
and tuple iterators in Dynamo.
"""

import operator
from typing import Any, TYPE_CHECKING

import torch
import torch.fx
from torch._guards import ReconstructionStatus
from torch._subclasses.fake_tensor import maybe_get_fake_constant

from .. import graph_break_hints
from ..bytecode_transformation import create_build_tuple, create_call_function
from ..exc import raise_observed_exception, raise_type_error, unimplemented
from ..utils import (
    check_positional,
    get_fake_value,
    iter_contains,
    no_keywords,
    set_example_value,
    tracked_repr,
    unpack_iterable,
)
from .base import Method, MutationType, ValueMutationNew, VariableTracker
from .constant import ConstantVariable
from .lists import (
    _seq_index_or_raise,
    _seq_richcompare,
    _seq_tree_map_branch,
    _seq_tree_map_with_path_branch,
    BaseListIteratorVariable,
)
from .object_protocol import (
    maybe_get_python_type,
    pyindex_check,
    pynumber_as_ssize_t,
    pyslice_check,
    pytuple_check,
    pytuple_checkexact,
    repr_guard,
    type_implements_nb_index,
)


if TYPE_CHECKING:
    from torch._dynamo.codegen import PyCodegen
    from torch._dynamo.symbolic_convert import InstructionTranslatorBase


class TupleVariable(VariableTracker):  # noqa: RVT001
    # PyTuple_Type: https://github.com/python/cpython/blob/v3.13.0/Objects/tupleobject.c#L846
    _cpython_type = tuple
    # CPython's ValueError text for a failed .index(): tuple (and so namedtuple
    # and torch.Size) ignores the value, while list and deque repr it.
    _index_not_found_msg = "tuple.index(x): x not in tuple"

    _nonvar_fields = {
        "_checking_python_constant",
        *VariableTracker._nonvar_fields,
    }

    def __init__(
        self,
        items: list[VariableTracker],
        **kwargs: Any,
    ) -> None:
        if "_checking_python_constant" in kwargs:
            kwargs.pop("_checking_python_constant")
        super().__init__(**kwargs)
        if not isinstance(items, list):
            raise AssertionError(f"items must be a list, got {type(items).__name__}")
        if not all(isinstance(x, VariableTracker) for x in items):
            raise AssertionError("all items must be VariableTracker instances")
        self.items: list[VariableTracker] = items
        # re-entrancy guard for is_python_constant: a tuple can hold a list
        # that holds the tuple.
        self._checking_python_constant = False

    def _new_tuple(
        self,
        items: list[VariableTracker],
        mutation_type: MutationType | None = None,
    ) -> "TupleVariable":
        return type(self)(items, mutation_type=mutation_type)

    def debug_repr_helper(self, prefix: str, suffix: str) -> str:
        return prefix + ", ".join(i.debug_repr() for i in self.items) + suffix

    def as_python_constant(self) -> Any:
        return self.python_type()([x.as_python_constant() for x in self.items])

    def is_python_constant(self) -> bool:
        if self._checking_python_constant:
            return False
        self._checking_python_constant = True
        try:
            return all(x.is_python_constant() for x in self.items)
        finally:
            self._checking_python_constant = False

    def _as_proxy(self) -> list[Any]:
        return [x.as_proxy() for x in self.items]

    def as_proxy(self) -> Any:
        return self.python_type()(self._as_proxy())

    def getitem_const(
        self, tx: "InstructionTranslatorBase", arg: VariableTracker
    ) -> VariableTracker:
        # tuplesubscript: https://github.com/python/cpython/blob/v3.13.0/Objects/tupleobject.c#L783-L826
        # The message names the C type, not a subclass (torch.Size()[5] says
        # "tuple index out of range").
        if pyindex_check(maybe_get_python_type(arg)):
            index = pynumber_as_ssize_t(tx, arg).as_python_constant()
            try:
                return self.items[index]
            except IndexError:
                raise_observed_exception(
                    IndexError, tx, args=["tuple index out of range"]
                )
        elif pyslice_check(arg):
            index = arg.as_index_slice(tx)
            if index.step == 0:
                raise_observed_exception(
                    ValueError, tx, args=["slice step cannot be zero"]
                )
            # Slicing a tuple gives a new local, not sourced from self.
            mutation_type = ValueMutationNew() if self.mutation_type else None
            return self._new_tuple(self.items[index], mutation_type=mutation_type)
        else:
            raise_type_error(
                tx,
                f"{self.python_type_name()} indices must be integers or slices, "
                f"not {arg.python_type_name()}",
            )

    def unpack_var_sequence(
        self, tx: "InstructionTranslatorBase"
    ) -> list[VariableTracker]:
        return list(self.items)

    def sq_length_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        return VariableTracker.build(tx, len(self.items))

    mp_length_impl = sq_length_impl

    def sq_contains_impl(
        self, tx: "InstructionTranslatorBase", item: VariableTracker
    ) -> VariableTracker:
        # tuplecontains: https://github.com/python/cpython/blob/v3.13.0/Objects/tupleobject.c#L367-L377
        # TODO(dynamo-team): Replace iter_contains by a proper impl. once we
        # implement PyObject_RichCompare
        return iter_contains(self.items, item, tx)

    call_tree_map_branch = _seq_tree_map_branch
    call_tree_map_with_path_branch = _seq_tree_map_with_path_branch

    def mp_subscript_impl(
        self,
        tx: "InstructionTranslatorBase",
        key: VariableTracker,
    ) -> VariableTracker:
        return self.getitem_const(tx, key)

    def sq_item_impl(
        self,
        tx: "InstructionTranslatorBase",
        key: VariableTracker,
    ) -> VariableTracker:
        # tupleitem: https://github.com/python/cpython/blob/62a6e898e01/Objects/tupleobject.c#L421-L430
        # No negative index here: PySequence_GetItem adds the length first.
        index = key.as_python_constant()
        if not 0 <= index < len(self.items):
            raise_observed_exception(IndexError, tx, args=["tuple index out of range"])
        return self.items[index]

    def sq_repeat_impl(
        self,
        tx: "InstructionTranslatorBase",
        count: VariableTracker,
    ) -> VariableTracker:
        # tuplerepeat: an exact tuple returns itself for n == 1 or when empty.
        n = count.as_python_constant()
        if pytuple_checkexact(self) and (n == 1 or not self.items):
            return self
        try:
            new_items = self.items * n
        except (MemoryError, OverflowError) as e:
            raise_observed_exception(type(e), tx, args=list(e.args))
        return self._new_tuple(new_items)

    def tuple_index(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        check_positional(tx, "index", len(args), 1, 3)
        return _seq_index_or_raise(self, tx, args, kwargs, self._index_not_found_msg)

    def tuple_count(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        return VariableTracker.build(tx, operator.countOf).call_function(
            tx,
            [self, args[0]],
            kwargs,
        )

    # https://github.com/python/cpython/blob/v3.13.0/Objects/tupleobject.c#L839-L844
    tp_methods = {
        "index": Method(tuple_index),
        "count": Method(tuple_count),
    }

    def tp_richcompare_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        op: str,
    ) -> VariableTracker:
        return _seq_richcompare(self, tx, other, op, tuple)

    def python_type(self) -> type[tuple]:  # type: ignore[type-arg]
        return tuple

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(length={len(self.items)})"

    def debug_repr(self) -> str:
        if len(self.items) == 1:
            return self.debug_repr_helper("(", ",)")
        return self.debug_repr_helper("(", ")")

    def tp_repr_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        # https://github.com/python/cpython/blob/v3.13.3/Objects/tupleobject.c#L226-L282
        with repr_guard(self) as recursive:
            if recursive:
                return VariableTracker.build(tx, "(...)")
            items = ", ".join(tracked_repr(tx, item) for item in self.items)
        if len(self.items) == 1:
            items += ","
        return VariableTracker.build(tx, f"({items})")

    def tp_iter_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/v3.13.3/Objects/tupleobject.c#L1101-L1117
        # noqa: RVT001
        return TupleIteratorVariable(self.items, mutation_type=ValueMutationNew())

    def tp_new_impl(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        # tuple.__new__(cls, iterable=()); `self` is the TupleBuiltinVariable
        # __new__ was found on, `args[0]` is the actual (possibly subclassed)
        # cls.
        if not 1 <= len(args) <= 2:
            return VariableTracker.tp_new_impl(self, tx, args, kwargs)
        # tuple_new rejects keywords only when tuple's own tp_init would run.
        cls = args[0].as_python_constant()
        if cls is tuple or cls.__init__ is tuple.__init__:
            no_keywords(tx, "tuple", kwargs)
        if cls is tuple:
            init_args = unpack_iterable(tx, args[1]) if len(args) == 2 else []
            return TupleVariable(init_args, mutation_type=ValueMutationNew())
        return tx.output.side_effects.track_new_user_defined_object(
            self, args[0], args[1:], tx=tx
        )

    def can_reconstruct(
        self, codegen: "PyCodegen", *, visiting: set[int]
    ) -> ReconstructionStatus:
        if type(self) is not TupleVariable:
            return super().can_reconstruct(codegen, visiting=visiting)
        return codegen.can_reconstruct_values(self.items, visiting=visiting)

    def reconstruct(self, codegen: "PyCodegen") -> None:
        codegen.foreach(self.items)
        codegen.append_output(create_build_tuple(len(self.items)))

    def reconstruct_pycode(self, codegen):
        if len(self.items) == 0:
            return "()"
        else:
            return f"({', '.join([item.reconstruct_pycode(codegen) for item in self.items])},)"

    def sq_concat_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
    ):
        # ref: https://github.com/python/cpython/blob/v3.13.0/Objects/tupleobject.c#L441-L486 (tuple_concat)
        if len(self.items) == 0 and pytuple_checkexact(other):
            return other

        if not pytuple_check(other):
            raise_type_error(
                tx,
                f"can only concatenate tuple (not '{other.python_type_name()}') to tuple",
            )

        right = unpack_iterable(tx, other)
        if not right and pytuple_checkexact(self):
            return self

        return TupleVariable(self.items + right, mutation_type=ValueMutationNew())

    def tp_hash_impl(self, tx: "InstructionTranslatorBase") -> tuple[int, bool]:
        # CPython tuplehash: https://github.com/python/cpython/blob/e76aa128fe/Objects/tupleobject.c#L321
        # Collect per-item hashes and feed them through tuplehash.  We wrap
        # each hash in RawHash to bypass int.__hash__'s modular reduction,
        # so tuplehash sees the original hash values — matching CPython exactly.
        from .hashable import RawHash
        from .object_protocol import generic_hash_impl

        is_fake = False
        raw_hashes = []
        for item in self.items:
            h, fake = generic_hash_impl(tx, item)
            is_fake = is_fake or fake
            raw_hashes.append(RawHash(h))
        return hash(tuple(raw_hashes)), is_fake


class SizeVariable(TupleVariable):  # noqa: RVT001
    """torch.Size(...)"""

    _cpython_type = torch.Size

    _nonvar_fields = {
        "proxy",
        *TupleVariable._nonvar_fields,
    }

    def tp_hash_impl(self, tx: "InstructionTranslatorBase") -> tuple[int, bool]:
        # torch.Size items may be TensorVariables wrapping scalar tensors with
        # known constant values. Extract the actual int values so the hash
        # matches eager torch.Size hashing.
        from .tensor import TensorVariable

        int_items: list[int] = []
        for item in self.items:
            if item.is_python_constant():
                int_items.append(item.as_python_constant())
                continue
            if isinstance(item, TensorVariable):
                proxy = getattr(item, "proxy", None)
                node = getattr(proxy, "node", None)
                meta = getattr(node, "meta", None) if node is not None else None
                example_value = (
                    meta.get("example_value") if isinstance(meta, dict) else None
                )
                constant = maybe_get_fake_constant(example_value)
                if isinstance(constant, torch.Tensor) and constant.numel() == 1:
                    int_items.append(int(constant.item()))
                    continue
            # Can't extract a concrete int — fall back to TupleVariable
            return super().tp_hash_impl(tx)
        return hash(torch.Size(int_items)), False

    def __init__(
        self,
        items: list[VariableTracker],
        proxy: torch.fx.Proxy | None = None,
        **kwargs: Any,
    ) -> None:
        self.proxy = proxy
        super().__init__(items, **kwargs)

    def debug_repr(self) -> str:
        return self.debug_repr_helper("torch.Size([", "])")

    def tp_repr_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        items = ", ".join(tracked_repr(tx, item) for item in self.items)
        return VariableTracker.build(tx, f"torch.Size([{items}])")

    def python_type(self) -> type:
        return torch.Size

    def as_proxy(self) -> Any:
        if self.proxy is not None:
            return self.proxy

        # torch.Size needs special handling.  Normally, we pun a list-like
        # container to directly contain Proxy/Node objects from FX, and FX
        # knows to look inside containers (via map_aggregate).  But torch.Size
        # is weird; although it subclasses from tuple, it doesn't allow
        # members which aren't int-like (rejecting Proxy and Node).  This
        # means we can't use the normal representation trick
        # torch.Size([proxy0, proxy1]).  I looked into seeing if I could
        # relax torch.Size in PyTorch proper, but if torch.Size constructor
        # sees a type that it doesn't recognize, it will try to call
        # __index__() on it, so there is no BC way to actually change this
        # behavior (though it occurs to me that I could have just added a
        # YOLO no checking alternate constructor.)
        #
        # To work around this problem, I represent a torch.Size proxy as
        # a straight up proxy, that would have been constructed by taking
        # the constituent proxies as arguments.  This trick can be generally
        # used for any construct that we need a proxy for but we can't
        # directly represent as an aggregate; I don't see very many examples
        # of this in torchdynamo though!

        # Look for a proxy.  If there are none, do the legacy behavior
        tracer = None
        proxies = self._as_proxy()
        for proxy in proxies:
            if isinstance(proxy, torch.fx.Proxy):
                tracer = proxy.tracer
                break

        if tracer is None:
            return torch.Size(proxies)

        proxy = tracer.create_proxy("call_function", torch.Size, (proxies,), {})
        set_example_value(
            proxy.node,
            torch.Size(
                [
                    p.node.meta["example_value"] if not isinstance(p, int) else p
                    for p in proxies
                ]
            ),
        )
        return proxy

    def can_reconstruct(
        self, codegen: "PyCodegen", *, visiting: set[int]
    ) -> ReconstructionStatus:
        if type(self) is not SizeVariable:
            return ReconstructionStatus.UNKNOWN
        return codegen.can_reconstruct_values(self.items, visiting=visiting)

    def reconstruct(self, codegen: "PyCodegen") -> None:
        codegen.add_push_null(lambda: codegen.load_import_from("torch", "Size"))
        codegen.foreach(self.items)
        build_torch_size = [
            create_build_tuple(len(self.items)),
        ] + create_call_function(1, False)
        codegen.extend_output(build_torch_size)

    def unpack_var_sequence(
        self, tx: "InstructionTranslatorBase"
    ) -> list[VariableTracker]:
        return list(self.items)

    def numel(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        from .builder import SourcelessBuilder
        from .tensor import SymNodeVariable

        const_result = 1
        # pyrefly: ignore [implicit-any]
        sym_sizes = []

        for v in self.items:
            if v.is_python_constant():
                const_result *= v.as_python_constant()
            else:
                if not isinstance(v, SymNodeVariable):
                    raise AssertionError(
                        f"expected SymNodeVariable, got {type(v).__name__}"
                    )
                # Delay proxy calls  until we know it will be necessary
                sym_sizes.append(v)

        result = VariableTracker.build(tx, const_result)
        if sym_sizes and const_result == 1:
            # Skip multiplying by 1
            result, *sym_sizes = sym_sizes

        if not sym_sizes or const_result == 0:
            return result

        mul = SourcelessBuilder.create(tx, operator.mul)
        for v in sym_sizes:
            result = mul.call_function(tx, [result, v], {})
        return result

    tp_methods = {
        "numel": Method(numel),
    }

    def mp_subscript_impl(
        self,
        tx: "InstructionTranslatorBase",
        key: VariableTracker,
    ) -> VariableTracker:
        # tuple_subscript: https://github.com/python/cpython/blob/62a6e898e01/Objects/tupleobject.c#L877-L930
        try:
            key_type = key.python_type()
        except NotImplementedError:
            key_type = None
        if key_type not in (int, bool, slice):
            if key_type is not None and not type_implements_nb_index(key_type):
                raise_observed_exception(
                    TypeError,
                    tx,
                    args=[
                        f"tuple indices must be integers or slices, not {key.python_type_name()}"
                    ],
                )
            key = pynumber_as_ssize_t(tx, key, IndexError)
        return self.get_item_dyn(tx, key)

    def get_item_dyn(
        self, tx: "InstructionTranslatorBase", arg: VariableTracker
    ) -> VariableTracker:
        from .tensor import SymNodeVariable, TensorVariable

        if isinstance(arg, SymNodeVariable):
            index = arg.sym_num
        elif isinstance(arg, TensorVariable):
            value = get_fake_value(arg.as_proxy().node, tx)
            constant = maybe_get_fake_constant(value)
            if constant is None or constant.numel() != 1:
                unimplemented(
                    gb_type="Indexing torch.Size with non-scalar tensor",
                    context=f"get_item_dyn {self} {arg}",
                    explanation=(
                        "Attempted to index torch.Size with a tensor that is not a scalar constant."
                    ),
                    hints=[*graph_break_hints.USER_ERROR],
                )
            index = constant.item()
        else:
            index = arg.as_python_constant()

        if isinstance(index, slice):
            return SizeVariable(self.items[index])
        else:
            if not isinstance(index, (int, torch.SymInt)):
                raise AssertionError(
                    f"index must be int or SymInt, got {type(index).__name__}"
                )
            try:
                return self.items[index]
            except IndexError:
                msg = "tuple index out of range"
                raise_observed_exception(IndexError, tx, args=[msg])

    def sq_concat_impl(
        self, tx: "InstructionTranslatorBase", other: VariableTracker
    ) -> VariableTracker:
        """
        Implements torch.Size concatenation via sq_concat protocol.
        torch.Size accepts concatenation with any tuple-like object.
        Ref: torch/csrc/Size.cpp::THPSize_concat
        """
        if not pytuple_check(other):
            raise_type_error(
                tx,
                f"can only concatenate tuple (not '{other.python_type_name()}') to torch.Size",
            )
        # Size nb_add uses sq_concat. We do the opposite here because of the reverse keyword
        return self.nb_add_impl(tx, other)

    def nb_add_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        reverse: bool = False,
    ) -> VariableTracker:
        # NOTE: The python interpreter tries, in order:
        #    1. right.nb_add(left, right)  (only if right is a subclass of left)
        #    2. left.nb_add(left, right)
        #    3. right.nb_add(left, right)
        #    4. left.sq_concat(right)
        #  Hence, to support tuple + size -> size, we need to implement nb_add
        if not pytuple_check(other):
            return ConstantVariable.create(NotImplemented)
        self_, other_ = (other, self) if reverse else (self, other)
        a, b = unpack_iterable(tx, self_), unpack_iterable(tx, other_)
        return SizeVariable(list(a) + list(b), mutation_type=ValueMutationNew())


class TupleIteratorVariable(BaseListIteratorVariable):
    # PyTupleIter_Type: https://github.com/python/cpython/blob/v3.13.0/Objects/tupleobject.c#L1067
    _cpython_type = type(iter(()))

    def python_type(self) -> type:
        return type(iter(()))

    def as_python_constant(self) -> Any:
        if self.index > 0:
            raise NotImplementedError
        return iter(tuple(x.as_python_constant() for x in self.items))
