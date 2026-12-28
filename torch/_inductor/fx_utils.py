# mypy: allow-untyped-defs
import contextlib
import contextvars
import heapq
import inspect
import operator
import re
import warnings
from collections import defaultdict
from collections.abc import (
    Callable,
    Collection,
    Container,
    Generator,
    Iterable,
    Mapping,
    MutableMapping,
)
from dataclasses import dataclass
from functools import partial
from itertools import chain
from typing import Any, cast

import sympy

import torch
import torch.fx
from torch._dispatch.python import enable_python_dispatcher
from torch._higher_order_ops.user_kernel_hop import is_user_kernel_mutation_hop
from torch._inductor.fx_passes.control_dependencies import control_deps
from torch._library.utils import zip_schema
from torch._subclasses.fake_tensor import (
    disable_fake_tensor_cache,
    FakeTensorMode,
    is_python_fake_tensor_mode,
)
from torch.fx.experimental.proxy_tensor import (
    _coor_device_index_is_current,
    _coor_enabled,
)
from torch.fx.experimental.symbolic_shapes import (
    compute_unbacked_bindings,
    rebind_unbacked,
    statically_known_true,
    sym_eq,
)
from torch.utils import _pytree as pytree
from torch.utils._ordered_set import OrderedSet
from torch.utils._pytree import tree_map
from torch.utils._typing_utils import not_none
from torch.utils.flop_counter import flop_registry

from .virtualized import V


# Check the pattern: (nn.module, F.function/torch.Tensor.method) matched.
# Works for length 2 patterns with 1 module and 1 function/method.
def matches_module_function_pattern(
    pattern: tuple[type[torch.nn.modules.Module], Callable[..., Any]],
    node: torch.fx.Node,
    modules: dict[str, torch.nn.modules.Module],
) -> bool:
    if len(node.args) == 0:
        return False
    if not isinstance(node.args[0], torch.fx.Node) or not isinstance(
        node, torch.fx.Node
    ):
        return False
    # the first node is call_module
    if node.args[0].op != "call_module":
        return False
    if not isinstance(node.args[0].target, str):
        return False
    if node.args[0].target not in modules:
        return False
    if type(modules[node.args[0].target]) is not pattern[0]:
        return False
    # the second node is call_function or call_method
    if node.op != "call_function" and node.op != "call_method":
        return False
    if node.target != pattern[1]:
        return False
    # make sure node.args[0] output is only used by current node.
    if len(node.args[0].users) > 1:
        return False
    return True


def _is_fake_tensor_same(
    new: object,
    old: object,
    existing_storages: Mapping[int, int],
    *,
    check_strides: bool = True,
    check_storage: bool = True,
    node: torch.fx.Node | None = None,
    recursive_ids: OrderedSet[tuple[int, int]] | None = None,
) -> bool:
    """Validate that two FakeTensors (or iterables thereof) are the same, including
    storage locations if enabled.

    check_strides: disabling this flag will remove checks for striding.
    check_storage: disabling this flag will remove checks for storage offset and
    location.  This is useful for subgraph argument and output updating, where storage
    location can change without invalidating the subgraph.
    recursive_ids: This is only for use when recursing through collections, and must not
    be supplied by users of this function."""

    def is_intlist_same(new, old):
        # sym_eq builds a symbolic conjunction and statically_known_true then
        # evaluates it, which is a lot of work for the common case where the
        # two sizes/strides are the very same objects. Identity, or equality
        # between concrete ints, already implies equality.
        if len(new) == len(old) and all(
            a is b or (type(a) is int and type(b) is int and a == b)
            for a, b in zip(new, old)
        ):
            return True
        return statically_known_true(sym_eq(new, old))

    if type(new) is not type(old):
        return False

    if not isinstance(new, torch.Tensor):
        if new is None:
            return old is None

        if isinstance(new, Collection):
            old_collection = cast(Collection[object], old)
            if recursive_ids is None:
                recursive_ids = OrderedSet()

            id_pair = (id(new), id(old))
            visited = id_pair in recursive_ids
            recursive_ids.add(id_pair)

            # If we've visited this exact check before while recursing, all elements in
            # this collection have already been validated (or will be validated in the
            # future) by a call at a different layer of recursion.
            return visited or (
                len(new) == len(old_collection)
                and all(
                    _is_fake_tensor_same(
                        new_i,
                        old_i,
                        existing_storages,
                        check_strides=check_strides,
                        check_storage=check_storage,
                        node=node,
                        recursive_ids=recursive_ids,
                    )
                    for new_i, old_i in zip(new, old_collection)
                )
            )

        if isinstance(new, torch.types.py_sym_types):
            old_sym = cast(torch.types.PySymType, old)
            return (
                not_none(new.node.shape_env)._maybe_evaluate_static(
                    sympy.Eq(new.node.expr, old_sym.node.expr)
                )
                == sympy.true
            )

        # If this is not a Collection, a sym-type, or a Tensor, then check for Python
        # equality.  This should be fairly conservative, since an object with no
        # implemented __eq__ method will compare IDs.
        return new == old

    old_tensor = cast(torch.Tensor, old)

    if (
        new.layout != old_tensor.layout
        or new.dtype != old_tensor.dtype
        or not is_intlist_same(new.shape, old_tensor.shape)
    ):
        return False

    if new.device != old_tensor.device:
        return False

    if (
        check_strides
        and new.layout == torch.strided
        and not is_intlist_same(new.stride(), old_tensor.stride())
    ):
        return False

    if not check_storage:
        return True

    if not torch._C._has_storage(new) or not torch._C._has_storage(old_tensor):
        return False

    if statically_known_true(
        new.storage_offset() == old_tensor.storage_offset()
    ) and get_storage(new) == get_storage(old_tensor):
        return True

    def any_user_may_alias(node):
        # imported here because reinplace imports this module at load time
        from .fx_passes.reinplace import _generalized_scatter

        if not isinstance(node.meta["val"], torch.Tensor):
            # analysis too complicated on lists, can support in the future
            return True

        for user in node.users:
            if not (
                isinstance(user.target, torch._ops.OperatorBase)
                or user.target is _generalized_scatter
            ):
                return True

            if isinstance(user.target, torch._ops.HigherOrderOperator):
                # HOPs that survive until inductor are all non-aliasing HOPs.  We will
                # likely never support HOPs that are aliasing.
                continue

            if isinstance(user.target, torch._ops.OpOverload) and all(
                output.alias_info is None for output in user.target._schema.returns
            ):
                continue

            # Potentially aliasing operators such as reshape can return fresh storage.
            is_valid, args, kwargs = get_fake_args_kwargs(user)
            if not is_valid:
                return True

            with (
                V.fake_mode,
                enable_python_dispatcher(),
                contextlib.ExitStack() as stack,
            ):
                # Ignore unbacked symbols (if they exist): we're making this FakeTensor
                # and then throwing it away.
                if (shape_env := V.fake_mode.shape_env) is not None:
                    stack.enter_context(shape_env.ignore_fresh_unbacked_symbols())
                new_fake_tensor = user.target(*args, **kwargs)

            if not isinstance(new_fake_tensor, torch.Tensor):
                # analysis too complicated on lists, can support in the future
                return True

            if get_storage(new_fake_tensor) == get_storage(node.meta["val"]):
                return True

        return False

    # This is the case where it returns a completely fresh storage that's used nowhere
    # else.  If the FakeTensor's storage is fresh and none of the node's users can alias
    # it, then we don't need to update this node.
    if (
        node is not None
        and existing_storages[get_storage(old_tensor)] == 1
        and get_storage(new) not in existing_storages
        and not any_user_may_alias(node)
    ):
        return True

    return False


def _extract_subgraphs_and_args(
    node: torch.fx.Node,
    valid_subgraphs: Container[torch.fx.GraphModule],
    *args: Any,
    **kwargs: Any,
) -> Generator[tuple[torch.fx.GraphModule, tuple[Any, ...] | None]]:
    """HOPs that invoke subgraphs take a number of different forms.  This function
    regularizes them, yielding subgraphs from the args and kwargs coupled with
    appropriate args to update those subgraphs.

    If the second yielded value is None, this function was unable to determine what args
    to pass to the subgraph."""

    def get_subgraph_args(
        subgraph: torch.fx.GraphModule,
    ) -> tuple[torch.Tensor, ...]:
        return tuple(
            get_fake(n, subgraph) for n in subgraph.graph.find_nodes(op="placeholder")
        )

    def is_integer(d: torch.dtype) -> bool:
        return not d.is_floating_point and not d.is_complex

    if node.target is torch.ops.higher_order.associative_scan:
        # Associative scan operates on slices of xs (see: scan), but multiple slices.
        # Use the same slice twice to account for cases where only a single slice is
        # input. first_slice_copy tolerates a zero-length scan dim.
        from torch._higher_order_ops.utils import first_slice_copy

        sliced = [first_slice_copy(a) for a in args[1]]
        yield args[0], (*sliced, *sliced, *args[2])
    elif node.target is torch.ops.higher_order.cond:
        subgraph_args = tuple(args[3])
        yield args[1], subgraph_args
        yield args[2], subgraph_args
    elif node.target is torch.ops.higher_order.flex_attention:
        # flex_attention currently yields two subgraphs.  The first (the score
        # calculation) has a signature starting with a scalar argument of the same dtype
        # as the query (args[0]), followed by four scalar integer arguments and optional
        # additional tensors.  The second (the mask calculation) looks similar, with
        # four scalar integer arguments and optional additional (different) tensors.  We
        # assume this format here (adding some defensive assertions), which means that
        # the only inputs we may need to update are the optional additional tensors. See
        # torch._higher_order_ops.flex_attention._math_attention_inner for more details.

        score_subgraph: torch.fx.GraphModule = args[3]
        score_subgraph_args = get_subgraph_args(score_subgraph)
        mask_subgraph = args[4][-1]
        mask_subgraph_args = get_subgraph_args(mask_subgraph)

        integer_arg_dtypes = OrderedSet[torch.dtype](
            a.dtype for a in chain(score_subgraph_args[1:5], mask_subgraph_args[:4])
        )
        if not (
            score_subgraph_args[0].dtype == args[0].dtype
            and len(integer_arg_dtypes) == 1
            and is_integer(integer_arg_dtypes.pop())
            and all(
                len(a.size()) == 0
                for a in chain(score_subgraph_args[:5], mask_subgraph_args[:4])
            )
        ):
            raise AssertionError("flex_attention subgraph arg format has changed!")

        yield score_subgraph, (*score_subgraph_args[:5], *args[7])
        yield args[4][-1], (*mask_subgraph_args[:4], *args[8])
    elif node.target is torch.ops.higher_order.flex_attention_backward:
        fw_subgraph = args[7]
        fw_subgraph_args = get_subgraph_args(fw_subgraph)
        joint_subgraph = args[8]
        joint_subgraph_args = get_subgraph_args(joint_subgraph)
        mask_subgraph = args[9][-1]
        mask_subgraph_args = get_subgraph_args(mask_subgraph)

        integer_arg_dtypes = OrderedSet[torch.dtype](
            a.dtype
            for a in chain(
                fw_subgraph_args[1:5],
                joint_subgraph_args[1:5],
                mask_subgraph_args[:4],
            )
        )
        if not (
            fw_subgraph_args[0].dtype == args[0].dtype
            and joint_subgraph_args[0].dtype == args[0].dtype
            and len(integer_arg_dtypes) == 1
            and is_integer(integer_arg_dtypes.pop())
            and all(
                len(a.size()) == 0
                for a in chain(
                    fw_subgraph_args[:5],
                    joint_subgraph_args[:6],
                    mask_subgraph_args[:4],
                )
            )
        ):
            raise AssertionError(
                "flex_attention_backward subgraph arg format has changed!"
            )

        if fw_subgraph in valid_subgraphs:
            yield fw_subgraph, (*fw_subgraph_args[:5], *args[12])
        if joint_subgraph in valid_subgraphs:
            yield joint_subgraph, (*joint_subgraph_args[:6], *args[12])
        if mask_subgraph in valid_subgraphs:
            yield mask_subgraph, (*mask_subgraph_args[:4], *args[13])
    elif node.target in (
        torch.ops.higher_order.foreach_map,
        torch.ops.higher_order.invoke_quant_packed,
        torch.ops.higher_order.invoke_quant,
    ):
        yield args[0], tuple(args[1:])
    elif node.target is torch.ops.higher_order.invoke_subgraph:
        yield args[0], tuple(args[2:])
    elif node.target is torch.ops.higher_order.map_impl:
        # Map is applied over slices from the first dimension of each value in args[1].
        yield args[0], (*(a[0] for a in args[1]), *args[2])
    elif node.target is torch.ops.higher_order.scan:
        # Scans accept a dim keyword, but the dimensions will be reordered so that at
        # this point we always scan over dim 0.
        # first_slice_copy tolerates a zero-length scan dim.
        from torch._higher_order_ops.utils import first_slice_copy

        yield args[0], (*args[1], *(first_slice_copy(a) for a in args[2]), *args[3])
    elif node.target in (
        torch.ops.higher_order.while_loop,
        torch.ops.higher_order.while_loop_stack_output,
    ):
        subgraph_args = (*args[2], *args[3])
        yield args[0], subgraph_args
        yield args[1], subgraph_args
    elif node.target is torch.ops.higher_order.switch:
        # args: (index, [branch_gm_0, ...], operands)
        subgraph_args = tuple(args[2])
        for branch_gm in args[1]:
            yield branch_gm, subgraph_args
    elif node.target is control_deps:
        if kwargs:
            raise AssertionError(
                "Subgraph arguments can be renamed, so we cannot consistently "
                "handle kwargs at this point in the stack."
            )
        control_deps_subgraph = args[1]
        control_deps_args = tuple(args[2:])
        if control_deps_subgraph in valid_subgraphs:
            yield control_deps_subgraph, control_deps_args
        if isinstance(
            control_deps_subgraph, torch.fx.GraphModule
        ) and pytree.tree_any_only(
            torch.fx.GraphModule,
            lambda subgraph: subgraph in valid_subgraphs,
            control_deps_args,
        ):
            placeholder_to_arg = dict(
                zip(
                    control_deps_subgraph.graph.find_nodes(op="placeholder"),
                    control_deps_args,
                    strict=True,
                )
            )
            wrapped_nodes = [
                n for n in control_deps_subgraph.graph.nodes if n.op == "call_function"
            ]
            if len(wrapped_nodes) != 1:
                raise AssertionError(
                    f"expected exactly 1 wrapped call_function node, got {len(wrapped_nodes)}"
                )
            wrapped_node = wrapped_nodes[0]

            def replace_placeholder(item: object) -> object:
                if isinstance(item, torch.fx.Node):
                    return placeholder_to_arg.get(item, item)
                return item

            wrapped_args, wrapped_kwargs = pytree.tree_map(
                replace_placeholder,
                (wrapped_node.args, wrapped_node.kwargs),
            )
            yield from _extract_subgraphs_and_args(
                wrapped_node, valid_subgraphs, *wrapped_args, **wrapped_kwargs
            )
    elif node.target is torch.ops.higher_order.flex_gemm:
        yield args[1], tuple(args[2])
    else:
        warnings.warn(
            f"Please add support for subgraph args to function {node.target}!"
        )

        # By default, just return the detected list of subgraphs so that we can run
        # updates on all of them.
        flat_args_kwargs, _ = pytree.tree_flatten((args, kwargs))
        yield from (
            (s, None)
            for s in flat_args_kwargs
            if isinstance(s, torch.fx.GraphModule) and s in valid_subgraphs
        )


@dataclass(frozen=True)
class _FxNodeHash:
    node: torch.fx.Node
    target: torch.fx.node.Target
    arg_hashes: tuple[int, ...]
    kwarg_hashes: tuple[int, ...]


def _is_unsupported_inductor_lowering(target: object) -> bool:
    """Whether target is a lowering with no FakeTensor metadata provider."""
    return (
        hasattr(target, "_inductor_lowering_function")
        and getattr(target, "_inductor_lowering_output_metadata_fn", None) is None
        and getattr(target, "_inductor_lowering_output_metadata_is_input", None) is None
    )


class FakeTensorUpdater:
    """
    The main idea here is that it's difficult to maintain accurate fake
    tensors (our primary form of metadata) for each node in our graph as we
    transform it.

    The most reliable way to obtain this information is by rerunning
    faketensor propagation. However, in general, faketensor propagation is
    fairly expensive. So, instead we'd like to only rerun faketensor
    propagation on nodes that have changed.

    In order to detect which nodes have changed, we first hash its node,
    target, and argument lists (which are immutable in FX).

    Then, whenever we call incremental_update, we check which FX nodes have a
    new hash, and recompute the faketensor metadata for that node. Then, we
    continue to recursively compute the faketensors for all users until the
    fake tensors stop changing.

    Callers that already have a complete list of directly edited executable nodes
    may use incremental_update_from_nodes to skip graph-wide change discovery.
    That method advances the snapshot for roots and reevaluated users.

    The outer graph's input and output signatures remain fixed. Reached subgraphs
    support stride, storage-offset, and storage-alias updates; other argument metadata
    must remain compatible. Shared invocations must agree on per-argument metadata
    other than storage identity, offsets, and view bits. Child metadata describes
    one representative invocation; outer results use each invocation's actual inputs.
    """

    def __init__(self, gm: torch.fx.GraphModule) -> None:
        self.processed_hashes: dict[torch.fx.Node, _FxNodeHash] = {}
        self.tracked_node_ids: OrderedSet[int] = OrderedSet()
        self.gm = gm

        # Import here to avoid circular import issues.
        from torch._inductor.compile_fx import _get_subgraph_names

        self.subgraph_updaters: dict[torch.fx.GraphModule, FakeTensorUpdater] = {
            (subgraph := getattr(self.gm, subgraph_name)): FakeTensorUpdater(subgraph)
            for subgraph_name in _get_subgraph_names(self.gm)
        }
        self._subgraph_names: dict[torch.fx.GraphModule, OrderedSet[str]] = {}

        for node in self.gm.graph.nodes:
            self.processed_hashes[node] = self.hash_node(node)
            self.tracked_node_ids.add(id(node))
            subgraph = self._call_module_subgraph(node)
            if subgraph is not None and subgraph not in self.subgraph_updaters:
                self.subgraph_updaters[subgraph] = FakeTensorUpdater(subgraph)
            if node.op in ("get_attr", "call_module"):
                self._record_subgraph_names((node,))

    def _call_module_subgraph(self, node: torch.fx.Node) -> torch.fx.GraphModule | None:
        if node.op != "call_module" or not isinstance(node.target, str):
            return None
        module = self.gm.get_submodule(node.target)
        return module if isinstance(module, torch.fx.GraphModule) else None

    def _is_executable_node(self, node: torch.fx.Node) -> bool:
        return callable(node.target) or (
            self._call_module_subgraph(node) in self.subgraph_updaters
        )

    def _node_subgraphs(
        self, node: torch.fx.Node, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> Iterable[tuple[torch.fx.GraphModule, tuple[Any, ...] | None]]:
        self._record_subgraph_names(chain((node,), node.all_input_nodes))
        if (subgraph := self._call_module_subgraph(node)) is not None:
            arguments = inspect.signature(subgraph.forward).bind(*args, **kwargs)
            arguments.apply_defaults()
            yield (
                subgraph,
                tuple(subgraph.graph.process_inputs(*arguments.arguments.values())),
            )
        else:
            yield from _extract_subgraphs_and_args(
                node, self.subgraph_updaters, *args, **kwargs
            )

    def _record_subgraph_names(self, nodes: Iterable[torch.fx.Node]) -> None:
        for node in nodes:
            if not isinstance(node.target, str):
                continue
            if node.op == "call_module":
                value = self._call_module_subgraph(node)
            elif node.op == "get_attr":
                value = getattr(self.gm, node.target, None)
            else:
                continue
            if (
                isinstance(value, torch.fx.GraphModule)
                and value in self.subgraph_updaters
            ):
                self._subgraph_names.setdefault(value, OrderedSet()).add(node.target)

    def hash_node(self, node: torch.fx.Node) -> _FxNodeHash:
        def get_hash_or_ids(n_iter: Iterable[Any]) -> tuple[int, ...]:
            """Replace unhashable items from the input with the ids of those items, and
            hash all other items.  This is kludgy, but allows us to attempt to account
            for unhashable classes like torch.fx.Node when hashing args and kwargs for
            other nodes."""

            def get_hash_or_id(o: object) -> int:
                try:
                    return hash(o)
                except Exception:
                    return id(o)

            return tuple(get_hash_or_id(n) for n in n_iter)

        return _FxNodeHash(
            node,
            node.target,
            get_hash_or_ids(node.args),
            get_hash_or_ids(chain.from_iterable(node.kwargs.items())),
        )

    def _node_invokes_subgraph(
        self, node: torch.fx.Node, /, *args: Any, **kwargs: Any
    ) -> bool:
        if node.op == "call_module":
            return self._call_module_subgraph(node) in self.subgraph_updaters
        return (
            bool(self.subgraph_updaters)
            and node.op == "call_function"
            and node.target
            not in (
                # Functionalization can carry a subgraph argument without invoking it.
                torch.ops.higher_order.auto_functionalized,
                torch.ops.higher_order.auto_functionalized_v2,
            )
            and pytree.tree_any_only(
                torch.fx.GraphModule,
                lambda subgraph: subgraph in self.subgraph_updaters,
                (args, kwargs),
            )
        )

    @staticmethod
    def _storage_ids(value: Any) -> list[int] | None:
        """Return tensor storage IDs, or None when storage aliasing is unsupported.

        Non-strided tensors and tensors without storage, such as sparse tensors, do
        not have comparable raw storage IDs.
        """
        tensors = [x for x in pytree.tree_leaves(value) if isinstance(x, torch.Tensor)]
        if any(
            tensor.layout != torch.strided or not torch._C._has_storage(tensor)
            for tensor in tensors
        ):
            return None
        return [get_storage(tensor) for tensor in tensors]

    @staticmethod
    def _alias_groups(storages: list[int]) -> tuple[int, ...]:
        groups: dict[int, int] = {}
        return tuple(groups.setdefault(storage, len(groups)) for storage in storages)

    @classmethod
    def storage_alias_groups(cls, value: Any) -> tuple[int, ...] | None:
        """Canonical output-output storage alias groups, or None if unsupported."""
        storages = cls._storage_ids(value)
        return None if storages is None else cls._alias_groups(storages)

    @classmethod
    def same_storage_aliasing(
        cls,
        new: Any,
        old: Any,
        new_arguments: Any,
        old_arguments: Any,
    ) -> bool:
        new_storages = cls._storage_ids(new)
        old_storages = cls._storage_ids(old)
        new_argument_storages = cls._storage_ids(new_arguments)
        old_argument_storages = cls._storage_ids(old_arguments)
        if (
            new_storages is None
            or old_storages is None
            or new_argument_storages is None
            or old_argument_storages is None
            or len(new_storages) != len(old_storages)
        ):
            # Conservatively propagate through layouts whose storage aliasing cannot
            # be represented by raw storage IDs.
            return False
        new_argument_storage_set = OrderedSet(new_argument_storages)
        old_argument_storage_set = OrderedSet(old_argument_storages)

        if any(
            old_storage != new_storage
            and (
                old_storage in old_argument_storage_set
                or new_storage in new_argument_storage_set
            )
            for old_storage, new_storage in zip(old_storages, new_storages, strict=True)
        ):
            return False

        return cls._alias_groups(new_storages) == cls._alias_groups(old_storages)

    @staticmethod
    def _same_fake_tensor_metadata(
        new: Any,
        old: Any,
        *,
        node: torch.fx.Node,
        skip_storage_offset: bool = False,
    ) -> bool:
        if not _is_fake_tensor_same(new, old, {}, check_storage=False, node=node):
            return False

        new_tensors = [
            x for x in pytree.tree_leaves(new) if isinstance(x, torch.Tensor)
        ]
        old_tensors = [
            x for x in pytree.tree_leaves(old) if isinstance(x, torch.Tensor)
        ]
        return all(
            same_tensor_meta(
                new_tensor,
                old_tensor,
                skip_storage_offset=skip_storage_offset,
            )
            for new_tensor, old_tensor in zip(new_tensors, old_tensors, strict=True)
        )

    def _run_fake_node(
        self, node: torch.fx.Node, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> Any:
        with V.fake_mode, enable_python_dispatcher(), contextlib.ExitStack() as stack:
            if is_python_fake_tensor_mode(V.fake_mode) and self._node_invokes_subgraph(
                node, *args, **kwargs
            ):
                # HOP cache reconstruction does not preserve view/output aliases.
                stack.enter_context(disable_fake_tensor_cache(V.fake_mode))
            if node.target is torch.ops.higher_order.with_effects:
                # Post-reinplace wrappers can contain a mutable inner operator.
                # Bypass the alias check while retaining normal HOP dispatch.
                return torch._ops.HigherOrderOperator.__call__(
                    node.target, *args, **kwargs
                )
            target = (
                self._call_module_subgraph(node)
                if node.op == "call_module"
                else node.target
            )
            return cast(Callable[..., Any], target)(*args, **kwargs)

    @staticmethod
    def _update_fake_tensor_metadata(
        node: torch.fx.Node,
        new_fake_tensor: Any,
        *,
        storage_only_change: bool,
        schedule_user: Callable[[torch.fx.Node], None],
        existing_storages: MutableMapping[int, int] | None = None,
    ) -> None:
        rebind_unbacked(V.fake_mode.shape_env, node, new_fake_tensor)
        node.meta["val"] = new_fake_tensor

        if (shape_env := V.fake_mode.shape_env) and (
            symbol_to_path := compute_unbacked_bindings(shape_env, new_fake_tensor)
        ):
            node.meta["unbacked_bindings"] = symbol_to_path

        if existing_storages is not None and (storage := get_node_storage(node)):
            existing_storages[storage] += 1

        for user in node.users:
            if (
                storage_only_change
                and getattr(
                    user.target,
                    "_inductor_lowering_output_metadata_ignores_input_storage",
                    False,
                )
                and getattr(
                    user.target,
                    "_inductor_lowering_output_metadata_is_input",
                    None,
                )
                is None
            ):
                continue
            schedule_user(user)

    def acknowledge_metadata(self, nodes: Iterable[torch.fx.Node]) -> None:
        """Mark existing metadata as current in the structural snapshot.

        This does not validate or recompute metadata, or prevent later edits from
        invalidating it. Callers must ensure metadata matches the final structure
        of each live node in the owning graph.
        """
        for node in nodes:
            if node.graph is not self.gm.graph or node._erased:
                raise RuntimeError(
                    "metadata acknowledgment requires live nodes in the owning graph. "
                    f"Encountered node: {node.format_node()}"
                )
            self._record_subgraph_names(chain((node,), node.all_input_nodes))
            self.processed_hashes[node] = self.hash_node(node)
            self.tracked_node_ids.add(id(node))

    def _get_lowering_input_metadata(
        self, node: torch.fx.Node, input_name: int | str
    ) -> Any:
        raw_input = (
            node.args[input_name]
            if isinstance(input_name, int)
            else node.kwargs[input_name]
        )

        def has_missing_fake_metadata(input_node: torch.fx.Node) -> bool:
            return not (
                "val" in input_node.meta
                or "example_value" in input_node.meta
                or (
                    input_node.op == "get_attr"
                    and isinstance(input_node.target, str)
                    and hasattr(self.gm, input_node.target)
                )
            )

        if any(
            isinstance(leaf, torch.fx.Node) and has_missing_fake_metadata(leaf)
            for leaf in pytree.tree_leaves(raw_input)
        ):
            raise RuntimeError(
                "FakeTensorUpdater cannot update pass-through "
                "_inductor_lowering_function metadata because the input "
                f"metadata is unavailable. Encountered node: {node.format_node()}"
            )
        return tree_map(partial(get_fake, gm=self.gm), raw_input)

    def _get_lowering_metadata(self, node: torch.fx.Node) -> Any:
        """Compute lowering metadata without executing its IR target."""
        if metadata_fn := getattr(
            node.target, "_inductor_lowering_output_metadata_fn", None
        ):
            is_valid, args, kwargs = get_fake_args_kwargs(node, self.gm)
            if not is_valid:
                raise RuntimeError(
                    "FakeTensorUpdater cannot update "
                    "_inductor_lowering_function metadata because the "
                    "metadata provider inputs are unavailable. "
                    f"Encountered node: {node.format_node()}"
                )
            with V.fake_mode, enable_python_dispatcher():
                return metadata_fn(*args, **kwargs)
        if (
            metadata_input := getattr(
                node.target, "_inductor_lowering_output_metadata_is_input", None
            )
        ) is not None:
            return self._get_lowering_input_metadata(node, metadata_input)
        raise RuntimeError(
            "FakeTensorUpdater cannot recompute metadata for "
            "_inductor_lowering_function nodes without a metadata callback or "
            "declared pass-through input. "
            f"Encountered unsupported lowering: {node.format_node()}"
        )

    def _update_subgraph_arguments(
        self,
        node: torch.fx.Node,
        subgraph: torch.fx.GraphModule,
        arguments: tuple[Any, ...] | None,
        first_invocation: bool,
    ) -> int:
        """Bind representative arguments and invalidate their dependent metadata."""
        if arguments is None:
            return 0
        placeholders = tuple(subgraph.graph.find_nodes(op="placeholder"))
        previous = tuple(get_fake(p, subgraph) for p in placeholders)
        if not first_invocation:
            if any(
                not _is_fake_tensor_same(
                    a, old, {}, node=placeholder, check_storage=False
                )
                for a, old, placeholder in zip(
                    arguments, previous, placeholders, strict=True
                )
            ):
                raise AssertionError(
                    "subgraph args must have consistent values! "
                    f"Encountered invocation: {node.format_node()}"
                )
            return 0

        aliases = self.storage_alias_groups(arguments)
        if (
            node.target is not control_deps
            and aliases is not None
            and aliases == self.storage_alias_groups(previous)
            and all(
                self._same_fake_tensor_metadata(argument, old, node=placeholder)
                for placeholder, argument, old in zip(
                    placeholders, arguments, previous, strict=True
                )
            )
        ):
            return 0

        changed = 0
        updater = self.subgraph_updaters[subgraph]
        for placeholder, argument, old in zip(
            placeholders, arguments, previous, strict=True
        ):
            if not _is_fake_tensor_same(
                argument,
                old,
                {},
                node=placeholder,
                check_strides=False,
                check_storage=False,
            ):
                raise AssertionError(
                    "A subgraph argument other than striding has been "
                    "modified; FakeTensorUpdater cannot update this argument! "
                    f"Encountered invocation: {node.format_node()}"
                )
            storages = self._storage_ids(argument)
            if (
                self._same_fake_tensor_metadata(argument, old, node=placeholder)
                and storages is not None
                and storages == self._storage_ids(old)
            ):
                continue
            placeholder.meta["val"] = argument
            changed += 1
            for user in placeholder.users:
                if updater._is_executable_node(user):
                    updater.processed_hashes.pop(user, None)
        return changed

    def _refresh_invoked_subgraphs(
        self,
        node: torch.fx.Node,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        cache: dict[torch.fx.GraphModule, bool],
    ) -> tuple[int, bool, OrderedSet[torch.fx.GraphModule]]:
        """Refresh reached child graphs and report their output metadata changes."""
        updated = 0
        outputs_changed = False
        changed_subgraphs = OrderedSet[torch.fx.GraphModule]()
        for subgraph, subgraph_args in self._node_subgraphs(node, args, kwargs):
            first_invocation = subgraph not in cache
            changed_arguments = self._update_subgraph_arguments(
                node, subgraph, subgraph_args, first_invocation
            )
            if first_invocation:
                child_updater = self.subgraph_updaters[subgraph]
                output_node = subgraph.graph.output_node()
                output_rewired = child_updater.processed_hashes.get(
                    output_node
                ) != child_updater.hash_node(output_node)
                _, old_outputs, _ = get_fake_args_kwargs(output_node, subgraph)
                changed_nodes = child_updater.incremental_update()
                _, new_outputs, _ = get_fake_args_kwargs(
                    subgraph.graph.output_node(), subgraph
                )
                cache[subgraph] = output_rewired or not (
                    self._same_fake_tensor_metadata(new_outputs, old_outputs, node=node)
                    and _is_fake_tensor_same(new_outputs, old_outputs, {})
                )
                updated += changed_arguments + changed_nodes
                if changed_arguments or changed_nodes or output_rewired:
                    changed_subgraphs.add(subgraph)
            outputs_changed |= cache[subgraph]
        return updated, outputs_changed, changed_subgraphs

    def _subgraph_invocations(
        self, subgraph: torch.fx.GraphModule
    ) -> Iterable[torch.fx.Node]:
        """Find related invocations through FX's attribute-node index."""
        for name in self._subgraph_names.get(subgraph, ()):
            yield from self.gm.graph.find_nodes(op="call_module", target=name)
            for attribute in self.gm.graph.find_nodes(op="get_attr", target=name):
                yield from (
                    user for user in attribute.users if self._is_executable_node(user)
                )

    def incremental_update(self) -> int:
        """Update FakeTensors on self.graph. We will try to do the minimum amount of work.

        Returns the number of nodes updated, including recursive updates on subgraphs."""
        from torch.fx.experimental.proxy_tensor import (
            _original_aten_mutation_storages,
            _preserve_original_aten_mutation_storage,
        )

        native_mutation_storages = _original_aten_mutation_storages(self.gm.graph)
        existing_storages: defaultdict[int, int] = defaultdict(int)
        for node in self.gm.graph.nodes:
            if storage := get_node_storage(node):
                existing_storages[storage] += 1

        def should_process_node(node: torch.fx.Node) -> bool:
            return (
                self._is_executable_node(node)
                # Dirty Inductor lowerings are handled by the guard below. Clean
                # lowering nodes are skipped because their targets expect IR inputs.
                and not hasattr(node.target, "_inductor_lowering_function")
            )

        def update_node_fake_tensor(node: torch.fx.Node, new_fake_tensor: Any) -> bool:
            valid, args, kwargs = get_fake_args_kwargs(node, self.gm)
            retained_native_allocation = (
                valid
                and _preserve_original_aten_mutation_storage(
                    node,
                    node.meta.get("val"),
                    new_fake_tensor,
                    native_mutation_storages,
                    (args, kwargs),
                )
            )
            if (
                not retained_native_allocation
                and "val" in node.meta
                and self._same_fake_tensor_metadata(
                    new_fake_tensor, node.meta["val"], node=node
                )
                and _is_fake_tensor_same(
                    new_fake_tensor, node.meta["val"], existing_storages, node=node
                )
            ):
                return False

            storage_only_change = (
                "val" in node.meta
                and self._same_fake_tensor_metadata(
                    new_fake_tensor,
                    node.meta["val"],
                    node=node,
                    skip_storage_offset=True,
                )
            )
            self._update_fake_tensor_metadata(
                node,
                new_fake_tensor,
                storage_only_change=storage_only_change,
                schedule_user=lambda user: to_process.add(id(user)),
                existing_storages=existing_storages,
            )

            return True

        # Update self.processed_hashes every time.  This allows us to account for
        # situations where a node gets modified, updated, then reverted to its original
        # state.  Without doing this, we wouldn't update downstream nodes, because the
        # reverted node would already be in our cache.
        current_graph_hashes: dict[torch.fx.Node, _FxNodeHash] = {}

        nodes_updated: int = 0
        to_process = OrderedSet[int]()
        # Value records whether subgraph outputs have been updated.
        subgraph_updatings: dict[torch.fx.GraphModule, bool] = {}
        for node in self.gm.graph.nodes:
            current_graph_hashes[node] = node_hash = self.hash_node(node)

            # Lowering functions consume Inductor IR nodes, not FakeTensors, so
            # FakeTensorUpdater cannot safely recompute their metadata.
            if hasattr(node.target, "_inductor_lowering_function") and (
                self.processed_hashes.get(node) != node_hash or id(node) in to_process
            ):
                if _is_unsupported_inductor_lowering(node.target):
                    if id(node) in to_process:
                        raise RuntimeError(
                            "FakeTensorUpdater cannot recompute metadata for "
                            "_inductor_lowering_function nodes after their dependencies "
                            "change because those targets expect Inductor IR inputs rather "
                            "than FakeTensor inputs. "
                            f"Encountered node with changed dependency: {node.format_node()}"
                        )
                    if id(node) in self.tracked_node_ids:
                        raise RuntimeError(
                            "FakeTensorUpdater cannot recompute metadata for tracked "
                            "_inductor_lowering_function nodes after their inputs or "
                            "dependencies change because those targets expect "
                            "Inductor IR inputs rather than FakeTensor inputs. "
                            f"Encountered changed node: {node.format_node()}"
                        )
                    if "val" not in node.meta:
                        raise RuntimeError(
                            "FakeTensorUpdater requires newly inserted "
                            "_inductor_lowering_function nodes to already carry fake "
                            "metadata in node.meta['val']. "
                            f"Encountered new node without metadata: {node.format_node()}"
                        )
                    continue
                new_fake_tensor = self._get_lowering_metadata(node)
                if update_node_fake_tensor(node, new_fake_tensor):
                    nodes_updated += 1
                self.tracked_node_ids.add(id(node))
                continue

            is_valid, args, kwargs = get_fake_args_kwargs(node, self.gm)
            if not is_valid:
                continue

            # NB: Be very careful about skipping nodes (via continues) here
            # and ask for a careful review when changing this code. The
            # consequence for incorrect FakeTensor metadata is difficult-to-debug
            # silent incorrectness.
            if (
                # Always run updates on nodes that invoke subgraphs
                not (
                    invokes_subgraph := self._node_invokes_subgraph(
                        node, *args, **kwargs
                    )
                )
                and self.processed_hashes.get(node) == node_hash
                and id(node) not in to_process
            ):
                continue

            if not should_process_node(node):
                continue

            if invokes_subgraph:
                updated, output_updated, _ = self._refresh_invoked_subgraphs(
                    node, args, kwargs, subgraph_updatings
                )
                nodes_updated += updated
                if (
                    not output_updated
                    and "val" in node.meta
                    and self.processed_hashes.get(node) == node_hash
                    and id(node) not in to_process
                ):
                    continue

            new_fake_tensor = self._run_fake_node(node, args, kwargs)

            if update_node_fake_tensor(node, new_fake_tensor):
                nodes_updated += 1

        self.processed_hashes = current_graph_hashes
        self.tracked_node_ids = OrderedSet(id(node) for node in self.gm.graph.nodes)

        return nodes_updated

    def incremental_update_from_nodes(
        self, changed_nodes: Iterable[torch.fx.Node]
    ) -> OrderedSet[torch.fx.Node]:
        """Refresh changed nodes and propagate metadata changes through their users.

        Propagation stops when users' metadata and tensor aliases do not change.
        Reached lowerings use their metadata providers; reached subgraphs may refresh
        internally without scanning the outer graph. Returns reevaluated outer nodes.
        Callers must set ``V.fake_mode`` and include every edited or newly inserted
        executable node and every rewired user. GraphModule call_module nodes are
        executable even though their targets are strings. After editing a child graph,
        include a root that invokes it or whose propagation reaches an invocation;
        changes to that child also refresh its other invocations.
        """
        roots = OrderedSet(changed_nodes)
        if not roots:
            return OrderedSet()
        invalid = next(
            (
                node
                for node in roots
                if node.graph is not self.gm.graph
                or node._erased
                or not self._is_executable_node(node)
            ),
            None,
        )
        if invalid is not None:
            raise RuntimeError(
                "targeted metadata updates require live executable nodes in the "
                f"owning graph. Encountered node: {invalid.format_node()}"
            )

        pending: list[torch.fx.Node] = []
        scheduled = OrderedSet[torch.fx.Node]()
        reevaluated = OrderedSet[torch.fx.Node]()
        old_values: dict[torch.fx.Node, Any] = {}
        subgraph_updatings: dict[torch.fx.GraphModule, bool] = {}

        def get_old_fake(value: Any) -> Any:
            if isinstance(value, torch.fx.Node) and value in old_values:
                return old_values[value]
            return get_fake(value, self.gm)

        def schedule(node: torch.fx.Node) -> None:
            if (
                not node._erased
                and self._is_executable_node(node)
                and node not in scheduled
            ):
                scheduled.add(node)
                heapq.heappush(pending, node)

        def update_node_fake_tensor(
            node: torch.fx.Node,
            new_fake_tensor: Any,
            args: tuple[Any, ...],
            kwargs: dict[str, Any],
            old_args: tuple[Any, ...],
            old_kwargs: dict[str, Any],
        ) -> bool:
            reevaluated.add(node)
            metadata_same = "val" in node.meta and self._same_fake_tensor_metadata(
                new_fake_tensor, node.meta["val"], node=node
            )
            if node not in roots and metadata_same:
                new_arguments: Any = (args, kwargs)
                old_arguments: Any = (old_args, old_kwargs)
                if node.target is operator.getitem and isinstance(
                    args[0], (list, tuple)
                ):
                    # The output is one of the items, so the other items don't matter.
                    # A foreach op has a getitem for each item, so don't look at them.
                    new_arguments, old_arguments = new_fake_tensor, node.meta["val"]
                if self.same_storage_aliasing(
                    new_fake_tensor, node.meta["val"], new_arguments, old_arguments
                ):
                    return False

            if "val" in node.meta:
                old_values.setdefault(node, node.meta["val"])
            self._update_fake_tensor_metadata(
                node,
                new_fake_tensor,
                storage_only_change=metadata_same,
                schedule_user=schedule,
            )

            return True

        for root in roots:
            schedule(root)
            is_valid, args, kwargs = get_fake_args_kwargs(root, self.gm)
            if is_valid and self._node_invokes_subgraph(root, *args, **kwargs):
                for subgraph, _ in self._node_subgraphs(root, args, kwargs):
                    for invocation in self._subgraph_invocations(subgraph):
                        schedule(invocation)
        while pending:
            current = heapq.heappop(pending)
            scheduled.discard(current)
            lowering = hasattr(current.target, "_inductor_lowering_function")
            if lowering:
                new_fake_tensor = self._get_lowering_metadata(current)
                _, args, kwargs = get_fake_args_kwargs(current, self.gm)
            else:
                is_valid, args, kwargs = get_fake_args_kwargs(current, self.gm)
                if not is_valid or not self._is_executable_node(current):
                    continue
                if self._node_invokes_subgraph(current, *args, **kwargs):
                    _, _, changed_subgraphs = self._refresh_invoked_subgraphs(
                        current, args, kwargs, subgraph_updatings
                    )
                    for subgraph in changed_subgraphs:
                        for invocation in self._subgraph_invocations(subgraph):
                            if invocation is not current:
                                schedule(invocation)
                new_fake_tensor = self._run_fake_node(current, args, kwargs)
            old_args, old_kwargs = tree_map(
                get_old_fake, (current.args, current.kwargs)
            )
            update_node_fake_tensor(
                current,
                new_fake_tensor,
                args,
                kwargs,
                old_args,
                old_kwargs,
            )

        self.acknowledge_metadata(roots | reevaluated)

        return reevaluated


def get_storage(t: torch.Tensor) -> int:
    return t.untyped_storage()._cdata


def get_node_storage(node: torch.fx.Node) -> int | None:
    if "val" not in node.meta:
        return None
    if not isinstance(node.meta["val"], torch.Tensor):
        return None
    if not torch._C._has_storage(node.meta["val"]):
        return None
    return get_storage(node.meta["val"])


def get_mutated_schema_args(
    schema: torch._C.FunctionSchema,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> list[Any]:
    """Arguments that the schema marks as written, without flattening."""
    return [
        arg
        for schema_arg, arg in zip_schema(schema, args, kwargs)
        if schema_arg.alias_info is not None and schema_arg.alias_info.is_write
    ]


def get_mutated_input_nodes(node: torch.fx.Node) -> list[torch.fx.Node]:
    """Tensor input nodes that node writes in place."""
    target: object = node.target
    args = node.args
    if target is torch.ops.higher_order.with_effects:
        target, args = args[1], args[2:]
    if is_user_kernel_mutation_hop(target):
        written = [node.kwargs["kwargs"]]
    elif isinstance(target, torch._ops.OpOverload) and target._schema.is_mutable:
        written = get_mutated_schema_args(target._schema, args, node.kwargs)
    else:
        return []
    return [x for x in pytree.tree_leaves(written) if isinstance(x, torch.fx.Node)]


def get_mutated_storages(gm: torch.fx.GraphModule) -> OrderedSet[int]:
    """
    Fake storages written in place by any node of gm. control_deps subgraphs
    are included since their placeholders carry the outer nodes' fake values.
    """
    storages: OrderedSet[int] = OrderedSet()
    for node in gm.graph.nodes:
        subgraph_attr = node.args[1] if node.target is control_deps else None
        if isinstance(subgraph_attr, torch.fx.Node) and subgraph_attr.op == "get_attr":
            subgraph = getattr(gm, cast(str, subgraph_attr.target))
            storages |= get_mutated_storages(subgraph)
        for written in get_mutated_input_nodes(node):
            storage = get_node_storage(written)
            if storage is not None:
                storages.add(storage)
    return storages


def _same_size_stride_and_storage_offset(
    lhs: torch.Tensor,
    rhs: torch.Tensor,
    *,
    skip_strides: bool = False,
    skip_storage_offset: bool = False,
) -> bool:
    """Check size and requested layout metadata without adding guards."""

    return (
        statically_known_true(sym_eq(lhs.size(), rhs.size()))
        and (skip_strides or statically_known_true(sym_eq(lhs.stride(), rhs.stride())))
        and (
            skip_storage_offset
            or statically_known_true(sym_eq(lhs.storage_offset(), rhs.storage_offset()))
        )
    )


def same_tensor_meta(
    lhs: torch.Tensor | torch.fx.Node,
    rhs: torch.Tensor | torch.fx.Node,
    *,
    skip_strides: bool = False,
    skip_storage_offset: bool = False,
) -> bool:
    """Check equal tensor metadata without comparing storage identity.

    FX nodes are compared through their ``meta["val"]`` values and do not match
    unless both values are tensors. For strided tensors this compares size,
    requested stride and storage-offset properties, dtype, device, layout, and
    conjugate and negative view bits. For other layouts, only size and the common
    dtype, device, layout, and view-bit properties are compared.
    """
    lhs_val: object = lhs.meta.get("val") if isinstance(lhs, torch.fx.Node) else lhs
    rhs_val: object = rhs.meta.get("val") if isinstance(rhs, torch.fx.Node) else rhs
    if not isinstance(lhs_val, torch.Tensor) or not isinstance(rhs_val, torch.Tensor):
        return False

    return (
        lhs_val.dtype == rhs_val.dtype
        and lhs_val.device == rhs_val.device
        and lhs_val.layout == rhs_val.layout
        and (
            (
                lhs_val.layout == torch.strided
                and _same_size_stride_and_storage_offset(
                    lhs_val,
                    rhs_val,
                    skip_strides=skip_strides,
                    skip_storage_offset=skip_storage_offset,
                )
            )
            or (
                lhs_val.layout != torch.strided
                and statically_known_true(sym_eq(lhs_val.size(), rhs_val.size()))
            )
        )
        and lhs_val.is_conj() == rhs_val.is_conj()
        and lhs_val.is_neg() == rhs_val.is_neg()
    )


def get_fake(x: Any, gm: torch.fx.GraphModule | None) -> Any:
    """Return a fake tensor from the meta values of an input FX node.  If the input node
    is a get_attr node, we attempt to resolve it as a member of gm."""
    if isinstance(x, torch.fx.Node):
        if "val" in x.meta:
            return x.meta["val"]
        if "example_value" in x.meta:
            return x.meta["example_value"]
        if x.op == "get_attr" and isinstance(x.target, str) and hasattr(gm, x.target):
            return getattr(gm, x.target)
        # If a node has no available fake values and isn't a get_attr, it either returns
        # None or is incorrectly configured.  Since there are real nodes which return
        # None, we can't error here.
        return None
    # If there are no example values, return x
    return x


def get_fake_args_kwargs(
    x: torch.fx.Node, gm: torch.fx.GraphModule | None = None
) -> tuple[bool, tuple[Any, ...], dict[str, Any]]:
    """
    First value returns a boolean if any of the input nodes don't have a faketensor and
    weren't resolved from gm.
    """
    args, kwargs = tree_map(partial(get_fake, gm=gm), (x.args, x.kwargs))
    # Check the nodes, not the leaves of their values: the value of a foreach op is a
    # long list, and each of its getitems gets all of it.
    is_valid = not any(
        isinstance(get_fake(node, gm), torch.fx.Node) for node in x.all_input_nodes
    )
    return is_valid, args, kwargs


def is_node_realized(node: torch.fx.Node) -> bool:
    """Returns true if a node is always realized when lowered to inductor IR.

    NOTE: This may return some false negatives. e.g. it doesn't
    handle buffers realized heuristically during lowering, or
    buffers realized indirectly through view ops.
    """
    from torch._inductor.lowering import fallbacks, needs_realized_inputs

    def is_buffer(node: torch.fx.Node) -> bool:
        if node.op == "call_function" and node.target is operator.getitem:
            # For nodes with multiple outputs, we get the fx graph:
            #     foo = torch.ops.aten.foo(...)
            #     getitem = foo[0]
            #     getitem_1 = foo[1]
            # where we need to check if foo is a fallback kernel
            return is_buffer(node.args[0])  # type: ignore[arg-type]
        return node.op in ("placeholder", "output") or node.target in fallbacks

    if is_buffer(node):
        return True

    def realizes_inputs(node: torch.fx.Node) -> bool:
        return node.op == "output" or node.target in needs_realized_inputs

    if any(realizes_inputs(user) for user in node.users):
        return True

    # Otherwise, assume node isn't realized
    return False


def count_flops_fx(node: torch.fx.Node) -> int | None:
    if not countable_fx(node) or isinstance(node.target, str):
        return None
    success, args, kwargs = get_fake_args_kwargs(node)
    fake_mode = torch._guards.detect_fake_mode((args, kwargs)) if success else None
    # Cost estimation must not specialize the graph's symbolic shapes.
    guards_ctx = (
        fake_mode.shape_env.suppress_guards()
        if fake_mode is not None and fake_mode.shape_env is not None
        else contextlib.nullcontext()
    )
    with guards_ctx, FakeTensorMode(allow_non_fake_inputs=True):
        if success:
            # flex_attention HOPs have registered formulas, but invoking them
            # here can require tracing-only context, e.g. TransformGetItemToIndex.
            if node.target in (
                torch.ops.higher_order.flex_attention,
                torch.ops.higher_order.flex_attention_backward,
            ):
                flop_formula = flop_registry.get(node.target)
                if flop_formula is not None:
                    return flop_formula(*args, **kwargs, out_val=node.meta.get("val"))

            with torch.utils.flop_counter.FlopCounterMode(
                display=False
            ) as flop_counter_mode:
                node.target(*args, **kwargs)

            counted_flops = flop_counter_mode.get_total_flops()
            return counted_flops
    return None


def countable_fx(node: torch.fx.Node) -> bool:
    """
    Whether or not we can count the flops of an FX node.
    """
    if not isinstance(node, torch.fx.Node):
        raise AssertionError(f"expected torch.fx.Node, got {type(node)}")
    if not hasattr(node, "target"):
        return False
    target = node.target
    if not hasattr(target, "overloadpacket"):
        return target in flop_registry
    packet = target.overloadpacket
    return packet in flop_registry


_in_rank_agnostic_passes = contextvars.ContextVar(
    "_in_rank_agnostic_passes", default=False
)


@contextlib.contextmanager
def rank_agnostic_passes() -> Generator[None, None, None]:
    """Mark passes that run on a graph still carrying coor.current_device() nodes.

    Under compile-on-one-rank the graph stays rank-agnostic until post_grad's
    respecialize_current_device_nodes, so passes inside this window must not bake
    this rank's device: they get device operands from rank_agnostic_device.

    This is a property of the pipeline phase, not something stored on the graph.
    Node presence can't tell the phases apart (a graph with no device operands has
    no such node either before or after), and a GraphModule.meta flag would be lost
    on every GraphModule(root, graph) rebuild, such as prepare_for_partitioner's
    right before the joint passes.

    There is deliberately no check on exit that no node holds this rank's device:
    it can't tell a device a pass inserted from one already in the incoming graph,
    and would turn the programs below into crashes, where a leak only costs
    cross-rank cache sharing (post_grad respecializes the device either way).

    TODO: HOP proxy implementations (auto_functionalized, with_effects, ...) build
    their nodes with create_proxy directly, bypassing make_fx's compile-on-one-rank
    rewrite. So an explicit torch.device("cuda", idx) passed to e.g. a mutable
    custom op reaches the joint graph with its index and still splits the FX graph
    cache per rank.
    """
    token = _in_rank_agnostic_passes.set(True)
    try:
        yield
    finally:
        _in_rank_agnostic_passes.reset(token)


def rank_agnostic() -> bool:
    """Whether anything inserted into the graph must not bake this rank's device."""
    return _in_rank_agnostic_passes.get() and _coor_enabled()


def rank_agnostic_device(
    graph: torch.fx.Graph, device: torch.device
) -> torch.device | torch.fx.Node:
    """The operand to give a node inserted into ``graph`` for ``device``.

    Inside rank_agnostic_passes under compile-on-one-rank, this rank's current
    accelerator becomes a coor.current_device() node, the one a CooR trace would have
    emitted. It goes before the first non-placeholder, so it precedes every use, and
    later calls on the same graph reuse it. (A replacement graph brings its own,
    which Replacer copies to each match site.) It carries meta["val"] like the nodes
    make_fx creates: the partitioner only lets a device node be recomputed in the
    backward when it has one.
    """
    if not (rank_agnostic() and _coor_device_index_is_current(device)):
        return device
    target = torch.ops.coor.current_device.default
    first = next(n for n in graph.nodes if n.op != "placeholder")
    if first.target is target:
        return first
    with graph.inserting_before(first):
        node = graph.call_function(target)
    node.meta["val"] = device
    return node


# match: copy_, relu_, _set_grad_enabled, manual_seed, _enter_autocast, etc
# doesn't match: __rshift__, etc
_mutation_op_re = re.compile(r"(?<!_)(_$|_[.]|(\b|_)(set|enter|exit|seed)(\b|_))(?!_)")


def fixme_incorrect_inductor_schema_op(op: torch._ops.OpOverload) -> bool:
    if op.namespace != "inductor":
        return False

    # TODO - fix schema
    # Don't add any more!
    return op in (torch.ops.inductor.resize_storage_bytes_.default,)


def is_mutation_op(node: torch.fx.Node) -> bool:
    if isinstance(
        node.target, torch._ops.OpOverload
    ) and not fixme_incorrect_inductor_schema_op(node.target):
        return node.target._schema.is_mutable
    elif isinstance(
        node.target, torch._higher_order_ops.auto_functionalize.AutoFunctionalized
    ):
        return False
    if node.op == "call_function":
        if not callable(node.target):
            raise AssertionError(f"expected callable node.target, got {node.target}")
        if _mutation_op_re.search(node.target.__name__):
            return True
    elif node.op == "call_method":
        if not isinstance(node.target, str):
            raise AssertionError(f"expected str node.target, got {type(node.target)}")
        if _mutation_op_re.search(node.target):
            return True
    return node.kwargs.get("out") is not None


def same_mutation_regions(a: torch.fx.Node, b: torch.fx.Node) -> bool:
    if "mutation_region_id" not in a.meta:
        raise AssertionError("mutation_region_id missing from a.meta")
    if "mutation_region_id" not in b.meta:
        raise AssertionError("mutation_region_id missing from b.meta")
    return a.meta["mutation_region_id"] == b.meta["mutation_region_id"]


def compute_mutation_region_ids(graph: torch.fx.Graph) -> None:
    mutation_region_id = 0
    for nd in graph.nodes:
        if is_mutation_op(nd):
            mutation_region_id += 1
        nd.meta["mutation_region_id"] = mutation_region_id
