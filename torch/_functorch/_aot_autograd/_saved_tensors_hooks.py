"""
Inlining of compiled saved tensors hooks into the forward and backward graphs.
See maybe_inline_graph_saved_tensors_hooks.
"""

import copy
import threading
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from typing import Any, cast

import torch
import torch.utils._pytree as pytree
from torch._dynamo.utils import lazy_format_graph_code
from torch._logging import getArtifactLogger, trace_structured
from torch._subclasses.fake_tensor import is_fake_tensor
from torch._subclasses.meta_utils import is_sparse_any
from torch.fx.experimental.proxy_tensor import is_sym_node
from torch.fx.immutable_collections import immutable_dict, immutable_list
from torch.multiprocessing.reductions import StorageWeakRef
from torch.types import py_sym_types
from torch.utils._python_dispatch import is_traceable_wrapper_subclass

from .descriptors import SavedForBackwardsAOTOutput, SavedForBackwardsNoVcCheckAOTOutput
from .layouts import compiled_bw_in_layout
from .schemas import AOTConfig, SubclassMeta, ViewAndMutationMeta
from .streams import _SYNC_OPS, get_stream
from .utils import simple_wraps, strict_zip


zip = strict_zip

aot_graphs_log = getArtifactLogger(__name__, "aot_graphs")

_thread_local = threading.local()


# Saved tensor hooks context
# Compiled saved tensor hooks are convenient way to inline some logic in the graphs
# for saved nodes from forward to backward. (E.g. activations quantization)
# In base implementation user does not have any additional information about saved value
# in the hook, except FakeTensor shape, dtype, device etc.
# _get_saved_tensor_hook_context gives additional graph information about that saved value,
# that can be used to make a decisions which pack/unpack to apply for particular saved value.
# This allows user to reuse saved tensors hooks api to apply selective pack/unpack in
# graph aware way.
# Alternative to this will be making user to write a custom pass that mucks with forward outputs,
# backward input metadata, which requires significantly more effort.
#
# As for now in context we expose forward graph, backward graph and current saved node,
# which contains node.meta with additional information about that fx.Node.
# Warning: This API may change without backward compatibility.
@contextmanager
def _saved_tensor_hook_context(state: dict[str, Any]) -> Generator[None, None, None]:
    previous_state = getattr(_thread_local, "state", None)
    try:
        _thread_local.state = state
        yield
    finally:
        # Clean up: restore previous state or remove attribute
        if previous_state is not None:
            _thread_local.state = previous_state
        else:
            if hasattr(_thread_local, "state"):
                delattr(_thread_local, "state")


def _get_saved_tensor_hook_context() -> dict[str, Any] | None:
    return getattr(_thread_local, "state", None)


def maybe_log_graph(
    gm: torch.fx.GraphModule,
    graph_name: str,
    aot_config: AOTConfig,
    structured_log_prefix_fn: Callable[[], str],
    out_structured_logs: list[str] | None = None,
) -> None:
    if not aot_config.enable_log:
        return
    aot_graphs_log.debug(
        "%s",
        lazy_format_graph_code(
            f"{graph_name}",
            gm,
            aot_config.aot_id,
            include_stride=True,
            include_device=True,
            colored=True,
        ),
    )

    def gm_str_fn() -> str:
        return gm.print_readable(
            print_output=False,
            include_stride=True,
            include_device=True,
            expanded_def=True,
        )

    if out_structured_logs is not None:
        out_structured_logs.append(f"{structured_log_prefix_fn()}:{gm_str_fn()}")
    else:
        trace_structured(
            f"{structured_log_prefix_fn()}",
            payload_fn=lambda: gm_str_fn(),
        )


def create_wrap_fn(
    fn: Callable[..., Any], args: tuple[Any, ...]
) -> tuple[Callable[..., Any], tuple[Any, ...]]:
    from torch.fx.experimental.proxy_tensor import maybe_enable_thunkify

    from .functional_utils import from_fun, has_data_mutation, to_fun

    def assert_no_mutation(t: Any) -> None:
        if has_data_mutation(t):
            raise AssertionError(
                "Saved tensors hooks with inputs mutations are not allowed"
            )

    @simple_wraps(fn)
    def _wrapper(*args: Any) -> Any:
        with maybe_enable_thunkify():
            disable_above = torch._C._ExcludeDispatchKeyGuard(
                torch._C.DispatchKeySet(torch._C.DispatchKey.Functionalize)
            )

            with disable_above:
                f_args = pytree.tree_map(to_fun, args)
                f_outs = fn(*f_args)
                pytree.tree_map(assert_no_mutation, f_args)
                return pytree.tree_map(from_fun, f_outs)

    return _wrapper, args


def prepare_hook_gm(
    aot_config: AOTConfig, fn: Callable[..., Any], args: tuple[Any, ...]
) -> torch.fx.GraphModule:
    from torch._functorch._aot_autograd.graph_capture import _create_graph

    fn, args = create_wrap_fn(fn, args)
    gm = _create_graph(fn, args, aot_config=aot_config)  # type: ignore[arg-type]
    return gm


def _materialize_fx_output_containers(x: Any) -> Any:
    # FX stores an output node's container args as immutable_list /
    # immutable_dict. The pack hook's return value is handed to the unpack hook
    # trace (`prepare_hook_gm(unpack_hook_gm, (pack_out_val,))`), and
    # `create_wrap_fn` tree_maps it, which preserves those immutable types.
    # Unpack hooks that check `type(c) is list` / `type(c) is dict` rather than
    # isinstance would therefore see a different container than in eager, so
    # normalize back to the plain runtime types.
    #
    # Note this only recovers `list` / `dict`, not other subclasses: FX's
    # create_arg already collapses e.g. an OrderedDict pack output to
    # immutable_dict, so that distinction is gone before we get here.
    if type(x) in (immutable_list, list):
        return [_materialize_fx_output_containers(v) for v in x]
    if type(x) in (immutable_dict, dict):
        return {k: _materialize_fx_output_containers(v) for k, v in x.items()}
    if type(x) is tuple:
        return tuple(_materialize_fx_output_containers(v) for v in x)
    return x


def _storage_refs(n: torch.fx.node.Argument) -> set[StorageWeakRef]:
    if not isinstance(n, torch.fx.Node):
        return set()
    return {
        StorageWeakRef(t.untyped_storage())
        for t in pytree.tree_leaves(n.meta.get("val"))
        if is_fake_tensor(t) and not is_sparse_any(t)
    }


def _pack_insert_points(
    fw_g: torch.fx.Graph,
    hooked: set[torch.fx.Node],
    num_user_outs: int,
) -> dict[torch.fx.Node, torch.fx.Node | None]:
    """Maps each hooked saved tensor to the node its pack hook goes right after:
    the last forward use of its storage, or None (right before the output node)
    when the caller owns that storage."""
    # The caller owns the storage of forward inputs, user outputs and saved
    # tensors without a hook, so packing a tensor that shares it frees nothing.
    pinned: set[StorageWeakRef] = set()
    for i, out in enumerate(fw_g.output_node().args[0]):  # type: ignore[arg-type]
        if i < num_user_outs or out not in hooked:
            pinned |= _storage_refs(out)
    order: dict[torch.fx.Node, int] = {}
    # The last node that produces or reads each storage. Uses through any alias
    # (views, split chunks, their bases) keep the storage alive.
    last_use: dict[StorageWeakRef, torch.fx.Node] = {}
    for n in fw_g.nodes:
        order[n] = len(order)
        if n.op == "output":
            continue
        refs = _storage_refs(n)
        if n.op == "placeholder":
            pinned |= refs
        for inp in n.all_input_nodes:
            refs |= _storage_refs(inp)
        for ref in refs:
            last_use[ref] = n
    points: dict[torch.fx.Node, torch.fx.Node | None] = {}
    for saved in hooked:
        refs = _storage_refs(saved)
        points[saved] = (
            None
            if not refs or refs & pinned
            else max((last_use[r] for r in refs), key=order.__getitem__)
        )
    return points


def _uses_streams(g: torch.fx.Graph) -> bool:
    from torch._inductor.fx_passes.control_dependencies import control_deps

    return any(
        get_stream(n) is not None or n.target in _SYNC_OPS or n.target is control_deps
        for n in g.nodes
    )


def _first_use(
    users: list[torch.fx.Node], order: dict[torch.fx.Node, int]
) -> torch.fx.Node | None:
    uses = [u for u in users if u.op != "output"]
    return min(uses, key=order.__getitem__) if uses else None


def _hook_filters(
    mode: str,
    fw_module: torch.fx.GraphModule,
    bw_module: torch.fx.GraphModule,
    fw_outs_saved_for_bw: Sequence[Any],
    fw_metadata: ViewAndMutationMeta,
    static_input_indices: list[int],
    *,
    maybe_subclass_meta: SubclassMeta | None,
) -> tuple[set[str] | None, set[str] | None]:
    """
    The names of the saved tensors that may get hooks (None: all of them) and
    of those that must not (None: none of them).

    The main use case for saved_tensors_hooks is activation quantization,
    for memory usage optimization.
    Desired behavior is to quantize saved activations to free the original saved tensor.
    Saved nodes may include forward inputs, outputs, parameters.
    They may be held by something else and will not be deallocated after quantization.
    Donated buffers are intermediates in the graph invisible for the user,
    this guarantees that they can be deallocated.
    Using this as a default behavior to select saved nodes to apply hooks.
    There is also a config to apply hooks for all saved nodes without any filtering.
    The plan is to propagate meta about the source of the saved node to the user hook function.
    """
    allow_set = None
    exclude_set = None

    if mode == "donated":
        from .graph_compile import (
            _scan_saved_for_bw_counts,
            collect_bw_donated_buffer_idxs,
        )

        saved_counts = _scan_saved_for_bw_counts(fw_outs_saved_for_bw)
        bw_donated_idxs = collect_bw_donated_buffer_idxs(
            fw_module,
            bw_module,
            fw_metadata,
            maybe_subclass_meta=maybe_subclass_meta,
            saved_counts=saved_counts,
        )
        bw_layout = compiled_bw_in_layout(
            fw_metadata,
            maybe_subclass_meta,
            saved_counts=saved_counts,
        )
        bw_saved_start = bw_layout.saved_tensors().start
        fw_donated_idxs = [i - bw_saved_start for i in bw_donated_idxs]
        allow_set = {fw_outs_saved_for_bw[i].name for i in fw_donated_idxs}
    elif mode == "no_static":
        fw_g_inputs = fw_module.graph.find_nodes(op="placeholder")
        exclude_set = {fw_g_inputs[i].name for i in static_input_indices}
    return allow_set, exclude_set


class _HooksInliner:
    """
    Inlines the traced pack and unpack hook graphs of each saved tensor into
    the forward and backward graphs, and collects the packed values that the
    forward graph returns to the backward graph.
    """

    def __init__(
        self,
        fw_module: torch.fx.GraphModule,
        bw_module: torch.fx.GraphModule,
        num_inner_fwd_outputs: int,
        aot_config: AOTConfig,
        structured_logs: list[str],
        pack_points: dict[torch.fx.Node, torch.fx.Node | None],
    ) -> None:
        self.fw_module = fw_module
        self.bw_module = bw_module
        self.num_inner_fwd_outputs = num_inner_fwd_outputs
        self.aot_config = aot_config
        self.structured_logs = structured_logs
        self.fw_g = fw_module.graph
        self.bw_g = bw_module.graph
        self.fw_g_names = {node.name for node in self.fw_g.nodes}
        self.bw_g_names = {node.name for node in self.bw_g.nodes}
        self.bw_g_inputs = self.bw_g.find_nodes(op="placeholder")
        self.fw_out_n = self.fw_g.output_node()
        self.fw_outs = cast(Sequence[Any], self.fw_out_n.args[0])
        self.fw_outs_inner_set = set(self.fw_outs[:num_inner_fwd_outputs])
        self.fw_outs_packed_tensors: list[torch.fx.Node] = []
        self.fw_outs_packed_syms: list[torch.fx.Node] = []
        self.pack_points = pack_points
        self.bw_uses_streams = _uses_streams(self.bw_g)
        # A noop pack hook replaces its saved tensor with a renamed copy, which may
        # be another pack's insertion point.
        self.replaced: dict[torch.fx.Node, torch.fx.Node] = {}
        self.bw_order = {n: i for i, n in enumerate(self.bw_g.nodes)}

    def _gen_unused_name(self, candidate: str) -> str:
        c = candidate
        i = 0
        while c in self.fw_g_names or c in self.bw_g_names:
            c = f"{candidate}_{i}"
            i = i + 1
        return c

    def inline_pack(
        self, saved: torch.fx.Node, pack_g: torch.fx.Graph
    ) -> tuple[Any, list[str]]:
        """
        Install pack hook graph as eiplogue of fw_module.
        Saved tensor output becomes input of pack hook graph.
        Replace saved tensor output with pack hook graph output.
        Outputs symbolic scalars, tensors  are accumulated separately.
        Then in forward outputs and backward inputs installed in order
        sym_scalars, packed_saved_tensors.
        Keeping all tensors together allows to preserve
        the same identification at runtime,
        updating only number of saved sym_scalars and tensors.

        Returns the outputs of the pack hook graph in the forward graph, and the
        names that they get in both graphs ("" for non-nodes).
        """
        fw_g = self.fw_g
        pack_g_inputs = pack_g.find_nodes(op="placeholder")
        if len(pack_g_inputs) != 1:
            raise AssertionError(
                f"expected exactly 1 pack_g_input, got {len(pack_g_inputs)}"
            )
        env = {pack_g_inputs[0]: saved}
        fw_pack_out_args = None
        if not isinstance(saved, torch.fx.Node):
            raise AssertionError(f"saved tensor must be a Node, got {type(saved)}")
        # Pack right after the last forward use of the saved tensor's storage.
        pack_after = self.pack_points.get(saved)
        if pack_after is not None:
            pack_after = self.replaced.get(pack_after, pack_after)
        with fw_g.inserting_before(
            self.fw_out_n if pack_after is None else pack_after.next
        ):
            for node in pack_g.nodes:
                if node.op == "placeholder":
                    continue
                new_n = fw_g.node_copy(node, lambda n: env[n])
                self.fw_g_names.add(new_n.name)
                env[node] = new_n
                # Output node is temporarily copied to have remapped arguments.
                # Removed in the end.
                if node.op == "output":
                    fw_pack_out_args = new_n.args[0]
                    fw_g.erase_node(new_n)

        env.clear()
        if not fw_pack_out_args:
            raise AssertionError("fw_pack_out_args must not be empty")
        fw_outs_bw_ins_node_names = []
        for out_idx, _n in enumerate(pytree.tree_leaves(fw_pack_out_args)):
            if not isinstance(_n, torch.fx.Node):
                fw_outs_bw_ins_node_names.append("")
                continue

            # This happens when hook is noop and it is either user input or user output.
            # Do not do anything with this node.
            if _n.op == "placeholder" or _n in self.fw_outs_inner_set:
                # This means the hook returned input primals unchanged
                # Do not rename in this case.
                n = _n
                new_node_name = _n.name
                fw_outs_bw_ins_node_names.append(new_node_name)
            else:
                # We can not specify desired name in node_copy.
                # Copying node manually to set specific name,
                # to have matching fw_outs, bw_inputs names.
                new_node_name = self._gen_unused_name(f"{saved.name}_hook_{out_idx}")
                with fw_g.inserting_before(_n):
                    n = fw_g.create_node(
                        _n.op,
                        _n.target,
                        _n.args,
                        _n.kwargs,
                        name=new_node_name,
                    )
                if n.name != new_node_name:
                    raise AssertionError(
                        f"expected n.name == {new_node_name}, got {n.name}"
                    )
                fw_outs_bw_ins_node_names.append(new_node_name)
                n.meta = copy.copy(_n.meta)
                if isinstance(n.meta.get("val"), torch.Tensor) and saved.meta.get(
                    "saved_tensor_with_no_vc_check", False
                ):
                    n.meta["saved_tensor_with_no_vc_check"] = True
                _n.replace_all_uses_with(n)
                fw_g.erase_node(_n)
                if _n is saved:
                    self.replaced[saved] = n
            if isinstance(n.meta["val"], torch.Tensor):
                self.fw_outs_packed_tensors.append(n)
            elif is_sym_node(n):
                self.fw_outs_packed_syms.append(n)
        return fw_pack_out_args, fw_outs_bw_ins_node_names

    def inline_unpack(
        self,
        saved: torch.fx.Node,
        unpack_g: torch.fx.Graph,
        fw_pack_out_args: Any,
        pack_out_val: Any,
        fw_outs_bw_ins_node_names: list[str],
    ) -> None:
        """
        Install unpack hook graph as a prologue of backward graph
        Saved tensors inputs are replaced with packed tensors and packed sym scalars.
        The saved tensors inputs usages in the graph are replaced with unpack hook graph outputs.
        """
        bw_g = self.bw_g
        bw_g_inputs = self.bw_g_inputs

        def find_saved_in_bw_inputs(
            bw_inputs: list[torch.fx.Node],
        ) -> torch.fx.Node | None:
            for n in bw_inputs:
                if n.name == saved.name:
                    return n

        bw_g_input = find_saved_in_bw_inputs(bw_g_inputs)
        if not bw_g_input:
            raise AssertionError(
                f"could not find saved tensor {saved.name} in bw_g_inputs"
            )
        original_bw_g_input_users = list(bw_g_input.users.keys())
        bw_g_input_used_directly = False

        # Replace backward graph saved tensor input with copy of pack graph outputs
        # All non-Tensor, non-symscalars outputs are constanted.

        unpack_g_inputs = unpack_g.find_nodes(op="placeholder")
        env = {}
        for out_idx, (unp_in_n, out_n, val) in enumerate(
            zip(
                unpack_g_inputs,
                pytree.tree_leaves(fw_pack_out_args),
                pytree.tree_leaves(pack_out_val),
            )
        ):
            is_sym = isinstance(val, py_sym_types)
            if isinstance(val, torch.Tensor) or is_sym:
                # We want forward_outputs names to match backward_inputs,
                # Potentially backward may already have "{saved.name}_hook_{idx}",
                # In this case fx.Graph will add suffix.
                new_node_name = fw_outs_bw_ins_node_names[out_idx]
                if bw_g_input.name == new_node_name:
                    env[unp_in_n] = bw_g_input
                    bw_g_input_used_directly = True
                else:
                    # Backward calling convention: ctx_symints,ctx_saved_tensors
                    # Inserting packed sym scalars before first saved tensor input.
                    # Inserting packed tensors before last saved tensor input.
                    # Saved tensor inputs between them will be removed.
                    with (
                        bw_g.inserting_before(bw_g_inputs[0])
                        if is_sym
                        else bw_g.inserting_before(bw_g_input)
                    ):
                        new_n = bw_g.placeholder(new_node_name)
                        if new_n.name != new_node_name:
                            raise AssertionError(
                                f"expected new_n.name == {new_node_name}, got {new_n.name}"
                            )
                    new_n.meta = copy.copy(out_n.meta)
                    env[unp_in_n] = new_n
            else:
                # Inline values of non-Tensor, non-SymScalars
                env[unp_in_n] = val

        # Unpack right before the first backward use of the saved tensor.
        bw_unpack_out_n = None
        unpack_before = (
            None
            if self.bw_uses_streams
            else _first_use(original_bw_g_input_users, self.bw_order)
        )
        with bw_g.inserting_before(unpack_before or bw_g_inputs[-1].next):
            for node in unpack_g.nodes:
                if node.op == "placeholder":
                    continue
                new_n = bw_g.node_copy(node, lambda n: env[n])
                self.bw_g_names.add(new_n.name)
                env[node] = new_n
                # Temporary insert output, to have remapped by node_copy args.
                # Removed in the end.
                if node.op == "output":
                    bw_unpack_out_n = new_n

        if not bw_unpack_out_n:
            raise AssertionError("bw_unpack_out_n must not be None")
        _leaves = pytree.tree_leaves(bw_unpack_out_n.args)
        if len(_leaves) != 1:
            raise AssertionError(f"expected exactly 1 leaf, got {len(_leaves)}")
        unpack_saved_tensor_n = _leaves[0]

        if not bw_g_input_used_directly:
            bw_g_input.replace_all_uses_with(unpack_saved_tensor_n)
            bw_g.erase_node(bw_g_input)
        else:
            # Keep usages of bw_g_input in inserted unpacked hook graph.
            # Replace other usages of bw_g_input with unpack_saved_tensor_n.
            for use_node in original_bw_g_input_users:
                use_node._replace_input_with(bw_g_input, unpack_saved_tensor_n)
        bw_g.erase_node(bw_unpack_out_n)

    def rebuild_fw_outputs(
        self, fw_outs_saved_for_bw: Sequence[Any]
    ) -> tuple[list[torch.fx.Node], int]:
        """
        Changing forward graph outputs,
        Inserting packed_tensors and packed_syms on the place of saved tensors.
        Packed sym_scalars are together with saved symints

        Returns the new forward outputs and the number of saved sym scalars.
        """
        symint_outs_saved_for_bw = [n for n in fw_outs_saved_for_bw if is_sym_node(n)]
        fw_new_outs = pytree.tree_leaves(
            (
                self.fw_outs[: self.num_inner_fwd_outputs],
                self.fw_outs_packed_tensors,
                self.fw_outs_packed_syms,
                symint_outs_saved_for_bw,
            )
        )
        self.fw_out_n.args = (tuple(fw_new_outs),)
        old_desc = self.fw_out_n.meta.get("desc")
        if isinstance(old_desc, list) and len(old_desc) == len(self.fw_outs):
            self.fw_out_n.meta["desc"] = old_desc[: self.num_inner_fwd_outputs] + [
                SavedForBackwardsNoVcCheckAOTOutput(i)
                if isinstance(n, torch.fx.Node)
                and n.meta.get("saved_tensor_with_no_vc_check", False)
                else SavedForBackwardsAOTOutput(i)
                for i, n in enumerate(fw_new_outs[self.num_inner_fwd_outputs :])
            ]
        else:
            self.fw_out_n.meta.pop("desc", None)

        old_traces = self.fw_out_n.meta.get("output_stack_traces")
        if isinstance(old_traces, list) and len(old_traces) == len(self.fw_outs):
            self.fw_out_n.meta["output_stack_traces"] = old_traces[
                : self.num_inner_fwd_outputs
            ] + [
                n.meta.get("stack_trace") if isinstance(n, torch.fx.Node) else None
                for n in fw_new_outs[self.num_inner_fwd_outputs :]
            ]
        else:
            self.fw_out_n.meta.pop("output_stack_traces", None)
        return fw_new_outs, len(self.fw_outs_packed_syms) + len(
            symint_outs_saved_for_bw
        )

    def check_alignment_and_log(
        self, fw_new_outs: list[torch.fx.Node], num_saved_syms: int
    ) -> None:
        """
        Assert that saved tensors and symints in forward outputs are aligned
        with backward inputs, after logging the names and graphs.
        """
        fw_g = self.fw_g
        bw_g = self.bw_g
        aot_config = self.aot_config
        structured_logs = self.structured_logs
        _fw_n = self.num_inner_fwd_outputs
        _fw_num_t = len(self.fw_outs_packed_tensors)
        _fw_num_s = num_saved_syms
        fw_outs_saved_tensors = fw_new_outs[_fw_n : _fw_n + _fw_num_t]
        fw_outs_saved_syms = fw_new_outs[_fw_n + _fw_num_t :]
        bw_new_ins = list(bw_g.find_nodes(op="placeholder"))
        bw_ins_saved_syms = bw_new_ins[:_fw_num_s]
        bw_ins_saved_tensors = bw_new_ins[_fw_num_s : _fw_num_s + _fw_num_t]

        fw_t_names = [n.name for n in fw_outs_saved_tensors]
        bw_t_names = [n.name for n in bw_ins_saved_tensors]
        fw_s_names = [n.name for n in fw_outs_saved_syms]
        bw_s_names = [n.name for n in bw_ins_saved_syms]

        def _log_structured_logs() -> None:
            if not aot_config.enable_log:
                return

            trace_structured(
                "artifact",
                metadata_fn=lambda: {
                    "name": "aot_saved_tensors_hooks_graphs",
                    "encoding": "string",
                },
                payload_fn=lambda: "\n".join(structured_logs),
            )

        if aot_config.enable_log:
            structured_logs.append(
                f"fw_outs[:num_inner_fwd_outputs]:{self.fw_outs[: self.num_inner_fwd_outputs]}"
            )
            structured_logs.append(
                f"fw_outs_packed_tensors:{self.fw_outs_packed_tensors}"
            )
            structured_logs.append(f"fw_t_names:{fw_t_names}")
            structured_logs.append(f"bw_t_names:{bw_t_names}")
            structured_logs.append(f"fw_s_names:{fw_s_names}")
            structured_logs.append(f"bw_s_names:{bw_s_names}")
            structured_logs.append(f"\nfw_g_pre_assert:{fw_g}")
            structured_logs.append(f"\nbw_g_pre_assert:{bw_g}")
            maybe_log_graph(
                self.fw_module,
                "Forward graph after transform pre-assert",
                aot_config,
                lambda: "aot_forward_graph_pre_assert_saved_tensors_hooks",
                structured_logs,
            )
            maybe_log_graph(
                self.bw_module,
                "Backward graph after transform pre-assert",
                aot_config,
                lambda: "aot_backward_graph_pre_assert_saved_tensors_hooks",
                structured_logs,
            )
            _log_structured_logs()

        if fw_t_names != bw_t_names:
            raise AssertionError(
                f"expected fw_t_names == bw_t_names, got {fw_t_names} != {bw_t_names}"
            )
        if fw_s_names != bw_s_names:
            raise AssertionError(
                f"expected fw_s_names == bw_s_names, got {fw_s_names} != {bw_s_names}"
            )


# Inline Autograd saved_tensors_hooks into the forward and backward graphs:
# each pack right after the last forward use of its saved tensor's storage,
# each unpack right before the first backward use of its result.
# This changes forward graph outputs and inputs.
# Pack hook can return tensors, sym scalars, constants.
# All tensors to save for backward will be grouped together at front.
# Sym scalars grouped on another end. Constants are inlined in the graph.
def maybe_inline_graph_saved_tensors_hooks(
    fw_module: torch.fx.GraphModule,
    bw_module: torch.fx.GraphModule,
    num_inner_fwd_outputs: int,
    fw_metadata: ViewAndMutationMeta,
    aot_config: AOTConfig,
    static_input_indices: list[int],
    *,
    maybe_subclass_meta: SubclassMeta | None,
) -> None:
    if torch._dynamo.compiled_autograd.in_compiled_autograd_region:
        return

    get_hooks = torch._functorch._aot_autograd.utils.top_saved_tensors_hooks
    are_inline_hooks = (
        torch._functorch._aot_autograd.utils.saved_tensors_hooks_are_inlineable
    )

    hooks = get_hooks()
    if not are_inline_hooks(hooks):
        return

    pack_hook_gm, unpack_hook_gm = hooks

    structured_logs: list[str] = []
    maybe_log_graph(
        fw_module,
        "Forward graph pre saved_tensors_hooks inlining",
        aot_config,
        lambda: "aot_forward_graph_pre_saved_tensors_hooks",
        structured_logs,
    )
    maybe_log_graph(
        bw_module,
        "Backward graph pre saved_tensors_hooks inlining",
        aot_config,
        lambda: "aot_backward_graph_pre_saved_tensors_hooks",
        structured_logs,
    )
    fw_g = fw_module.graph
    bw_g = bw_module.graph
    fw_outs = cast(Sequence[Any], fw_g.output_node().args[0])
    fw_outs_saved_for_bw = fw_outs[num_inner_fwd_outputs:]

    mode = torch._functorch.config.saved_tensors_hooks_filtering_mode
    allow_set, exclude_set = _hook_filters(
        mode,
        fw_module,
        bw_module,
        fw_outs_saved_for_bw,
        fw_metadata,
        static_input_indices,
        maybe_subclass_meta=maybe_subclass_meta,
    )

    if (allow_set is not None) and (not allow_set):
        # This means we have empty whitelist,
        # No donated (intermediate) saved.
        # Do not do anything in this case
        return

    if aot_config.enable_log:
        structured_logs.append(f"fw_outs_saved_for_bw:{fw_outs_saved_for_bw}")
        structured_logs.append(f"mode:{mode}")
        structured_logs.append(f"allow_set:{allow_set}")
        structured_logs.append(f"exclude_set:{exclude_set}")

    def _filtered_out(saved: torch.fx.Node) -> bool:
        return ((allow_set is not None) and (saved.name not in allow_set)) or (
            (exclude_set is not None) and (saved.name in exclude_set)
        )

    hooked: set[torch.fx.Node] = {
        saved
        for saved in fw_outs_saved_for_bw
        if isinstance(saved, torch.fx.Node)
        and not _filtered_out(saved)
        and isinstance(saved.meta["val"], torch.Tensor)
    }
    # The stream passes insert cross-stream syncs before the hooks are inlined
    # and do not revisit them, and inlined hook nodes carry no stream. Moving a
    # hook across a sync could race with another stream, so a graph that uses
    # streams keeps its hooks at the graph boundary.
    pack_points: dict[torch.fx.Node, torch.fx.Node | None] = (
        {}
        if _uses_streams(fw_g)
        else _pack_insert_points(fw_g, hooked, num_inner_fwd_outputs)
    )
    inliner = _HooksInliner(
        fw_module,
        bw_module,
        num_inner_fwd_outputs,
        aot_config,
        structured_logs,
        pack_points,
    )

    for saved in fw_outs_saved_for_bw:
        if _filtered_out(saved):
            if isinstance(saved.meta["val"], torch.Tensor):
                inliner.fw_outs_packed_tensors.append(saved)
            continue

        val = saved.meta["val"]
        if not isinstance(val, torch.Tensor):
            continue

        def _get_extra_info() -> dict[str, Any]:
            return {"_fw_graph": fw_g, "_bw_graph": bw_g, "_node": saved}

        with _saved_tensor_hook_context(_get_extra_info()):
            pack_gm = prepare_hook_gm(aot_config, pack_hook_gm, (val,))
            pack_g = pack_gm.graph
            maybe_log_graph(
                pack_gm,
                f"saved_tensors_pack_hook {saved.name}",
                aot_config,
                lambda: f"aot_saved_tensors_hooks_pack {saved.name}",
                structured_logs,
            )

            # Extract pack_out_val from the traced graph's output-node meta.
            # `pack_g` is what gets inlined into the joint graph below via
            # `node_copy`, so its output meta uses the same symbols the
            # inlined nodes carry -- no identity mismatch, no need to re-run
            # the hook to get an "example value".
            pack_out_args = _materialize_fx_output_containers(
                pack_g.output_node().args[0]
            )
            pack_out_val = pytree.tree_map_only(
                torch.fx.Node,
                lambda n: n.meta["val"],
                pack_out_args,
            )

        requires_sc_handling = any(
            is_traceable_wrapper_subclass(x) for x in pytree.tree_leaves(pack_out_val)
        )
        if requires_sc_handling:
            raise NotImplementedError(
                "Tensor subclasses in GraphModule saved tensors hooks are not supported"
                "You can workaround it by manually returning subclass's inner tensors"
                " in the pack hook, and reconstructing the subclass in the unpack hook"
            )

        fw_pack_out_args, fw_outs_bw_ins_node_names = inliner.inline_pack(saved, pack_g)

        with _saved_tensor_hook_context(_get_extra_info()):
            unpack_gm = prepare_hook_gm(aot_config, unpack_hook_gm, (pack_out_val,))
            unpack_g = unpack_gm.graph
            maybe_log_graph(
                unpack_gm,
                f"saved_tensors_unpack_hook {saved.name}",
                aot_config,
                lambda: f"aot_saved_tensors_hooks_unpack {saved.name}",
                structured_logs,
            )

        inliner.inline_unpack(
            saved, unpack_g, fw_pack_out_args, pack_out_val, fw_outs_bw_ins_node_names
        )

    fw_new_outs, num_saved_syms = inliner.rebuild_fw_outputs(fw_outs_saved_for_bw)
    inliner.check_alignment_and_log(fw_new_outs, num_saved_syms)

    fw_g.lint()
    bw_g.lint()
    fw_module.recompile()
    bw_module.recompile()
