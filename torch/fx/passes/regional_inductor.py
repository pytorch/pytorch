import builtins
import collections
import contextlib
import functools
import logging
import math
import operator
from collections.abc import Callable, Iterator
from typing import Any, ParamSpec, TypeVar


_P = ParamSpec("_P")
_R = TypeVar("_R")

import torch
from torch._library.fake_class_registry import FakeScriptObject
from torch.fx._compatibility import compatibility
from torch.fx.graph_module import _get_attr


logger = logging.getLogger(__name__)

__all__ = ["regional_inductor"]


@functools.cache
def _pure_python_targets() -> frozenset[Callable[..., Any]]:
    """Python callables with no side effects that traced graphs call: getitem and SymInt math."""
    from torch.fx.experimental.sym_node import METHOD_TO_OPERATOR

    return frozenset(
        (
            operator.getitem,
            *METHOD_TO_OPERATOR.values(),
            *(
                fn
                for name, fn in vars(math).items()
                if callable(fn) and not name.startswith("_")
            ),
            torch.sym_int,
            torch.sym_sqrt,
            torch.sym_sum,
            builtins.abs,
            builtins.bool,
            builtins.float,
            builtins.int,
            builtins.max,
            builtins.min,
        )
    )


def _can_canonicalize_submod(
    submod: torch.fx.GraphModule, fake_inputs: list[Any]
) -> bool:
    """Return True if `submod` is functional, so renaming its nodes cannot merge two different regions.

    aten.add.Tensor, operator.getitem, operator.floordiv, torch.sym_max    OK
    torch.cond and other HOPs (uncacheable ones bypass the cache later)  OK
    aten.add_.Tensor, aten.add.out, c10d.allreduce_                       skip: mutation
    user-kernel mutation HOPs, impure HOPs, with_effects, register_hook  skip: side effect
    a HOP whose subgraph calls aten.add_.Tensor                          skip: mutation
    aten.as_strided.default(x, size, stride, storage_offset)             skip: offset not in key
    aten.add_ (OpOverloadPacket), call_method, call_module, torch.fill_   skip: not allowlisted
    input with requires_grad, a fake constant, a ScriptObject or a list  skip
    """
    for inp in fake_inputs:
        if isinstance(inp, (torch._C.ScriptObject, FakeScriptObject)):
            return False

        # autograd_cache_key does not take nested container inputs.
        if isinstance(inp, (list, tuple, dict)):
            return False

        # Skip pre-AOT grad-tracking inputs and FakeTensors carrying baked
        # constant/item_memo values, which autograd_cache_key does not hash.
        if isinstance(inp, torch.Tensor) and (
            inp.requires_grad
            or getattr(inp, "constant", None) is not None
            or getattr(inp, "item_memo", None) is not None
        ):
            return False

    for sub_node in submod.graph.nodes:
        if sub_node.op in ("placeholder", "output"):
            continue

        if sub_node.op == "get_attr":
            attr = _get_attr(submod, str(sub_node.target))
            if isinstance(attr, (torch._C.ScriptObject, FakeScriptObject)):
                return False

            # A HOP runs this subgraph, so its ops must pass the same checks.
            if isinstance(attr, torch.fx.GraphModule):
                if not _can_canonicalize_submod(attr, fake_inputs=[]):
                    return False
            continue

        if sub_node.op != "call_function":
            return False

        target = sub_node.target
        if isinstance(target, torch._ops.OpOverload):
            # as_strided's storage_offset counts from the start of x's storage, and
            # the cache key does not record x's own offset: x = b[0:8] and
            # x = b[2:10] would share one compiled artifact.
            # TODO: record input storage_offset in AOTAutogradCache / FX graph
            # cache keys when the graph reads storage-relative offsets so these
            # regions can deduplicate too (touches global cache keys; separate PR).
            arg_names = [arg.name for arg in target._schema.arguments]
            args_by_name = {**dict(zip(arg_names, sub_node.args)), **sub_node.kwargs}
            if args_by_name.get("storage_offset") is not None:
                return False

            # c10d schemas do not mark their in-place tensor args as mutated.
            is_functional = (
                target.namespace != "c10d"
                and "out" not in sub_node.kwargs
                and not target._schema.is_mutable
            )
        elif isinstance(target, torch._ops.HigherOrderOperator):
            from torch._higher_order_ops.user_kernel_hop import (
                is_user_kernel_mutation_hop,
            )

            is_functional = (
                not is_user_kernel_mutation_hop(target)
                and not sub_node.is_impure(impure_random=False)
                and target.name() not in ("with_effects", "register_hook")
            )
        else:
            is_functional = target in _pure_python_targets()

        if not is_functional:
            return False

    return True


def _canonicalize_submod_for_cache(submod: torch.fx.GraphModule) -> None:
    """Rename nodes and reset region ids in place, so identical regions share one `autograd_cache_key`.

    Example:

        layer 0: primals_2, primals_3 -> _fused_rms_norm      compile_with_inductor: 0
        layer 1: add, primals_4       -> _fused_rms_norm_1    compile_with_inductor: 1
        both:    arg_0, arg_1         -> n_0                  compile_with_inductor: 0
    """

    # Keep SymInt placeholder names intact so AOTAutogradCache's
    # graph_symint_names lookup matches instead of baking concrete hints.
    def _is_symint_placeholder(node: torch.fx.Node) -> bool:
        return node.op == "placeholder" and (
            node.type is torch.SymInt or isinstance(node.meta.get("val"), torch.SymInt)
        )

    kept_names = {
        sub_node.name
        for sub_node in submod.graph.nodes
        if sub_node.op == "output" or _is_symint_placeholder(sub_node)
    }

    # _Namespace has no public reset API; reset to kept_names so renames
    # assign arg_0, n_0, ... in node order.
    namespace = submod.graph._graph_namespace
    namespace._used_names = set(kept_names)
    namespace._base_count = {}

    arg_idx = 0
    node_idx = 0
    for sub_node in submod.graph.nodes:
        if sub_node.name not in kept_names:
            if sub_node.op == "placeholder":
                new_name = f"arg_{arg_idx}"
                arg_idx += 1
            else:
                new_name = f"n_{node_idx}"
                node_idx += 1

            # `_rename` to the current name does not reserve it, so reserve it here.
            if sub_node.name == new_name:
                namespace._used_names.add(new_name)
            else:
                sub_node._rename(new_name)

            if sub_node.op == "placeholder":
                sub_node.target = sub_node.name

        custom = sub_node.meta.get("custom")
        if isinstance(custom, dict) and "compile_with_inductor" in custom:
            if sub_node.op == "placeholder":
                # A placeholder copies this key from the region that produces it.
                custom = {
                    k: v for k, v in custom.items() if k != "compile_with_inductor"
                }
            else:
                # selective_decompose and fallback_by_default still read this key
                # on each compiled node, so give every layer the same value.
                custom = {**custom, "compile_with_inductor": 0}
            sub_node.meta["custom"] = custom

    submod.recompile()


# standalone_inductor returns a callable class object - this does not sit well
# with Fx graph node op call_function which expects a function. So this is just
# a wrapper function to make Fx graph codegen happy.
def _dummy_wrapper(fn: Callable[_P, _R]) -> Callable[_P, _R]:
    @functools.wraps(fn)
    def inner(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        return fn(*args, **kwargs)

    return inner


@contextlib.contextmanager
def _disable_remat_for_regional_subcompile() -> Iterator[None]:
    # In torch.compile, regional_inductor subcompiles run after the enclosing
    # non-strict full graph has already been partitioned, so any graph-SAC
    # remat pass has already run before we reach this nested compile.
    # Rerunning remat here can see stage-2-reordered backward nodes that
    # violate remat's contiguous-backward-region assumption.
    with torch._functorch.config.patch(remat_using_tags_for_fwd_loss_bwd_graph=False):
        yield


_InputLayout = tuple[str, str, str] | str
_InProcessCacheKey = tuple[str, tuple[_InputLayout, ...]]


def _in_process_cache_key(
    submod: torch.fx.GraphModule,
    fake_inputs: list[Any],
    submod_name: str,
) -> _InProcessCacheKey | None:
    """Return `(aot_key, input_layouts)` for in-process dedup, or None to compile per site."""
    import torch._inductor.config as inductor_config
    from torch._functorch._aot_autograd.autograd_cache import BypassAOTAutogradCache
    from torch._inductor.codecache import BypassFxGraphCache
    from torch._inductor.standalone_compile import autograd_cache_key

    # Include exact symbolic identities of fake_inputs so distinct symbols (s0 vs s1)
    # miss here and fall through to AOTAutogradCache._check_guards replay, while
    # repeated layers sharing s0 hit in O(1).
    try:
        # This key never leaves the process, so it does not need the FX graph cache.
        # freezing=True and uncacheable ops (torch.cond) still raise BypassAOTAutogradCache.
        with inductor_config.patch(fx_graph_cache=True):
            aot_key, _ = autograd_cache_key(
                submod,
                fake_inputs,
                dynamic_shapes="from_tracing_context",
                aot=True,
            )

        input_layouts: tuple[_InputLayout, ...] = tuple(
            (repr(inp.shape), repr(inp.stride()), repr(inp.storage_offset()))
            if isinstance(inp, torch.Tensor)
            else repr(inp)
            for inp in fake_inputs
        )
        return (aot_key, input_layouts)
    except Exception as exc:
        # As in AOTAutogradCache.load, a region whose key fails compiles without dedup.
        # Strict mode raises any error but a Bypass, which only marks the region uncacheable.
        is_bypass = isinstance(exc, (BypassAOTAutogradCache, BypassFxGraphCache))
        if not is_bypass and (
            torch._functorch.config.strict_autograd_cache
            or torch._dynamo.config.strict_precompile
        ):
            raise

        logger.debug(
            "Skipping in-process dedup for submodule %s: %s",
            submod_name,
            exc,
        )
        return None


def _compile_submod(gm: torch.fx.GraphModule, prefix: str) -> torch.fx.GraphModule:
    from torch._inductor.standalone_compile import AOTCompiledArtifact

    # Deduplicate structurally identical submodules within a single pass
    # (e.g., repeated transformer layers) by canonicalizing per-site node names
    # and keying on AOTAutogradCache's own cache key. Reused call sites emit no
    # structured-trace records of their own; the records carry the first site's
    # subgraph_name.
    compiled_cache: dict[_InProcessCacheKey, tuple[str, Callable[..., Any]]] = {}

    for node in gm.graph.nodes:
        if node.op == "call_module" and node.target.startswith(prefix):
            fake_inputs = []
            for inp_node in node.all_input_nodes:
                if hasattr(inp_node, "meta") and "val" in inp_node.meta:
                    fake_inputs.append(inp_node.meta["val"])
                else:
                    raise RuntimeError(
                        f"Partition is bad because non fake tensor value is seen {inp_node}"
                    )

            submod = getattr(gm, node.target)

            # Get inductor configs from annotation
            # TODO we should change partition when there are multiple differently
            # annotated regions.
            inductor_options: dict[str, Any] = {}
            for sub_node in submod.graph.nodes:
                if hasattr(sub_node, "meta") and sub_node.meta.get("custom", None):
                    custom = sub_node.meta["custom"]
                    if isinstance(custom, dict) and "compile_with_inductor" in custom:
                        compile_value = custom["compile_with_inductor"]
                        if (
                            isinstance(compile_value, dict)
                            and "inductor_configs" in compile_value
                        ):
                            inductor_options = compile_value["inductor_configs"]
                            break

            # Apply config patches before compilation
            import torch._inductor.config as inductor_config

            # Validate that all config keys exist
            for key in inductor_options:
                if not hasattr(inductor_config, key):
                    raise ValueError(
                        f"Invalid inductor config key '{key}' in regional_inductor annotation. "
                        f"Available config keys can be found in torch._inductor.config"
                    )

            eligible_for_dedup = _can_canonicalize_submod(submod, fake_inputs)
            if eligible_for_dedup:
                _canonicalize_submod_for_cache(submod)

            with (
                inductor_config.patch(inductor_options),
                _disable_remat_for_regional_subcompile(),
            ):
                # autograd_cache_key raises on cpp_wrapper and fx_wrapper. A non-tree
                # CUDAGraph callable reuses static buffers, so one shared callable
                # would alias outputs across sites.
                can_share_in_process = (
                    eligible_for_dedup
                    and not inductor_config.cpp_wrapper
                    and not inductor_config.fx_wrapper
                    and not (
                        inductor_config.triton.cudagraphs
                        and not inductor_config.triton.cudagraph_trees
                    )
                )

                cache_key = (
                    _in_process_cache_key(submod, fake_inputs, node.target)
                    if can_share_in_process
                    else None
                )

                cached = (
                    compiled_cache.get(cache_key) if cache_key is not None else None
                )
                if cached is not None:
                    first_target, compiled_submod = cached
                    logger.info(
                        "Reusing compiled artifact from %s for submodule %s",
                        first_target,
                        node.target,
                    )
                else:
                    logger.info(
                        "Compiling submodule %s with inductor options: %s",
                        node.target,
                        inductor_options,
                    )
                    with torch.fx.traceback._set_regional_inductor_subgraph_name(
                        node.target
                    ):
                        compiled_fn = torch._inductor.standalone_compile(
                            submod,
                            fake_inputs,
                            dynamic_shapes="from_tracing_context",
                            aot=True,
                            donate_graph_module=True,
                        )
                    if not isinstance(compiled_fn, AOTCompiledArtifact):
                        raise AssertionError(
                            f"Expected AOTCompiledArtifact, got {type(compiled_fn)}"
                        )
                    # _dummy_wrapper is to make call_function happy
                    compiled_submod = _dummy_wrapper(compiled_fn)
                    if cache_key is not None:
                        compiled_cache[cache_key] = (node.target, compiled_submod)
            with gm.graph.inserting_after(node):
                new_node = gm.graph.call_function(
                    compiled_submod, args=node.args, kwargs=node.kwargs
                )
                new_node.meta = node.meta
                node.replace_all_uses_with(new_node)
                gm.graph.erase_node(node)
                del gm._modules[node.target]

    gm.recompile()
    return gm


def _needs_inductor_compile(node: torch.fx.Node) -> bool:
    return bool(
        node.op not in ("placeholder", "output")
        and hasattr(node, "meta")
        and node.meta.get("custom", None)
        and "compile_with_inductor" in node.meta["custom"]
    )


class _RegionScooper:
    """
    Scoops out the inductor marked regions. It does NOT compile them.
    """

    @staticmethod
    def scoop_regions(gm: torch.fx.GraphModule) -> torch.fx.GraphModule:
        from torch.fx.passes.utils.fuser_utils import fuse_by_partitions

        partitions = _propose_region_partitions(gm)
        if not partitions:
            logger.info("No inductor marked nodes found")
            return gm

        # TODO: fuse_by_partitions re-checks each partition for cycles with a walk
        # over the graph below it, O(partitions x nodes). These partitions are
        # cycle-free by construction, so a fuse_by_partitions option to skip the
        # check would remove that remaining cost.
        return fuse_by_partitions(
            gm,
            partitions,
            prefix="__marked_inductor_submod",
            always_return_tuple=True,
        )

    @staticmethod
    def recursively_scoop_regions(
        gm: torch.fx.GraphModule, _processed: set[int] | None = None
    ) -> torch.fx.GraphModule:
        if _processed is None:
            _processed = set()
        for node in gm.graph.find_nodes(op="get_attr"):
            if _needs_inductor_compile(node):
                # If the get_attr itself is marked for compile, the outer graph will
                # take care of it. If we don't do that, we end up with nested
                # regional inductor compiles that do not work well.
                continue
            submod = getattr(gm, node.target)
            # Track by id: multiple get_attr nodes may reference the same GraphModule
            if (
                isinstance(submod, torch.fx.GraphModule)
                and id(submod) not in _processed
            ):
                _processed.add(id(submod))
                _RegionScooper.recursively_scoop_regions(submod, _processed)

        return _RegionScooper.scoop_regions(gm)

    def __call__(self, gm: torch.fx.GraphModule) -> torch.fx.GraphModule:
        with torch.fx.traceback.preserve_node_meta(enable=False):
            return _RegionScooper.recursively_scoop_regions(gm)


def _propose_region_partitions(
    gm: torch.fx.GraphModule,
) -> list[dict[torch.fx.Node, int | None]]:
    """Split marked nodes into one-region partitions that fuse without a cycle.

    1. Level pass, from the output back: a node's level counts how often its paths
       to the output leave its region. Nodes of one region and one level form a
       group. Every edge between two groups goes to a lower level, so the groups
       never form a cycle.
    2. Merge pass: `_merge_independent_groups` joins two groups of one region when
       no path through other nodes links them.

    Example (R, S: region ids; m: an unmarked node):

        x -> a(R) -> m -> b(R) -> out     a: 1, m: 0, b: 0
        x -> c(R) ----------------> out    c: 0, joins b
        x -> d(R) -> e(S) --------> out    d: 1, joins a; e: 0
        partitions: [a, d], [b, c], [e]
    """
    # The region id is the optional "inductor_region" key of the compile_with_inductor
    # annotation. Without it, all marked nodes share one default region.
    default_region = object()
    region_index: dict[object, int] = {}
    region_of: dict[torch.fx.Node, int] = {}
    nodes = list(gm.graph.nodes)
    for node in nodes:
        if _needs_inductor_compile(node):
            compile_value = node.meta["custom"]["compile_with_inductor"]
            if isinstance(compile_value, dict) and "inductor_region" in compile_value:
                region_id = compile_value["inductor_region"]
            else:
                region_id = default_region
            region_of[node] = region_index.setdefault(region_id, len(region_index))
    if not region_of:
        return []

    # A node used only through constant-index getitems keeps them in its partition,
    # marked or not. Require len(user.all_input_nodes) == 1 so lifting a getitem's
    # level to its producer cannot place it above a separate Node index argument.
    producer_of: dict[torch.fx.Node, torch.fx.Node] = {}
    for node in nodes:
        if node.users and all(
            user.op == "call_function"
            and user.target is operator.getitem
            and len(user.all_input_nodes) == 1
            for user in node.users
        ):
            for user in node.users:
                if node in region_of:
                    region_of[user] = region_of[node]
                    producer_of[user] = node
                else:
                    region_of.pop(user, None)

    # Level pass. An edge into an unmarked node or another region adds 1.
    level: dict[torch.fx.Node, int] = {}
    for node in reversed(nodes):
        region = region_of.get(node)
        if region is None:
            level[node] = max((level[user] for user in node.users), default=-1)
        else:
            level[node] = max(
                (level[user] + (region_of.get(user) != region) for user in node.users),
                default=0,
            )
    for getitem_node, producer in producer_of.items():
        level[getitem_node] = level[producer]

    position = {node: index for index, node in enumerate(nodes)}
    groups_by_key: dict[tuple[int, int], list[torch.fx.Node]] = {}
    for node in nodes:
        if node in region_of:
            groups_by_key.setdefault((region_of[node], level[node]), []).append(node)
    # Higher level first is a topological order of the groups.
    keys = sorted(
        groups_by_key, key=lambda key: (-key[1], position[groups_by_key[key][0]])
    )
    groups = _merge_independent_groups(
        nodes=nodes,
        groups=[groups_by_key[key] for key in keys],
        group_regions=[key[0] for key in keys],
        level=level,
        position=position,
    )
    partitions = [sorted(group, key=position.__getitem__) for group in groups]
    partitions.sort(key=lambda partition: position[partition[0]])
    return [dict.fromkeys(partition) for partition in partitions]


def _merge_independent_groups(
    nodes: list[torch.fx.Node],
    groups: list[list[torch.fx.Node]],
    group_regions: list[int],
    level: dict[torch.fx.Node, int],
    position: dict[torch.fx.Node, int],
) -> list[list[torch.fx.Node]]:
    """Merge same-region groups while no path of 2+ edges joins them.

    The group graph contracts each group to one vertex and keeps the other nodes.
    Merging two groups makes a cycle exactly when such a path joins them; a direct
    edge is fine:

        A -> B                 merge
        A, B unrelated         merge
        A -> m -> B            keep apart (m: an unmarked node or another group)

    `groups` must be in topological order. Each candidate group gets one bit; the
    `upstream` bitsets (Python ints) hold the groups that reach it. The result is
    always cycle-free. Merging is greedy: a legal merge can occasionally be skipped
    when a group was far-upstream only through a group merged earlier. Bitset setup
    is O((V + E) x |C| / 64) and merges are O(merges x |C|^2 / 64), which stays
    small for the partition counts Inductor compiles.
    """
    groups_per_region = collections.Counter(group_regions)
    candidates = [
        index
        for index, region in enumerate(group_regions)
        if groups_per_region[region] > 1
    ]
    if not candidates:
        return groups

    bit: dict[int | torch.fx.Node, int] = {
        group: 1 << rank for rank, group in enumerate(candidates)
    }
    group_of = {node: index for index, group in enumerate(groups) for node in group}

    # Upstream sets over the group graph, in topological order. An unmarked node sits
    # between the levels of its producers and users, after its unmarked producers.
    def vertex_order(vertex: int | torch.fx.Node) -> tuple[int, int]:
        if isinstance(vertex, int):
            first = groups[vertex][0]
            return (-2 * level[first], position[first])
        return (-2 * level[vertex] - 1, position[vertex])

    vertices: list[int | torch.fx.Node] = list(range(len(groups)))
    vertices += [node for node in nodes if node not in group_of]
    vertices.sort(key=vertex_order)
    upstream: dict[int | torch.fx.Node, int] = {}
    far_upstream: dict[int, int] = {}
    for vertex in vertices:
        members = groups[vertex] if isinstance(vertex, int) else (vertex,)
        inputs = {
            group_of.get(input_node, input_node)
            for node in members
            for input_node in node.all_input_nodes
        }
        inputs.discard(vertex)
        far = 0
        near = 0
        for input_vertex in inputs:
            far |= upstream[input_vertex]
            near |= bit.get(input_vertex, 0)
        upstream[vertex] = far | near
        if isinstance(vertex, int) and vertex in bit:
            far_upstream[vertex] = far

    # Latest group first; try the nearest earlier group of its region first.
    region_mask: dict[int, int] = collections.defaultdict(int)
    for group in candidates:
        region_mask[group_regions[group]] |= bit[group]
    alive_mask = (1 << len(candidates)) - 1
    for group in reversed(candidates):
        if not alive_mask & bit[group]:
            continue
        options = (
            region_mask[group_regions[group]]
            & alive_mask
            & (bit[group] - 1)
            & ~far_upstream[group]
        )
        while options:
            other = candidates[options.bit_length() - 1]
            options ^= bit[other]
            # After earlier merges, `group` can reach an earlier group.
            if far_upstream[other] & bit[group]:
                continue

            # Merge `other` into `group`: whatever reached either now reaches both.
            # Only groups before `group` still need their bitsets.
            pair = bit[group] | bit[other]
            merged_upstream = (upstream[group] | upstream[other]) & ~pair
            for downstream in candidates[: bit[group].bit_length() - 1]:
                if downstream == other or not (
                    alive_mask & bit[downstream] and upstream[downstream] & pair
                ):
                    continue
                far_hit = far_upstream[downstream] & pair
                upstream[downstream] = (
                    upstream[downstream] & ~bit[other] | bit[group] | merged_upstream
                )
                far_upstream[downstream] = (
                    far_upstream[downstream] & ~bit[other]
                    | merged_upstream
                    | (bit[group] if far_hit else 0)
                )
            upstream[group] = merged_upstream
            far_upstream[group] = (far_upstream[group] | far_upstream[other]) & ~pair
            groups[group] += groups[other]
            alive_mask &= ~bit[other]
            options &= ~far_upstream[group]

    return [
        groups[index]
        for index in range(len(groups))
        if index not in bit or alive_mask & bit[index]
    ]


class _RegionCompiler:
    """
    Compiles the scooped out regions.
    """

    @staticmethod
    def compile_region(gm: torch.fx.GraphModule) -> torch.fx.GraphModule:
        from torch.fx.graph import _BoxedCodeGen

        gm = _compile_submod(gm, "__marked_inductor_submod")
        gm.graph.set_codegen(_BoxedCodeGen())
        gm.recompile()
        return gm

    @staticmethod
    def recursively_compile_regions(gm: torch.fx.GraphModule) -> torch.fx.GraphModule:
        # Find if the graph module has a scooped out region
        found_region = False
        for node in gm.graph.find_nodes(op="call_module"):
            submod = getattr(gm, node.target)
            if isinstance(submod, torch.fx.GraphModule):
                if node.target.startswith("__marked_inductor_submod"):
                    found_region = True

        # Recurse through the subgraphs
        for node in gm.graph.find_nodes(op="get_attr"):
            submod = getattr(gm, node.target)
            if isinstance(submod, torch.fx.GraphModule):
                _RegionCompiler.recursively_compile_regions(submod)

        if found_region:
            return _RegionCompiler.compile_region(gm)
        return gm

    def __call__(self, gm: torch.fx.GraphModule) -> torch.fx.GraphModule:
        with torch.fx.traceback.preserve_node_meta(enable=False):
            return _RegionCompiler.recursively_compile_regions(gm)


def _create_inductor_marked_regions(gm: torch.fx.GraphModule) -> torch.fx.GraphModule:
    with torch.fx.traceback.preserve_node_meta(enable=False):
        return _RegionScooper()(gm)


def _compile_inductor_marked_regions(gm: torch.fx.GraphModule) -> torch.fx.GraphModule:
    with torch.fx.traceback.preserve_node_meta(enable=False):
        return _RegionCompiler()(gm)


@compatibility(is_backward_compatible=False)
def regional_inductor(
    gm: torch.fx.GraphModule, *example_args: object
) -> torch.fx.GraphModule:
    """
    Scoops out inductor marked regions and compiles them with inductor.

    Inductor options should be provided via the annotation API::

        with fx_traceback.annotate(
            {
                "compile_with_inductor": {
                    "inductor_configs": {
                        "max_autotune": True,
                        "triton.cudagraphs": False,
                    }
                }
            }
        ):
            ...
    """

    # fuser utils create new nodes using create_proxy which retains the seq_nr
    # metadata and cause issues

    with torch.fx.traceback.preserve_node_meta(enable=False):
        gm = _create_inductor_marked_regions(gm)
        gm = _compile_inductor_marked_regions(gm)
        if torch._functorch.config.force_autograd_cache:
            from torch._inductor.output_code import RegionalOutputCode

            return RegionalOutputCode(gm)  # type: ignore[return-value]
        return gm
