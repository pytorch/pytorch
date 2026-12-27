import copy
import itertools
import logging
import secrets
import threading
import traceback
from collections import defaultdict
from collections.abc import Callable, Iterator, MutableMapping
from contextlib import contextmanager
from enum import Enum
from typing import Any, cast, Generic, Optional, ParamSpec, TypeVar, Union
from weakref import WeakKeyDictionary

import torch
from torch._utils_internal import signpost_event

from ._compatibility import compatibility
from .graph import Graph
from .graph_module import GraphModule
from .node import Node


_P = ParamSpec("_P")
_R = TypeVar("_R")
_T = TypeVar("_T")

log = logging.getLogger(__name__)

__all__ = [
    "annotate",
    "annotate_fn",
    "preserve_node_meta",
    "has_preserved_node_meta",
    "set_stack_trace",
    "set_grad_fn_seq_nr",
    "reset_grad_fn_seq_nr",
    "format_stack",
    "set_current_meta",
    "get_current_meta",
    "NodeSource",
    "NodeSourceAction",
    "get_graph_provenance_json",
    "set_current_replay_node",
    "get_current_replay_node",
]

_traceback_tls = threading.local()
# Note [FX traceback state in autograd]
# Python ``threading.local`` state is not carried into autograd engine workers,
# so preservation contexts publish their live state through this native TLS
# slot before autograd captures its GraphTask state. ThreadLocalPythonObjects
# copies share their Python object, so each NodeTask (or final-callback scope)
# must fork that object before exposing mutable state. ThreadLocalStateGuard
# discards the fork on exit and reinstalls the GraphTask snapshot for the next
# NodeTask. The AOT posthook's gradient-accumulation stack intentionally remains
# live through InputBuffer.add; metadata does not accumulate across NodeTasks.
_AUTOGRAD_ENGINE_STATE_KEY = "fx_traceback_autograd_engine_state"


def _copy_current_meta(meta: dict[str, Any]) -> dict[str, Any]:
    result = meta.copy()
    if "custom" in result:
        result["custom"] = copy.copy(result["custom"])
    return result


class _TracebackState:
    def __init__(
        self,
        current_meta: dict[str, Any],
        current_replay_node: Node | None,
        should_preserve_node_meta: bool,
        should_preserve_node_seq_nr: bool,
        graph_task_id: int = -1,
    ) -> None:
        self.current_meta = current_meta
        self.current_replay_node = current_replay_node
        self.should_preserve_node_meta = should_preserve_node_meta
        self.should_preserve_node_seq_nr = should_preserve_node_seq_nr
        self.graph_task_id = graph_task_id

    def copy(self) -> "_TracebackState":
        return _TracebackState(
            _copy_current_meta(self.current_meta),
            self.current_replay_node,
            self.should_preserve_node_meta,
            self.should_preserve_node_seq_nr,
            self.graph_task_id,
        )


def _get_python_state() -> _TracebackState:
    if not hasattr(_traceback_tls, "state"):
        _traceback_tls.state = _TracebackState({}, None, False, False)
    return cast(_TracebackState, _traceback_tls.state)


def _get_autograd_engine_state() -> _TracebackState | None:
    if torch._C._is_key_in_tls(_AUTOGRAD_ENGINE_STATE_KEY):
        return cast(
            _TracebackState,
            torch._C._get_obj_in_tls(_AUTOGRAD_ENGINE_STATE_KEY),
        )
    return None


def _get_current_state(*, mutable: bool = False) -> _TracebackState:
    graph_task_id = torch._C._current_graph_task_id()
    if graph_task_id == -1:
        return _get_python_state()

    state = _get_autograd_engine_state()
    if state is None:
        return _get_python_state()

    if mutable and state.graph_task_id != graph_task_id:
        # See Note [FX traceback state in autograd]. Do this lazily so hooks
        # registered before AOTAutograd's traceback prehook cannot mutate the
        # shared GraphTask snapshot.
        state = state.copy()
        state.graph_task_id = graph_task_id
        torch._C._stash_obj_in_tls(_AUTOGRAD_ENGINE_STATE_KEY, state)
    return state


class _ThreadLocalValue(Generic[_T]):
    def __init__(self, name: str) -> None:
        self._name = name

    def get(self) -> _T:
        return cast(_T, getattr(_get_current_state(), self._name))

    def set(self, value: _T) -> None:
        setattr(_get_current_state(mutable=True), self._name, value)

    def __bool__(self) -> bool:
        return bool(self.get())


_current_meta: _ThreadLocalValue[dict[str, Any]] = _ThreadLocalValue("current_meta")


class _ThreadLocalCurrentMeta(MutableMapping[str, Any]):
    def _dict(self) -> dict[str, Any]:
        # MutableMapping methods can expose or mutate nested values, so obtain
        # a NodeTask-private state before returning the backing dictionary.
        return _get_current_state(mutable=True).current_meta

    def __getitem__(self, key: str) -> Any:
        return self._dict()[key]

    def __setitem__(self, key: str, value: Any) -> None:
        self._dict()[key] = value

    def __delitem__(self, key: str) -> None:
        del self._dict()[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._dict())

    def __len__(self) -> int:
        return len(self._dict())

    def copy(self) -> dict[str, Any]:
        return self._dict().copy()

    def __repr__(self) -> str:
        return repr(self._dict())


current_meta: _ThreadLocalCurrentMeta = _ThreadLocalCurrentMeta()
current_replay_node: _ThreadLocalValue[Node | None] = _ThreadLocalValue(
    "current_replay_node"
)
# Thread-local holder for the optional name of the subgraph being compiled by a
# nested/regional inductor compile (e.g. a regional inductor scooped-out region
# or an invoke_subgraph submodule). Used to disambiguate trace_structured
# records emitted from sub-compiles within a single frame. Used for debugging
# only!
_regional_inductor_subgraph_name_tls = threading.local()
# Preserve the node meta fields in torch.fx.proxy._COPY_META_FIELDS
should_preserve_node_meta: _ThreadLocalValue[bool] = _ThreadLocalValue(
    "should_preserve_node_meta"
)
# Preserve the "seq_nr" node meta field
_should_preserve_node_seq_nr: _ThreadLocalValue[bool] = _ThreadLocalValue(
    "should_preserve_node_seq_nr"
)


@contextmanager
def _propagate_thread_local_state_for_autograd() -> Iterator[None]:
    previous_state = _get_autograd_engine_state()
    if previous_state is None:
        # Publish the caller's live object rather than a snapshot: metadata may
        # be updated after entering preserve_node_meta but before backward
        # constructs its GraphTask. NodeTasks copy it before mutable access.
        torch._C._stash_obj_in_tls(_AUTOGRAD_ENGINE_STATE_KEY, _get_python_state())
    try:
        yield
    finally:
        if previous_state is None:
            torch._C._remove_obj_from_tls(_AUTOGRAD_ENGINE_STATE_KEY)
        else:
            # Nested preservation may run reentrant autograd, which replaces
            # the slot temporarily. Restore the exact object owned by the
            # surrounding context.
            torch._C._stash_obj_in_tls(_AUTOGRAD_ENGINE_STATE_KEY, previous_state)


def _install_thread_local_state_for_autograd() -> None:
    # Force the NodeTask-private copy before the traceback prehook mutates it.
    _get_current_state(mutable=True)


GRADIENT_ACC_SPECIAL_STACK = (
    "Gradient addition node due to multiple use of tensor around:"
)
# =============================================================================
# FX Metadata Registry for Memory Profiler
# =============================================================================
# Global in-memory registry for FX metadata
# Maps module_name -> metadata dict containing lineno_map and node_metadata
_FX_METADATA_REGISTRY: dict[str, dict[str, Any]] = {}


def _register_fx_metadata(module_name: str, metadata: dict[str, Any]) -> None:
    """
    Register FX metadata in the global in-memory registry.

    This is called automatically during graph module compilation to store metadata
    for later use by memory profiler augmentation.

    Args:
        module_name: The module identifier (content-addressed filename)
        metadata: Metadata dict containing lineno_map, node_metadata, and source_code
    """
    # TODO: add logging to tlparse
    _FX_METADATA_REGISTRY[module_name] = metadata


@compatibility(is_backward_compatible=False)
class NodeSourceAction(Enum):
    """Enum representing the action taken to produce a node in provenance tracking."""

    CREATE = "create"
    REPLACE = "replace"


# id(graph) is reused once a graph is freed, so a NodeSource that outlives its
# graph can be mistaken for one from a later graph at the same address.
# graph_uid is never reused within a process. It starts at a random value because
# NodeSources are serialized with exported programs and read back elsewhere: that
# keeps separately started processes apart, though not a fork from its parent.
_graph_uids: WeakKeyDictionary[Graph, int] = WeakKeyDictionary()
_next_graph_uid = itertools.count(secrets.randbits(48))
_graph_uid_lock = threading.Lock()


def _graph_uid(graph: Graph) -> int:
    uid = _graph_uids.get(graph)
    if uid is None:
        # next() on a shared itertools.count is not guaranteed atomic without the GIL.
        with _graph_uid_lock:
            uid = _graph_uids.setdefault(graph, next(_next_graph_uid))
    return uid


@compatibility(is_backward_compatible=False)
class NodeSource:
    """
    NodeSource is a data structure that contains the provenance information of a node.
    If node `a` is created from node `b`, then `a.meta["from_node"]` may contain NodeSource(b).
    """

    class NodeInfo:
        def __init__(
            self, name: str, target: str, graph_id: int, graph_uid: int = -1
        ) -> None:
            self.name = name
            self.target = target
            self.graph_id = graph_id
            self.graph_uid = graph_uid

    pass_name: str
    action: list["NodeSourceAction"]
    from_node: list["NodeSource"]
    node_info: Optional["NodeInfo"]
    _dict: dict[str, Any] | None
    _action_string: str | None

    def __init__(
        self,
        node: Node | None,
        pass_name: str = "",
        action: Union["NodeSourceAction", list["NodeSourceAction"]] | None = None,
    ) -> None:
        self.pass_name = pass_name

        if action is None:
            action = []
        elif not isinstance(action, list):
            action = [action]
        for a in action:
            if not isinstance(a, NodeSourceAction):
                raise AssertionError(f"Expected NodeSourceAction, got {type(a)}")
        self.action = action
        if node:
            graph = node.graph
            self.node_info = self.NodeInfo(
                node.name, str(node.target), id(graph), _graph_uid(graph)
            )
            # NodeSource records are immutable after construction, so share them
            # while copying the outer list to preserve its snapshot semantics.
            self.from_node = list(node.meta.get("from_node", ()))
        else:
            self.node_info = None
            self.from_node = []

        # cache the action string and dict representation for performance.
        self._action_string: str | None = None
        self._dict: dict[str, Any] | None = None

    @property
    def name(self) -> str:
        return self.node_info.name if self.node_info else ""

    @property
    def target(self) -> str:
        return self.node_info.target if self.node_info else ""

    @property
    def graph_id(self) -> int:
        return self.node_info.graph_id if self.node_info else -1

    @property
    def graph_uid(self) -> int:
        return self.node_info.graph_uid if self.node_info else -1

    def __repr__(self) -> str:
        return self.print_readable()

    def _get_action_string(self) -> str:
        if self._action_string is None:
            self._action_string = "+".join([a.name.lower() for a in self.action])
        return self._action_string

    def print_readable(self, indent: int = 0) -> str:
        if indent > 9:
            return ""
        result = ""
        action_string = self._get_action_string()
        result += (
            " " * indent * 4
            + f"(name={self.name}, pass_name={self.pass_name}, action={action_string}, graph_id={self.graph_id})\n"
        )
        for item in self.from_node:
            result += item.print_readable(indent + 1)
        return result

    def to_dict(self) -> dict[str, Any]:
        if self._dict is None:
            # Convert the object to a dictionary
            action_string = self._get_action_string()
            self._dict = {
                "name": self.name,
                "target": self.target,
                "graph_id": self.graph_id,
                "graph_uid": self.graph_uid,
                "pass_name": self.pass_name,
                "action": action_string,
                "from_node": [node.to_dict() for node in self.from_node],
            }

        if self._dict is None:
            raise AssertionError("_dict is None after initialization")
        return self._dict

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, NodeSource):
            return False
        return self.to_dict() == other.to_dict()

    def __hash__(self) -> int:
        # Create a hash based on the dictionary representation
        # We need to convert the dict to a hashable form
        def _make_hashable(obj: Any) -> Any:
            if isinstance(obj, dict):
                return tuple(sorted((k, _make_hashable(v)) for k, v in obj.items()))
            elif isinstance(obj, list):
                return tuple(_make_hashable(item) for item in obj)
            else:
                return obj

        return hash(_make_hashable(self.to_dict()))

    @classmethod
    def _from_dict(cls, d: dict[str, Any] | None) -> Optional["NodeSource"]:
        """
        Recursively deserialize from_node metadata from dictionary data.
        It is used to deserialize the from_node field from serialized metadata.
        Please use constructor NodeSource(node, ...) to create a NodeSource object.
        """
        if d is None:
            return None

        if not isinstance(d, dict):
            raise AssertionError(f"Expected a dict, got {type(d)}")

        # Create a NodeSource object directly without going through the constructor
        # to avoid issues with graph ID and node creation
        node_source = NodeSource.__new__(NodeSource)

        # Reset the cached properties
        node_source._action_string = None
        node_source._dict = None

        # Set the basic attributes
        node_source.pass_name = d.get("pass_name", "")

        # Parse action string back to NodeSourceAction enum list
        action_str = d.get("action", "")
        actions = []
        if action_str:
            for action_name in action_str.split("+"):
                if action_name.upper() == "CREATE":
                    actions.append(NodeSourceAction.CREATE)
                elif action_name.upper() == "REPLACE":
                    actions.append(NodeSourceAction.REPLACE)
        node_source.action = actions

        # Create the NodeInfo object directly
        if "name" in d and "target" in d and "graph_id" in d:
            node_info = NodeSource.NodeInfo(
                d.get("name", ""),
                d.get("target", ""),
                d.get("graph_id", -1),
                d.get("graph_uid", -1),
            )
            node_source.node_info = node_info
        else:
            node_source.node_info = None

        # Recursively deserialize nested from_node
        if d.get("from_node", None) is not None:
            node_source.from_node = [
                result
                for fn in d.get("from_node", [])
                if (result := cls._from_dict(fn)) is not None
            ]
        else:
            node_source.from_node = []
        return node_source


@compatibility(is_backward_compatible=False)
@contextmanager
def preserve_node_meta(enable: bool = True) -> Iterator[None]:
    with _propagate_thread_local_state_for_autograd():
        saved_should_preserve_node_meta = should_preserve_node_meta.get()
        # Context managers that mutate nested metadata restore it themselves.
        saved_current_meta = current_meta.copy()
        try:
            should_preserve_node_meta.set(enable)
            yield
        finally:
            should_preserve_node_meta.set(saved_should_preserve_node_meta)
            _current_meta.set(saved_current_meta)


@contextmanager
def _preserve_node_seq_nr(preserve_seq_nr: bool = True) -> Iterator[None]:
    """
    Temporarily enables or disables the preservation of node.meta["seq_nr"] in the
    tracing context.
    """
    saved = _should_preserve_node_seq_nr.get()

    try:
        _should_preserve_node_seq_nr.set(preserve_seq_nr)
        yield
    finally:
        _should_preserve_node_seq_nr.set(saved)


@compatibility(is_backward_compatible=False)
def set_stack_trace(stack: list[str]) -> None:
    if should_preserve_node_meta.get():
        if stack:
            current_meta["stack_trace"] = "".join(stack)
        else:
            # when the stack is empty, we explicitly clear the stack_trace to avoid
            # propagating it to future node.
            current_meta.pop("stack_trace", None)


@compatibility(is_backward_compatible=False)
@contextmanager
def annotate(annotation_dict: dict[str, Any]) -> Iterator[None]:
    """
    Temporarily adds custom annotations to the current tracing context.
    The fx_node produced from this tracing context will have the
    custom annotations in node.metadata["custom"] field.

    This context manager allows you to insert arbitrary metadata into the PT2
    tracing system by updating the thread-local `current_meta["custom"]` dictionary.
    The annotations are automatically reverted after the context exits.

    Gradient accumulation nodes will not be annotated.

    This is intended for advanced users who need to attach additional metadata to the fx nodes
    (e.g., for debugging, analysis, or external tooling) during export tracing.

    Note:
        This API is **not backward compatible** and may evolve in future releases.

    Note:
        This API is not compatible with fx.symbolic_trace or jit.trace. It's intended
        to be used with PT2 family of tracers, e.g. torch.export and dynamo.

    Args:
        annotation_dict (dict): A dictionary of custom key-value pairs to inject
            into the FX trace metadata.

    Example:
        After exiting the context, custom annotations are removed.

        >>> with annotate({"source": "custom_pass", "tag": 42}):
        ...     pass  # Your computation here
    """

    has_custom = "custom" in current_meta
    old_custom = current_meta.get("custom", {})

    try:
        # Rebind instead of updating in place: a shallow copy of current_meta
        # (e.g. the one preserve_node_meta restores when Dynamo traces a frame
        # entered under an ambient annotation) shares the enclosing dict.
        current_meta["custom"] = {**old_custom, **annotation_dict}
        yield
    finally:
        if has_custom:
            current_meta["custom"] = old_custom
        else:
            del current_meta["custom"]


# Key under node.meta["custom"] used to carry the activation-checkpointing budget
# set by ``torch.autograd.graph.region_activation_memory_budget``. Shared by that
# writer and the reader below so the partitioner / AOTAutograd cache read it the
# same way.
MEMORY_BUDGET_ANNOTATION_KEY = "_region_activation_memory_budget"


@contextmanager
def _dynamo_region_activation_memory_budget(budget: float) -> Iterator[None]:
    with (
        annotate({MEMORY_BUDGET_ANNOTATION_KEY: budget}),
        preserve_node_meta(),
    ):
        yield


@contextmanager
def _dynamo_annotate(
    annotation_items: tuple[tuple[str, Any], ...],
) -> Iterator[None]:
    """Re-enter ``annotate`` in code Dynamo generates to resume after a graph break.

    The annotation is passed as a tuple of items so it can be embedded as a
    bytecode constant.
    """
    with annotate(dict(annotation_items)), preserve_node_meta():
        yield


def _get_memory_budget_annotation(node: Node) -> float | None:
    """
    Read the ``region_activation_memory_budget`` annotation off an FX node,
    returning ``None`` if absent. The value is written only by
    ``torch.autograd.graph.region_activation_memory_budget``, which validates it
    and stores a ``float``.
    """
    custom = node.meta.get("custom")
    if not isinstance(custom, dict):
        return None
    return custom.get(MEMORY_BUDGET_ANNOTATION_KEY)


@compatibility(is_backward_compatible=False)
def annotate_fn(
    annotation_dict: dict[str, Any],
) -> Callable[[Callable[_P, _R]], Callable[_P, _R]]:
    """
    A decorator that wraps a function with the annotate context manager.
    Use this when you want to annotate an entire function instead of a specific code block.

    Note:
        This API is **not backward compatible** and may evolve in future releases.

    Note:
        This API is not compatible with fx.symbolic_trace or jit.trace. It's intended
        to be used with PT2 family of tracers, e.g. torch.export and dynamo.

    Args:
        annotation_dict (dict): A dictionary of custom key-value pairs to inject
            into the FX trace metadata for all operations in the function.

    Example:
        All operations in my_function will have {"pp_stage": 1} in their metadata.

        >>> @annotate_fn({"pp_stage": 1})
        ... def my_function(x):
        ...     return x + 1
    """
    from functools import wraps

    from torch.fx.proxy import _register_stack_trace_anchor

    def decorator(func: Callable[_P, _R]) -> Callable[_P, _R]:
        # Register the wrapped function as a stack-trace anchor so make_fx
        # preserves its frame in node.meta["stack_trace"]. The user
        # explicitly opted into annotating this function, so its frame is a
        # meaningful attribution point even though it isn't an
        # ``nn.Module.forward``.
        _register_stack_trace_anchor(func)

        @wraps(func)
        # NB: Do not annotate with _P.args/_P.kwargs here. Dynamo guards on
        # the identity of ParamSpec annotation objects, causing guard failures.
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            with annotate(annotation_dict):
                return func(*args, **kwargs)

        return wrapper  # type: ignore[return-value]

    return decorator


@contextmanager
def _set_autograd_backward(enable: bool = True) -> Iterator[None]:
    had_autograd_backward = "autograd_backward" in current_meta
    old_autograd_backward = current_meta.get("autograd_backward", False)

    if enable:
        _mark_autograd_backward()
    try:
        yield
    finally:
        if had_autograd_backward:
            current_meta["autograd_backward"] = old_autograd_backward
        else:
            _reset_autograd_backward()


@compatibility(is_backward_compatible=False)
def _mark_autograd_backward() -> None:
    current_meta["autograd_backward"] = True


@compatibility(is_backward_compatible=False)
def _reset_autograd_backward() -> None:
    current_meta.pop("autograd_backward", None)


@compatibility(is_backward_compatible=False)
def set_grad_fn_seq_nr(seq_nr: int) -> None:
    if should_preserve_node_meta.get():
        # The seq_nr is captured by eager mode in the grad_fn during forward
        current_meta["grad_fn_seq_nr"] = current_meta.get("grad_fn_seq_nr", []) + [
            seq_nr
        ]
        current_meta["in_grad_fn"] = current_meta.get("in_grad_fn", 0) + 1


@compatibility(is_backward_compatible=False)
def reset_grad_fn_seq_nr() -> None:
    # NB: reset state properly, this would be helpful towards supporting
    #     reentrant autograd if we actually wanted to do that.
    if should_preserve_node_meta.get():
        current_level = current_meta.get("in_grad_fn", 0)
        if current_level <= 0:
            raise AssertionError(f"Expected current_level > 0, got {current_level}")
        if current_level == 1:
            del current_meta["in_grad_fn"]
            del current_meta["grad_fn_seq_nr"]
        else:
            current_meta["in_grad_fn"] = current_level - 1
            current_meta["grad_fn_seq_nr"] = current_meta["grad_fn_seq_nr"][:-1]


@compatibility(is_backward_compatible=False)
def format_stack() -> list[str]:
    if should_preserve_node_meta.get():
        return [current_meta.get("stack_trace", "")]
    else:
        # fallback to traceback.format_stack()
        return traceback.format_list(traceback.extract_stack()[:-1])


@compatibility(is_backward_compatible=False)
def has_preserved_node_meta() -> bool:
    return should_preserve_node_meta.get()


def _is_preserving_node_seq_nr() -> bool:
    return _should_preserve_node_seq_nr.get()


@compatibility(is_backward_compatible=False)
@contextmanager
def set_current_meta(node: Node, pass_name: str = "") -> Iterator[None]:
    if should_preserve_node_meta.get() and node.meta:
        saved_meta = get_current_meta()
        try:
            new_meta = node.meta.copy()

            # Update the "from_node" field in current_meta for provenance tracking.
            # Instead of appending, overwrite the "from_node" field because current_meta
            # will be assigned to the new node. The new NodeSource(node, ...) will
            # include the information from the previous current_meta["from_node"].
            new_meta["from_node"] = [
                NodeSource(node, pass_name, NodeSourceAction.CREATE)
            ]
            _current_meta.set(new_meta)
            yield
        finally:
            _current_meta.set(saved_meta)
    else:
        yield


@compatibility(is_backward_compatible=False)
def get_current_meta() -> dict[str, Any]:
    # Callers receive the mutable dictionary, not a read-only view.
    return _get_current_state(mutable=True).current_meta


def _get_current_annotation() -> dict[str, Any] | None:
    """Return a copy of the active ``annotate`` metadata, or None when empty."""
    custom = current_meta.get("custom")
    return dict(custom) if custom else None


@compatibility(is_backward_compatible=False)
@contextmanager
def set_current_replay_node(node: Node | None) -> Iterator[None]:
    """
    Set the current replay node. If `current_replay_node` is not None,
    then we're re-generating the `current_replay_node` in FunctionalTensorMode.
    """
    # See [Note] annotation for more details.
    saved_current_replay_node = current_replay_node.get()
    try:
        current_replay_node.set(node)
        yield
    finally:
        current_replay_node.set(saved_current_replay_node)


@compatibility(is_backward_compatible=False)
def get_current_replay_node() -> Node | None:
    """
    Get the current replay node
    """
    return current_replay_node.get()


@compatibility(is_backward_compatible=False)
@contextmanager
def _set_regional_inductor_subgraph_name(name: str | None) -> Iterator[None]:
    """
    Set the name of the subgraph currently being sub-compiled by regional
    inductor (a scooped-out region or an invoke_subgraph submodule). Used to
    tag trace_structured records so artifacts emitted from different
    sub-compiles within the same frame can be distinguished.
    """
    saved = getattr(_regional_inductor_subgraph_name_tls, "value", None)
    try:
        _regional_inductor_subgraph_name_tls.value = name
        yield
    finally:
        _regional_inductor_subgraph_name_tls.value = saved


@compatibility(is_backward_compatible=False)
def _get_regional_inductor_subgraph_name() -> str | None:
    """
    Get the name of the subgraph currently being sub-compiled by regional
    inductor, or None.
    """
    return getattr(_regional_inductor_subgraph_name_tls, "value", None)


@compatibility(is_backward_compatible=False)
def get_graph_provenance_json(graph: Graph) -> dict[str, Any]:
    """
    Given an fx.Graph, return a json that contains the provenance information of each node.
    """
    try:
        provenance_tracking_json = {}
        for node in graph.nodes:
            if node.op == "call_function":
                provenance_tracking_json[node.name] = (
                    [source.to_dict() for source in node.meta["from_node"]]
                    if "from_node" in node.meta
                    else []
                )
        return provenance_tracking_json
    except Exception as e:
        # Since this is just debugging, it should never interfere with regular
        # program execution, so we use this try-except to guard against any error
        signpost_event(
            "inductor",
            "provenance_tracking_error",
            {
                "function": "get_graph_provenance_json",
                "error_msg": str(e),
                "stack_trace": traceback.format_exc(),
            },
        )
        return {}


def _get_custom_metadata(gm: GraphModule) -> str:
    if not isinstance(gm, GraphModule):
        raise AssertionError(f"Expected GraphModule, got {type(gm)}")

    def helper(gm: GraphModule) -> list[Any]:
        custom_metadata = []
        for node in gm.graph.nodes:
            if hasattr(node, "meta") and node.meta.get("custom", None):
                custom_metadata.append((node.op, node.name, node.meta["custom"]))
            if node.op == "get_attr" and isinstance(
                getattr(gm, node.target), GraphModule
            ):
                custom_metadata.append(
                    # pyrefly: ignore[bad-argument-type]
                    helper(getattr(gm, node.target))
                )
        return custom_metadata

    return "\n".join(str(x) for x in helper(gm))


def _get_ordered_seq_nr_groups(
    gm: GraphModule | list[GraphModule],
) -> list[list[str]]:
    """
    Group call_function nodes by seq_nr, order by seq_nr value,
    and return a list of lists of node names (sorted alphabetically).

    Args:
        gm: A single GraphModule or a list of GraphModules to process.
            When a list is provided, nodes from all graphs are grouped together.

    Returns:
        A list of lists, where each inner list contains node names that share the same seq_nr,
        sorted alphabetically. The outer list is ordered by seq_nr value.
    """
    # Normalize input to a list
    if isinstance(gm, GraphModule):
        gms = [gm]
    else:
        gms = gm

    seq_nr_dict: dict[int, list[str]] = defaultdict(list)
    for graph_module in gms:
        for node in graph_module.graph.nodes:
            if node.op == "call_function":
                seq_nr = node.meta.get("seq_nr")
                if seq_nr is not None:
                    seq_nr_dict[seq_nr].append(node.name)
    # Sort by seq_nr and return list of sorted lists
    return [sorted(seq_nr_dict[k]) for k in sorted(seq_nr_dict.keys())]
