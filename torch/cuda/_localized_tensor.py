"""Locality-domain-aware tensor subclass and the public ``localize`` helper.

The public API surface is just :func:`localize`, which walks an
``nn.Module`` and replaces the parameters of every localizable layer --
an ``nn.Linear``'s weight and bias, by default -- with a tensor subclass
that splits along ``dim 0`` across the device's CUDA locality domains.
Forward calls on the layer then run the op as parallel branches on
green-context-backed streams that occupy disjoint SM partitions.

Which ops (and which layers) qualify is entirely a matter of what is in
the ``_LOCALIZABLE_OPS`` registry; see :func:`_register_localizable_op`.

Typical use::

    model = MyModel().cuda()
    with torch.inference_mode():
        torch.cuda.localize(model)  # rewrites Linears in place
        # or:
        model = torch.cuda.localize(MyModel().cuda())

The tensor subclass (:class:`_LocalizedTensor`) and the per-device
handle (:class:`_LocalizationContext`) are internal -- callers should
not need them.
"""

from __future__ import annotations

import copyreg
import os
import threading
import warnings
import weakref
from typing import Any, NamedTuple, TYPE_CHECKING

import torch
from torch.cuda import green_contexts
from torch.cuda.memory import _LocalizationMemPool, LocalizedAllocator, MemPool


# torch.nn is imported lazily inside the functions that need it; importing it
# at module top level triggers a circular import via torch.cuda's place in
# torch/__init__.py.
if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    import torch.nn as nn

__all__ = ["localize"]


_WARNED_MESSAGES: set[str] = set()


def _warn_once(message: str, stacklevel: int = 1) -> None:
    if message in _WARNED_MESSAGES:
        return
    _WARNED_MESSAGES.add(message)
    warnings.warn(message, stacklevel=stacklevel + 1)


# ---------------------------------------------------------------------------
# Per-device execution resources and per-localize memory pools.
# ---------------------------------------------------------------------------


class _LocalizationThread(threading.local):
    # Dynamo guards this per-thread flag on cache hits, including graph replay.
    is_owner = False


_thread = _LocalizationThread()
_owner_lock = threading.Lock()
_owner_claimed = False


def _check_thread() -> None:
    if not _thread.is_owner:
        raise RuntimeError(
            "CUDA localization requires a single host thread per process. "
            "Call torch.cuda.localize() and run all localized models on the same thread."
        )


class _LocalizationContext:
    """Process-lived green contexts and one fixed stream per device domain."""

    def __init__(self, green_contexts: Sequence[Any], device: int) -> None:
        self.green_contexts = green_contexts
        self.device = device
        # The caching allocator reuses blocks on their allocation stream.
        self.streams = tuple(gc.Stream() for gc in green_contexts)

    @property
    def num_partitions(self) -> int:
        return len(self.green_contexts)

    @staticmethod
    def for_device(device: int | None = None) -> _LocalizationContext:
        """Return the cached ``_LocalizationContext`` for ``device``,
        creating it lazily on first call.

        If ``device`` is ``None``, the current device is used.

        Raises ``RuntimeError`` if green-context localization is
        unsupported on this device (requires CUDA 13.4+, and
        num_locality_domains >= 2).
        """
        if device is None:
            device = torch.cuda.current_device()
        cached = _LOCALIZATION_CONTEXT_CACHE.get(device)
        if cached is not None:
            return cached

        if not green_contexts.is_localization_supported(device):
            raise RuntimeError(
                f"CUDA device {device} does not support green-context "
                "localization (requires CUDA 13.4+ and "
                "num_locality_domains >= 2)."
            )

        num_domains = green_contexts.get_num_locality_domains(device)
        gcs = green_contexts.GreenContext.split(
            locality_domain_ids=tuple(range(num_domains)), device_id=device
        )
        ctx = _LocalizationContext(gcs, device)
        _LOCALIZATION_CONTEXT_CACHE[device] = ctx
        return ctx


_LOCALIZATION_CONTEXT_CACHE: dict[int, _LocalizationContext] = {}


class _LocalizationPools:
    """Pools shared by parameters localized together on one device."""

    def __init__(self, ctx: _LocalizationContext) -> None:
        self.ctx = ctx
        # Native pools bind to the current device, independently of the allocator.
        with torch.cuda.device(ctx.device):
            self.mempools = tuple(
                _LocalizationMemPool(i) for i in range(ctx.num_partitions)
            )
            self.weight_pools = tuple(
                MemPool(LocalizedAllocator(i, device=ctx.device).allocator())
                for i in range(ctx.num_partitions)
            )


# ---------------------------------------------------------------------------
# Localizable-op registry.
# ---------------------------------------------------------------------------
#
# Downstream libraries register their linear-shaped custom ops here so
# :class:`_LocalizedTensor`'s dispatch override knows how to split them
# across the locality-domain branches.  Two argument categories per op:
#
#   - ``localized_args``: arg positions that are pre-localized; each is
#     expected to be a :class:`_LocalizedTensor` (or ``None``) and the
#     dispatch reads its halves directly.  Typically the weight and an
#     optional bias.
#
#   - everything else: passed through unchanged to each branch.
#
# Positions index the op's full signature, so a caller may pass any of them
# positionally or by keyword: ``arg_names`` maps a position to its keyword.
# A position the caller omitted entirely reads as ``None`` and stays omitted
# in the per-branch call, so the op's own default applies.


class _LocalizableOpMeta(NamedTuple):
    localized_args: tuple[int, ...]
    # Signature order, for finding args the caller passed by keyword.  Empty
    # when the op has no schema to read them from and none were supplied, in
    # which case only positional args can be localized.
    arg_names: tuple[str, ...]
    # The nn.Module whose stock forward calls this op, when there is one.
    # localize() walks a module tree for these to find the layers to rewrite.
    module_type: type[nn.Module] | None


_LOCALIZABLE_OPS: dict[Any, _LocalizableOpMeta] = {}


def _register_localizable_op(
    op: Any,
    *,
    localized_args: Sequence[int],
    arg_names: Sequence[str] | None = None,
    module_type: type[nn.Module] | None = None,
) -> None:
    """Register ``op`` as localizable.

    When :class:`_LocalizedTensor`'s dispatch fires on ``op``, the framework
    reads halves from each ``localized_args`` position, passes everything
    else through unchanged, runs ``op(*per_branch_args, **kwargs)`` on the
    branch's green-context-backed stream, and concatenates outputs.

    .. note::
        Branch outputs are always concatenated along dimension -1; the
        concatenation dimension is not currently configurable.

    Args:
        op: the ``OpOverload`` to register, e.g.
            ``torch.ops.aten.linear.default``.
        localized_args: positions of args that are pre-localized into
            ``_LocalizedTensor`` halves (typically weight, bias).
        arg_names: the op's parameter names, in signature order, so args
            passed by keyword can be matched to the positions above.
            Defaults to the names in ``op``'s schema; pass explicitly for
            ops that have none (plain Python or builtin callables).
        module_type: the ``nn.Module`` whose stock ``forward`` calls
            ``op``.  When given, :func:`localize` rewrites the parameters
            named by ``localized_args`` on every such module it walks.

    Re-registering an op overwrites the previous metadata.
    """
    if op in _LOCALIZABLE_OPS:
        warnings.warn(
            f"Overwriting existing localization details on {str(op)}", stacklevel=2
        )
    if arg_names is None:
        schema = getattr(op, "_schema", None)
        arg_names = () if schema is None else tuple(a.name for a in schema.arguments)
    # localize() rewrites a module's parameters by name, so a module_type is
    # only usable if every localized position has one.
    if module_type is not None and any(i >= len(arg_names) for i in localized_args):
        raise ValueError(
            f"{op} registers module_type={module_type.__name__} but its "
            f"localized_args {tuple(localized_args)} are not all named by "
            f"arg_names={tuple(arg_names)}; pass arg_names explicitly."
        )
    _LOCALIZABLE_OPS[op] = _LocalizableOpMeta(
        localized_args=tuple(localized_args),
        arg_names=tuple(arg_names),
        module_type=module_type,
    )


class _LocalizedTensor(torch.Tensor):
    """Tensor subclass that splits a weight across CUDA locality domains.

    The halves are plain ``torch.Tensor`` objects allocated in different
    ``MemPool``s. ``__torch_function__`` runs the ops registered
    in :data:`_LOCALIZABLE_OPS` as parallel branches on green-context-backed
    streams and concatenates the results.
    """

    @staticmethod
    def __new__(  # noqa: PYI034
        cls,
        halves: Sequence[torch.Tensor],
        pools: _LocalizationPools,
    ) -> _LocalizedTensor:
        ctx = pools.ctx
        if len(halves) != ctx.num_partitions:
            raise ValueError(
                f"halves length ({len(halves)}) must match ctx.num_partitions "
                f"({ctx.num_partitions})"
            )
        if len(halves) != 2:
            raise NotImplementedError(
                f"_LocalizedTensor currently supports exactly 2 halves; got {len(halves)}"
            )
        h0, h1 = halves
        if h0.shape != h1.shape or h0.dtype != h1.dtype or h0.device != h1.device:
            raise ValueError(
                "all halves must have matching shape, dtype, and device; "
                f"got {[(tuple(h.shape), h.dtype, h.device) for h in halves]}"
            )
        # Compose the logical full shape from any-rank halves: halves are
        # stacked along dim 0 (out-features for a weight; bias is also
        # split along dim 0 since it's 1-D).
        full_shape = list(h0.shape)
        full_shape[0] = full_shape[0] * len(halves)
        return torch.Tensor._make_wrapper_subclass(
            cls,
            tuple(full_shape),
            dtype=h0.dtype,
            device=h0.device,
            layout=h0.layout,
            requires_grad=h0.requires_grad,
        )

    def __init__(
        self,
        halves: Sequence[torch.Tensor],
        pools: _LocalizationPools,
    ) -> None:
        self._half0 = halves[0]
        self._half1 = halves[1]
        self._pools = pools
        self._ctx = pools.ctx
        self._default_event = torch.cuda.Event()
        self._branch_events = tuple(torch.cuda.Event() for _ in self._ctx.streams)

    def __reduce_ex__(self, proto):
        raise NotImplementedError(
            "Cannot serialize localized tensors. Save the model before calling "
            "torch.cuda.localize()."
        )

    def __deepcopy__(self, memo):
        raise NotImplementedError(
            "Cannot deep copy localized tensors. Copy the model before calling "
            "torch.cuda.localize()."
        )

    @property
    def _halves(self) -> tuple[torch.Tensor, ...]:
        # The halves ordered for iteration.  A property (not a stored tuple)
        # so it tracks _half0 / _half1 across swap_tensors, which rewrites
        # only the instance __dict__ entries.
        return (self._half0, self._half1)

    @property
    def _streams(self) -> tuple[torch.cuda.Stream, ...]:
        return self._ctx.streams

    # ``__torch_function__`` runs before aten decomposition, which is where
    # we want to intercept ``linear``: ``aten.linear`` is decomposed to
    # ``aten.t`` + ``aten.mm`` early in the dispatch chain, so by the time
    # ``__torch_dispatch__`` runs, the ``linear`` op we want to override is
    # already gone.  Every localizable op -- the built-in ``F.linear`` as much as a
    # downstream custom op -- arrives here as ``func`` and is looked up in
    # ``_LOCALIZABLE_OPS``, which :func:`localize` populates before it can
    # hand out a _LocalizedTensor.
    @classmethod
    def __torch_function__(
        cls,
        func: Callable[..., Any],
        types: Iterable[type],
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        kwargs = kwargs or {}

        # Registered op: look up positions and dispatch per-branch.
        meta = _LOCALIZABLE_OPS.get(func)
        if meta is not None:
            return cls._localized_dispatch(func, args, kwargs, meta)

        # Anything else: drop the _LocalizedTensor torch_function hook and
        # let normal dispatch handle the call.  __torch_dispatch__ will
        # still fire on aten ops that touch a _LocalizedTensor.
        with torch._C.DisableTorchFunctionSubclass():
            return func(*args, **kwargs)

    # ``__torch_dispatch__`` handles the lower-level ops that still touch a
    # _LocalizedTensor: ``detach`` (preserved subclass type) and the slow-path
    # fallback that reifies by concatenation. Pointwise tails consume the
    # concatenated output; this subclass does not move them to branch streams.
    @classmethod
    # pyrefly: ignore [bad-override]
    def __torch_dispatch__(
        cls,
        op: Any,
        types: Iterable[type],
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        kwargs = kwargs or {}

        # detach must return the same subclass type so nn.Parameter() can
        # wrap a _LocalizedTensor without triggering its "detach() returned
        # the wrong type" check.  Like any fresh localized tensor, the result
        # gets its own events.
        if op is torch.ops.aten.detach.default:
            (inp,) = args
            halves = tuple(h.detach() for h in inp._halves)
            return _LocalizedTensor(halves, inp._pools)

        for i, schema_arg in enumerate(op._schema.arguments):
            alias_info = schema_arg.alias_info
            if alias_info is not None and alias_info.is_write:
                value = args[i] if i < len(args) else kwargs.get(schema_arg.name)
                if any(
                    isinstance(t, _LocalizedTensor)
                    for t in (value if isinstance(value, (list, tuple)) else (value,))
                ):
                    raise NotImplementedError(
                        f"{op} would modify a localized tensor in place, which is "
                        "not supported: the write would only reach a temporary "
                        "copy and be silently dropped. Load or modify weights "
                        "before calling torch.cuda.localize()."
                    )

        # Slow path: reify each _LocalizedTensor by concatenating its halves and
        # re-dispatch on plain tensors.  We intentionally walk args manually
        # (not via tree_map) because pytree treats _LocalizedTensor as a node
        # and would re-wrap the result, causing infinite recursion through the
        # dispatch.
        def reify(t: Any) -> Any:
            if isinstance(t, _LocalizedTensor):
                _check_thread()
                return torch.cat(t._halves, dim=0)
            if isinstance(t, (list, tuple)):
                return type(t)(reify(x) for x in t)
            return t

        new_args = tuple(reify(a) for a in args)
        new_kwargs = {k: reify(v) for k, v in kwargs.items()}
        return op(*new_args, **new_kwargs)

    # -- per-op implementations ---------------------------------------------

    @classmethod
    def _localized_dispatch(
        cls,
        func: Any,
        args: tuple[Any, ...],
        kwargs: dict,
        meta: _LocalizableOpMeta,
    ) -> torch.Tensor:
        """Run ``func(*args, **kwargs)`` as parallel branch dispatches.

        Per-branch handling of each registered position, whether the caller
        passed it positionally or by keyword:
          - ``localized_args``: must be ``None`` or a ``_LocalizedTensor``;
            the matching half is substituted.
          - everything else: passed through unchanged.

        A registered position the caller omitted reads as ``None`` and is
        left out of the per-branch call, so the op's own default applies.

        Output halves are concatenated along ``dim -1``.
        """
        _check_thread()
        localized_args = meta.localized_args

        # How the caller passed each registered position: by keyword (the
        # name), or positionally (None, meaning args[i]).  A position the
        # caller omitted is absent from the map.  Reads and the per-branch
        # write-back both go through this, so a value the caller passed by
        # keyword is handed back to the branch under that same keyword
        # rather than appended at a positional index someone else owns.
        keyword_of: dict[int, str | None] = {}
        for i in localized_args:
            if i < len(args):
                keyword_of[i] = None
            elif i < len(meta.arg_names) and meta.arg_names[i] in kwargs:
                keyword_of[i] = meta.arg_names[i]

        def value_of(i: int) -> Any:
            if i not in keyword_of:
                return None
            keyword = keyword_of[i]
            return args[i] if keyword is None else kwargs[keyword]

        # Find the primary _LocalizedTensor (first non-None entry in
        # ``localized_args``) to pull context, streams, and events from.
        primary: _LocalizedTensor | None = None
        for i in localized_args:
            v = value_of(i)
            if isinstance(v, _LocalizedTensor):
                primary = v
                break
        if primary is None:
            raise NotImplementedError(
                f"{func} only accepts localized tensors as its weight and bias "
                f"arguments (positions {localized_args}); got one in another "
                "position."
            )

        n_branches = len(primary._halves)

        # Pre-collect per-branch values for each localized position.
        localized_halves: dict[int, list[torch.Tensor | None]] = {}
        for i in localized_args:
            v = value_of(i)
            if v is None:
                localized_halves[i] = [None] * n_branches
                continue
            if not isinstance(v, _LocalizedTensor):
                raise TypeError(
                    f"{func} arg {i} must be None or a _LocalizedTensor; got "
                    f"{type(v).__name__}.  Use torch.cuda.localize(module) to "
                    "rewrite paired tensors (weight and bias) together."
                )
            if v._ctx is not primary._ctx:
                raise ValueError(
                    f"{func} got localized tensors on different devices: "
                    f"{v.device} and {primary.device}."
                )
            localized_halves[i] = list(v._halves)

        if not torch.compiler.is_compiling():
            with torch.cuda.device(primary._ctx.device):
                _check_cuda_graph_capture()
        caller_stream = torch.cuda.current_stream(primary._ctx.device)

        # Mark non-localized inputs as ready on the calling stream so each
        # branch can wait on this event before reading them.
        primary._default_event.record(caller_stream)

        outputs: list[torch.Tensor] = []
        completed = 0
        try:
            for b in range(n_branches):
                stream = primary._streams[b]
                evt = primary._branch_events[b]

                # Substitute this branch's values back into whichever of args or
                # kwargs the caller passed them in.
                per_branch_args = list(args)
                per_branch_kwargs = dict(kwargs)
                for i, per_branch in localized_halves.items():
                    if i not in keyword_of:
                        continue
                    keyword = keyword_of[i]
                    if keyword is None:
                        per_branch_args[i] = per_branch[b]
                    else:
                        per_branch_kwargs[keyword] = per_branch[b]

                with torch.cuda.stream(stream):
                    stream.wait_event(primary._default_event)
                    try:
                        with (
                            torch.fx.traceback.annotate({"localization": True}),
                            torch.cuda.use_mem_pool(
                                primary._pools.mempools[b], device=primary._ctx.device
                            ),
                        ):
                            h = func(*per_branch_args, **per_branch_kwargs)
                    finally:
                        evt.record(stream)
                        completed += 1
                outputs.append(h)
        finally:
            # Join queued branch work even when a branch raises.
            for evt in primary._branch_events[:completed]:
                caller_stream.wait_event(evt)
        try:
            return torch.cat(outputs, dim=-1)
        finally:
            # Order branch-buffer reuse after the caller has consumed the outputs.
            for stream in primary._streams:
                stream.wait_stream(caller_stream)


def _check_cuda_graph_capture() -> None:
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "torch.cuda.localize does not support CUDA graph capture. "
            "Localize modules and run localized forwards outside capture."
        )


def _localization_supported_or_warn(device: int) -> bool:
    """True if ``device`` supports green-context localization; otherwise
    warn (once per process per device) and return False so
    :func:`localize` can skip the parameter instead of raising."""
    if green_contexts.is_localization_supported(device):
        return True
    _warn_once(
        f"CUDA device {device} does not support green-context "
        "localization (requires a CUDA 13.4+ driver and hardware with "
        ">= 2 locality domains); skipping localization.",
        stacklevel=3,
    )
    return False


def _localize_tensor(
    tensor: torch.Tensor, pools: _LocalizationPools
) -> _LocalizedTensor:
    """Split ``tensor`` along ``dim 0`` into one half per locality domain of
    its own device, each copied into that domain's weight pool.

    :func:`localize` has already checked that ``tensor.shape[0]`` is
    divisible by the domain count.
    """
    ctx = pools.ctx

    # Slice the source and copy each piece into the matching mempool so
    # the half lives in the locality-domain-local HBM the matmul will
    # read from.
    slices = list(torch.tensor_split(tensor, ctx.num_partitions, dim=0))
    halves: list[torch.Tensor] = []
    for slice_, pool in zip(slices, pools.weight_pools):
        with torch.cuda.use_mem_pool(pool, device=ctx.device):
            half = torch.empty_like(slice_)
        half.copy_(slice_)
        halves.append(half)

    return _LocalizedTensor(halves, pools)


def _validate_swap(p: torch.Tensor) -> None:
    # Mirror swap_tensors without swapping or installing its backward pre-hook.
    if weakref.getweakrefs(p):
        raise RuntimeError("localize() cannot swap a parameter with a weakref.")
    slots = set(copyreg._slotnames(type(p)))  # type: ignore[attr-defined]
    if slots != set(copyreg._slotnames(_LocalizedTensor)):  # type: ignore[attr-defined]
        raise RuntimeError(
            "localize() cannot swap a parameter with incompatible slots."
        )

    count = p._use_count()
    if count == 1:
        return
    if count == 2 and p.is_leaf and p.requires_grad and not p.is_inference():
        with torch.inference_mode(False):
            # Keep the edge alive: a newly created AccumulateGrad raises the
            # count to three, so the original second owner was something else.
            _edge = torch.autograd.graph.get_gradient_edge(p)
            if p._use_count() == 2:
                return
    raise RuntimeError(
        f"localize() cannot swap a parameter with use count {count}. "
        "Release outstanding views or other tensor references first."
    )


def _register_default_localizable_ops() -> None:
    """Register the built-in localizable ops.

    ``F.linear`` is what ``nn.Linear.forward`` calls and is therefore the
    op that drives eager localization. Its ATen counterpart,
    ``aten.linear``, is also registered. Both take ``(input, weight, bias)``.

    Called lazily rather than at import time because ``torch.ops`` is not
    yet populated when ``torch.cuda.__init__`` pulls this module in.
    Idempotent: skips ops already registered.
    """
    import torch.nn as nn

    # F.linear is a builtin with no introspectable signature, so its
    # parameter names have to be spelled out for keyword matching.
    if torch.nn.functional.linear not in _LOCALIZABLE_OPS:
        _register_localizable_op(
            torch.nn.functional.linear,
            localized_args=(1, 2),
            arg_names=("input", "weight", "bias"),
            module_type=nn.Linear,
        )
    if torch.ops.aten.linear.default not in _LOCALIZABLE_OPS:
        _register_localizable_op(torch.ops.aten.linear.default, localized_args=(1, 2))


def localize(
    module: nn.Module,
    *,
    filter_fn: Callable[[nn.Module, str], bool] | None = None,
    mark_static_halves: bool = True,
) -> nn.Module:
    r"""Localize selected layers in ``module``'s tree (recursive, in place).

    Description:

    * A layer is localizable if its type is registered as the ``module_type`` of
      a localizable op (see :func:`_register_localizable_op`). By default only
      :class:`torch.nn.Linear` is registered, through ``F.linear``.
    * For each selected layer, the parameters named by the
      op's ``localized_args`` (``.weight`` and ``.bias`` for a linear) are
      replaced with a tensor subclass that splits along ``dim 0`` across the
      device's locality domains.
    * Forward calls on the layer then run the op as parallel branches on
      green-context-backed streams that occupy disjoint SM partitions, with the
      split parameters pre-placed into matching locality-domain mempools.
    * Each localized parameter's ``dim 0`` must be divisible by the device's
      locality-domain count (see
      :func:`torch.cuda.green_contexts.get_num_locality_domains`); currently
      only two domains are supported.
    * Parameters are swapped in place with :func:`torch.utils.swap_tensors`,
      which exchanges the contents of the old and new parameter objects while
      keeping the old object's identity. The original ``nn.Parameter`` object
      therefore becomes the localized parameter, so references taken before
      the call (``w = model.fc.weight``) and tied parameters
      (``head.weight = embed.weight``) need no update.
    * If an :class:`~torch.nn.Embedding` shares a weight with a localized
      linear layer, each embedding lookup reconstructs the full weight by
      concatenating its parts. This can cause a graph break in
      :func:`torch.compile`, which fails with ``fullgraph=True``. To keep the
      shared weight unlocalized, exclude the linear layer with ``filter_fn``.
    * Unregistered module types, and registered ones that are already
      localized, are left alone. A layer that overrides the registered
      ``forward`` on its class or instance is skipped with a warning.
      If a parameter that would be localized is shared with such a layer or
      one excluded by ``filter_fn``, localization raises a :class:`ValueError`
      before swapping any parameters.
    * CPU parameters are skipped with a warning once per process. Move
      layers to CUDA before calling :func:`localize` to localize them.
    * If a parameter's CUDA device does not support green-context localization
      (hardware without locality domains, or a driver older than CUDA 13.4),
      the parameter is left untouched and a warning is emitted once per
      process; the module keeps working unlocalized.
    * The same ``module`` object is returned for chaining.

    .. note::
        Restrictions and caveats:

        * **Inference only.** Localization and subsequent forward calls must
          run inside :func:`torch.inference_mode`. Calling :func:`localize`
          outside inference mode raises a :class:`RuntimeError`.
          The fork/join does not support backward.
        * **Parameter types.** Initialize lazy modules with a forward pass
          before localization. DTensor parameters are unsupported.
        * **Existing gradients.** If any parameter selected for localization
          has a non-None ``.grad``, :func:`localize` raises a :class:`RuntimeError`
          before replacing any parameters. If the gradients are no longer
          needed, call ``module.zero_grad(set_to_none=True)`` first.
        * **Registered parameters only.** Remove parametrizations and hooks
          that regenerate weights (such as pruning or legacy spectral norm)
          before calling :func:`localize`.
        * **Parameter swaps.** Release weak references and views of target
          parameters before localization. Incompatible slots and unsupported
          tensor use counts also prevent swapping. Localization modifies the
          module in place and does not roll back completed swaps. If an
          allocation fails during conversion, the module may be partially
          localized. Discard it and recreate it before retrying.
        * **Single-threaded.** The first call to :func:`localize` binds
          localization to that host thread for the lifetime of the process.
          This includes calls that skip all parameters or fail parameter validation.
          Calls to :func:`localize` and localized forward passes from other
          threads raise a :class:`RuntimeError`, even on different devices.
          Different caller streams share one branch stream per domain, so
          a slow call can delay later calls.
        * **Manual capture.** Localizing CUDA parameters or running a localized
          eager forward during manual CUDA graph capture raises a :class:`RuntimeError`.
        * **Read-only parameters.** Finish all weight changes (loading
          checkpoints, initialization, dtype/device conversion) and all saving
          or copying *before* calling :func:`localize`. After localization:

          * Writing to the parameter itself (``copy_``, ``load_state_dict``,
            ``nn.init``, optimizer steps, ``out=``) raises an error.
          * Writing through a view or slice (``w[:5].zero_()``,
            ``w.t().add_(1)``) does NOT raise, but has no effect. Unlike a
            normal tensor, a view of a localized parameter is not a view: it
            is a temporary copy, so the write lands on the copy and is
            discarded.
          * ``.to()``, ``.half()``, :func:`torch.save`, :func:`copy.deepcopy`,
            and saving ``state_dict()`` are not supported.

        * **cuBLAS workspace caching is unsupported.** Set
          ``TORCH_CUBLAS_WORKSPACE_CACHE=0``(by default) before starting the process.
          Changing this environment variable while the process is running is
          unsupported.
        * **Custom localizable ops** must not retain temporary allocations
          made inside their per-branch execution pools after the call returns.
        * **CUDA graphs.** Inductor can capture localized modules when CUDA
          Graph Trees are enabled, for example with
          ``torch.compile(..., mode="reduce-overhead")``. With
          ``backend="cudagraphs"``, localized modules run without CUDA graphs.

    Args:
        module: the module (or model) to walk. Mutated in place.
            :class:`torch.fx.GraphModule` instances, including nested
            GraphModules, are not supported.
        filter_fn: Optional predicate called once per registered module instance
            with the module and its first fully qualified name from
            :meth:`~torch.nn.Module.named_modules` (empty for the root).
            Return ``False`` to skip that layer without skipping its children
            or undoing prior localization. By default all candidates are selected.
        mark_static_halves: when True (default), each per-domain
            half of every localized weight/bias is tagged with
            :func:`torch._dynamo.mark_static_address`.  The halves live
            in green-context-pinned mempools so their addresses are
            stable across iterations; marking them static lets
            cudagraph_trees skip the per-iter ``_foreach_copy_`` it
            would otherwise emit.  Set to ``False`` to leave the halves
            unmarked.

    Example::

        model = MyModel().cuda()
        with torch.inference_mode():
            torch.cuda.localize(model)  # in place
            # or
            model = torch.cuda.localize(MyModel().cuda())  # chained
    """
    import torch.nn as nn
    from torch.nn.utils.parametrize import is_parametrized

    if any(isinstance(child, torch.fx.GraphModule) for child in module.modules()):
        raise NotImplementedError(
            "torch.cuda.localize() does not support torch.fx.GraphModule "
            "inputs or modules containing a GraphModule."
        )

    if not torch.is_inference_mode_enabled():
        raise RuntimeError(
            "torch.cuda.localize() requires inference mode. Localization is "
            "inference-only: it splits each parameter into per-locality-domain "
            "halves that the fork/join does not backprop through. Wrap the "
            "call, and the forward passes that use the localized module, in "
            "torch.inference_mode()."
        )

    if os.environ.get("TORCH_CUBLAS_WORKSPACE_CACHE") == "1":
        raise RuntimeError(
            "torch.cuda.localize() does not support cuBLAS workspace caching. "
            "Set TORCH_CUBLAS_WORKSPACE_CACHE=0 before starting the process."
        )

    global _owner_claimed
    with _owner_lock:
        if not _owner_claimed:
            _thread.is_owner = True
            _owner_claimed = True
    _check_thread()

    _register_default_localizable_ops()

    def _swap_to_localized(p: torch.Tensor, pools: _LocalizationPools) -> None:
        new = nn.Parameter(_localize_tensor(p, pools), requires_grad=p.requires_grad)
        # swap_tensors inspects the parameter's autograd edge when anything
        # else still references it (use_count 2), and inference mode leaves
        # no grad_fn for it to find -- the lookup fails with an AttributeError
        # from autograd internals.  A caller localizing a model that was just
        # trained is exactly that case: a live graph still holds the
        # parameter.  Turn inference mode off for the swap itself; the
        # surrounding requirement is about how the localized module is *used*,
        # not about this bookkeeping.
        with torch.inference_mode(False):
            torch.utils.swap_tensors(p, new)
        # nn.Parameter(_LocalizedTensor) detach()s its input, which rebuilds
        # the halves as fresh tensors, so a tag set before the wrap would be
        # lost: mark the final halves.
        if mark_static_halves:
            from torch._dynamo.decorators import mark_static_address

            for half in p._halves:  # type: ignore[attr-defined]
                mark_static_address(half)

    # Module types some registered op declared, and the parameters to rewrite
    # on each: the op's localized positions, named.  For F.linear those are
    # "weight" and "bias", which is exactly what nn.Linear calls them.
    localizable_modules = [
        (meta.module_type, [meta.arg_names[i] for i in meta.localized_args])
        for meta in _LOCALIZABLE_OPS.values()
        if meta.module_type is not None
    ]

    # Parameters to localize, keyed by id() so a tied parameter held by several
    # modules is swapped once; swap_tensors mutates the shared object in place,
    # so every holder observes the result.
    targets: dict[int, torch.Tensor] = {}
    skipped_parameter_ids: set[int] = set()
    for fqn, child in module.named_modules():
        overridden_type = None
        for module_type, param_names in localizable_modules:
            if not isinstance(child, module_type):
                continue
            # Only the first matching registration evaluates the filter.
            if (
                overridden_type is None
                and filter_fn is not None
                and not filter_fn(child, fqn)
            ):
                skipped_parameter_ids.update(
                    id(p) for p in child.parameters(recurse=False)
                )
                if is_parametrized(child):
                    skipped_parameter_ids.update(
                        id(p) for p in child.parametrizations.parameters()
                    )
                break
            # Custom forwards can mutate parameters through views or use raw pointers.
            forward = child.forward
            if (
                "forward" in vars(child)
                or getattr(forward, "__func__", forward) is not module_type.forward
            ):
                overridden_type = module_type
                continue
            for name in param_names:
                if is_parametrized(child, name):
                    raise NotImplementedError(
                        f"localize() does not support parametrized {name}: "
                        "the tensor may be recomputed on access, so localizing "
                        "it would not affect subsequent forwards."
                    )
            for name in param_names:
                p = getattr(child, name, None)
                if p is None or isinstance(p, _LocalizedTensor):
                    continue
                if p.is_cpu:
                    _warn_once(
                        "torch.cuda.localize() skips CPU parameters. Move the "
                        "layers you want to localize to CUDA before calling "
                        "torch.cuda.localize().",
                        stacklevel=2,
                    )
                elif p.is_cuda:
                    if child._parameters.get(name) is not p:
                        raise NotImplementedError(
                            f"localize() requires {name} to be a registered parameter. "
                            "Remove hooks that recompute it before calling localize()."
                        )
                    targets[id(p)] = p
            break
        else:
            if overridden_type is not None:
                skipped_parameter_ids.update(
                    id(p) for p in child.parameters(recurse=False)
                )
                _warn_once(
                    f"localize() is skipping {type(child).__name__}: it overrides "
                    f"{overridden_type.__name__}.forward, so its parameters stay "
                    "unlocalized.",
                    stacklevel=2,
                )

    # Validate every target before swapping any, so a rejected layer leaves the
    # module untouched.
    for device in {p.device for p in targets.values()}:
        with torch.cuda.device(device):
            _check_cuda_graph_capture()

    to_swap = []
    for p in targets.values():
        device = p.device.index
        if not _localization_supported_or_warn(device):
            continue
        if id(p) in skipped_parameter_ids:
            raise ValueError(
                "localize() cannot localize a layer that shares a parameter with "
                "a layer skipped by filter_fn or because it overrides forward."
            )
        if nn.parameter.is_lazy(p):
            raise ValueError(
                "localize() requires initialized parameters. Run a forward pass "
                "to initialize lazy modules before calling torch.cuda.localize()."
            )
        if type(p) is not nn.Parameter and torch.distributed.is_available():
            from torch.distributed.tensor import DTensor

            if isinstance(p, DTensor):
                raise NotImplementedError(
                    "torch.cuda.localize() does not support DTensor parameters."
                )
        if p.grad is not None:
            raise RuntimeError(
                "localize() requires .grad to be None for all parameters being "
                "localized. If you no longer need the gradients, call "
                "module.zero_grad(set_to_none=True) before localization."
            )
        if p.ndim == 0:
            raise ValueError(
                "localize() requires parameters with at least one dimension "
                "to split across locality domains."
            )
        num_domains = green_contexts.get_num_locality_domains(device)
        if p.shape[0] % num_domains != 0:
            raise ValueError(
                f"tensor.shape[0] ({p.shape[0]}) must be divisible by the number "
                f"of locality domains ({num_domains})"
            )
        _validate_swap(p)
        to_swap.append(p)

    pools_by_device: dict[int, _LocalizationPools] = {}
    for p in to_swap:
        ctx = _LocalizationContext.for_device(p.device.index)
        if ctx.device not in pools_by_device:
            pools_by_device[ctx.device] = _LocalizationPools(ctx)
        _swap_to_localized(p, pools_by_device[ctx.device])
    return module
