"""Block passes that put fused kernels into a region's graph.

``fuse_convolutions``: ``conv2d [-> batch norm on its running statistics]
[-> leaky_relu or relu] [-> + shortcut]`` as ONE cuDNN kernel. As PyTorch calls
cuDNN the convolution writes its result and a second kernel reads all of it
again for the batch norm and the activation (a third for the residual add);
those run at memory bandwidth. The fused kernel writes the activation once.

``cascade_pools``: stride-1 max pools of one tensor with odd windows (the
5, 9 and 13 of a spatial pyramid) as a cascade of one-dimensional pools.

    passes = (*vm.DEFAULT_PASSES, cascade_pools, fuse_convolutions)
    passes = (*vm.DEFAULT_PASSES, cascade_pools, fuse_convolutions,
              vm.passes.static_parameters, vm.passes.Inductor(...))

What ``fuse_convolutions`` guarantees
  Nothing derived from a weight is kept: the kernel reads the convolution's
  weight where it is, and the scales and shifts of the batch norms are
  computed from their four tensors on every call, by ONE operator of the
  graph for all of them (``bn_affine``: one kernel launch per call; a
  kernel per batch norm costs more in launches than the arithmetic). So a
  weight written in place or through ``.data``, ``load_state_dict`` and a
  running statistic that moved are followed without a guard. What the graph
  bakes in is what the traced graph baked in (``eps``, the slope, the
  stride, evaluation mode), which the region's own checks hold.

  Which of cuDNN's engines computes a layer is searched for where the pass
  lowers, once per process for each (device, dtype, shapes, stride,
  padding, slope, with or without scale and residual): the heuristic's
  candidates and then values of the fastest one's kernel-configuration
  knob, each timed as the replay of a CUDA graph, none that wants more
  workspace than ``_cudnn.WORKSPACE``. A region that runs searches for
  nothing: on another stream the kernel is built from that choice.

  Each kernel is checked where it is put in (``vm.swap_checked``): on the
  traced run's values it must give what the nodes it replaces gave, within
  ``vm.tolerance`` of the dtype (float32 while
  ``torch.backends.cudnn.allow_tf32`` is on: within float16's, because
  eager's convolution then rounds what it multiplies to 10 bits; with it
  off a kernel whose engine rounds so fails the check and is not put in).
  One that does not, that raises, or for
  which cuDNN has no engine is not put in: its nodes run as traced, and
  ``torch.vm.explain`` says which and why. Where the kernel cannot be used
  at all (the CPU, no cuDNN 9, gradients enabled) the graph is left as it
  is, with one row saying so.

  Layouts. The kernel is on channels-last memory and gives channels-last
  memory. What the program can see has the layout the trace had: where a
  kernel's result was traced in another layout, every user but a fused
  kernel reads it through a ``clone`` to the traced layout that the pass
  puts into the graph (so do the region's results); between two fused
  kernels it stays channels-last. What a kernel is handed in another
  layout is copied, on every call, by a ``clone`` node in front of it;
  cuDNN's fast engines want input channels in multiples of 4 and filters
  in multiples of 8, and what is not is padded with zeros by nodes of the
  graph too (the extra filters' results are cut off). Those are nodes so
  that a lowering can fuse them with their neighbours; the operator itself
  copies only what it is handed in another layout or off a 16-byte
  boundary. A model whose convolution weights are channels-last
  (``model.to(memory_format=torch.channels_last)``) has no weight copied
  and, as eager's own convolutions then give channels-last results, no
  result copied either.

What is not fused (the nodes stay): a convolution with groups, dilation, a
transposed one, one that is not 2-D, float64, a batch norm in training
mode or with tensors of another dtype than the convolution's, a
convolution without a batch norm and without a bias.
"""

import dataclasses
import operator
from typing import Any

import torch
import torch.fx
from torch.vm import _cudnn
from torch.vm._bn_affine import bn_affine, GROUP, rows
from torch.vm._graph import Kernel, note, swap_checked


_CL = torch.channels_last


def _laid_out(t: torch.Tensor) -> torch.Tensor:
    """``t`` in channels-last memory at a multiple of 16 bytes: itself where
    it is so."""
    if not t.is_contiguous(memory_format=_CL) or _cudnn.address(t) % 16:
        t = t.contiguous(memory_format=_CL)
        if _cudnn.address(t) % 16:
            t = t.clone(memory_format=_CL)
    return t


def _per_channel(t: torch.Tensor) -> torch.Tensor:
    return t if t.is_contiguous() and _cudnn.address(t) % 16 == 0 else t.clone()


def _key(x, w, stride, padding, slope, residual: bool, scaled: bool) -> _cudnn.Key:
    """The key of the kernel for an input ``x`` and a weight ``w`` (tensors,
    or what a graph knows of them)."""
    index = x.device.index
    return _cudnn.Key(
        torch.cuda.current_device() if index is None else index,
        x.dtype,
        tuple(x.shape),
        tuple(w.shape),
        (stride[0], stride[1]),
        (padding[0], padding[1]),
        float(slope),
        residual,
        scaled,
    )


@torch.library.custom_op("vmkernels::conv_affine_leaky", mutates_args=())
def conv_affine_leaky(
    x: torch.Tensor,
    w: torch.Tensor,
    affine: torch.Tensor | None,
    at: int,
    bias: torch.Tensor | None,
    z: torch.Tensor | None,
    stride: list[int],
    padding: list[int],
    slope: float,
    keep: int,
) -> torch.Tensor:
    """The first ``keep`` channels of ``leaky_relu(conv2d(x, w) * scale +
    shift, slope) + z``, as one cuDNN kernel. With ``affine`` (what
    ``bn_affine`` gives) scale and shift are its ``w.shape[0]`` columns
    from ``at``; without it there is no scale and the shift is ``bias``.
    ``slope`` 1.0: no activation, 0.0: relu; ``z``: None for no add.

    The result is in channels-last memory (with ``keep`` below the filters:
    the first channels of it, a view). ``x``, ``w`` and ``z`` are read where
    they are if they are channels-last memory at a multiple of 16 bytes,
    and copied on every call if not."""
    filters = w.shape[0]
    key = _key(x, w, stride, padding, slope, z is not None, affine is not None)
    scale = None
    if affine is not None:
        scale = _per_channel(affine[0, at : at + filters])
        shift = _per_channel(affine[1, at : at + filters])
    elif bias is None:
        raise ValueError(
            "conv_affine_leaky needs a batch norm's scale and shift or a bias"
        )
    else:
        shift = _per_channel(bias)
    with torch.cuda.device(key.device):
        kernel = _cudnn.kernel(key)
        y = torch.empty(key.y_dims, dtype=x.dtype, device=x.device, memory_format=_CL)
        kernel.run(
            _laid_out(x),
            _laid_out(w),
            shift,
            y,
            scale,
            None if z is None else _laid_out(z),
        )
    return y if keep == filters else y[:, :keep]


@conv_affine_leaky.register_fake
def _(x, w, affine, at, bias, z, stride, padding, slope, keep):
    n, _, h, wide = x.shape
    k, _, r, s = w.shape
    rows = (h + 2 * padding[0] - r) // stride[0] + 1
    dims = (n, k, rows, (wide + 2 * padding[1] - s) // stride[1] + 1)
    y = torch.empty(dims, dtype=x.dtype, device=x.device, memory_format=_CL)
    return y if keep == k else y[:, :keep]


def _static(node: Any) -> bool:
    val = node.meta.get("val") if isinstance(node, torch.fx.Node) else None
    return isinstance(val, torch.Tensor) and all(type(s) is int for s in val.shape)


@dataclasses.dataclass
class _Layer:
    """A convolution and what follows it, as one kernel can compute them:
    ``nodes`` in the graph's order, the last one's value is the kernel's."""

    nodes: list[torch.fx.Node]
    x: torch.fx.Node
    w: torch.fx.Node
    bias: torch.fx.Node | None
    # The batch norm's weight, bias, running mean and running variance.
    bn: list[torch.fx.Node]
    eps: float
    z: torch.fx.Node | None
    stride: list[int]
    padding: list[int]
    slope: float
    rtol: float | None


def _chain(conv: torch.fx.Node) -> _Layer | str:
    """What one kernel computes of ``conv`` and what follows it, or why
    there is no kernel for it."""
    aten = torch.ops.aten
    x, w, bias, stride, padding, dilation, transposed, _, groups = conv.args
    if transposed or groups != 1 or list(dilation) != [1, 1]:
        return f"transposed {transposed}, groups {groups}, dilation {list(dilation)}"
    if len(stride) != 2 or len(padding) != 2 or not all(map(_static, (x, w, conv))):
        return "not a 2-D convolution of tensors with known sizes"
    xv, wv = x.meta["val"], w.meta["val"]
    if xv.device.type != "cuda":
        return f"on {xv.device.type}"
    if xv.dtype not in _cudnn.DTYPES or wv.dtype != xv.dtype:
        return f"{xv.dtype}"
    if bias is not None and not (_static(bias) and bias.meta["val"].dtype == xv.dtype):
        return "a bias that is no tensor of the graph in the convolution's dtype"
    nodes, last, slope, bn, eps = [conv], conv, 1.0, [], 0.0
    users = list(conv.users)
    # (The two have their arguments at the same places.)
    norms = (aten.native_batch_norm.default, aten.cudnn_batch_norm.default)
    if len(users) == 1 and users[0].target in norms:
        norm = users[0]
        four = list(norm.args[1:5])
        ok = len(norm.args) == 8 and not norm.kwargs and norm.args[0] is conv
        if not ok or norm.args[5] is not False:
            return "its batch norm is in training mode, or in a form the pass does not know"
        if not all(isinstance(a, torch.fx.Node) and _static(a) for a in four):
            return "a batch norm without one of its four tensors"
        vals = [a.meta["val"] for a in four]
        if any(v.dtype != xv.dtype or tuple(v.shape) != (wv.shape[0],) for v in vals):
            return "a batch norm whose tensors are not one per filter in the convolution's dtype"
        items = list(norm.users)
        first = [n for n in items if n.target is operator.getitem and n.args[1] == 0]
        if len(first) != 1 or any(n.users for n in items if n is not first[0]):
            return "its batch norm's statistics are used"
        bn, eps, last = four, float(norm.args[7]), first[0]
        nodes += [norm, *[n for n in items if n is not last], last]
    elif bias is None:
        return "no batch norm and no bias"
    acts = list(last.users)
    leaky = (aten.leaky_relu.default, aten.leaky_relu_.default)
    relu = (aten.relu.default, aten.relu_.default)
    if len(acts) == 1 and acts[0].target in (*leaky, *relu) and not acts[0].kwargs:
        slope = 0.0
        if acts[0].target in leaky:
            slope = float(acts[0].args[1]) if len(acts[0].args) > 1 else 0.01
        last = acts[0]
        nodes.append(last)
    z = None
    adds = list(last.users)
    if len(adds) == 1 and adds[0].target is aten.add.Tensor and not adds[0].kwargs:
        add = adds[0]
        other = add.args[1] if add.args[0] is last else add.args[0]
        same = (
            len(add.args) == 2
            and isinstance(other, torch.fx.Node)
            and other not in nodes
            and _static(other)
            and other.meta["val"].shape == last.meta["val"].shape
            and other.meta["val"].dtype == xv.dtype
        )
        if same:
            z = other
            nodes.append(add)
    # Under allow_tf32 eager's float32 convolution rounds what it multiplies
    # to 10 bits: the kernel is held to four units of that, as for float16.
    tf32 = xv.dtype == torch.float32 and torch.backends.cudnn.allow_tf32
    rtol = 4 * 2.0**-10 if tf32 else None
    return _Layer(
        nodes, x, w, bias, bn, eps, z, list(stride), list(padding), slope, rtol
    )


def fuse_convolutions(
    gm: torch.fx.GraphModule, input_types: list[Any]
) -> torch.fx.GraphModule:
    """Puts ``conv_affine_leaky`` in the place of each convolution of the
    graph it can stand for (see the module), checked against the nodes it
    replaces; ``torch.vm.explain`` has a row for what stays as traced."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    aten = torch.ops.aten
    graph = gm.graph
    convs = [
        n
        for n in graph.find_nodes(op="call_function", target=aten.convolution.default)
        if len(n.args) == 9 and not n.kwargs
    ]
    if not convs:
        return gm
    why = None
    if gm.meta.get("vm_stage", "forward") != "forward" or torch.is_grad_enabled():
        why = "gradients are enabled, and the kernel has no derivative"
    elif not any(_static(n) and n.meta["val"].device.type == "cuda" for n in convs):
        why = "no convolution of it is on CUDA, and the kernel is cuDNN's"
    else:
        why = _cudnn.unavailable()
    if why is not None:
        note(gm, f"the graph is left as it is: {why}")
        return gm
    layers: list[_Layer] = []
    left: dict[str, list[str]] = {}
    for conv in convs:
        found = _chain(conv)
        if isinstance(found, _Layer):
            layers.append(found)
        else:
            left.setdefault(found, []).append(conv.name)
    for reason, names in left.items():
        shown = ", ".join(names[:5]) + (" ..." if len(names) > 5 else "")
        note(gm, f"{len(names)} convolution(s) stay as traced ({reason}): {shown}")
    if not layers:
        return gm

    # The values of the nodes the pass adds, on fake tensors of a mode of
    # its own (the graph's are of more than one).
    mode = FakeTensorMode()

    def fake(a: Any) -> Any:
        if isinstance(a, (list, tuple)):
            return type(a)(fake(v) for v in a)
        v = a.meta["val"] if isinstance(a, torch.fx.Node) else a
        if isinstance(v, torch.Tensor) and getattr(v, "fake_mode", None) is not mode:
            with mode:
                return torch.empty_strided(
                    tuple(v.shape), tuple(v.stride()), dtype=v.dtype, device=v.device
                )
        return v

    def value(node: torch.fx.Node) -> torch.Tensor:
        with mode:
            return node.target(*fake(node.args), **node.kwargs)

    added: list[torch.fx.Node] = []

    def emit(target: Any, *args: Any, **kwargs: Any) -> torch.fx.Node:
        node = graph.call_function(target, args, kwargs)
        node.meta["val"] = value(node)
        added.append(node)
        return node

    # 1. The scales and shifts: one bn_affine for the batch norms whose
    # tensors are inputs of the graph (as a module's are), in front of all.
    pad, clone = aten.constant_pad_nd.default, aten.clone.default
    affine: dict[int, tuple[torch.fx.Node, int]] = {}
    together = [
        i
        for i, layer in enumerate(layers)
        if layer.bn
        and layer.bias is None
        and all(n.op == "placeholder" for n in layer.bn)
    ]
    after = graph.find_nodes(op="placeholder")[-1] if together else None
    for start in range(0, len(together), GROUP):
        group = [layers[i] for i in together[start : start + GROUP]]
        with graph.inserting_after(after):
            after = emit(
                bn_affine._opoverload,
                [n for layer in group for n in layer.bn],
                [layer.eps for layer in group],
            )
        offsets, _ = rows([layer.w.meta["val"].shape[0] for layer in group])
        for i, at in zip(together[start : start + GROUP], offsets):
            affine[i] = (after, at)

    # 2. The kernels, each checked against the nodes it stands for. cuDNN's
    # fast engines want input channels in multiples of 4 and filters in
    # multiples of 8: zeros, by nodes of the graph.
    kernels = []
    for i, layer in enumerate(layers):
        x, w, bias, z = layer.x, layer.w, layer.bias, layer.z
        filters, channels = w.meta["val"].shape[:2]
        wider, more = -channels % 4, -filters % 8
        both, at = None, 0
        with graph.inserting_before(layer.nodes[-1]):
            if i in affine:
                both, at = affine[i]
            elif layer.bn:
                both = emit(
                    bn_affine._opoverload,
                    [*layer.bn, *([] if bias is None else [bias])],
                    [layer.eps],
                )
            elif more:
                bias = emit(pad, bias, [0, more])
            if wider:
                x = emit(pad, x, [0, 0, 0, 0, 0, wider])
            if wider or more:
                w = emit(pad, w, [0, 0, 0, 0, 0, wider, 0, more])
            if z is not None and more:
                z = emit(pad, z, [0, 0, 0, 0, 0, more])
        key = _key(
            x.meta["val"],
            w.meta["val"],
            layer.stride,
            layer.padding,
            layer.slope,
            z is not None,
            both is not None,
        )
        # The engine of each layer is chosen here, before its kernel is checked
        # (a search that fails chooses nothing: the check says what the kernel does).
        try:
            _cudnn.choose(key)
        except RuntimeError:
            pass
        args = (
            x,
            w,
            both,
            at,
            None if both is not None else bias,
            z,
            layer.stride,
            layer.padding,
            layer.slope,
            filters,
        )
        kernels.append(
            Kernel(layer.nodes, conv_affine_leaky._opoverload, args, layer.rtol)
        )
    fused = {n for n in swap_checked(gm, kernels) if n is not None}
    for node in reversed(added):
        if not node.users:
            graph.erase_node(node)
    if not fused:
        return gm

    # 3. Layouts. A kernel's result is channels-last memory. Where the trace
    # had another layout, what is neither a fused kernel nor a node of this
    # pass reads it through a clone to the traced layout: so every node the
    # trace had has its traced layout.
    mine = fused.union(n for n in added if n.users)
    order = [n for n in graph.nodes if n in mine]
    traced = {n: n.meta["val"] for n in order if n in fused}
    for node in order:
        node.meta["val"] = value(node)
    for node, was in traced.items():
        if tuple(node.meta["val"].stride()) == tuple(was.stride()):
            continue
        others = [
            u
            for u in node.users
            if u not in mine
            or (
                u in fused
                and any(a is node for j, a in enumerate(u.args) if j not in (0, 5))
            )
        ]
        if others:
            n, c, h, wide = was.shape
            last = tuple(was.stride()) == (h * wide * c, 1, wide * c, c)
            with graph.inserting_after(node):
                back = emit(
                    clone, node, memory_format=_CL if last else torch.contiguous_format
                )
            for user in others:
                user.replace_input_with(node, back)
    # What a kernel is handed that is not channels-last memory is copied
    # for it by a node, once for all the kernels that take it.
    copies: dict[torch.fx.Node, torch.fx.Node] = {}
    for node in traced:
        args = list(node.args)
        for j in (0, 1, 5):
            a = args[j]
            if a is None or a.meta["val"].is_contiguous(memory_format=_CL):
                continue
            if a not in copies:
                with graph.inserting_before(node):
                    copies[a] = emit(clone, a, memory_format=_CL)
            args[j] = copies[a]
        node.args = tuple(args)
    graph.lint()
    gm.recompile()
    return gm


def cascade_pools(
    gm: torch.fx.GraphModule, input_types: list[Any]
) -> torch.fx.GraphModule:
    """Max pools of one tensor with stride 1 and odd windows as a cascade,
    each link as two one-dimensional pools: with stride 1 and padding of
    half the window, a window of a + b - 1 over x is a window of b over the
    result of a window of a over x, and the maximum over a rectangle is the
    maximum of the maxima of its rows. A maximum is exact, so the results
    are the same bits. Only where nothing takes a pool's indices."""
    pool = torch.ops.aten.max_pool2d_with_indices.default
    order = {node: i for i, node in enumerate(gm.graph.nodes)}

    def window(node):
        # (k, values) for a pool with stride 1, padding k // 2, no dilation, whose indices nobody reads.
        names = ("self", "kernel_size", "stride", "padding", "dilation", "ceil_mode")
        args = dict(zip(names, node.args))
        args.update(node.kwargs)
        if set(args) - set(names) or not all(name in args for name in names[:4]):
            return None
        kernel, stride, padding = args["kernel_size"], args["stride"], args["padding"]
        if not all(
            isinstance(v, (list, tuple)) and len(v) == 2
            for v in (kernel, stride, padding)
        ):
            return None
        k = kernel[0]
        if (
            not isinstance(k, int)
            or k % 2 != 1
            or list(kernel) != [k, k]
            or list(stride) != [1, 1]
        ):
            return None
        if (
            list(padding) != [k // 2, k // 2]
            or args.get("dilation") not in (None, 1, [1, 1], (1, 1))
            or args.get("ceil_mode") not in (None, False)
        ):
            return None
        values = None
        for user in node.users:
            if user.op != "call_function" or user.target is not operator.getitem:
                return None
            if user.args[1] == 0 and values is None:
                values = user
            elif user.users:
                return None
        return (k, values) if values is not None else None

    by_input: dict[torch.fx.Node, list[Any]] = {}
    for node in gm.graph.nodes:
        if (
            node.op == "call_function"
            and node.target is pool
            and isinstance(node.args[0], torch.fx.Node)
        ):
            found = window(node)
            if found is not None:
                by_input.setdefault(node.args[0], []).append((found[0], node, found[1]))
    changed = False
    for source, pools in by_input.items():
        pools.sort(key=lambda entry: (entry[0], order[entry[1]]))
        k0, values0 = 1, source
        for k, node, values in pools:
            # This pool as a window over the widest narrower pool before it in the graph.
            below, step = source, k
            if k > k0 and (values0 is source or order[values0] < order[node]):
                below, step = values0, k - k0 + 1
                k0, values0 = k, values
            if step == 1:
                continue
            with gm.graph.inserting_before(node):
                first = gm.graph.call_function(
                    pool, (below, [step, 1], [1, 1], [step // 2, 0])
                )
                first.meta = dict(node.meta)
                rows = gm.graph.call_function(operator.getitem, (first, 0))
                rows.meta = dict(values.meta)
            node.args, node.kwargs = (rows, [1, step], [1, 1], [0, step // 2]), {}
            changed = True
    if changed:
        gm.graph.lint()
        gm.recompile()
    return gm
