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
  weight where it is, and the batch norm's scale and shift are computed from
  its four tensors on every call. So a weight written in place or through
  ``.data``, ``load_state_dict`` and a running statistic that moved are
  followed without a guard. What the graph bakes in is what the traced
  graph baked in (``eps``, the slope, the stride, evaluation mode), which
  the region's own checks hold.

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

  The kernel is on channels-last memory and copies what it is handed in
  another layout, on every call: a model whose convolution weights are
  channels-last (``model.to(memory_format=torch.channels_last)``) spares
  it a copy of each weight per call. Its result is in the layout the
  traced node had, by a copy, unless every user is another fused kernel.

What is not fused (the nodes stay): a convolution with groups, dilation, a
transposed one, one that is not 2-D, float64, a batch norm in training
mode, a convolution without a batch norm and without a bias.
"""

import operator
from typing import Any

import torch
import torch.fx
from torch.vm import _cudnn
from torch.vm._graph import Kernel, note, swap_checked


_CL = torch.channels_last
_AFFINE = """
typedef %(type)s elem;
__device__ __forceinline__ float load(elem h) { %(load)s }
__device__ __forceinline__ elem store(float f) { %(store)s }
extern "C" __global__ void vm_bn_affine(const elem* g, const elem* b, const elem* m, const elem* v, elem* out, int k, int padded, float eps) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= padded) return;
    elem scale = store(0.0f), shift = store(0.0f);
    if (i < k) {
        const float s = load(g[i]) * (1.0f / sqrtf(load(v[i]) + eps));
        scale = store(s);
        shift = store(load(b[i]) - load(m[i]) * s);
    }
    out[i] = scale;
    out[padded + i] = shift;
}
"""
_AFFINE_TYPES = {
    torch.float32: ("float", "return h;", "return f;"),
    torch.bfloat16: (
        "unsigned short",
        "return __uint_as_float(((unsigned int)h) << 16);",
        # Round to nearest, ties to even, as PyTorch's conversion does; a NaN stays one.
        "unsigned int u = __float_as_uint(f); if ((u & 0x7fffffffu) > 0x7f800000u) return (elem)0x7fc0; u += 0x7fffu + ((u >> 16) & 1u); return (elem)(u >> 16);",
    ),
}
# The compiled scale-and-shift kernel per (device, dtype).
_affine_kernels: dict[tuple[int, torch.dtype], Any] = {}


def _affine(bn: list[torch.Tensor], eps: float, bias: torch.Tensor | None, padded: int):
    """The scale ``gamma / sqrt(var + eps)`` and the shift ``beta + (bias -
    mean) * scale`` of a batch norm on its running statistics, computed in
    float32 on every call: (2, padded) in the dtype of ``gamma``, zeros
    behind the batch norm's channels. One kernel of the module's own where
    it has one for the dtype (float32 and bfloat16 on CUDA, no bias)."""
    gamma, beta, mean, var = bn
    k, dtype = gamma.numel(), gamma.dtype
    if gamma.is_cuda and dtype in _AFFINE_TYPES and bias is None:
        index = gamma.device.index
        made = _affine_kernels.get((index, dtype))
        if made is None:
            kind, load, store = _AFFINE_TYPES[dtype]
            source = _AFFINE % {"type": kind, "load": load, "store": store}
            with torch.cuda.device(index):
                made = _cudnn.compiled(source, "vm_bn_affine")
            _affine_kernels[index, dtype] = made
        out = torch.empty((2, padded), dtype=dtype, device=gamma.device)
        four = [t if t.is_contiguous() else t.contiguous() for t in bn]
        pointers = [_cudnn.address(t) for t in (*four, out)]
        with torch.cuda.device(index):
            _cudnn.launch(
                made, (padded + 255) // 256, 256, pointers, [k, padded], [eps]
            )
        return out
    scale = gamma.float() * torch.rsqrt(var.float() + eps)
    centre = mean.float() if bias is None else mean.float() - bias.float()
    both = torch.stack([scale, beta.float() - centre * scale]).to(dtype)
    return torch.nn.functional.pad(both, [0, padded - k])


def _laid_out(t: torch.Tensor) -> torch.Tensor:
    """``t`` in channels-last memory at a multiple of 16 bytes: itself where
    it is so."""
    if not t.is_contiguous(memory_format=_CL) or _cudnn.address(t) % 16:
        t = t.contiguous(memory_format=_CL)
        if _cudnn.address(t) % 16:
            t = t.clone(memory_format=_CL)
    return t


def _key(x, w, stride, padding, slope, residual: bool, scaled: bool) -> _cudnn.Key:
    """The key of the kernel for an input ``x`` and a weight ``w`` (tensors,
    or what a graph knows of them), as the operator pads their channels."""
    n, c, h, wide = x.shape
    k, _, r, s = w.shape
    c, k = c + -c % 4, k + -k % 8
    index = x.device.index
    return _cudnn.Key(
        torch.cuda.current_device() if index is None else index,
        x.dtype,
        (n, c, h, wide),
        (k, c, r, s),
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
    bias: torch.Tensor | None,
    bn: list[torch.Tensor],
    eps: float,
    z: torch.Tensor | None,
    stride: list[int],
    padding: list[int],
    slope: float,
    nhwc: bool,
) -> torch.Tensor:
    """``leaky_relu(batch_norm(conv2d(x, w, bias)), slope) + z`` as one
    cuDNN kernel. ``bn``: the batch norm's weight, bias, running mean and
    running variance, or nothing for no batch norm (``bias`` is then
    given); ``slope`` 1.0: no activation, 0.0: relu; ``z``: None for no
    add. The
    result is contiguous, or with ``nhwc`` in channels-last memory.

    cuDNN's fast engines want input channels in multiples of 4 and filters
    in multiples of 8: the weight (and the input) are padded with zeros to
    that on every call, and what the extra filters give is cut off."""
    filters = w.shape[0]
    wider, more = -x.shape[1] % 4, -filters % 8
    key = _key(x, w, stride, padding, slope, z is not None, bool(bn))
    pad = torch.nn.functional.pad
    scale = None
    if bn:
        both = _affine(bn, eps, bias, filters + more)
        scale, shift = both[0].reshape(1, -1, 1, 1), both[1].reshape(1, -1, 1, 1)
    else:
        if bias is None:
            raise ValueError("conv_affine_leaky needs a batch norm or a bias")
        shift = pad(bias, [0, more]).reshape(1, -1, 1, 1)
    if wider or more:
        w = pad(w, [0, 0, 0, 0, 0, wider, 0, more])
    if wider:
        x = pad(x, [0, 0, 0, 0, 0, wider])
    with torch.cuda.device(key.device):
        kernel = _cudnn.kernel(key)
        y = torch.empty(key.y_dims, dtype=x.dtype, device=x.device, memory_format=_CL)
        if z is not None and more:
            z = pad(z, [0, 0, 0, 0, 0, more])
        kernel.run(
            _laid_out(x),
            _laid_out(w),
            _laid_out(shift),
            y,
            None if scale is None else _laid_out(scale),
            None if z is None else _laid_out(z),
        )
    if more:
        y = y[:, :filters]
    return y.contiguous(memory_format=_CL) if nhwc else y.contiguous()


@conv_affine_leaky.register_fake
def _(x, w, bias, bn, eps, z, stride, padding, slope, nhwc):
    n, _, h, wide = x.shape
    k, _, r, s = w.shape
    rows = (h + 2 * padding[0] - r) // stride[0] + 1
    dims = (n, k, rows, (wide + 2 * padding[1] - s) // stride[1] + 1)
    layout = _CL if nhwc else torch.contiguous_format
    return torch.empty(dims, dtype=x.dtype, device=x.device, memory_format=layout)


def _static(node: Any) -> bool:
    val = node.meta.get("val") if isinstance(node, torch.fx.Node) else None
    return isinstance(val, torch.Tensor) and all(type(s) is int for s in val.shape)


def _chain(conv: torch.fx.Node) -> Kernel | str:
    """The kernel for ``conv`` and what follows it, or why there is none."""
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
    if bias is not None and not isinstance(bias, torch.fx.Node):
        return "a bias that is no tensor of the graph"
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
            z, last = other, add
            nodes.append(add)
    # In the layout the traced node had.
    val = last.meta["val"]
    nhwc = val.is_contiguous(memory_format=_CL) and not val.is_contiguous()
    args = (x, w, bias, bn, eps, z, list(stride), list(padding), slope, nhwc)
    # Under allow_tf32 eager's float32 convolution rounds what it multiplies
    # to 10 bits: the kernel is held to four units of that, as for float16.
    tf32 = xv.dtype == torch.float32 and torch.backends.cudnn.allow_tf32
    rtol = 4 * 2.0**-10 if tf32 else None
    return Kernel(nodes, conv_affine_leaky._opoverload, args, rtol)


def fuse_convolutions(
    gm: torch.fx.GraphModule, input_types: list[Any]
) -> torch.fx.GraphModule:
    """Puts ``conv_affine_leaky`` in the place of each convolution of the
    graph it can stand for (see the module), checked against the nodes it
    replaces; ``torch.vm.explain`` has a row for what stays as traced."""
    aten = torch.ops.aten
    convs = [
        n
        for n in gm.graph.find_nodes(
            op="call_function", target=aten.convolution.default
        )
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
    kernels, left = [], {}
    for conv in convs:
        found = _chain(conv)
        if isinstance(found, Kernel):
            kernels.append(found)
        else:
            left.setdefault(found, []).append(conv.name)
    for reason, names in left.items():
        shown = ", ".join(names[:5]) + (" ..." if len(names) > 5 else "")
        note(gm, f"{len(names)} convolution(s) stay as traced ({reason}): {shown}")
    # The engine of each layer is chosen here, before its kernel is checked
    # (a search that fails chooses nothing: the check says what the kernel does).
    for k in kernels:
        x, w, _, bn, _, z, stride, padding, slope, _ = k.args
        key = _key(
            x.meta["val"],
            w.meta["val"],
            stride,
            padding,
            slope,
            z is not None,
            bool(bn),
        )
        try:
            _cudnn.choose(key)
        except RuntimeError:
            pass
    new = [n for n in swap_checked(gm, kernels) if n is not None]
    # A result stays in channels-last memory only between fused kernels.
    fused = set(new)
    for n in new:
        if n.users and all(u in fused and n in (u.args[0], u.args[5]) for u in n.users):
            n.args = (*n.args[:-1], True)
    if new:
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
