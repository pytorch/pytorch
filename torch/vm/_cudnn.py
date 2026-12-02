"""cuDNN's backend (graph) API through ctypes: one fused kernel,
``y = leaky_relu(conv2d(x, w) [* s] + b, slope) [+ z]``, per set of shapes.
For ``torch.vm.cudnn_fused``.

Interface
  ``unavailable()``: why no kernel can be made in this process (None: one
  can). ``kernel(key)``: the :class:`Kernel` of a :class:`Key` for the
  current stream of the key's device. ``Kernel.run(x, w, b, y, s, z)``
  launches it there. ``choose(key)``: the engine of a key, searched for now
  if the process has none for it yet (for a pass, where it lowers).
  ``KernelError``: a call of cuDNN or of the CUDA driver failed (``check``
  is the one place a status is read), or cuDNN has no engine for the key.
  ``ENGINES``: how many of the engines cuDNN offers for a key are timed;
  ``KNOBS``: how many values of the fastest one's kernel-configuration knob
  are timed after them; ``WORKSPACE``: the bytes of workspace above which a
  candidate is skipped; ``SEARCH_SECONDS``: what a process spends on knob
  values in all. ``compiled(source, name)`` / ``launch(...)``: a kernel of
  the module's own through NVRTC and the driver, with addresses handed as
  they are.

Guarantees
  Every handle is a plain int. The library is loaded as a ``PyDLL`` of ctypes:
  a call into cuDNN keeps the GIL, so no two calls of it interleave and the
  module needs no lock. A cuDNN handle is made per (device, stream) and its
  stream is set once; a kernel (an execution plan) belongs to one handle,
  and its workspace is a tensor made for each launch. So a kernel is only
  ever launched on the stream it was made for, two launches share no
  workspace, and a kernel keeps no memory of PyTorch's allocator.

  The engine for a key is chosen once per process and only by ``choose``:
  the candidates of cuDNN's heuristic are built on a stream of their own
  and each is timed as the replay of a CUDA graph of 16 launches (the
  kernel's time on the GPU without the launch's time on the CPU: a kernel
  of 6 microseconds hides behind a launch of 37), then the first ``KNOBS``
  values of the fastest engine's kernel-configuration knob, which the
  heuristic's list does not walk. A candidate that wants more than
  ``WORKSPACE`` bytes is not built. ``kernel`` never times: for a key
  nobody chose an engine for it takes the heuristic's first that can be
  built and that is the key's choice from then on; a kernel for another
  stream is built from the choice. Every candidate computes the same
  operation graph: the choice moves time, and what a pass checks is the
  chosen one.

May not assume
  That a tensor handed to ``run`` is laid out for it: the caller hands
  channels-last memory of the key's shapes at addresses that are multiples
  of 16. Nothing is kept of a tensor between calls.
"""

import ctypes
import dataclasses
import time
from typing import Any

import torch


# Values of cuDNN 9's cudnn_graph.h.
_E = {
    "ATTR_CONVOLUTION_COMP_TYPE": 100,
    "ATTR_CONVOLUTION_CONV_MODE": 101,
    "ATTR_CONVOLUTION_DILATIONS": 102,
    "ATTR_CONVOLUTION_FILTER_STRIDES": 103,
    "ATTR_CONVOLUTION_POST_PADDINGS": 104,
    "ATTR_CONVOLUTION_PRE_PADDINGS": 105,
    "ATTR_CONVOLUTION_SPATIAL_DIMS": 106,
    "ATTR_ENGINEHEUR_MODE": 200,
    "ATTR_ENGINEHEUR_OPERATION_GRAPH": 201,
    "ATTR_ENGINEHEUR_RESULTS": 202,
    "ATTR_ENGINECFG_ENGINE": 300,
    "ATTR_ENGINECFG_KNOB_CHOICES": 302,
    "ATTR_EXECUTION_PLAN_HANDLE": 400,
    "ATTR_EXECUTION_PLAN_ENGINE_CONFIG": 401,
    "ATTR_EXECUTION_PLAN_WORKSPACE_SIZE": 402,
    "ATTR_KNOB_CHOICE_KNOB_TYPE": 600,
    "ATTR_KNOB_CHOICE_KNOB_VALUE": 601,
    "ATTR_OPERATION_CONVOLUTION_FORWARD_ALPHA": 700,
    "ATTR_OPERATION_CONVOLUTION_FORWARD_BETA": 701,
    "ATTR_OPERATION_CONVOLUTION_FORWARD_CONV_DESC": 702,
    "ATTR_OPERATION_CONVOLUTION_FORWARD_W": 703,
    "ATTR_OPERATION_CONVOLUTION_FORWARD_X": 704,
    "ATTR_OPERATION_CONVOLUTION_FORWARD_Y": 705,
    "ATTR_OPERATION_POINTWISE_PW_DESCRIPTOR": 750,
    "ATTR_OPERATION_POINTWISE_XDESC": 751,
    "ATTR_OPERATION_POINTWISE_BDESC": 752,
    "ATTR_OPERATION_POINTWISE_YDESC": 753,
    "ATTR_OPERATIONGRAPH_HANDLE": 800,
    "ATTR_OPERATIONGRAPH_OPS": 801,
    "ATTR_POINTWISE_MODE": 0,
    "ATTR_POINTWISE_MATH_PREC": 1,
    "ATTR_POINTWISE_RELU_LOWER_CLIP": 3,
    "ATTR_POINTWISE_RELU_LOWER_CLIP_SLOPE": 5,
    "ATTR_TENSOR_BYTE_ALIGNMENT": 900,
    "ATTR_TENSOR_DATA_TYPE": 901,
    "ATTR_TENSOR_DIMENSIONS": 902,
    "ATTR_TENSOR_STRIDES": 903,
    "ATTR_TENSOR_UNIQUE_ID": 906,
    "ATTR_TENSOR_IS_VIRTUAL": 907,
    "ATTR_VARIANT_PACK_UNIQUE_IDS": 1000,
    "ATTR_VARIANT_PACK_DATA_POINTERS": 1001,
    "ATTR_VARIANT_PACK_WORKSPACE": 1003,
    "ATTR_KNOB_INFO_TYPE": 1200,
    "ATTR_KNOB_INFO_MAXIMUM_VALUE": 1201,
    "ATTR_KNOB_INFO_MINIMUM_VALUE": 1202,
    "ATTR_KNOB_INFO_STRIDE": 1203,
    "ATTR_ENGINE_OPERATION_GRAPH": 1300,
    "ATTR_ENGINE_GLOBAL_INDEX": 1301,
    "ATTR_ENGINE_KNOB_INFO": 1302,
    "POINTWISE_DESCRIPTOR": 0,
    "CONVOLUTION_DESCRIPTOR": 1,
    "ENGINE_DESCRIPTOR": 2,
    "ENGINECFG_DESCRIPTOR": 3,
    "ENGINEHEUR_DESCRIPTOR": 4,
    "EXECUTION_PLAN_DESCRIPTOR": 5,
    "KNOB_CHOICE_DESCRIPTOR": 7,
    "KNOB_INFO_DESCRIPTOR": 8,
    "OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR": 10,
    "OPERATION_POINTWISE_DESCRIPTOR": 13,
    "OPERATIONGRAPH_DESCRIPTOR": 15,
    "VARIANT_PACK_DESCRIPTOR": 16,
    "TENSOR_DESCRIPTOR": 17,
    "CROSS_CORRELATION": 1,
    "HEUR_MODE_FALLBACK": 2,
    "HEUR_MODE_A": 3,
    "POINTWISE_ADD": 0,
    "POINTWISE_MUL": 1,
    "POINTWISE_RELU_FWD": 100,
    "KNOB_TYPE_KERNEL_CFG": 24,
}
# cudnnBackendAttributeType_t, with the C type of a value of it.
_TYPES = {
    "HANDLE": (0, ctypes.c_void_p),
    "DATA_TYPE": (1, ctypes.c_int),
    "BOOLEAN": (2, ctypes.c_bool),
    "INT64": (3, ctypes.c_int64),
    "DOUBLE": (5, ctypes.c_double),
    "VOID_PTR": (6, ctypes.c_void_p),
    "CONVOLUTION_MODE": (7, ctypes.c_int),
    "HEUR_MODE": (8, ctypes.c_int),
    "KNOB_TYPE": (9, ctypes.c_int),
    "POINTWISE_MODE": (14, ctypes.c_int),
    "BACKEND_DESCRIPTOR": (15, ctypes.c_void_p),
}
# cudnnDataType_t of the dtypes cuDNN fuses.
DTYPES = {torch.float32: 0, torch.float16: 2, torch.bfloat16: 9}
_FLOAT = 0
ENGINES = 10
KNOBS = 10
# (Some knob settings ask for gigabytes; a launch makes its workspace anew.)
WORKSPACE = 1 << 28
SEARCH_SECONDS = 240.0
_CL = torch.channels_last


class KernelError(RuntimeError):
    pass


@dataclasses.dataclass(frozen=True)
class Key:
    """What a kernel is made for. The dims are those cuDNN is handed (the
    caller pads channels); ``scaled``: there is a per-channel scale ``s``;
    ``residual``: there is a ``z`` of the result's shape."""

    device: int
    dtype: torch.dtype
    x_dims: tuple[int, ...]
    w_dims: tuple[int, ...]
    stride: tuple[int, int]
    padding: tuple[int, int]
    slope: float
    residual: bool
    scaled: bool

    @property
    def y_dims(self) -> tuple[int, ...]:
        (n, _, h, w), (k, _, r, s) = self.x_dims, self.w_dims
        rows = (h + 2 * self.padding[0] - r) // self.stride[0] + 1
        return (n, k, rows, (w + 2 * self.padding[1] - s) // self.stride[1] + 1)


@dataclasses.dataclass(frozen=True)
class Choice:
    """The engine of a key: the one at ``at`` of the heuristic ``mode``'s
    list, or, with ``knob``, the engine of global index ``engine`` with
    that value of its kernel-configuration knob."""

    mode: str
    at: int
    engine: int | None = None
    knob: int | None = None


# The loaded library; a cuDNN handle per (device, stream); the kernels per
# (handle, key); the engine chosen per key.
_loaded: list[Any] = []
_handles: dict[tuple[int, int], int] = {}
_kernels: dict[tuple[int, Key], "Kernel"] = {}
_choices: dict[Key, Choice] = {}
# The stream the candidates of a device are built and timed on.
_timing: dict[int, Any] = {}
# The seconds this process has spent on knob values.
_spent = [0.0]


def unavailable() -> str | None:
    if not torch.cuda.is_available():
        return "CUDA is not available"
    if not (torch.backends.cudnn.is_available() and torch.backends.cudnn.enabled):
        return "cuDNN is not available, or torch.backends.cudnn.enabled is off"
    version = torch.backends.cudnn.version()
    if version is None or version // 10000 != 9:
        return f"the kernel is written against cuDNN 9's backend API, and this is cuDNN {version}"
    try:
        _lib()
    except OSError as e:
        return f"cuDNN's library could not be loaded through ctypes: {e}"
    return None


def _lib() -> Any:
    if not _loaded:
        # (The version call has PyTorch load its cuDNN.)
        torch.backends.cudnn.version()
        with open("/proc/self/maps") as maps:
            path = next((m.split()[-1] for m in maps if "libcudnn.so" in m), None)
        lib = ctypes.PyDLL(path or "libcudnn.so.9")
        p, i, n = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64
        out = ctypes.POINTER(p)
        lib.cudnnCreate.argtypes = [out]
        lib.cudnnDestroy.argtypes = [p]
        lib.cudnnSetStream.argtypes = [p, p]
        lib.cudnnBackendCreateDescriptor.argtypes = [i, out]
        lib.cudnnBackendDestroyDescriptor.argtypes = [p]
        lib.cudnnBackendSetAttribute.argtypes = [p, i, i, n, p]
        lib.cudnnBackendGetAttribute.argtypes = [p, i, i, n, ctypes.POINTER(n), p]
        lib.cudnnBackendFinalize.argtypes = [p]
        lib.cudnnBackendExecute.argtypes = [p, p, p]
        lib.cudnnGetErrorString.restype = ctypes.c_char_p
        lib.cudnnGetErrorString.argtypes = [i]
        _loaded.append(lib)
    return _loaded[0]


def check(status: int, what: str, text: str | None = None) -> None:
    """The one place a status of cuDNN (or, with ``text``, of the CUDA
    driver) is read: anything but 0 raises."""
    if status != 0:
        said = text or _lib().cudnnGetErrorString(status).decode()
        raise KernelError(f"{what}: {said} ({status})")


def _call(name: str, *args: Any) -> None:
    check(getattr(_lib(), name)(*args), name)


def _make(kind: str) -> int:
    out = ctypes.c_void_p()
    _call("cudnnBackendCreateDescriptor", _E[kind], ctypes.byref(out))
    return out.value or 0


def _set(desc: int, attr: str, kind: str, values: list[Any]) -> None:
    code, ctype = _TYPES[kind]
    array = (ctype * len(values))(*values)
    cast = ctypes.cast(array, ctypes.c_void_p)
    _call("cudnnBackendSetAttribute", desc, _E[attr], code, len(values), cast)


def _get(desc: int, attr: str, kind: str, count: int, into: Any) -> int:
    got = ctypes.c_int64(0)
    code = _TYPES[kind][0]
    lib = _lib()
    check(
        lib.cudnnBackendGetAttribute(
            desc, _E[attr], code, count, ctypes.byref(got), into
        ),
        attr,
    )
    return got.value


def _number(desc: int, attr: str, kind: str = "INT64") -> int:
    value = _TYPES[kind][1]()
    _get(desc, attr, kind, 1, ctypes.cast(ctypes.byref(value), ctypes.c_void_p))
    return value.value


def _finalized(kind: str, attrs: list[tuple[str, str, list[Any]]]) -> int:
    desc = _make(kind)
    for attr, of, values in attrs:
        _set(desc, attr, of, values)
    _call("cudnnBackendFinalize", desc)
    return desc


def _drop(descs: list[int]) -> None:
    for desc in descs:
        _lib().cudnnBackendDestroyDescriptor(desc)


def address(t: torch.Tensor) -> int:
    """Where the tensor's first element is, read without asking it for a
    pointer one could write through."""
    return torch._C._data_address(t) + t.storage_offset() * t.element_size()


def _handle(device: int) -> int:
    stream = torch.cuda.current_stream(device).cuda_stream
    handle = _handles.get((device, stream))
    if handle is None:
        out = ctypes.c_void_p()
        with torch.cuda.device(device):
            _call("cudnnCreate", ctypes.byref(out))
        handle = out.value or 0
        _call("cudnnSetStream", handle, stream)
        _handles[device, stream] = handle
    return handle


def _nhwc(dims: tuple[int, ...]) -> list[int]:
    _, c, h, w = dims
    return [h * w * c, 1, w * c, c]


def _tensor(uid: int, key: Key, dims: tuple[int, ...], virtual: bool = False) -> int:
    attrs: list[tuple[str, str, list[Any]]] = [
        ("ATTR_TENSOR_DATA_TYPE", "DATA_TYPE", [DTYPES[key.dtype]]),
        ("ATTR_TENSOR_DIMENSIONS", "INT64", list(dims)),
        ("ATTR_TENSOR_STRIDES", "INT64", _nhwc(dims)),
        ("ATTR_TENSOR_UNIQUE_ID", "INT64", [uid]),
        ("ATTR_TENSOR_BYTE_ALIGNMENT", "INT64", [16]),
    ]
    if virtual:
        attrs.append(("ATTR_TENSOR_IS_VIRTUAL", "BOOLEAN", [True]))
    return _finalized("TENSOR_DESCRIPTOR", attrs)


def _graph(handle: int, key: Key) -> tuple[int, list[int]]:
    """The operation graph of ``key`` on ``handle``, and the ids of the
    tensors ``Kernel.run`` packs, in its order: x, w, b, y, then s, then z."""
    y_dims, per_channel = key.y_dims, (1, key.w_dims[0], 1, 1)
    x, w = _tensor(1, key, key.x_dims), _tensor(2, key, key.w_dims)
    b, y = _tensor(3, key, per_channel), _tensor(4, key, y_dims)
    conv = _finalized(
        "CONVOLUTION_DESCRIPTOR",
        [
            ("ATTR_CONVOLUTION_COMP_TYPE", "DATA_TYPE", [_FLOAT]),
            (
                "ATTR_CONVOLUTION_CONV_MODE",
                "CONVOLUTION_MODE",
                [_E["CROSS_CORRELATION"]],
            ),
            ("ATTR_CONVOLUTION_SPATIAL_DIMS", "INT64", [2]),
            ("ATTR_CONVOLUTION_PRE_PADDINGS", "INT64", list(key.padding)),
            ("ATTR_CONVOLUTION_POST_PADDINGS", "INT64", list(key.padding)),
            ("ATTR_CONVOLUTION_DILATIONS", "INT64", [1, 1]),
            ("ATTR_CONVOLUTION_FILTER_STRIDES", "INT64", list(key.stride)),
        ],
    )
    ids = [1, 2, 3, 4]
    steps: list[tuple[str, int | None, dict[str, float]]] = []
    if key.scaled:
        steps.append(("POINTWISE_MUL", _tensor(6, key, per_channel), {}))
        ids.append(6)
    steps.append(("POINTWISE_ADD", b, {}))
    if key.slope != 1.0:
        clip = {
            "ATTR_POINTWISE_RELU_LOWER_CLIP": 0.0,
            "ATTR_POINTWISE_RELU_LOWER_CLIP_SLOPE": key.slope,
        }
        steps.append(("POINTWISE_RELU_FWD", None, clip))
    if key.residual:
        steps.append(("POINTWISE_ADD", _tensor(5, key, y_dims), {}))
        ids.append(5)
    # What a step hands the next is virtual: only y is memory.
    current = _tensor(10, key, y_dims, True)
    forward = "ATTR_OPERATION_CONVOLUTION_FORWARD_"
    ops = [
        _finalized(
            "OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR",
            [
                (forward + "CONV_DESC", "BACKEND_DESCRIPTOR", [conv]),
                (forward + "X", "BACKEND_DESCRIPTOR", [x]),
                (forward + "W", "BACKEND_DESCRIPTOR", [w]),
                (forward + "Y", "BACKEND_DESCRIPTOR", [current]),
                (forward + "ALPHA", "DOUBLE", [1.0]),
                (forward + "BETA", "DOUBLE", [0.0]),
            ],
        )
    ]
    for i, (mode, other, attrs) in enumerate(steps):
        result = y if i == len(steps) - 1 else _tensor(11 + i, key, y_dims, True)
        pointwise = _finalized(
            "POINTWISE_DESCRIPTOR",
            [
                ("ATTR_POINTWISE_MODE", "POINTWISE_MODE", [_E[mode]]),
                ("ATTR_POINTWISE_MATH_PREC", "DATA_TYPE", [_FLOAT]),
                *[(name, "DOUBLE", [value]) for name, value in attrs.items()],
            ],
        )
        operands = [("ATTR_OPERATION_POINTWISE_XDESC", "BACKEND_DESCRIPTOR", [current])]
        if other is not None:
            operands.append(
                ("ATTR_OPERATION_POINTWISE_BDESC", "BACKEND_DESCRIPTOR", [other])
            )
        ops.append(
            _finalized(
                "OPERATION_POINTWISE_DESCRIPTOR",
                [
                    (
                        "ATTR_OPERATION_POINTWISE_PW_DESCRIPTOR",
                        "BACKEND_DESCRIPTOR",
                        [pointwise],
                    ),
                    *operands,
                    ("ATTR_OPERATION_POINTWISE_YDESC", "BACKEND_DESCRIPTOR", [result]),
                ],
            )
        )
        current = result
    graph = _finalized(
        "OPERATIONGRAPH_DESCRIPTOR",
        [
            ("ATTR_OPERATIONGRAPH_HANDLE", "HANDLE", [handle]),
            ("ATTR_OPERATIONGRAPH_OPS", "BACKEND_DESCRIPTOR", ops),
        ],
    )
    return graph, ids


def _plan(handle: int, config: int) -> tuple[int, int]:
    """The execution plan of an engine configuration on ``handle`` and the
    bytes of workspace it wants; no plan for one over ``WORKSPACE``."""
    plan = _finalized(
        "EXECUTION_PLAN_DESCRIPTOR",
        [
            ("ATTR_EXECUTION_PLAN_HANDLE", "HANDLE", [handle]),
            ("ATTR_EXECUTION_PLAN_ENGINE_CONFIG", "BACKEND_DESCRIPTOR", [config]),
        ],
    )
    size = _number(plan, "ATTR_EXECUTION_PLAN_WORKSPACE_SIZE")
    if size > WORKSPACE:
        _drop([plan])
        raise KernelError(f"a plan wants {size} bytes of workspace, over {WORKSPACE}")
    return plan, max(size, 16)


def _plans(handle: int, graph: int, mode: str, only: int | None = None):
    """The execution plans of the engines cuDNN's heuristic ``mode`` offers
    for ``graph``, in its order, the first ``ENGINES`` of them (or the one
    at ``only``): (position, plan, workspace bytes, configuration) of each
    that can be built within ``WORKSPACE``."""
    heuristic = _finalized(
        "ENGINEHEUR_DESCRIPTOR",
        [
            ("ATTR_ENGINEHEUR_OPERATION_GRAPH", "BACKEND_DESCRIPTOR", [graph]),
            ("ATTR_ENGINEHEUR_MODE", "HEUR_MODE", [_E[mode]]),
        ],
    )
    count = _get(heuristic, "ATTR_ENGINEHEUR_RESULTS", "BACKEND_DESCRIPTOR", 0, None)
    configs = [_make("ENGINECFG_DESCRIPTOR") for _ in range(count)]
    array = (ctypes.c_void_p * count)(*configs)
    cast = ctypes.cast(array, ctypes.c_void_p)
    got = _get(heuristic, "ATTR_ENGINEHEUR_RESULTS", "BACKEND_DESCRIPTOR", count, cast)
    places = range(min(got, ENGINES)) if only is None else range(only, only + 1)
    for at in places:
        if at >= got:
            return
        try:
            plan, size = _plan(handle, configs[at])
        except KernelError:
            continue
        yield at, plan, size, configs[at]


def _engine(graph: int, index: int) -> int:
    """The engine of global index ``index`` for ``graph``."""
    return _finalized(
        "ENGINE_DESCRIPTOR",
        [
            ("ATTR_ENGINE_OPERATION_GRAPH", "BACKEND_DESCRIPTOR", [graph]),
            ("ATTR_ENGINE_GLOBAL_INDEX", "INT64", [index]),
        ],
    )


def _knobs(graph: int, config: int) -> tuple[int, list[int]]:
    """The global index of the engine of ``config`` and the first ``KNOBS``
    values of its kernel-configuration knob (none: it has no such knob)."""
    found = _make("ENGINE_DESCRIPTOR")
    array = (ctypes.c_void_p * 1)(found)
    cast = ctypes.cast(array, ctypes.c_void_p)
    _get(config, "ATTR_ENGINECFG_ENGINE", "BACKEND_DESCRIPTOR", 1, cast)
    index = _number(found, "ATTR_ENGINE_GLOBAL_INDEX")
    engine = _engine(graph, index)
    count = _get(engine, "ATTR_ENGINE_KNOB_INFO", "BACKEND_DESCRIPTOR", 0, None)
    infos = [_make("KNOB_INFO_DESCRIPTOR") for _ in range(count)]
    array = (ctypes.c_void_p * count)(*infos)
    cast = ctypes.cast(array, ctypes.c_void_p)
    got = _get(engine, "ATTR_ENGINE_KNOB_INFO", "BACKEND_DESCRIPTOR", count, cast)
    values: list[int] = []
    for info in infos[:got]:
        if (
            _number(info, "ATTR_KNOB_INFO_TYPE", "KNOB_TYPE")
            == _E["KNOB_TYPE_KERNEL_CFG"]
        ):
            low = _number(info, "ATTR_KNOB_INFO_MINIMUM_VALUE")
            high = _number(info, "ATTR_KNOB_INFO_MAXIMUM_VALUE")
            step = max(_number(info, "ATTR_KNOB_INFO_STRIDE"), 1)
            values = list(range(low, high + 1, step))[:KNOBS]
    _drop([*infos, engine, found])
    return index, values


def _knob_plan(handle: int, graph: int, index: int, value: int) -> tuple[int, int]:
    """The plan (and its workspace bytes) of the engine of global index
    ``index`` with ``value`` for its kernel-configuration knob."""
    knob = _E["KNOB_TYPE_KERNEL_CFG"]
    choice = _finalized(
        "KNOB_CHOICE_DESCRIPTOR",
        [
            ("ATTR_KNOB_CHOICE_KNOB_TYPE", "KNOB_TYPE", [knob]),
            ("ATTR_KNOB_CHOICE_KNOB_VALUE", "INT64", [value]),
        ],
    )
    config = _finalized(
        "ENGINECFG_DESCRIPTOR",
        [
            ("ATTR_ENGINECFG_ENGINE", "BACKEND_DESCRIPTOR", [_engine(graph, index)]),
            ("ATTR_ENGINECFG_KNOB_CHOICES", "BACKEND_DESCRIPTOR", [choice]),
        ],
    )
    return _plan(handle, config)


class Kernel:
    """One execution plan of a key on one handle, of the engine ``choice``.
    A kernel of a region keeps no tensor: the workspace is made for each
    launch, like any temporary of an operator (so a kernel made while a
    CUDA graph's pool is in use leaves nothing in the pool). ``scratch``:
    one workspace for every launch, for a candidate while it is timed."""

    def __init__(
        self,
        key: Key,
        handle: int,
        plan: int,
        ids: list[int],
        size: int,
        choice: Choice,
        scratch: torch.Tensor | None = None,
    ):
        self.key, self.handle, self.plan, self.ids = key, handle, plan, ids
        self.size, self.choice, self.scratch = size, choice, scratch

    def run(self, x, w, b, y, s=None, z=None) -> None:
        """Launches the kernel on the stream of its handle: channels-last
        memory of the key's shapes, each at a multiple of 16 bytes."""
        tensors = [x, w, b, y, *([] if s is None else [s]), *([] if z is None else [z])]
        scratch = self.scratch
        if scratch is None:
            scratch = torch.empty(self.size, dtype=torch.uint8, device=y.device)
        pack = _make("VARIANT_PACK_DESCRIPTOR")
        try:
            _set(pack, "ATTR_VARIANT_PACK_UNIQUE_IDS", "INT64", self.ids)
            pointers = [address(t) for t in tensors]
            _set(pack, "ATTR_VARIANT_PACK_DATA_POINTERS", "VOID_PTR", pointers)
            workspace = [address(scratch)]
            _set(pack, "ATTR_VARIANT_PACK_WORKSPACE", "VOID_PTR", workspace)
            _call("cudnnBackendFinalize", pack)
            _call("cudnnBackendExecute", self.handle, self.plan, pack)
        finally:
            _drop([pack])


def _replayed(
    kernel: Kernel, tensors: list[Any], limit: float = float("inf"), launches: int = 16
) -> float:
    """Seconds one launch takes on the GPU: the best of 12 replays of a
    CUDA graph of ``launches`` (on the current stream, which is not the
    default one). A candidate whose one launch from Python takes more than
    ``limit`` is not replayed: that launch's time is its time."""
    kernel.run(*tensors)
    torch.cuda.synchronize()
    start = time.perf_counter()
    kernel.run(*tensors)
    torch.cuda.synchronize()
    once = time.perf_counter() - start
    if once > limit:
        return once
    graph = torch.cuda.CUDAGraph()
    graph.capture_begin()
    try:
        for _ in range(launches):
            kernel.run(*tensors)
    finally:
        graph.capture_end()
    best = float("inf")
    for _ in range(12):
        torch.cuda.synchronize()
        start = time.perf_counter()
        graph.replay()
        torch.cuda.synchronize()
        best = min(best, time.perf_counter() - start)
    return best / launches


def _choose(key: Key, timed: bool) -> Choice:
    """Which engine. ``timed``: the fastest of the heuristic's that run and
    of the knob values of that one (see the module), on tensors of the
    key's shapes on a stream of their own. Else, or while a CUDA graph is
    being captured: the heuristic's first that can be built."""
    timed = timed and not torch.cuda.is_current_stream_capturing()
    with torch.cuda.device(key.device):
        if key.device not in _timing:
            _timing[key.device] = torch.cuda.Stream()
    with torch.cuda.device(key.device), torch.cuda.stream(_timing[key.device]):
        handle = _handle(key.device)
        graph, ids = _graph(handle, key)
        for mode in ("HEUR_MODE_A", "HEUR_MODE_FALLBACK"):
            try:
                found = list(_plans(handle, graph, mode))
            except KernelError:
                continue
            if found:
                break
        else:
            raise KernelError(f"cuDNN has no engine for {key}")
        best, took, config = Choice(mode, found[0][0]), float("inf"), found[0][3]
        if timed:

            def filled(dims):
                t = torch.randn(dims, device=key.device).to(key.dtype)
                return t.contiguous(memory_format=_CL)

            per_channel = (1, key.w_dims[0], 1, 1)
            tensors = [
                filled(key.x_dims),
                filled(key.w_dims) * 0.05,
                filled(per_channel),
                filled(key.y_dims),
                filled(per_channel) if key.scaled else None,
                filled(key.y_dims) if key.residual else None,
            ]

            def seconds(plan: int, size: int, choice: Choice) -> float:
                scratch = torch.empty(size, dtype=torch.uint8, device=key.device)
                candidate = Kernel(key, handle, plan, ids, size, choice, scratch)
                try:
                    return _replayed(candidate, tensors, 5 * took + 100e-6)
                except RuntimeError:
                    return float("inf")

            for at, plan, size, of in found:
                choice = Choice(mode, at)
                spent = seconds(plan, size, choice)
                if spent < took:
                    best, took, config = choice, spent, of
            if took == float("inf"):
                raise KernelError(f"no engine of cuDNN's for {key} ran")
            if KNOBS > 0 and _spent[0] < SEARCH_SECONDS:
                start = time.perf_counter()
                try:
                    index, values = _knobs(graph, config)
                except KernelError:
                    values = []
                for value in values:
                    try:
                        plan, size = _knob_plan(handle, graph, index, value)
                    except KernelError:
                        continue
                    choice = Choice(mode, best.at, index, value)
                    spent = seconds(plan, size, choice)
                    _drop([plan])
                    if spent < took:
                        best, took = choice, spent
                _spent[0] += time.perf_counter() - start
        _drop([plan for _, plan, _, _ in found])
    return best


def choose(key: Key) -> Choice:
    """The engine of ``key``: searched for now, by time, if the process has
    none for it yet. For a pass, where it lowers; nothing a region runs
    calls it."""
    choice = _choices.get(key)
    if choice is None:
        choice = _choices[key] = _choose(key, True)
    return choice


def kernel(key: Key) -> Kernel:
    """The kernel of ``key`` for the current stream of its device, of the
    key's engine. It times nothing."""
    handle = _handle(key.device)
    made = _kernels.get((handle, key))
    if made is None:
        choice = _choices.get(key)
        if choice is None:
            choice = _choices[key] = _choose(key, False)
        graph, ids = _graph(handle, key)
        if choice.engine is not None and choice.knob is not None:
            plan, size = _knob_plan(handle, graph, choice.engine, choice.knob)
            made = Kernel(key, handle, plan, ids, size, choice)
        else:
            for _, plan, size, _ in _plans(handle, graph, choice.mode, choice.at):
                made = Kernel(key, handle, plan, ids, size, choice)
        if made is None:
            raise KernelError(f"the engine chosen for {key} cannot be built again")
        _kernels[handle, key] = made
    return made


def compiled(source: str, name: str) -> Any:
    """The kernel ``name`` of ``source``, compiled by NVRTC on the current
    device."""
    try:
        return torch.cuda._compile_kernel(source, name)
    except (RuntimeError, OSError) as e:
        raise KernelError(f"NVRTC could not make {name}: {e}") from e


def launch(
    made: Any,
    blocks: int,
    threads: int,
    pointers: list[int],
    ints: list[int],
    floats: list[float],
    shared: int = 0,
) -> None:
    """Launches ``blocks`` blocks of ``threads`` threads of a kernel made
    by ``compiled`` on the current stream, each with ``shared`` bytes of
    dynamic shared memory. Its parameters are pointers, then ints, then
    floats; a pointer is handed as the address it is."""
    values = [
        *map(ctypes.c_void_p, pointers),
        *map(ctypes.c_int, ints),
        *map(ctypes.c_float, floats),
    ]
    array = (ctypes.c_void_p * len(values))(*map(ctypes.addressof, values))
    driver = torch.cuda._utils._get_gpu_runtime_library()
    stream = torch.cuda.current_stream()._as_parameter_
    grid = (blocks, 1, 1, threads, 1, 1)
    status = driver.cuLaunchKernel(made.func, *grid, shared, stream, array, None)
    check(status, "cuLaunchKernel", "the CUDA driver did not launch the kernel")
