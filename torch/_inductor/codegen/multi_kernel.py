# mypy: allow-untyped-defs
import functools
import logging
import math
import os
import pathlib
from typing import Any

import sympy

from torch._dynamo.utils import counters
from torch._inductor.ir import Buffer, MultiTemplateBuffer
from torch._inductor.metrics import get_metric_table, is_metric_table_enabled
from torch.utils._ordered_set import OrderedSet

from .. import config
from ..codecache import code_hash, CodeCacheFuture, get_path, write_atomic
from ..runtime.benchmarking import benchmarker, gpu_benchmark_lock
from ..utils import cache_on_self, IndentedBuffer
from ..virtualized import V
from .common import TensorArg, WorkspaceArg, WorkspaceZeroMode


log = logging.getLogger(__name__)


class MultiKernelState:
    """
    Maintain state of multi-kernel compilation so we don't define duplicated
    multi-kernel for the same set of sub-kernels.

    V.graph.wrapper_code has a reference to MultiKernelState instance.
    """

    def __init__(self, parent: "MultiKernelState | None" = None):
        self.subkernel_to_kernel_name = {}
        self.kernel_defs = IndentedBuffer()
        # Subgraph definitions land in the parent's output module, so number
        # them from the root state to avoid shadowing the parent's.
        self._root: MultiKernelState = self if parent is None else parent._root
        self._num_names = 0

    def define_dispatcher(self, multi_kernel: "DispatchedMultiKernel") -> str:
        """Register a multi-kernel whose sub-kernel is picked at run time by a
        dispatcher object in the generated module (BenchmarkedMultiKernel,
        SizeHintMultiKernel; see DispatchedMultiKernel), and return its name.

        Multi-kernels of the same type with the same sub-kernels share one name.
        Otherwise a new `multi_kernel_N` is assigned (numbered from the root state,
        since subgraph definitions land in the parent module) and two definitions
        are written to kernel_defs: the `arg_index` table (which call args each
        sub-kernel takes) and the dispatcher itself, e.g.
        `multi_kernel_0 = async_compile.multi_kernel(...)`, whose line the subclass
        writes in write_dispatcher. Nothing is written in the second pass of
        cpp-wrapper codegen.
        """
        # Prevent circular import
        from ..select_algorithm import TritonTemplateKernel

        kernels = multi_kernel.kernels
        kernel_names = tuple(k.kernel_name for k in kernels)
        key = (type(multi_kernel), kernel_names)
        if key in self.subkernel_to_kernel_name:
            return self.subkernel_to_kernel_name[key]

        # name the multi kernel based on the first kernel
        multi_kernel_name = f"multi_kernel_{self._root._num_names}"
        self._root._num_names += 1
        self.subkernel_to_kernel_name[key] = multi_kernel_name

        if V.graph.cpp_wrapper and not config.triton.autotune_at_compile_time:
            # we should not generate any python code for multi-kernel during
            # the second pass of cpp-wrapper.
            return multi_kernel_name

        arg_index: dict[int, list[slice]] = {}
        _, call_args, _, arg_types = kernels[0].args.python_argdefs()
        if isinstance(kernels[0], TritonTemplateKernel) and isinstance(
            kernels[0].output_node, MultiTemplateBuffer
        ):
            for i, kernel in enumerate(kernels):
                additional_call_args, _ = kernel.additional_call_args_and_types()
                if i not in arg_index:
                    arg_index[i] = []
                arg_index[i].append(slice(0, len(call_args)))
                arg_index[i].append(
                    slice(
                        len(call_args) + i * len(additional_call_args),
                        len(call_args) + (i + 1) * len(additional_call_args),
                    )
                )
        else:
            kernels[0].add_numel_to_call_args(multi_kernel_name, call_args, arg_types)
            for i in range(len(kernels)):
                arg_index[i] = [slice(0, len(call_args))]

        buf = self.kernel_defs
        buf.writeline("")
        buf.writeline("arg_index = {")
        for key, slice_list in arg_index.items():
            slice_reprs = ", ".join(repr(s) for s in slice_list)
            buf.writeline(f"    {key}: [{slice_reprs}],")
        buf.writeline("}")
        multi_kernel.write_dispatcher(buf, multi_kernel_name, kernel_names)

        if config.triton.autotune_at_compile_time:
            V.graph.wrapper_code.src_to_kernel["\n".join(kernel_names)] = (
                multi_kernel_name
            )

        return multi_kernel_name


def leaf_kernels(kernel: Any) -> list[Any]:
    """The compiled kernels behind kernel: itself, or a multi-kernel's sub-kernels."""
    return kernel.leaf_kernels() if isinstance(kernel, MultiKernelBase) else [kernel]


class MultiKernelBase:
    """
    This class maintains the compile time state for multi kernels.

    Assume we do codegen for a MultiKernel encapsulating kernel1 and kernel2.
    The generated definition for the multi-kernel will looks like:
    ```
    multi_kernel_kernel1 = MultiKernelCall(
        [kernel1, kernel2], multi_kernel_definition_code
    )
    ```

    Here is a concrete example: https://gist.github.com/shunting314/d9f3fb6bc6cee3dbae005825ca196d39

    Subclasses decide how the launched sub-kernel is picked: BenchmarkedMultiKernel and
    SizeHintMultiKernel are DispatchedMultiKernels, picked at run time by
    MultiKernelCall / SizeHintMultiKernelCall.
    ConditionalMultiKernel checks a size condition on every launch, inline in
    the wrapper.
    """

    kernels: list[Any]

    # need this since some code in inductor check if the kernel object has an args
    # attribute to decide if it's a non-null kernel.
    args: object = object()

    @property
    def kernel_name(self) -> str:
        raise NotImplementedError

    def leaf_kernels(self) -> list[Any]:
        """The compiled kernels, with nested multi-kernels expanded."""
        return [leaf for kernel in self.kernels for leaf in leaf_kernels(kernel)]

    @staticmethod
    def _merge_workspace_args(left: list[WorkspaceArg], right: list[WorkspaceArg]):
        if left == right:
            return left
        result = {x.inner_name: x for x in left}
        for arg in right:
            if arg.inner_name in result:
                result[arg.inner_name] = WorkspaceArg.maximum(
                    result[arg.inner_name], arg
                )
            else:
                result[arg.inner_name] = arg
        return [*result.values()]

    @staticmethod
    def merge_workspaces_inplace(kernels):
        if len(kernels) < 2:
            return
        # All kernels must share the same workspace
        workspace_args = functools.reduce(
            MultiKernelBase._merge_workspace_args,
            [kernel.args.workspace_args for kernel in kernels],
        )
        for kernel in kernels:
            kernel.args.workspace_args = workspace_args
        return workspace_args

    def codegen_nan_check(self):
        wrapper = V.graph.wrapper_code
        seen: OrderedSet[str] = OrderedSet()
        for k in self.leaf_kernels():
            _, call_args, precompile_args, _ = k.args.python_argdefs()
            for arg, precompile_arg in zip(call_args, precompile_args):
                if arg in seen:
                    continue
                seen.add(arg)
                if isinstance(precompile_arg, TensorArg):
                    wrapper.codegen_nan_assert(arg)

    @property
    def removed_buffers(self):
        return OrderedSet.intersection(*[k.removed_buffers for k in self.kernels])

    @property
    def inplaced_to_remove(self):
        return OrderedSet.intersection(*[k.inplaced_to_remove for k in self.kernels])

    @property
    @cache_on_self
    def inplace_update_buffers(self):
        """
        Make sure all kernels have the same inplace update mappings.
        """
        for k in self.kernels[1:]:
            if k.inplace_update_buffers != self.kernels[0].inplace_update_buffers:
                raise AssertionError(
                    "expected all kernels to share the same inplace_update_buffers"
                )
        return self.kernels[0].inplace_update_buffers

    def warn_mix_layout(self, kernel_name: str):
        pass


class DispatchedMultiKernel(MultiKernelBase):
    """
    A multi-kernel launched through a run-time dispatcher: the wrapper defines
    `multi_kernel_0 = async_compile.<kind>("multi_kernel_0", ...)` (written when
    kernel_name is first read) and launches `multi_kernel_0.run(...)`, and the
    dispatcher picks the sub-kernel. Subclasses choose the dispatcher by overriding
    write_dispatcher.
    """

    @functools.cached_property
    def kernel_name(self) -> str:  # type: ignore[override]
        # Registered on first use: the sub-kernels only have names once defined.
        return V.graph.wrapper_code.multi_kernel_state.define_dispatcher(self)

    def write_dispatcher(
        self, buf: IndentedBuffer, name: str, kernel_names: tuple[str, ...]
    ) -> None:
        """Write the module-level line that creates the dispatcher, e.g.
        `multi_kernel_0 = async_compile.multi_kernel(...)`: the run-time object that
        picks the sub-kernel on each `.run()`. `arg_index` is already defined above
        it."""
        raise NotImplementedError

    def launched_kernel_name(self) -> str:
        """The kernel the generated code actually launches.

        For the second pass of cpp-wrapper codegen the choice is already made,
        so the concrete subkernel is called directly and the dispatcher name
        never reaches the output. Anything naming the call -- a profiling guard
        as much as the call itself -- has to use this rather than kernel_name.
        """
        if V.graph.cpp_wrapper and not config.triton.autotune_at_compile_time:
            return MultiKernelCall.lookup_choice(self.kernel_name)
        return self.kernel_name

    def call_kernel(self, kernel_name):
        """
        Collect the union of arguments from all subkernels as the arguments
        for the multi-kernel.
        """
        # Prevent circular import
        from ..select_algorithm import TritonTemplateKernel

        if kernel_name != self.kernel_name:
            raise AssertionError(
                f"expected kernel_name == self.kernel_name, "
                f"got {kernel_name} != {self.kernel_name}"
            )
        V.graph.wrapper_code.write_triton_header_once()
        _, call_args, _, arg_types = self.kernels[0].args.python_argdefs()
        for kernel in self.kernels[1:]:
            _, other_call_args, _, other_arg_types = kernel.args.python_argdefs()
            if call_args != other_call_args:
                raise AssertionError((call_args, other_call_args))
            if arg_types != other_arg_types:
                raise AssertionError(
                    f"expected arg_types == other_arg_types, "
                    f"got {arg_types} != {other_arg_types}"
                )

        kernel_name = self.launched_kernel_name()

        if isinstance(self.kernels[0], TritonTemplateKernel) and isinstance(
            self.kernels[0].output_node, MultiTemplateBuffer
        ):
            # For matmuls the grid arguments are passed in as additional arguments
            # to the kernel run method. These grids change based on the various
            # parameters of the matmul. So we need to pass each kernel's grid into
            # the multi call kernel.
            multi_call_args = call_args
            multi_call_arg_types = arg_types
            for kernel in self.kernels:
                additional_call_args, additional_arg_types = (
                    kernel.additional_call_args_and_types()
                )
                multi_call_args.extend(list(additional_call_args))
                multi_call_arg_types.extend(list(additional_arg_types))
        else:
            # numels for all subkernels should be the same. Use kernels[0] here
            self.kernels[0].add_numel_to_call_args(kernel_name, call_args, arg_types)
            multi_call_args = call_args
            multi_call_arg_types = arg_types

        for ws in self.kernels[0].args.workspace_args:
            V.graph.wrapper_code.generate_workspace_allocation(ws)

        inductor_meta = (
            {"asserts_need_real_inputs": True}
            if any(kernel.asserts_need_real_inputs for kernel in self.kernels)
            else None
        )
        if V.graph.cpp_wrapper:
            # We have already selected the best kernel at compile time
            # so we only have one set of call args. NB: this currently
            # doesn't work with MultiTemplateBuffer kernels. @bobrenjc93
            # will add it in a subsequent PR.
            V.graph.wrapper_code.generate_kernel_call(
                kernel_name, call_args, arg_types=arg_types, inductor_meta=inductor_meta
            )
        else:
            V.graph.wrapper_code.generate_kernel_call(
                kernel_name,
                multi_call_args,
                arg_types=multi_call_arg_types,
                inductor_meta=inductor_meta,
            )

        for ws in reversed(self.kernels[0].args.workspace_args):
            V.graph.wrapper_code.generate_workspace_deallocation(ws)


class BenchmarkedMultiKernel(DispatchedMultiKernel):
    """Benchmarks the sub-kernels on the first call and keeps the fastest."""

    def __init__(self, kernels):
        if len(kernels) < 2:
            raise AssertionError(f"expected at least 2 kernels, got {len(kernels)}")

        self.kernels = kernels

    def write_dispatcher(
        self, buf: IndentedBuffer, name: str, kernel_names: tuple[str, ...]
    ) -> None:
        buf.writeline(f"{name} = async_compile.multi_kernel({name!r}, [")
        with buf.indent():
            for kernel_name in kernel_names:
                buf.writeline(f"{kernel_name},")
        buf.writeline("], arg_index=arg_index)")


# The previous name, still imported by code outside torch.
MultiKernel = BenchmarkedMultiKernel


class MultiKernelCall:
    """
    This class is called at run time to actually run the kernel
    """

    _bound_run: Any = None

    def __init__(self, multi_kernel_name, kernels, arg_index):
        if len(kernels) < 1:
            raise AssertionError(f"expected at least 1 kernel, got {len(kernels)}")
        self._kernels = kernels
        self.multi_kernel_name = multi_kernel_name
        self._bound_run = None

        self.disable_cache = os.environ.get(
            "TORCHINDUCTOR_DISABLE_MULTI_KERNEL_CACHE"
        ) == "1" or is_metric_table_enabled("persistent_red_perf")

        self.picked_kernel = None
        self.arg_index = arg_index
        if config.triton.multi_kernel > 1:
            # manually force a subkernel to ease perf testing
            picked_by_config = config.triton.multi_kernel - 2
            if picked_by_config >= len(self._kernels):
                raise AssertionError(
                    f"expected picked_by_config < len(self._kernels), "
                    f"got {picked_by_config} >= {len(self._kernels)}"
                )
            # pyrefly: ignore [bad-assignment]
            self.picked_kernel = picked_by_config
        elif not self.disable_cache:
            self.load_cache()

        self._recorded = False

    def cache_file_path(self):
        key = code_hash(
            ",".join(
                [
                    # Coordinate descent changes the tuned sub-kernel without changing its Triton source.
                    f"{k.fn.cache_key}{k.size_hints!r}{k.triton_meta!r}"
                    f"{':cd' if k.inductor_meta.get('coordinate_descent_tuning') else ''}"
                    for k in self.kernels
                ]
            )
        )
        _, _, path = get_path(key, "picked_kernel")
        return pathlib.Path(path)

    def load_cache(self):
        if self.picked_kernel is not None:
            raise AssertionError("expected self.picked_kernel to be None")
        path = self.cache_file_path()
        if path.exists():
            with path.open() as fd:
                # pyrefly: ignore [bad-assignment]
                self.picked_kernel = int(fd.read())
                # pyrefly: ignore [unsupported-operation]
                if not (
                    self.picked_kernel >= 0 and self.picked_kernel < len(self._kernels)
                ):
                    raise AssertionError(
                        f"expected 0 <= picked_kernel < {len(self._kernels)}, "
                        f"got {self.picked_kernel}"
                    )
                log.debug(
                    "Load picked kernel %d from cache file %s", self.picked_kernel, path
                )

    def store_cache(self):
        if self.picked_kernel is None:
            raise AssertionError("expected self.picked_kernel to not be None")
        path = self.cache_file_path()
        path.parent.mkdir(parents=True, exist_ok=True)

        write_atomic(path, str(self.picked_kernel))
        log.debug("Store picked kernel %d to cache file %s", self.picked_kernel, path)

    @property
    def kernels(self):
        """
        Read results from future.

        This should be called after parallel compilation is done.
        In case you call this before compilation is done,
        it may slow down the parallel compilation.
        """
        for i, kernel in enumerate(self._kernels):
            if isinstance(kernel, CodeCacheFuture):
                self._kernels[i] = kernel.result()
        # An optional sub-kernel that failed to compile comes back as its exception.
        failed = [k for k in self._kernels if isinstance(k, Exception)]
        if failed:
            log.debug("Dropping sub-kernels of %s: %s", self.multi_kernel_name, failed)
            counters["inductor"]["multi_kernel_sub_kernel_dropped"] += len(failed)
            kept = [
                i for i, k in enumerate(self._kernels) if not isinstance(k, Exception)
            ]
            self._kernels = [self._kernels[i] for i in kept]
            self.arg_index = {new: self.arg_index[old] for new, old in enumerate(kept)}

        return self._kernels

    @gpu_benchmark_lock
    def benchmark_sub_kernels(self, *args, **kwargs):
        """
        Benchmark all the sub kernels and return the execution time
        (in milliseconds) for each of time.

        Unit test may mock this method to force a specific kernel to
        be picked.
        """

        def wrap_fn(kernel, index):
            def inner():
                filtered_args = self._get_filtered_args(args, index)
                args_clone, kwargs_clone = kernel.clone_args(*filtered_args, **kwargs)
                if "stream" in kwargs_clone:
                    # CUDA graph benchmarking captures on a side stream; launch on
                    # the stream current at call time so the kernel is captured.
                    device_interface = kernel.get_device_interface()
                    kwargs_clone["stream"] = device_interface.get_raw_stream(
                        device_interface.current_device()
                    )
                return kernel.run(*args_clone, **kwargs_clone)

            return inner

        return [
            benchmarker.benchmark(
                wrap_fn(kernel, index),
                # Currently the kernel type must be a CachingAutotuner
                device=kernel.device_props.type,
                rep=40,
            )
            for index, kernel in enumerate(self.kernels)
        ]

    def _get_filtered_args(self, args, index):
        """
        We pass in all arguments to all kernels into the MultiKernelCall
        so when invoking a particular kernel we need to filter to only the
        arguments for that specific kernel.
        """

        # This is sometimes invoked at runtime where V.graph is
        # a NullHandler
        if hasattr(V.graph, "cpp_wrapper") and V.graph.cpp_wrapper:
            # for cpp-wrapper, we should not filter the args since
            # we already have chosen a single kernel and arg set.
            return args
        return [item for s in self.arg_index[index] for item in args[s]]

    # record_choice and lookup_choice are helper functions for cpp-wrapper
    # codegen. The first pass use record_choice to keep the choice and
    # the second pass do lookup by calling lookup_choice.
    #
    # An alternative that reused the multi-kernel cache does not work well
    # since during codegen of the second pass, it's very hard to know the
    # path for the cache file. Also reading the cache file needs to do some IO
    # which can be slower.
    @staticmethod
    def record_choice(multi_kernel_name: str, picked_kernel_name: str):
        """
        Record the multi-kernel choice for cpp-wrapper after autotuning

        We should do nothing if this function is not called during codegen.
        """
        from torch._inductor.graph import GraphLowering

        if not isinstance(V.graph, GraphLowering):
            return

        if not V.graph.record_multi_kernel_choice:
            return

        V.graph.multi_kernel_to_choice[multi_kernel_name] = picked_kernel_name

    @staticmethod
    def lookup_choice(multi_kernel_name: str) -> str:
        # this should always been done during cpp-wrapper codegen
        if not (
            V.graph.record_multi_kernel_choice
            and multi_kernel_name in V.graph.multi_kernel_to_choice
        ):
            raise AssertionError(
                f"expected multi_kernel_name {multi_kernel_name} to be recorded "
                f"during cpp-wrapper codegen"
            )
        # there should be no miss
        return V.graph.multi_kernel_to_choice[multi_kernel_name]

    def run(self, *args, **kwargs):
        if self._bound_run is not None:
            return self._bound_run(*args, **kwargs)
        if self.picked_kernel is None and len(self.kernels) == 1:
            self.picked_kernel = 0
        if self.picked_kernel is None:
            timings = self.benchmark_sub_kernels(*args, **kwargs)
            self.picked_kernel = timings.index(min(timings))
            # Avoid noisy TMA picks on short baselines (< 20 us).
            if timings[0] < 0.02 and self.kernels[self.picked_kernel].inductor_meta.get(
                "tma_variant"
            ):
                self.picked_kernel = 0
            k0 = self.kernels[0]
            log.debug(
                "pick %dth sub-kernel in %s. Size hints %s. Reduction hint %s. Timings %s",
                self.picked_kernel,
                [k.inductor_meta.get("kernel_name") for k in self.kernels],
                k0.size_hints,
                k0.inductor_meta.get("reduction_hint"),
                timings,
            )
            get_metric_table("persistent_red_perf").add_row(
                functools.partial(self._metrics_table_row, timings)
            )

            if not self.disable_cache:
                self.store_cache()

        if not self._recorded:
            self._recorded = True
            picked_kernel_name = self.kernels[self.picked_kernel].inductor_meta.get(
                "kernel_name"
            )
            if picked_kernel_name is None:
                raise AssertionError("expected picked_kernel_name to not be None")
            self.record_choice(self.multi_kernel_name, picked_kernel_name)

        run = self.kernels[self.picked_kernel].run
        filtered_args = self._get_filtered_args(args, self.picked_kernel)
        run(*filtered_args, **kwargs)
        if self.arg_index[self.picked_kernel] == [slice(0, len(args))]:
            self._bound_run = run

    def use_first_config(self, stream):
        """Choose a sub-kernel without benchmarking, and keep its first config.
        Returns whether autotuning would have had a choice to make.

        For sub-kernels that the compile-time autotune block cannot launch on its
        generated tensors, when the C++ wrapper needs the choice at compile time.
        """
        unpicked = self.picked_kernel is None
        if unpicked:
            self.picked_kernel = 0
        kernel = self.kernels[self.picked_kernel]
        had_choices = kernel.use_first_config(stream)
        self.record_choice(self.multi_kernel_name, kernel.inductor_meta["kernel_name"])
        return unpicked or had_choices

    def _metrics_table_row(self, timings):
        def get_kernel_path(k):
            return k.fn.fn.__code__.co_filename

        k0 = self.kernels[0]
        row = {
            "size_hints": k0.size_hints,
            "reduction_hint": k0.inductor_meta.get("reduction_hint"),
        }
        max_kernels = 4
        if len(timings) > max_kernels:
            raise AssertionError(
                f"expected len(timings) <= {max_kernels}, got {len(timings)}"
            )
        for i in range(max_kernels):
            if i < len(self.kernels):
                row[f"kernel{i}_path"] = get_kernel_path(self.kernels[i])
                row[f"kernel{i}_latency"] = timings[i]
            else:
                row[f"kernel{i}_path"] = ""
                row[f"kernel{i}_latency"] = ""
        return row


class SizeHintMultiKernel(DispatchedMultiKernel):
    """
    Version of multi-kernel that generates kernels based on specified size hints.
    Currently only performs 1-d search over hints; doesn't perform combinatorial n-d search
    if n > 1 dynamic dimensions are specified.

    e.g. matmul([s0, s1], [s1, s2]) with size-hints [64, 256] only generates 2 kernels,
    based on tuning shapes ([64, 64], [64, 64]) and ([256, 256], [256, 256])
    """

    def __init__(self, kernels):
        if not (isinstance(kernels, dict) and len(kernels) >= 1):
            raise AssertionError("expected kernels to be a non-empty dict")

        self.kernels, self.kernel_shape_keys = [], []
        for shape_key, kernel in kernels.items():
            self.kernels.append(kernel)
            self.kernel_shape_keys.append(shape_key)

    def write_dispatcher(
        self, buf: IndentedBuffer, name: str, kernel_names: tuple[str, ...]
    ) -> None:
        # Prevent circular import
        from ..select_algorithm import TritonTemplateKernel

        if not isinstance(self.kernels[0], TritonTemplateKernel):
            raise AssertionError("expected kernels[0] to be a TritonTemplateKernel")
        buf.writeline(f"{name} = async_compile.size_hint_multi_kernel({name!r}, {{")
        with buf.indent():
            for shape_key, kernel_name in zip(self.kernel_shape_keys, kernel_names):
                buf.writeline(f"{shape_key}: {kernel_name},")
        buf.writeline("}, arg_index=arg_index)")


def merge_launch_workspaces(kernel: Any) -> None:
    """Merge the workspaces of the leaf kernels that one launch of kernel may run,
    so they share one allocation. In a ConditionalMultiKernel, merge only within
    each choice: the first choice's workspaces are allocated before the `if`, and a
    later choice's in its own branch."""
    if isinstance(kernel, ConditionalMultiKernel):
        for choice in kernel.kernels:
            merge_launch_workspaces(choice)
    else:
        MultiKernelBase.merge_workspaces_inplace(leaf_kernels(kernel))


class ConditionalMultiKernel(MultiKernelBase):
    """
    Launches the first sub-kernel whose condition holds.

    Unlike BenchmarkedMultiKernel, the sub-kernels are not interchangeable: each one is only
    correct when its condition holds, so the wrapper checks the conditions on every
    launch instead of benchmarking once. Every input must match some condition: the
    last condition is True, or the conditions together must be provably exhaustive,
    in which case the last one is not checked at runtime. A sub-kernel can itself be
    a multi-kernel; each emits its own launch inside its branch.

    The wrapper plans the first choice's memory as for a single kernel: before the
    `if`, it allocates every buffer and workspace the first choice uses, with the
    usual memory planning and reuse. A later choice allocates what it needs beyond
    that in its branch, right before its launch, and frees it right after; those
    allocations are not memory-planned. So the common path goes first: it keeps the
    code and performance it would have as the only kernel, and the other choices may
    pay instead.
    """

    def __init__(self, choices: list[tuple[sympy.Basic, Any]]):
        if len(choices) < 2:
            raise AssertionError(f"expected at least 2 choices, got {choices}")
        if choices[-1][0] is not sympy.true:
            if not V.graph.sizevars.statically_known_true(
                sympy.Or(*[cond for cond, _ in choices])
            ):
                raise AssertionError(
                    f"conditions must cover every input; add a True fallback: {choices}"
                )
            choices = [*choices[:-1], (sympy.true, choices[-1][1])]
        self.choices = choices
        self.kernels = [kernel for _, kernel in choices]
        # Before the `if`, the wrapper allocates every buffer the first choice stores.
        # It skips the first choice's removed_buffers, which that choice does not store
        # to memory. A later choice that stores one of those allocates it in its
        # branch, right before its launch, and frees it right after.
        removed = self.removed_buffers
        self.branch_buffers = [
            removed - self._choice_buffers(k, "removed_buffers") for k in self.kernels
        ]

    @staticmethod
    def _choice_buffers(kernel: Any, attr: str) -> OrderedSet[str]:
        """The buffer names in attribute attr of one choice, where attr is
        removed_buffers or inplaced_to_remove. A combo kernel keeps them on its
        sub-kernels, not on itself, so for a combo kernel this is the union of its
        sub-kernels' sets."""
        from .triton_combo_kernel import ComboKernel

        if isinstance(kernel, ComboKernel):
            return OrderedSet[str]().union(
                *(getattr(k, attr) for k in kernel.sub_kernels)
            )
        return getattr(kernel, attr)

    @property
    def removed_buffers(self):
        # The wrapper's memory planning reads this, as for any kernel, to skip
        # allocating and freeing these buffers outside the launch. It plans as if the
        # first choice were the only kernel, so these are the buffers the first choice
        # does not store to memory. A later choice that stores one of them allocates
        # and frees it in its own branch (branch_buffers), so the planning does not
        # need to see it.
        return self._choice_buffers(self.kernels[0], "removed_buffers")

    @property
    def inplaced_to_remove(self):
        # Like removed_buffers, for the planning of in-place outputs: those that the
        # first choice does not store to memory. A later choice can still store one
        # of them: its storage is the input's, which the wrapper allocates before the
        # `if` either way.
        return self._choice_buffers(self.kernels[0], "inplaced_to_remove")

    @property
    def kernel_name(self) -> str:
        # There is no dispatcher object to name, so this names the first
        # (highest-priority) choice; the wrapper comment and profiling scope use it,
        # and _record_other_choices_provenance records the other choices.
        return self.kernels[0].kernel_name

    def warn_mix_layout(self, kernel_name: str):
        # Every leaf reads the same buffers, so warn once.
        self.leaf_kernels()[0].warn_mix_layout(kernel_name)

    def call_kernel(self, kernel_name):
        """Codegen the launch of this kernel into the wrapper: one
        ConditionalKernelDispatchLine whose branches hold each sub-kernel's own launch.

        Each sub-kernel's call_kernel runs under capture_lines(), which collects the
        lines it writes (numel arguments and the launch) for its branch instead of
        adding them to the wrapper. capture_lines() leaves out workspace allocations,
        so they are written here. The first choice's workspaces are allocated before
        the `if` and freed after it, as for a single kernel. A later choice allocates
        its other workspaces in its branch, right before its launch, and frees them
        right after. A workspace allocated once per graph and kept zeroed
        (ZERO_PER_GRAPH, e.g. the semaphores of cooperative reductions) is shared by
        every kernel of the graph that uses it: a later choice uses the shared one if
        the first choice or an earlier kernel allocates it, and else allocates and
        zeroes it in its branch, so that the first choice does not pay for it.
        """
        from .wrapper import ConditionalKernelDispatchLine

        if kernel_name != self.kernel_name:
            raise AssertionError(f"expected {self.kernel_name}, got {kernel_name}")
        wrapper = V.graph.wrapper_code
        outside: list[WorkspaceArg] = []
        shared = OrderedSet[str](wrapper.allocated_workspaces)
        branches = []
        for i, ((cond, kernel), buffers) in enumerate(
            zip(self.choices, self.branch_buffers, strict=True)
        ):
            leaves = leaf_kernels(kernel)
            workspaces = leaves[0].args.workspace_args
            if any(k.args.workspace_args != workspaces for k in leaves):
                raise AssertionError(
                    "expected the leaves of a choice to share workspaces"
                )
            in_branch = []
            for ws in workspaces:
                per_graph = ws.zero_mode == WorkspaceZeroMode.ZERO_PER_GRAPH
                if i == 0 or (per_graph and ws.get_name() in shared):
                    outside.append(ws)
                    if per_graph:
                        shared.add(ws.get_name())
                else:
                    in_branch.append(ws)
            with wrapper.capture_lines() as lines:
                for name in buffers:
                    buffer = V.graph.get_buffer(name)
                    if not isinstance(buffer, Buffer):
                        raise AssertionError(f"expected a Buffer, got {buffer}")
                    wrapper.writeline(wrapper.make_buffer_allocation(buffer))
                for ws in in_branch:
                    wrapper.writeline(wrapper.make_buffer_allocation(ws))
                    if ws.zero_mode != WorkspaceZeroMode.UNINITIALIZED:
                        wrapper.writeline(wrapper.make_zero_buffer(ws.get_name()))
                kernel.call_kernel(kernel.kernel_name)
                if names := [*buffers, *(ws.get_name() for ws in in_branch)]:
                    wrapper.writeline(wrapper.make_free_by_names(names))
            cond_str = (
                None if cond is sympy.true else wrapper.codegen_python_sizevar(cond)
            )
            branches.append((cond_str, lines))
        for ws in outside:
            wrapper.generate_workspace_allocation(ws)
        wrapper.writeline(ConditionalKernelDispatchLine(wrapper, branches))
        for ws in reversed(outside):
            wrapper.generate_workspace_deallocation(ws)


class SizeHintMultiKernelCall(MultiKernelCall):
    """
    Runtime class for size-hint multi-kernels.
    Instead of having a plain list of kernels to benchmark over, keys them by input & output shapes,
    and optionally perform shape-based selection. The pre-generated kernel is chosen based on the shape keys,
    with the heuristic being log2 l1 distance between the pre-generated / runtime input & output shapes.
    """

    def __init__(self, multi_kernel_name, kernels, arg_index):
        super().__init__(multi_kernel_name, list(kernels.values()), arg_index)
        self._kernel_hints = list(kernels.keys())

        # Caches results for unique shapes.
        self._shape_cache = {}

    def _get_shape_cache_key(self, *args, **kwargs):
        """
        Generate a cache key based on tensor shapes for shape-specialized dispatch.
        """
        shapes = []
        for arg in args:
            if hasattr(arg, "shape"):
                shapes.append(tuple(arg.shape))
        return tuple(shapes)

    def _get_cached_shape_choice(self, cache_key):
        """
        Get cached kernel choice for a specific shape.
        """
        return self._shape_cache.get(cache_key)

    def _cache_shape_choice(self, cache_key, kernel_idx):
        """
        Cache kernel choice for a specific shape.
        """
        self._shape_cache[cache_key] = kernel_idx

    def _dist_heuristic(self, k1, k2):
        """
        log2 L1 distance heuristic for kernel selection.
        """

        def dist(x, y):
            lx = math.log2(x) if x > 0 else -1
            ly = math.log2(y) if y > 0 else -1
            return abs(lx - ly)

        out = 0
        for s1, s2 in zip(k1, k2):
            out += sum(dist(x, y) for x, y in zip(s1, s2))
        return out

    def run(self, *args, **kwargs):
        cache_key = self._get_shape_cache_key(*args, **kwargs)
        cached_choice = self._get_cached_shape_choice(cache_key)
        if cached_choice is not None:
            self.picked_kernel = cached_choice
            log.debug(
                "using cached shape-specialized choice %dth sub-kernel in %s. Cache key: %s",
                self.picked_kernel,
                [k.inductor_meta.get("kernel_name") for k in self.kernels],
                cache_key,
            )
        else:
            self._select_kernel_by_shape(*args, **kwargs)

        if not self._recorded:
            self._recorded = True
            picked_kernel_name = self.kernels[self.picked_kernel].inductor_meta.get(
                "kernel_name"
            )
            if picked_kernel_name is None:
                raise AssertionError("expected picked_kernel_name to not be None")
            self.record_choice(self.multi_kernel_name, picked_kernel_name)

        run = self.kernels[self.picked_kernel].run  # type: ignore[method-assign]
        filtered_args = self._get_filtered_args(args, self.picked_kernel)
        run(*filtered_args, **kwargs)

    def _select_kernel_by_shape(self, *args, **kwargs):
        """
        Benchmark kernels for a particular shape and return the
        best kernel for this shape.
        """
        shape_key = self._get_shape_cache_key(*args, **kwargs)
        dists = [
            self._dist_heuristic(shape_key, key) if key is not None else 2**62
            for key in self._kernel_hints
        ]
        # pyrefly: ignore [bad-assignment]
        self.picked_kernel = dists.index(min(dists))
        self._cache_shape_choice(shape_key, self.picked_kernel)
