# Owner(s): ["module: inductor"]

import torch
from torch._dynamo.utils import counters
from torch._functorch._aot_autograd.autograd_cache import AOTAutogradCache
from torch._inductor import config
from torch._inductor.codecache import PyCodeCache
from torch._inductor.constant_folding import fold_constructor_subgraphs
from torch._inductor.fx_passes.post_grad import post_grad_passes
from torch._inductor.fx_utils import get_node_storage
from torch._inductor.test_case import run_tests, TestCase
from torch._inductor.utils import clear_caches, fresh_cache, run_and_get_code
from torch._inductor.virtualized import V
from torch.fx.experimental.proxy_tensor import make_fx
from torch.testing import FileCheck
from torch.testing._internal.common_device_type import (
    instantiate_device_type_tests,
    skipCPUIf,
)
from torch.testing._internal.common_utils import (
    DeterministicGuard,
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
)
from torch.testing._internal.triton_utils import requires_cuda_and_triton


@torch.library.custom_op("test_constant_folding::add_table", mutates_args=())
def add_table(x: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    return x + table


@add_table.register_fake
def _(x, table):
    return torch.empty_like(x)


def cu_seqlens(device):
    """`[0, 1536, 3072]` for two packed sequences of 1536 tokens, built from constructors only."""
    positions = torch.arange(1536, dtype=torch.int32, device=device).repeat(2)
    is_start = positions == 0
    start_index = is_start.cumsum(0) - 1
    slot = torch.where(is_start & (start_index < 2), start_index, 3)
    token_index = torch.arange(3072, dtype=torch.int32, device=device)
    out = torch.full([4], 3072, dtype=torch.int32, device=device)
    return out.scatter(0, slot, token_index)[:3]


def rope_frequencies(dim, device):
    exponent = torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim
    return 1.0 / (10000.0**exponent)


def rope_angles(positions):
    return positions[..., None] * rope_frequencies(56, positions.device)


def num_folded():
    return counters["inductor"]["folded_constructor_constants"]


class TestFoldConstructorSubgraphsGraph(TestCase):
    """Calls the pass on CPU graphs traced by `make_fx`."""

    hw_classification = HardwareClassification.GENERIC

    @parametrize(
        "case",
        [
            "written_in_place",
            "resize",
            "irecv",
            "index_out_of_bounds",
            "negative_int_power",
        ],
    )
    def test_not_folded(self, case):
        def fn(x):
            table = torch.arange(16.0).cumsum(0)
            if case == "written_in_place":
                table.add_(1)
            elif case == "resize":
                # resize returns uninitialized memory past the 4 values.
                table = torch.ops.aten.resize.default(torch.arange(4.0), [16])
            elif case == "index_out_of_bounds":
                # Eager raises IndexError; the compiled kernel checks the index when it runs.
                table = table.index_select(0, torch.full([1], 99))
            elif case == "negative_int_power":
                # Eager raises RuntimeError on integer negative power; folding skips it.
                table = torch.arange(1, 17).pow(-1).cumsum(0)
            else:
                # The functional irecv writes the received values into its input.
                received = torch.ops._c10d_functional.irecv.default(table, 0, 0, "0")
                x = x + torch.ops._c10d_functional.wait_tensor.default(received)
            return x + table

        counters.clear()
        gm = make_fx(fn, tracing_mode="fake")(torch.randn(16))
        self.assertFalse(fold_constructor_subgraphs(gm, max_bytes=64 * 1024))
        if case in ("index_out_of_bounds", "negative_int_power"):
            self.assertEqual(counters["inductor"]["constructor_fold_eager_errors"], 1)

    @parametrize("existing", ["buffer", "parameter"])
    def test_name_taken(self, existing):
        def fn(x):
            return x + torch.arange(16.0).cumsum(0)

        gm = make_fx(fn, tracing_mode="fake")(torch.randn(16))
        if existing == "buffer":
            gm.register_buffer("_folded_cumsum", torch.zeros(1))
        else:
            gm.register_parameter("_folded_cumsum", torch.nn.Parameter(torch.zeros(1)))
        fold_constructor_subgraphs(gm, max_bytes=64 * 1024)

        (constant_node,) = gm.graph.find_nodes(op="get_attr")
        self.assertNotEqual(constant_node.target, "_folded_cumsum")
        self.assertEqual(
            getattr(gm, constant_node.target), torch.arange(16.0).cumsum(0)
        )
        self.assertEqual(gm._folded_cumsum, torch.zeros(1))

    def test_constant_is_not_inference_tensor(self):
        def fn(x):
            return x + torch.arange(16.0).cumsum(0)

        gm = make_fx(fn, tracing_mode="fake")(torch.randn(16))

        with torch.inference_mode():
            fold_constructor_subgraphs(gm, max_bytes=64 * 1024)

        (constant_node,) = gm.graph.find_nodes(op="get_attr")
        self.assertFalse(getattr(gm, constant_node.target).is_inference())

    def test_hop_and_non_first_arg_alias_clones_constant(self):
        from torch._ops import HigherOrderOperator

        class _PassthroughHOP(HigherOrderOperator):
            def __call__(self, *args, **kwargs):
                return super().__call__(*args, **kwargs)

        passthrough_hop = _PassthroughHOP("_test_const_fold_passthrough")

        # HOP passing through a folded constant must clone it before returning.
        gm_hop = make_fx(
            lambda x: (x, torch.arange(16.0).cumsum(0)), tracing_mode="fake"
        )(torch.randn(16))
        (cumsum_node,) = gm_hop.graph.find_nodes(
            op="call_function", target=torch.ops.aten.cumsum.default
        )
        out_node = gm_hop.graph.output_node()
        with gm_hop.graph.inserting_before(out_node):
            hop_node = gm_hop.graph.call_function(passthrough_hop, (cumsum_node,))
        out_node.args = ((out_node.args[0][0], hop_node),)

        self.assertTrue(fold_constructor_subgraphs(gm_hop, max_bytes=64 * 1024))
        self.assertEqual(
            len(
                gm_hop.graph.find_nodes(
                    op="call_function", target=torch.ops.aten.clone.default
                )
            ),
            1,
        )

        # OpOverload whose schema aliases a non-first argument must also clone.
        with torch.library._scoped_library("_test_const_fold_alias", "DEF") as lib:
            lib.define("alias_second(Tensor a, Tensor(b) b) -> Tensor(b)")
            op = torch.ops._test_const_fold_alias.alias_second.default
            gm_alias = make_fx(
                lambda x: (x, torch.arange(16.0).cumsum(0)), tracing_mode="fake"
            )(torch.randn(16))
            (x_node,) = gm_alias.graph.find_nodes(op="placeholder")
            (cumsum_node,) = gm_alias.graph.find_nodes(
                op="call_function", target=torch.ops.aten.cumsum.default
            )
            out_node = gm_alias.graph.output_node()
            with gm_alias.graph.inserting_before(out_node):
                alias_node = gm_alias.graph.call_function(op, (x_node, cumsum_node))
            out_node.args = ((alias_node,),)

            self.assertTrue(fold_constructor_subgraphs(gm_alias, max_bytes=64 * 1024))
            self.assertEqual(
                len(
                    gm_alias.graph.find_nodes(
                        op="call_function", target=torch.ops.aten.clone.default
                    )
                ),
                1,
            )

    def test_impure_op_not_folded(self):
        from torch.fx.node import _side_effectful_functions

        gm = make_fx(lambda x: x + torch.arange(16.0).cumsum(0), tracing_mode="fake")(
            torch.randn(16)
        )
        _side_effectful_functions.add(torch.ops.aten.cumsum.default)
        try:
            self.assertFalse(fold_constructor_subgraphs(gm, max_bytes=64 * 1024))
        finally:
            _side_effectful_functions.discard(torch.ops.aten.cumsum.default)

    # reinplace also refreshes the fake tensors; disabled, it can't hide a stale storage.
    @config.patch(disabled_passes="reinplace_inplaceable_ops")
    def test_view_of_returned_constant_has_clone_storage(self):
        def fn(x):
            table = torch.arange(16.0).cumsum(0)
            return x + table, table[:8]

        gm = make_fx(fn, tracing_mode="fake")(torch.randn(16))
        (x,) = gm.graph.find_nodes(op="placeholder")
        with V.set_fake_mode(x.meta["val"].fake_mode):
            post_grad_passes(gm, is_inference=True)

        (clone,) = gm.graph.find_nodes(
            op="call_function", target=torch.ops.aten.clone.default
        )
        (view,) = gm.graph.find_nodes(
            op="call_function", target=torch.ops.aten.slice.Tensor
        )
        self.assertEqual(get_node_storage(view), get_node_storage(clone))


instantiate_parametrized_tests(TestFoldConstructorSubgraphsGraph)


class TestFoldConstructorSubgraphs(TestCase):
    """Compiles functions with constructor-only subgraphs on each device."""

    hw_classification = HardwareClassification.ACCELERATOR

    def setUp(self):
        super().setUp()
        counters.clear()

    def _assert_matches_eager(self, fn, *args):
        """Compile `fn` and check it against eager bit for bit."""
        self.assertEqual(torch.compile(fn)(*args), fn(*args), atol=0, rtol=0)

    def test_folds_cumsum(self, device):
        def fn(x):
            return x + torch.arange(16, device=device).cumsum(0)

        self._assert_matches_eager(fn, torch.randn(16, device=device))
        self.assertEqual(num_folded(), 1)

    @parametrize(
        "case",
        [
            "lone_arange",
            "lone_zeros",
            "cheap_pointwise",
            "over_max_bytes",
            "dynamic_shape",
            "random",
            "index_math",
        ],
    )
    @config.patch(constant_fold_constructor_subgraphs_max_bytes=1024)
    def test_not_folded(self, device, case):
        def fn(x):
            n = x.shape[0]
            if case == "lone_arange":
                table = torch.arange(n, device=device)
            elif case == "lone_zeros":
                table = torch.zeros(n, device=device)
            elif case == "cheap_pointwise":
                table = torch.arange(n, device=device) * 2 + 1
            elif case == "index_math":
                # flip, cat, repeat and pad: Inductor computes each value from its index.
                positions = torch.arange(n // 4, device=device)
                table = torch.cat([positions.flip(0), positions]).repeat(2)
                table = torch.nn.functional.pad(table[1:-1], (1, 1))
            elif case == "over_max_bytes":
                # 129 int64 values: 1032 bytes
                table = torch.arange(129, device=device).cumsum(0)[:n]
            elif case == "dynamic_shape":
                table = torch.arange(n, device=device).cumsum(0)
            else:
                table = torch.rand(n, device=device).cumsum(0)
            return x + table

        x = torch.randn(64, device=device)
        compiled = torch.compile(fn, dynamic=case == "dynamic_shape")
        if case == "random":
            self.assertNotEqual(compiled(x), compiled(x))
        else:
            self.assertEqual(compiled(x), fn(x), atol=0, rtol=0)
        self.assertEqual(num_folded(), 0)

    @parametrize("warn_only", [False, True])
    def test_deterministic_algorithms(self, device, warn_only):
        def fn(x):
            return x + torch.arange(16, device=device).cumsum(0)

        # With warn_only, eager can still run a nondeterministic kernel (CUDA
        # scatter_reduce "prod"), so nothing folds.
        with DeterministicGuard(True, warn_only=warn_only):
            self._assert_matches_eager(fn, torch.randn(16, device=device))
        self.assertEqual(num_folded(), 0 if warn_only else 1)

    @parametrize("emulate_precision_casts", [False, True])
    def test_low_precision_chain(self, device, emulate_precision_casts):
        def fn(x):
            # Eager rounds the result of each bf16 op. Inductor keeps fp32 between them,
            # unless emulate_precision_casts.
            angles = (torch.arange(256.0, device=device) / 37 - 3).bfloat16()
            return x + angles.mul(8).cos()

        x = torch.randn(256, device=device)
        with config.patch(emulate_precision_casts=emulate_precision_casts):
            out = torch.compile(fn)(x)
        if emulate_precision_casts:
            self.assertEqual(out, fn(x), atol=0, rtol=0)
        self.assertEqual(num_folded(), 1 if emulate_precision_casts else 0)

    def test_fp32_table_cast_to_bf16(self, device):
        def fn(x):
            # The fp32 table folds, the cast does not: eager would round the table to
            # bf16, while Inductor keeps it in fp32 inside the add.
            return x + rope_frequencies(56, device).bfloat16()

        x = torch.randn(28, device=device, dtype=torch.bfloat16)
        out = torch.compile(fn)(x)
        self.assertEqual(num_folded(), 1)

        torch._dynamo.reset()
        with config.patch(constant_fold_constructor_subgraphs=False):
            self.assertEqual(out, torch.compile(fn)(x), atol=0, rtol=0)

    @config.patch(constant_fold_constructor_subgraphs_max_bytes=128)
    def test_graph_bytes_capped(self, device):
        def fn(x):
            # Two 16-value int64 tables, 128 bytes each: only the first fits the cap.
            first = torch.arange(16, device=device).cumsum(0)
            second = torch.arange(16, 32, device=device).cumsum(0)
            return x + first, x + second

        self._assert_matches_eager(fn, torch.randn(16, device=device))
        self.assertEqual(num_folded(), 1)

    @parametrize("case", ["searchsorted", "custom_op", "linalg_inv"])
    def test_constant_read_by_fallback_kernel(self, device, case):
        def fn(x):
            # 16 values: Inductor keeps it as a buffer instead of inlining its values.
            table = torch.arange(1.0, 17.0, device=device).cumsum(0)
            if case == "searchsorted":
                return torch.searchsorted(table, x)
            if case == "custom_op":
                return add_table(x, table)
            matrix = table.reshape(4, 4) + torch.eye(4, device=device) * 100
            return x.reshape(4, 4) @ torch.linalg.inv(matrix)

        x = torch.rand(16, device=device) * 100
        compiled = torch.compile(fn)(x)

        if case == "linalg_inv":
            self.assertEqual(compiled, fn(x))
        else:
            self.assertEqual(compiled, fn(x), atol=0, rtol=0)
        self.assertGreaterEqual(num_folded(), 1)

    @skipCPUIf(True, "every process can run eager on the CPU")
    def test_missing_device_not_folded(self, device):
        # An ordinal past the last device: the trace runs on fake tensors, eager can't run.
        missing = torch.device(
            torch.device(device).type, torch.accelerator.device_count()
        )

        def fn(x):
            return x + torch.arange(16, device=missing).cumsum(0).to(x.device)

        gm = make_fx(fn, tracing_mode="fake")(torch.randn(16, device=device))
        self.assertFalse(fold_constructor_subgraphs(gm, max_bytes=64 * 1024))

    @parametrize("returned", ["constant", "view"])
    def test_mutating_output_keeps_constant(self, device, returned):
        def fn():
            table = torch.arange(16, device=device).cumsum(0)
            return table if returned == "constant" else table[:8]

        compiled = torch.compile(fn)
        compiled().add_(100)
        self.assertEqual(compiled(), fn(), atol=0, rtol=0)
        self.assertEqual(num_folded(), 1)

    def test_index_put_keeps_constant(self, device):
        def fn(index, values):
            table = torch.arange(16, device=device).cumsum(0)
            table[index] = values
            return table * 2

        compiled = torch.compile(fn)
        values = torch.full([2], 100, device=device)
        for index in ([1, 3], [5, 7]):
            index = torch.tensor(index, device=device)
            self.assertEqual(compiled(index, values), fn(index, values))
        self.assertEqual(num_folded(), 1)

    @config.patch(fx_graph_cache=True, fx_graph_remote_cache=False)
    def test_fx_graph_cache_hit(self, device):
        positions = torch.randn(64, device=device)
        with fresh_cache():
            self._assert_matches_eager(rope_angles, positions)
            self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 1)

            AOTAutogradCache.clear()
            PyCodeCache.cache_clear(purge=True)
            torch._dynamo.reset()
            clear_caches()
            self._assert_matches_eager(rope_angles, positions)
            self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 1)

    @config.patch(cpp_wrapper=True)
    def test_cpp_wrapper(self, device):
        def fn(positions):
            return cu_seqlens(device), rope_angles(positions)

        self._assert_matches_eager(fn, torch.randn(64, device=device))
        self.assertEqual(num_folded(), 2)

    def test_forward_backward(self, device):
        def fn(x, positions):
            angles = rope_angles(positions)
            return x * angles.cos() + x.flip(-1) * angles.sin()

        x = torch.randn(4, 128, 28, device=device, requires_grad=True)
        positions = torch.randn(4, 128, device=device)

        out = torch.compile(fn)(x, positions)
        (grad_x,) = torch.autograd.grad(out.sum(), x)

        expected_out = fn(x, positions)
        (expected_grad_x,) = torch.autograd.grad(expected_out.sum(), x)

        self.assertEqual(out, expected_out)
        self.assertEqual(grad_x, expected_grad_x)
        self.assertGreaterEqual(num_folded(), 1)


instantiate_device_type_tests(TestFoldConstructorSubgraphs, globals(), allow_xpu=True)


@requires_cuda_and_triton
class TestFoldConstructorSubgraphsTriton(TestCase):
    """Checks the Triton kernels and CUDA graphs of folded graphs."""

    hw_classification = HardwareClassification.CUDA

    def setUp(self):
        super().setUp()
        counters.clear()

    def test_cu_seqlens(self):
        def fn():
            return cu_seqlens("cuda")

        # Deterministic scatter is the slow path folding removes.
        with DeterministicGuard(True):
            out, (code,) = run_and_get_code(torch.compile(fn))
            self.assertEqual(out, fn(), atol=0, rtol=0)
        self.assertEqual(num_folded(), 1)
        self.assertEqual(code.count("def triton_"), 1)
        FileCheck().check_not("associative_scan").check_not("extern_kernels").run(code)

    def test_rope_frequencies(self):
        positions = torch.randn(2, 1536, device="cuda")
        out, (code,) = run_and_get_code(torch.compile(rope_angles), positions)
        self.assertEqual(out, rope_angles(positions), atol=0, rtol=0)
        self.assertEqual(num_folded(), 1)
        FileCheck().check_not("libdevice.pow").run(code)

    # cpp_wrapper skips CUDA graphs for its own reason: it lacks graph partition support.
    @config.patch(cpp_wrapper=False)
    def test_cudagraphs(self):
        def fn(positions):
            return cu_seqlens("cuda"), rope_angles(positions)

        compiled = torch.compile(fn, mode="reduce-overhead")
        positions = torch.randn(64, device="cuda")
        for _ in range(3):
            self.assertEqual(compiled(positions), fn(positions), atol=0, rtol=0)
        self.assertEqual(num_folded(), 2)
        self.assertEqual(counters["inductor"]["cudagraph_skips"], 0)

    def test_non_blocking_d2h_sync(self):
        # Folding a non-blocking D2H copy must sync before copying on CPU.
        def fn():
            return (
                torch.arange(16, device="cuda").cumsum(0).to("cpu", non_blocking=True)
            )

        compiled = torch.compile(fn)
        expected = torch.arange(16).cumsum(0)
        self.assertEqual(compiled(), expected, atol=0, rtol=0)
        self.assertEqual(compiled(), expected, atol=0, rtol=0)

    def test_set_does_not_alias_folded_constant(self):
        # `inpt.set_(folded_const)` must receive a clone so later writes to
        # `inpt` never corrupt the folded module constant.
        def fn(x):
            c = torch.arange(16, device=x.device).cumsum(0)
            x.set_(c)
            return x

        compiled = torch.compile(fn)
        expected = torch.arange(16, device="cuda").cumsum(0)
        x1 = torch.empty(0, dtype=torch.int64, device="cuda")
        compiled(x1)
        self.assertEqual(x1, expected, atol=0, rtol=0)
        x1.fill_(-1)
        x2 = torch.empty(0, dtype=torch.int64, device="cuda")
        compiled(x2)
        self.assertEqual(x2, expected, atol=0, rtol=0)


if __name__ == "__main__":
    run_tests()
