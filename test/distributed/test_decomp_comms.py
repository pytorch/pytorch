# Owner(s): ["module: inductor"]
"""
Unit tests for decomp_gram_matrix_all_gather FX pass.

Verifies the pass transforms:
    all_gather(X_shard) -> wait -> slice -> [Gram compute] -> split -> getitem
into:
    X_shard -> [local compute + all_reduce for Gram aggregation]
"""

import operator

import torch
import torch.distributed as dist
import torch.fx as fx
from torch._inductor.decomposition import select_decomp_table
from torch._inductor.fx_passes.decomp_comms import (
    decomp_gram_matrix_all_gather,
    find_all_gather_ancestor,
)
from torch._inductor.test_case import TestCase as InductorTestCase
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.distributed._local_tensor import LocalTensor, LocalTensorMode
from torch.fx.experimental.proxy_tensor import make_fx
from torch.testing._internal.common_utils import HardwareClassification, run_tests


aten = torch.ops.aten
c10d = torch.ops._c10d_functional


def _count_ops(graph: fx.Graph, target) -> int:  # type: ignore[type-arg]
    return sum(1 for n in graph.nodes if n.op == "call_function" and n.target is target)


class TestDecompGramMatrixAllGather(InductorTestCase):
    hw_classification = HardwareClassification.GENERIC

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from torch.testing._internal.distributed.fake_pg import FakeStore

        store = FakeStore()
        dist.init_process_group(backend="fake", rank=0, world_size=2, store=store)
        cls.device = "meta"

    @classmethod
    def tearDownClass(cls):
        super().tearDownClass()
        dist.destroy_process_group()

    def test_muon_newton_schulz(self):
        """
        Rigi Muon optimizer pattern with initial transpose (rows > cols).

        Shard (S, K) where S*W > K. After all_gather: (S*W, K).
        Muon transposes to (K, S*W), then Gram = X @ X.T = (K, K).
        The Gram output (K, K) does NOT depend on gathered dim (S*W),
        so the decomposition is shape-correct.

        After transpose back and scale, result is (S*W, K), split to (S, K).
        """
        group_name = "0"
        world_size = 2
        ns_steps = 5

        def muon_step(x_shard):
            gathered = c10d.all_gather_into_tensor.default(
                x_shard, world_size, group_name
            )
            waited = c10d.wait_tensor.default(gathered)
            # Identity slice — keeps full gathered tensor
            X = aten.slice.Tensor(waited, 0, 0, x_shard.shape[0] * world_size)

            X = aten._to_copy.default(X, dtype=torch.bfloat16)
            norm_val = aten.linalg_vector_norm.default(X, 2, [-2, -1], True)
            norm_val = aten.clamp_min.default(norm_val, 1e-7)
            X = aten.div.Tensor(X, norm_val)

            # Transpose: (S*W, K) -> (K, S*W), Gram will be (K, K)
            X = aten.transpose.int(X, -2, -1)

            for _ in range(ns_steps):
                A = aten.mm.default(X, aten.transpose.int(X, -2, -1))
                B = aten.add.Tensor(
                    aten.mul.Tensor(A, -4.7750),
                    aten.mul.Tensor(aten.mm.default(A, A), 2.0315),
                )
                X = aten.add.Tensor(
                    aten.mul.Tensor(X, 3.4445),
                    aten.mm.default(B, X),
                )

            # Transpose back: (K, S*W) -> (S*W, K)
            X = aten.transpose.int(X, -2, -1)
            X = aten.mul.Tensor(X, 0.2 * (512**0.5))

            # Split back to shard
            chunks = aten.split.Tensor(X, x_shard.shape[0], 0)
            return operator.getitem(chunks, 0)

        with FakeTensorMode():
            # S=64, K=32. Gathered=(128,32). After transpose X=(32,128).
            # Gram=(32,32). gathered_dim=128, gram_dim=32 → decomposable.
            x_shard = torch.randn(64, 32, device=self.device)
            traced = make_fx(muon_step)(x_shard)

        self.assertEqual(
            _count_ops(traced.graph, c10d.all_gather_into_tensor.default), 1
        )
        self.assertEqual(_count_ops(traced.graph, c10d.all_reduce.default), 0)

        decomp_gram_matrix_all_gather(traced)

        self.assertEqual(
            _count_ops(traced.graph, c10d.all_gather_into_tensor.default), 0
        )
        # 5 all_reduces for Gram mms + 1 for the norm reduction
        self.assertGreaterEqual(
            _count_ops(traced.graph, c10d.all_reduce.default), ns_steps
        )
        self.assertEqual(_count_ops(traced.graph, aten.split.Tensor), 0)

    def test_no_slice_gathered_consumed_directly(self):
        """
        Resilient anchor: when inductor folds the FSDP no-op identity slice
        (even sharding), the gathered tensor is consumed straight off the
        wait, with no aten.slice. The pass must still anchor on
        wait(all_gather) and transform. The wait here also has multiple direct
        users (norm + div), which the previous wait.users==1 gate rejected.
        """
        group_name = "0"
        world_size = 2
        ns_steps = 3

        def muon_no_slice(x_shard):
            gathered = c10d.all_gather_into_tensor.default(
                x_shard, world_size, group_name
            )
            waited = c10d.wait_tensor.default(gathered)
            # No slice: wait feeds the chain directly (norm + div).
            norm_val = aten.linalg_vector_norm.default(waited, 2, [-2, -1], True)
            norm_val = aten.clamp_min.default(norm_val, 1e-7)
            X = aten.div.Tensor(waited, norm_val)

            X = aten.transpose.int(X, -2, -1)
            for _ in range(ns_steps):
                A = aten.mm.default(X, aten.transpose.int(X, -2, -1))
                X = aten.add.Tensor(X, aten.mm.default(A, X))
            X = aten.transpose.int(X, -2, -1)

            chunks = aten.split.Tensor(X, x_shard.shape[0], 0)
            return operator.getitem(chunks, 0)

        with FakeTensorMode():
            x_shard = torch.randn(64, 32, device=self.device)
            traced = make_fx(muon_no_slice)(x_shard)

        # Precondition: the gathered tensor is consumed with no slice.
        self.assertEqual(_count_ops(traced.graph, aten.slice.Tensor), 0)
        self.assertEqual(
            _count_ops(traced.graph, c10d.all_gather_into_tensor.default), 1
        )

        decomp_gram_matrix_all_gather(traced)

        self.assertEqual(
            _count_ops(traced.graph, c10d.all_gather_into_tensor.default),
            0,
            "all_gather should be eliminated even with no slice wrapping the wait",
        )
        self.assertGreaterEqual(
            _count_ops(traced.graph, c10d.all_reduce.default), ns_steps
        )
        self.assertEqual(_count_ops(traced.graph, aten.split.Tensor), 0)

    def test_no_transform_unsafe_entry_region(self):
        group_name = "0"
        world_size = 2
        ns_steps = 3

        def finish(X, x_shard):
            X = aten.transpose.int(X, -2, -1)
            for _ in range(ns_steps):
                A = aten.mm.default(X, aten.transpose.int(X, -2, -1))
                X = aten.add.Tensor(X, aten.mm.default(A, X))
            X = aten.transpose.int(X, -2, -1)
            return operator.getitem(aten.split.Tensor(X, x_shard.shape[0], 0), 0)

        def side_user(x_shard):
            gathered = c10d.all_gather_into_tensor.default(
                x_shard, world_size, group_name
            )
            waited = c10d.wait_tensor.default(gathered)
            side = aten.mul.Tensor(waited, 2.0)
            return finish(waited, x_shard), side

        def column_slice(x_shard):
            gathered = c10d.all_gather_into_tensor.default(
                x_shard, world_size, group_name
            )
            waited = c10d.wait_tensor.default(gathered)
            return finish(aten.slice.Tensor(waited, 1, 0, 16), x_shard)

        def unsupported_reduction(x_shard):
            gathered = c10d.all_gather_into_tensor.default(
                x_shard, world_size, group_name
            )
            waited = c10d.wait_tensor.default(gathered)
            return finish(
                aten.sub.Tensor(waited, aten.amax.default(waited, [0], True)), x_shard
            )

        for fn in (side_user, column_slice, unsupported_reduction):
            with FakeTensorMode():
                traced = make_fx(fn)(torch.randn(64, 32, device=self.device))

            decomp_gram_matrix_all_gather(traced)

            self.assertEqual(
                _count_ops(traced.graph, c10d.all_gather_into_tensor.default), 1
            )
            self.assertEqual(_count_ops(traced.graph, c10d.all_reduce.default), 0)

    def test_shampoo_preconditioner(self):
        """
        Shampoo-like optimizer with iterative preconditioner (3 iterations).
        G.T @ G right Kronecker factor via aten.permute.
        Multiple Gram mms per all_gather to pass the NS-pattern threshold.
        """
        group_name = "0"
        world_size = 2
        n_iters = 3

        def shampoo_step(g_shard):
            gathered = c10d.all_gather_into_tensor.default(
                g_shard, world_size, group_name
            )
            waited = c10d.wait_tensor.default(gathered)
            g = aten.slice.Tensor(waited, 0, 0, g_shard.shape[0] * world_size)

            # Iterative preconditioner (coupled Newton for matrix sqrt)
            precond = g
            for _ in range(n_iters):
                gt = aten.permute.default(precond, [1, 0])
                gram = aten.mm.default(gt, precond)  # G.T @ G = (K, K)
                precond = aten.sub.Tensor(precond, aten.mm.default(precond, gram))

            g_precond = aten.mm.default(precond, gram)

            chunks = aten.split.Tensor(g_precond, g_shard.shape[0], 0)
            return operator.getitem(chunks, 0)

        with FakeTensorMode():
            g_shard = torch.randn(64, 32, device=self.device)
            traced = make_fx(shampoo_step)(g_shard)
            expected_shape = traced(g_shard).shape

        self.assertEqual(
            _count_ops(traced.graph, c10d.all_gather_into_tensor.default), 1
        )

        decomp_gram_matrix_all_gather(traced)

        self.assertEqual(
            _count_ops(traced.graph, c10d.all_gather_into_tensor.default), 0
        )
        self.assertEqual(_count_ops(traced.graph, c10d.all_reduce.default), n_iters)
        self.assertEqual(_count_ops(traced.graph, aten.split.Tensor), 0)
        with FakeTensorMode():
            self.assertEqual(
                traced(torch.randn(64, 32, device=self.device)).shape, expected_shape
            )

    def test_no_transform_without_gram(self):
        """
        Pass must NOT transform when no Gram mm is detected.
        mm(X, W) with independent W is not a Gram pattern.
        """
        group_name = "0"
        world_size = 2

        def no_gram(x_shard, weight):
            gathered = c10d.all_gather_into_tensor.default(
                x_shard, world_size, group_name
            )
            waited = c10d.wait_tensor.default(gathered)
            x = aten.slice.Tensor(waited, 0, 0, x_shard.shape[0] * world_size)

            out = aten.mm.default(x, weight)

            chunks = aten.split.Tensor(out, x_shard.shape[0], 0)
            return operator.getitem(chunks, 0)

        with FakeTensorMode():
            x_shard = torch.randn(32, 64, device=self.device)
            weight = torch.randn(64, 16, device=self.device)
            traced = make_fx(no_gram)(x_shard, weight)

        decomp_gram_matrix_all_gather(traced)

        self.assertEqual(
            _count_ops(traced.graph, c10d.all_gather_into_tensor.default),
            1,
            "all_gather should remain when no Gram pattern detected",
        )
        self.assertEqual(_count_ops(traced.graph, c10d.all_reduce.default), 0)

    def test_no_transform_non_decomposable_shape(self):
        """
        mm(X, X.T) where X is (N, N) square: Gram output (N, N) depends
        on the gathered dim, so the decomposition is NOT shape-correct.
        Pass must not transform.
        """
        group_name = "0"
        world_size = 2
        ns_steps = 3

        def square_gram(x_shard):
            gathered = c10d.all_gather_into_tensor.default(
                x_shard, world_size, group_name
            )
            waited = c10d.wait_tensor.default(gathered)
            X = aten.slice.Tensor(waited, 0, 0, x_shard.shape[0] * world_size)

            for _ in range(ns_steps):
                # mm(X, X.T): output is (N, N) where N = gathered rows
                A = aten.mm.default(X, aten.transpose.int(X, -2, -1))
                X = aten.add.Tensor(X, aten.mm.default(A, X))

            chunks = aten.split.Tensor(X, x_shard.shape[0], 0)
            return operator.getitem(chunks, 0)

        with FakeTensorMode():
            # Shard (32, 64), gathered (64, 64) -- square.
            # Gram = mm(X, X.T) = (64, 64), depends on gathered dim.
            x_shard = torch.randn(32, 64, device=self.device)
            traced = make_fx(square_gram)(x_shard)

        decomp_gram_matrix_all_gather(traced)

        self.assertEqual(
            _count_ops(traced.graph, c10d.all_gather_into_tensor.default),
            1,
            "all_gather should remain for non-decomposable Gram shape",
        )
        self.assertEqual(_count_ops(traced.graph, c10d.all_reduce.default), 0)

    def test_no_transform_single_gram_mm(self):
        """
        Single Gram mm doesn't meet the _MIN_GRAM_MMS=2 threshold.
        Pass must not transform (likely forward/backward, not iterative optimizer).
        """
        group_name = "0"
        world_size = 2

        def single_gram(x_shard):
            gathered = c10d.all_gather_into_tensor.default(
                x_shard, world_size, group_name
            )
            waited = c10d.wait_tensor.default(gathered)
            X = aten.slice.Tensor(waited, 0, 0, x_shard.shape[0] * world_size)

            Xt = aten.transpose.int(X, -2, -1)
            gram = aten.mm.default(Xt, X)
            out = aten.mm.default(X, gram)

            chunks = aten.split.Tensor(out, x_shard.shape[0], 0)
            return operator.getitem(chunks, 0)

        with FakeTensorMode():
            x_shard = torch.randn(64, 32, device=self.device)
            traced = make_fx(single_gram)(x_shard)

        decomp_gram_matrix_all_gather(traced)

        self.assertEqual(
            _count_ops(traced.graph, c10d.all_gather_into_tensor.default),
            1,
            "all_gather should remain with only 1 Gram mm (below threshold)",
        )
        self.assertEqual(_count_ops(traced.graph, c10d.all_reduce.default), 0)

    def test_padded_shard_trimming(self):
        """
        Trimming the gathered tensor (128 -> 120) and splitting into 60 < 64
        crosses the shard boundary (rank 1 owns shard0[60:64] ++ shard1[0:56]),
        so replacing each rank's input with shard[:60] silently corrupts both
        the Gram matrices and outputs. The pass must bail out untouched.
        """
        group_name = "0"
        world_size = 2
        ns_steps = 3
        shard_size = 64  # padded shard
        unpadded_per_rank = 60
        gathered_unpadded = unpadded_per_rank * world_size

        def padded_step(x_shard):
            gathered = c10d.all_gather_into_tensor.default(
                x_shard, world_size, group_name
            )
            waited = c10d.wait_tensor.default(gathered)
            # Slice strips 8 rows: rank 0 has [0:64] and rank 1 contributes [0:56].
            X = aten.slice.Tensor(waited, 0, 0, gathered_unpadded)

            X = aten.transpose.int(X, -2, -1)

            for _ in range(ns_steps):
                A = aten.mm.default(X, aten.transpose.int(X, -2, -1))
                X = aten.add.Tensor(
                    aten.mul.Tensor(X, 0.5),
                    aten.mul.Tensor(aten.mm.default(A, X), 0.1),
                )

            X = aten.transpose.int(X, -2, -1)

            # Even split into unpadded per-rank chunks (60 < padded 64).
            chunks = aten.split.Tensor(X, unpadded_per_rank, 0)
            return operator.getitem(chunks, 0)

        with FakeTensorMode():
            x_shard = torch.randn(
                shard_size, 32, dtype=torch.float64, device=self.device
            )
            traced = make_fx(padded_step)(x_shard)

        torch.manual_seed(7)
        x_lt = LocalTensor(
            {
                r: torch.randn(shard_size, 32, dtype=torch.float64) * 0.1 * (r + 1)
                for r in range(world_size)
            }
        )
        with LocalTensorMode(world_size):
            expected = traced(x_lt)

        graph_before = str(traced.graph)
        decomp_gram_matrix_all_gather(traced)

        self.assertEqual(str(traced.graph), graph_before)
        self.assertEqual(
            _count_ops(traced.graph, c10d.all_gather_into_tensor.default), 1
        )
        self.assertEqual(_count_ops(traced.graph, c10d.all_reduce.default), 0)
        traced.recompile()
        with LocalTensorMode(world_size):
            actual = traced(x_lt)
        self.assertEqual(actual._local_tensors[0], expected._local_tensors[0])

    def test_no_transform_multiple_consumed_getitems(self):
        """
        When the split feeds multiple consumed getitems (e.g. several ranks'
        shards used in the same graph), collapsing the split into a single
        rank-local result would leave the sibling getitems reading past the
        now shard-sized split input. The pass must bail rather than corrupt
        the graph.
        """
        group_name = "0"
        world_size = 2
        ns_steps = 3

        def multi_user_step(x_shard):
            gathered = c10d.all_gather_into_tensor.default(
                x_shard, world_size, group_name
            )
            waited = c10d.wait_tensor.default(gathered)
            X = aten.slice.Tensor(waited, 0, 0, x_shard.shape[0] * world_size)

            X = aten.transpose.int(X, -2, -1)

            for _ in range(ns_steps):
                A = aten.mm.default(X, aten.transpose.int(X, -2, -1))
                X = aten.add.Tensor(X, aten.mm.default(A, X))

            X = aten.transpose.int(X, -2, -1)

            chunks = aten.split.Tensor(X, x_shard.shape[0], 0)
            # Both getitems have users
            c0 = operator.getitem(chunks, 0)
            c1 = operator.getitem(chunks, 1)
            return aten.add.Tensor(c0, c1)

        with FakeTensorMode():
            x_shard = torch.randn(64, 32, device=self.device)
            traced = make_fx(multi_user_step)(x_shard)

        self.assertEqual(
            _count_ops(traced.graph, c10d.all_gather_into_tensor.default), 1
        )

        decomp_gram_matrix_all_gather(traced)

        self.assertEqual(
            _count_ops(traced.graph, c10d.all_gather_into_tensor.default),
            1,
            "all_gather should remain when split has other consumed getitems",
        )
        self.assertEqual(_count_ops(traced.graph, c10d.all_reduce.default), 0)

    @staticmethod
    def _two_global_grams(y, scale_y=1.0, scale_mm=1.0):
        for _ in range(2):
            a = aten.mm.default(aten.transpose.int(y, -2, -1), y)
            mm_term = aten.mm.default(y, a)
            if scale_y != 1.0:
                y = aten.mul.Tensor(y, scale_y)
            if scale_mm != 1.0:
                mm_term = aten.mul.Tensor(mm_term, scale_mm)
            y = aten.add.Tensor(y, mm_term)
        return y

    @staticmethod
    def _make_local_tensor(shape, seed, scale=0.1, world_size=2):
        torch.manual_seed(seed)
        return LocalTensor(
            {
                r: torch.randn(*shape, dtype=torch.float64) * scale * (r + 1)
                for r in range(world_size)
            }
        )

    def _assert_no_transform(
        self,
        fn,
        *example_inputs,
        local_inputs=None,
        expected_all_gathers=1,
        world_size=2,
    ):
        with FakeTensorMode() as mode:
            fake_inputs = [mode.from_tensor(t) for t in example_inputs]
            traced = make_fx(fn)(*fake_inputs)

        expected = None
        if local_inputs is not None:
            with LocalTensorMode(world_size):
                expected = traced(*local_inputs)

        graph_before = str(traced.graph)
        decomp_gram_matrix_all_gather(traced)

        self.assertEqual(str(traced.graph), graph_before)
        self.assertEqual(
            _count_ops(traced.graph, c10d.all_gather_into_tensor.default),
            expected_all_gathers,
        )
        self.assertEqual(_count_ops(traced.graph, c10d.all_reduce.default), 0)

        if local_inputs is not None:
            traced.recompile()
            with LocalTensorMode(world_size):
                actual = traced(*local_inputs)
            if isinstance(expected, tuple):
                for a, e in zip(actual, expected):
                    self.assertEqual(a._local_tensors[0], e._local_tensors[0])
            else:
                self.assertEqual(actual._local_tensors[0], expected._local_tensors[0])
        return traced

    def _assert_transforms_equivalently(
        self,
        fn,
        *example_inputs,
        local_inputs,
        expected_all_reduces,
        expected_all_gathers=0,
        world_size=2,
        decomposition_table=None,
    ):
        with FakeTensorMode() as mode:
            fake_inputs = [mode.from_tensor(t) for t in example_inputs]
            traced = make_fx(fn, decomposition_table=decomposition_table)(*fake_inputs)

        with LocalTensorMode(world_size):
            expected = traced(*local_inputs)

        decomp_gram_matrix_all_gather(traced)
        traced.graph.lint()

        self.assertEqual(
            _count_ops(traced.graph, c10d.all_gather_into_tensor.default),
            expected_all_gathers,
        )
        self.assertEqual(
            _count_ops(traced.graph, c10d.all_reduce.default),
            expected_all_reduces,
        )
        self.assertEqual(_count_ops(traced.graph, aten.split.Tensor), 0)

        with LocalTensorMode(world_size):
            actual = traced(*local_inputs)
        if isinstance(expected, tuple):
            for a, e in zip(actual, expected):
                self.assertEqual(a._local_tensors[0], e._local_tensors[0])
        else:
            self.assertEqual(actual._local_tensors[0], expected._local_tensors[0])
        return traced

    def test_no_transform_post_split_local_gram(self):
        """
        Regression test for rank-local Gram mms downstream of split -> getitem:
        both xi.T @ xi (contraction dim == shard_rows) and xi @ xi.T where the
        contraction dim happens to equal gathered_rows must not be rewritten.
        """
        group_name = "0"
        world_size = 2

        def post_split_xtx(x_shard):
            waited = c10d.wait_tensor.default(
                c10d.all_gather_into_tensor.default(x_shard, world_size, group_name)
            )
            xi = operator.getitem(aten.split.Tensor(waited, 32, 0), 0)
            xb = aten.mul.Tensor(xi, 2.0)
            return (
                aten.mm.default(aten.transpose.int(xi, -2, -1), xi),
                aten.mm.default(aten.transpose.int(xb, -2, -1), xb),
            )

        def post_split_xxt_matching_gathered_rows(x_shard):
            waited = c10d.wait_tensor.default(
                c10d.all_gather_into_tensor.default(x_shard, world_size, group_name)
            )
            # xi has shape (32, 64), so xi @ xi.T contracts over 64 == gathered_rows.
            xi = operator.getitem(aten.split.Tensor(waited, 32, 0), 0)
            xb = aten.mul.Tensor(xi, 2.0)
            return (
                aten.mm.default(xi, aten.transpose.int(xi, -2, -1)),
                aten.mm.default(xb, aten.transpose.int(xb, -2, -1)),
            )

        for fn, shape in (
            (post_split_xtx, (32, 16)),
            (post_split_xxt_matching_gathered_rows, (32, 64)),
        ):
            with self.subTest(case=fn.__name__):
                x_lt = LocalTensor(
                    {
                        r: torch.full(shape, float(r + 1), dtype=torch.float64)
                        for r in range(world_size)
                    }
                )
                traced = self._assert_no_transform(
                    fn,
                    torch.randn(*shape, dtype=torch.float64, device=self.device),
                    local_inputs=(x_lt,),
                )
                self.assertEqual(_count_ops(traced.graph, aten.split.Tensor), 1)

    def test_no_transform_partial_slice_and_split_variants(self):
        """
        Un-gathering via split_with_sizes, view+select, non-entry slice inside
        the pre-split chain, or a non-SPMD split_size must bail out untouched.
        """
        group_name = "0"
        world_size = 2

        def post_split_with_sizes(x_shard):
            waited = c10d.wait_tensor.default(
                c10d.all_gather_into_tensor.default(x_shard, world_size, group_name)
            )
            xi = operator.getitem(aten.split_with_sizes.default(waited, [32, 32], 0), 0)
            xb = aten.mul.Tensor(xi, 2.0)
            return (
                aten.mm.default(aten.transpose.int(xi, -2, -1), xi),
                aten.mm.default(aten.transpose.int(xb, -2, -1), xb),
            )

        def post_view_select(x_shard):
            waited = c10d.wait_tensor.default(
                c10d.all_gather_into_tensor.default(x_shard, world_size, group_name)
            )
            xi = aten.select.int(aten.view.default(waited, [2, 32, 16]), 0, 0)
            xb = aten.mul.Tensor(xi, 2.0)
            return (
                aten.mm.default(aten.transpose.int(xi, -2, -1), xi),
                aten.mm.default(aten.transpose.int(xb, -2, -1), xb),
            )

        def partial_slice_inside_chain(x_shard):
            y = self._two_global_grams(
                c10d.wait_tensor.default(
                    c10d.all_gather_into_tensor.default(x_shard, world_size, group_name)
                )
            )
            sub = aten.slice.Tensor(y, 0, 0, 32)
            g_sub = aten.mm.default(aten.transpose.int(sub, -2, -1), sub)
            return operator.getitem(
                aten.split.Tensor(aten.mm.default(y, g_sub), 32, 0), 0
            )

        def non_spmd_split_size(x_shard):
            y = self._two_global_grams(
                c10d.wait_tensor.default(
                    c10d.all_gather_into_tensor.default(x_shard, world_size, group_name)
                )
            )
            # 16 * world_size (32) != gathered_rows (64)
            return operator.getitem(aten.split.Tensor(y, 16, 0), 0)

        for fn in (
            post_split_with_sizes,
            post_view_select,
            partial_slice_inside_chain,
            non_spmd_split_size,
        ):
            with self.subTest(case=fn.__name__):
                self._assert_no_transform(fn, torch.randn(32, 16, device=self.device))

    def test_mixed_pre_split_global_and_post_split_local_gram(self):
        """
        With >= _MIN_GRAM_MMS pre-split Grams plus a post-split local Gram, only
        the pre-split Grams get all_reduce; with 1 pre + 1 post, the pass bails.
        """
        group_name = "0"
        world_size = 2
        ns_steps = 3

        def mixed_decomposable(x_shard):
            waited = c10d.wait_tensor.default(
                c10d.all_gather_into_tensor.default(x_shard, world_size, group_name)
            )
            X = aten.transpose.int(waited, -2, -1)
            for _ in range(ns_steps):
                A = aten.mm.default(X, aten.transpose.int(X, -2, -1))
                X = aten.add.Tensor(
                    aten.mul.Tensor(X, 0.5),
                    aten.mul.Tensor(aten.mm.default(A, X), 0.1),
                )
            X = aten.transpose.int(X, -2, -1)
            xi = operator.getitem(aten.split.Tensor(X, 32, 0), 0)
            return xi, aten.mm.default(aten.transpose.int(xi, -2, -1), xi)

        self._assert_transforms_equivalently(
            mixed_decomposable,
            torch.randn(32, 16, dtype=torch.float64, device=self.device),
            local_inputs=(self._make_local_tensor((32, 16), seed=0),),
            expected_all_reduces=ns_steps,
        )

        def one_pre_one_post(x_shard):
            y = c10d.wait_tensor.default(
                c10d.all_gather_into_tensor.default(x_shard, world_size, group_name)
            )
            a = aten.mm.default(aten.transpose.int(y, -2, -1), y)
            y = aten.add.Tensor(y, aten.mm.default(y, a))
            xi = operator.getitem(aten.split.Tensor(y, 32, 0), 0)
            return xi, aten.mm.default(aten.transpose.int(xi, -2, -1), xi)

        self._assert_no_transform(
            one_pre_one_post, torch.randn(32, 16, device=self.device)
        )

    def test_pre_split_contraction_dim_and_outer_gram(self):
        """
        Inside the pre-split chain:
        - A replicated (K, K) Gram (A @ A.T) does not receive an all_reduce.
        - A square X.T @ X where K == gathered_rows still decomposes cleanly.
        - An outer Gram (Y @ Y.T, sa=0, sb=1) causes a clean bailout.
        """
        group_name = "0"
        world_size = 2
        ns_steps = 3

        def nested_replicated_gram(x_shard):
            waited = c10d.wait_tensor.default(
                c10d.all_gather_into_tensor.default(x_shard, world_size, group_name)
            )
            X = aten.transpose.int(waited, -2, -1)
            for _ in range(ns_steps):
                A = aten.mm.default(X, aten.transpose.int(X, -2, -1))
                # Already-replicated (16, 16) Gram: contraction dim is 16 != 64.
                A2 = aten.mm.default(A, aten.transpose.int(A, -2, -1))
                B = aten.add.Tensor(aten.mul.Tensor(A, 0.1), aten.mul.Tensor(A2, 0.05))
                X = aten.add.Tensor(aten.mul.Tensor(X, 0.5), aten.mm.default(B, X))
            X = aten.transpose.int(X, -2, -1)
            return operator.getitem(aten.split.Tensor(X, 32, 0), 0)

        self._assert_transforms_equivalently(
            nested_replicated_gram,
            torch.randn(32, 16, dtype=torch.float64, device=self.device),
            local_inputs=(self._make_local_tensor((32, 16), seed=1),),
            expected_all_reduces=ns_steps,
        )

        def square_xtx_matching_gathered_rows(x_shard):
            # Shard (32, 64) -> gathered (64, 64). X.T @ X contracts sharded dim 0.
            y = self._two_global_grams(
                c10d.wait_tensor.default(
                    c10d.all_gather_into_tensor.default(x_shard, world_size, group_name)
                ),
                scale_y=0.5,
                scale_mm=0.05,
            )
            return operator.getitem(aten.split.Tensor(y, 32, 0), 0)

        self._assert_transforms_equivalently(
            square_xtx_matching_gathered_rows,
            torch.randn(32, 64, dtype=torch.float64, device=self.device),
            local_inputs=(self._make_local_tensor((32, 64), seed=11, scale=0.05),),
            expected_all_reduces=2,
        )

        def mixed_with_outer_gram(x_shard):
            y = self._two_global_grams(
                c10d.wait_tensor.default(
                    c10d.all_gather_into_tensor.default(x_shard, world_size, group_name)
                )
            )
            # Outer product (64, 64) has sa=0, sb=1 and cannot decompose.
            outer = aten.mm.default(y, aten.transpose.int(y, -2, -1))
            return operator.getitem(
                aten.split.Tensor(aten.mm.default(outer, y), 32, 0), 0
            )

        self._assert_no_transform(
            mixed_with_outer_gram, torch.randn(32, 16, device=self.device)
        )

    def test_pre_split_global_gram_xtx_and_post_grad_decomps(self):
        """
        Positive controls for untransposed X.T @ X and for Inductor post-grad
        decomposed graphs (select_decomp_table -> permute / pow / sum).
        """
        group_name = "0"
        world_size = 2

        def global_xtx(x_shard):
            y = self._two_global_grams(
                c10d.wait_tensor.default(
                    c10d.all_gather_into_tensor.default(x_shard, world_size, group_name)
                ),
                scale_y=0.5,
                scale_mm=0.1,
            )
            return operator.getitem(aten.split.Tensor(y, 32, 0), 0)

        def muon_with_l2_norm(x_shard):
            waited = c10d.wait_tensor.default(
                c10d.all_gather_into_tensor.default(x_shard, world_size, group_name)
            )
            n = aten.clamp_min.default(
                aten.linalg_vector_norm.default(waited, 2, [-2, -1], True), 1e-7
            )
            X = aten.transpose.int(aten.div.Tensor(waited, n), -2, -1)
            for _ in range(2):
                A = aten.mm.default(X, aten.transpose.int(X, -2, -1))
                X = aten.add.Tensor(
                    aten.mul.Tensor(X, 0.5),
                    aten.mul.Tensor(aten.mm.default(A, X), 0.1),
                )
            X = aten.transpose.int(X, -2, -1)
            return operator.getitem(aten.split.Tensor(X, 32, 0), 0)

        x_meta = torch.randn(32, 16, dtype=torch.float64, device=self.device)
        x_lt = self._make_local_tensor((32, 16), seed=2)

        with self.subTest(case="global_xtx_raw"):
            self._assert_transforms_equivalently(
                global_xtx, x_meta, local_inputs=(x_lt,), expected_all_reduces=2
            )

        with self.subTest(case="muon_post_grad_decomps"):
            traced = self._assert_transforms_equivalently(
                muon_with_l2_norm,
                x_meta,
                local_inputs=(x_lt,),
                expected_all_reduces=3,  # 2 Gram mms + 1 decomposed pow/sum L2 norm
                decomposition_table=select_decomp_table(),
            )
            # Confirm select_decomp_table produced real post-grad permute/sum ops.
            self.assertGreater(_count_ops(traced.graph, aten.permute.default), 0)
            self.assertGreater(_count_ops(traced.graph, aten.sum.dim_IntList), 0)

    def test_deep_chain_beyond_max_depth_and_secondary_all_gather(self):
        """
        Forward chain analysis discovers every sharded Gram mm even when:
        - The chain exceeds find_all_gather_ancestor's max_depth=30 (17-step loop).
        - A closer secondary all_gather (BFS depth 2 vs primary depth 3+) feeds
          a replicated scalar into the chain.
        """
        group_name = "0"
        world_size = 2
        steps = 17

        def deep_loop(x_shard):
            waited = c10d.wait_tensor.default(
                c10d.all_gather_into_tensor.default(x_shard, world_size, group_name)
            )
            X = aten.transpose.int(waited, -2, -1)
            for _ in range(steps):
                A = aten.mm.default(X, aten.transpose.int(X, -2, -1))
                X = aten.add.Tensor(
                    aten.mul.Tensor(X, 0.9),
                    aten.mul.Tensor(aten.mm.default(A, X), 0.01),
                )
            X = aten.transpose.int(X, -2, -1)
            return operator.getitem(aten.split.Tensor(X, 32, 0), 0)

        x_meta = torch.randn(32, 16, dtype=torch.float64, device=self.device)
        x_lt = self._make_local_tensor((32, 16), seed=3, scale=0.05)

        self._assert_transforms_equivalently(
            deep_loop, x_meta, local_inputs=(x_lt,), expected_all_reduces=steps
        )

        def secondary_ag_scalar(x_shard, aux_shard):
            y = c10d.wait_tensor.default(
                c10d.all_gather_into_tensor.default(x_shard, world_size, group_name)
            )
            a1 = aten.mm.default(aten.transpose.int(y, -2, -1), y)
            y1 = aten.add.Tensor(
                aten.mul.Tensor(y, 0.5), aten.mul.Tensor(aten.mm.default(y, a1), 0.1)
            )
            # Depth-2 path z -> scale(sum) -> aux(wait) beats primary depth 3+ from z.
            aux = c10d.wait_tensor.default(
                c10d.all_gather_into_tensor.default(aux_shard, world_size, group_name)
            )
            scale = aten.sum.default(aux)
            z = aten.add.Tensor(scale, y1)
            a2 = aten.mm.default(aten.transpose.int(z, -2, -1), z)
            y2 = aten.add.Tensor(
                aten.mul.Tensor(z, 0.5), aten.mul.Tensor(aten.mm.default(z, a2), 0.1)
            )
            return operator.getitem(aten.split.Tensor(y2, 32, 0), 0)

        aux_meta = torch.randn(4, 4, dtype=torch.float64, device=self.device)
        aux_lt = self._make_local_tensor((4, 4), seed=4, scale=0.05)

        # Verify precondition: backward BFS from the second Gram hits the secondary AG.
        with FakeTensorMode() as mode:
            probe = make_fx(secondary_ag_scalar)(
                mode.from_tensor(x_meta), mode.from_tensor(aux_meta)
            )
        ags = probe.graph.find_nodes(
            op="call_function", target=c10d.all_gather_into_tensor.default
        )
        mms = [
            n
            for n in probe.graph.find_nodes(op="call_function", target=aten.mm.default)
            if n.args[0].target is aten.transpose.int
        ]
        anc = find_all_gather_ancestor(mms[-1].args[1])
        self.assertIsNotNone(anc)
        self.assertIs(anc.ag_node, ags[1])

        self._assert_transforms_equivalently(
            secondary_ag_scalar,
            x_meta,
            aux_meta,
            local_inputs=(x_lt, aux_lt),
            expected_all_reduces=2,
            expected_all_gathers=1,
        )

    def test_no_transform_view_and_sharded_ops_inside_chain(self):
        """
        Unsupported ops touching sharded tensors inside the pre-split chain
        (view+select, slice_copy, gather, sharded_0 @ sharded_1 outer mm) or
        out-of-chain operands depending on the rank-local shard must bail out
        with zero graph mutation.
        """
        group_name = "0"
        world_size = 2

        def view_dynamic_select(x_shard):
            y = self._two_global_grams(
                c10d.wait_tensor.default(
                    c10d.all_gather_into_tensor.default(x_shard, world_size, group_name)
                )
            )
            sub = aten.select.int(aten.view.default(y, [2, -1, 16]), 0, 0)
            g = aten.mm.default(aten.transpose.int(sub, -2, -1), sub)
            return operator.getitem(aten.split.Tensor(aten.mm.default(y, g), 32, 0), 0)

        def view_static_select(x_shard):
            y = self._two_global_grams(
                c10d.wait_tensor.default(
                    c10d.all_gather_into_tensor.default(x_shard, world_size, group_name)
                )
            )
            sub = aten.select.int(aten.view.default(y, [2, 32, 16]), 0, 0)
            g = aten.mm.default(aten.transpose.int(sub, -2, -1), sub)
            return operator.getitem(aten.split.Tensor(aten.mm.default(y, g), 32, 0), 0)

        def slice_copy_inside_chain(x_shard):
            y = self._two_global_grams(
                c10d.wait_tensor.default(
                    c10d.all_gather_into_tensor.default(x_shard, world_size, group_name)
                )
            )
            sub = aten.slice_copy.Tensor(y, 0, 0, 32)
            g = aten.mm.default(aten.transpose.int(sub, -2, -1), sub)
            return operator.getitem(aten.split.Tensor(aten.mm.default(y, g), 32, 0), 0)

        def sharded_outer_mm(x_shard):
            g = c10d.wait_tensor.default(
                c10d.all_gather_into_tensor.default(x_shard, world_size, group_name)
            )
            precond = self._two_global_grams(g)
            # (64, 16) @ (16, 64) -> (64, 64), split gives (32, 64).
            outer = aten.mm.default(g, aten.permute.default(precond, [1, 0]))
            return operator.getitem(aten.split.Tensor(outer, 32, 0), 0)

        def out_of_chain_shard_scale(x_shard):
            waited = c10d.wait_tensor.default(
                c10d.all_gather_into_tensor.default(x_shard, world_size, group_name)
            )
            # Rank-local scalar from x_shard outside chain is NOT replicated.
            local_scale = aten.sum.default(x_shard)
            y = self._two_global_grams(
                aten.mul.Tensor(waited, local_scale), scale_y=0.5, scale_mm=0.01
            )
            return operator.getitem(aten.split.Tensor(y, 32, 0), 0)

        def out_of_chain_shard_replicated_mix(x_shard):
            y = c10d.wait_tensor.default(
                c10d.all_gather_into_tensor.default(x_shard, world_size, group_name)
            )
            local_scale = aten.sum.default(x_shard)
            for _ in range(2):
                a = aten.mm.default(aten.transpose.int(y, -2, -1), y)
                # Mixes replicated Gram with rank-local shard reduction.
                a_local = aten.add.Tensor(a, local_scale)
                y = aten.add.Tensor(
                    aten.mul.Tensor(y, 0.5),
                    aten.mul.Tensor(aten.mm.default(y, a_local), 0.01),
                )
            return operator.getitem(aten.split.Tensor(y, 32, 0), 0)

        def gather_inside_chain(x_shard, idx):
            y = self._two_global_grams(
                c10d.wait_tensor.default(
                    c10d.all_gather_into_tensor.default(x_shard, world_size, group_name)
                )
            )
            sub = aten.gather.default(y, 0, idx)
            g = aten.mm.default(aten.transpose.int(sub, -2, -1), sub)
            return operator.getitem(aten.split.Tensor(aten.mm.default(y, g), 32, 0), 0)

        x_meta = torch.randn(32, 16, device=self.device)
        for fn in (
            view_dynamic_select,
            view_static_select,
            slice_copy_inside_chain,
            sharded_outer_mm,
        ):
            with self.subTest(case=fn.__name__):
                self._assert_no_transform(fn, x_meta)

        x_meta64 = torch.randn(32, 16, dtype=torch.float64, device=self.device)
        x_lt = self._make_local_tensor((32, 16), seed=8)
        for fn in (out_of_chain_shard_scale, out_of_chain_shard_replicated_mix):
            with self.subTest(case=fn.__name__):
                self._assert_no_transform(fn, x_meta64, local_inputs=(x_lt,))

        with self.subTest(case="gather_inside_chain"):
            self._assert_no_transform(
                gather_inside_chain,
                x_meta,
                torch.zeros(32, 16, dtype=torch.int64, device=self.device),
            )

    def test_replicated_gram_matching_gathered_rows_not_reduced(self):
        """
        A Gram mm on a purely replicated tensor inside chain whose contraction
        dim coincidentally equals gathered_rows (a_rep = A.repeat(1, 4)) must
        not receive a spurious all_reduce(sum).
        """
        group_name = "0"
        world_size = 2
        ns_steps = 3

        def replicated_repeat_gram(x_shard):
            waited = c10d.wait_tensor.default(
                c10d.all_gather_into_tensor.default(x_shard, world_size, group_name)
            )
            X = aten.transpose.int(waited, -2, -1)
            for _ in range(ns_steps):
                A = aten.mm.default(X, aten.transpose.int(X, -2, -1))
                # A is (16, 16) replicated; repeat makes (16, 64) where 64 == gathered_rows.
                a_rep = aten.repeat.default(A, [1, 4])
                g_rep = aten.mm.default(a_rep, aten.transpose.int(a_rep, -2, -1))
                B = aten.add.Tensor(
                    aten.mul.Tensor(A, 0.1), aten.mul.Tensor(g_rep, 0.01)
                )
                X = aten.addmm.default(aten.mul.Tensor(X, 0.5), B, X)
            X = aten.transpose.int(X, -2, -1)
            return operator.getitem(aten.split.Tensor(X, 32, 0), 0)

        self._assert_transforms_equivalently(
            replicated_repeat_gram,
            torch.randn(32, 16, dtype=torch.float64, device=self.device),
            local_inputs=(self._make_local_tensor((32, 16), seed=4),),
            expected_all_reduces=ns_steps,
        )

    def test_no_transform_cat_before_split_and_sub_shard_entry_slice(self):
        """
        Both cat([y, y], 0) before split (pre_split.shape[0] != gathered_rows)
        and sub-shard entry slices (waited[:16] on shard_rows=32) must bail out.
        """
        group_name = "0"
        world_size = 2

        def cat_before_split(x_shard):
            y = self._two_global_grams(
                c10d.wait_tensor.default(
                    c10d.all_gather_into_tensor.default(x_shard, world_size, group_name)
                )
            )
            doubled = aten.cat.default([y, y], 0)
            return operator.getitem(aten.split.Tensor(doubled, 32, 0), 0)

        def sub_shard_entry_slice(x_shard):
            waited = c10d.wait_tensor.default(
                c10d.all_gather_into_tensor.default(x_shard, world_size, group_name)
            )
            # Slice 16 rows < shard_rows (32): only rank 0's first half.
            y = self._two_global_grams(aten.slice.Tensor(waited, 0, 0, 16))
            return operator.getitem(aten.split.Tensor(y, 8, 0), 0)

        x_meta = torch.randn(32, 16, device=self.device)
        for fn in (cat_before_split, sub_shard_entry_slice):
            with self.subTest(case=fn.__name__):
                self._assert_no_transform(fn, x_meta)

    def test_no_transform_symbolic_shapes(self):
        """
        Symbolic (SymInt) shapes must bail out cleanly without raising
        data-dependent guard or conversion errors.
        """
        from torch.fx.experimental.symbolic_shapes import ShapeEnv

        group_name = "0"
        world_size = 2

        def symbolic_gram(x_shard):
            y = self._two_global_grams(
                c10d.wait_tensor.default(
                    c10d.all_gather_into_tensor.default(x_shard, world_size, group_name)
                )
            )
            return operator.getitem(aten.split.Tensor(y, 32, 0), 0)

        # Backed symbolic shapes (both dims SymInt).
        traced_backed = make_fx(symbolic_gram, tracing_mode="symbolic")(
            torch.randn(32, 16, device=self.device)
        )
        graph_before = str(traced_backed.graph)
        decomp_gram_matrix_all_gather(traced_backed)
        self.assertEqual(str(traced_backed.graph), graph_before)
        self.assertEqual(
            _count_ops(traced_backed.graph, c10d.all_gather_into_tensor.default), 1
        )
        self.assertEqual(_count_ops(traced_backed.graph, c10d.all_reduce.default), 0)

        # Unbacked SymInt on non-split dim (row dim stays concrete 32 -> 64).
        shape_env = ShapeEnv()
        with FakeTensorMode(shape_env=shape_env) as mode:
            u = mode.shape_env.create_unbacked_symint()
            x_unbacked = torch.empty((32, u), device=self.device)
            traced_unbacked = make_fx(symbolic_gram)(x_unbacked)
        graph_before = str(traced_unbacked.graph)
        decomp_gram_matrix_all_gather(traced_unbacked)
        self.assertEqual(str(traced_unbacked.graph), graph_before)
        self.assertEqual(
            _count_ops(traced_unbacked.graph, c10d.all_gather_into_tensor.default), 1
        )
        self.assertEqual(_count_ops(traced_unbacked.graph, c10d.all_reduce.default), 0)

    def test_no_transform_non_l2_scalar_norm(self):
        """
        Non-L2 norms (aten.norm.Scalar(y, 1.0) and aten.linalg_vector_norm(y, 1.0))
        inside a 2-Gram chain must bail out rather than applying L2 all_reduce math.
        """
        group_name = "0"
        world_size = 2

        def l1_scalar_norm(x_shard):
            y = c10d.wait_tensor.default(
                c10d.all_gather_into_tensor.default(x_shard, world_size, group_name)
            )
            n = aten.clamp_min.default(aten.norm.Scalar(y, 1.0), 1e-7)
            y = self._two_global_grams(aten.div.Tensor(y, n), scale_y=0.5, scale_mm=0.1)
            return operator.getitem(aten.split.Tensor(y, 32, 0), 0)

        def l1_vector_norm(x_shard):
            y = c10d.wait_tensor.default(
                c10d.all_gather_into_tensor.default(x_shard, world_size, group_name)
            )
            n = aten.clamp_min.default(aten.linalg_vector_norm.default(y, 1.0), 1e-7)
            y = self._two_global_grams(aten.div.Tensor(y, n), scale_y=0.5, scale_mm=0.1)
            return operator.getitem(aten.split.Tensor(y, 32, 0), 0)

        x_meta = torch.randn(32, 16, dtype=torch.float64, device=self.device)
        x_lt = self._make_local_tensor((32, 16), seed=5)
        for fn in (l1_scalar_norm, l1_vector_norm):
            with self.subTest(case=fn.__name__):
                self._assert_no_transform(fn, x_meta, local_inputs=(x_lt,))

    def test_chained_transformable_all_gather_blocks(self):
        """
        Back-to-back all_gather -> 2 Grams -> split -> getitem blocks must both
        transform cleanly without referencing the erased getitem from block 1.
        """
        group_name = "0"
        world_size = 2

        def chained_blocks(x_shard):
            cur = x_shard
            for _ in range(2):
                y = self._two_global_grams(
                    c10d.wait_tensor.default(
                        c10d.all_gather_into_tensor.default(cur, world_size, group_name)
                    ),
                    scale_y=0.5,
                    scale_mm=0.1,
                )
                cur = operator.getitem(aten.split.Tensor(y, 32, 0), 0)
            return cur

        with FakeTensorMode():
            traced = make_fx(chained_blocks)(
                torch.randn(32, 16, dtype=torch.float64, device=self.device)
            )

        torch.manual_seed(6)
        x0 = torch.randn(32, 16, dtype=torch.float64) * 0.1
        x1 = torch.randn(32, 16, dtype=torch.float64) * 0.2
        x_lt = LocalTensor({0: x0, 1: x1})

        # True 2-rank SPMD ground truth: rank r receives split(y, 32, 0)[r]
        # between blocks, so the second all_gather reconstructs the full y.
        y_ref = torch.cat([x0, x1], dim=0)
        for _ in range(2):
            for _ in range(2):
                a_ref = y_ref.T @ y_ref
                y_ref = y_ref * 0.5 + (y_ref @ a_ref) * 0.1

        decomp_gram_matrix_all_gather(traced)
        traced.graph.lint()

        self.assertEqual(
            _count_ops(traced.graph, c10d.all_gather_into_tensor.default), 0
        )
        self.assertEqual(_count_ops(traced.graph, c10d.all_reduce.default), 4)
        self.assertEqual(_count_ops(traced.graph, aten.split.Tensor), 0)

        with LocalTensorMode(world_size):
            actual = traced(x_lt)
        self.assertEqual(actual._local_tensors[0], y_ref[:32])
        self.assertEqual(actual._local_tensors[1], y_ref[32:])


if __name__ == "__main__":
    run_tests()
