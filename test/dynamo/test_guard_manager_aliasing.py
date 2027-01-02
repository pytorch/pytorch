# Owner(s): ["module: dynamo"]
import torch
import torch._dynamo
import torch._dynamo.test_case
from torch._C._dynamo import guards
from torch._dynamo.source import ConstantSource
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from torch.testing._internal.common_utils import HardwareClassification


RootGuardManager = guards.RootGuardManager
OBJECT_ALIASING = guards.OBJECT_ALIASING
install_object_aliasing_guard = guards.install_object_aliasing_guard
NO_TENSOR_ALIASING = guards.NO_TENSOR_ALIASING
install_no_tensor_aliasing_guard = guards.install_no_tensor_aliasing_guard
compute_overlapping_tensor_groups = guards.compute_overlapping_tensor_groups
compute_overlapping_tensors = guards.compute_overlapping_tensors
SWEEP_MIN_BUCKET_SIZE = guards.overlap_sweep_min_bucket_size

default_mgr_enum = torch._dynamo.guards.GuardManagerType.GUARD_MANAGER


class AliasingGuardTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_tensor_aliasing_guard(self):
        guard_manager = RootGuardManager()

        a = torch.randn(3, 4)

        class Foo:
            def __init__(self, x, y):
                self.x = x
                self.y = y

        f_locals = Foo(a, a)

        x_guard_mgr = guard_manager.getattr_manager("x", "", a, default_mgr_enum)
        y_guard_mgr = guard_manager.getattr_manager("y", "", a, default_mgr_enum)
        install_object_aliasing_guard(x_guard_mgr, y_guard_mgr, ["x is y"], None)

        # Check structure
        x_guards = x_guard_mgr.get_leaf_guards()
        y_guards = y_guard_mgr.get_leaf_guards()
        self.assertEqual(len(x_guards), 1)
        self.assertEqual(len(y_guards), 1)
        self.assertTrue(isinstance(x_guards[0], OBJECT_ALIASING))
        self.assertTrue(isinstance(y_guards[0], OBJECT_ALIASING))
        # Check that the two guards are the same object
        self.assertTrue(x_guards[0] is y_guards[0])

        f_locals_unaliased = Foo(torch.randn(3, 4), torch.randn(3, 4))
        self.assertEqual(len(x_guard_mgr.get_leaf_guards()), 1)
        self.assertEqual(len(y_guard_mgr.get_leaf_guards()), 1)
        self.assertTrue(guard_manager.check(f_locals))

        self.assertFalse(guard_manager.check(f_locals_unaliased))

    def test_no_tensor_aliasing_guard(self):
        guard_manager = RootGuardManager()

        a = torch.randn(3, 4)

        class Foo:
            def __init__(self, x, y, z):
                self.x = x
                self.y = y
                self.z = z

        f_locals = Foo(a, a, a)

        x_guard_mgr = guard_manager.getattr_manager("x", "", a, default_mgr_enum)
        y_guard_mgr = guard_manager.getattr_manager("y", "", a, default_mgr_enum)
        z_guard_mgr = guard_manager.getattr_manager("z", "", a, default_mgr_enum)
        install_no_tensor_aliasing_guard(
            [x_guard_mgr, y_guard_mgr, z_guard_mgr],
            ["x", "y", "z"],
            ["no_aliasing(x, y, z)"],
            None,
        )

        # Check structure
        x_guards = x_guard_mgr.get_leaf_guards()
        y_guards = y_guard_mgr.get_leaf_guards()
        z_guards = z_guard_mgr.get_leaf_guards()
        self.assertEqual(len(x_guards), 1)
        self.assertEqual(len(y_guards), 1)
        self.assertEqual(len(z_guards), 1)
        self.assertTrue(isinstance(x_guards[0], NO_TENSOR_ALIASING))
        self.assertTrue(isinstance(y_guards[0], NO_TENSOR_ALIASING))
        self.assertTrue(isinstance(z_guards[0], NO_TENSOR_ALIASING))
        self.assertFalse(x_guard_mgr.has_unoptimized_relational_guard())
        self.assertFalse(y_guard_mgr.has_unoptimized_relational_guard())
        self.assertFalse(z_guard_mgr.has_unoptimized_relational_guard())
        # Check that the two guards are the same object
        self.assertTrue(x_guards[0] is y_guards[0] is z_guards[0])
        self.assertFalse(guard_manager.check(f_locals))
        self.assertFalse(guard_manager.check_verbose(f_locals).result)

        f_locals_unaliased = Foo(
            torch.randn(3, 4),
            torch.randn(3, 4),
            torch.randn(3, 4),
        )
        self.assertTrue(guard_manager.check(f_locals_unaliased))
        self.assertTrue(guard_manager.check_verbose(f_locals_unaliased).result)
        # Check that hash map is cleared.
        self.assertTrue(guard_manager.check(f_locals_unaliased))

        f_locals_unaliased = Foo(
            a,
            torch.randn(3, 4),
            a,
        )
        self.assertFalse(guard_manager.check(f_locals_unaliased))
        self.assertFalse(guard_manager.check_verbose(f_locals_unaliased).result)

    def test_dict_getitem_accessor_with_object_aliasing_guard(self):
        a = tuple(range(1000, 1002))
        b = tuple(range(1000, 1002))
        d = {"a": a}

        guards_manager = RootGuardManager()
        x_mgr = guards_manager.framelocals_manager(("x", 0), "x", a, default_mgr_enum)
        d_mgr = guards_manager.framelocals_manager(("d", 1), "d", d, default_mgr_enum)
        d_a_mgr = d_mgr.dict_getitem_manager("a", "d['a']", a, default_mgr_enum)
        install_object_aliasing_guard(x_mgr, d_a_mgr, ["x is d['a']"], None)

        self.assertTrue(d_a_mgr.has_object_aliasing_guard())
        self.assertTrue(d_a_mgr.has_unoptimized_relational_guard())
        self.assertTrue(guards_manager.check({"x": a, "d": d}))
        self.assertFalse(guards_manager.check({"x": b, "d": d}))

    def test_nested_framelocals_accessor_with_object_aliasing_guard(self):
        a = tuple(range(1000, 1002))
        b = tuple(range(1000, 1002))
        d = {"t": (a,)}

        guards_manager = RootGuardManager()
        x_mgr = guards_manager.framelocals_manager(("x", 0), "x", a, default_mgr_enum)
        d_mgr = guards_manager.framelocals_manager(("d", 1), "d", d, default_mgr_enum)
        # This synthetic nested FrameLocals accessor directly exercises the
        # descendant-accessor condition; production installs it only at root.
        d_t_mgr = d_mgr.framelocals_manager(
            ("t", 0), "d['t']", d["t"], default_mgr_enum
        )
        d_t_item_mgr = d_t_mgr.tuple_getitem_manager(
            0, "d['t'][0]", a, default_mgr_enum
        )
        install_object_aliasing_guard(x_mgr, d_t_item_mgr, ["x is d['t'][0]"], None)

        self.assertTrue(guards_manager.check({"x": a, "d": d}))
        self.assertFalse(guards_manager.check({"x": b, "d": d}))

    def _make_disjoint_storage_partition_guard(
        self, values, partition=(), storage_groups=()
    ):
        root = RootGuardManager()
        manager = root.framelocals_manager(("x", 0), "x", values, default_mgr_enum)
        children = [
            manager.tuple_getitem_manager(i, f"x[{i}]", t, default_mgr_enum)
            for i, t in enumerate(values)
        ]
        label = ["disjoint storage partition"]
        guards.install_storage_overlap_partition_guard(
            children, partition, storage_groups, label, None
        )
        return root

    def test_storage_overlap_partition_guard_storage_groups(self):
        # AOTAutograd rebuilds every view of a storage from one synthetic base,
        # so a view moved to another storage must fail the guard even when the
        # overlap partition is unchanged.
        storage, other = torch.randn(8), torch.randn(8)
        values = (storage[:2], storage[1:3], storage[4:6], torch.randn(2))
        root = self._make_disjoint_storage_partition_guard(
            values, partition=((0, 1),), storage_groups=((0, 1, 2),)
        )
        self.assertTrue(root.check({"x": values}))
        moved = (values[0], values[1], other[4:6], values[3])
        self.assertFalse(root.check({"x": moved}))
        # The singleton input can move anywhere that doesn't overlap.
        self.assertTrue(root.check({"x": values[:3] + (storage[6:8],)}))

    def test_disjoint_storage_partition_uses_live_metadata(self):
        backing = torch.empty(36)
        buffers = backing.split(4)
        columns = torch.empty(2, 8)
        strided = (columns[:, :4], columns[:, 4:])
        empty_base = torch.empty(1)
        empty = (empty_base[:0], empty_base[:0])
        values = buffers + strided + empty

        root = self._make_disjoint_storage_partition_guard(values)
        scope = {"x": values}
        self.assertTrue(root.check(scope))

        # Rebind an existing view to overlapping bytes in the same storage.
        view = buffers[-1]
        view.set_(backing.untyped_storage(), 2, view.shape, view.stride())
        self.assertFalse(root.check(scope))
        view.set_(backing.untyped_storage(), 32, view.shape, view.stride())
        self.assertTrue(root.check(scope))

        overlapping_columns = (strided[0], columns[:, 2:6])
        self.assertFalse(root.check({"x": buffers + overlapping_columns + empty}))
        self.assertFalse(root.check({"x": buffers + strided + (empty[0], empty[0])}))
        self.assertTrue(root.check(scope))

        class_checks = 0

        class NonTensor:
            @property
            def __class__(self):
                nonlocal class_checks
                class_checks += 1
                return type(self)

        value = NonTensor()
        self.assertTrue(root.check({"x": values[:-1] + (value,)}))
        self.assertEqual(class_checks, 1)

    def test_disjoint_storage_partition_distinct_storages(self):
        # The guard skips the overlap check when the inputs' storages are the
        # same distinct set as on an earlier call, so it must still see an
        # input's storage changing in place.
        base = torch.randn(8)
        values = (base[:4],) + tuple(torch.randn(4) for _ in range(9))
        root = self._make_disjoint_storage_partition_guard(values)
        scope = {"x": values}
        self.assertTrue(root.check(scope))
        self.assertTrue(root.check(scope))

        last, storage = values[-1], values[-1].untyped_storage()
        last.set_(base.untyped_storage(), 2, (4,), (1,))
        self.assertFalse(root.check(scope))
        last.set_(base.untyped_storage(), 4, (4,), (1,))
        self.assertTrue(root.check(scope))
        last.set_(storage, 0, (4,), (1,))
        self.assertTrue(root.check(scope))
        self.assertFalse(root.check({"x": values[:-1] + (values[0],)}))
        self.assertTrue(root.check(scope))

    def test_disjoint_storage_partition_tiled_views(self):
        backing = torch.empty(16, 16)
        tiles = tuple(
            backing[row : row + height, col : col + width]
            for row in (0, 4, 8, 12)
            for col, height, width in ((0, 4, 3), (4, 3, 4), (10, 3, 2))
        )
        root = self._make_disjoint_storage_partition_guard(tiles)
        self.assertTrue(root.check({"x": tiles[::-1]}))

        # A staggered tile still falls in disjoint columns. It must pass even
        # when the row-band check cannot prove the tiles are disjoint.
        staggered = tiles[:2] + (backing[1:4, 10:12],) + tiles[3:]
        self.assertTrue(root.check({"x": staggered}))

        overlapping = tiles[:2] + (backing[:3, 1:3],) + tiles[3:]
        self.assertFalse(root.check({"x": overlapping}))

        # Overlap across different starting rows needs the pairwise check.
        crossing = tiles[:2] + (backing[2:4, 2:6],) + tiles[3:]
        self.assertFalse(root.check({"x": crossing}))

        # This view starts in one storage row and overlaps the next.
        wrapped = backing.as_strided((1, 2), (16, 1), 15)
        wrapping = (wrapped, backing[1:2, :1], tiles[2][:1]) + tiles[3:]
        self.assertFalse(root.check({"x": wrapping}))

    def test_storage_overlap_partition_guard_text_appears_once(self):
        # The partition guard is attached to every input, and its text names
        # every input, so repeating it per input would be quadratic in size.
        root = self._make_disjoint_storage_partition_guard(torch.empty(40).split(4))
        wrapper = torch._dynamo.guards.GuardManagerWrapper(root)
        wrapper.populate_code_parts_for_debugging()
        label = "disjoint storage partition"
        self.assertEqual(str(wrapper).count(label), 1)
        self.assertEqual(sum(label in p for p in wrapper.code_parts), 1)

    def test_compute_overlapping_tensor_groups_buckets_storages(self):
        # Tensors on different storages never overlap, even when their element
        # ranges intersect: first[:6], second[:6] and the last tensor all span
        # elements 0-5.
        first = torch.arange(12)
        second = torch.arange(12)
        tensors = [
            first[:6],
            first[3:9],
            second[:6],
            second[3:9],
            torch.arange(6),
        ]

        groups = compute_overlapping_tensor_groups(tensors, symbolic=False)

        self.assertEqual(groups, [[0, 1], [2, 3]])
        self.assertEqual(
            compute_overlapping_tensors(tensors, symbolic=False),
            {0, 1, 2, 3},
        )

    def test_compute_overlapping_tensor_groups_repeated_tensor(self):
        # A repeated tensor overlaps itself without reading its metadata: a
        # sparse tensor has no strides, and an unbacked numel can't be compared
        # with 0.
        sparse = torch.eye(2).to_sparse_csr()
        shape_env = ShapeEnv()
        with FakeTensorMode(shape_env=shape_env):
            unbacked = torch.empty(shape_env.create_unbacked_symint(), 16)
        for t in (sparse, unbacked):
            for n in (2, SWEEP_MIN_BUCKET_SIZE):
                self.assertEqual(
                    compute_overlapping_tensor_groups([t] * n), [list(range(n))]
                )

    def _all_pairs_overlap_groups(self, tensors, symbolic=True):
        # Two-tensor calls always take the direct pairwise path, so they give
        # an all-pairs reference for the swept path used by larger buckets.
        parents = list(range(len(tensors)))

        def find(i):
            while parents[i] != i:
                i = parents[i]
            return i

        for i in range(len(tensors)):
            for j in range(i):
                pair = [tensors[j], tensors[i]]
                if compute_overlapping_tensor_groups(pair, symbolic=symbolic):
                    parents[find(i)] = find(j)
        components = {}
        for i in range(len(tensors)):
            components.setdefault(find(i), []).append(i)
        return sorted(c for c in components.values() if len(c) > 1)

    def test_compute_overlapping_tensor_groups_matches_all_pairs(self):
        gen = torch.Generator().manual_seed(0)

        def randint(lo, hi):
            return int(torch.randint(lo, hi, (), generator=gen))

        def random_view(base):
            mat = base[:3600].view(60, 60)
            cube = base.view(16, 16, 16)
            kind = randint(0, 100)
            if kind < 25:
                s = randint(0, 4000)
                return base[s : s + randint(1, 64)]
            if kind < 35:
                s = randint(0, 4000)
                return base[s : s + randint(1, 64) : randint(2, 9)]
            if kind < 60:
                # Tiles in the same row band have intersecting element ranges
                # but may be disjoint, which the sweep must hand to the
                # pairwise check.
                r, c = randint(0, 56), randint(0, 56)
                return mat[r : r + randint(1, 5), c : c + randint(1, 5)]
            if kind < 70:
                r, c = randint(0, 56), randint(0, 56)
                return mat[r : r + randint(1, 5), c : c + randint(1, 5)].t()
            if kind < 90:
                a, b, c = randint(0, 15), randint(0, 15), randint(0, 15)
                return cube[a : a + 2, b : b + 2, c : c + 2]
            if kind < 98:
                return base[randint(0, 4096) :][:0]
            return base

        for _ in range(300):
            bases = [torch.zeros(4096) for _ in range(randint(1, 5))]
            tensors = [
                random_view(bases[randint(0, len(bases))])
                for _ in range(randint(8, 60))
            ]
            tensors += [tensors[randint(0, len(tensors))] for _ in range(2)]
            expected = self._all_pairs_overlap_groups(tensors, symbolic=False)
            actual = compute_overlapping_tensor_groups(tensors, symbolic=False)
            self.assertEqual(actual, expected)

    def test_compute_overlapping_tensor_groups_symbolic(self):
        shape_env = ShapeEnv()
        s0 = shape_env.create_symintnode(
            shape_env.create_symbol(20, ConstantSource("s0")), hint=20
        )
        s1 = shape_env.create_symintnode(
            shape_env.create_symbol(10, ConstantSource("s1")), hint=10
        )
        with FakeTensorMode(shape_env=shape_env):
            base = torch.empty(s0, s1)
            flat = base.view(-1)

            # Views sharing offset 0 must not make the sort install a
            # tie-break guard on their last elements.
            tied = [
                base,
                base[0],
                base[0, :3],
                base[0, :1],
                base[:, 0],
                base[:2, 0],
                base[:3],
                base[:1],
                base[:, :2],
                base[:2, :2],
            ]
            self.assertGreaterEqual(len(tied), SWEEP_MIN_BUCKET_SIZE)
            expected = self._all_pairs_overlap_groups(tied)
            guards = list(shape_env.guards)
            self.assertEqual(compute_overlapping_tensor_groups(tied), expected)
            self.assertEqual(shape_env.guards, guards)

            # Symbolic offsets whose order isn't implied by the symbols'
            # ranges. The sweep may install different guards here, but the
            # partition must match the all-pairs result.
            mixed = [
                base[1],
                base[2],
                base[3],
                base[1:3, 1],
                base[5:7, 2:4],
                base[6:8, 3:5],
                base[6:8, 5:7],
                flat[s0 : s0 + 2],
                flat[s0 + 1 : s0 + 3],
                flat[2 * s0 : 2 * s0 + 1],
                base[10:12, :2],
                base[11],
                base[14],
                base[15, :3],
            ]
            self.assertGreaterEqual(len(mixed), SWEEP_MIN_BUCKET_SIZE)
            expected = self._all_pairs_overlap_groups(mixed)
            groups = compute_overlapping_tensor_groups(mixed)
            self.assertEqual(groups, expected)
            self.assertGreaterEqual(len(groups), 2)

    def test_compute_overlapping_tensor_groups_symbolic_ties(self):
        # Two offsets with equal hints. The pairwise check only records how
        # the later tensor's offset compares to the earlier one's, so the sweep
        # must not also record the opposite comparison, which would pin the
        # offsets as equal.
        shape_env = ShapeEnv(duck_shape=False)
        a, b = (
            shape_env.create_symintnode(
                shape_env.create_symbol(3, ConstantSource(name)), hint=3
            )
            for name in ("a", "b")
        )
        with FakeTensorMode(shape_env=shape_env):
            flat = torch.empty(1000)
            views = [flat[a : a + 2], flat[b : b + 2]]
            views += [
                flat[100 + 5 * k : 102 + 5 * k]
                for k in range(SWEEP_MIN_BUCKET_SIZE - 2)
            ]
            self.assertEqual(compute_overlapping_tensor_groups(views), [[0, 1]])
        # The pairwise check accepts a = 4, b = 3.
        values = {a.node.expr: 4, b.node.expr: 3}
        for guard in shape_env.guards:
            self.assertTrue(guard.expr.subs(values), guard.expr)


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
