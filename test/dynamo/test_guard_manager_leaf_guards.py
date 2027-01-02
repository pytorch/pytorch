# Owner(s): ["module: dynamo"]
import functools
import weakref

import torch
import torch._dynamo
import torch._dynamo.test_case
import torch.fx.traceback as fx_traceback
from torch._C._dynamo import guards
from torch._library.fake_class_registry import FakeScriptObject
from torch.testing._internal.common_utils import (
    HardwareClassification,
    skipIfCppFakeTensor,
)


RootGuardManager = guards.RootGuardManager

default_mgr_enum = torch._dynamo.guards.GuardManagerType.GUARD_MANAGER


def id_type(x):
    return id(type(x))


def equals_match(x, expected):
    return x == expected


def equals_match_verbose_code_parts(expected):
    return [f"x == {expected}"]


class LeafGuardTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_python_lambda_leaf_guard(self):
        root = RootGuardManager()
        const_guard = guards.LAMBDA_GUARD(
            root,
            functools.partial(equals_match, expected=5),
            equals_match_verbose_code_parts(5),
            None,
        )
        self.assertTrue(const_guard(5))
        self.assertFalse(const_guard(4))
        self.assertFalse(const_guard("foo"))

    def test_type_guard(self):
        root = RootGuardManager()
        foo = 4
        guard = guards.TYPE_MATCH(root, id_type(foo), ["type(x) == int"], None)

        self.assertTrue(guard(5))
        self.assertTrue(guard(4))
        self.assertFalse(guard("foo"))

        foo = {"a": 1}
        guard = guards.TYPE_MATCH(root, id_type(foo), ["type(x) == dict"], None)
        self.assertTrue(guard(foo))
        self.assertTrue(guard({}))
        self.assertFalse(guard(5))
        self.assertFalse(guard("foo"))

        class Foo:
            def __init__(self, x, y):
                self.x = x
                self.y = y

        foo = Foo(1, 2)

        guard = guards.TYPE_MATCH(root, id_type(foo), ["type(x) == Foo"], None)
        self.assertTrue(guard(foo))
        self.assertFalse(guard({}))
        self.assertFalse(guard(5))
        self.assertFalse(guard("foo"))

    def test_fake_script_type_match_guard(self):
        class Real:
            pass

        class Other:
            pass

        root = RootGuardManager()
        real = Real()
        fake = FakeScriptObject(object(), "Real", real)
        guard = guards.FAKE_SCRIPT_TYPE_MATCH(
            root,
            FakeScriptObject,
            id_type(real),
            ["type match through FakeScriptObject"],
            None,
        )

        # Passes for the FakeScriptObject at compile time and the real
        # underlying object at runtime.
        self.assertTrue(guard(fake))
        self.assertTrue(guard(real))
        # Different real type wrapped in FakeScriptObject should fail.
        self.assertFalse(guard(FakeScriptObject(object(), "Other", Other())))
        # Different raw type should fail.
        self.assertFalse(guard(Other()))
        self.assertFalse(guard(5))

    def test_id_guard(self):
        root = RootGuardManager()
        foo = 4
        guard = guards.ID_MATCH(root, id(foo), ["id(x) == id(foo)"], None)

        self.assertTrue(guard(foo))
        self.assertFalse(guard(5))
        self.assertFalse(guard("foo"))

        foo = {"a": 1}
        guard = guards.ID_MATCH(root, id(foo), ["id(x) == id(foo)"], None)
        self.assertTrue(guard(foo))
        self.assertFalse(guard({"a": 1}))
        self.assertFalse(guard({}))
        self.assertFalse(guard(5))

    def test_equals_guard(self):
        root = RootGuardManager()
        foo = 4
        guard = guards.EQUALS_MATCH(root, foo, ["x == 4"], None)

        self.assertTrue(guard(4))
        self.assertFalse(guard(5))
        self.assertFalse(guard("foo"))

        # tuple
        foo = (1, 2, 3)
        guard = guards.EQUALS_MATCH(root, foo, ["x == foo"], None)
        self.assertTrue(guard(foo))
        self.assertTrue(guard((1, 2, 3)))
        self.assertFalse(guard((1, 2, 3, 4)))
        self.assertFalse(guard({}))

        # list
        foo = [1, 2, 3]
        guard = guards.EQUALS_MATCH(root, foo, ["x == foo"], None)
        self.assertTrue(guard(foo))
        self.assertTrue(guard([1, 2, 3]))
        self.assertFalse(guard([1, 2, 3, 4]))

        # type
        foo = int
        guard = guards.EQUALS_MATCH(root, foo, ["x == foo"], None)
        self.assertTrue(guard(foo))
        self.assertTrue(guard(int))
        self.assertFalse(guard(float))

    def test_default_device_guard(self):
        root = RootGuardManager()
        foo = 1
        guard = guards.DEFAULT_DEVICE(root, ["cpu device"], None)
        self.assertTrue(guard(foo))

        try:
            torch.set_default_device("meta")
            self.assertFalse(guard(foo))
        finally:
            torch.set_default_device(None)

    def test_fx_annotation_guard(self):
        root = RootGuardManager()
        root.add_fx_annotation_guard({"tag": "a"}, ["tag a"], None)
        self.assertFalse(root.check({}))
        with fx_traceback.annotate({"tag": "a"}):
            self.assertTrue(root.check({}))
        with fx_traceback.annotate({"tag": "b"}):
            self.assertFalse(root.check({}))

    def test_lambda_guard_no_args(self):
        passes = True
        root = RootGuardManager()
        root.add_lambda_guard_no_args(lambda: passes, ["passes"], None)
        self.assertTrue(root.check({}))
        passes = False
        self.assertFalse(root.check({}))

    def test_length_check_guard(self):
        root = RootGuardManager()
        foo = [1, 2, 3]
        guard = guards.LENGTH_CHECK(root, len(foo), ["len(x) == len(foo)"], None)
        self.assertTrue(guard(foo))
        self.assertFalse(guard([]))

    def test_no_hasattr_guard(self):
        root = RootGuardManager()

        class Bar:
            def __init__(self) -> None:
                self.bar = 2

        bar = Bar()

        class Foo:
            def __init__(self) -> None:
                self.foo = 2

        foo = Foo()

        guard = guards.NO_HASATTR(root, "foo", ["hasattr(x, 'foo') == False"], None)
        self.assertTrue(guard(bar))
        self.assertFalse(guard(foo))

    def test_tensor_match_guard(self):
        guard_manager = RootGuardManager()
        x = torch.randn(4, 4)
        size = list(x.size())
        stride = list(x.stride())
        guard_manager.add_tensor_match_guard(
            x,
            size,
            stride,
            "x",
            ["check_tensor(x)"],
            None,
            type(x),
            torch._C._dispatch_keys(x),
            False,
        )
        self.assertTrue(guard_manager.check(x))
        self.assertTrue(guard_manager.check_verbose(x).result)
        self.assertTrue(guard_manager.check(torch.randn(4, 4)))
        self.assertTrue(guard_manager.check_verbose(torch.randn(4, 4)).result)
        self.assertFalse(guard_manager.check(x.t_()))

        x = torch.randn(4, 4)
        x.t_()
        debug_info = guard_manager.check_verbose(x)
        print(debug_info.verbose_code_parts[0])
        self.assertTrue(
            "tensor 'x' stride mismatch" in debug_info.verbose_code_parts[0]
        )

    @skipIfCppFakeTensor("no nested tensor support")
    def test_tensor_match_guard_throw_restores_torch_function(self):
        # The root disables the TorchFunction TLS while its accessors run and
        # restores it on scope exit, so a C++ throw out of an accessor leaves
        # the state as it found it. TENSOR_MATCH on a strided nested tensor is
        # such a throw: it fires a TORCH_CHECK reading the strides (check) or
        # sizes (check_verbose). The guard is built from explicit size and
        # stride lists because building it from the tensor reads the same
        # strides, and the accessor is the root's own so nothing else can
        # reject the input first.
        nested = torch.nested.nested_tensor(
            [torch.randn(2, 3), torch.randn(3, 3)], layout=torch.strided
        )
        root = RootGuardManager()
        manager = root.dict_getitem_manager("x", "L['x']", nested, default_mgr_enum)
        manager.add_tensor_match_guard(
            nested,
            [None] * 3,
            [None] * 3,
            "x",
            ["check_tensor(x)"],
            None,
            type(nested),
            torch._C._dispatch_keys(nested),
        )
        # Under a non-default state, so restoring the captured old state is
        # told apart from resetting to ENABLED.
        err = "NestedTensorImpl doesn't support"
        with torch._C.DisableTorchFunctionSubclass():
            state = torch._C._get_torch_function_state()
            self.assertEqual(state, torch._C._TorchFunctionState.SUBCLASSES_DISABLED)
            with self.assertRaisesRegex(RuntimeError, err):
                root.check({"x": nested})
            self.assertEqual(torch._C._get_torch_function_state(), state)
            with self.assertRaisesRegex(RuntimeError, err):
                root.check_verbose({"x": nested})
            self.assertEqual(torch._C._get_torch_function_state(), state)

    def test_tensor_match_guard_sparse_compressed(self):
        for layout, blocksize in (
            (torch.sparse_csr, None),
            (torch.sparse_csc, None),
            (torch.sparse_bsr, (1, 1)),
            (torch.sparse_bsc, (1, 1)),
        ):
            with self.subTest(layout=layout):
                x = torch.eye(4).to_sparse(layout=layout, blocksize=blocksize)
                guard_manager = RootGuardManager()
                guard_manager.add_tensor_match_guard(
                    x,
                    list(x.size()),
                    [-1, -1],
                    "x",
                    ["check_tensor(x)"],
                    None,
                    type(x),
                    torch._C._dispatch_keys(x),
                    False,
                )
                self.assertTrue(guard_manager.check(x))
                y = torch.eye(3).to_sparse(layout=layout, blocksize=blocksize)
                self.assertFalse(guard_manager.check(y))

    def test_weakref_alive_guard(self):
        root = RootGuardManager()
        x = torch.rand(3, 4)
        weakref_x = weakref.ref(x)

        guard = guards.NOT_NONE(root, ["weakref_x is not None"], None)
        self.assertTrue(guard(weakref_x()))
        del x
        self.assertFalse(guard(weakref_x()))

    def test_call_function_no_args_guard(self):
        root = RootGuardManager()
        x = 0
        guard = guards.EQUALS_MATCH(root, x, [0], None)
        self.assertTrue(guard(x))
        self.assertFalse(guard(x + 1))
        self.assertFalse(guard(x + 2))


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
