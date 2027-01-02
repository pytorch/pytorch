"""
PYTEST_DONT_REWRITE (prevents pytest from rewriting assertions, which interferes
with Dynamo's handling of assert statements in compiled code)
"""

# Owner(s): ["module: dynamo"]
import copy
import sys
from unittest.mock import patch

import torch
import torch._dynamo
import torch._dynamo.test_case
import torch._dynamo.testing
from torch._dynamo.code_context import code_context
from torch.testing._internal.common_utils import HardwareClassification


class ExportMetadataTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_export_with_stack_trace(self):
        inp = torch.randn(4, 4)

        class MyBlock(torch.nn.Module):
            def forward(self, x):
                x = torch.nn.functional.linear(x, torch.randn(4, 4))
                return torch.cos(x).relu() + 1

        class MyModule(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.block = MyBlock()

            def forward(self, x):
                out = self.block(x)
                return out

        exported = torch._dynamo.export(MyModule(), aten_graph=False)(inp)
        out_graph = exported[0]

        for node in out_graph.graph.nodes:
            if node.op not in {"placeholder", "output"}:
                self.assertTrue(node.stack_trace is not None)
                self.assertTrue(node.meta["nn_module_stack"] is not None)
                self.assertTrue(node.meta["source_fn_stack"] is not None)

        torch._dynamo.reset()

        exported = torch._dynamo.export(MyModule(), aten_graph=True)(inp)
        out_graph = exported[0]
        for node in out_graph.graph.nodes:
            if node.op == "call_function":
                self.assertTrue(node.stack_trace is not None)
                self.assertTrue(node.meta["nn_module_stack"] is not None)
                self.assertTrue(node.meta["source_fn_stack"] is not None)
                self.assertTrue(node.meta["val"] is not None)
                self.assertTrue(node.meta["original_aten"] is not None)

    def test_fx_stack_trace_cache_locations(self):
        def inner(x):
            return x.sin() + x.cos()

        def outer(x):
            a = inner(x)
            b = inner(a)
            for _ in range(3):
                b = b.sin()
            return b

        graphs = []

        def backend(gm, _inputs):
            graphs.append(gm)
            return gm.forward

        compiled = torch.compile(outer, backend=backend, fullgraph=True, dynamic=False)
        for size in (3, 5, 3):
            x = torch.arange(size, dtype=torch.float32)
            self.assertEqual(compiled(x), outer(x))

        self.assertEqual(len(graphs), 2)
        for gm in graphs:
            sin_nodes = [
                node
                for node in gm.graph.nodes
                if node.op == "call_method" and node.target == "sin"
            ]
            cos_nodes = [
                node
                for node in gm.graph.nodes
                if node.op == "call_method" and node.target == "cos"
            ]
            self.assertEqual(len(sin_nodes), 5)
            self.assertEqual(len(cos_nodes), 2)
            self.assertNotEqual(sin_nodes[0].stack_trace, cos_nodes[0].stack_trace)
            self.assertNotEqual(sin_nodes[0].stack_trace, sin_nodes[1].stack_trace)
            self.assertIs(sin_nodes[2].stack_trace, sin_nodes[3].stack_trace)
            self.assertIs(sin_nodes[3].stack_trace, sin_nodes[4].stack_trace)

    def test_fx_stack_trace_skips_nn_modules_frames(self):
        class Mod(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(2, 2)

            def forward(self, x):
                return self.linear(x)

        graphs = []

        def backend(gm, _inputs):
            graphs.append(gm)
            return gm.forward

        torch.compile(Mod(), backend=backend)(torch.randn(1, 2))
        (node,) = graphs[0].graph.find_nodes(
            op="call_function", target=torch._C._nn.linear
        )
        self.assertIn("return self.linear(x)", node.stack_trace)
        self.assertNotIn("modules", node.stack_trace)

    def test_fx_stack_trace_cache_distinct_callers(self):
        def inner(x):
            return x.sin()

        def first(x):
            return inner(x)

        def second(x):
            return inner(x)

        def outer(x):
            return first(x) + second(x)

        graphs = []

        def backend(gm, _inputs):
            graphs.append(gm)
            return gm.forward

        x = torch.arange(3, dtype=torch.float32)
        self.assertEqual(
            torch.compile(outer, backend=backend, fullgraph=True)(x), outer(x)
        )
        self.assertEqual(len(graphs), 1)
        sin_nodes = [
            node
            for node in graphs[0].graph.nodes
            if node.op == "call_method" and node.target == "sin"
        ]
        self.assertEqual(len(sin_nodes), 2)
        self.assertIn("in first", sin_nodes[0].stack_trace)
        self.assertIn("in second", sin_nodes[1].stack_trace)
        self.assertNotEqual(sin_nodes[0].stack_trace, sin_nodes[1].stack_trace)

    def test_fx_stack_trace_cache_multiline_source(self):
        def fn(x):
            for _ in range(2):
                x = x.sin().add(
                    x.cos(),
                )
            return x

        graphs = []

        def backend(gm, _inputs):
            graphs.append(gm)
            return gm.forward

        x = torch.arange(3, dtype=torch.float32)
        self.assertEqual(torch.compile(fn, backend=backend, fullgraph=True)(x), fn(x))
        self.assertEqual(len(graphs), 1)
        add_nodes = [
            node
            for node in graphs[0].graph.nodes
            if node.op == "call_method" and node.target == "add"
        ]
        self.assertEqual(len(add_nodes), 2)
        self.assertIs(add_nodes[0].stack_trace, add_nodes[1].stack_trace)
        self.assertIn("x.sin().add(", add_nodes[0].stack_trace)
        if sys.version_info >= (3, 13):
            self.assertIn("x.cos()", add_nodes[0].stack_trace)

    def test_export_preserves_nn_module_stack_for_get_attr(self):
        inp = torch.randn(4, 4)

        class MyBlock(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(1, 1))
                self.buffer = torch.nn.Buffer(torch.ones(1, 1))

            def forward(self, x):
                x = torch.nn.functional.linear(x, torch.randn(4, 4))
                return torch.cos(x).relu() + self.weight + self.buffer

        class MyModule(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.block = MyBlock()

            def forward(self, x):
                out = self.block(x)
                return out

        m = MyModule()
        exported = torch._dynamo.export(m, aten_graph=False)(inp)
        out_graph = exported[0]

        attr_access_count = 0
        for node in out_graph.graph.nodes:
            if node.op == "get_attr":
                attr_access_count += 1
                self.assertTrue(node.meta["nn_module_stack"] is not None)
        self.assertEqual(attr_access_count, 2)

        torch._dynamo.reset()

        exported = torch._dynamo.export(m, aten_graph=True)(inp)
        out_graph = exported[0]

        attr_access_count = 0
        for node in out_graph.graph.nodes:
            if node.op == "get_attr":
                attr_access_count += 1
                self.assertTrue(node.meta["nn_module_stack"] is not None)
        self.assertEqual(attr_access_count, 2)

    def test_export_nn_module_stack_contains_module_path_prefix(self):
        """nn_module_stack paths from Dynamo use the L['self']. prefix format.

        Any downstream pass that reconstructs module hierarchy from
        nn_module_stack (e.g. ONNX export, custom hardware backends,
        quantisation) must know how to strip the L['self']. prefix to
        get clean dotted module paths.  This test ensures Dynamo
        continues to produce that format so such consumers can rely on
        it.
        """
        inp = torch.randn(4, 4)

        class Inner(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(4, 4)

            def forward(self, x):
                return self.linear(x)

        class Outer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.inner = Inner()

            def forward(self, x):
                return self.inner(x)

        m = Outer()
        exported = torch._dynamo.export(m, aten_graph=False)(inp)
        out_graph = exported[0]

        found_prefixed = False
        for node in out_graph.graph.nodes:
            stack = node.meta.get("nn_module_stack") or {}
            for path, _cls in stack.values():
                if not isinstance(path, str):
                    continue
                if path == "L['self']":
                    continue
                self.assertTrue(
                    path.startswith("L['self']."),
                    f"Unexpected nn_module_stack path format: {path}",
                )
                found_prefixed = True
                # After prefix, should have valid dotted module path
                clean = path[len("L['self'].") :]
                self.assertTrue(
                    len(clean) > 0,
                    "Module path after L['self']. prefix should not be empty",
                )
        self.assertTrue(
            found_prefixed,
            "Expected at least one nn_module_stack entry using L['self']. prefix",
        )

    def test_export_nn_module_stack_class_is_type(self):
        """nn_module_stack class entries are actual types with __name__.

        Passes that render module names (ONNX, debugging tools, custom
        backends) access cls.__name__ on nn_module_stack entries.
        This test ensures the class values remain real type objects,
        not serialised strings.
        """
        inp = torch.randn(4, 4)

        class MyBlock(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(4, 4)

            def forward(self, x):
                return self.linear(x)

        class MyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.block = MyBlock()

            def forward(self, x):
                return self.block(x)

        m = MyModel()
        exported = torch._dynamo.export(m, aten_graph=False)(inp)
        out_graph = exported[0]

        found_class = False
        for node in out_graph.graph.nodes:
            stack = node.meta.get("nn_module_stack") or {}
            for _path, cls in stack.values():
                found_class = True
                self.assertTrue(
                    isinstance(cls, type),
                    f"Expected a type in nn_module_stack, got {type(cls)}: {cls}",
                )
        self.assertTrue(found_class)

    def test_export_nn_module_stack_nested_module_list(self):
        """nn_module_stack reflects ModuleList child indices in paths.

        Models with nn.ModuleList (e.g. transformer layers) produce
        numeric path components like 'layers.0', 'layers.1'.  Passes
        that detect repeated identical blocks rely on these numeric
        components being present and structurally consistent across
        repeated children.
        """
        n_blocks = 3
        inp = torch.randn(4, 4)

        class Block(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(4, 4)

            def forward(self, x):
                return self.linear(x)

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = torch.nn.ModuleList([Block() for _ in range(n_blocks)])

            def forward(self, x):
                for layer in self.layers:
                    x = layer(x)
                return x

        m = Model()
        exported = torch._dynamo.export(m, aten_graph=False)(inp)
        out_graph = exported[0]

        # Collect all module paths that reference layers.N
        layer_indices = set()
        for node in out_graph.graph.nodes:
            stack = node.meta.get("nn_module_stack") or {}
            for path, _cls in stack.values():
                if not isinstance(path, str):
                    continue
                # Strip L['self']. if present
                clean = path
                clean = clean.removeprefix("L['self'].")
                # Match "layers.N" components
                if clean.startswith("layers."):
                    parts = clean.split(".")
                    if len(parts) >= 2 and parts[1].isdigit():
                        layer_indices.add(int(parts[1]))

        self.assertEqual(
            layer_indices,
            set(range(n_blocks)),
            f"Expected all {n_blocks} ModuleList children to appear in nn_module_stack paths",
        )

    def test_export_nn_module_stack_ordering_outermost_to_innermost(self):
        """nn_module_stack entries are ordered outermost to innermost.

        Consumers that reconstruct module trees iterate nn_module_stack
        in insertion order (dict ordering) to walk from the root toward
        the leaf.  This test validates that deeper modules always appear
        later in the ordered dict.
        """
        inp = torch.randn(4, 4)

        def model_creator(depth: int) -> torch.nn.Module:
            class Chain(torch.nn.Module):
                def __init__(self, level: int):
                    super().__init__()
                    # For depth N, chain of modules is Root.level_0..level_{N-2}; final leaf is .linear
                    if level == depth - 2:
                        self.linear = torch.nn.Linear(4, 4)
                    else:
                        self._next_name = f"level_{level + 1}"
                        setattr(self, self._next_name, Chain(level + 1))

                def forward(self, x):
                    if hasattr(self, "linear"):
                        return self.linear(x)
                    return getattr(self, self._next_name)(x)

            class Root(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.level_0 = Chain(level=0)

                def forward(self, x):
                    return self.level_0(x)

            return Root()

        for depth in (3, 6, 9):
            with self.subTest(depth=depth):
                m = model_creator(depth)
                exported = torch._dynamo.export(m, aten_graph=False)(inp)
                out_graph = exported[0]

                max_stack_len = 0
                for node in out_graph.graph.nodes:
                    stack = node.meta.get("nn_module_stack") or {}
                    if len(stack) < 2:
                        continue
                    max_stack_len = max(max_stack_len, len(stack))
                    paths = []
                    for path, _cls in stack.values():
                        if isinstance(path, str):
                            clean = path
                            if clean.startswith("L['self']."):
                                clean = clean[len("L['self'].") :]
                            elif clean == "L['self']":
                                clean = ""
                            paths.append(clean)
                    # Prefix-chain invariant: each path extends its predecessor
                    for k in range(1, len(paths)):
                        if not paths[k - 1]:
                            # Root (empty string) is prefix of everything
                            continue
                        self.assertTrue(
                            paths[k].startswith(paths[k - 1] + "."),
                            f"Path {paths[k]!r} is not a child of {paths[k - 1]!r}",
                        )
                # The deepest node should reflect the full nesting chain
                self.assertGreaterEqual(
                    max_stack_len,
                    depth,
                    f"Expected max nn_module_stack depth >= {depth} for model with depth={depth}",
                )

    def test_export_source_fn_stack_entries_have_valid_targets(self):
        """source_fn_stack entries are indexable sequences starting with (str, target, ...).

        The target is either a string method name or an object with a
        __name__ attribute, depending on the operation kind.
        """
        inp = torch.randn(4, 4)

        class MyModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(4, 4)

            def forward(self, x):
                return self.linear(x).relu()

        m = MyModule()
        exported = torch._dynamo.export(m, aten_graph=False)(inp)
        out_graph = exported[0]

        found_stack = False
        for node in out_graph.graph.nodes:
            if node.op in {"placeholder", "output"}:
                continue
            sfn_stack = node.meta.get("source_fn_stack", [])
            if not sfn_stack:
                continue
            found_stack = True

            # Must be a list/tuple of list/tuple entries
            self.assertIsInstance(sfn_stack, (list, tuple))
            for entry in sfn_stack:
                self.assertIsInstance(entry, (list, tuple))
                self.assertGreaterEqual(
                    len(entry),
                    2,
                    f"source_fn_stack entry should have >= 2 elements: {entry}",
                )
                # First element is a string name
                self.assertIsInstance(entry[0], str)
                # Method targets are strings; function and class targets have __name__.
                fn_or_cls = entry[1]
                self.assertTrue(
                    isinstance(fn_or_cls, str) or hasattr(fn_or_cls, "__name__"),
                    f"source_fn_stack entry[1] ({fn_or_cls}) is neither a str nor named",
                )
        self.assertTrue(found_stack, "Expected at least one source_fn_stack entry")

    def test_export_nn_module_stack_patched_module(self):
        def forward(self, x, y):
            return x * y

        class Toplevel(torch.nn.Module):
            def __init__(self, m):
                super().__init__()
                self.m = m

            def forward(self, x, y):
                return self.m(x, y)

        class M(torch.nn.Module):
            def forward(self, x, y):
                return x + y

        t = Toplevel(M())
        t.m.forward = forward.__get__(t.m, M)
        x, y = torch.rand(3), torch.rand(3)
        gm, _ = torch._dynamo.export(t, x, y)

        self.assertTrue(torch.allclose(forward(None, x, y), gm(x, y)))
        for node in gm.graph.nodes:
            if node.op == "call_function":
                self.assertIn("nn_module_stack", node.meta)

    def test_preserve_fx_node_metadata(self):
        class Module1(torch.nn.Module):
            def forward(self, x):
                return torch.sin(x)

        class Module2(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.mod1 = Module1()

            def forward(self, x):
                x = torch.cos(x)
                x = self.mod1(x)
                x = torch.relu(x)
                return x

        def fn(x):
            return torch.abs(x)

        mod = Module2()
        inp = torch.randn(3, 3)

        gm, _ = torch._dynamo.export(mod)(inp)

        # replace relu with fn
        gm_edit = copy.deepcopy(gm)
        for nd in gm_edit.graph.nodes:
            if nd.target == torch.relu:
                nd.target = fn
                nd.meta.clear()
                break
        gm_edit.recompile()

        gm2, _ = torch._dynamo.export(gm_edit)(inp)

        self.assertExpectedInline(
            gm.code.strip(),
            """\
def forward(self, x):
    arg0, = fx_pytree.tree_flatten_spec(([x], {}), self._in_spec)
    l_x_ = arg0
    x = torch.cos(l_x_);  l_x_ = None
    x_1 = torch.sin(x);  x = None
    x_2 = torch.relu(x_1);  x_1 = None
    return pytree.tree_unflatten([x_2], self._out_spec)""",
        )

        def _constais_op(gm, target):
            for nd in gm.graph.nodes:
                if nd.target == target:
                    return True
            return False

        self.assertTrue(_constais_op(gm_edit, torch.cos))
        self.assertTrue(_constais_op(gm_edit, torch.sin))
        self.assertTrue(not _constais_op(gm_edit, torch.relu))

        self.assertExpectedInline(
            gm2.code.strip(),
            """\
def forward(self, x):
    arg0, = fx_pytree.tree_flatten_spec(([x], {}), self._in_spec)
    l_x_ = arg0
    x = torch.cos(l_x_);  l_x_ = None
    x_1 = torch.sin(x);  x = None
    x_2 = torch.abs(x_1);  x_1 = None
    return pytree.tree_unflatten([x_2], self._out_spec)""",
        )

        # check for other metadata
        for op in (torch.sin, torch.cos):
            nd1 = next(filter(lambda nd: nd.target == op, gm.graph.nodes))
            nd2 = next(filter(lambda nd: nd.target == op, gm2.graph.nodes))
            self.assertTrue(
                ("nn_module_stack" in nd1.meta) == ("nn_module_stack" in nd2.meta)
            )
            if "nn_module_stack" in nd1.meta:
                self.assertEqual(
                    nd1.meta["nn_module_stack"], nd2.meta["nn_module_stack"]
                )
            self.assertEqual(nd1.meta["stack_trace"], nd2.meta["stack_trace"])

    def test_preserve_fx_node_metadata_recompile(self):
        def fn(x):
            return torch.sin(x)

        gm, _ = torch._dynamo.export(fn)(torch.randn(3, 3))
        do_export = torch._dynamo.export(gm)
        torch.compile(fn, backend="eager")(torch.randn(3, 3))
        gm1, _ = do_export(torch.randn(3, 3))
        gm2, _ = do_export(torch.randn(5, 3))

        self.assertExpectedInline(
            gm1.code.strip(),
            """\
def forward(self, x):
    arg0, = fx_pytree.tree_flatten_spec(([x], {}), self._in_spec)
    l_x_ = arg0
    sin = torch.sin(l_x_);  l_x_ = None
    return pytree.tree_unflatten([sin], self._out_spec)""",
        )
        self.assertExpectedInline(
            gm2.code.strip(),
            """\
def forward(self, x):
    arg0, = fx_pytree.tree_flatten_spec(([x], {}), self._in_spec)
    l_x_ = arg0
    sin = torch.sin(l_x_);  l_x_ = None
    return pytree.tree_unflatten([sin], self._out_spec)""",
        )

    def test_preserve_fx_node_metadata_inline(self):
        def f1(x):
            return torch.sin(x)

        gm, _ = torch._dynamo.export(f1)(torch.randn(3, 3))

        def f2(x):
            x = torch.cos(x)
            return gm(x)

        gm2, _ = torch._dynamo.export(f2)(torch.randn(3, 3))

        self.assertExpectedInline(
            gm2.code.strip(),
            """\
def forward(self, x):
    arg0, = fx_pytree.tree_flatten_spec(([x], {}), self._in_spec)
    l_x_ = arg0
    x = torch.cos(l_x_);  l_x_ = None
    sin = torch.sin(x);  x = None
    return pytree.tree_unflatten([sin], self._out_spec)""",
        )

    def test_preserve_fx_node_metadata_reads_original_graph_once(self):
        def f1(x):
            for _ in range(5):
                x = torch.sin(x)
            return x

        gm, _ = torch._dynamo.export(f1)(torch.randn(3, 3))
        orig_stack_traces = [
            nd.meta["stack_trace"] for nd in gm.graph.nodes if nd.target is torch.sin
        ]

        def f2(x):
            return torch.cos(gm(torch.cos(x)))

        # one lookup for each time that the traced code object changes
        for fn, num_lookups in ((gm, 1), (f2, 3)):
            with patch.object(
                torch._dynamo._node_metadata, "code_context", wraps=code_context
            ) as mock_code_context:
                gm2, _ = torch._dynamo.export(fn)(torch.randn(3, 3))
            self.assertEqual(mock_code_context.get_context.call_count, num_lookups)
            nodes = gm2.graph.find_nodes(op="call_function", target=torch.sin)
            self.assertEqual(
                [nd.meta["stack_trace"] for nd in nodes], orig_stack_traces
            )
            for nd in gm2.graph.find_nodes(op="call_function", target=torch.cos):
                self.assertNotIn(nd.meta["stack_trace"], orig_stack_traces)

    def test_preserve_fx_node_metadata_graph_break(self):
        def fn(x):
            x = torch.sin(x)
            x = torch.abs(x)
            return torch.cos(x)

        def bad_fn(x):
            torch._dynamo.graph_break()
            return x

        gm, _ = torch._dynamo.export(fn)(torch.randn(3, 3))

        # replace abs with graph break
        gm_edit = copy.deepcopy(gm)
        for nd in gm_edit.graph.nodes:
            if nd.target == torch.abs:
                nd.target = bad_fn
                nd.meta.clear()
                break
        gm_edit.recompile()

        expected = [
            """sin = torch.sin(l_x_)""",
            """cos = torch.cos(l_nested_frame_values_0_1_)""",
        ]

        def test_backend(gm: torch.fx.GraphModule, example_inputs):
            self.assertTrue(expected)
            # Normalize output for dynamic and not
            for nd in gm.graph.nodes:
                if "example_value" in nd.meta:
                    del nd.meta["example_value"]
            self.assertIn(expected[0], gm.print_readable(print_output=False))
            expected.pop(0)
            return gm.forward

        torch._dynamo.reset()
        opt_gm_edit = torch.compile(gm_edit, backend=test_backend)
        opt_gm_edit(torch.randn(3, 3))


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
