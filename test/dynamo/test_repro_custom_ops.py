import io
import warnings
from unittest.mock import patch

import torch
from torch._dynamo.repro.after_aot import _custom_op_diagnostics, save_graph_repro
from torch.testing._internal.common_utils import run_tests, TestCase


class TestReproCustomOps(TestCase):
    def test_builtin_only(self):
        gm = torch.fx.symbolic_trace(lambda x: torch.ops.aten.sin.default(x))
        self.assertEqual(_custom_op_diagnostics(gm), "")

    def test_nested_custom_ops(self):
        with torch.library._scoped_library("repro_test", "DEF") as lib:
            lib.define("scale.special(Tensor x) -> Tensor")
            lib.define("unused(Tensor x) -> Tensor")
            op = torch.ops.repro_test.scale.special
            inner = torch.fx.symbolic_trace(lambda x: op(op(x)))
            graph = torch.fx.Graph()
            graph.output(graph.call_module("inner", (graph.placeholder("x"),)))
            gm = torch.fx.GraphModule({"inner": inner}, graph)
            code = _custom_op_diagnostics(gm)
            self.assertEqual(code.count("repro_test::scale.special"), 1)
            self.assertNotIn("unused", code)
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                exec(code, {"torch": torch})

        with self.assertWarnsRegex(
            UserWarning, "Missing custom operator repro_test::scale"
        ):
            exec(code, {"torch": torch})

    def test_generated_repro(self):
        with torch.library._scoped_library("repro_example", "DEF") as lib:
            lib.define("clone(Tensor x) -> Tensor")
            gm = torch.fx.symbolic_trace(
                lambda x: torch.ops.repro_example.clone.default(x)
            )
            buf = io.StringIO()
            with patch.object(torch.ops, "loaded_libraries", {"/private/unrelated.so"}):
                save_graph_repro(buf, gm, [torch.ones(2)], "inductor")
            source = buf.getvalue()
            compile(source, "<repro>", "exec")
            self.assertIn("repro_example::clone", source)
            self.assertNotIn("/private/unrelated.so", source)


if __name__ == "__main__":
    run_tests()
