# Owner(s): ["module: dynamo"]

import collections
import warnings

import torch
import torch._dynamo.test_case
import torch.fx.traceback as fx_traceback
import torch.utils.checkpoint
from torch._dynamo.test_case import run_tests
from torch._dynamo.testing import AotEagerAndRecordGraphs, EagerAndRecordGraphs
from torch._higher_order_ops.map import map as hop_map
from torch._higher_order_ops.switch import switch
from torch.nn.attention.flex_attention import (
    _dense_to_ordered,
    create_block_mask,
    flex_attention,
)
from torch.testing._internal.common_device_type import (
    instantiate_device_type_tests,
    IS_FLEX_ATTENTION_CUDA_PLATFORM_SUPPORTED,
    IS_FLEX_ATTENTION_XPU_PLATFORM_SUPPORTED,
    skipCUDAIf,
    skipXPUIf,
)
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
)


def checkpoint_wrapper(fn):
    def inner(*args):
        return torch.utils.checkpoint.checkpoint(fn, *args, use_reentrant=True)

    return inner


def bw_subgraph_tags(test, fn, *args):
    backend = AotEagerAndRecordGraphs()
    torch.compile(fn, backend=backend, fullgraph=True)(*args).sum().backward()
    test.assertEqual(len(backend.bw_graphs), 1)
    return {
        name: {
            node.name: node.meta.get("custom")
            for node in mod.graph.nodes
            if node.op == "call_function"
        }
        for name, mod in backend.bw_graphs[0].named_children()
        if isinstance(mod, torch.fx.GraphModule)
    }


def partially_annotated(x):
    with fx_traceback.annotate({"stage": 0}):
        y = x.sin()
    return y * 2


def two_annotations(x):
    with fx_traceback.annotate({"stage": 0}):
        y = x.sin()
    with fx_traceback.annotate({"stage": 1}):
        return y.cos()


def cond_fn_of(true_fn):
    def fn(pred, x):
        return torch.cond(pred, true_fn, lambda x: x.cos(), (x,))

    return fn


def while_loop_fn_of(body):
    def body_fn(i, x):
        return i + 1, body(x)

    def cond_fn(i, x):
        return i < 3

    def fn(x):
        return torch.while_loop(cond_fn, body_fn, (torch.tensor(0), x))[1]

    return fn


def map_fn_of(body):
    def fn(x):
        return hop_map(lambda a: body(a), x)

    return fn


def check_cond_partial_annotations(test, device):
    x = torch.randn(4, device=device, requires_grad=True)
    pred = torch.tensor(True, device=device)
    tags = bw_subgraph_tags(test, cond_fn_of(partially_annotated), pred, x)
    test.assertEqual(
        tags,
        {
            "true_graph_1": {
                "mul_1": None,
                "cos": {"stage": 0},
                "mul_2": {"stage": 0},
            },
            "false_graph_1": {"sin": None, "neg": None, "mul": None},
        },
    )


@instantiate_parametrized_tests
class AnnotateTests(torch._dynamo.test_case.TestCase):
    def test_empty_hooks_preserve_input_annotation(self):
        # Reusing empty-hook trackers must leave input annotation in the child's scope.
        class Parent(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.child = torch.nn.Linear(2, 2)

            def forward(self, x):
                return self.child(x)

        module = Parent()
        for name, child in module.named_modules():
            child.forward = fx_traceback.annotate_fn({"module_path": name})(
                child.forward
            )

        backend = EagerAndRecordGraphs()
        compiled = torch.compile(module, backend=backend, fullgraph=True)
        x = torch.randn(1, 2)
        self.assertEqual(compiled(x), module(x))
        nodes = [
            node
            for node in backend.graphs[0].graph.nodes
            if node.op in ("placeholder", "call_function")
        ]
        self.assertEqual(len(nodes), 4)
        for node in nodes:
            self.assertEqual(node.meta.get("custom"), {"module_path": "child"})

    def test_annotations(self):
        class Mod(torch.nn.Module):
            def forward(self, x):
                with fx_traceback.annotate({"pp_stage": 0}):
                    with fx_traceback.annotate({"fdsp_bucket": 0}):
                        sin = torch.sin(x)
                    sub = sin - 2
                    with fx_traceback.annotate({"cuda_stream": 2, "fsdp_bucket": 1}):
                        mul = sub * 2
                div = mul / 3
                return div

        m = Mod()
        backend = AotEagerAndRecordGraphs()
        opt_m = torch.compile(m, backend=backend, fullgraph=True)
        x = torch.randn(10, requires_grad=True)
        opt_m(x).sum().backward()

        self.assertEqual(len(backend.fw_graphs), 1)
        self.assertEqual(len(backend.bw_graphs), 1)

        dynamo_metadata = fx_traceback._get_custom_metadata(backend.graphs[0])
        fw_metadata = fx_traceback._get_custom_metadata(backend.fw_graphs[0])
        bw_metadata = fx_traceback._get_custom_metadata(backend.bw_graphs[0])
        self.assertExpectedInline(
            str(dynamo_metadata),
            """\
('placeholder', 'l_x_', {'pp_stage': 0, 'fdsp_bucket': 0})
('call_function', 'sin', {'pp_stage': 0, 'fdsp_bucket': 0})
('call_function', 'sub', {'pp_stage': 0})
('call_function', 'mul', {'pp_stage': 0, 'cuda_stream': 2, 'fsdp_bucket': 1})""",
        )
        self.assertExpectedInline(
            str(fw_metadata),
            """\
('call_function', 'sin', {'pp_stage': 0, 'fdsp_bucket': 0})
('call_function', 'sub', {'pp_stage': 0})
('call_function', 'mul', {'pp_stage': 0, 'cuda_stream': 2, 'fsdp_bucket': 1})""",
        )
        self.assertExpectedInline(
            str(bw_metadata),
            """\
('call_function', 'mul_1', {'pp_stage': 0, 'cuda_stream': 2, 'fsdp_bucket': 1})
('call_function', 'cos', {'pp_stage': 0, 'fdsp_bucket': 0})
('call_function', 'mul_2', {'pp_stage': 0, 'fdsp_bucket': 0})""",
        )

    def test_flex_attention_block_mask_fallback_to_eager(self):
        backend = AotEagerAndRecordGraphs()
        opt_fn = torch.compile(
            lambda x: _dense_to_ordered(x)[1], backend=backend, fullgraph=True
        )
        opt_fn(torch.randint(0, 2, (2, 3), dtype=torch.bool))

        annotated_sorts = [
            node
            for node in backend.graphs[0].graph.nodes
            if node.op == "call_function" and node.target == torch.argsort
        ]
        self.assertEqual(len(annotated_sorts), 1)
        self.assertTrue(annotated_sorts[0].meta["custom"]["fallback_to_eager"])

    def test_activation_checkpointing(self):
        @checkpoint_wrapper
        def gn(x):
            return torch.sin(x)

        def fn(x):
            with fx_traceback.annotate({"ac_sin": 0}):
                ac = gn(x)
            return torch.sigmoid(ac)

        backend = AotEagerAndRecordGraphs()
        opt_fn = torch.compile(fn, backend=backend, fullgraph=True)
        x = torch.randn(10, requires_grad=True)
        opt_fn(x).sum().backward()

        self.assertEqual(len(backend.fw_graphs), 1)
        self.assertEqual(len(backend.bw_graphs), 1)

        dynamo_metadata = fx_traceback._get_custom_metadata(backend.graphs[0])
        fw_metadata = fx_traceback._get_custom_metadata(backend.fw_graphs[0])
        bw_metadata = fx_traceback._get_custom_metadata(backend.bw_graphs[0])
        self.assertExpectedInline(
            str(dynamo_metadata),
            """\
('placeholder', 'l_x_', {'ac_sin': 0})
('get_attr', 'wrap_body_0', {'ac_sin': 0})
[('placeholder', 'l_x_', {'ac_sin': 0}), ('call_function', 'sin', {'ac_sin': 0}), ('output', 'output', {'ac_sin': 0})]
('call_function', 'tag_activation_checkpoint', {'ac_sin': 0})
('call_function', 'getitem', {'ac_sin': 0})""",
        )
        self.assertExpectedInline(
            str(fw_metadata),
            """('call_function', 'sin', {'ac_sin': 0})""",
        )
        self.assertExpectedInline(
            str(bw_metadata),
            """\
('call_function', 'cos', {'ac_sin': 0})
('call_function', 'mul', {'ac_sin': 0})""",
        )

    def test_activation_checkpointing_annotation_inside(self):
        @checkpoint_wrapper
        def gn(x):
            x = x + 1
            with fx_traceback.annotate({"stage": 0}):
                p = torch.sin(x)
            return p + 1

        def fn(x):
            ac = gn(x)
            return torch.sigmoid(ac)

        backend = AotEagerAndRecordGraphs()
        opt_fn = torch.compile(fn, backend=backend, fullgraph=True)
        x = torch.randn(10, requires_grad=True)
        opt_fn(x).sum().backward()

        self.assertEqual(len(backend.fw_graphs), 1)
        self.assertEqual(len(backend.bw_graphs), 1)

        dynamo_metadata = fx_traceback._get_custom_metadata(backend.graphs[0])
        fw_metadata = fx_traceback._get_custom_metadata(backend.fw_graphs[0])
        bw_metadata = fx_traceback._get_custom_metadata(backend.bw_graphs[0])
        self.assertExpectedInline(
            str(dynamo_metadata),
            """[('call_function', 'p', {'stage': 0})]""",
        )
        self.assertExpectedInline(
            str(fw_metadata),
            """('call_function', 'sin', {'stage': 0})""",
        )
        self.assertExpectedInline(
            str(bw_metadata),
            """\
('call_function', 'cos', {'stage': 0})
('call_function', 'mul', {'stage': 0})""",
        )

    def test_as_decorator(self):
        class Mod(torch.nn.Module):
            @fx_traceback.annotate({"fdsp_bucket": 0})
            def sin(self, x):
                return torch.sin(x)

            def forward(self, x):
                with fx_traceback.annotate({"pp_stage": 0}):
                    sin = self.sin(x)
                    sub = sin - 2
                    mul = sub * 2
                div = mul / 3
                return div

        m = Mod()
        backend = AotEagerAndRecordGraphs()
        opt_m = torch.compile(m, backend=backend, fullgraph=True)
        x = torch.randn(10, requires_grad=True)
        m(x)
        opt_m(x).sum().backward()

        self.assertEqual(len(backend.fw_graphs), 1)
        self.assertEqual(len(backend.bw_graphs), 1)

        dynamo_metadata = fx_traceback._get_custom_metadata(backend.graphs[0])
        fw_metadata = fx_traceback._get_custom_metadata(backend.fw_graphs[0])
        bw_metadata = fx_traceback._get_custom_metadata(backend.bw_graphs[0])
        self.assertExpectedInline(
            str(dynamo_metadata),
            """\
('placeholder', 'l_x_', {'pp_stage': 0, 'fdsp_bucket': 0})
('call_function', 'sin', {'pp_stage': 0, 'fdsp_bucket': 0})
('call_function', 'sub', {'pp_stage': 0})
('call_function', 'mul', {'pp_stage': 0})""",
        )
        self.assertExpectedInline(
            str(fw_metadata),
            """\
('call_function', 'sin', {'pp_stage': 0, 'fdsp_bucket': 0})
('call_function', 'sub', {'pp_stage': 0})
('call_function', 'mul', {'pp_stage': 0})""",
        )
        self.assertExpectedInline(
            str(bw_metadata),
            """\
('call_function', 'mul_1', {'pp_stage': 0})
('call_function', 'cos', {'pp_stage': 0, 'fdsp_bucket': 0})
('call_function', 'mul_2', {'pp_stage': 0, 'fdsp_bucket': 0})""",
        )

    def test_graph_break(self):
        def fn(x):
            with torch.fx.traceback.annotate({"pp_stage": 0}):
                x = torch.sin(x)
                torch._dynamo.graph_break()
                x = torch.cos(x)
            return x

        opt_fn = torch.compile(fn, backend="eager")
        x = torch.randn(10, requires_grad=True)
        self.assertEqual(fn(x), opt_fn(x))

    def _custom_meta_by_target(self, graphs, targets):
        return [
            node.meta.get("custom")
            for graph in graphs
            for node in graph.graph.nodes
            if node.op == "call_function" and node.target in targets
        ]

    def test_graph_break_preserves_annotation(self):
        def fn(x):
            with fx_traceback.annotate({"pp_stage": 0}):
                x = torch.sin(x)
                torch._dynamo.graph_break()
                x = torch.cos(x)
            return torch.tan(x)

        backend = EagerAndRecordGraphs()
        opt_fn = torch.compile(fn, backend=backend)
        x = torch.randn(10)
        self.assertEqual(fn(x), opt_fn(x))
        self.assertEqual(len(backend.graphs), 2)
        self.assertEqual(
            self._custom_meta_by_target(backend.graphs, (torch.sin, torch.cos)),
            [{"pp_stage": 0}, {"pp_stage": 0}],
        )
        self.assertEqual(
            self._custom_meta_by_target(backend.graphs, (torch.tan,)), [None]
        )

    def test_annotation_applies_to_frame_after_graph_break(self):
        class Child(torch.nn.Module):
            def forward(self, x):
                x = torch.sin(x)
                torch._dynamo.graph_break()
                return torch.cos(x)

        class Parent(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.child = Child()

            @fx_traceback.annotate_fn({"stage": "parent"})
            def forward(self, x):
                return self.child(torch.relu(x))

        backend = EagerAndRecordGraphs()
        mod = Parent()
        opt_mod = torch.compile(mod, backend=backend)
        x = torch.randn(10)
        self.assertEqual(mod(x), opt_mod(x))
        self.assertEqual(
            self._custom_meta_by_target(
                backend.graphs, (torch.relu, torch.sin, torch.cos)
            ),
            [{"stage": "parent"}] * 3,
        )

    def test_frame_after_graph_break_guards_on_annotation(self):
        class Child(torch.nn.Module):
            def forward(self, x):
                torch._dynamo.graph_break()
                return torch.sin(x)

        def make_parent(tag):
            class Parent(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.child = Child()

                @fx_traceback.annotate_fn({"tag": tag})
                def forward(self, x):
                    return self.child(x)

            return Parent()

        backend = EagerAndRecordGraphs()
        x = torch.randn(10)
        for tag in ("a", "b", "a"):
            torch.compile(make_parent(tag), backend=backend)(x)
        # The resumed Child frame is compiled once per distinct annotation and
        # reused when the same annotation is active again.
        self.assertEqual(
            self._custom_meta_by_target(backend.graphs, (torch.sin,)),
            [{"tag": "a"}, {"tag": "b"}],
        )

    def test_eager_annotation_applies_to_compiled_frame(self):
        def fn(x):
            return torch.sin(x)

        backend = EagerAndRecordGraphs()
        opt_fn = torch.compile(fn, backend=backend)
        x = torch.randn(10)
        opt_fn(x)
        with fx_traceback.annotate({"tag": "eager"}):
            opt_fn(x)
        opt_fn(x)
        self.assertEqual(
            self._custom_meta_by_target(backend.graphs, (torch.sin,)),
            [None, {"tag": "eager"}],
        )

    def test_nested_annotation_in_frame_entered_under_annotation(self):
        def fn(x):
            with fx_traceback.annotate({"tag": "inner"}):
                return torch.sin(x)

        backend = EagerAndRecordGraphs()
        opt_fn = torch.compile(fn, backend=backend)
        x = torch.randn(10)
        with fx_traceback.annotate({"tag": "outer"}):
            opt_fn(x)
            self.assertEqual(fx_traceback._get_current_annotation(), {"tag": "outer"})
            opt_fn(x)
        self.assertEqual(
            self._custom_meta_by_target(backend.graphs, (torch.sin,)),
            [{"tag": "inner"}],
        )

    def test_empty_annotation_preserves_existing_custom(self):
        with fx_traceback.annotate({}):
            self.assertNotIn("custom", fx_traceback.get_current_meta())

        def fn(x):
            with fx_traceback.annotate({}):
                x = torch.sin(x)
            with fx_traceback.annotate({"tag": "outer"}), fx_traceback.annotate({}):
                return torch.cos(x)

        backend = EagerAndRecordGraphs()
        torch.compile(fn, backend=backend, fullgraph=True)(torch.randn(4))
        (gm,) = backend.graphs
        (sin,) = gm.graph.find_nodes(op="call_function", target=torch.sin)
        (cos,) = gm.graph.find_nodes(op="call_function", target=torch.cos)
        self.assertNotIn("custom", sin.meta)
        self.assertEqual(cos.meta["custom"]["tag"], "outer")

    def test_clearing_mempool_omits_empty_custom(self):
        pool = {"mempool": 1, "mempool_device": 0}
        with fx_traceback.annotate(pool):
            with fx_traceback._annotate_mempool(None):
                self.assertNotIn("custom", fx_traceback.get_current_meta())
            self.assertEqual(fx_traceback.get_current_meta()["custom"], pool)
            with fx_traceback.annotate({"tag": "keep"}):
                with fx_traceback._annotate_mempool(None):
                    self.assertEqual(
                        fx_traceback.get_current_meta()["custom"], {"tag": "keep"}
                    )

    def test_empty_annotation_reuses_unannotated_frame(self):
        def fn(x):
            return torch.sin(x)

        cnt = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnt)
        x = torch.randn(10)
        opt_fn(x)
        with fx_traceback.annotate({}):
            opt_fn(x)
        self.assertEqual(cnt.frame_count, 1)

    def test_frame_guards_on_annotation_after_current_meta_rebind(self):
        def fn(x):
            return torch.sin(x)

        cnt = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnt)
        x = torch.randn(10)
        with fx_traceback.annotate({"tag": "a"}):
            opt_fn(x)

        # Exiting preserve_node_meta rebinds current_meta to a new dict.
        old_meta = fx_traceback.current_meta
        with fx_traceback.preserve_node_meta():
            pass
        self.assertIsNot(fx_traceback.current_meta, old_meta)

        with fx_traceback.annotate({"tag": "b"}):
            opt_fn(x)  # recompiles
        with fx_traceback.annotate({"tag": "a"}):
            opt_fn(x)  # reuses the first graph, so the guard read the new dict
        self.assertEqual(cnt.frame_count, 2)

    def test_frame_guards_on_tensor_valued_annotation(self):
        def fn(x):
            return torch.sin(x)

        backend = EagerAndRecordGraphs()
        opt_fn = torch.compile(fn, backend=backend)
        x = torch.randn(10)
        first, second = torch.zeros(2), torch.ones(2)
        for value in (first, second, first):
            with fx_traceback.annotate({"tag": value}):
                opt_fn(x)
        self.assertEqual(
            self._custom_meta_by_target(backend.graphs, (torch.sin,)),
            [{"tag": first}, {"tag": second}],
        )

    def test_annotate_specializes_dynamic_float(self):
        class Layer(torch.nn.Module):
            def __init__(self, knob):
                super().__init__()
                self.knob = knob

            def forward(self, x):
                with fx_traceback.annotate({"knob": self.knob}):
                    return torch.sin(x)

        backend = EagerAndRecordGraphs()
        x = torch.randn(3)
        for knob in (0.5, 0.25, 0.75):
            layer = Layer(knob)
            self.assertEqual(layer(x), torch.compile(layer, backend=backend)(x))

        self.assertEqual(
            self._custom_meta_by_target(backend.graphs, (torch.sin,)),
            [{"knob": 0.5}, {"knob": 0.25}, {"knob": 0.75}],
        )

    @parametrize("annotation_type", [dict, collections.defaultdict])
    def test_annotate_guards_on_dictionary_keys(self, annotation_type):
        executed_graphs = []

        def fn(x, annotation):
            with fx_traceback.annotate(annotation):
                return torch.sin(x), annotation

        def backend(gm, _):
            def run(*args):
                executed_graphs.append(gm)
                return gm.forward(*args)

            return run

        opt_fn = torch.compile(fn, backend=backend, fullgraph=True)
        x = torch.randn(3)
        annotations = ({"stage": 0}, {}, {"stage": 0}, {}, {"stage": 0})
        fresh = {bytearray(b"stage").decode(): 0, "phase": 1}
        for values in (*annotations, {"stage": 0, "phase": 1}, "stage", "phase", fresh):
            if isinstance(values, dict):
                if annotation_type is collections.defaultdict:
                    annotation = annotation_type(int, values)
                else:
                    annotation = annotation_type(values)
            else:
                annotation[values] = annotation.pop(values)
            out, alias = opt_fn(x, annotation)
            self.assertEqual(out, x.sin())
            self.assertIs(alias, annotation)
            meta = self._custom_meta_by_target(executed_graphs[-1:], (torch.sin,))
            self.assertEqual(list((meta[0] or {}).items()), list(annotation.items()))
            self.assertIsNone(fx_traceback._get_current_annotation())

        self.assertIsNot(executed_graphs[0], executed_graphs[1])
        self.assertIs(executed_graphs[0], executed_graphs[2])
        self.assertIs(executed_graphs[1], executed_graphs[3])
        self.assertIs(executed_graphs[0], executed_graphs[4])
        self.assertIsNot(executed_graphs[5], executed_graphs[6])
        self.assertIs(executed_graphs[5], executed_graphs[7])
        self.assertIs(executed_graphs[5], executed_graphs[8])

    def test_annotate_guards_on_empty_dictionary_identity(self):
        def fn(x, annotation):
            with fx_traceback.annotate(annotation):
                return x.sin(), id(annotation)

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.randn(3)
        annotations = ({}, {})
        for annotation in annotations:
            result, identity = opt_fn(x, annotation)
            self.assertEqual(result, x.sin())
            self.assertEqual(identity, id(annotation))

    def test_annotate_dynamic_int_is_unsupported(self):
        def fn(x):
            with fx_traceback.annotate({"seq_len": x.shape[0]}):
                return x.sin()

        x = torch.randn(4)
        torch._dynamo.mark_dynamic(x, 0)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported,
            "dynamic value in torch.fx.traceback.annotate",
        ):
            opt_fn(x)

    def test_annotate_dict_subclass_is_unsupported(self):
        class AnnotationDict(dict):
            def __getitem__(self, key):
                return super().__getitem__(key) + 1.0

        def fn(x, annotation):
            with fx_traceback.annotate(annotation):
                return x.sin()

        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported,
            "dict subclass in torch.fx.traceback.annotate",
        ):
            opt_fn(torch.randn(3), AnnotationDict(knob=0.5))

    def test_annotation_context_across_graph_break(self):
        def fn(x):
            unused = fx_traceback.annotate({"stage": 0})
            later = fx_traceback.annotate({"stage": 1})
            x = torch.sin(x)
            torch._dynamo.graph_break()
            with later:
                x = torch.cos(x)
            return x, unused

        backend = EagerAndRecordGraphs()
        opt_fn = torch.compile(fn, backend=backend)
        x = torch.randn(3)
        contexts = []
        for _ in range(2):
            out, ctx = opt_fn(x)
            self.assertEqual(out, x.sin().cos())
            contexts.append(ctx)

        self.assertIsNot(contexts[0], contexts[1])
        for ctx in contexts:
            with ctx:
                self.assertEqual(fx_traceback.current_meta["custom"], {"stage": 0})
        self.assertEqual(
            self._custom_meta_by_target(backend.graphs, (torch.cos,)), [{"stage": 1}]
        )

    def test_annotation_on_runtime_asserts(self):
        class M(torch.nn.Module):
            def forward(self, x, y):
                with torch.fx.traceback.annotate({"moo": 0}):
                    x = torch.cat([x, x])
                    b = y.item()
                    torch._check(b >= x.shape[0])
                    return x * b

        backend = AotEagerAndRecordGraphs()

        inputs = (torch.randn(3), torch.tensor(6))
        model = M()
        torch._dynamo.mark_dynamic(inputs[0], 0)
        torch.compile(model, fullgraph=True, backend=backend)(*inputs)
        dynamo_metadata = fx_traceback._get_custom_metadata(backend.graphs[0])
        self.assertExpectedInline(
            str(dynamo_metadata),
            """\
('placeholder', 'l_x_', {'moo': 0})
('placeholder', 's77', {'moo': 0})
('placeholder', 'l_y_', {'moo': 0})
('call_function', 'cat', {'moo': 0})
('call_method', 'item', {'moo': 0})
('call_function', 'mul', {'moo': 0})
('call_function', 'ge', {'moo': 0})
('call_function', '_assert_scalar_default', {'moo': 0})
('call_function', 'mul_1', {'moo': 0})""",
        )

    def test_cond_backward_subgraph_annotations(self):
        x = torch.randn(4, requires_grad=True)
        pred = torch.tensor(True)

        def tagged(x):
            with fx_traceback.annotate({"branch": "true"}):
                return x.sin()

        tags = bw_subgraph_tags(self, cond_fn_of(tagged), pred, x)
        self.assertEqual(
            tags,
            {
                "true_graph_1": {"cos": {"branch": "true"}, "mul": {"branch": "true"}},
                "false_graph_1": {"sin": None, "neg": None, "mul": None},
            },
        )

    def test_cond_backward_subgraph_partial_annotations(self):
        check_cond_partial_annotations(self, "cpu")

    def test_cond_backward_subgraph_two_annotations(self):
        x = torch.randn(4, requires_grad=True)
        tags = bw_subgraph_tags(
            self, cond_fn_of(two_annotations), torch.tensor(True), x
        )
        self.assertEqual(
            tags,
            {
                "true_graph_1": {
                    "sin": {"stage": 0},
                    "sin_1": {"stage": 1},
                    "neg": {"stage": 1},
                    "mul": {"stage": 1},
                    "cos_1": {"stage": 0},
                    "mul_1": {"stage": 0},
                },
                "false_graph_1": {"sin": None, "neg": None, "mul": None},
            },
        )

    def test_switch_backward_subgraph_annotations(self):
        def fn(index, x):
            return switch(index, [two_annotations, lambda x: x.cos()], (x,))

        x = torch.randn(4, requires_grad=True)
        tags = bw_subgraph_tags(self, fn, torch.tensor(0), x)
        self.assertEqual(
            tags,
            {
                "branch0_graph_1": {
                    "sin": {"stage": 0},
                    "sin_1": {"stage": 1},
                    "neg": {"stage": 1},
                    "mul": {"stage": 1},
                    "cos_1": {"stage": 0},
                    "mul_1": {"stage": 0},
                },
                "branch1_graph_1": {"sin": None, "neg": None, "mul": None},
            },
        )

    def test_while_loop_forward_subgraph_annotations(self):
        def fn(x):
            def cond_fn(i, x):
                with fx_traceback.annotate({"stage": 0}):
                    return i < 2

            def body_fn(i, x):
                with fx_traceback.annotate({"stage": 1}):
                    return i + 1, x.sin()

            return torch.while_loop(cond_fn, body_fn, (torch.tensor(0), x))[1]

        backend = AotEagerAndRecordGraphs()
        x = torch.ones(3, requires_grad=True)
        torch.compile(fn, backend=backend, fullgraph=True)(x).sum().backward()
        self.assertEqual(len(backend.fw_graphs), 1)
        fw = backend.fw_graphs[0]
        (loop,) = fw.graph.find_nodes(
            op="call_function", target=torch.ops.higher_order.while_loop_stack_output
        )
        for subgraph, target, stage in (
            (loop.args[0], torch.ops.aten.lt.Scalar, 0),
            (loop.args[1], torch.ops.aten.sin.default, 1),
        ):
            if not isinstance(subgraph, torch.fx.Node) or not isinstance(
                subgraph.target, str
            ):
                raise AssertionError("expected a reference to a forward subgraph")
            gm = fw.get_submodule(subgraph.target)
            if not isinstance(gm, torch.fx.GraphModule):
                raise AssertionError("expected a forward GraphModule")
            (node,) = gm.graph.find_nodes(op="call_function", target=target)
            self.assertEqual(node.meta.get("custom"), {"stage": stage})

    def test_while_loop_backward_subgraph_partial_annotations(self):
        x = torch.randn(3, 4, requires_grad=True)
        tags = bw_subgraph_tags(self, while_loop_fn_of(partially_annotated), x)
        self.assertEqual(
            tags,
            {
                "while_loop_cond_graph_1": {
                    "sym_size_int_1": None,
                    "lt": None,
                    "bitwise_and": None,
                },
                "while_loop_body_graph_1": {
                    "sym_size_int_1": None,
                    "rsub": None,
                    "sub": None,
                    "_local_scalar_dense": None,
                    "select_1": None,
                    "mul_1": None,
                    "cos": {"stage": 0},
                    "mul_2": {"stage": 0},
                    "add_1": None,
                },
            },
        )

    def test_while_loop_backward_subgraph_two_annotations(self):
        x = torch.randn(3, 4, requires_grad=True)
        tags = bw_subgraph_tags(self, while_loop_fn_of(two_annotations), x)
        self.assertEqual(
            tags,
            {
                "while_loop_cond_graph_1": {
                    "sym_size_int_1": None,
                    "lt": None,
                    "bitwise_and": None,
                },
                "while_loop_body_graph_1": {
                    "sym_size_int_1": None,
                    "rsub": None,
                    "sub": None,
                    "_local_scalar_dense": None,
                    "select_1": None,
                    "sin": {"stage": 0},
                    "sin_1": {"stage": 1},
                    "neg": {"stage": 1},
                    "mul": {"stage": 1},
                    "cos_1": {"stage": 0},
                    "mul_1": {"stage": 0},
                    "add_1": None,
                },
            },
        )

    def test_map_backward_subgraph_partial_annotations(self):
        x = torch.randn(3, 4, requires_grad=True)
        tags = bw_subgraph_tags(self, map_fn_of(partially_annotated), x)
        self.assertEqual(
            tags,
            {
                "body_graph_1": {
                    "mul_1": None,
                    "cos": {"stage": 0},
                    "mul_2": {"stage": 0},
                }
            },
        )

    def test_map_backward_subgraph_two_annotations(self):
        x = torch.randn(3, 4, requires_grad=True)
        tags = bw_subgraph_tags(self, map_fn_of(two_annotations), x)
        self.assertEqual(
            tags,
            {
                "body_graph_1": {
                    "sin": {"stage": 0},
                    "sin_1": {"stage": 1},
                    "neg": {"stage": 1},
                    "mul": {"stage": 1},
                    "cos_1": {"stage": 0},
                    "mul_1": {"stage": 0},
                }
            },
        )


class AnnotateTestsDevice(torch._dynamo.test_case.TestCase):
    @skipCUDAIf(
        not IS_FLEX_ATTENTION_CUDA_PLATFORM_SUPPORTED,
        "requires CUDA SM>=8.0 and Triton",
    )
    @skipXPUIf(not IS_FLEX_ATTENTION_XPU_PLATFORM_SUPPORTED, "requires XPU and Triton")
    def test_ac_flex_attention(self, device):
        def _squared(score, b, h, m, n):
            return score * score

        def mask_mod(b, h, q, k):
            return q >= 0

        a = 12
        b = 64
        block_mask = create_block_mask(
            mask_mod, None, None, a * b, a * b, device=device
        )

        def gn(x: torch.Tensor):
            with fx_traceback.annotate({"compile_inductor": 0}):
                return flex_attention(
                    x, x, x, block_mask=block_mask, score_mod=_squared
                )

        def fn(x):
            x = torch.sin(x)
            x = gn(x)
            return torch.cos(x)

        x = torch.randn(
            1,
            1,
            a * b,
            b,
            dtype=torch.bfloat16,
            device=device,
            requires_grad=True,
        )

        backend = AotEagerAndRecordGraphs()
        opt_fn = torch.compile(fn, backend=backend, fullgraph=True)
        opt_fn(x).sum().backward()

        self.assertEqual(len(backend.fw_graphs), 1)
        self.assertEqual(len(backend.bw_graphs), 1)

        dynamo_metadata = fx_traceback._get_custom_metadata(backend.graphs[0])
        fw_metadata = fx_traceback._get_custom_metadata(backend.fw_graphs[0])
        bw_metadata = fx_traceback._get_custom_metadata(backend.bw_graphs[0])
        self.assertExpectedInline(
            str(dynamo_metadata),
            """\
('placeholder', 'l_gn_closure_1_cell_contents_full_kv_indices', {'compile_inductor': 0})
('placeholder', 'l_gn_closure_1_cell_contents_full_kv_num_blocks', {'compile_inductor': 0})
('placeholder', 'l_gn_closure_1_cell_contents_full_q_indices', {'compile_inductor': 0})
('placeholder', 'l_gn_closure_1_cell_contents_full_q_num_blocks', {'compile_inductor': 0})
('placeholder', 'l_gn_closure_1_cell_contents_kv_indices', {'compile_inductor': 0})
('placeholder', 'l_gn_closure_1_cell_contents_kv_num_blocks', {'compile_inductor': 0})
('placeholder', 'l_gn_closure_1_cell_contents_q_indices', {'compile_inductor': 0})
('placeholder', 'l_gn_closure_1_cell_contents_q_num_blocks', {'compile_inductor': 0})
('get_attr', 'mask_fn_0', {'compile_inductor': 0})
[('placeholder', 'child', {'compile_inductor': 0}), ('placeholder', 'child_1', {'compile_inductor': 0}), ('placeholder', 'child_2', {'compile_inductor': 0}), ('placeholder', 'child_3', {'compile_inductor': 0}), ('call_function', 'ge', {'compile_inductor': 0}), ('output', 'output', {'compile_inductor': 0})]
('get_attr', 'score_mod_0', {'compile_inductor': 0})
[('placeholder', 'child', {'compile_inductor': 0}), ('placeholder', 'child_1', {'compile_inductor': 0}), ('placeholder', 'child_2', {'compile_inductor': 0}), ('placeholder', 'child_3', {'compile_inductor': 0}), ('placeholder', 'child_4', {'compile_inductor': 0}), ('call_function', 'mul', {'compile_inductor': 0}), ('output', 'output', {'compile_inductor': 0})]
('call_function', 'flex_attention', {'compile_inductor': 0})
('call_function', 'getitem', {'compile_inductor': 0})""",
        )
        self.assertExpectedInline(
            str(fw_metadata),
            """\
('get_attr', 'sdpa_score0', {'compile_inductor': 0})
[('placeholder', 'arg0_1', {'compile_inductor': 0}), ('placeholder', 'arg1_1', {'compile_inductor': 0}), ('placeholder', 'arg2_1', {'compile_inductor': 0}), ('placeholder', 'arg3_1', {'compile_inductor': 0}), ('placeholder', 'arg4_1', {'compile_inductor': 0}), ('call_function', 'mul', {'compile_inductor': 0}), ('output', 'output', {'compile_inductor': 0})]
('get_attr', 'sdpa_mask0', {'compile_inductor': 0})
[('placeholder', 'arg0_1', {'compile_inductor': 0}), ('placeholder', 'arg1_1', {'compile_inductor': 0}), ('placeholder', 'arg2_1', {'compile_inductor': 0}), ('placeholder', 'arg3_1', {'compile_inductor': 0}), ('call_function', 'ge', {'compile_inductor': 0}), ('output', 'output', {'compile_inductor': 0})]
('call_function', 'flex_attention', {'compile_inductor': 0})
('call_function', 'getitem', {'compile_inductor': 0})
('call_function', 'getitem_1', {'compile_inductor': 0})
('call_function', 'detach_1', {'compile_inductor': 0})
('call_function', 'detach_3', {'compile_inductor': 0})""",
        )
        self.assertExpectedInline(
            str(bw_metadata),
            """\
('placeholder', 'getitem', {'compile_inductor': 0})
('placeholder', 'detach_3', {'compile_inductor': 0})
('call_function', 'detach', {'compile_inductor': 0})
('call_function', 'detach_2', {'compile_inductor': 0})
('get_attr', 'fw_graph0', {'compile_inductor': 0})
[('placeholder', 'arg0_1', {'compile_inductor': 0}), ('placeholder', 'arg1_1', {'compile_inductor': 0}), ('placeholder', 'arg2_1', {'compile_inductor': 0}), ('placeholder', 'arg3_1', {'compile_inductor': 0}), ('placeholder', 'arg4_1', {'compile_inductor': 0}), ('call_function', 'mul', {'compile_inductor': 0}), ('output', 'output', {'compile_inductor': 0})]
('get_attr', 'joint_graph0', {'compile_inductor': 0})
[('placeholder', 'arg0_1', {'compile_inductor': 0}), ('placeholder', 'arg1_1', {'compile_inductor': 0}), ('placeholder', 'arg2_1', {'compile_inductor': 0}), ('placeholder', 'arg3_1', {'compile_inductor': 0}), ('placeholder', 'arg4_1', {'compile_inductor': 0}), ('placeholder', 'arg5_1', {'compile_inductor': 0}), ('call_function', 'mul_1', {'compile_inductor': 0}), ('call_function', 'mul_2', {'compile_inductor': 0}), ('call_function', 'add', {'compile_inductor': 0}), ('output', 'output', {'compile_inductor': 0})]
('get_attr', 'mask_graph0', {'compile_inductor': 0})
[('placeholder', 'arg0_1', {'compile_inductor': 0}), ('placeholder', 'arg1_1', {'compile_inductor': 0}), ('placeholder', 'arg2_1', {'compile_inductor': 0}), ('placeholder', 'arg3_1', {'compile_inductor': 0}), ('call_function', 'ge', {'compile_inductor': 0}), ('output', 'output', {'compile_inductor': 0})]
('call_function', 'flex_attention_backward', {'compile_inductor': 0})
('call_function', 'getitem_3', {'compile_inductor': 0})
('call_function', 'getitem_4', {'compile_inductor': 0})
('call_function', 'getitem_5', {'compile_inductor': 0})""",
        )

    @skipCUDAIf(
        not IS_FLEX_ATTENTION_CUDA_PLATFORM_SUPPORTED,
        "requires CUDA SM>=8.0 and Triton",
    )
    @skipXPUIf(not IS_FLEX_ATTENTION_XPU_PLATFORM_SUPPORTED, "requires XPU and Triton")
    def test_flex_attention_backward_tag_does_not_leak(self, device):
        from torch.fx.experimental.proxy_tensor import make_fx
        from torch.fx.traceback import preserve_node_meta

        def causal_mask(batch, head, q_idx, kv_idx):
            del batch, head
            return q_idx >= kv_idx

        q = torch.randn(
            1, 2, 128, 32, device=device, dtype=torch.bfloat16, requires_grad=True
        )
        k = torch.randn(
            1, 2, 128, 32, device=device, dtype=torch.bfloat16, requires_grad=True
        )
        v = torch.randn(
            1, 2, 128, 32, device=device, dtype=torch.bfloat16, requires_grad=True
        )
        block_mask = create_block_mask(causal_mask, 1, 2, 128, 128, device=device)

        def fn(q, k, v, block_mask):
            with fx_traceback.annotate({"ac_region_id": 0}):
                y = flex_attention(q, k, v, block_mask=block_mask)
                torch.autograd.grad(y, (q, k, v), torch.ones_like(y))
                return y.cos()

        warnings.filterwarnings(
            "ignore",
            message="flex_attention called without torch.compile",
        )
        with (
            torch._dynamo.config.patch(error_on_nested_fx_trace=False),
            torch.compiler._non_strict_tracing_context(),
            torch.compiler._patch_autograd_grad(),
            preserve_node_meta(),
        ):
            gm = make_fx(fn, record_stack_traces=True)(q, k, v, block_mask)

        backward_nodes = [
            node for node in gm.graph.nodes if node.meta.get("autograd_backward", False)
        ]
        self.assertTrue(backward_nodes)

        flex_nodes = gm.graph.find_nodes(
            op="call_function", target=torch.ops.higher_order.flex_attention
        )
        self.assertEqual(len(flex_nodes), 1)
        self.assertNotIn("autograd_backward", flex_nodes[0].meta)
        self.assertEqual(flex_nodes[0].meta.get("custom", {}), {"ac_region_id": 0})

    def test_cond_backward_subgraph_partial_annotations(self, device):
        check_cond_partial_annotations(self, device)


instantiate_device_type_tests(
    AnnotateTestsDevice,
    globals(),
    only_for=("cuda", "xpu"),
    allow_xpu=True,
)


if __name__ == "__main__":
    run_tests()
