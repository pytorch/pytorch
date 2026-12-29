# Owner(s): ["module: dynamo"]

import dataclasses
import functools
import pickle
from unittest.mock import patch

import torch
from torch._dynamo.aot_compile import (
    _AOT_COMPILE_FORMAT_VERSION,
    _AOT_COMPILE_MAGIC,
    AOTCompiledFunction,
    AOTCompiledModel,
    AOTCompileUnpickler,
)
from torch._dynamo.graph_utils import _graph_device_types
from torch._dynamo.package import _collapse_device_types, SystemInfo
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
)


try:
    from .utils import AOTCompileTestCase
except ImportError:
    from utils import AOTCompileTestCase


@torch._dynamo.config.patch("enable_aot_compile", True)
@instantiate_parametrized_tests
class TestAOTCompileCompatibility(AOTCompileTestCase):
    hw_classification = HardwareClassification.GENERIC

    @parametrize("entry_point", ["function", "model"])
    @parametrize("format_kind", ["legacy", "newer"])
    def test_rejects_unsupported_aot_compile_format(self, entry_point, format_kind):
        if format_kind == "legacy":
            function_data = pickle.dumps({})
        else:
            function_data = _AOT_COMPILE_MAGIC + bytes(
                [_AOT_COMPILE_FORMAT_VERSION + 1]
            )

        if entry_point == "model":
            data = pickle.dumps([function_data])
            deserialize = functools.partial(
                AOTCompiledModel.deserialize, torch.nn.Module(), data
            )
        else:
            deserialize = functools.partial(
                AOTCompiledFunction.deserialize, function_data
            )

        with patch.object(
            AOTCompileUnpickler,
            "load",
            side_effect=AssertionError("compiled payload was decoded"),
        ) as load:
            with self.assertRaisesRegex(
                RuntimeError, "unsupported serialization format"
            ):
                deserialize()
        load.assert_not_called()

    def test_model_preflights_all_aot_compile_formats(self):
        supported = _AOT_COMPILE_MAGIC + bytes([_AOT_COMPILE_FORMAT_VERSION])
        future = _AOT_COMPILE_MAGIC + bytes([_AOT_COMPILE_FORMAT_VERSION + 1])
        data = pickle.dumps([supported, future])
        with patch.object(
            AOTCompileUnpickler,
            "load",
            side_effect=AssertionError("compiled payload was decoded"),
        ) as load:
            with self.assertRaisesRegex(
                RuntimeError, "unsupported serialization format"
            ):
                AOTCompiledModel.deserialize(torch.nn.Module(), data)
        load.assert_not_called()

    def test_graph_device_types_scans_the_whole_graph(self):
        # example_value is the key a Dynamo capture populates; the graphs below
        # use "val".
        with FakeTensorMode():
            cpu = torch.empty(2)
            cuda = torch.empty(2, device="cuda")
        graph = torch.fx.Graph()
        c = graph.placeholder("c")
        c.meta["example_value"] = cpu
        g = graph.placeholder("g")
        g.meta["example_value"] = cuda
        c_sum = graph.call_function(torch.ops.aten.sum.default, (c,))
        c_sum.meta["example_value"] = cpu
        g_sum = graph.call_function(torch.ops.aten.sum.default, (g,))
        g_sum.meta["example_value"] = cuda
        graph.output((c_sum, g_sum))
        devices = _graph_device_types(graph)
        self.assertEqual(devices, frozenset(("cpu", "cuda")))
        self.assertEqual(_collapse_device_types(devices), "cuda")

    def test_graph_device_types_reads_a_get_attr_submodule_body(self):
        # A cond branch is a submodule the parent graph only references, and the
        # cond node's meta shows what the branch returned (cpu) rather than the
        # cuda it used -- the shape torch.cond emits.
        with FakeTensorMode():
            cpu = torch.empty(2)
        body = torch.fx.Graph()
        body_x = body.placeholder("x")
        on_cuda = body.call_method("cuda", (body_x,))
        body.output((body.call_method("cpu", (on_cuda,)),))
        parent = torch.fx.Graph()
        x = parent.placeholder("x")
        x.meta["val"] = cpu
        branch = parent.get_attr("cond_true_0")
        cond = parent.call_function(
            torch.ops.higher_order.cond, (x, branch, branch, (x,))
        )
        cond.meta["val"] = (cpu,)
        parent.output((cond,))
        root = {"cond_true_0": torch.fx.GraphModule({}, body)}
        devices = _graph_device_types(torch.fx.GraphModule(root, parent).graph)
        self.assertEqual(devices, frozenset(("cpu", "cuda")))
        self.assertEqual(_collapse_device_types(devices), "cuda")

    def test_graph_device_types_scans_a_reused_body_once(self):
        # A reused region installs one body and emits a get_attr per call site
        # (invoke_subgraph does), so a scan per node is exponential in nesting
        # depth. The dotted target is the other half: a get_attr target is a
        # qualified name, not a single attribute.
        leaf = torch.fx.Graph()
        leaf.output((leaf.call_method("cuda", (leaf.placeholder("x"),)),))
        mid = torch.fx.Graph()
        for _ in range(4):
            mid.get_attr("leaf_0")
        mid.output(())
        mid_gm = torch.fx.GraphModule({"leaf_0": torch.fx.GraphModule({}, leaf)}, mid)
        parent = torch.fx.Graph()
        for _ in range(4):
            parent.get_attr("wrap.mid_0")
        parent.output(())
        graph = torch.fx.GraphModule({"wrap.mid_0": mid_gm}, parent).graph
        calls = []
        real = _graph_device_types

        def counting(*args, **kwargs):
            calls.append(args[0])
            return real(*args, **kwargs)

        with patch("torch._dynamo.graph_utils._graph_device_types", counting):
            devices = counting(graph)
        self.assertEqual(devices, frozenset(("cuda",)))
        # 1 + 4 + 4: each body is entered once, the other calls return at once.
        self.assertEqual(len(calls), 9)

    def test_graph_device_types_stops_on_a_body_that_reaches_itself(self):
        # Nothing in FX forbids it, and without a guard the scan never returns.
        graph = torch.fx.Graph()
        graph.output((graph.get_attr("loop"),))
        gm = torch.fx.GraphModule({"loop": torch.nn.Module()}, graph)
        gm.loop = gm
        self.assertEqual(_graph_device_types(gm.graph), frozenset())

    def test_graph_device_types_ignores_placeholders_without_a_device(self):
        # A dynamic-shape capture can lead with a SymInt placeholder -- it does
        # under the default config; the test harness canonicalizes tensors first --
        # which has no device of its own, the shape the first graph below imitates.
        shape_env = ShapeEnv()
        with FakeTensorMode(shape_env=shape_env):
            x = torch.empty(2, device="cuda")
            s0 = shape_env.create_unbacked_symint()
        graph = torch.fx.Graph()
        graph.placeholder("s0").meta["val"] = s0
        x_node = graph.placeholder("x")
        x_node.meta["val"] = x
        graph.call_function(torch.ops.aten.add.Tensor, (x_node, 1)).meta["val"] = x
        self.assertEqual(_graph_device_types(graph), frozenset(("cuda",)))

        graph = torch.fx.Graph()
        graph.placeholder("n").meta["val"] = 4
        self.assertEqual(_graph_device_types(graph), frozenset())
        self.assertEqual(_graph_device_types(None), frozenset())

    def test_graph_device_types_ignores_autocast_device_strings(self):
        # An autocast device type is a plain positional arg of _enter_autocast;
        # read as a device, a CPU-only graph would refuse to load where it was
        # saved.
        with FakeTensorMode():
            cpu = torch.empty(2)
        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        x.meta["val"] = cpu
        graph.call_function(torch.amp._enter_autocast, ("cuda", None, True, None))
        graph.call_function(torch.ops.aten.add.Tensor, (x, 1)).meta["val"] = cpu
        self.assertEqual(_graph_device_types(graph), frozenset(("cpu",)))

        # The other direction, where the collapse would hide the mistake, so
        # what this pins is the reported set itself.
        with FakeTensorMode():
            cuda = torch.empty(2, device="cuda")
        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        x.meta["val"] = cuda
        graph.call_function(torch.amp._enter_autocast, ("cpu", None, True, None))
        self.assertEqual(_graph_device_types(graph), frozenset(("cuda",)))

        # Real device positions are still read.
        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        graph.call_method("to", (x, "mps"))
        graph.call_function(torch.ops.aten.ones.default, ([2],), {"device": "cuda"})
        self.assertEqual(_graph_device_types(graph), frozenset(("mps", "cuda")))

    @parametrize("method", ("cpu", "cuda", "xpu", "ipu", "mtia"))
    def test_graph_device_types_reads_a_device_naming_method(self, method):
        # x.cuda() names the device in the method, so a graph without meta has
        # nothing else to read and would collapse to "cpu".
        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        graph.call_method(method, (x,))
        devices = _graph_device_types(graph)
        self.assertEqual(devices, frozenset((method,)))
        self.assertEqual(_collapse_device_types(devices), method)

    def test_graph_device_types_reads_the_privateuse1_method(self):
        # generate_methods_for_privateuse1_backend() gives a renamed backend a
        # method named after it (.npu()), so the scan reads the name rather than
        # baking in the default. The getter is patched rather than the backend
        # really renamed: a real rename is once-per-process and would leak into
        # every later test, and asserting on the unrenamed default name would
        # pass against a scan that hardcoded it.
        with patch.object(
            torch._C, "_get_privateuse1_backend_name", return_value="npu"
        ):
            graph = torch.fx.Graph()
            x = graph.placeholder("x")
            graph.call_method("npu", (x,))
            self.assertEqual(_graph_device_types(graph), frozenset(("npu",)))

    def test_graph_device_types_reads_a_bare_device_index(self):
        # Dynamo emits a bare index in a device position (device=0, x.to(0)),
        # which torch.device resolves against the accelerator the build
        # provides, not against the machine running the test.
        try:
            expected = frozenset((torch.device(0).type,))
        except RuntimeError:
            # A build with no accelerator has no device for index 0 to name, so
            # this arm cannot be exercised here at all -- skip rather than
            # assert the empty answer a helper ignoring integers also gives.
            self.skipTest("no accelerator in this build for index 0 to name")

        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        graph.call_method("to", (x, 0))
        graph.call_function(torch.ops.aten.ones.default, ([2],), {"device": 0})
        self.assertEqual(_graph_device_types(graph), expected)

    @parametrize("spec", ("not_a_device", 2**63, True))
    def test_graph_device_types_ignores_an_unparsable_device_position(self, spec):
        # A value torch.device rejects names no device rather than aborting an
        # otherwise fine compile: an unknown name raises RuntimeError, an
        # oversized index ValueError. True is deliberately excluded from the
        # index arm, so it never reaches torch.device at all.
        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        graph.call_method("to", (x, spec))
        self.assertEqual(_graph_device_types(graph), frozenset())

    def test_graph_device_types_drops_the_meta_device(self):
        # meta is an abstract device: kept in, it wins the collapse over cpu
        # and records device_type="meta", a string no host check can be run for.
        with FakeTensorMode():
            meta = torch.empty(2, device="meta")
        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        x.meta["val"] = meta
        node = graph.call_function(
            torch.ops.aten.ones.default, ([2],), {"device": "meta"}
        )
        node.meta["val"] = meta
        self.assertEqual(_graph_device_types(graph), frozenset())
        self.assertEqual(_collapse_device_types(_graph_device_types(graph)), "cpu")

    def test_a_recorded_gpu_device_type_arms_the_load_check(self):
        # What the flip from "cpu" to an accelerator buys, and what it costs: a
        # recorded "cuda" is what makes check_compatibility compare the GPU, so
        # an artifact saved on one arch is now refused on another, and the AOT
        # load path calls this unguarded. Both archs are fabricated, and
        # is_available is patched so the refusal under test is the GPU one on a
        # host without a GPU too.
        saved = dataclasses.replace(
            SystemInfo.current(), gpu_name="Saved GPU", gpu_arch=100, gpu_sm_count=132
        )
        here = dataclasses.replace(saved, gpu_name="This GPU", gpu_arch=90)
        with patch.object(torch.cuda, "is_available", return_value=True):
            saved.check_compatibility(here, "cpu")
            with self.assertRaisesRegex(RuntimeError, "created for a different GPU"):
                saved.check_compatibility(here, "cuda")

    def test_gpus_of_one_arch_and_sm_count_share_an_artifact(self):
        saved = dataclasses.replace(
            SystemInfo.current(),
            gpu_name="NVIDIA GB300",
            gpu_arch=103,
            gpu_sm_count=148,
        )
        here = dataclasses.replace(saved, gpu_name="NVIDIA GB300 Max-Q")
        with patch.object(torch.cuda, "is_available", return_value=True):
            saved.check_compatibility(here, "cuda")

    def test_a_gpu_with_another_sm_count_refuses_the_artifact(self):
        # A cooperative reduction sizes its grid from the SM count it was
        # compiled for, and every block must be resident at once, so an H100
        # artifact cannot launch on an H20 although both are sm_90.
        saved = dataclasses.replace(
            SystemInfo.current(),
            gpu_name="NVIDIA H100",
            gpu_arch=90,
            gpu_sm_count=132,
        )
        here = dataclasses.replace(saved, gpu_name="NVIDIA H20", gpu_sm_count=78)
        with patch.object(torch.cuda, "is_available", return_value=True):
            with self.assertRaisesRegex(RuntimeError, "132 SMs.*78 SMs"):
                saved.check_compatibility(here, "cuda")

    def test_an_unrecorded_gpu_arch_falls_back_to_the_gpu_name(self):
        # A package written before the arch was recorded, or on XPU, which
        # records none; a GPU name the package did not record is not compared.
        saved = dataclasses.replace(
            SystemInfo.current(), gpu_name="Saved GPU", gpu_arch=None
        )
        here = dataclasses.replace(saved, gpu_name="This GPU", gpu_arch=90)
        with patch.object(torch.cuda, "is_available", return_value=True):
            saved.check_compatibility(
                dataclasses.replace(here, gpu_name="Saved GPU"), "cuda"
            )
            with self.assertRaisesRegex(RuntimeError, "created with different GPU"):
                saved.check_compatibility(here, "cuda")
            dataclasses.replace(saved, gpu_name=None).check_compatibility(here, "cuda")
            # A host whose device info could not be read records no name.
            unread = dataclasses.replace(here, gpu_name=None, gpu_arch=None)
            with self.assertRaisesRegex(RuntimeError, "created with different GPU"):
                saved.check_compatibility(unread, "cuda")

    def test_the_aot_load_check_names_the_saved_gpu_as_cached(self):
        def fn(x):
            return x + 1

        compiled_fn = torch.compile(fn, fullgraph=True, backend="aot_eager")
        artifacts = compiled_fn.aot_compile(((torch.randn(3),), {}))._artifacts
        current = dataclasses.replace(
            artifacts.system_info, gpu_name="This GPU", gpu_arch=90, gpu_sm_count=132
        )
        saved = dataclasses.replace(current, gpu_name="Saved GPU", gpu_arch=100)
        artifacts = dataclasses.replace(
            artifacts, device_type="cuda", system_info=saved
        )
        with (
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(SystemInfo, "current", return_value=current),
        ):
            with self.assertRaisesRegex(
                RuntimeError, "cached=Saved GPU .*current=This GPU "
            ):
                AOTCompiledFunction(artifacts)

    def test_a_python_patch_release_shares_an_artifact(self):
        saved = dataclasses.replace(SystemInfo.current(), python_version="3.12.4")
        saved.check_compatibility(dataclasses.replace(saved, python_version="3.12.9"))
        alpha = dataclasses.replace(saved, python_version="3.14.0a3")
        alpha.check_compatibility(alpha)
        for package, other in [
            (saved, "3.13.4"),
            (saved, "3.12.0rc1"),
            (alpha, "3.14.0b1"),
        ]:
            with self.subTest(other=other):
                with self.assertRaisesRegex(RuntimeError, "different Python version"):
                    package.check_compatibility(
                        dataclasses.replace(package, python_version=other)
                    )

    def test_a_recorded_device_the_host_lacks_refuses_the_compile(self):
        # __post_init__ runs at the end of a compile as well as on load, so the
        # flip reaches the compile: a graph read as cuda no longer compiles
        # where cuda is missing, which recording "cpu" let through. No loadable
        # artifact is lost -- such a host records toolkit_version=None, which
        # every load of a cuda artifact refuses.
        def fn(x):
            return x + 1

        compiled_fn = torch.compile(fn, fullgraph=True, backend="aot_eager")
        artifacts = compiled_fn.aot_compile(((torch.randn(3),), {}))._artifacts
        artifacts = dataclasses.replace(artifacts, device_type="cuda")
        with patch.object(torch.cuda, "is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "cuda is not available"):
                AOTCompiledFunction(artifacts)


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
