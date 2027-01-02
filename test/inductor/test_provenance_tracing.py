# Owner(s): ["module: inductor"]

import ast
import contextlib
import io
import json
import logging
import os
import re
import shutil
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import torch
from torch._C import FileCheck
from torch._C._profiler import (
    _ExperimentalConfig,
    ProfilerActivity,
    ProfilerConfig,
    ProfilerState,
)
from torch._dynamo.utils import detect_fake_mode
from torch._inductor import config
from torch._inductor.debug import (
    alias_kernel_provenance,
    create_kernel_information_json,
    create_mapping_pre_post_grad_nodes,
    create_node_mapping_kernel_to_post_grad,
    get_kernel_information_jsons,
    innermost_module_fqn,
    owning_module_fqns,
    reset_inductor_kernel_provenance_debug_handle,
    reset_provenance_globals,
    set_kernel_post_grad_provenance_tracing,
)
from torch._inductor.fx_passes.post_grad import post_grad_passes
from torch._inductor.test_case import run_tests, TestCase
from torch._inductor.utils import run_and_get_code, run_and_get_cpp_code
from torch._inductor.virtualized import V
from torch.autograd import _disable_profiler, _enable_profiler, _prepare_profiler
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    IS_MACOS,
    parametrize,
)
from torch.testing._internal.inductor_utils import GPU_TYPE
from torch.testing._internal.triton_utils import requires_gpu_and_triton
from torch.utils._triton import has_triton_for_device


try:
    from .test_aot_inductor_utils import AOTIRunnerUtil
    from .test_torchinductor import copy_tests
except ImportError:
    from test_aot_inductor_utils import AOTIRunnerUtil
    from test_torchinductor import (
        copy_tests,  # @manual=fbcode//caffe2/test/inductor:test_inductor-library
    )


trace_log = logging.getLogger("torch.__trace")


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, a, b, c):
        x = a * 3.14
        y = torch.addmm(c, x, b)
        z = torch.nn.functional.gelu(y)
        return z


class Model2(torch.nn.Module):
    # this test model is used for combo kernel provenance tracing info
    def __init__(self):
        super().__init__()

    def forward(self, a, b, c):
        a1 = torch.nn.functional.relu(a)
        b1 = torch.nn.functional.sigmoid(b)
        c1 = torch.nn.functional.tanh(c)
        return a1, b1, c1


class Model3(torch.nn.Module):
    def __init__(self, n, k):
        super().__init__()
        self.weight = torch.randn(n, k, device=GPU_TYPE)
        self.bias = torch.randn(n, device=GPU_TYPE)

    def forward(self, a):
        return torch.nn.functional.linear(a, self.weight, self.bias)


class Model4(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = torch.nn.Linear(10, 16)
        self.relu = torch.nn.ReLU()
        self.sigmoid = torch.nn.Sigmoid()

    def forward(self, x, a, b, c):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.sigmoid(x)
        d = a * 3.14
        y = torch.addmm(c, d, b)
        z = torch.nn.functional.gelu(y)
        return x, z


def _bias_like_addmm_input(device):
    # These provenance tests exercise the GPU addmm-unfusion path. Keep the
    # input bias-like so they do not depend on full-size accumulator unfusion.
    return torch.randn(30, device=device)


@config.patch("trace.enabled", True)
@config.patch("trace.provenance_tracking_level", 1)
class TestProvenanceTracingArtifact(TestCase):
    """
    This test checks that generated provenance tracing artifact from "post_grad" to
    corresponding "inductor triton kernel node" is expected.
    """

    def _check_provenance_tracing_kernel_to_post_grad(self, filepath, expected_data):
        self.assertTrue(filepath.is_dir())
        filename = Path(filepath) / "inductor_provenance_tracking_node_mappings.json"
        with open(filename) as f:
            actual_data = json.load(f)
        actual_data = actual_data["cppCodeToPost"]
        # check that the generated provenance tracing artifact is expected
        self.assertEqual(sorted(actual_data.items()), sorted(expected_data.items()))

    def _check_provenance_tracking_node_mappings(self, filepath, expected_mapping):
        self.assertTrue(filepath.is_dir())
        filename = Path(filepath) / "inductor_provenance_tracking_node_mappings.json"
        with open(filename) as f:
            actual_data = json.load(f)
        # check that the generated provenance tracing node mapping is expected
        self.assertEqual(sorted(actual_data.items()), sorted(expected_mapping))

    def _test_triton_kernel_to_post_grad_tracing(self, device):
        a = torch.randn(10, 20, device=device)
        b = torch.randn(20, 30, device=device)
        if device == "cpu":
            c = torch.randn(10, 30, device=device)
        else:
            c = _bias_like_addmm_input(device)
        example_inputs = (a, b, c)

        model = Model().to(device)
        filepath = None

        for backend in ["aot_inductor", "inductor"]:
            reset_inductor_kernel_provenance_debug_handle()
            try:
                with config.patch(
                    {
                        "trace.debug_dir": tempfile.mkdtemp(),
                        "force_disable_caches": True,
                    }
                ):
                    with self.assertLogs(
                        logging.getLogger("torch._inductor.debug"),
                        level=logging.WARNING,
                    ) as cm:
                        if backend == "aot_inductor":
                            AOTIRunnerUtil.run(model, example_inputs)
                        else:
                            ep = torch.export._trace._export(model, example_inputs)
                            compiled = torch.compile(ep.module(), backend=backend)
                            compiled(*example_inputs)
                    self.assertEqual(len(cm.output), 1)
                    m = re.match(r"WARNING.* debug trace: (.*)", cm.output[0])
                    self.assertTrue(m)
                    filepath = Path(m.group(1))
                    if device == "cuda" or device == "xpu":
                        # Both inductor (torch.compile) and aot_inductor (export)
                        # canonicalize node order, so pre-graph names become
                        # canonical for both.
                        pre_mul, pre_addmm, pre_gelu = (
                            "mul_tensor",
                            "addmm_default",
                            "gelu_default",
                        )
                        expected_mapping = [
                            (
                                "cppCodeToPost",
                                {
                                    "triton_poi_fused_mul_0:1": ["mul"],
                                    "triton_poi_fused_addmm_gelu_1:3": [
                                        "mul_3",
                                        "mul_1",
                                        "add_tensor",
                                        "add",
                                        "erf",
                                        "mul_2",
                                    ],
                                },
                            ),
                            (
                                "postToCppCode",
                                {
                                    "mul": ["triton_poi_fused_mul_0:1"],
                                    "mul_3": ["triton_poi_fused_addmm_gelu_1:3"],
                                    "mul_1": ["triton_poi_fused_addmm_gelu_1:3"],
                                    "add_tensor": ["triton_poi_fused_addmm_gelu_1:3"],
                                    "add": ["triton_poi_fused_addmm_gelu_1:3"],
                                    "erf": ["triton_poi_fused_addmm_gelu_1:3"],
                                    "mul_2": ["triton_poi_fused_addmm_gelu_1:3"],
                                },
                            ),
                            (
                                "postToPre",
                                {
                                    "mul": [pre_mul],
                                    "mm_default": [pre_addmm],
                                    "add_tensor": [pre_addmm],
                                    "mul_1": [pre_gelu],
                                    "mul_2": [pre_gelu],
                                    "erf": [pre_gelu],
                                    "add": [pre_gelu],
                                    "mul_3": [pre_gelu],
                                },
                            ),
                            (
                                "preToPost",
                                {
                                    pre_mul: ["mul"],
                                    pre_addmm: [
                                        "mm_default",
                                        "add_tensor",
                                    ],
                                    pre_gelu: [
                                        "mul_1",
                                        "mul_2",
                                        "erf",
                                        "add",
                                        "mul_3",
                                    ],
                                },
                            ),
                        ]
                        if backend == "aot_inductor" and device == "cuda":
                            expected_mapping[0][1]["aoti_torch_cuda_mm_out:2"] = [
                                "mm_default"
                            ]
                            expected_mapping[1][1]["mm_default"] = [
                                "aoti_torch_cuda_mm_out:2"
                            ]
                        elif backend == "aot_inductor" and device == "xpu":
                            expected_mapping[0][1]["aoti_torch_xpu_mm_out:2"] = [
                                "mm_default"
                            ]
                            expected_mapping[1][1]["mm_default"] = [
                                "aoti_torch_xpu_mm_out:2"
                            ]
                        else:
                            expected_mapping[0][1]["extern_kernels.mm:2"] = [
                                "mm_default"
                            ]
                            expected_mapping[1][1]["mm_default"] = [
                                "extern_kernels.mm:2"
                            ]
                        self._check_provenance_tracking_node_mappings(
                            filepath, expected_mapping
                        )
                    else:
                        if device != "cpu":
                            raise AssertionError
                        # check the inductor kernel to post grad nodes mapping is expected for cpu
                        if backend == "aot_inductor":
                            expected_data = {
                                "cpp_fused_mul_0:1": ["mul"],
                                "aoti_torch_cpu_addmm_out:2": ["addmm"],
                                "cpp_fused_gelu_1:3": [
                                    "mul_3",
                                    "mul_1",
                                    "add",
                                    "erf",
                                    "mul_2",
                                ],
                            }
                        else:
                            # backend == "inductor"
                            expected_data = {
                                "cpp_fused_mul_0:1": ["mul"],
                                "cpp_fused_gelu_1:3": [
                                    "mul_3",
                                    "mul_1",
                                    "add",
                                    "erf",
                                    "mul_2",
                                ],
                                "extern_kernels.addmm:2": ["addmm"],
                            }
                        self._check_provenance_tracing_kernel_to_post_grad(
                            filepath, expected_data
                        )

            finally:
                if filepath:
                    shutil.rmtree(filepath)

    @requires_gpu_and_triton
    @config.patch("shape_padding", False)
    def test_triton_kernel_to_post_grad_tracing_cuda(self):
        self._test_triton_kernel_to_post_grad_tracing(device=GPU_TYPE)

    def test_triton_kernel_to_post_grad_tracing_cpu(self):
        self._test_triton_kernel_to_post_grad_tracing(device="cpu")

    @requires_gpu_and_triton
    @config.patch("shape_padding", False)
    def test_triton_kernel_to_post_grad_tracing_extern_kernel(self):
        M = 8
        N = 6
        K = 16
        model = Model3(N, K)
        batch = 2
        a = torch.randn(batch, M, K, device=GPU_TYPE)
        example_inputs = (a,)
        filepath = None

        for backend in ["aot_inductor", "inductor"]:
            reset_inductor_kernel_provenance_debug_handle()
            try:
                with config.patch(
                    {
                        "trace.debug_dir": tempfile.mkdtemp(),
                        "force_disable_caches": True,
                    }
                ):
                    with self.assertLogs(
                        logging.getLogger("torch._inductor.debug"),
                        level=logging.WARNING,
                    ) as cm:
                        if backend == "aot_inductor":
                            AOTIRunnerUtil.run(model, example_inputs)
                        else:
                            ep = torch.export._trace._export(model, example_inputs)
                            compiled = torch.compile(ep.module(), backend=backend)
                            compiled(*example_inputs)
                    self.assertEqual(len(cm.output), 1)
                    m = re.match(r"WARNING.* debug trace: (.*)", cm.output[0])
                    self.assertTrue(m)
                    filepath = Path(m.group(1))
                    if backend == "inductor":
                        expected_data = {
                            "extern_kernels.addmm:1": ["addmm"],
                        }
                    else:
                        # backend = aot_inductor
                        expected_data = {
                            f"aoti_torch_{GPU_TYPE}_addmm_out:2": ["addmm"],
                            "triton_poi_fused_0:1": ["_tensor_constant1"],
                        }

                    self._check_provenance_tracing_kernel_to_post_grad(
                        filepath, expected_data
                    )
            finally:
                if filepath:
                    shutil.rmtree(filepath)

    @requires_gpu_and_triton
    def _test_pt_tracing_combo_kernel(self, backend):
        """This test checks that generated provenance tracing artifact from triton combo kernel to post grad nodes"""
        a = torch.randn(10, 10, device=GPU_TYPE)
        b = torch.randn(20, 20, device=GPU_TYPE)
        c = torch.randn(10, 10, device=GPU_TYPE)
        example_inputs = (a, b, c)

        model = Model2()
        reset_inductor_kernel_provenance_debug_handle()

        with config.patch(
            {
                "trace.debug_dir": tempfile.mkdtemp(),
                "force_disable_caches": True,
                "combo_kernels": True,
                "benchmark_combo_kernel": False,
            }
        ):
            with self.assertLogs(
                logging.getLogger("torch._inductor.debug"),
                level=logging.WARNING,
            ) as cm:
                if backend == "aot_inductor":
                    AOTIRunnerUtil.run(model, example_inputs)
                else:
                    ep = torch.export._trace._export(model, example_inputs)
                    compiled = torch.compile(ep.module(), backend=backend)
                    compiled(*example_inputs)
            self.assertEqual(len(cm.output), 1)
            m = re.match(r"WARNING.* debug trace: (.*)", cm.output[0])
            self.assertTrue(m)
            filepath = Path(m.group(1)).resolve()
            expected_data = {"triton_poi_fused_0:1": ["relu", "sigmoid", "tanh"]}
            self._check_provenance_tracing_kernel_to_post_grad(filepath, expected_data)

    @requires_gpu_and_triton
    def test_triton_kernel_to_post_grad_tracing_combo_kernel(self):
        self._test_pt_tracing_combo_kernel(backend="inductor")
        self._test_pt_tracing_combo_kernel(backend="aot_inductor")


class TestProvenanceTracingNodeMapping(TestCase):
    def test_create_node_mapping(self):
        pre_grad_graph_uid = 1
        post_to_pre_grad_nodes_json = {
            "add_tensor": [
                {
                    "from_node": [
                        {
                            "from_node": [
                                {
                                    "from_node": [],
                                    "graph_id": 140156815043952,
                                    "graph_uid": 1,
                                    "name": "linear",
                                }
                            ],
                            "graph_id": 140152856025632,
                            "name": "addmm",
                        }
                    ],
                    "graph_id": 140151961816272,
                    "name": "add",
                },
            ],
            "mm_default": [
                {
                    "from_node": [],
                    "graph_id": -1,
                    "name": "",
                },
                {
                    "from_node": [
                        {
                            "from_node": [
                                {
                                    "from_node": [],
                                    "graph_id": 140156815043952,
                                    "graph_uid": 1,
                                    "name": "linear",
                                }
                            ],
                            "graph_id": 140152856025632,
                            "name": "addmm",
                        }
                    ],
                    "graph_id": 140151961816272,
                    "name": "mm",
                },
            ],
            "permute": [
                {
                    "from_node": [],
                    "graph_id": 140156815043952,
                    "graph_uid": 1,
                    "name": "linear",
                }
            ],
            "relu": [
                {
                    "from_node": [],
                    "graph_id": 140156815043952,
                    "graph_uid": 1,
                    "name": "relu",
                }
            ],
        }
        triton_kernel_to_post_grad_json = {
            "triton_poi_fused_addmm_relu_sigmoid_0": ["relu", "add_tensor"]
        }

        result = create_mapping_pre_post_grad_nodes(
            pre_grad_graph_uid,
            post_to_pre_grad_nodes_json,
        )
        result = {
            **result,
            **create_node_mapping_kernel_to_post_grad(
                triton_kernel_to_post_grad_json,
            ),
        }

        self.assertEqual(
            result,
            {
                "cppCodeToPost": {
                    "triton_poi_fused_addmm_relu_sigmoid_0": [
                        "relu",
                        "add_tensor",
                    ]
                },
                "postToCppCode": {
                    "add_tensor": ["triton_poi_fused_addmm_relu_sigmoid_0"],
                    "relu": ["triton_poi_fused_addmm_relu_sigmoid_0"],
                },
                "postToPre": {
                    "add_tensor": ["linear"],
                    "mm_default": ["linear"],
                    "permute": ["linear"],
                    "relu": ["relu"],
                },
                "preToPost": {
                    "linear": ["add_tensor", "mm_default", "permute"],
                    "relu": ["relu"],
                },
            },
        )

    def test_create_node_mapping_matches_graph_uid(self):
        pre_grad_graph_uid = 1

        def node(name, graph_id, graph_uid, *from_node):
            return {
                "name": name,
                "graph_id": graph_id,
                "graph_uid": graph_uid,
                "from_node": list(from_node),
            }

        # A node of a freed graph whose id() the pre-grad graph reused.
        stale = node("z", 100, 0)
        einsum = node("einsum", 100, pre_grad_graph_uid, node("z", 300, 3, stale))
        # A pre-grad pattern replacement: "mul" was inserted from the replacement
        # graph, whose node records the matched pre-grad node.
        mul = node("mul", 100, pre_grad_graph_uid, node("mul", 200, 2, einsum))

        result = create_mapping_pre_post_grad_nodes(
            pre_grad_graph_uid, {"mul_tensor": [mul]}
        )
        self.assertEqual(
            result,
            {
                "preToPost": {"mul": ["mul_tensor"], "einsum": ["mul_tensor"]},
                "postToPre": {"mul_tensor": ["mul", "einsum"]},
            },
        )


class TestProvenanceTracingNodeMeta(TestCase):
    def get_node_with_target(self, gm, target):
        """
        Return first node in gm with target
        """
        return next(iter([node for node in gm.graph.nodes if node.target == target]))

    @requires_gpu_and_triton  # test only works for cuda pattern matcher
    def test_pattern_matcher_transfer_meta(self):
        """
        Test that stack trace is transferred when node is decomposed in post_grad_passes
        """

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.fc1 = torch.nn.Linear(10, 16)
                self.relu = torch.nn.ReLU()
                self.sigmoid = torch.nn.Sigmoid()

            def forward(self, x):
                x = self.fc1(x)
                x = self.relu(x)
                x = self.sigmoid(x)
                return x * 3

        x = torch.randn(8, 10).to(GPU_TYPE)
        example_inputs = (x,)
        model = Model().to(GPU_TYPE)

        # mimic the before_post_grad graph
        ep = torch.export.export(model, example_inputs).run_decompositions()
        gm = ep.module()

        # Set fake mode for V
        fake_inputs = [
            node.meta.get("val") for node in gm.graph.nodes if node.op == "placeholder"
        ]
        fake_mode = detect_fake_mode(fake_inputs)
        V.set_fake_mode(fake_mode)

        addmm_node = self.get_node_with_target(gm, torch.ops.aten.addmm.default)
        stack_trace = addmm_node.meta["stack_trace"]

        post_grad_passes(gm, True)  # for this test is_inference doesn't matter

        mm_node = self.get_node_with_target(gm, torch.ops.aten.mm.default)
        add_node = self.get_node_with_target(gm, torch.ops.aten.add.Tensor)

        self.assertEqual(add_node.meta["stack_trace"], stack_trace)
        self.assertEqual(mm_node.meta["stack_trace"], stack_trace)


class ProvenanceArtifactFilter(logging.Filter):
    def filter(self, record):
        if "artifact" in record.metadata:
            return (
                record.metadata["artifact"]["name"]
                == "inductor_provenance_tracking_kernel_stack_traces"
            )
        return False


class StructuredTracePayloadFormatter(logging.Formatter):
    def format(self, record):
        return record.payload.strip()


@contextlib.contextmanager
def _setup_provenance_capture():
    """Helper to turn on and capture the 'inductor_tlparse_runtime' structured trace."""
    payload_buffer = io.StringIO()
    payload_handler = logging.StreamHandler(payload_buffer)
    payload_handler.setLevel(logging.DEBUG)
    payload_handler.setFormatter(StructuredTracePayloadFormatter())
    payload_handler.addFilter(ProvenanceArtifactFilter())
    trace_log.addHandler(payload_handler)
    try:
        yield payload_buffer
    finally:
        trace_log.removeHandler(payload_handler)


def extract_code_line(s):
    # Extract the source code line from a stack trace entry.
    # Filter out empty lines, "File ..." lines, and caret annotation
    # lines (e.g. "~~^~~~~~") added in Python 3.13+.
    lines = s.split("\n")
    for line in reversed(lines):
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("File "):
            continue
        if all(c in " ~^" for c in stripped):
            continue
        return stripped
    return lines[-2].strip()


def _aoti_compile_and_load(test_case, model, inputs, temp_dir):
    ep = torch.export.export(model, inputs, strict=False)
    pt2_file = os.path.join(temp_dir, "model.pt2")
    torch._inductor.aoti_compile_and_package(ep, package_path=pt2_file)
    with zipfile.ZipFile(pt2_file) as zip_ref:
        names = [
            n for n in zip_ref.namelist() if n.endswith("/kernel_information.json")
        ]
        test_case.assertEqual(len(names), 1, "expected one kernel_information.json")
        kernel_info = json.loads(zip_ref.read(names[0]))
        (cpp,) = [n for n in zip_ref.namelist() if n.endswith(".wrapper.cpp")]
        wrapper_src = zip_ref.read(cpp).decode()
    return torch._inductor.aoti_load_package(pt2_file), kernel_info, wrapper_src


def _call_site_records(test_case, prof):
    records = sorted(
        (e for e in prof.events() if e.name.startswith("inductor_provenance:")),
        key=lambda e: e.time_range.start,
    )
    (wrapper,) = [e for e in prof.events() if e.name == "inductor_wrapper_call"]
    # Each record ends before the next starts, and the last inside the wrapper call.
    next_starts = [e.time_range.start for e in records[1:]]
    for e, bound in zip(records, next_starts + [wrapper.time_range.end]):
        test_case.assertLessEqual(e.time_range.end, bound, e.name)
    return records


class TestProvenanceTracingStackTracesDevice(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    def setUp(self):
        device = self.get_primary_device()
        if not has_triton_for_device(device):
            self.skipTest(f"requires Triton on {device}")
        super().setUp()

    def _profiler_activity(self, device):
        activity = getattr(ProfilerActivity, torch.device(device).type.upper(), None)
        if activity is None or activity not in torch.profiler.supported_activities():
            self.skipTest(f"profiler activity is not available for {device}")
        return activity

    @requires_gpu_and_triton
    @unittest.skipIf(not torch.autograd.kineto_available(), "Kineto is required")
    @torch._inductor.config.patch(
        {
            "trace.provenance_tracking_level": 2,
            "trace.provenance_profiler_markers": True,
            "force_disable_caches": True,
            "shape_padding": False,
        }
    )
    def test_provenance_profiler_markers_repeated_extern_kernel(self, device):
        device_type = torch.device(device).type
        activity = self._profiler_activity(device)

        def f(a, b, c):
            return (a @ b) @ c

        inputs = [torch.randn(64, 64, device=device) for _ in range(3)]
        torch._dynamo.reset()
        reset_inductor_kernel_provenance_debug_handle()
        payload_buffer = io.StringIO()
        handler = logging.StreamHandler(payload_buffer)
        handler.setLevel(logging.DEBUG)
        handler.setFormatter(StructuredTracePayloadFormatter())
        handler.addFilter(
            lambda record: record.metadata.get("artifact", {}).get("name")
            == "inductor_provenance_tracking_node_mappings"
        )
        trace_log.addHandler(handler)
        try:
            compiled = torch.compile(f)
            compiled(*inputs)
        finally:
            trace_log.removeHandler(handler)
        kernel_to_post = json.loads(payload_buffer.getvalue())["cppCodeToPost"]

        with tempfile.TemporaryDirectory() as tmp:
            trace_path = os.path.join(tmp, "trace.json")
            with torch.profiler.profile(
                activities=[ProfilerActivity.CPU, activity]
            ) as prof:
                compiled(*inputs)
                torch.accelerator.synchronize(device)
            prof.export_chrome_trace(trace_path)
            with open(trace_path) as trace_file:
                events = json.load(trace_file)["traceEvents"]

        # Each GPU kernel maps through its correlation id to its CPU launch; the
        # latest marker before that launch on the same thread names its handle.
        prefix = "inductor_provenance:"
        markers = sorted(
            (e["ts"], e["tid"], e["name"].removeprefix(prefix))
            for e in events
            if e.get("name", "").startswith(prefix)
        )
        launches = {
            e["args"]["correlation"]: e
            for e in events
            if e.get("cat") in (f"{device_type}_runtime", f"{device_type}_driver")
            and "correlation" in e.get("args", {})
        }
        kernel_launches = sorted(
            (
                launches[e["args"]["correlation"]]
                for e in events
                if e.get("cat") == "kernel"
            ),
            key=lambda launch: launch["ts"],
        )
        # Handles in launch order, one entry per extern call even if it
        # launches several GPU kernels.
        resolved = []
        for launch in kernel_launches:
            handle = [
                h
                for ts, tid, h in markers
                if tid == launch["tid"] and ts <= launch["ts"]
            ][-1]
            if not resolved or resolved[-1] != handle:
                resolved.append(handle)

        self.assertEqual([kernel_to_post[h] for h in resolved], [["mm"], ["mm_1"]])

    @torch._inductor.config.patch({"trace.provenance_tracking_level": 2})
    @requires_gpu_and_triton
    @config.patch("shape_padding", False)
    def test_tlparse_kernel_stack_traces(self, device):
        model = Model4().to(device)
        x = torch.randn(8, 10).to(device)
        a = torch.randn(10, 20).to(device)
        b = torch.randn(20, 30).to(device)
        c = _bias_like_addmm_input(device)
        example_inputs = (x, a, b, c)

        expected = {
            "triton_poi_fused_addmm_relu_sigmoid_threshold_backward_2:5": [
                "x = self.sigmoid(x)",
                "x = self.fc1(x)",
                "x = self.relu(x)",
            ],
            "triton_poi_fused_mul_0:2": [
                "d = a * 3.14",
            ],
            "triton_poi_fused_addmm_gelu_1:4": [
                "z = torch.nn.functional.gelu(y)",
                "y = torch.addmm(c, d, b)",
            ],
            "extern_kernels.mm:3": [
                "y = torch.addmm(c, d, b)",
            ],
            "extern_kernels.mm:1": [
                "x = self.fc1(x)",
            ],
        }

        compiled = torch.compile(model)
        # should produce the same provenance if there's cache hit
        for _ in range(2):
            # reset cache
            torch._dynamo.reset()
            reset_inductor_kernel_provenance_debug_handle()
            with _setup_provenance_capture() as payload_buffer:
                compiled = torch.compile(model)
                compiled(*example_inputs)
                payload_content = payload_buffer.getvalue().strip()
                data = json.loads(payload_content)
                self.assertEqual(set(data.keys()), set(expected.keys()))
                for key, expected_lines in expected.items():
                    actual_lines = [extract_code_line(s) for s in data[key]]
                    self.assertEqual(
                        sorted(actual_lines),
                        sorted(expected_lines),
                        lambda msg: f"{msg}\nMismatch for key: {key}",
                    )

    @torch._inductor.config.patch(
        {"trace.provenance_tracking_level": 2, "max_autotune_gemm_backends": "ATEN"}
    )
    @requires_gpu_and_triton
    def test_deferred_triton_kernels(self, device):
        def foo(m, inp):
            a = m(inp)
            return a

        foo_c = torch.compile(mode="max-autotune-no-cudagraphs")(foo)

        m = torch.nn.Linear(512, 512, bias=True).half().to(device)
        inp = torch.rand([1, 512]).half().to(device)

        with _setup_provenance_capture() as payload_buffer:
            with torch.no_grad():
                _, out_code = run_and_get_code(foo_c, m, inp)
            payload_content = payload_buffer.getvalue().strip()
            data = json.loads(payload_content)
            self.assertTrue("a = m(inp)" in str(data))

            # Check that debug handle is in the output code
            FileCheck().check("Topologically Sorted Source Nodes: [linear]").check(
                "[Provenance debug handles]"
            ).run(out_code[0])

    def _check_kernel_information_json(self, kernel_info, expected_kernels):
        """Validate kernel information JSON structure and content."""
        self.assertIsInstance(kernel_info, dict)

        for expected in expected_kernels:
            self.assertIn(
                expected,
                kernel_info,
                lambda msg: f"{msg}\nExpected kernel {expected} not found in {list(kernel_info)}",
            )

        for data in kernel_info.values():
            self.assertIsInstance(data, dict)
            for field in ["stack_traces", "post_grad_nodes", "pre_grad_nodes"]:
                self.assertIn(field, data)
                self.assertIsInstance(data[field], list)
                for item in data[field]:
                    self.assertIsInstance(item, str)
            self.assertIsInstance(data["extern_semantic_key"], (str, type(None)))

    @requires_gpu_and_triton
    @torch._inductor.config.patch("trace.provenance_tracking_level", 1)
    @config.patch("shape_padding", False)
    def test_kernel_information_generation(self, device):
        """Test basic kernel information generation in AOTI packages."""

        device_type = torch.device(device).type
        model = Model4().to(device)
        x = torch.randn(8, 10, device=device)
        a = torch.randn(10, 20, device=device)
        b = torch.randn(20, 30, device=device)
        c = _bias_like_addmm_input(device)
        inputs = (x, a, b, c)

        with tempfile.TemporaryDirectory() as temp_dir:
            ep = torch.export.export(model, inputs, strict=False)
            pt2_file = os.path.join(temp_dir, "model.pt2")
            reset_inductor_kernel_provenance_debug_handle()
            torch._inductor.aoti_compile_and_package(ep, package_path=pt2_file)

            # Extract and check kernel_information.json exists in the package
            with zipfile.ZipFile(pt2_file, "r") as zip_ref:
                zip_ref.extractall(temp_dir)

            json_path = os.path.join(
                temp_dir,
                "model",
                "data",
                "aotinductor",
                "model",
                "kernel_information.json",
            )
            self.assertTrue(
                os.path.exists(json_path),
                lambda msg: f"{msg}\nkernel_information.json not found in extracted package at {json_path}",
            )

            with open(json_path) as f:
                kernel_info = json.load(f)

            expected = {
                "triton_poi_fused_addmm_relu_sigmoid_0:2": {
                    "stack_traces": [
                        "x = self.sigmoid(x)",
                        "x = self.fc1(x)",
                        "x = self.relu(x)",
                    ],
                    "post_grad_nodes": ["sigmoid", "relu", "add_tensor_1"],
                    "pre_grad_nodes": [
                        "sigmoid_default",
                        "relu_default",
                        "linear_default",
                    ],
                },
                "triton_poi_fused_mul_1:3": {
                    "stack_traces": [
                        "d = a * 3.14",
                    ],
                    "post_grad_nodes": ["mul"],
                    "pre_grad_nodes": ["mul_tensor"],
                },
                "triton_poi_fused_addmm_gelu_2:5": {
                    "stack_traces": [
                        "z = torch.nn.functional.gelu(y)",
                        "y = torch.addmm(c, d, b)",
                    ],
                    "post_grad_nodes": [
                        "mul_3",
                        "mul_1",
                        "add_tensor",
                        "add",
                        "erf",
                        "mul_2",
                    ],
                    "pre_grad_nodes": ["gelu_default", "addmm_default"],
                },
                f"aoti_torch_{device_type}_mm_out:1": {
                    "stack_traces": [
                        "x = self.fc1(x)",
                    ],
                    "post_grad_nodes": ["mm_default_1"],
                    "pre_grad_nodes": ["linear_default"],
                },
                f"aoti_torch_{device_type}_mm_out:4": {
                    "stack_traces": [
                        "y = torch.addmm(c, d, b)",
                    ],
                    "post_grad_nodes": ["mm_default"],
                    "pre_grad_nodes": ["addmm_default"],
                },
            }

            self._check_kernel_information_json(kernel_info, expected.keys())

            self.assertEqual(set(kernel_info.keys()), set(expected.keys()))
            for key, data in expected.items():
                all_lines = ",".join(kernel_info[key]["stack_traces"])
                for s in data["stack_traces"]:
                    self.assertTrue(s in all_lines)

                self.assertEqual(
                    sorted(kernel_info[key]["pre_grad_nodes"]),
                    sorted(data["pre_grad_nodes"]),
                    lambda msg: f"{msg}\nMismatch for key: {key}",
                )

                self.assertEqual(
                    sorted(kernel_info[key]["post_grad_nodes"]),
                    sorted(data["post_grad_nodes"]),
                    lambda msg: f"{msg}\nMismatch for key: {key}",
                )

            # extern_semantic_key + shape metadata for extern kernels
            triton_poi_0 = kernel_info["triton_poi_fused_addmm_relu_sigmoid_0:2"]
            self.assertIsNone(triton_poi_0["extern_semantic_key"])

            mm_out_1 = kernel_info[f"aoti_torch_{device_type}_mm_out:1"]
            # Single pre_grad_node "linear_default" -> extern_semantic_key fallback
            self.assertEqual(mm_out_1["extern_semantic_key"], "linear_default")
            self.assertEqual(mm_out_1["input_shapes"], [[8, 10], [10, 16]])
            self.assertEqual(
                mm_out_1["input_dtypes"], ["torch.float32", "torch.float32"]
            )
            self.assertEqual(mm_out_1["output_shape"], [8, 16])
            self.assertEqual(mm_out_1["output_dtype"], "torch.float32")

            mm_out_4 = kernel_info[f"aoti_torch_{device_type}_mm_out:4"]
            self.assertEqual(mm_out_4["extern_semantic_key"], "addmm_default")
            self.assertEqual(mm_out_4["input_shapes"], [[10, 20], [20, 30]])
            self.assertEqual(
                mm_out_4["input_dtypes"], ["torch.float32", "torch.float32"]
            )
            self.assertEqual(mm_out_4["output_shape"], [10, 30])
            self.assertEqual(mm_out_4["output_dtype"], "torch.float32")

    @unittest.skipIf(not torch.autograd.kineto_available(), "Kineto is required")
    @config.patch(
        {
            "trace.provenance_tracking_level": 1,
            "trace.provenance_profiler_markers": True,
            "profiler_mark_wrapper_call": True,
            "force_disable_caches": True,
        }
    )
    def test_provenance_profiler_markers_aoti_links_launches_to_call_sites(
        self, device
    ):
        activity = self._profiler_activity(device)

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.fc = torch.nn.Linear(32, 32)

            def forward(self, x, y):
                # Identical pointwise source: one kernel name, two call sites.
                return self.fc(x.sin()), y.sin()

        inputs = (torch.randn(8, 32, device=device), torch.randn(8, 32, device=device))
        with tempfile.TemporaryDirectory() as temp_dir:
            runner, kernel_info, _ = _aoti_compile_and_load(
                self, Model().to(device), inputs, temp_dir
            )
            runner(*inputs)
            torch.accelerator.synchronize(device)
            with torch.profiler.profile(
                activities=[ProfilerActivity.CPU, activity]
            ) as prof:
                runner(*inputs)
                torch.accelerator.synchronize(device)
            trace_path = os.path.join(temp_dir, "trace.json")
            prof.export_chrome_trace(trace_path)
            with open(trace_path) as f:
                events = json.load(f)["traceEvents"]

        _call_site_records(self, prof)
        prefix = "inductor_provenance:"
        records = [
            e
            for e in events
            if e.get("cat") == "cpu_op" and e["name"].startswith(prefix)
        ]
        key_by_id = {
            e["args"]["External id"]: e["name"].removeprefix(prefix) for e in records
        }
        launch_keys = set()
        for launch in (e for e in events if e.get("cat") == "kernel"):
            key = key_by_id.get(launch["args"].get("External id"))
            self.assertIn(key, kernel_info, launch["name"])
            kernel = key.rpartition(":")[0]
            if launch["name"].startswith("triton_"):
                self.assertEqual(kernel, launch["name"].removesuffix(".kd"))
            else:
                self.assertTrue(kernel.startswith("aoti_torch_"), key)
            launch_keys.add(key)
        # Both call sites of the deduplicated sin kernel, plus the GEMM's.
        self.assertEqual(launch_keys, set(kernel_info))
        triton_kernels = [k.rpartition(":")[0] for k in kernel_info if "triton_" in k]
        self.assertEqual(len(triton_kernels), 2)
        self.assertEqual(len(set(triton_kernels)), 1)


class TestProvenanceTracingStackTracesGeneric(TestCase):
    hw_classification = HardwareClassification.GENERIC

    @config.patch(
        {
            "trace.provenance_tracking_level": 1,
            "trace.provenance_profiler_markers": True,
            "profiler_mark_wrapper_call": True,
            "force_disable_caches": True,
        }
    )
    @parametrize("wrapper", ["default", "array_ref", "minimal_array_ref"])
    def test_provenance_profiler_markers_aoti_cpu(self, wrapper):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("scale", torch.randn(8, 16))

            def forward(self, x, y):
                # Two kernels and an extern mm, so one record replaces another.
                # Returning a constant clones it after the last call site.
                return torch.mm(x.sin(), y.t()).relu(), (y * 2).cos(), self.scale

        model = Model()
        inputs = (torch.randn(8, 16), torch.randn(8, 16))
        patches = {
            "aot_inductor.allow_stack_allocation": wrapper != "default",
            "aot_inductor.use_minimal_arrayref_interface": wrapper
            == "minimal_array_ref",
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            with config.patch(patches):
                runner, kernel_info, wrapper_src = _aoti_compile_and_load(
                    self, model, inputs, temp_dir
                )
            self.assertEqual(runner(*inputs), model(*inputs))
            with torch.profiler.profile(activities=[ProfilerActivity.CPU]) as prof:
                runner(*inputs)
        self.assertEqual("get_data_ptr_wrapper(" in wrapper_src, wrapper != "default")
        # One handle per entry point, declared right after the wrapper record.
        decl = "RAIIAtenRecordFunctionHandle call_site_record_;"
        num_entry_points = 2 if wrapper == "minimal_array_ref" else 1
        check = FileCheck()
        for _ in range(num_entry_points):
            check = check.check("record_inductor_wrapper_call_(").check_next(decl)
        check.run(wrapper_src)
        FileCheck().check_count(decl, num_entry_points, exactly=True).run(wrapper_src)
        self.assertTrue(any(k.startswith("aoti_torch_cpu_") for k in kernel_info))
        self.assertGreater(sum(k.startswith("cpp_") for k in kernel_info), 1)
        records = _call_site_records(self, prof)
        self.assertEqual(
            {e.name.removeprefix("inductor_provenance:") for e in records},
            set(kernel_info),
        )
        (clone,) = [e for e in prof.events() if e.name == "aten::clone"]
        self.assertLessEqual(records[-1].time_range.end, clone.time_range.start)

    @config.patch(
        {
            "trace.provenance_tracking_level": 1,
            "trace.provenance_profiler_markers": True,
            "profiler_mark_wrapper_call": True,
            "force_disable_caches": True,
        }
    )
    def test_provenance_profiler_markers_aoti_scatter_and_index_put_fallbacks(self):
        class Model(torch.nn.Module):
            def forward(self, x, index, mask, values):
                # amax and a boolean index force ScatterFallback and IndexPutFallback.
                y = x.sin().scatter_reduce(0, index, x, reduce="amax")
                return torch.ops.aten.index_put(y, [mask], values).cos()

        model = Model()
        inputs = (
            torch.randn(4, 8),
            torch.randint(0, 4, (4, 8)),
            torch.tensor([True, False, True, False]),
            torch.randn(8),
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            runner, kernel_info, _ = _aoti_compile_and_load(
                self, model, inputs, temp_dir
            )
            self.assertEqual(runner(*inputs), model(*inputs))
            with torch.profiler.profile(activities=[ProfilerActivity.CPU]) as prof:
                runner(*inputs)
        records = _call_site_records(self, prof)
        keys = [e.name.removeprefix("inductor_provenance:") for e in records]
        self.assertEqual(set(keys), set(kernel_info))
        # Each fallback gets its own call site between the two fused kernels.
        kernels = [k.rpartition(":")[0] for k in keys]
        self.assertEqual(
            kernels[1:3],
            ["aoti_torch_cpu_scatter_reduce_two_out", "aoti_torch_index_put_out"],
        )
        self.assertTrue(kernels[0].startswith("cpp_"), kernels)
        self.assertTrue(kernels[3].startswith("cpp_"), kernels)
        # The dispatched index_put_ nests in its own record, not the scatter's.
        index_put = next(e for e in prof.events() if e.name == "aten::index_put_")
        (enclosing,) = [
            r
            for r in records
            if r.time_range.start <= index_put.time_range.start
            and index_put.time_range.end <= r.time_range.end
        ]
        self.assertEqual(enclosing.name, f"inductor_provenance:{keys[2]}")

    @torch._inductor.config.patch({"trace.provenance_tracking_level": 2})
    def test_tlparse_kernel_stack_traces_cpu(self):
        model = Model4()
        example_inputs = (
            torch.randn(8, 10),
            torch.randn(10, 20),
            torch.randn(20, 30),
            torch.randn(10, 30),
        )

        expected = {
            "cpp_fused_mul_0:2": [
                "d = a * 3.14",
            ],
            "cpp_fused_gelu_relu_sigmoid_threshold_backward_1:4": [
                "z = torch.nn.functional.gelu(y)",
                "x = self.relu(x)",
                "x = self.sigmoid(x)",
            ],
            "extern_kernels.addmm:1": [
                "x = self.fc1(x)",
            ],
            "extern_kernels.addmm:3": [
                "y = torch.addmm(c, d, b)",
            ],
        }

        compiled = torch.compile(model)
        for _ in range(2):
            torch._dynamo.reset()
            reset_inductor_kernel_provenance_debug_handle()
            with _setup_provenance_capture() as payload_buffer:
                compiled = torch.compile(model)
                compiled(*example_inputs)
                payload_content = payload_buffer.getvalue().strip()
                data = json.loads(payload_content)
                self.assertEqual(set(data.keys()), set(expected.keys()))
                for key, expected_lines in expected.items():
                    actual_lines = [extract_code_line(s) for s in data[key]]
                    self.assertEqual(
                        sorted(actual_lines),
                        sorted(expected_lines),
                        lambda msg: f"{msg}\nMismatch for key: {key}",
                    )

    @torch._inductor.config.patch(
        {
            "trace.provenance_tracking_level": 2,
            "trace.provenance_profiler_markers": True,
        }
    )
    def test_provenance_profiler_markers_cpu(self):
        model = Model4()
        example_inputs = (
            torch.randn(8, 10),
            torch.randn(10, 20),
            torch.randn(20, 30),
            torch.randn(10, 30),
        )
        torch._dynamo.reset()
        reset_inductor_kernel_provenance_debug_handle()
        with _setup_provenance_capture() as payload_buffer:
            compiled = torch.compile(model)
            _, (code,) = run_and_get_code(compiled, *example_inputs)
            handles = set(json.loads(payload_buffer.getvalue().strip()))

        FileCheck().check("[Provenance debug handles] cpp_fused_mul_0:2").check_next(
            "with torch._C._profiler._RecordFunctionFast('inductor_provenance:cpp_fused_mul_0:2'): pass"
        ).run(code)

        with torch.profiler.profile() as prof:
            compiled(*example_inputs)
        prefix = "inductor_provenance:"
        markers = {
            e.name.removeprefix(prefix)
            for e in prof.events()
            if e.name.startswith(prefix)
        }
        self.assertEqual(markers, handles)

    @unittest.skipIf(not torch.autograd.kineto_available(), "Kineto is required")
    @torch._inductor.config.patch(
        {
            "trace.provenance_tracking_level": 2,
            "trace.provenance_profiler_markers": True,
        }
    )
    def test_provenance_profiler_markers_without_python_profiler_cpu(self):
        model = Model4()
        example_inputs = (
            torch.randn(8, 10),
            torch.randn(10, 20),
            torch.randn(20, 30),
            torch.randn(10, 30),
        )
        torch._dynamo.reset()
        reset_inductor_kernel_provenance_debug_handle()
        with _setup_provenance_capture() as payload_buffer:
            compiled = torch.compile(model)
            compiled(*example_inputs)
            handles = set(json.loads(payload_buffer.getvalue().strip()))

        # Like an on-demand (Kineto daemon) session: enable the native profiler
        # with global callbacks and no Python profiler context, so the Python
        # profiler flag stays False.
        profiler_config = ProfilerConfig(
            ProfilerState.KINETO,
            False,
            False,
            False,
            False,
            False,
            _ExperimentalConfig(profile_all_threads=True),
        )
        activities = {ProfilerActivity.CPU}
        _prepare_profiler(profiler_config, activities)
        _enable_profiler(profiler_config, activities)
        try:
            self.assertFalse(torch.autograd.profiler._is_profiler_enabled)
            compiled(*example_inputs)
        finally:
            names = [e.name() for e in _disable_profiler().events()]

        prefix = "inductor_provenance:"
        markers = {n.removeprefix(prefix) for n in names if n.startswith(prefix)}
        self.assertEqual(markers, handles)
        self.assertTrue(any(n.startswith("## Call CompiledFxGraph ") for n in names))

    @torch._inductor.config.patch("trace.provenance_tracking_level", 0)
    def test_no_kernel_information_without_provenance_tracking(self):
        """Test that kernel_information.json is not generated without provenance tracking."""

        class SimpleModel(torch.nn.Module):
            def forward(self, x):
                return x * 2.0

        model = SimpleModel()
        x = torch.randn(4, 8)

        # Compile with AOTI but without provenance tracking
        with tempfile.TemporaryDirectory() as temp_dir:
            ep = torch.export.export(model, (x,), strict=False)
            pt2_file = os.path.join(temp_dir, "model.pt2")
            torch._inductor.aoti_compile_and_package(ep, package_path=pt2_file)

            # Extract and check kernel_information.json was NOT created in the package
            extract_dir = os.path.join(temp_dir, "extracted")
            os.makedirs(extract_dir, exist_ok=True)
            with zipfile.ZipFile(pt2_file, "r") as zip_ref:
                zip_ref.extractall(extract_dir)

            expected_json_path = os.path.join(extract_dir, "kernel_information.json")
            self.assertFalse(
                os.path.exists(expected_json_path),
                "kernel_information.json should not exist in package when provenance tracking is disabled",
            )

    def test_create_kernel_information_json_function(self):
        """Test the create_kernel_information_json function directly."""
        # Test with empty state
        result = create_kernel_information_json()
        self.assertIsInstance(result, dict)
        self.assertEqual(len(result), 0)  # Should be empty with no provenance data

    def test_reset_provenance_globals_preserves_kernel_information_jsons(self):
        kernel_information_jsons = get_kernel_information_jsons()
        previous = dict(kernel_information_jsons)
        kernel_information_jsons.clear()
        kernel_information_jsons["outer"] = {}
        try:
            with reset_provenance_globals():
                self.assertEqual(get_kernel_information_jsons(), {"outer": {}})
                get_kernel_information_jsons()["inner"] = {}
            self.assertEqual(get_kernel_information_jsons(), {"outer": {}, "inner": {}})
        finally:
            get_kernel_information_jsons().clear()
            get_kernel_information_jsons().update(previous)

    @unittest.skipIf(
        IS_MACOS,
        "MacOS generates different debug handles",
    )
    @torch._inductor.config.patch("trace.provenance_tracking_level", 1)
    def test_cpu_extern_kernel(self):
        class Foo(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.conv = torch.nn.Conv2d(16, 33, 3)

            def forward(self, x):
                return self.conv(x)

        model = Foo()
        x = torch.randn(20, 16, 50, 100)
        with _setup_provenance_capture() as payload_buffer:
            reset_inductor_kernel_provenance_debug_handle()
            ep = torch.export.export(model, (x,))
            torch._inductor.aoti_compile_and_package(ep)
            payload_content = payload_buffer.getvalue().strip()
            data = json.loads(payload_content)

            keys = [k.split(":")[0] for k in data]
            self.assertTrue("aoti_torch_cpu_convolution" in keys)

    def test_create_kernel_information_json_with_synthetic_data(self):
        """Test create_kernel_information_json with synthetic globals."""
        import torch._inductor.debug as debug_mod

        with (
            config.patch("trace.provenance_tracking_level", 1),
            reset_provenance_globals(),
        ):
            # Populate globals with known data
            debug_mod._inductor_triton_kernel_to_post_grad_node_info = {
                "triton_poi_fused_add_mul_0:1": ["add", "mul"],
                "aoti_torch_cuda_mm_out:2": ["mm_default"],
                "extern_kernels.addmm:3": ["addmm_default"],
                "custom_backend.mm:4": ["custom_mm_default"],
                "aoti_torch_cuda_add_out:5": ["add_default"],
            }
            debug_mod._inductor_kernel_stack_trace = {
                "triton_poi_fused_add_mul_0:1": ["File test.py, line 10"],
                "aoti_torch_cuda_mm_out:2": ["File test.py, line 20"],
                "extern_kernels.addmm:3": ["File test.py, line 30"],
                "custom_backend.mm:4": ["File test.py, line 40"],
                "aoti_torch_cuda_add_out:5": ["File test.py, line 50"],
            }
            debug_mod._inductor_kernel_module_fqn = {
                "triton_poi_fused_add_mul_0:1": ["block.fc"],
                "aoti_torch_cuda_mm_out:2": ["block.fc", "block.ln"],
            }
            debug_mod._inductor_post_to_pre_grad_nodes = {
                "postToPre": {
                    "add": ["add_1"],
                    "mul": ["mul_1"],
                    "mm_default": ["linear"],
                    "addmm_default": ["addmm"],
                    "custom_mm_default": ["custom_linear"],
                    "add_default": ["prefix_only_add"],
                }
            }
            # Consolidated per-kernel extern info: is_extern flag, explicit
            # semantic key (simulates FP8 bridge), and shape metadata.
            debug_mod._inductor_kernel_extern_info = {
                "aoti_torch_cuda_mm_out:2": debug_mod._KernelExternInfo(
                    is_extern=True,
                    semantic_key="linear_42",
                    shapes={
                        "input_shapes": [[8, 10], [10, 16]],
                        "input_dtypes": ["torch.float32", "torch.float32"],
                        "output_shape": [8, 16],
                        "output_dtype": "torch.float32",
                    },
                ),
                "extern_kernels.addmm:3": debug_mod._KernelExternInfo(is_extern=True),
                "custom_backend.mm:4": debug_mod._KernelExternInfo(is_extern=True),
            }

            result = create_kernel_information_json()

            # Triton pointwise kernel: no extern_semantic_key, no shape metadata.
            k1 = result["triton_poi_fused_add_mul_0:1"]
            self.assertIsNone(k1["extern_semantic_key"])
            self.assertNotIn("input_shapes", k1)

            # Extern kernel with explicit semantic key (FP8 bridge precedence)
            # and merged shape metadata.
            k2 = result["aoti_torch_cuda_mm_out:2"]
            self.assertEqual(k2["extern_semantic_key"], "linear_42")
            self.assertEqual(k2["input_shapes"], [[8, 10], [10, 16]])
            self.assertEqual(k2["output_shape"], [8, 16])
            self.assertEqual(k2["output_dtype"], "torch.float32")

            # Extern kernel with single pre_grad_node fallback semantic key.
            k3 = result["extern_kernels.addmm:3"]
            self.assertEqual(k3["extern_semantic_key"], "addmm")
            self.assertNotIn("input_shapes", k3)

            # Extern fallback comes from explicit tracking, not kernel-name prefixes.
            k4 = result["custom_backend.mm:4"]
            self.assertEqual(k4["extern_semantic_key"], "custom_linear")

            k5 = result["aoti_torch_cuda_add_out:5"]
            self.assertIsNone(k5["extern_semantic_key"])

            # A fused kernel can span origins naming different modules; a
            # kernel absent from the global gets the default, not a missing key.
            self.assertEqual(k1["module_fqns"], ["block.fc"])
            self.assertEqual(k2["module_fqns"], ["block.fc", "block.ln"])
            self.assertEqual(k3["module_fqns"], [])

    def test_alias_kernel_provenance_copies_module_and_weight_fqns(self):
        import torch._inductor.debug as debug_mod

        with reset_provenance_globals():
            debug_mod._inductor_kernel_module_fqn = {"orig:1": ["block.fc"]}
            debug_mod._inductor_kernel_weight_fqn = {"orig:1": ["block.fc.weight"]}

            alias_kernel_provenance("orig:1", "alias:1")
            self.assertEqual(
                debug_mod._inductor_kernel_module_fqn["alias:1"], ["block.fc"]
            )
            self.assertEqual(
                debug_mod._inductor_kernel_weight_fqn["alias:1"], ["block.fc.weight"]
            )

            # A kernel with no recorded FQN must not gain an empty entry.
            alias_kernel_provenance("absent:1", "absent_alias:1")
            self.assertNotIn("absent_alias:1", debug_mod._inductor_kernel_module_fqn)

    def test_extern_semantic_key_extracted_from_origin_node_meta(self):
        """extern_semantic_key stamped on origin_node.meta (e.g. by the FP8
        lowering pass) is extracted into the provenance globals and JSON."""
        import torch._inductor.debug as debug_mod
        import torch._inductor.ir as ir_mod

        class FakeOriginNode:
            def __init__(self, name, meta) -> None:
                self.name = name
                self.meta = meta

        class FakeExternKernel(ir_mod.ExternKernel):
            def __init__(self, origin_node) -> None:
                self.inputs = []
                self.origin_node = origin_node
                self.origins = []

            def has_tensor_output(self):
                return False

            def get_stack_traces(self):
                return []

            def get_reads(self):
                return ()

        with (
            config.patch("trace.provenance_tracking_level", 1),
            reset_provenance_globals(),
        ):
            extern = FakeExternKernel(
                FakeOriginNode("linear", {"extern_semantic_key": "my_fp8_key"})
            )
            handle = set_kernel_post_grad_provenance_tracing(
                extern, "aoti_torch_cuda_mm_out", is_extern=True
            )
            kernel_name = f"aoti_torch_cuda_mm_out:{handle}"
            info = debug_mod._inductor_kernel_extern_info[kernel_name]
            self.assertTrue(info.is_extern)
            self.assertEqual(info.semantic_key, "my_fp8_key")

            result = create_kernel_information_json()
            self.assertEqual(result[kernel_name]["extern_semantic_key"], "my_fp8_key")

    def test_extern_kernel_metadata_accepts_tensor_like_ir_inputs(self):
        import torch._inductor.ir as ir_mod

        class FakeTensorIRNode(ir_mod.IRNode):
            def __init__(self, size, dtype) -> None:
                self._size = size
                self._dtype = dtype

            def has_tensor_output(self):
                return True

            def maybe_get_size(self):
                return self._size

            def maybe_get_dtype(self):
                return self._dtype

        class FakeNonTensorIRNode(ir_mod.IRNode):
            def has_tensor_output(self):
                return False

        class FakeExternKernel(ir_mod.ExternKernel):
            def __init__(self, inputs, output_size=None, output_dtype=None) -> None:
                self.inputs = inputs
                self.origin_node = None
                self.origins = []
                self._output_size = output_size
                self._output_dtype = output_dtype

            def has_tensor_output(self):
                return self._output_size is not None

            def maybe_get_size(self):
                return self._output_size

            def maybe_get_dtype(self):
                return self._output_dtype

            def get_stack_traces(self):
                return ["File fake.py, line 1"]

            def get_reads(self):
                return ()

        with (
            config.patch("trace.provenance_tracking_level", 1),
            reset_provenance_globals(),
        ):
            extern = FakeExternKernel(
                [
                    FakeTensorIRNode([2, 4], torch.float32),
                    [FakeTensorIRNode([3, "s0"], torch.bfloat16)],
                    FakeNonTensorIRNode(),
                ],
                output_size=[2, "s0"],
                output_dtype=torch.float16,
            )
            handle = set_kernel_post_grad_provenance_tracing(
                extern, "custom_backend.mm", is_extern=True
            )
            self.assertEqual(handle, 1)

            non_tensor_output = FakeExternKernel(
                [FakeTensorIRNode([7], torch.int64)],
            )
            handle = set_kernel_post_grad_provenance_tracing(
                non_tensor_output, "custom_backend.multi", is_extern=True
            )
            self.assertEqual(handle, 2)

            result = create_kernel_information_json()

            metadata = result["custom_backend.mm:1"]
            self.assertEqual(metadata["input_shapes"], [[2, 4], [3, "s0"]])
            self.assertEqual(
                metadata["input_dtypes"], ["torch.float32", "torch.bfloat16"]
            )
            self.assertEqual(metadata["output_shape"], [2, "s0"])
            self.assertEqual(metadata["output_dtype"], "torch.float16")

            non_tensor_output_metadata = result["custom_backend.multi:2"]
            self.assertEqual(non_tensor_output_metadata["input_shapes"], [[7]])
            self.assertEqual(
                non_tensor_output_metadata["input_dtypes"], ["torch.int64"]
            )
            self.assertNotIn("output_shape", non_tensor_output_metadata)
            self.assertNotIn("output_dtype", non_tensor_output_metadata)


instantiate_parametrized_tests(TestProvenanceTracingStackTracesGeneric)


class ProvenanceTracingKernelContextTemplate:
    def test_jit_inductor_with_flag(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.fc1 = torch.nn.Linear(10, 16)
                self.relu = torch.nn.ReLU()
                self.sigmoid = torch.nn.Sigmoid()

            def forward(self, x, a, b, c):
                x = self.fc1(x)
                x = self.relu(x)
                x = self.sigmoid(x)
                d = a * 3.14
                y = torch.addmm(c, d, b)
                z = torch.nn.functional.gelu(y)
                return x, z

        model = Model().to(self.device)
        x = torch.randn(8, 10).to(self.device)
        a = torch.randn(10, 20).to(self.device)
        b = torch.randn(20, 30).to(self.device)
        if self.device == "cpu":
            c = torch.randn(10, 30).to(self.device)
        else:
            c = _bias_like_addmm_input(self.device)
        example_inputs = (x, a, b, c)

        with config.patch(
            {
                "cpp.enable_kernel_profile": True,
            }
        ):
            torch.compile(model)(*example_inputs)

    @unittest.skipIf(sys.platform == "darwin", "Different kernel names on MacOS")
    @config.patch("shape_padding", False)
    def test_aoti_python_stack_traces(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.fc1 = torch.nn.Linear(10, 16)
                self.relu = torch.nn.ReLU()
                self.sigmoid = torch.nn.Sigmoid()

            def forward(self, x, a, b, c):
                x = self.fc1(x)
                x = self.relu(x)
                x = self.sigmoid(x)
                d = a * 3.14
                y = torch.addmm(c, d, b)
                z = torch.nn.functional.gelu(y)
                return x, z

        x = torch.randn(8, 10).to(self.device)
        a = torch.randn(10, 20).to(self.device)
        b = torch.randn(20, 30).to(self.device)
        if self.device == "cpu":
            c = torch.randn(10, 30).to(self.device)
        else:
            c = _bias_like_addmm_input(self.device)
        example_inputs = (x, a, b, c)
        model = Model().to(self.device)

        ep = torch.export.export(model, example_inputs)
        _, code = run_and_get_cpp_code(torch._inductor.aoti_compile_and_package, ep)

        self.assertTrue("KernelContextGuard" not in code)
        FileCheck().check_not(
            "#include <torch/csrc/inductor/aoti_runtime/kernel_context_tls.h>"
        ).check_not("thread_local KernelContext* tls_kernel_context = nullptr;").run(
            code
        )

        with config.patch(
            {
                "trace.provenance_tracking_level": 1,
                "cpp.enable_kernel_profile": True,
                "cpp.enable_kernel_context_guard": False,
            }
        ):
            package_path, code = run_and_get_cpp_code(
                torch._inductor.aoti_compile_and_package, ep
            )

            FileCheck().check_not(
                "#include <torch/csrc/inductor/aoti_runtime/kernel_context_tls.h>"
            ).check_not(
                "thread_local KernelContext* tls_kernel_context = nullptr;"
            ).check_not("KernelContextGuard").run(code)

            compiled_model = torch._inductor.aoti_load_package(package_path)
            result = compiled_model(*example_inputs)
            self.assertEqual(result, model(*example_inputs))

        with config.patch(
            {
                "trace.provenance_tracking_level": 1,
                "cpp.enable_kernel_profile": True,
                "cpp.enable_kernel_context_guard": True,
            }
        ):
            package_path, code = run_and_get_cpp_code(
                torch._inductor.aoti_compile_and_package, ep
            )

            FileCheck().check(
                "#include <torch/csrc/inductor/aoti_runtime/kernel_context_tls.h>"
            ).check("thread_local KernelContext* tls_kernel_context = nullptr;").run(
                code
            )

            if self.device == "cuda" or self.device == "xpu":
                device_type = torch.accelerator.current_accelerator().type
                FileCheck().check(
                    f"""KernelContextGuard _ctx("aoti_torch_{device_type}_mm_out", R"("""
                ).check(
                    f"AOTI_TORCH_ERROR_CODE_CHECK(aoti_torch_{device_type}_mm_out("
                ).check(
                    """KernelContextGuard _ctx("triton_poi_fused_addmm_relu_sigmoid_0", R"("""
                ).check("call_triton_poi_fused_addmm_relu_sigmoid_0(").check(
                    """KernelContextGuard _ctx("triton_poi_fused_mul_1", R"("""
                ).check("call_triton_poi_fused_mul_1(").check(
                    f"""KernelContextGuard _ctx("aoti_torch_{device_type}_mm_out", R"""
                ).check(
                    f"AOTI_TORCH_ERROR_CODE_CHECK(aoti_torch_{device_type}_mm_out("
                ).check(
                    """ KernelContextGuard _ctx("triton_poi_fused_addmm_gelu_2", R"("""
                ).check("call_triton_poi_fused_addmm_gelu_2(").run(code)
            else:
                FileCheck().check(
                    """KernelContextGuard _ctx("aoti_torch_cpu_addmm_out", R"("""
                ).check("AOTI_TORCH_ERROR_CODE_CHECK(aoti_torch_cpu_addmm_out(").check(
                    """KernelContextGuard _ctx("cpp_fused_mul_relu_sigmoid_0", R"("""
                ).check("cpp_fused_mul_relu_sigmoid_0(").check(
                    """KernelContextGuard _ctx("aoti_torch_cpu_addmm_out", R"("""
                ).check("AOTI_TORCH_ERROR_CODE_CHECK(aoti_torch_cpu_addmm_out(").check(
                    """ KernelContextGuard _ctx("cpp_fused_gelu_1", R"("""
                ).check("cpp_fused_gelu_1(").run(code)

            compiled_model = torch._inductor.aoti_load_package(package_path)
            result = compiled_model(*example_inputs)
            self.assertEqual(result, model(*example_inputs))


class TestProvenanceTracingKernelContextCpu(TestCase):
    device = "cpu"


copy_tests(
    ProvenanceTracingKernelContextTemplate,
    TestProvenanceTracingKernelContextCpu,
    "cpu",
)


@unittest.skipIf(sys.platform == "darwin", "No CUDA on MacOS")
@unittest.skipIf(
    not torch.cuda.is_available() and not torch.xpu.is_available(), "No CUDA and no XPU"
)
class TestProvenanceTracingKernelContextGpu(TestCase):
    device = GPU_TYPE


copy_tests(
    ProvenanceTracingKernelContextTemplate,
    TestProvenanceTracingKernelContextGpu,
    GPU_TYPE,
)


class TestProvenanceTracingModuleFqn(TestCase):
    """Per-kernel `nn.Module` FQN. `pre_grad_nodes` covers the forward only;
    reading the stack off the node resolves the backward too."""

    def _node(self, **meta):
        graph = torch.fx.Graph()
        node = graph.placeholder("x")
        node.meta.update(meta)
        return node

    def _stack(self, fqn):
        return {"a": (fqn, torch.nn.Linear)}

    def _fqn(self, name):
        return innermost_module_fqn(self._node(nn_module_stack=self._stack(name)))

    def test_only_the_self_frame_root_is_dropped(self):
        for name, expected in (
            # `L['self']` is the compiled module itself: it names no component,
            # and dropping it is what makes these join with export's FQNs.
            ("L['self'].block.fc", "block.fc"),
            ("L['self']", None),
            # `._modules['x']` is already rewritten to `.x` by dynamo, but the
            # subscripted form still reaches here from older graphs.
            ("L['self'].layers.0.attn", "layers.0.attn"),
            ("L['self']._modules['layers']['0']", "layers.0"),
            # Any other root is a frame variable that is not the model root.
            # It is kept, because dropping it merges distinct modules.
            ("L['mod'].block", "mod.block"),
            ('G["model"].block.fc', "model.block.fc"),
            ("G['model']", "model"),
            # Export form: no frame root to drop.
            ("block.fc", "block.fc"),
            ("", None),
        ):
            self.assertEqual(self._fqn(name), expected, name)

    def test_sibling_modules_in_one_frame_stay_distinct(self):
        """A compiled `def f(enc, dec, x)` names each submodule off its own
        frame variable; collapsing the root would make both of these `fc`."""
        self.assertEqual(self._fqn("L['enc'].fc"), "enc.fc")
        self.assertEqual(self._fqn("L['dec'].fc"), "dec.fc")

    def test_clean_stack_name_contract(self):
        """`_clean_stack_name` is shared with `make_graph_view`, so pin it
        directly rather than only through `innermost_module_fqn`, which maps
        the root's empty name to None and hides it."""
        from torch._inductor.fx_passes.graph_view import _clean_stack_name

        for name, expected in (
            # The docstring example, unchanged.
            (
                "L['self']._modules['layers']['0']._modules['attention']",
                "layers.0.attention",
            ),
            # Only the root is empty; every other name keeps its full path.
            ("L['self']", ""),
            ("L['self'].block.fc", "block.fc"),
            ("L['enc'].fc", "enc.fc"),
            ('G["model"].block', "model.block"),
            ("L['self']._modules_cache.0", "_modules_cache.0"),
            (
                "L['self'].layers.0.__dict__['_modules']['_checkpoint_wrapped_module'].fc",
                "layers.0._checkpoint_wrapped_module.fc",
            ),
            ("block.fc", "block.fc"),
            ("", ""),
        ):
            self.assertEqual(_clean_stack_name(name), expected, name)

    def test_innermost_entry_wins(self):
        node = self._node(
            nn_module_stack={
                "a": ("L['self'].block", torch.nn.Module),
                "b": ("L['self'].block.fc", torch.nn.Linear),
            }
        )
        self.assertEqual(innermost_module_fqn(node), "block.fc")

    def test_backward_node_uses_the_forward_stack(self):
        node = self._node(fwd_nn_module_stack=self._stack("L['self'].block.fc"))
        self.assertEqual(innermost_module_fqn(node), "block.fc")

    def test_node_under_no_module(self):
        self.assertIsNone(innermost_module_fqn(self._node()))

    def test_a_missing_or_non_mapping_stack_yields_none(self):
        for stack in ("", {}, None, []):
            self.assertIsNone(
                innermost_module_fqn(self._node(nn_module_stack=stack)), stack
            )

    def test_origins_are_collected_and_deduped(self):
        nodes = [
            self._node(nn_module_stack=self._stack(f"L['self'].{fqn}"))
            for fqn in ("block.fc", "block.ln", "block.fc")
        ]
        # Plus one owned by nothing, which must not contribute an empty id.
        nodes.append(self._node())
        self.assertEqual(list(owning_module_fqns(nodes)), ["block.fc", "block.ln"])

    @torch._inductor.config.patch(
        {
            "trace.provenance_tracking_level": 1,
            "trace.provenance_tracking_to_timeline": True,
        }
    )
    def test_forward_and_backward_kernels_both_carry_an_fqn(self):
        class Inner(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.fc = torch.nn.Linear(16, 16)

            def forward(self, x):
                return torch.nn.functional.relu(self.fc(x))

        class Outer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.block = Inner()
                # A ModuleList so the indexed form is exercised for real
                # rather than assumed from reading dynamo's source rewrite.
                self.layers = torch.nn.ModuleList(
                    [torch.nn.Linear(16, 16) for _ in range(2)]
                )

            def forward(self, x):
                x = self.block(x)
                for layer in self.layers:
                    x = layer(x)
                return (x * 2.0).sum()

        # `reset_provenance_globals` deliberately leaves this global alone, and
        # `compile_fx` writes a key only when it is absent while
        # `torch._dynamo.reset()` restarts compile ids. Without clearing it, a
        # pre-existing entry would be read back here as this run's, and this
        # run's entries would carry over into later tests.
        kernel_information_jsons = get_kernel_information_jsons()
        previous = dict(kernel_information_jsons)
        kernel_information_jsons.clear()
        try:
            torch._dynamo.reset()
            model = Outer()
            x = torch.randn(8, 16, requires_grad=True)
            with reset_provenance_globals():
                torch.compile(model, backend="inductor")(x).backward()
                per_graph = dict(kernel_information_jsons)
        finally:
            kernel_information_jsons.clear()
            kernel_information_jsons.update(previous)

        # The key is `str((region, is_backward))`; read the flag rather than
        # matching on the rendered string.
        kernels: dict[bool, dict[str, list[str]]] = {False: {}, True: {}}
        for key, records in per_graph.items():
            is_backward = ast.literal_eval(key)[1]
            for name, record in records.items():
                kernels[is_backward][name] = record["module_fqns"]
        self.assertTrue(kernels[False], f"no forward graph in {list(per_graph)}")
        self.assertTrue(kernels[True], f"no backward graph in {list(per_graph)}")

        # `block` is `Inner` itself, which owns the functional relu called
        # directly in its forward; the rest are its submodules.
        modules = {"block", "block.fc", "layers.0", "layers.1"}
        for is_backward, by_kernel in kernels.items():
            direction = "backward" if is_backward else "forward"
            owned = {name: fqns for name, fqns in by_kernel.items() if fqns}
            self.assertTrue(owned, f"no module_fqns on any {direction} kernel")
            # `block.fc`, not `L['self'].block.fc`: no frame root may survive,
            # and nothing may be named that is not a module of this model.
            self.assertEqual(
                {fqn for fqns in owned.values() for fqn in fqns} - modules,
                set(),
                f"{direction}: {owned}",
            )

        # Per kernel, not pooled across the direction: each Linear's addmm must
        # name exactly its own module. Tagging every kernel with every module,
        # or ignoring the extern `origin_node`-over-`origins` preference, fails
        # here but would pass a pooled check.
        addmm = {
            name: fqns
            for name, fqns in kernels[False].items()
            if name.startswith("extern_kernels.addmm")
        }
        self.assertEqual(
            sorted(addmm.values()),
            [["block.fc"], ["layers.0"], ["layers.1"]],
            addmm,
        )

        # `(x * 2.0).sum()` is written directly in `Outer.forward`, so it is
        # owned by the compiled module itself, which names no component.
        self.assertTrue(
            [fqns for fqns in kernels[False].values() if fqns == []],
            f"expected a root-owned forward kernel: {kernels[False]}",
        )

    @requires_gpu_and_triton
    @config.patch({"trace.provenance_tracking_level": 1, "force_disable_caches": True})
    @parametrize("constant_folding", [False, True])
    def test_aoti_weight_fqns_name_the_owning_module(self, constant_folding):
        class Block(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.fc1 = torch.nn.Linear(64, 128)
                self.fc2 = torch.nn.Linear(128, 32)
                self.register_buffer("scale", torch.full((32,), 2.0))

            def forward(self, x):
                # A tensor created in forward is lifted to `_tensor_constant0`.
                offset = torch.tensor([float(i) for i in range(32)], device=x.device)
                y = self.fc2(torch.relu(self.fc1(x)) * 2.0) * self.scale
                return (y + offset).sigmoid()

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.block = Block()

            def forward(self, x):
                return self.block(x)

        model = Model().to(GPU_TYPE)
        inputs = (torch.randn(16, 64, device=GPU_TYPE),)
        with tempfile.TemporaryDirectory() as temp_dir:
            ep = torch.export.export(model, inputs, strict=False)
            pt2_file = os.path.join(temp_dir, "model.pt2")
            with config.patch(
                {"aot_inductor.use_runtime_constant_folding": constant_folding}
            ):
                torch._inductor.aoti_compile_and_package(ep, package_path=pt2_file)
            with zipfile.ZipFile(pt2_file) as zf:
                name = next(
                    n for n in zf.namelist() if n.endswith("/kernel_information.json")
                )
                kernel_info = json.loads(zf.read(name))

        weight_owner = {
            fqn: data["module_fqns"]
            for data in kernel_info.values()
            for fqn in data["weight_fqns"]
        }
        # Only the model's own parameters and buffers, never lifted or folded
        # constants.
        self.assertLessEqual(weight_owner.keys(), model.state_dict().keys())
        self.assertEqual(weight_owner["block.scale"], ["block", "block.fc2"])
        # Folding pre-transposes the GEMM weights into folded constants.
        if not constant_folding:
            for layer in ("block.fc1", "block.fc2"):
                self.assertEqual(weight_owner[f"{layer}.weight"], [layer])

    @config.patch(
        {
            "freezing": True,
            "trace.provenance_tracking_level": 1,
            "trace.provenance_tracking_to_timeline": True,
            "force_disable_caches": True,
        }
    )
    def test_frozen_params_are_not_reported_as_weight_fqns(self):
        # Freezing renames parameters to `_frozen_paramN`, which name nothing
        # in the model.
        model = torch.nn.Sequential(torch.nn.Linear(16, 16), torch.nn.ReLU())
        kernel_information_jsons = get_kernel_information_jsons()
        previous = dict(kernel_information_jsons)
        kernel_information_jsons.clear()
        try:
            torch._dynamo.reset()
            with torch.no_grad(), reset_provenance_globals():
                torch.compile(model)(torch.randn(8, 16))
                per_graph = dict(kernel_information_jsons)
        finally:
            kernel_information_jsons.clear()
            kernel_information_jsons.update(previous)

        records = [r for records in per_graph.values() for r in records.values()]
        self.assertTrue(records)
        self.assertEqual([r["weight_fqns"] for r in records if r["weight_fqns"]], [])


instantiate_device_type_tests(
    TestProvenanceTracingStackTracesDevice, globals(), except_for="cpu", allow_xpu=True
)
instantiate_parametrized_tests(TestProvenanceTracingModuleFqn)


if __name__ == "__main__":
    run_tests()
