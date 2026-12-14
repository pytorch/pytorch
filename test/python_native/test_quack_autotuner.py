# Owner(s): ["module: dsl-native-ops"]

import importlib.util
import os
import sys
import tempfile
import types
from pathlib import Path
from unittest import mock

from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    TestCase,
)


AUTOTUNER_PATH = (
    Path(__file__).resolve().parents[2] / "torch" / "_vendor" / "quack" / "autotuner.py"
)


@instantiate_parametrized_tests
class TestQuackAutotunerCache(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def setUp(self):
        super().setUp()
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.cache_root = Path(directory.name)

        # Isolate the source import from package initializers and GPU dependencies.
        modules = {}
        for name in (
            "torch",
            "torch._vendor",
            "torch._vendor.quack",
            "torch._vendor.quack.bench",
            "torch._vendor.quack.bench.bench_utils",
            "torch._vendor.quack.cache",
        ):
            modules[name] = types.ModuleType(name)
        modules["torch"].Tensor = type("Tensor", (), {})
        modules["torch"].compiler = types.SimpleNamespace(disable=lambda fn: fn)
        modules["torch._vendor.quack"].__version__ = "test"
        modules["torch._vendor.quack.cache"].get_cache_dir = lambda: str(
            self.cache_root
        )
        bench = modules["torch._vendor.quack.bench.bench_utils"]
        bench._bench_cuda_graph_l2_rotate = None
        bench._clone_l2_rotate_inputs = None
        bench._pick_l2_rotate_count = None
        modules["triton"] = None
        name = "torch._vendor.quack.autotuner"
        spec = importlib.util.spec_from_file_location(name, AUTOTUNER_PATH)
        self.autotuner = importlib.util.module_from_spec(spec)
        with mock.patch.dict(sys.modules, modules):
            spec.loader.exec_module(self.autotuner)

    def test_custom_benchmark_without_triton(self):
        def bench(fn, **kwargs):
            return fn()

        tuner = self.autotuner.Autotuner(lambda: None, [], [], do_bench=bench)
        with mock.patch.dict(sys.modules, {"triton": None}):
            self.assertEqual(tuner.do_bench(lambda: "bench ran"), "bench ran")

    @parametrize(
        "data",
        ["new tuning results", b"\x00new binary results"],
        name_fn=lambda data: "binary" if isinstance(data, bytes) else "text",
    )
    def test_atomic_cache_io(self, data):
        manager = self.autotuner.FileCacheManager("key")
        filename = "tuning.json"
        path = self.cache_root / "key" / filename
        self.assertIsNone(manager.get_file(filename))
        manager.put("previous", filename, binary=False)
        expected = data if isinstance(data, bytes) else data.encode()
        previous = b"previous"
        sources = []
        replace = os.replace

        def publish(source, destination):
            nonlocal previous
            source, destination = Path(source), Path(destination)
            self.assertEqual(destination, path)
            self.assertEqual(source.parent, path.parent)
            self.assertEqual(source.read_bytes(), expected)
            self.assertEqual(destination.read_bytes(), previous)
            sources.append(source)
            replace(source, destination)
            previous = expected

        with mock.patch.object(self.autotuner.os, "replace", side_effect=publish):
            manager.put(data, filename)
            manager.put(data, filename)
        self.assertEqual(manager.get_file(filename), str(path))
        self.assertEqual(path.read_bytes(), expected)
        self.assertEqual(len(set(sources)), 2)
        self.assertEqual(list(path.parent.glob("*.tmp.*")), [])


if __name__ == "__main__":
    run_tests()
