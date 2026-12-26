import operator

import torch
from torch.testing._internal.common_utils import TestCase


def _precompile_pair(fn, *args, **kwargs):
    from torch._precompile import PrecompiledModule

    compiled = PrecompiledModule(fn, **kwargs)
    compiled._compile(args)
    python_code = compiled.to_python_code()
    return python_code, compiled.to_cache_bytes(python_code)


def _load_pair(python_code, cache):
    return torch._precompile._runnable_from_pair(python_code, cache)


class TestPrecompileModuleSerialization(TestCase):
    def test_importable_module_global_survives_graph_break(self):
        def fn(x):
            torch._dynamo.graph_break()
            return operator.add(x, torch.ones_like(x))

        code, cache = _precompile_pair(fn, torch.randn(3), backend="eager")
        self.assertEqual(
            _load_pair(code, cache)(torch.zeros(3)), torch.ones(3)
        )
