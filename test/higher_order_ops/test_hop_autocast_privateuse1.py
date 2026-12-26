# Owner(s): ["module: higher order operators"]

"""Regression test: HOPs must fall through DispatchKey.AutocastPrivateUse1.

torch/_ops.py::_HIGHER_ORDER_OP_DEFAULT_FALLTHROUGH_DISPATCH_KEYS lists the autocast
keys a HigherOrderOperator must ignore, but AutocastPrivateUse1 was missing. HOPs have
no C++ backend fallback, so on any PrivateUse1 backend every HOP raised
NotImplementedError inside torch.autocast().

No accelerator is required: the dispatch key is injected with _ForceDispatchKeyGuard,
and the probe HOP implementation performs no ATen op (it only reports that it ran), so
this test also passes on a CPU-only build.
"""

import torch
from torch._C import DispatchKey, DispatchKeySet
from torch._ops import HigherOrderOperator
from torch.testing._internal.common_utils import run_tests, TestCase

SENTINEL = object()


class TestHopAutocastPrivateUse1(TestCase):
    def _make_hop(self):
        class ProbeHop(HigherOrderOperator):
            def __call__(self, x):
                return super().__call__(x)

        hop = ProbeHop("test_hop_autocast_privateuse1_probe")

        @hop.py_impl(DispatchKey.CompositeExplicitAutograd)
        def _impl(x):
            return SENTINEL

        # Scaffolding: a HOP with only a CompositeExplicitAutograd kernel must also
        # fall through the Autograd keys (torch's own Triton HOPs do the same).
        hop.fallthrough(DispatchKey.AutogradCPU)
        hop.fallthrough(DispatchKey.AutogradPrivateUse1)
        return hop

    def test_key_is_default_fallthrough(self):
        from torch._ops import (
            _HIGHER_ORDER_OP_DEFAULT_FALLTHROUGH_DISPATCH_KEYS as default_keys,
        )

        self.assertIn(DispatchKey.AutocastPrivateUse1, default_keys)

    def test_new_hop_falls_through_the_key(self):
        hop = self._make_hop()
        self.assertFalse(hop.non_fallthrough_keys.has(DispatchKey.AutocastPrivateUse1))

    def test_dispatch_under_privateuse1_autocast(self):
        hop = self._make_hop()
        x = torch.ones(2)

        key_set = DispatchKeySet(DispatchKey.AutocastPrivateUse1)
        include = torch._C._dispatch_tls_local_include_set() | key_set
        exclude = torch._C._dispatch_tls_local_exclude_set() - key_set
        with torch._C._ForceDispatchKeyGuard(include, exclude):
            self.assertIs(hop(x), SENTINEL)


if __name__ == "__main__":
    run_tests()
