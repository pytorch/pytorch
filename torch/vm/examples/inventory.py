"""What this build of torch.vm has: the names the skill and its reference pages mention, the stock schedule, and
two of the names that are declared and not implemented.

Run on the CPU. Prints one line per name: yes | no.
"""

import importlib

import torch


__all__: list[str] = []


vm = torch.vm


if __name__ == "__main__":

    def has(path):
        module, _, name = path.rpartition(".")
        try:
            return "yes" if hasattr(importlib.import_module(module), name) else "no"
        except ImportError as e:
            return f"no ({type(e).__name__})"

    NAMES = [
        "torch.vm.DEFAULT_PASSES", "torch.vm.FAST", "torch.vm.passes.Effects", "torch.vm.passes.Inductor", "torch.vm.passes.static_parameters",
        "torch.vm.passes.Autograd", "torch.vm.passes.Partition", "torch.vm.passes.Skip", "torch.vm.passes.Elide",
        "torch.vm.swap", "torch.vm.swap_checked", "torch.vm.Kernel", "torch.vm.note", "torch.vm.tolerance", "torch.vm.lower_to",
        "torch.vm.Unwritten", "torch.vm.keep_unwritten", "torch.vm.cudnn_fused.fuse_convolutions", "torch.vm.cudnn_fused.cascade_pools",
        "torch.vm.kernels.fuse_attention", "torch.vm.kernels.fuse_linears",
        "torch.vm.hints.HINTS", "torch.vm.SKILL",
    ]  # fmt: skip
    for path in NAMES:
        print(f"{path}: {has(path)}")
    for name in (
        "writes",
        "take_write",
        "leave_write",
        "merge_across",
        "merge_blocks",
        "split",
    ):
        print(f"vm.Cfg.{name}: {'yes' if hasattr(vm.Cfg, name) else 'no'}")
    for name, call in (
        ("compile_now", lambda: vm.compile_now(len, types={})),
        ("effect", lambda: vm.effect(len)),
    ):
        try:
            call()
            print(f"vm.{name}: implemented")
        except NotImplementedError as e:
            print(f"vm.{name}: NotImplementedError: {e}")
    regions, pure, cold = (
        vm.passes.Regions(),
        vm.passes.PureCalls(),
        vm.passes.BypassCold(),
    )
    print(
        f"the stock schedule: regions are traced from call {regions.at} (types observed over the {regions.observe} calls before), after {pure.rounds} purity rounds; code without regions runs on CPython from call {cold.at}; a place holds {regions.variants} variants per key and {regions.keys} keys"
    )
