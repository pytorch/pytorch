"""torch.vm.examples: one small program per statement of the torch.vm skill (``python -m torch.vm`` prints it).

    python -m torch.vm.examples.NAME [MODE]     one example; it prints what the skill's sentence says
    python -m torch.vm.examples [--out FILE]    all of them, each in a process of its own (see __main__.py)
    python -m torch.vm.examples.check_claims    runs all and compares with OUTPUT.txt, this release's record

Every example needs an installed torch and nothing else: the models are built in the examples, on the CPU.
Lines that begin with "~" are timings of the machine they ran on; check_claims does not compare them.
"""

__all__: list[str] = []
