"""What a kernel of your own is made and launched with: the calls the
kernels of ``torch.vm.kernels`` are built on, under a public name. The kit's
``NAME_kernel.py`` (``python -m torch.vm kit NAME``) uses them.

  ``compiled(source, name)``   the kernel ``name`` of CUDA ``source``,
                               compiled by NVRTC on the current device;
                               ``KernelError`` where it cannot be made
  ``launch(made, blocks, threads, pointers, ints, floats, shared=0)``
                               one launch on the current stream; the
                               kernel's parameters are its pointers, then
                               its ints, then its floats
  ``address(t)``               where the first element of ``t`` is

A kernel keeps what ``compiled`` gave (per device) and nothing of a tensor:
it is handed every tensor at every call and reads it where it is.
"""

from torch.vm._cudnn import address, compiled, KernelError, launch


__all__ = ["KernelError", "address", "compiled", "launch"]
