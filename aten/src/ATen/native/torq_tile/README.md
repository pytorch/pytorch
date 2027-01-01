# torq-tile GEMM backend

Build RISC-V Linux PyTorch with `USE_TORQ_TILE=1` and a compiler supporting the
ISA set in `cmake/External/torq_tile.cmake`. The unmodified submodule is built
as a static library; only its adapter receives the extended ISA flags.

The initial integration accelerates FP16 `torch.mm` with FP32 accumulation.
Other dtypes and GEMM parameters use the existing CPUBlas implementation.
Runtime detection checks Vector policy and required ISA before any kernel call.
Set `TORCH_TORQ_TILE=0` before starting the process to disable this dispatch.

The torq-tile tests are skipped by default. They have been verified on a native
RISC-V runner in Ruyi CI. To run them on a compatible board, use

```bash
PYTORCH_TEST_WITH_TORQ_TILE=1 python test/test_torq_tile.py
```
