All files living in this directory are written with the assumption that MKL is available,
which means that these code are not guarded by `#if AT_MKL_ENABLED()`. Therefore, whenever
you need to use definitions from here, please guard the `#include<ATen/mkl/*.h>` and
definition usages with `#if AT_MKL_ENABLED()` macro, e.g. [SpectralOps.cpp](../native/mkl/SpectralOps.cpp).

### CPU RNG state

The serialized MT19937 array stores each 32-bit word in a 64-bit slot. Old
writers zero the high halves; old readers discard them. After the first MKL
reservation, the high halves of slots 0–3 store a format tag (`0x4d4b4c01`),
the Philox seed, and the high and low words of the reserved offset. The low
halves remain the original MT19937 words. Readers also accept the experimental
format with a 16-byte seed/offset trailer. No VSL stream is created by loading
or cloning a checkpoint.

Sampling reserves a range under the generator mutex before workers create
their VSL streams. Invalid offsets and reservation overflow leave the generator
unchanged. If a worker cannot create or position its stream, or sampling fails,
the exception propagates and the reservation remains consumed. Rewinding it
could reuse values already reserved by a concurrent call.
