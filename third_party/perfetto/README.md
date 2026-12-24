# Perfetto C++ Tracing SDK (vendored amalgamation)

This directory vendors the Perfetto C++ Tracing SDK *amalgamation* -- the two
self-contained files `sdk/perfetto.h` and `sdk/perfetto.cc`. Both Kineto's
Perfetto trace logger (`torch/csrc/profiler/kineto/libkineto/src/output_perfetto.cpp`)
and Cuspy's native `.pftrace` encoder (`torch/csrc/profiler/cuspy/cuspy_pftrace.cpp`)
use this shared `perfetto_sdk` CMake target to emit Perfetto traces.

Only the amalgamation is vendored, not the full Perfetto source tree: the
amalgamation is designed to be self-contained (requires only a C++17 standard
library), and as of v48 Perfetto no longer checks the amalgamation into its git
tree, so a submodule would pull ~100k files the build never compiles.

## Version

- Perfetto **v60.0** (`PERFETTO_VERSION_STRING() == "v60.0-94182a3dc"`,
  upstream commit `94182a3dcb832f85f16f14f5788e9e93e4b5425e`).

## Updating

Pick the upstream version, then regenerate the two files (a maintainer step on a
networked machine -- not part of the build):

- From a Perfetto checkout at the chosen tag/commit (including the GPU
  TrackEvent and InternedData extension protos used by Kineto):
  ```
  tools/gen_amalgamated --output sdk/perfetto \
    //:libperfetto_client_experimental \
    //include/perfetto/protozero:protozero \
    //protos/perfetto/config:zero \
    //protos/perfetto/trace:zero \
    //protos/perfetto/trace/gpu:gpu_track_event_zero \
    //protos/perfetto/trace/gpu:gpu_interned_data_zero
  ```
- Or run `./update.sh --checkout <perfetto-checkout-dir>` (or `./update.sh <tag>` once
  upstream `gen_amalgamated` includes the GPU extension targets by default).

Then refresh `LICENSE` from the same tag/commit and update the version above.
