# Build variants and pipeline settings

A PyTorch build is described by three inputs. Each is an environment variable.

| Input | Values | Decides |
|---|---|---|
| `PYTORCH_VARIANT` | `cpu`, `cu126`, `cu128`, `cu132`, `cu134`, `cu135`, `rocm10.1`, `rocm10.2`, `rocmpreview`, `xpu` | the build tree and the accelerator backend |
| `PYTORCH_BUILD_PROFILE` | `ci`, `cd`, or unset for a developer build | which pipeline's settings apply |
| `PYTORCH_TARGET_PLATFORM` | `linux-x86_64`, `linux-aarch64`, `linux-s390x`, `windows-x86_64`, `windows-arm64`, `macos-arm64` | which platform's settings apply |

All three are optional. A build that sets none of them behaves as it did before
they existed. `CONTRIBUTING.md` ("Managing multiple build trees") describes the
variant from a developer's point of view. This file is for people who add a
variant or change what CI and CD build.

## Where things live

| File | Holds |
|---|---|
| `pyproject.toml`, `torch.variant` setting | The accepted variants. One override block per variant sets the build tree and selects the preset. |
| `CMakePresets.json` | One configure preset per variant. It pins the backend (`USE_CUDA`, `USE_ROCM`, `USE_XPU`). |
| `cmake/presets/common.json` | The settings of the pipelines, as hidden presets: `ci`, `cd`, one per platform, and one per combination that needs its own, such as `cd-cuda-linux`. |
| `cmake/presets/cell-<profile>-<platform>.json` | Routing files. Each says which presets of `common.json` apply to the four backend families at this profile and platform. |
| `pyproject.toml`, `rt-<variant>` dependency groups | The runtime dependencies of the published wheels of a variant. |
| `tools/metadata/dependencies.py` | Adds the group of the variant to the wheel metadata under profile `cd`. |
| `cmake/VariantBackends.cmake` | The check that the enabled backends are those of the variant. |

## How a build gets its settings

`CMakePresets.json` includes
`cmake/presets/cell-$penv{PYTORCH_BUILD_PROFILE}-$penv{PYTORCH_TARGET_PLATFORM}.json`.
Every routing file defines the same four hidden presets, `cell-cpu`,
`cell-cuda`, `cell-rocm` and `cell-xpu`, and each variant preset inherits the
one of its family. So `cu132` with profile `cd` on `linux-x86_64` is the `cuda`
base plus whatever `cell-cuda` inherits in `cell-cd-linux-x86_64.json`.

With neither variable set, the include resolves to `cell--.json`, whose four
presets are empty. That is the developer build.

Both variables are read from the environment and from nowhere else, because a
preset `include` cannot expand anything but `$penv{}`.

Precedence follows the general rule: an exported `USE_*` or `BUILD_*` variable
wins over `-C cmake.define`, which wins over the preset. A job that differs
from its position in one setting exports that variable. The exception is the
backend: if `USE_CUDA`, `USE_ROCM` or `USE_XPU` end up different from what the
variant names, the configure fails.

## Using the settings of a pipeline

The inputs work outside the pipelines. This gives a local build the CMake
settings of the CD job for `cu132` on Linux:

```bash
PYTORCH_VARIANT=cu132 PYTORCH_BUILD_PROFILE=cd PYTORCH_TARGET_PLATFORM=linux-x86_64 \
  python -m pip wheel --no-build-isolation -v .
```

This covers the configuration, not the environment: the toolkit, the compiler
and the builder image are those of the machine.

## CI and CD

CI should build what CD ships, as closely as it can. Both are groups in
`common.json`, so the settings in which they differ can be read by comparing
the `ci*` presets with the `cd*` presets. To align a setting, move it to a
preset that both inherit. To let a pipeline deviate, add the setting to its
group and say why in the commit message.

The comparison covers the settings that live here. The CI and CD images also
differ, and some jobs, ASAN for example, add settings of their own.

## Where the pipelines set the inputs

| Pipeline | Script | Derived from |
|---|---|---|
| Linux CI | `.ci/pytorch/build-inputs.sh` | `BUILD_ENVIRONMENT` |
| CD, all platforms | `.ci/pytorch/binary_populate_env.sh` | `DESIRED_CUDA` and the platform of the job |

Both also set `SKBUILD_BUILD_DIR=build`, because packaging, wheel repair and
the test jobs expect the build tree in `build/`.

Settings that the packaging steps read, such as `USE_CUDA`, library locations
and `INSTALL_TEST`, are still exported by the CD scripts. Windows and macOS CI
and the libtorch job do not set the inputs yet.

## Runtime dependencies

The wheels that CD publishes declare the libraries of their toolkit as
dependencies, for example the `nvidia-*` packages of a CUDA version. These
lists are the `rt-<variant>` dependency groups in `pyproject.toml`, one group
per published variant, with markers that tell its platforms apart.

`tools/metadata/dependencies.py` adds the group of `PYTORCH_VARIANT` to the
wheel's requirements when `PYTORCH_BUILD_PROFILE` is `cd`, and only then. A
developer or CI build links against the toolkit at hand and declares the base
list alone.

- The pins have to match what the builder images in `.ci/docker/` install.
- The Triton requirement is not listed. It is derived from the pin files in
  `.ci/docker/`, which the Triton wheel build and the images also read.
- `rt-rocmpreview` is not listed either. It is derived from its pin file and
  the image's `PYTORCH_ROCM_ARCH`.
- `cpu` has no group. A variant that is not shipped, such as `cu126`, has none
  either, and asking for a CD wheel of it is an error.
- `PYTORCH_EXTRA_INSTALL_REQUIREMENTS` still works and adds to the list. It is
  meant for builders who declare their own requirements.

## Adding or retiring a variant

To add a variant, for example a new CUDA version:

1. `pyproject.toml`: add an override block for the value and add the value to
   the help text of the `torch.variant` setting.
2. `CMakePresets.json`: add a configure preset of the same name that inherits
   the family base (`cuda`, `rocm`) and the family's `cell-*` preset.
3. If wheels of it are published, add its `rt-<variant>` group to
   `pyproject.toml`.
4. Add it to the job matrix in
   `.github/scripts/generate_binary_build_matrix.py` and provide its builder
   images in `.ci/docker/`, as before.

Retiring a variant removes the same entries. A variant that is not shipped
stays for as long as CI builds it or the community needs it.

## Tests

`tools/test/test_build_config_settings.py` checks that every variant has a
preset and that the only other preset is `cpu-tsan`, that an undeclared value is rejected,
that there is one routing file per profile and platform, and that each routing
file defines all four families. `tools/test/test_variant_backends.py` covers
the backend check. `tools/test/test_runtime_dependencies.py` checks that the
published variants are exactly those of the CD matrix and that each has a list
for every platform it is published for. All run without a build.
