# Build variants and pipeline settings

A PyTorch build is described by three inputs. Each is an environment variable.

| Input | Values | Decides |
|---|---|---|
| `PYTORCH_VARIANT` | `cpu`, `cu132`, `cu134`, `cu135`, `rocm10.1`, `rocm10.2`, `rocmpreview`, `xpu` | the build tree and the accelerator backend |
| `PYTORCH_BUILD_PROFILE` | `ci`, `cd`, or unset for a developer build | which pipeline's settings apply |
| `PYTORCH_TARGET_PLATFORM` | `linux-x86_64`, `linux-aarch64`, `linux-s390x`, `windows-x86_64`, `windows-arm64`, `macos-arm64` | which platform's settings apply |

All three are optional. A build that sets none of them behaves as it did before
they existed. `CONTRIBUTING.md` ("Managing multiple build trees") describes the
variant from a developer's point of view. This file is for people who add a
variant or change what CI and CD build.

## Where things live

| File | Holds |
|---|---|
| `pyproject.toml`, `torch.variant` setting | The accepted variants. One override keys the build tree on the variant; one block per variant selects its preset. |
| `CMakePresets.json` | One configure preset per variant. It pins the backend (`USE_CUDA`, `USE_ROCM`, `USE_XPU`). |
| `cmake/presets/platform-<platform>.json` | The settings of one platform. Per backend family a hidden preset `cd-<family>`, what the wheels are built with, and `ci-<family>`, the CI build. |
| `cmake/presets/profile-<profile>.json` | Makes `cd-<family>` or `ci-<family>` the `profile-<family>` preset that the variants inherit. |
| `cmake/presets/common.json` | What the platform files share: `ci`, `cd`, a preset for each platform with settings of its own, and `cd-cuda-linux`. |
| `cmake/VariantBackends.cmake` | The check that the enabled backends are those of the variant. |

## How a build gets its settings

`CMakePresets.json` includes one file,
`cmake/presets/profile-$penv{PYTORCH_BUILD_PROFILE}.json`, and that file
includes `platform-$penv{PYTORCH_TARGET_PLATFORM}.json`. A platform file
defines two hidden presets per backend family. `cd-<family>` holds the settings
the wheels are built with. `ci-<family>` inherits it and adds only what CI does
differently. The profile file makes one of the two the `profile-<family>` preset,
and each variant preset inherits the `profile-*` preset of its family. For `cu132`
with profile `ci` on `linux-x86_64`:

| Step | Preset | Contributes |
|---|---|---|
| 1 | `cu132` in `CMakePresets.json` | Inherits `cuda`, the backend switches, and `profile-cuda`. |
| 2 | `profile-cuda` in `profile-ci.json` | Inherits `ci-cuda`. In `profile-cd.json` it inherits `cd-cuda`. |
| 3 | `ci-cuda` in `platform-linux-x86_64.json` | What CI changes: `USE_FBGEMM` off, and `USE_MAGMA` not taken from CD. Inherits `ci` and `cd-cuda`. |
| 4 | `cd-cuda` in the same file | The CD settings, here all from `cd-cuda-linux` in `common.json`. |

A preset's own settings win over inherited ones, and the first entry of
`inherits` wins over later ones. Where a family is not built, its `cd-*` preset
is disabled, so `cmake --list-presets` shows only the variants that exist for
the platform.

With the profile unset, the include resolves to `profile-.json`, whose four
presets are empty. That is the developer build; the platform is not read.

There is a file per profile and per platform because CMake presets have neither
conditions on inheritance nor templates. The path of an `include` is the one
place where a build can choose between sets of presets, and it reads only the
environment. For the same reason both inputs are environment variables and
nothing else.

The preset files are schema 10, the first that allows the `$comment` fields
they carry, so a build that sets a variant needs CMake 3.31 or newer. A build
without a variant does not read them. `$comment` goes at the top of a file or
on a preset; inside `cacheVariables` CMake takes it for a setting.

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

CI should build what CD ships, as closely as it can. A `ci-<family>` preset
inherits `cd-<family>`, so what it sets is the complete list of differences on
that platform. Some entries are choices of CI, such as `WERROR`. The others are
set to `null`, which drops a setting that CD makes and CI so far did not, so
that CMake uses its default; the `$comment` of the preset names them. To align
a setting, delete it from the `ci-*` preset. To let CI deviate, add it there
and say why in the commit message.

On Linux the CI presets inherit the `TORCH_CUDA_ARCH_LIST` of CD. The CI jobs
export their own, and the environment wins.

The comparison covers the settings that live here. The CI and CD images also
differ, and some jobs, ASAN for example, add settings of their own.

## Adding or retiring a variant

To add a variant, for example a new CUDA version:

1. `pyproject.toml`: add an override block that selects the preset of the
   value, and add the value to the help text of the `torch.variant` setting and
   to the regex of the block that rejects unknown values.
2. `CMakePresets.json`: add a configure preset of the same name that inherits
   the family base (`cuda`, `rocm`) and the family's `profile-*` preset.
3. Add it to the job matrix in
   `.github/scripts/generate_binary_build_matrix.py` and provide its builder
   images in `.ci/docker/`, as before.

Retiring a variant removes the same entries. A variant that is not shipped
stays for as long as CI builds it or the community needs it.

## Tests

`tools/test/test_build_config_settings.py` checks that every variant has a
preset and that the only other preset is `cpu-tsan`, that an undeclared value is rejected,
that there is one file per platform and per profile, that each defines all
four families, and that every `ci-*` preset builds on its `cd-*` preset. `tools/test/test_variant_backends.py` covers
the backend check. Both run without a build.
