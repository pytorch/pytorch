# Diffusion compile benchmark

`compile_benchmark.py` is the entry point for end-to-end diffusion pipeline
benchmarks. Each requested mode runs in a fresh process with a private Inductor
cache directory, and with local and remote FX graph and AOT autograd caches,
remote autotune caches, and remote Dynamo PGO caches disabled. Local autotune
and local Dynamo PGO caches stay enabled by default inside the private directory.
The CSV records these settings, including the remote GEMM autotune flag.
Workers otherwise inherit the caller's environment. CSV provenance includes
only the following tuning variables when set.
`CUDA_VISIBLE_DEVICES`, `MKL_NUM_THREADS`, `OMP_NUM_THREADS`,
`PYTORCH_ALLOC_CONF`, `PYTORCH_CUDA_ALLOC_CONF`,
`TORCH_ALLOW_TF32_CUBLAS_OVERRIDE`, `TORCHINDUCTOR_COMPILE_THREADS`,
`TORCHINDUCTOR_CUDAGRAPH_OR_ERROR`, `TORCHINDUCTOR_FX_GRAPH_CACHE`,
`TORCHINDUCTOR_MAX_AUTOTUNE`,
`TORCHINDUCTOR_MAX_AUTOTUNE_GEMM`, and `TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_BACKENDS`.
Other environment values, including credential-bearing cache URLs and local
compiler paths, are omitted.
`TORCHINDUCTOR_FORCE_DISABLE_CACHES` and
`TORCH_COMPILE_FORCE_DISABLE_CACHES` are explicitly set to `0` in workers. These
flags would give each graph a fresh cache directory and recompile kernels shared
between graphs, unlike in a real cold start. A run writes a CSV summary, JSON-lines
records for the PyTorch OSS benchmark database, and one log per worker.

Dashboard backends include compilation mode and CUDA graph configuration, for
example `inductor_regional_no_cudagraphs`; the eager baseline uses `eager`. The
CSV `backend` column uses the same names. Dashboard model names include the
workload, for example `sd35_medium:pipeline`. Scenario IDs have the form
`model:workload:mode:backend:cudagraphs:device:dtype`. Both names include
workload overrides sorted by parameter name. For example, passing
`--height 512 --batch-size 2` gives
`sd35_medium:pipeline[height=512,num_images_per_prompt=2]`.
Dashboard records carry only identifying fields (device, mode, CUDA graphs, output boundary, checkpoint
revision, and torch version) and, for failures, only the status; the CSV
`provenance` column and the worker logs keep full provenance and error details.

`--output` names the CSV file, `diffusion_benchmark.csv` in the current
directory by default. JSON records use the same path with a `.json` suffix, and
worker logs go to a sibling `<stem>_logs` directory. A live worker writes to
`<index>-<mode>.<unique>.pending.log`. When it finishes, the runner renames
that file to `<index>-<mode>.log`. An interruption or a failed rename leaves
both the pending file and any previous log in place. After all workers return,
the runner removes stale `<index>-<mode>.log` files and keeps unrelated logs. Before any
worker starts, the runner checks the device and its index, the registered backend
name for compiled modes, and the summary and log destinations. It rejects CSV
paths ending in `.json` (case-insensitive) and symlinked log directories.
If no scenario returns a result, the previous CSV and JSON stay intact.
The command exits with status 1 if any scenario fails.

## Setup

Install the pipeline dependencies in your PyTorch environment.

```bash
python -m pip install diffusers transformers accelerate huggingface-hub safetensors numpy pillow
python -m pip install ftfy                      # Wan prompt cleaning
python -m pip install sentencepiece protobuf    # LTX tokenizer conversion
python -m pip install gguf                      # AuraFlow quantized weights
```

The `toy` recipe runs without model downloads. To run the tiny Stable Diffusion
checkpoint with output checks, use the following command.

```bash
python benchmarks/diffusion/compile_benchmark.py \
  --model tiny_stable_diffusion --mode all --check-outputs \
  --output results.csv
```

Pass `--mode` more than once to run a subset. The original single `--model` and
single `--mode` invocation is still accepted, but `--mode full` no longer enables
CUDA graphs implicitly. The closest equivalent to the former
`mode="reduce-overhead"` is `--mode full --cudagraphs`. It also disables
graph partitioning and fails on reported CUDA graph skips. Leave
`TORCHINDUCTOR_CUDAGRAPH_OR_ERROR` unset or set it to `1` for these runs.
Each scenario runs one first request,
`--warmups` warmup requests, and `--repetitions` measured requests, seven
requests by default. `--cudagraphs` is independent of the compilation
granularity and requires `--backend inductor`, a CUDA device, at least one
warmup request, and at least one compiled mode; these are checked before any
worker starts. Eager scenarios keep CUDA graphs disabled, allowing
`--mode all --cudagraphs --check-outputs` to compare compiled execution against
an eager reference on the same CUDA device. The default timeout of 3600 seconds
per scenario includes checkpoint downloads, which can be long on a cold Hugging
Face cache. Interrupting or terminating the runner (SIGINT, SIGTERM, or SIGHUP)
kills the running worker and saves completed results. If interruption prevents
output comparison, completed timings remain in the CSV, with the unchecked
scenarios marked failed and `output_check="not completed"`. For other exceptions
the error column identifies the exception that prevented comparison.

## SD3.5 Medium

The `sd35_medium` pipeline runs on CUDA in bfloat16 by default. Accept the
checkpoint's license and authenticate with Hugging Face before running it.

```bash
python benchmarks/diffusion/compile_benchmark.py \
  --model sd35_medium --mode all --cudagraphs --check-outputs \
  --height 512 --width 512 --batch-size 2 --output sd35_pipeline.csv
```

A request includes CLIP and T5 text encoding, latent preparation, all 40
scheduler steps, and classifier-free guidance (CFG) when enabled. The pipeline
returns latents before VAE decoding. Only `pipeline.transformer` is compiled.

`--height` and `--width` must be positive multiples of 16, the VAE scale factor
times the patch size. `--batch-size` sets the number of images per prompt. The
CSV records both this batch size and the effective transformer batch, which
doubles when `--guidance-scale` exceeds 1. Values from 0 through 1 disable
CFG and share the scenario identity of `--guidance-scale 1`. Overrides equal
to the recipe defaults are omitted from scenario IDs and dashboard names.

## Measurement boundaries

- Checkpoint downloads and device runtime startup happen before model setup
  timing. Recipe-specific filters exclude unused weight variants and replacement
  components; AuraFlow loads its transformer configuration from the same pinned
  snapshot.
- `model_setup_s` includes first imports during model loading, construction and device placement.
- `compile_wrapper_setup_s` covers installing the requested compile wrappers;
  compilation itself remains lazy.
- `compile_time_s` reports Dynamo frame and backward compilation wall time,
  `torch._dynamo.utils.calculate_time_spent()["total_wall_time"]`, which
  excludes runtime autotuning and CUDA graph recording. It is zero for eager.
- `first_request_s` includes compilation for compiled modes. It is not labeled
  compilation time.
- Per-phase compiler timings are kept in the CSV `compiler_times_s` column.
  They overlap and must not be summed, and their names are internal function
  names, so the dashboard receives only `compile_time_s`.
- Steady-state samples follow warmup and are retained individually. The summary
  reports their median and median absolute deviation. Warmup request durations,
  which may include CUDA graph recording, are not reported, so these measurements
  cannot reconstruct total time to steady state.
- Accelerator synchronization brackets every wall-time sample.
- Allocated and reserved peaks of the accelerator's caching allocator are
  reported separately for setup and requests. Request peaks are absolute
  process peaks measured from the end of warmup through the measured requests,
  so they exclude compilation, autotuning, and CUDA graph recording transients
  but include resident model state and CUDA graph memory pools. Device memory
  is unavailable on CPU.
- Output checks happen after timing and compare against the eager result. A
  compiled output fails if it is all zeros, its shape or dtype differs from eager
  or, for floating-point outputs such as latents, if it has non-finite values;
  PIL images are converted to uint8 and cannot hold them. Otherwise its relative
  RMS difference from eager is reported in `output_check` without a bound:
  rounding differences compound over many low-precision denoising steps, and
  PIL images are quantized, so no fixed tolerance
  separates correct compilations from incorrect ones. An eager output that is
  non-finite or all zeros marks the eager scenario failed. Quantization can
  turn NaNs into black pixels; a postprocessed image cannot establish that its
  floating-point intermediates were finite, and a black image alone does not
  establish that they were NaN.
  If the eager reference is unavailable, compiled results are marked failed with
  `output_check="reference unavailable"`; their CSV timings are retained, but
  only failure status is exported to the dashboard.

Every request gets a newly seeded CPU generator and a scheduler reconstructed from
its original config. With CUDA graphs, each complete request starts one graph
iteration before timing, preserving denoiser outputs across scheduler steps.
Live predictions can cause extra captures within that iteration, increasing
warmup time and graph memory. The CSV records this policy in `cudagraph_iteration`.
The pilot emits latents, so VAE decoding is excluded. A recipe marked
`postprocessed_output` includes VAE decode and postprocessing even though only
the named transformer component is compiled.

## Recipe audit

| Recipe | Checkpoint | Output | Validation and known limitations |
| --- | --- | --- | --- |
| `tiny_stable_diffusion` | `diffusers/tiny-stable-diffusion-torch@c05d78754bd90a3ffea8fd3a0823ac17329cd1a6` | latent | Validated CPU pilot. The repository is ungated and only publishes pickle-format weights; the exact revision is pinned. It is a functional integration workload, not a representative performance model. |
| `auraflow` | `fal/AuraFlow-v0.3@2cd8588f04c886002be4571697d84654a50e3af3` plus `city96/AuraFlow-v0.3-gguf@f747743ef0dcc57229879fe54340dd20e907c456` | postprocessed image | Not run end to end. Requires CUDA and the optional GGUF dependency. Decode and postprocessing are timed, but the compiled target is only `pipeline.transformer`. |
| `wan` | `Wan-AI/Wan2.1-I2V-14B-480P-Diffusers@b184e23a8a16b20f108f727c902e769e873ffc73` | postprocessed video | Not run end to end. The 14B pipeline needs sufficient CUDA memory and `ftfy` for prompt cleaning. The input image is pinned separately. Decode and postprocessing are timed, but the compiled target is only `pipeline.transformer`. |
| `ltx` | `Lightricks/LTX-Video-0.9.7-dev@2101082f5eb5540770a2df43747feadb6f69b889` | latent | Not run end to end. Requires CUDA, `sentencepiece` and `protobuf`. VAE decode is excluded. |
| `flux` | `black-forest-labs/FLUX.1-dev@3de623fc3c33e44ffbe2bad470d0f45bccf2eb21` | postprocessed image | Not run end to end. Gated checkpoint access and sufficient CUDA memory are required. Decode and postprocessing are timed, but the compiled target is only `pipeline.transformer`. |
| `sd35_medium` (`pipeline`) | `stabilityai/stable-diffusion-3.5-medium@b940f670f0eda2d07fbb75229e779da1ad11eb80` | latent | The gated checkpoint has not been run end to end. Accept the Stability AI Community License on Hugging Face and authenticate with `HF_TOKEN` or `hf auth login`. Defaults are 1024x1024, one image per prompt, guidance 4.5, and 256 T5 tokens. The loader downloads transformer, VAE and text encoder weights and skips the single-file, ComfyUI and fp16 variants. Regional and hierarchical modes target the dual-attention, plain and final `context_pre_only` variants of `JointTransformerBlock`. |

The former script timed one one-step warmup request followed by one 50-step
request, so its output was neither a compile-time measurement nor repeated
steady-state latency. It also left random inputs uncontrolled, applied different
compiler settings by strategy, imported AuraFlow dependencies for every model,
mutated repeated-block classes permanently, and produced no machine-readable
provenance or failure records. Historical numbers from that script should not be
compared with this runner's output.

Regional mode prefers the selected Diffusers version's
`compile_repeated_blocks` entry point and verifies every configured class is
present. Hierarchical mode uses `torch.compiler.nested_compile_region`, marks a
class at most once, and restores class methods after the scenario. Diagnostics
require at least one compiled graph for compiled modes, and for hierarchical
mode a traced nested region (an `invoke_subgraph_trace` compiler phase); they
deliberately do not infer reuse from a shared subgraph identifier.
With `--cudagraphs`, the worker disables Inductor graph partitioning, enables
`triton.cudagraph_or_error`, requires a recording and rejects reported skips.
These checks cover compiled graphs. Python and eager work outside the compiled
targets still run outside CUDA graphs. `cudagraph_capture_count` counts recorded graphs retained
across all tree nodes, excluding kernel-free nodes; a compiled function called
several times per request can record multiple nodes.
