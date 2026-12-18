"""Repeatable torch.compile benchmarks for diffusion pipelines and denoisers.

Each requested scenario runs in a fresh worker with an isolated compiler cache.
The parent process writes one CSV summary and a JSON-lines artifact compatible
with the PyTorch OSS benchmark database.

Examples:
    python compile_benchmark.py --model auraflow --mode full --cudagraphs
    python compile_benchmark.py --model flux --mode full --backend eager
    python compile_benchmark.py --model tiny_stable_diffusion --mode all \
        --check-outputs --output results.csv
    python compile_benchmark.py --model sd35_medium --workload denoise_step \
        --mode all --check-outputs
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import dataclasses
import hashlib
import importlib.metadata
import itertools
import json
import math
import os
import platform
import signal
import statistics
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any, TYPE_CHECKING

import torch


if TYPE_CHECKING:
    from collections.abc import Callable, Iterator


MODES = ("eager", "full", "regional", "hierarchical")
WORKLOADS = ("pipeline", "denoise_step")
OUTPUT_BOUNDARIES = ("latent", "postprocessed_output", "denoiser_prediction")
STATUS_VALUES = ("success", "failed", "timed_out", "killed", "missing", "malformed")
DEFAULT_OUTPUT = "diffusion_benchmark.csv"
BENCHMARK_NAME = "PyTorch diffusion benchmark"
# CLI flag destination -> workload parameter it overrides.
WORKLOAD_OVERRIDES = {
    "height": "height",
    "width": "width",
    "batch_size": "num_images_per_prompt",
    "guidance_scale": "guidance_scale",
}


@dataclasses.dataclass(frozen=True)
class ModelArtifact:
    repo_id: str
    revision: str
    filename: str | None = None
    repo_type: str = "model"
    ignore_patterns: tuple[str, ...] = ()
    allow_patterns: tuple[str, ...] = ()

    @property
    def key(self) -> str:
        return f"{self.repo_type}:{self.repo_id}@{self.revision}:{self.filename or ''}"


@dataclasses.dataclass(frozen=True)
class ModelConfig:
    name: str
    checkpoint: str
    revision: str
    component_attr: str
    repeated_block_classes: tuple[str, ...]
    default_device: str
    default_dtype: str
    dependencies: tuple[str, ...]
    artifacts: tuple[ModelArtifact, ...]


@dataclasses.dataclass(frozen=True)
class WorkloadConfig:
    name: str
    parameters: dict[str, Any]
    seed: int
    output_boundary: str
    # Command-line values that differ from the recipe defaults; already merged
    # into `parameters`.
    overrides: dict[str, Any] = dataclasses.field(default_factory=dict)


def _workload_label(name: str, overrides: dict[str, Any]) -> str:
    if not overrides:
        return name
    values = ",".join(f"{key}={value}" for key, value in sorted(overrides.items()))
    return f"{name}[{values}]"


@dataclasses.dataclass(frozen=True)
class ExecutionConfig:
    backend: str
    cudagraphs: bool
    warmups: int
    repetitions: int
    timeout_s: float
    device: str
    dtype: str
    num_threads: int | None


@dataclasses.dataclass(frozen=True)
class Recipe:
    """A loader builds the pipeline from the scenario and prefetched artifact
    paths on the requested device and dtype. Only the scenario crosses processes.
    """

    model: ModelConfig
    workload: WorkloadConfig
    loader: Callable[[Scenario, dict[str, str], str, torch.dtype], LoadedPipeline]
    tunable_parameters: tuple[str, ...] = ()
    # Height and width must be multiples of this (VAE scale factor x patch size).
    size_multiple: int = 1


@dataclasses.dataclass(frozen=True)
class Scenario:
    model: ModelConfig
    workload: WorkloadConfig
    execution: ExecutionConfig
    mode: str

    @property
    def scenario_id(self) -> str:
        cg = "cudagraphs" if self.execution.cudagraphs else "no-cudagraphs"
        workload = _workload_label(self.workload.name, self.workload.overrides)
        device, dtype = _device_and_dtype_names(self)
        return f"{self.model.name}:{workload}:{self.mode}:{self.execution.backend}:{cg}:{device}:{dtype}"


@dataclasses.dataclass
class LoadedPipeline:
    """Pipeline requests reset the scheduler and RNG. Denoiser requests
    advance through a fixed schedule with the same seeded inputs.
    """

    pipeline: Any
    component: Any
    make_request: Callable[[], tuple[tuple[Any, ...], dict[str, Any]]]
    output_fields: tuple[str, ...]
    workload_details: dict[str, Any] = dataclasses.field(default_factory=dict)
    # Recomputes the latest request in higher precision; may mutate the model.
    high_precision_reference: Callable[[], Any] | None = None


def _artifact(
    repo_id: str,
    revision: str,
    filename: str | None = None,
    repo_type: str = "model",
    *,
    ignore_patterns: tuple[str, ...] = (),
    allow_patterns: tuple[str, ...] = (),
) -> ModelArtifact:
    return ModelArtifact(
        repo_id, revision, filename, repo_type, ignore_patterns, allow_patterns
    )


COMMON_DEPENDENCIES = (
    "torch",
    "diffusers",
    "transformers",
    "accelerate",
    "huggingface-hub",
    "safetensors",
    "numpy",
    "pillow",
)


def _recipe(
    name: str,
    checkpoint: str,
    revision: str,
    repeated_blocks: tuple[str, ...],
    parameters: dict[str, Any],
    output_boundary: str,
    loader: Callable[[Scenario, dict[str, str], str, torch.dtype], LoadedPipeline],
    *,
    workload: str = "pipeline",
    component_attr: str = "transformer",
    device: str = "cuda",
    dtype: str = "bfloat16",
    seed: int = 0,
    dependencies: tuple[str, ...] = COMMON_DEPENDENCIES,
    ignore_patterns: tuple[str, ...] = (),
    extra_artifacts: tuple[ModelArtifact, ...] = (),
    allow_patterns: tuple[str, ...] = (),
    tunable_parameters: tuple[str, ...] = (),
    size_multiple: int = 1,
) -> Recipe:
    artifacts: tuple[ModelArtifact, ...] = ()
    if not checkpoint.startswith("builtin://"):
        primary = _artifact(
            checkpoint,
            revision,
            ignore_patterns=ignore_patterns,
            allow_patterns=allow_patterns,
        )
        artifacts = (primary, *extra_artifacts)
    return Recipe(
        ModelConfig(
            name=name,
            checkpoint=checkpoint,
            revision=revision,
            component_attr=component_attr,
            repeated_block_classes=repeated_blocks,
            default_device=device,
            default_dtype=dtype,
            dependencies=dependencies,
            artifacts=artifacts,
        ),
        WorkloadConfig(workload, parameters, seed, output_boundary),
        loader,
        tunable_parameters,
        size_multiple,
    )


SD3_TUNABLE_PARAMETERS = tuple(WORKLOAD_OVERRIDES.values())


def _recipes() -> dict[str, dict[str, Recipe]]:
    pilot_repo = "diffusers/tiny-stable-diffusion-torch"
    pilot_revision = "c05d78754bd90a3ffea8fd3a0823ac17329cd1a6"
    sd35_repo = "stabilityai/stable-diffusion-3.5-medium"
    sd35_revision = "b940f670f0eda2d07fbb75229e779da1ad11eb80"
    sd35_request = {
        "height": 1024,
        "width": 1024,
        "num_images_per_prompt": 1,
        "guidance_scale": 4.5,
        "num_inference_steps": 40,
        "max_sequence_length": 256,
    }
    pipelines = {
        "tiny_stable_diffusion": _recipe(
            "tiny_stable_diffusion",
            pilot_repo,
            pilot_revision,
            ("BasicTransformerBlock",),
            {
                "prompt": "a small red cube",
                "height": 32,
                "width": 32,
                "num_inference_steps": 2,
                "guidance_scale": 1.0,
                "output_type": "latent",
            },
            "latent",
            _load_tiny_stable_diffusion,
            component_attr="unet",
            device="cpu",
            dtype="float32",
            seed=1337,
        ),
        "auraflow": _recipe(
            "auraflow",
            "fal/AuraFlow-v0.3",
            "2cd8588f04c886002be4571697d84654a50e3af3",
            ("AuraFlowSingleTransformerBlock", "AuraFlowJointTransformerBlock"),
            {
                "prompt": "A cute pony",
                "width": 512,
                "height": 512,
                "num_inference_steps": 50,
                "output_type": "pil",
            },
            "postprocessed_output",
            _load_auraflow,
            dependencies=COMMON_DEPENDENCIES + ("gguf",),
            ignore_patterns=(
                "aura_flow_0.3.safetensors",
                "transformer/*.safetensors",
                "*.fp16.*",
            ),
            extra_artifacts=(
                _artifact(
                    "city96/AuraFlow-v0.3-gguf",
                    "f747743ef0dcc57229879fe54340dd20e907c456",
                    "aura_flow_0.3-Q2_K.gguf",
                ),
            ),
        ),
        "wan": _recipe(
            "wan",
            "Wan-AI/Wan2.1-I2V-14B-480P-Diffusers",
            "b184e23a8a16b20f108f727c902e769e873ffc73",
            ("WanTransformerBlock",),
            {
                "prompt": "An astronaut hatching from an egg, on the surface of the moon, the darkness and depth of space realised in the background. High quality, ultrarealistic detail and breath-taking movie-like camera shot.",
                "negative_prompt": "Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, static, overall gray, worst quality, low quality, JPEG compression residue, ugly, incomplete, extra fingers, poorly drawn hands, poorly drawn faces, deformed, disfigured, misshapen limbs, fused fingers, still picture, messy background, three legs, many people in the background, walking backwards",
                # The diffusers Wan I2V example's area-preserving resize of the
                # pinned 1184x880 input to a multiple of 16.
                "height": 544,
                "width": 720,
                "num_frames": 33,
                "num_inference_steps": 50,
                "guidance_scale": 5.0,
                "output_type": "np",
            },
            "postprocessed_output",
            _load_wan,
            dependencies=COMMON_DEPENDENCIES + ("ftfy",),
            ignore_patterns=("assets/*", "examples/*"),
            extra_artifacts=(
                _artifact(
                    "huggingface/documentation-images",
                    "541575dc4c26c063abbd2a259c740835e88a3e6d",
                    "diffusers/astronaut.jpg",
                    "dataset",
                ),
            ),
        ),
        "ltx": _recipe(
            "ltx",
            "Lightricks/LTX-Video-0.9.7-dev",
            "2101082f5eb5540770a2df43747feadb6f69b889",
            ("LTXVideoTransformerBlock",),
            {
                "conditions": None,
                "prompt": "The video depicts a winding mountain road covered in snow, with a single vehicle traveling along it. The road is flanked by steep, rocky cliffs and sparse vegetation. The landscape is characterized by rugged terrain and a river visible in the distance. The scene captures the solitude and beauty of a winter drive through a mountainous region.",
                "negative_prompt": "worst quality, inconsistent motion, blurry, jittery, distorted",
                "width": 704,
                "height": 512,
                "num_frames": 121,
                "num_inference_steps": 50,
                "output_type": "latent",
            },
            "latent",
            _load_ltx,
            dependencies=COMMON_DEPENDENCIES + ("sentencepiece", "protobuf"),
            ignore_patterns=("media/*",),
        ),
        "flux": _recipe(
            "flux",
            "black-forest-labs/FLUX.1-dev",
            "3de623fc3c33e44ffbe2bad470d0f45bccf2eb21",
            ("FluxTransformerBlock", "FluxSingleTransformerBlock"),
            {
                "prompt": "A cat holding a sign that says hello world",
                "height": 1024,
                "width": 1024,
                "guidance_scale": 3.5,
                "num_inference_steps": 50,
                "max_sequence_length": 512,
                "output_type": "pil",
            },
            "postprocessed_output",
            _load_flux,
            ignore_patterns=("ae.safetensors", "flux1-dev.safetensors"),
        ),
        "toy": _recipe(
            "toy",
            "builtin://diffusion-toy",
            "1",
            ("ToyBlock",),
            {"num_inference_steps": 2, "output_type": "latent"},
            "latent",
            _load_toy,
            component_attr="denoiser",
            device="cpu",
            dtype="float32",
            seed=11,
            dependencies=("torch", "numpy"),
        ),
        "sd35_medium": _recipe(
            "sd35_medium",
            sd35_repo,
            sd35_revision,
            ("JointTransformerBlock",),
            {
                "prompt": "A capybara holding a sign that reads Hello World",
                **sd35_request,
                "output_type": "latent",
            },
            "latent",
            _load_sd35_medium,
            ignore_patterns=(
                "sd3.5_medium.safetensors",
                "text_encoders/*",
                "*.fp16*",
            ),
            tunable_parameters=SD3_TUNABLE_PARAMETERS,
            size_multiple=16,
        ),
    }
    denoise_steps = {
        "sd35_medium": _recipe(
            "sd35_medium",
            sd35_repo,
            sd35_revision,
            ("JointTransformerBlock",),
            sd35_request,
            "denoiser_prediction",
            _load_sd35_medium_denoise_step,
            workload="denoise_step",
            dependencies=(
                "torch",
                "diffusers",
                "accelerate",
                "huggingface-hub",
                "safetensors",
                "numpy",
            ),
            allow_patterns=(
                "transformer/*",
                "scheduler/*",
                "tokenizer/tokenizer_config.json",
                "vae/config.json",
            ),
            tunable_parameters=SD3_TUNABLE_PARAMETERS,
            size_multiple=16,
        ),
        "tiny_sd3": _recipe(
            "tiny_sd3",
            "builtin://tiny-sd3-transformer",
            "1",
            ("JointTransformerBlock",),
            {
                "height": 64,
                "width": 64,
                "num_images_per_prompt": 1,
                "guidance_scale": 4.5,
                "num_inference_steps": 4,
                "max_sequence_length": 4,
            },
            "denoiser_prediction",
            _load_tiny_sd3_denoise_step,
            workload="denoise_step",
            device="cpu",
            dtype="float32",
            seed=5,
            dependencies=("torch", "diffusers"),
            tunable_parameters=SD3_TUNABLE_PARAMETERS,
            size_multiple=16,
        ),
    }
    return {"pipeline": pipelines, "denoise_step": denoise_steps}


def _dtype_from_name(name: str) -> torch.dtype:
    return {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[name]


def _device_and_dtype_names(scenario: Scenario) -> tuple[str, str]:
    execution, model = scenario.execution, scenario.model
    device = model.default_device if execution.device == "auto" else execution.device
    dtype = model.default_dtype if execution.dtype == "auto" else execution.dtype
    return device, dtype


def _validate_device(device: str) -> None:
    try:
        parsed = torch.device(device)
    except RuntimeError as error:
        raise ValueError(f"invalid device {device!r}: {error}") from error
    # torch.device can truncate an out-of-range index to a signed byte.
    if str(parsed) != device:
        raise ValueError(f"invalid device index in {device!r}")
    if parsed.type == "cpu":
        return
    accelerator = torch.accelerator.current_accelerator(check_available=True)
    if accelerator is None or accelerator.type != parsed.type:
        raise ValueError(f"device {device!r} is unavailable")
    if parsed.index is not None and parsed.index >= torch.accelerator.device_count():
        raise ValueError(f"device index out of range for {device!r}")


def _resolve_device_and_dtype(scenario: Scenario) -> tuple[str, str, torch.dtype]:
    device, dtype_name = _device_and_dtype_names(scenario)
    _validate_device(device)
    return device, dtype_name, _dtype_from_name(dtype_name)


def _prefetch(artifacts: tuple[ModelArtifact, ...]) -> dict[str, str]:
    if not artifacts:
        return {}
    from huggingface_hub import hf_hub_download, snapshot_download
    from huggingface_hub.utils import GatedRepoError

    paths = {}
    for artifact in artifacts:
        try:
            if artifact.filename is None:
                path = snapshot_download(
                    repo_id=artifact.repo_id,
                    revision=artifact.revision,
                    repo_type=artifact.repo_type,
                    ignore_patterns=list(artifact.ignore_patterns),
                    allow_patterns=list(artifact.allow_patterns) or None,
                )
            else:
                path = hf_hub_download(
                    repo_id=artifact.repo_id,
                    revision=artifact.revision,
                    filename=artifact.filename,
                    repo_type=artifact.repo_type,
                )
        except GatedRepoError as error:
            raise RuntimeError(
                f"{artifact.repo_id}@{artifact.revision} is gated: accept its license "
                f"at https://huggingface.co/{artifact.repo_id} and authenticate with "
                "HF_TOKEN or `hf auth login`"
            ) from error
        paths[artifact.key] = path
    return paths


def _fresh_request(
    pipeline: Any,
    parameters: dict[str, Any],
    seed: int,
    device: str,
    mutable_parameters: dict[str, Callable[[], Any]] | None = None,
) -> Callable[[], tuple[tuple[Any, ...], dict[str, Any]]]:
    scheduler_class = type(pipeline.scheduler)
    scheduler_config = dict(pipeline.scheduler.config)

    def make_request() -> tuple[tuple[Any, ...], dict[str, Any]]:
        pipeline.scheduler = scheduler_class.from_config(scheduler_config)
        torch.manual_seed(seed)
        kwargs = dict(parameters)
        kwargs["generator"] = torch.Generator(device=device).manual_seed(seed)
        if mutable_parameters:
            kwargs.update(
                {name: factory() for name, factory in mutable_parameters.items()}
            )
        return (), kwargs

    return make_request


def _finish_loading(
    pipeline: Any,
    scenario: Scenario,
    device: str,
    mutable_parameters: dict[str, Callable[[], Any]] | None = None,
    output_fields: tuple[str, ...] = ("images", "frames"),
    workload_details: dict[str, Any] | None = None,
) -> LoadedPipeline:
    pipeline = pipeline.to(device)
    if hasattr(pipeline, "set_progress_bar_config"):
        pipeline.set_progress_bar_config(disable=True)
    for module in pipeline.components.values():
        if hasattr(module, "eval"):
            module.eval()
    return LoadedPipeline(
        pipeline=pipeline,
        component=getattr(pipeline, scenario.model.component_attr),
        make_request=_fresh_request(
            pipeline,
            scenario.workload.parameters,
            scenario.workload.seed,
            device,
            mutable_parameters,
        ),
        output_fields=output_fields,
        workload_details=workload_details or {},
    )


def _load_tiny_stable_diffusion(
    scenario: Scenario, paths: dict[str, str], device: str, dtype: torch.dtype
) -> LoadedPipeline:
    from diffusers import StableDiffusionPipeline

    artifact = scenario.model.artifacts[0]
    pipeline = StableDiffusionPipeline.from_pretrained(
        paths[artifact.key], torch_dtype=dtype, safety_checker=None
    )
    return _finish_loading(pipeline, scenario, device)


def _load_auraflow(
    scenario: Scenario, paths: dict[str, str], device: str, dtype: torch.dtype
) -> LoadedPipeline:
    from diffusers import (
        AuraFlowPipeline,
        AuraFlowTransformer2DModel,
        GGUFQuantizationConfig,
    )

    base, gguf = scenario.model.artifacts
    transformer = AuraFlowTransformer2DModel.from_single_file(
        paths[gguf.key],
        config=paths[base.key],
        subfolder="transformer",
        local_files_only=True,
        quantization_config=GGUFQuantizationConfig(compute_dtype=dtype),
        torch_dtype=dtype,
    )
    pipeline = AuraFlowPipeline.from_pretrained(
        paths[base.key], torch_dtype=dtype, transformer=transformer
    )
    return _finish_loading(pipeline, scenario, device)


def _load_wan(
    scenario: Scenario, paths: dict[str, str], device: str, dtype: torch.dtype
) -> LoadedPipeline:
    from diffusers import AutoencoderKLWan, WanImageToVideoPipeline
    from PIL import Image
    from transformers import CLIPVisionModel

    model, image_artifact = scenario.model.artifacts
    model_path = paths[model.key]
    with Image.open(paths[image_artifact.key]) as source:
        image = source.convert("RGB")
    image_encoder = CLIPVisionModel.from_pretrained(
        model_path, subfolder="image_encoder", torch_dtype=torch.float32
    )
    vae = AutoencoderKLWan.from_pretrained(
        model_path, subfolder="vae", torch_dtype=torch.float32
    )
    pipeline = WanImageToVideoPipeline.from_pretrained(
        model_path, vae=vae, image_encoder=image_encoder, torch_dtype=dtype
    )
    parameters = scenario.workload.parameters
    image = image.resize((parameters["width"], parameters["height"]))
    return _finish_loading(
        pipeline,
        scenario,
        device,
        mutable_parameters={"image": image.copy},
        output_fields=("frames",),
    )


def _load_ltx(
    scenario: Scenario, paths: dict[str, str], device: str, dtype: torch.dtype
) -> LoadedPipeline:
    from diffusers import LTXConditionPipeline

    artifact = scenario.model.artifacts[0]
    pipeline = LTXConditionPipeline.from_pretrained(
        paths[artifact.key], torch_dtype=dtype
    )
    return _finish_loading(pipeline, scenario, device, output_fields=("frames",))


def _load_flux(
    scenario: Scenario, paths: dict[str, str], device: str, dtype: torch.dtype
) -> LoadedPipeline:
    from diffusers import FluxPipeline

    artifact = scenario.model.artifacts[0]
    pipeline = FluxPipeline.from_pretrained(paths[artifact.key], torch_dtype=dtype)
    return _finish_loading(pipeline, scenario, device)


def _sd3_request_details(
    parameters: dict[str, Any], tokenizer_max_length: int
) -> dict[str, Any]:
    batch_size = parameters["num_images_per_prompt"]
    guidance_scale = parameters["guidance_scale"]
    # StableDiffusion3Pipeline packs unconditional and conditional rows when
    # guidance_scale > 1.
    cfg = guidance_scale > 1
    return {
        "height": parameters["height"],
        "width": parameters["width"],
        "requested_batch_size": batch_size,
        "effective_batch_size": batch_size * (2 if cfg else 1),
        "guidance_scale": guidance_scale,
        "classifier_free_guidance": cfg,
        # CLIP token embeddings followed by T5 token embeddings.
        "conditioning_length": tokenizer_max_length + parameters["max_sequence_length"],
        "num_inference_steps": parameters["num_inference_steps"],
    }


def _load_sd35_medium(
    scenario: Scenario, paths: dict[str, str], device: str, dtype: Any
) -> LoadedPipeline:
    from diffusers import StableDiffusion3Pipeline

    artifact = scenario.model.artifacts[0]
    pipeline = StableDiffusion3Pipeline.from_pretrained(
        paths[artifact.key], torch_dtype=dtype
    )
    details = _sd3_request_details(
        scenario.workload.parameters, pipeline.tokenizer_max_length
    )
    return _finish_loading(
        pipeline,
        scenario,
        device,
        output_fields=("images",),
        workload_details=details,
    )


def _reference_device(device: str) -> str:
    from torch._inductor.utils import device_supports_fp64

    parsed = torch.device(device)
    if parsed.type == "mps" or not device_supports_fp64(parsed):
        return "cpu"
    return device


def _sd3_denoise_step(
    transformer: Any,
    scheduler: Any,
    scenario: Scenario,
    device: str,
    dtype: Any,
    *,
    vae_scale_factor: int,
    tokenizer_max_length: int,
) -> LoadedPipeline:
    parameters = scenario.workload.parameters
    config = transformer.config
    details = _sd3_request_details(parameters, tokenizer_max_length)
    height, width = details["height"], details["width"]
    multiple = vae_scale_factor * config.patch_size
    if height % multiple or width % multiple:
        raise ValueError(
            f"height and width must be divisible by {multiple}, got {height}x{width}"
        )
    latent_height = height // vae_scale_factor
    latent_width = width // vae_scale_factor
    requested = details["requested_batch_size"]
    effective = details["effective_batch_size"]
    cfg = details["classifier_free_guidance"]

    # Draw on the CPU so that input values do not depend on the device.
    generator = torch.Generator().manual_seed(scenario.workload.seed)

    def synthetic(*shape: int) -> Any:
        return torch.randn(shape, generator=generator).to(device=device, dtype=dtype)

    latents = synthetic(requested, config.in_channels, latent_height, latent_width)
    inputs = {
        "hidden_states": torch.cat([latents] * 2) if cfg else latents,
        "encoder_hidden_states": synthetic(
            effective, details["conditioning_length"], config.joint_attention_dim
        ),
        "pooled_projections": synthetic(effective, config.pooled_projection_dim),
    }
    # SD3.5 Medium uses a fixed shift; dynamic shifting would need the resolution
    # dependent mu that StableDiffusion3Pipeline computes.
    if scheduler.config.get("use_dynamic_shifting"):
        raise ValueError("schedulers with dynamic shifting are not supported")
    # As StableDiffusion3Pipeline's retrieve_timesteps, without importing the
    # pipeline module, which requires transformers.
    scheduler.set_timesteps(parameters["num_inference_steps"], device=device)
    timesteps = scheduler.timesteps
    # Requests cycle through the schedule using the pipeline's expanded layout,
    # so values change while shapes and strides stay fixed.
    schedule = [timestep.expand(effective) for timestep in timesteps]
    requests = itertools.cycle(schedule)
    latest: dict[str, Any] = {}

    def make_request() -> tuple[tuple[Any, ...], dict[str, Any]]:
        latest.update(inputs, timestep=next(requests))
        return (), dict(latest)

    def forward(**kwargs: Any) -> Any:
        return transformer(**kwargs, return_dict=False)[0]

    def high_precision_reference() -> Any:
        # Float64 avoids reduced-precision matmuls/convolutions without changing
        # global precision flags, whose getters do not preserve inheritance.
        target = _reference_device(device)
        # ModelMixin.to would log a spurious keep-in-float32 warning per cast.
        # MPS would perform a combined copy and float64 cast on the source.
        torch.nn.Module.to(transformer, device=target)
        torch.nn.Module.to(transformer, dtype=torch.float64)
        kwargs = {name: value.to(target).double() for name, value in latest.items()}
        return forward(**kwargs)

    transformer.to(device).eval()
    details.update(
        inputs={
            name: {"shape": list(value.shape), "dtype": str(value.dtype)}
            for name, value in dict(inputs, timestep=schedule[0]).items()
        },
        timesteps=timesteps.tolist(),
        conditioning="seeded standard-normal tensors with text-encoder output "
        "shapes; text encoders are not run",
    )
    return LoadedPipeline(
        forward, transformer, make_request, (), details, high_precision_reference
    )


def _load_sd35_medium_denoise_step(
    scenario: Scenario, paths: dict[str, str], device: str, dtype: Any
) -> LoadedPipeline:
    from diffusers import (
        AutoencoderKL,
        FlowMatchEulerDiscreteScheduler,
        SD3Transformer2DModel,
    )

    root = paths[scenario.model.artifacts[0].key]
    transformer = SD3Transformer2DModel.from_pretrained(
        root, subfolder="transformer", torch_dtype=dtype
    )
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
        root, subfolder="scheduler"
    )
    # Derived as in StableDiffusion3Pipeline.__init__, without loading the VAE
    # or text encoder weights.
    vae_config = AutoencoderKL.load_config(root, subfolder="vae")
    tokenizer = json.loads(
        (Path(root) / "tokenizer" / "tokenizer_config.json").read_text(encoding="utf-8")
    )
    return _sd3_denoise_step(
        transformer,
        scheduler,
        scenario,
        device,
        dtype,
        vae_scale_factor=2 ** (len(vae_config["block_out_channels"]) - 1),
        tokenizer_max_length=tokenizer["model_max_length"],
    )


def _load_tiny_sd3_denoise_step(
    scenario: Scenario, paths: dict[str, str], device: str, dtype: Any
) -> LoadedPipeline:
    from diffusers import FlowMatchEulerDiscreteScheduler, SD3Transformer2DModel

    torch.manual_seed(scenario.workload.seed)
    # Covers SD3.5's three JointTransformerBlock variants (dual attention, plain,
    # and the context_pre_only final block) with RMS QK norm. pos_embed_max_size
    # allows images up to 2048 pixels.
    transformer = SD3Transformer2DModel(
        sample_size=8,
        patch_size=2,
        in_channels=4,
        num_layers=3,
        attention_head_dim=8,
        num_attention_heads=2,
        joint_attention_dim=16,
        caption_projection_dim=16,
        pooled_projection_dim=8,
        out_channels=4,
        pos_embed_max_size=128,
        dual_attention_layers=(0,),
        qk_norm="rms_norm",
    ).to(dtype)
    return _sd3_denoise_step(
        transformer,
        FlowMatchEulerDiscreteScheduler(shift=3.0),
        scenario,
        device,
        dtype,
        vae_scale_factor=8,
        tokenizer_max_length=4,
    )


def _load_toy(
    scenario: Scenario, paths: dict[str, str], device: str, dtype: torch.dtype
) -> LoadedPipeline:
    class ToyBlock(torch.nn.Module):
        def __init__(self, width: int) -> None:
            super().__init__()
            self.linear = torch.nn.Linear(width, width)

        def forward(self, value: Any, timestep: Any) -> Any:
            return torch.tanh(self.linear(value) + timestep)

    class ToyDenoiser(torch.nn.Module):
        _repeated_blocks = ("ToyBlock",)

        def __init__(self) -> None:
            super().__init__()
            self.blocks = torch.nn.ModuleList(ToyBlock(8) for _ in range(2))

        def forward(self, value: Any, timestep: Any) -> Any:
            for block in self.blocks:
                value = block(value, timestep)
            return value

        def compile_repeated_blocks(self, *args: Any, **kwargs: Any) -> None:
            for module in self.modules():
                if type(module).__name__ in self._repeated_blocks:
                    module.compile(*args, **kwargs)

    class ToyScheduler:
        config = {"step_scale": 0.01}

        def __init__(self, step_scale: float = 0.01) -> None:
            self.step_scale = step_scale
            self.step_index = 0

        @classmethod
        def from_config(cls, config: dict[str, Any]) -> ToyScheduler:
            return cls(**config)

        def step(self, value: Any) -> Any:
            self.step_index += 1
            return value - self.step_scale * self.step_index

    class ToyPipeline:
        def __init__(self) -> None:
            self.denoiser = ToyDenoiser()
            self.scheduler = ToyScheduler()
            self.components = {"denoiser": self.denoiser}

        def to(self, target: str) -> ToyPipeline:
            self.denoiser.to(device=target, dtype=dtype)
            return self

        @torch.no_grad()
        def __call__(
            self,
            *,
            num_inference_steps: int,
            output_type: str,
            generator: Any,
        ) -> dict[str, Any]:
            value = torch.randn(1, 8, generator=generator, device=device, dtype=dtype)
            for step in range(num_inference_steps):
                timestep = torch.tensor(float(step), device=device, dtype=dtype)
                value = self.scheduler.step(self.denoiser(value, timestep))
            return {"images": value}

    torch.manual_seed(scenario.workload.seed)
    return _finish_loading(ToyPipeline(), scenario, device)


RECIPES = _recipes()


def _matched_region_classes(
    component: Any, expected: tuple[str, ...]
) -> tuple[tuple[type, ...], int]:
    matches = [
        module for module in component.modules() if type(module).__name__ in expected
    ]
    if not matches:
        raise ValueError(
            f"no repeated compilation targets matched {expected} in {type(component).__name__}"
        )
    classes = {type(module) for module in matches}
    missing = set(expected) - {cls.__name__ for cls in classes}
    if missing:
        raise ValueError(
            f"missing repeated compilation target classes: {sorted(missing)}"
        )
    ordered = tuple(sorted(classes, key=lambda cls: (cls.__module__, cls.__qualname__)))
    return ordered, len(matches)


def _compile_kwargs(backend: str, cudagraphs: bool) -> dict[str, Any]:
    if cudagraphs and backend != "inductor":
        raise ValueError("CUDA graphs require the inductor backend")
    kwargs: dict[str, Any] = {"backend": backend, "fullgraph": True}
    if backend == "inductor":
        options = {"triton.cudagraphs": cudagraphs}
        if cudagraphs:
            # A captured partition can mask eager fallbacks in the same graph.
            options.update(
                {"graph_partition": False, "triton.cudagraph_or_error": True}
            )
        kwargs["options"] = options
    return kwargs


@contextlib.contextmanager
def configure_compilation(
    component: Any,
    mode: str,
    expected_regions: tuple[str, ...],
    backend: str,
    cudagraphs: bool,
) -> Iterator[dict[str, Any]]:
    """Configure a fresh component. Only hierarchical region markers are restored."""
    if mode not in MODES:
        raise ValueError(f"invalid compilation mode: {mode}")
    if mode == "eager":
        if cudagraphs:
            raise ValueError("CUDA graphs cannot be enabled for eager execution")
        yield {
            "compiled_targets": [],
            "matched_module_count": 0,
            "regional_entry_point": None,
        }
        return

    kwargs = _compile_kwargs(backend, cudagraphs)
    details = {
        "compiled_targets": [],
        "matched_module_count": 0,
        "regional_entry_point": None,
    }
    if mode == "full":
        component.compile(**kwargs)
        details["compiled_targets"] = [type(component).__name__]
        details["matched_module_count"] = 1
        yield details
        return

    matched_classes, matched_module_count = _matched_region_classes(
        component, expected_regions
    )
    details["compiled_targets"] = [cls.__name__ for cls in matched_classes]
    details["matched_module_count"] = matched_module_count
    if mode == "regional":
        repeated = tuple(getattr(component, "_repeated_blocks", ()))
        if callable(getattr(component, "compile_repeated_blocks", None)) and repeated:
            if set(repeated) != set(expected_regions):
                raise ValueError(
                    f"model repeated blocks {repeated} do not match recipe {expected_regions}"
                )
            component.compile_repeated_blocks(**kwargs)
            details["regional_entry_point"] = "model.compile_repeated_blocks"
        else:
            for module in component.modules():
                if type(module) in matched_classes:
                    module.compile(**kwargs)
            details["regional_entry_point"] = "explicit class selection"
        yield details
        return

    originals: dict[type, Any] = {}
    try:
        for cls in matched_classes:
            forward = cls.forward
            if not hasattr(forward, "__marked_compile_region_fn__"):
                originals[cls] = forward
                cls.forward = torch.compiler.nested_compile_region(forward)
        component.compile(**kwargs)
        details["regional_entry_point"] = "torch.compiler.nested_compile_region"
        yield details
    finally:
        for cls, forward in originals.items():
            cls.forward = forward


def _uses_accelerator(device: str) -> bool:
    accelerator = torch.accelerator.current_accelerator()
    return accelerator is not None and torch.device(device).type == accelerator.type


def _synchronize(device: str) -> None:
    if _uses_accelerator(device):
        torch.accelerator.synchronize(device)


def _timed_request(
    loaded: LoadedPipeline, device: str, *, cudagraphs: bool
) -> tuple[float, Any]:
    args, kwargs = loaded.make_request()
    _synchronize(device)
    if cudagraphs:
        torch.compiler.cudagraph_mark_step_begin()
    start = time.perf_counter()
    output = loaded.pipeline(*args, **kwargs)
    _synchronize(device)
    return time.perf_counter() - start, output


def _extract_tensor(value: Any, fields: tuple[str, ...]) -> Any:
    import numpy as np

    for field in fields:
        if isinstance(value, dict) and field in value:
            return _extract_tensor(value[field], fields)
        if hasattr(value, field):
            return _extract_tensor(getattr(value, field), fields)
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, np.ndarray):
        return torch.from_numpy(value.copy())
    if isinstance(value, (list, tuple)) and value:
        tensors = [_extract_tensor(item, fields) for item in value]
        return torch.stack(tensors)
    # Only postprocessed pipeline outputs are images, so Pillow stays optional.
    try:
        from PIL import Image
    except ImportError:
        raise TypeError(
            f"cannot extract a tensor from output type {type(value).__name__}"
        ) from None

    if isinstance(value, Image.Image):
        return torch.from_numpy(np.asarray(value).copy())
    raise TypeError(f"cannot extract a tensor from output type {type(value).__name__}")


def _tensor_summary(tensor: Any) -> dict[str, Any]:
    contiguous = tensor.contiguous().reshape(-1)
    byte_view = contiguous.view(dtype=torch.uint8)
    digest = hashlib.sha256(byte_view.numpy().tobytes()).hexdigest()
    return {"shape": list(tensor.shape), "dtype": str(tensor.dtype), "sha256": digest}


def _device_memory(device: str) -> dict[str, int | None]:
    if not _uses_accelerator(device):
        return {"allocated_bytes": None, "reserved_bytes": None}
    return {
        "allocated_bytes": torch.accelerator.max_memory_allocated(device),
        "reserved_bytes": torch.accelerator.max_memory_reserved(device),
    }


def _reset_device_memory(device: str) -> None:
    if _uses_accelerator(device):
        torch.accelerator.reset_peak_memory_stats(device)


def _compiler_diagnostics(mode: str, device: str, cudagraphs: bool) -> dict[str, Any]:
    from torch._dynamo.utils import compilation_time_metrics, counters

    counter_values = {
        category: dict(values) for category, values in counters.items() if values
    }
    unique_graphs = counters["stats"]["unique_graphs"]
    diagnostics: dict[str, Any] = {
        "counters": counter_values,
        "unique_graphs": unique_graphs,
        "compiler_times_s": {
            name: list(values) for name, values in compilation_time_metrics.items()
        },
        "cudagraph_capture_count": None,
    }
    if mode != "eager" and unique_graphs == 0:
        raise RuntimeError("torch.compile produced no compiled graphs")
    if mode == "eager" and unique_graphs != 0:
        raise RuntimeError("eager scenario unexpectedly compiled a graph")
    # Without a traced nested region, hierarchical mode is just full compilation.
    nested = "invoke_subgraph_trace" in compilation_time_metrics
    if mode == "hierarchical" and not nested:
        raise RuntimeError("hierarchical compilation produced no nested region")
    if cudagraphs:
        from torch._inductor.cudagraph_trees import get_manager

        # Reject reported skips even if other graphs were captured.
        skips = counters["inductor"]["cudagraph_skips"]
        if skips:
            raise RuntimeError(
                f"CUDA graphs were requested, but Inductor skipped them {skips} "
                "time(s); the worker log has the reasons"
            )
        index = torch.device(device).index
        manager = get_manager(index, create_if_none_exists=False)
        nodes = [] if manager is None else list(manager.get_roots())
        capture_count = 0
        while nodes:
            node = nodes.pop()
            capture_count += node.graph is not None
            for children in node.children.values():
                nodes.extend(children)
        diagnostics["cudagraph_capture_count"] = capture_count
        if capture_count == 0:
            raise RuntimeError(
                "CUDA graphs were requested, but no graph capture was recorded"
            )
    return diagnostics


def _dependency_versions(names: tuple[str, ...]) -> dict[str, str]:
    versions = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "not installed"
    return versions


def _hardware_info(device: str) -> dict[str, Any]:
    cpu_model = platform.processor()
    system_memory = None
    try:
        cpu_model = next(
            line.split(":", 1)[1].strip()
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines()
            if line.startswith("model name")
        )
    except (OSError, StopIteration):
        pass
    try:
        system_memory = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, OSError, ValueError):
        pass
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": cpu_model,
        "cpu_count": os.cpu_count(),
        "system_memory_bytes": system_memory,
        "torch_cpu_capability": torch.backends.cpu.get_cpu_capability(),
    }
    device_type = torch.device(device).type
    info["accelerator"] = device_type
    if device_type in ("cuda", "xpu"):
        props = getattr(torch, device_type).get_device_properties(device)
        info.update(accelerator=props.name, accelerator_memory_bytes=props.total_memory)
    if device_type == "cuda":
        info.update(
            {
                "compute_capability": f"{props.major}.{props.minor}",
                "cuda_compiled_version": torch.version.cuda,
                "hip_compiled_version": torch.version.hip,
            }
        )
    return info


def _relevant_environment() -> dict[str, str]:
    # Only record known tuning options; compiler-prefixed variables can contain
    # credentials (for example, a remote cache URL).
    names = (
        "CUDA_VISIBLE_DEVICES",
        "MKL_NUM_THREADS",
        "OMP_NUM_THREADS",
        "PYTORCH_ALLOC_CONF",
        "PYTORCH_CUDA_ALLOC_CONF",
        "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE",
        "TORCHINDUCTOR_COMPILE_THREADS",
        "TORCHINDUCTOR_FX_GRAPH_CACHE",
        "TORCHINDUCTOR_MAX_AUTOTUNE",
        "TORCHINDUCTOR_MAX_AUTOTUNE_GEMM",
        "TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_BACKENDS",
    )
    return {name: os.environ[name] for name in names if name in os.environ}


def _validate_worker_scenario(scenario: Scenario, device: str) -> None:
    if scenario.mode not in MODES:
        raise ValueError(f"invalid compilation mode: {scenario.mode}")
    if scenario.workload.name not in WORKLOADS:
        raise ValueError(f"invalid workload: {scenario.workload.name}")
    if scenario.workload.output_boundary not in OUTPUT_BOUNDARIES:
        raise ValueError(
            f"invalid output boundary: {scenario.workload.output_boundary}"
        )
    if scenario.execution.warmups < 0:
        raise ValueError("--warmups must be non-negative")
    if scenario.execution.repetitions < 1:
        raise ValueError("--repetitions must be positive")
    timeout = scenario.execution.timeout_s
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("--timeout must be finite and positive")
    if (
        scenario.execution.num_threads is not None
        and scenario.execution.num_threads < 1
    ):
        raise ValueError("--num-threads must be positive")
    if scenario.execution.cudagraphs:
        if scenario.mode == "eager":
            raise ValueError("CUDA graphs cannot be enabled for eager execution")
        if scenario.execution.backend != "inductor":
            raise ValueError("--cudagraphs requires --backend inductor")
        if not device.startswith("cuda"):
            raise ValueError(f"--cudagraphs requires a CUDA device, got {device}")
        if scenario.execution.warmups < 1:
            raise ValueError("--cudagraphs requires at least one warmup request")


def execute_scenario(
    scenario: Scenario, sample_path: str | None = None
) -> dict[str, Any]:
    from torch._dynamo.utils import (
        calculate_time_spent,
        compilation_time_metrics,
        counters,
    )
    from torch._functorch import config as functorch_config
    from torch._inductor import config as inductor_config

    device, dtype_name, dtype = _resolve_device_and_dtype(scenario)
    _validate_worker_scenario(scenario, device)
    cudagraphs = scenario.execution.cudagraphs
    if scenario.execution.num_threads is not None:
        torch.set_num_threads(scenario.execution.num_threads)

    loader = RECIPES[scenario.workload.name][scenario.model.name].loader
    paths = _prefetch(scenario.model.artifacts)
    # Start the device runtime outside the setup timer; synchronizing and
    # resetting peaks are no-ops on an uninitialized indexed device ("cuda:0").
    torch.empty(0, device=device)
    _synchronize(device)
    _reset_device_memory(device)
    setup_start = time.perf_counter()
    loaded = loader(scenario, paths, device, dtype)
    _synchronize(device)
    setup_s = time.perf_counter() - setup_start
    setup_memory = _device_memory(device)
    torch._dynamo.reset()
    counters.clear()

    compile_start = time.perf_counter()
    with (
        torch._dynamo.config.patch(suppress_errors=False),
        configure_compilation(
            loaded.component,
            scenario.mode,
            scenario.model.repeated_block_classes,
            scenario.execution.backend,
            cudagraphs,
        ) as compile_details,
    ):
        compile_setup_s = time.perf_counter() - compile_start
        with torch.inference_mode():
            first_request_s, output = _timed_request(
                loaded, device, cudagraphs=cudagraphs
            )
            if scenario.mode != "eager" and counters["stats"]["unique_graphs"] == 0:
                raise RuntimeError("first request completed without compiling a graph")
            del output
            for _ in range(scenario.execution.warmups):
                _, output = _timed_request(loaded, device, cudagraphs=cudagraphs)
                del output
            # Exclude compilation, autotuning, and CUDA graph recording transients.
            _reset_device_memory(device)
            graphs_before_measurement = counters["stats"]["unique_graphs"]
            metric_counts = {
                name: len(values) for name, values in compilation_time_metrics.items()
            }
            samples = []
            for repetition in range(scenario.execution.repetitions):
                duration, output = _timed_request(loaded, device, cudagraphs=cudagraphs)
                samples.append(duration)
                if repetition + 1 < scenario.execution.repetitions:
                    del output
            new_compiler_metrics = {
                name: values[metric_counts.get(name, 0) :]
                for name, values in compilation_time_metrics.items()
                if len(values) > metric_counts.get(name, 0)
            }
            new_graphs = counters["stats"]["unique_graphs"] - graphs_before_measurement
            if new_graphs or new_compiler_metrics:
                raise RuntimeError(
                    "compiler activity during steady-state measurement: "
                    f"new_graphs={new_graphs}, phases={sorted(new_compiler_metrics)}"
                )
        request_memory = _device_memory(device)
        diagnostics = _compiler_diagnostics(scenario.mode, device, cudagraphs)
        compile_time_s = calculate_time_spent()["total_wall_time"]

    tensor = _extract_tensor(output, loaded.output_fields)
    output_summary = _tensor_summary(tensor)
    reference_error = None
    if sample_path is not None:
        torch.save(tensor, sample_path)
        if scenario.mode == "eager" and loaded.high_precision_reference is not None:
            del output
            # Float64 weights alone need 4x the default bfloat16 storage.
            # Preserve the timings even if the reference exhausts memory.
            try:
                with torch.inference_mode():
                    reference = loaded.high_precision_reference().detach().cpu()
            except Exception as error:
                reference_error = f"{type(error).__name__}: {error}"
                traceback.print_exc()
            else:
                torch.save(reference, _reference_path(sample_path))
    median_s = statistics.median(samples)
    mad_s = statistics.median(abs(sample - median_s) for sample in samples)
    compile_options = (
        _compile_kwargs(scenario.execution.backend, cudagraphs)
        if scenario.mode != "eager"
        else {}
    )
    return {
        "scenario_id": scenario.scenario_id,
        "status": "success",
        "error": None,
        "model": dataclasses.asdict(scenario.model),
        "workload": dataclasses.asdict(scenario.workload),
        "workload_details": loaded.workload_details,
        "execution": dataclasses.asdict(scenario.execution),
        "mode": scenario.mode,
        "pid": os.getpid(),
        "device": device,
        "dtype": dtype_name,
        "compiled_component": (
            f"pipeline.{scenario.model.component_attr}"
            if scenario.workload.name == "pipeline"
            else scenario.model.component_attr
        )
        if scenario.mode != "eager"
        else None,
        "compiled_targets": compile_details["compiled_targets"],
        "matched_module_count": compile_details["matched_module_count"],
        "regional_entry_point": compile_details["regional_entry_point"],
        "effective_compile_options": compile_options,
        "model_setup_s": setup_s,
        "compile_wrapper_setup_s": compile_setup_s,
        "compile_time_s": compile_time_s,
        "compile_time_definition": (
            "Dynamo frame and backward compilation wall time, excluding runtime "
            "autotuning and CUDA graph recording"
        ),
        "first_request_s": first_request_s,
        "steady_state_samples_s": samples,
        "steady_state_median_s": median_s,
        "steady_state_mad_s": mad_s,
        "setup_device_peak": setup_memory,
        "request_device_peak": request_memory,
        "device_memory_definition": (
            "allocator allocated/reserved process peaks; request peaks cover "
            "steady-state requests and include resident model state"
            if _uses_accelerator(device)
            else "unavailable on CPU"
        ),
        "compiler_diagnostics": diagnostics,
        "output_summary": output_summary,
        "output_check": "not requested",
        "reference_error": reference_error,
        "dependencies": _dependency_versions(scenario.model.dependencies),
        "torch": {
            "version": torch.__version__,
            "git_version": torch.version.git_version,
            "cuda": torch.version.cuda,
            "build_config": torch.__config__.show(),
        },
        "python_version": platform.python_version(),
        "hardware": _hardware_info(device),
        "environment": _relevant_environment(),
        "compiler_caches": {
            "force_disabled": inductor_config.force_disable_caches,
            "fx_graph": inductor_config.fx_graph_cache,
            "fx_graph_remote": inductor_config.fx_graph_remote_cache,
            "autograd": functorch_config.enable_autograd_cache,
            "autograd_remote": functorch_config.enable_remote_autograd_cache,
            "autotune_local": inductor_config.autotune_local_cache,
            "autotune_remote": inductor_config.autotune_remote_cache,
            "bundled_autotune_remote": inductor_config.bundled_autotune_remote_cache,
            "gemm_autotune_remote": inductor_config.remote_gemm_autotune_cache,
            "dynamo_pgo_local": torch._dynamo.config.automatic_dynamic_local_pgo,
            "dynamo_pgo_remote": torch._dynamo.config.automatic_dynamic_remote_pgo,
        },
    }


def _scenario_to_dict(scenario: Scenario) -> dict[str, Any]:
    return dataclasses.asdict(scenario)


def _scenario_from_dict(value: dict[str, Any]) -> Scenario:
    model_value = dict(value["model"])
    model_value["repeated_block_classes"] = tuple(model_value["repeated_block_classes"])
    model_value["dependencies"] = tuple(model_value["dependencies"])
    model_value["artifacts"] = tuple(
        ModelArtifact(
            **dict(
                artifact,
                ignore_patterns=tuple(artifact.get("ignore_patterns", ())),
                allow_patterns=tuple(artifact.get("allow_patterns", ())),
            )
        )
        for artifact in model_value["artifacts"]
    )
    return Scenario(
        model=ModelConfig(**model_value),
        workload=WorkloadConfig(**value["workload"]),
        execution=ExecutionConfig(**value["execution"]),
        mode=value["mode"],
    )


def _write_json(path: str | Path, value: Any) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as file:
        json.dump(value, file, indent=2)
    temporary.replace(output)


def _worker_main(config_path: str) -> int:
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    scenario = _scenario_from_dict(config["scenario"])
    result_path = config["result_path"]
    try:
        result = execute_scenario(scenario, config.get("sample_path"))
    except BaseException as error:
        result = _failure_result(scenario, "failed", f"{type(error).__name__}: {error}")
        result["pid"] = os.getpid()
        _write_json(result_path, result)
        traceback.print_exc()
        return 1
    _write_json(result_path, result)
    return 0


def _failure_result(scenario: Scenario, status: str, error: str) -> dict[str, Any]:
    # A failed attempt must use the same dashboard series as a successful one.
    device, dtype = _device_and_dtype_names(scenario)
    return {
        **_scenario_to_dict(scenario),
        "scenario_id": scenario.scenario_id,
        "status": status,
        "error": error,
        "device": device,
        "dtype": dtype,
        "torch": {"version": torch.__version__},
    }


def _validate_worker_result(
    result: Any, scenario_id: str, scenario: Scenario | None = None
) -> None:
    if not isinstance(result, dict) or result.get("scenario_id") != scenario_id:
        raise ValueError("worker result has the wrong scenario id")
    status = result.get("status")
    if status not in STATUS_VALUES:
        raise ValueError(f"malformed status: {status!r}")
    for name in (
        "model",
        "workload",
        "workload_details",
        "execution",
        "compiler_diagnostics",
        "setup_device_peak",
        "request_device_peak",
        "output_summary",
    ):
        if (status == "success" or name in result) and not isinstance(
            result.get(name), dict
        ):
            raise ValueError(f"malformed {name}: expected an object")
    if "torch" in result:
        info = result["torch"]
        if (
            not isinstance(info, dict)
            or not isinstance(info.get("version"), str)
            or not info["version"]
        ):
            raise ValueError("malformed torch metadata: expected a version string")
    if status != "success":
        if not isinstance(result.get("error"), str):
            raise ValueError("failed worker result is missing an error message")
        return

    if result.get("mode") not in MODES:
        raise ValueError(f"malformed mode: {result.get('mode')!r}")
    if result["workload"].get("name") not in WORKLOADS:
        raise ValueError(f"malformed workload: {result['workload'].get('name')!r}")
    for name, value in (
        ("model.name", result["model"].get("name")),
        ("execution.backend", result["execution"].get("backend")),
        ("execution.dtype", result["execution"].get("dtype")),
        ("dtype", result.get("dtype")),
        ("device", result.get("device")),
    ):
        if not isinstance(value, str) or not value:
            raise ValueError(f"malformed {name}: expected a nonempty string")
    if result["workload"].get("output_boundary") not in OUTPUT_BOUNDARIES:
        raise ValueError("malformed output boundary")
    targets = result.get("compiled_targets", [])
    if not isinstance(targets, list) or any(
        not isinstance(target, str) for target in targets
    ):
        raise ValueError("malformed compiled targets")
    if result["mode"] != "eager" and not targets:
        raise ValueError("missing compiled targets")
    graphs = result["compiler_diagnostics"].get("unique_graphs")
    eager = result["mode"] == "eager"
    if type(graphs) is not int or graphs < 0 or (graphs == 0) != eager:
        raise ValueError("missing or inconsistent compiled graph count")
    summary = result["output_summary"]
    if (
        not isinstance(summary.get("shape"), list)
        or not isinstance(summary.get("dtype"), str)
        or not isinstance(summary.get("sha256"), str)
    ):
        raise ValueError("missing output summary fields")
    if scenario is not None:
        declared = _scenario_to_dict(scenario)
        for name in ("model", "workload", "execution", "mode"):
            actual = json.dumps(result.get(name), sort_keys=True)
            if actual != json.dumps(declared[name], sort_keys=True):
                raise ValueError(f"worker result does not match requested {name}")
        expected = dict(zip(("device", "dtype"), _device_and_dtype_names(scenario)))
        for name, value in expected.items():
            if result[name] != value:
                raise ValueError(f"worker result has unexpected {name}: {result[name]}")

    timings = {
        name: [result.get(name)]
        for name in (
            "model_setup_s",
            "compile_wrapper_setup_s",
            "compile_time_s",
            "first_request_s",
            "steady_state_median_s",
            "steady_state_mad_s",
        )
    }
    samples = result.get("steady_state_samples_s")
    repetitions = result["execution"].get("repetitions")
    if (
        type(repetitions) is not int
        or repetitions < 1
        or not isinstance(samples, list)
        or len(samples) != repetitions
    ):
        raise ValueError("missing or wrong number of steady-state samples")
    timings["steady_state_samples_s"] = samples
    compiler_times = result["compiler_diagnostics"].get("compiler_times_s")
    if not isinstance(compiler_times, dict):
        raise ValueError("malformed compiler_times_s: expected an object")
    timings.update(
        {f"compiler_times_s.{name}": values for name, values in compiler_times.items()}
    )
    for name, values in timings.items():
        if not isinstance(values, list) or any(
            type(value) not in (int, float)
            or value < 0
            or (isinstance(value, float) and not math.isfinite(value))
            for value in values
        ):
            raise ValueError(f"malformed {name}: expected finite non-negative values")
    for phase in ("setup", "request"):
        memory = result[f"{phase}_device_peak"]
        for kind in ("allocated_bytes", "reserved_bytes"):
            if kind not in memory:
                raise ValueError(f"missing {phase} {kind}")
            value = memory[kind]
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError(f"malformed {phase} {kind}: {value!r}")


def run_worker_process(
    scenario: Scenario,
    command: list[str],
    result_path: str | Path,
    log_path: str | Path,
    timeout_s: float,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    log = Path(log_path)
    result_file = Path(result_path)
    with contextlib.ExitStack() as stack:
        try:
            log.parent.mkdir(parents=True, exist_ok=True)
            result_file.unlink(missing_ok=True)
            # Preserve the previous run's log if the worker is interrupted.
            temporary = stack.enter_context(tempfile.TemporaryDirectory(dir=log.parent))
            pending_log = Path(temporary) / log.name
            log_file = stack.enter_context(pending_log.open("w", encoding="utf-8"))
            process = subprocess.Popen(
                command,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                text=True,
                env=env,
                start_new_session=sys.platform != "win32",
            )
        except OSError as error:
            return _failure_result(
                scenario, "failed", f"could not start worker: {error}"
            )
        timed_out = False
        try:
            process.wait(timeout=timeout_s)
        except BaseException as error:
            try:
                with contextlib.suppress(ProcessLookupError):
                    if sys.platform == "win32":
                        process.kill()
                    else:
                        os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=30)
            except (OSError, subprocess.TimeoutExpired) as cleanup_error:
                error.add_note(f"could not reap worker {process.pid}: {cleanup_error}")
                raise error from cleanup_error
            if not isinstance(error, subprocess.TimeoutExpired):
                raise
            timed_out = True
        log_file.close()
        pending_log.replace(log)
    if timed_out:
        return _failure_result(
            scenario,
            "timed_out",
            f"worker exceeded {timeout_s:g}s; log: {log}",
        )
    # A worker that wrote its own result reports it, even if it then crashed.
    if not result_file.exists() and process.returncode < 0:
        signum = -process.returncode
        status = "killed" if signum in (signal.SIGKILL, signal.SIGTERM) else "failed"
        return _failure_result(
            scenario,
            status,
            f"worker terminated by signal {signum}; log: {log}",
        )
    if not result_file.exists():
        return _failure_result(
            scenario,
            "missing",
            f"worker exited {process.returncode} without a result; log: {log}",
        )
    try:
        result = json.loads(result_file.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        return _failure_result(
            scenario,
            "malformed",
            f"could not read worker result: {error}; log: {log}",
        )
    try:
        _validate_worker_result(result, scenario.scenario_id, scenario)
    except ValueError as error:
        return _failure_result(
            scenario,
            "malformed",
            f"{error}; log: {log}",
        )
    if process.returncode and result.get("status") == "success":
        return _failure_result(
            scenario,
            "malformed",
            f"worker exited {process.returncode} but reported success; log: {log}",
        )
    if result["status"] != "success":
        return _failure_result(scenario, result["status"], result["error"])
    result.setdefault("torch", {"version": torch.__version__})
    return result


def validate_scenario_results(
    declared_scenario_ids: list[str], results: list[dict[str, Any]]
) -> list[str]:
    errors = []
    if len(declared_scenario_ids) != len(set(declared_scenario_ids)):
        errors.append("declared scenario ids contain duplicates")
    by_id: dict[str, list[dict[str, Any]]] = {}
    for result in results:
        scenario_id = result.get("scenario_id") if isinstance(result, dict) else None
        if not isinstance(scenario_id, str):
            errors.append("malformed result without a string scenario_id")
            continue
        by_id.setdefault(scenario_id, []).append(result)
    for scenario_id in declared_scenario_ids:
        matches = by_id.get(scenario_id, [])
        if not matches:
            errors.append(f"missing result for {scenario_id}")
            continue
        if len(matches) > 1:
            errors.append(f"duplicate results for {scenario_id}")
            continue
        result = matches[0]
        try:
            _validate_worker_result(result, scenario_id)
        except ValueError as error:
            errors.append(f"malformed result for {scenario_id}: {error}")
            continue
        status = result["status"]
        if status != "success":
            errors.append(
                f"{scenario_id} {status}: {result.get('error', 'unknown error')}"
            )
            continue
    unexpected = set(by_id) - set(declared_scenario_ids)
    for scenario_id in sorted(unexpected):
        errors.append(f"unexpected result for {scenario_id}")
    return errors


def _check_pipeline_output(actual: Any, eager: Any) -> str:
    if actual.shape != eager.shape or actual.dtype != eager.dtype:
        raise AssertionError(
            f"output {actual.dtype}{list(actual.shape)} does not match "
            f"eager {eager.dtype}{list(eager.shape)}"
        )
    if not actual.isfinite().all():
        raise AssertionError("output contains non-finite values")
    if not actual.any():
        raise AssertionError("output is all zeros")
    # Rounding differences compound over many low-precision denoising steps, and
    # postprocessed outputs are quantized, so a fixed tolerance would reject
    # correct compilations. The difference is reported, not bounded.
    expected = eager.double()
    difference = ((actual.double() - expected).norm() / expected.norm()).item()
    if not math.isfinite(difference):
        raise ValueError("non-finite relative RMS difference")
    return f"unbounded: relative RMS difference vs eager {difference:.3g}"


def _load_sample(path: Path) -> torch.Tensor:
    try:
        sample = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as error:
        # Truncated pickles can also raise IndexError or struct.error.
        raise ValueError(f"could not read output: {error}") from error
    if not isinstance(sample, torch.Tensor):
        raise ValueError("output is not a tensor")
    if (
        sample.device.type != "cpu"
        or sample.layout != torch.strided
        or sample.is_quantized
    ):
        raise ValueError("expected a dense CPU tensor")
    return sample


def _reference_path(sample_path: str | Path) -> Path:
    return Path(sample_path).with_suffix(".reference.pt")


# dtype -> (multiplier on eager's error, floor relative to the reference norm).
# The multipliers match the RMSE check in torch._dynamo.utils.same; the floors
# are a tenth of torch.testing's default rtol for each dtype.
PREDICTION_TOLERANCES = {
    "torch.bfloat16": (3.0, 1.6e-3),
    "torch.float16": (3.0, 1e-4),
    "torch.float32": (2.0, 1.3e-7),
}


def _check_prediction(actual: Any, eager: Any, high_precision: Any) -> str:
    if actual.shape != eager.shape or actual.dtype != eager.dtype:
        raise AssertionError(
            f"prediction {actual.dtype}{list(actual.shape)} does not match "
            f"eager {eager.dtype}{list(eager.shape)}"
        )
    if high_precision.shape != actual.shape:
        raise AssertionError(
            f"reference {list(high_precision.shape)} does not match "
            f"prediction {list(actual.shape)}"
        )
    if not actual.isfinite().all():
        raise AssertionError("prediction contains non-finite values")
    # Low-precision eager and compiled predictions each carry rounding error that
    # grows with depth, so a fixed bound on their difference either misses bugs
    # or rejects correct programs. Instead, the compiled error against a
    # higher-precision forward is bounded by a multiple of eager's error.
    if high_precision.dtype != torch.float64:
        raise AssertionError("expected a float64 reference")
    if str(actual.dtype) not in PREDICTION_TOLERANCES:
        raise AssertionError(f"unsupported prediction dtype {actual.dtype}")
    high = high_precision
    scale = high.norm().item()
    compiled_error = (actual.double() - high).norm().item()
    eager_error = (eager.double() - high).norm().item()
    multiplier, floor = PREDICTION_TOLERANCES[str(actual.dtype)]
    # As in same(), noise dominates the error of small tensors.
    if actual.numel() < 1000:
        multiplier = 3.0
    bound = multiplier * eager_error + floor * scale
    if not math.isfinite(bound) or not math.isfinite(compiled_error):
        raise AssertionError("non-finite prediction error or bound")
    norm = scale or 1.0
    summary = (
        f"relative RMS error vs {high_precision.dtype} {compiled_error / norm:.3g}, "
        f"bound {multiplier:g} x eager {eager_error / norm:.3g} + {floor:g}"
    )
    if compiled_error > bound:
        raise AssertionError(summary)
    return f"passed: {summary}"


def _compare_outputs(
    scenarios: list[Scenario],
    results: list[dict[str, Any]],
    sample_paths: dict[str, Path],
) -> None:
    references = [scenario for scenario in scenarios if scenario.mode == "eager"]
    if len(references) != 1:
        raise ValueError(
            "--check-outputs requires an eager scenario and only one reference"
        )
    eager = references[0]
    for scenario in scenarios:
        if (
            scenario.model != eager.model
            or scenario.workload != eager.workload
            or _device_and_dtype_names(scenario) != _device_and_dtype_names(eager)
        ):
            raise ValueError(
                "output comparison requires matching model, workload, device and dtype"
            )
    by_id = {result["scenario_id"]: result for result in results}
    # Missing results are accounted for by validate_scenario_results.
    eager_result = by_id.get(eager.scenario_id, {})
    reference = high_precision = None
    reference_error = eager_result.get("reference_error")
    denoiser = eager.workload.output_boundary == "denoiser_prediction"
    eager_requests = (eager.execution.warmups, eager.execution.repetitions)
    if eager_result.get("status") == "success":
        try:
            eager_path = sample_paths[eager.scenario_id]
            reference = _load_sample(eager_path)
            if denoiser and reference_error is None:
                high_precision = _load_sample(_reference_path(eager_path))
        except (KeyError, ValueError) as error:
            eager_result["status"] = "failed"
            eager_result["error"] = (
                f"could not load eager output for comparison: {error}"
            )
            eager_result["output_check"] = "failed"
        else:
            # A NaN-filled latent decodes to an all-zero image, so both mark a
            # broken eager run rather than a usable reference.
            if not reference.isfinite().all():
                problem = "eager output contains non-finite values"
            elif not reference.any():
                problem = "eager output is all zeros"
            else:
                problem = None
            if problem is not None:
                eager_result.update(status="failed", error=problem)
                eager_result["output_check"] = "failed"
            else:
                if high_precision is not None and not high_precision.isfinite().all():
                    reference_error = "it contains non-finite values"
                    eager_result["reference_error"] = reference_error
                eager_result["output_check"] = (
                    "reference" if reference_error is None else "reference failed"
                )
    unavailable = None
    if eager_result.get("status") != "success":
        unavailable = "output comparison requires a successful eager reference"
    elif reference_error is not None:
        unavailable = f"eager high-precision reference failed: {reference_error}"
    for scenario in scenarios:
        if scenario.mode == "eager":
            continue
        result = by_id.get(scenario.scenario_id, {})
        if result.get("status") != "success":
            continue
        if unavailable is not None:
            result.update(
                status="failed", error=unavailable, output_check="reference unavailable"
            )
            continue
        # The reference recomputes eager's last request, and each denoiser
        # request uses the next timestep, so both must issue the same requests.
        requests = (scenario.execution.warmups, scenario.execution.repetitions)
        if denoiser and requests != eager_requests:
            result.update(
                status="failed",
                error="eager and compiled ran different numbers of requests",
                output_check="failed",
            )
            continue
        try:
            actual = _load_sample(sample_paths[scenario.scenario_id])
            if denoiser:
                check = _check_prediction(actual, reference, high_precision)
            else:
                check = _check_pipeline_output(actual, reference)
        except (AssertionError, KeyError, RuntimeError, ValueError) as error:
            result["status"] = "failed"
            result["error"] = f"output sanity check failed: {error}"
            result["output_check"] = "failed"
        else:
            result["output_check"] = check


def _provenance(result: dict[str, Any]) -> dict[str, Any]:
    excluded = {
        "status",
        "error",
        "traceback",
        "model_setup_s",
        "compile_wrapper_setup_s",
        "compile_time_s",
        "first_request_s",
        "steady_state_samples_s",
        "steady_state_median_s",
        "steady_state_mad_s",
        "setup_device_peak",
        "request_device_peak",
    }
    return {name: value for name, value in result.items() if name not in excluded}


def _dashboard_backend(result: dict[str, Any]) -> str:
    execution = result.get("execution", {})
    mode = result.get("mode", "unknown")
    if mode == "eager":
        return "eager"
    graphs = "cudagraphs" if execution.get("cudagraphs") else "no_cudagraphs"
    return f"{execution.get('backend', 'unknown')}_{mode}_{graphs}"


def dashboard_records(result: dict[str, Any]) -> list[dict[str, Any]]:
    model = result.get("model", {})
    # Records are published, so they carry identifying scalars only; full
    # provenance, including local paths and errors, stays in the CSV and logs.
    extra_info = {
        "device": result.get("device"),
        "mode": result.get("mode"),
        "cudagraphs": result.get("execution", {}).get("cudagraphs"),
        "output_boundary": result.get("workload", {}).get("output_boundary"),
        "checkpoint_revision": model.get("revision"),
        "torch_version": result.get("torch", {}).get("version"),
    }
    benchmark = {
        "name": BENCHMARK_NAME,
        "mode": "inference",
        "dtype": result.get("dtype", "unknown"),
        "extra_info": extra_info,
    }
    name = model.get("name", result["scenario_id"].split(":", 1)[0])
    workload = result.get("workload", {})
    overrides = workload.get("overrides", {})
    label = _workload_label(workload.get("name", "unknown"), overrides)
    builtin = model.get("checkpoint", "").startswith("builtin://")
    model_record = {
        # Dashboards key on the model name, so it carries the workload and any
        # overridden parameters.
        "name": f"{name}:{label}",
        "type": "micro-benchmark" if builtin else "OSS model",
        "backend": _dashboard_backend(result),
        "origins": ["pytorch"] if builtin else ["huggingface"],
    }
    if result.get("status") != "success":
        status = result.get("status", "malformed")
        return [
            {
                "benchmark": benchmark,
                "model": model_record,
                "metric": {
                    "name": "scenario_status",
                    "extra_info": {"benchmark_values": [status]},
                },
            }
        ]

    # Per-phase compiler timings are keyed by internal function names, so only
    # their total is published; the CSV keeps the breakdown.
    metrics: list[tuple[str, list[float]]] = [
        ("model_setup_s", [result["model_setup_s"]]),
        ("compile_wrapper_setup_s", [result["compile_wrapper_setup_s"]]),
        ("compile_time_s", [result["compile_time_s"]]),
        ("first_request_s", [result["first_request_s"]]),
        ("steady_state_latency_s", result["steady_state_samples_s"]),
        ("steady_state_median_s", [result["steady_state_median_s"]]),
        ("steady_state_mad_s", [result["steady_state_mad_s"]]),
    ]
    for phase in ("setup", "request"):
        memory = result[f"{phase}_device_peak"]
        for kind in ("allocated_bytes", "reserved_bytes"):
            if memory[kind] is not None:
                metrics.append((f"{phase}_peak_{kind}", [memory[kind]]))
    return [
        {
            "benchmark": benchmark,
            "model": model_record,
            "metric": {"name": name, "benchmark_values": values},
        }
        for name, values in metrics
    ]


def _csv_value(value: Any) -> Any:
    return f"{value:.6f}" if isinstance(value, float) else value


def _output_paths(csv_path: str | Path) -> tuple[Path, Path]:
    csv_output = Path(csv_path)
    json_output = csv_output.with_suffix(".json")
    if csv_output.suffix.lower() == ".json":
        raise ValueError("CSV output path must not end in .json")
    return csv_output, json_output


def write_outputs(csv_path: str | Path, results: list[dict[str, Any]]) -> Path:
    csv_output, json_output = _output_paths(csv_path)
    csv_output.parent.mkdir(parents=True, exist_ok=True)
    headers = [
        "scenario_id",
        "status",
        "error",
        "model",
        "workload",
        "mode",
        "backend",
        "cudagraphs",
        "device",
        "dtype",
        "output_boundary",
        "checkpoint_revision",
        "height",
        "width",
        "requested_batch_size",
        "effective_batch_size",
        "conditioning_length",
        "guidance_scale",
        "compiled_component",
        "compiled_targets",
        "model_setup_s",
        "compile_wrapper_setup_s",
        "compile_time_s",
        "first_request_s",
        "steady_state_median_s",
        "steady_state_mad_s",
        "steady_state_samples_s",
        "setup_peak_allocated_bytes",
        "setup_peak_reserved_bytes",
        "request_peak_allocated_bytes",
        "request_peak_reserved_bytes",
        "compiler_times_s",
        "provenance",
    ]
    with csv_output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=headers, lineterminator="\n")
        writer.writeheader()
        for result in results:
            model = result.get("model", {})
            workload = result.get("workload", {})
            setup_memory = result.get("setup_device_peak", {})
            request_memory = result.get("request_device_peak", {})
            compiler = result.get("compiler_diagnostics", {})
            details = result.get("workload_details", {})
            parameters = workload.get("parameters", {})
            writer.writerow(
                {
                    "scenario_id": result.get("scenario_id"),
                    "status": result.get("status"),
                    "error": result.get("error"),
                    "model": model.get("name"),
                    "workload": workload.get("name"),
                    "mode": result.get("mode"),
                    "backend": _dashboard_backend(result),
                    "cudagraphs": result.get("execution", {}).get("cudagraphs"),
                    "device": result.get("device"),
                    "dtype": result.get("dtype"),
                    "output_boundary": workload.get("output_boundary"),
                    "checkpoint_revision": model.get("revision"),
                    **{
                        name: details.get(name, parameters.get(name))
                        for name in (
                            "height",
                            "width",
                            "effective_batch_size",
                            "conditioning_length",
                            "guidance_scale",
                        )
                    },
                    # Failed workers report no details; the request still has one.
                    "requested_batch_size": details.get(
                        "requested_batch_size", parameters.get("num_images_per_prompt")
                    ),
                    "compiled_component": result.get("compiled_component"),
                    "compiled_targets": json.dumps(result.get("compiled_targets")),
                    "model_setup_s": _csv_value(result.get("model_setup_s")),
                    "compile_wrapper_setup_s": _csv_value(
                        result.get("compile_wrapper_setup_s")
                    ),
                    "compile_time_s": _csv_value(result.get("compile_time_s")),
                    "first_request_s": _csv_value(result.get("first_request_s")),
                    "steady_state_median_s": _csv_value(
                        result.get("steady_state_median_s")
                    ),
                    "steady_state_mad_s": _csv_value(result.get("steady_state_mad_s")),
                    "steady_state_samples_s": json.dumps(
                        result.get("steady_state_samples_s")
                    ),
                    "setup_peak_allocated_bytes": setup_memory.get("allocated_bytes"),
                    "setup_peak_reserved_bytes": setup_memory.get("reserved_bytes"),
                    "request_peak_allocated_bytes": request_memory.get(
                        "allocated_bytes"
                    ),
                    "request_peak_reserved_bytes": request_memory.get("reserved_bytes"),
                    "compiler_times_s": json.dumps(compiler.get("compiler_times_s")),
                    "provenance": json.dumps(_provenance(result)),
                }
            )
    with json_output.open("w", encoding="utf-8") as file:
        for result in results:
            for record in dashboard_records(result):
                print(json.dumps(record), file=file)
    return json_output


def _execution_from_args(args: argparse.Namespace) -> ExecutionConfig:
    return ExecutionConfig(
        backend=args.backend,
        cudagraphs=args.cudagraphs,
        warmups=args.warmups,
        repetitions=args.repetitions,
        timeout_s=args.timeout,
        device=args.device,
        dtype=args.dtype,
        num_threads=args.num_threads,
    )


def _workload_from_args(args: argparse.Namespace, recipe: Recipe) -> WorkloadConfig:
    overrides = {}
    for dest, parameter in WORKLOAD_OVERRIDES.items():
        value = getattr(args, dest)
        if value is None:
            continue
        flag = "--" + dest.replace("_", "-")
        if parameter not in recipe.tunable_parameters:
            raise ValueError(
                f"{flag} is not supported for {recipe.model.name} {recipe.workload.name}"
            )
        if isinstance(value, float):
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{flag} must be finite and non-negative")
        elif value < 1:
            raise ValueError(f"{flag} must be positive")
        default = recipe.workload.parameters[parameter]
        if recipe.workload.name == "denoise_step" and parameter == "guidance_scale":
            # A denoiser forward only sees whether CFG (scale > 1) doubles the batch,
            # so equivalent scales share a scenario identity.
            value = default if (value > 1) == (default > 1) else max(value, 1.0)
        if value != default:
            overrides[parameter] = value
    parameters = {**recipe.workload.parameters, **overrides}
    multiple = recipe.size_multiple
    if parameters.get("height", 0) % multiple or parameters.get("width", 0) % multiple:
        raise ValueError(f"--height and --width must be multiples of {multiple}")
    return dataclasses.replace(
        recipe.workload, parameters=parameters, overrides=overrides
    )


def _selected_modes(values: list[str]) -> tuple[str, ...]:
    if "all" in values and len(values) != 1:
        raise ValueError("--mode all cannot be combined with another --mode")
    modes = MODES if "all" in values else tuple(values)
    if len(modes) != len(set(modes)):
        raise ValueError("each mode may be requested only once")
    return modes


def _run_scenarios(
    scenarios: list[Scenario], output: Path, check_outputs: bool
) -> tuple[list[dict[str, Any]], list[str]]:
    log_dir = output.with_name(output.stem + "_logs")
    if log_dir.is_symlink():
        raise ValueError(f"cannot write worker logs to {log_dir}")
    results = []
    sample_paths: dict[str, Path] = {}
    try:
        with tempfile.TemporaryDirectory(prefix="diffusion-benchmark-") as temporary:
            root = Path(temporary)
            for index, scenario in enumerate(scenarios):
                scenario_dir = root / str(index)
                scenario_dir.mkdir()
                result_path = scenario_dir / "result.json"
                sample_path = scenario_dir / "output.pt"
                sample_paths[scenario.scenario_id] = sample_path
                config_path = scenario_dir / "config.json"
                _write_json(
                    config_path,
                    {
                        "scenario": _scenario_to_dict(scenario),
                        "result_path": str(result_path),
                        "sample_path": str(sample_path) if check_outputs else None,
                    },
                )
                cache_dir = scenario_dir / "compiler-cache"
                env = os.environ.copy()
                env.update(
                    {
                        "TORCHINDUCTOR_CACHE_DIR": str(cache_dir),
                        "TORCHINDUCTOR_FORCE_DISABLE_CACHES": "0",
                        "TORCH_COMPILE_FORCE_DISABLE_CACHES": "0",
                        "TRITON_CACHE_DIR": str(cache_dir / "triton"),
                        "TORCHINDUCTOR_FX_GRAPH_CACHE": "0",
                        "TORCHINDUCTOR_AUTOGRAD_CACHE": "0",
                        "TORCHINDUCTOR_FX_GRAPH_REMOTE_CACHE": "0",
                        "TORCHINDUCTOR_AUTOGRAD_REMOTE_CACHE": "0",
                        "TORCHINDUCTOR_AUTOTUNE_REMOTE_CACHE": "0",
                        "TORCHINDUCTOR_BUNDLED_AUTOTUNE_REMOTE_CACHE": "0",
                        "TORCH_DYNAMO_AUTOMATIC_DYNAMIC_REMOTE_PGO": "0",
                    }
                )
                command = [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--worker",
                    str(config_path),
                ]
                print(f"Running {scenario.scenario_id} in a fresh worker")
                log = log_dir / f"{index}-{scenario.mode}.log"
                result = run_worker_process(
                    scenario,
                    command,
                    result_path,
                    log,
                    scenario.execution.timeout_s,
                    env,
                )
                if result["status"] == "success":
                    result["output_check"] = "not requested"
                results.append(result)
                print(f"{scenario.scenario_id}: {result['status']}")
            if check_outputs:
                _compare_outputs(scenarios, results, sample_paths)
    except BaseException as error:
        reason = (
            "run interrupted"
            if isinstance(error, (KeyboardInterrupt, SystemExit))
            else f"{type(error).__name__}: {error}"
        )
        for result in results:
            if (
                check_outputs
                and result["status"] == "success"
                and result["output_check"] == "not requested"
            ):
                result.update(
                    status="failed",
                    error=f"output comparison not completed: {reason}",
                    output_check="not completed",
                )
        raise
    finally:
        if results:
            write_outputs(output, results)
            current_logs = {
                f"{index}-{scenario.mode}.log"
                for index, scenario in enumerate(scenarios[: len(results)])
            }
            for stale in log_dir.glob("*.log"):
                index_text, _, mode = stale.stem.partition("-")
                if (
                    stale.name not in current_logs
                    and index_text.isdecimal()
                    and mode in MODES
                    and stale.is_file()
                ):
                    stale.unlink()
    errors = validate_scenario_results(
        [scenario.scenario_id for scenario in scenarios], results
    )
    return results, errors


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    models = sorted({name for recipes in RECIPES.values() for name in recipes})
    parser.add_argument("--model", choices=models, required=True)
    parser.add_argument(
        "--workload",
        choices=WORKLOADS,
        default="pipeline",
        help="pipeline times complete requests; denoise_step times one transformer forward",
    )
    parser.add_argument(
        "--mode",
        choices=(*MODES, "all"),
        action="append",
        required=True,
        help="compilation strategy; repeat to run several, or pass all alone",
    )
    parser.add_argument("--backend", default="inductor", help="torch.compile backend")
    parser.add_argument(
        "--cudagraphs",
        action="store_true",
        help="enable CUDA graphs in compiled modes; needs inductor, CUDA, a warmup",
    )
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument(
        "--timeout",
        type=float,
        default=3600.0,
        help="seconds per scenario, including checkpoint downloads",
    )
    parser.add_argument(
        "--device", default="auto", help="auto uses the recipe default device"
    )
    parser.add_argument(
        "--dtype", choices=("auto", "float32", "float16", "bfloat16"), default="auto"
    )
    parser.add_argument("--num-threads", type=int)
    parser.add_argument("--height", type=int, help="image height (SD3 recipes)")
    parser.add_argument("--width", type=int, help="image width (SD3 recipes)")
    parser.add_argument(
        "--batch-size",
        type=int,
        help="images per prompt (SD3 recipes); CFG doubles the transformer batch",
    )
    parser.add_argument(
        "--guidance-scale",
        type=float,
        help="CFG scale (SD3 recipes); 1 or less disables CFG",
    )
    parser.add_argument(
        "--check-outputs", action="store_true", help="compare compiled with eager"
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT,
        help="CSV summary path; JSON records use the same stem with a .json suffix",
    )
    return parser


def _exit_on_signal(signum: int, frame: Any) -> None:
    # The default handler would end this process without killing workers, which
    # run in their own sessions; raising lets run_worker_process reap them.
    raise SystemExit(128 + signum)


def main(argv: list[str] | None = None) -> int:
    if argv is None:
        argv = sys.argv[1:]
    if len(argv) == 2 and argv[0] == "--worker":
        return _worker_main(argv[1])
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        csv_output, json_output = _output_paths(args.output)
        modes = _selected_modes(args.mode)
        if args.check_outputs and "eager" not in modes:
            raise ValueError("--check-outputs requires --mode eager or --mode all")
        recipes = RECIPES[args.workload]
        if args.model not in recipes:
            workloads = sorted(w for w in RECIPES if args.model in RECIPES[w])
            raise ValueError(
                f"--model {args.model} requires --workload {' or '.join(workloads)}"
            )
        recipe = recipes[args.model]
        workload = _workload_from_args(args, recipe)
        execution = _execution_from_args(args)
        if execution.cudagraphs and modes == ("eager",):
            raise ValueError("CUDA graphs require at least one compiled mode")
        if modes != ("eager",) and execution.backend not in torch._dynamo.list_backends(
            exclude_tags=None
        ):
            raise ValueError(f"Invalid backend: {execution.backend!r}")
        eager_execution = dataclasses.replace(execution, cudagraphs=False)
        scenarios = [
            Scenario(
                recipe.model,
                workload,
                eager_execution if mode == "eager" else execution,
                mode,
            )
            for mode in modes
        ]
        device, _ = _device_and_dtype_names(scenarios[0])
        for scenario in scenarios:
            _validate_worker_scenario(scenario, device)
        _validate_device(device)
        # Fail before the first worker rather than losing every result at the end.
        try:
            csv_output.parent.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            raise ValueError(f"cannot create {csv_output.parent}: {error}") from error
        for path in (csv_output, json_output):
            target = path if path.exists() else path.parent
            if path.is_dir() or not os.access(target, os.W_OK):
                raise ValueError(f"cannot write {path}")
        log_dir = csv_output.with_name(csv_output.stem + "_logs")
        if log_dir.is_symlink() or (
            log_dir.exists()
            and (not log_dir.is_dir() or not os.access(log_dir, os.W_OK | os.X_OK))
        ):
            raise ValueError(f"cannot write worker logs to {log_dir}")
        for index, scenario in enumerate(scenarios):
            log = log_dir / f"{index}-{scenario.mode}.log"
            if log.is_symlink() or (log.exists() and not log.is_file()):
                raise ValueError(f"cannot write worker log {log}")
    except ValueError as error:
        parser.error(str(error))
    if "full" in modes and not execution.cudagraphs:
        print("Full mode runs without CUDA graphs.")
    signals = [signal.SIGTERM] + ([signal.SIGHUP] if hasattr(signal, "SIGHUP") else [])
    previous = {signum: signal.signal(signum, _exit_on_signal) for signum in signals}
    try:
        _, errors = _run_scenarios(scenarios, csv_output, args.check_outputs)
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)
    print(f"CSV: {args.output}")
    print(f"JSON: {json_output}")
    if errors:
        for error in errors:
            print(f"ERROR: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
