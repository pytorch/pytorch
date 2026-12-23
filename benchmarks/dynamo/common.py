#!/usr/bin/env python3

from __future__ import annotations

import argparse
import collections
import contextlib
import copy
import csv
import dataclasses
import functools
import gc
import importlib
import itertools
import json
import logging
import os
import platform
import random
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import weakref
from contextlib import contextmanager
from pathlib import Path
from typing import Any, NamedTuple, overload, TYPE_CHECKING, TypeVar
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import psutil
import yaml
from scipy.stats import gmean, ttest_ind
from tqdm.auto import tqdm, trange

import torch
import torch._dynamo
import torch._dynamo.utils
import torch._export
import torch.distributed
import torch.multiprocessing as mp
from torch._C import _has_cuda as HAS_CUDA, _has_xpu as HAS_XPU
from torch._C._nativert import PyModelRunner
from torch._dynamo.profiler import fx_insert_profiling, Profiler
from torch._dynamo.testing import (
    dummy_fx_compile,
    format_speedup,
    reset_rng_state,
    same,
)
from torch._dynamo.utils import bitwise_same
from torch._logging.scribe import open_source_signpost


try:
    from torch._dynamo.utils import (
        clone_inputs,
        copy_dynamo_tensor_attributes,
        graph_break_reasons,
    )
    from torch._inductor.utils import fresh_cache
except ImportError:
    from _dynamo.utils import (
        clone_inputs,
        copy_dynamo_tensor_attributes,
        graph_break_reasons,
    )
    from _inductor.utils import fresh_cache

import torch._functorch.config
from torch._functorch.aot_autograd import set_model_name
from torch._inductor import config as inductor_config, metrics
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.utils import _pytree as pytree
from torch.utils._pytree import tree_map, tree_map_only


try:
    import torch_xla
    import torch_xla.core.xla_model as xm

    # This is to workaround the backward issue https://github.com/pytorch/xla/issues/4174
    torch_xla._XLAC._init_computation_client()
except ImportError:
    # ignore the error if torch_xla is not installed
    pass


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

_D = TypeVar("_D", bound=dict[str, Any])
_T = TypeVar("_T")


log = logging.getLogger(__name__)

# We are primarily interested in TF32
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(True)

# Suppress torch.profiler spam
os.environ["KINETO_LOG_LEVEL"] = "5"

current_name = ""
current_device = ""
current_backend = ""
current_mode = ""
current_dtype = ""
current_quantization = ""
current_settings = None
current_batch_size = None
output_filename = None
disable_output = False

MAX_DOWNLOAD_ATTEMPTS = 5
HF_INFERENCE_MODES = ("generate", "prefill", "decode")


class CI(NamedTuple):
    backend: str  # aot_eager or inductor
    training: bool
    dynamic: bool = False
    device: str = "cuda"


CI_SKIP_OPTIMIZER = {
    # HF
    "MobileBertForMaskedLM",  # Stack issue in fx
}

try:
    from .fb.common import INTERNAL_CI_SKIP_DYNAMIC_BATCH_ONLY
except ImportError:
    INTERNAL_CI_SKIP_DYNAMIC_BATCH_ONLY = set()

try:
    from pytorch.benchmark.fb.run_utils import trace_handler
except ImportError:
    trace_handler = None


CI_SKIP_DYNAMIC_BATCH_ONLY = {
    "sam",
    # See https://github.com/mindee/doctr/blob/f2114758d529ed8d3d0030581638f0520b6b98d8/doctr/models/detection/core.py#L89
    # It iterates over the batch, which is dynamic, and dynamo chokes
    # We should be able to graphbreak there.
    "doctr_det_predictor",
    "dlrm",
    "pyhpc_isoneutral_mixing",
    "pyhpc_equation_of_state",
    "pyhpc_turbulent_kinetic_energy",
    "detectron2_fcos_r_50_fpn",
    "detectron2_fasterrcnn_r_101_c4",
    "detectron2_fasterrcnn_r_101_dc5",
    "detectron2_fasterrcnn_r_101_fpn",
    "detectron2_fasterrcnn_r_50_c4",
    "detectron2_fasterrcnn_r_50_dc5",
    "detectron2_fasterrcnn_r_50_fpn",
    "Reformer",
    "llama",
}.union(INTERNAL_CI_SKIP_DYNAMIC_BATCH_ONLY)

# These models currently fail accuracy with eager Adam optimizer
# so we use SGD when running the full benchmarks
# https://github.com/pytorch/pytorch/issues/115966
BENCHMARK_USE_SGD = {
    # TorchBench
    "BERT_pytorch",
    "LearningToPaint",
    "alexnet",
    "dcgan",
    "demucs",
    "densenet121",
    "dlrm",
    "fastNLP_Bert",
    "mobilenet_v2",
    "phlippe_densenet",
    "phlippe_resnet",
    "pytorch_stargan",
    "resnet18",
    "shufflenet_v2_x1_0",
    "speech_transformer",
    "squeezenet1_1",
    "stable_diffusion_text_encoder",
    "vgg16",
    # HF
    "AlbertForMaskedLM",
    "BartForCausalLM",
    "ElectraForCausalLM",
    "M2M100ForConditionalGeneration",
    "MBartForCausalLM",
    "OPTForCausalLM",
    "PLBartForCausalLM",
    "PegasusForCausalLM",
    "TrOCRForCausalLM",
    "XGLMForCausalLM",
    # TIMM
    "adv_inception_v3",
    "ghostnet_100",
    "tf_efficientnet_b0",
}

# These CUDA Inductor TIMM models fail fp16 training accuracy with the default
# eager Adam reference, but this has not been validated for non-accuracy runs,
# non-Inductor, or ROCm periodic baselines.
# PrivateUse1 devices temporarily reuse this CUDA list to keep NPU benchmark
# behavior consistent with CUDA.
CUDA_INDUCTOR_ACCURACY_USE_SGD = {
    "convnextv2_nano.fcmae_ft_in22k_in1k",
    "vit_base_patch14_dinov2.lvd142m",
}

# These models OOM in CI
# due to the extra memory of Adam optimizer states,
# so we fall back to SGD in CI
CI_USE_SGD = {
    "torchrec_dlrm",
    "demucs",
    "detectron2_fasterrcnn_r_101_c4",
    "detectron2_fasterrcnn_r_101_dc5",
    "detectron2_fasterrcnn_r_101_fpn",
    "detectron2_fasterrcnn_r_50_c4",
    "detectron2_fasterrcnn_r_50_dc5",
    "detectron2_fasterrcnn_r_50_fpn",
    "detectron2_maskrcnn_r_101_c4",
    "detectron2_maskrcnn_r_101_fpn",
    "detectron2_maskrcnn_r_50_c4",
    "detectron2_maskrcnn_r_50_fpn",
    "llama_v2_7b_16h",
    "mobilenet_v2_quantized_qat",
    "phi_1_5 resnet50_quantized_qat",
    "BlenderbotForCausalLM",
    "DALLE2_pytorch",
    "moco",
    "timm_efficientdet",
    "ghostnet_100",
    "inception_v3",
    "mobilevit_s",
    "pytorch_CycleGAN_and_pix2pix",
    "vision_maskrcnn",
    "dlrm",
    "resnet50",
    "dm_nfnet_f0",
}


# Maps a benchmark model name to a list of status codes. For any listed entry, we'll
# capture TORCH_COMPILE_DEBUG logs in CI runs and preserve them (i.e., for upload) if
# the result status matches one listed.
CI_PRESERVE_COMPILE_DEBUG = {
    # For example:
    # "mnasnet1_0": ["fail_accuracy"],
}


@functools.lru_cache(maxsize=1)
def load_yaml_file(filename):
    filepath = os.path.join(os.path.dirname(__file__), filename)

    with open(filepath) as f:
        data = yaml.safe_load(f)

    internal_file_path = os.path.join(os.path.dirname(__file__), "fb", filename)
    if os.path.exists(internal_file_path):
        with open(internal_file_path) as f:
            internal_data = yaml.safe_load(f)
            data.update(internal_data)

    def flatten(lst):
        for item in lst:
            if isinstance(item, list):
                yield from flatten(item)
            else:
                yield item

    def maybe_list_to_set(obj):
        if isinstance(obj, dict):
            return {k: maybe_list_to_set(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return set(flatten(obj))
        return obj

    return maybe_list_to_set(data)


def model_specified_by_path(path_and_class_str):
    return ":" in path_and_class_str


def load_model_from_path(path_and_class_str):
    configs = {}
    for kvstr in path_and_class_str.split(","):
        k, v = kvstr.split(":")
        configs[k] = v

    for name in ["path", "class"]:
        if name not in configs:
            raise RuntimeError(
                "Invalid --only arguments. Check help message for the correct format"
            )

    path = configs["path"]
    class_name = configs["class"]

    if path[:1] != "/":
        raise RuntimeError(
            "Use absolute path since dynamo may change the current working directory which makes using relative path tricky"
        )

    spec = importlib.util.spec_from_file_location("module_name", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    model_class = getattr(module, class_name)
    if not issubclass(model_class, torch.nn.Module):
        raise AssertionError(
            f"expected {class_name} to be a subclass of torch.nn.Module, got {model_class}"
        )
    model = model_class()
    if not hasattr(model, "get_example_inputs"):
        raise AssertionError(
            f"expected model {class_name} to have get_example_inputs method"
        )
    inputs = model.get_example_inputs()
    return model, inputs


# Columns that identify a tensor-parallel result row, after dev, name, batch_size.
TP_IDENTITY_HEADERS = ("phase", "tp_size", "prompt_length", "decode_length")


def set_current_metadata(args, *, model_metadata=None):
    global current_backend, current_mode, current_dtype
    global current_quantization, current_settings
    current_backend = args.backend
    current_mode = (
        "training" if args.training else "inference" if args.inference else ""
    )
    dtypes = ("float16", "bfloat16", "float32", "amp")
    current_dtype = next((dtype for dtype in dtypes if getattr(args, dtype)), "")
    current_quantization = args.quantization
    current_settings = collections.ChainMap(model_metadata or {}, vars(args))


def compilation_metrics_filename(filename):
    if filename.find(".csv") <= 0:
        raise AssertionError(
            f"expected output_filename to be a .csv, but got {filename}"
        )
    return filename[:-4] + "_compilation_metrics.csv"


def write_outputs(filename, headers, row, upload_to_benchmark_db: bool = True):
    """
    Write both CSV and JSON outputs using the original CSV output interface
    """
    global disable_output
    if disable_output:
        return

    output_csv(filename, headers, row)
    if upload_to_benchmark_db:
        output_json(filename, headers, row)


def output_csv(filename, headers, row):
    if os.path.exists(filename):
        with open(filename) as fd:
            lines = list(csv.reader(fd)) or [[]]
            if headers and len(headers) > len(lines[0]):
                # if prior results failed the header might not be filled in yet
                lines[0] = headers
            else:
                headers = lines[0]
    else:
        lines = [headers]
    lines.append([(f"{x:.6f}" if isinstance(x, float) else x) for x in row])
    with open(filename, "w") as fd:
        writer = csv.writer(fd, lineterminator="\n")
        for line in lines:
            writer.writerow(list(line) + ["0"] * (len(headers) - len(line)))


def output_json(filename, headers, row):
    """
    Write the result into JSON format, so that it can be uploaded to the benchmark database
    to be displayed on OSS dashboard. The JSON format is defined at
    https://github.com/pytorch/pytorch/wiki/How-to-integrate-with-PyTorch-OSS-benchmark-database
    """
    origin = ""
    if "torchbench" in filename:
        origin = "torchbench"
    elif "huggingface" in filename:
        origin = "huggingface"
    elif "timm_models" in filename:
        origin = "timm_models"

    mapping_headers = {headers[i]: v for i, v in enumerate(row)}
    extra_info = {
        "device": current_device,
        "quantization": current_quantization,
        "batch_size": current_batch_size,
    }
    if current_settings:
        extra_info.update(current_settings)
    model_name = current_name
    is_tp = extra_info.get("tp_size", 1) > 1
    if is_tp:
        # The driver also writes rows for workers that failed, so the row
        # supplies the model, device, and batch size.
        extra_info["world_size"] = extra_info["tp_size"]
        extra_info["device"] = mapping_headers.get("dev", current_device)
        extra_info["batch_size"] = mapping_headers.get("batch_size", current_batch_size)
        model_name = mapping_headers.get("name", current_name)
        extra_info["only"] = model_name
    else:
        extra_info.pop("tp_size", None)
    with open(f"{os.path.splitext(filename)[0]}.json", "a") as f:
        for header, value in mapping_headers.items():
            # These headers are not metric names; extra_info has the TP identity.
            if header in ("dev", "name", "batch_size") or (
                is_tp and header in TP_IDENTITY_HEADERS
            ):
                continue

            # Make sure that the record is valid
            if not model_name:
                continue

            record = {
                "benchmark": {
                    "name": "TorchInductor",
                    "mode": current_mode,
                    "dtype": current_dtype,
                    "extra_info": extra_info,
                },
                "model": {
                    "name": model_name,
                    "type": "OSS model",
                    "backend": current_backend,
                    "origins": [origin],
                },
            }

            # NB: When the metric is accuracy, its value is actually a string, i.e. pass, and
            # not a number. ClickHouse doesn't support mix types atm. It has a Variant type
            # https://clickhouse.com/docs/en/sql-reference/data-types/variant, but this isn't
            # recommended by CH team themselves. The workaround here is to store that value
            # in the extra_info field instead.
            if isinstance(value, str):
                record["metric"] = {
                    "name": header,
                    "extra_info": {"benchmark_values": [value]},
                }
            else:
                record["metric"] = {
                    "name": header,
                    "benchmark_values": [value],
                }

            print(json.dumps(record, default=str), file=f)


def output_signpost(data, args, suite, error=None):
    from torch.utils._stats import simple_call_counter

    data = data.copy()

    if "name" not in data:
        data["name"] = current_name

    if "dev" not in data:
        data["dev"] = current_device

    filtered_args = vars(args).copy()
    # I generated this list by reading through all the configs and dropping
    # ones that looked irrelevant or redundant
    for k in [
        "filter",
        "exclude",
        "exclude_exact",
        "dump_raw_metrics",
        "log_operator_inputs",
        "distributed_master_port",
        "skip_accuracy_check",
        "generate_aot_autograd_stats",
        "output",
        "output_directory",
        "disable_output",
        "export_profiler_trace",
        "profiler_trace_name",
        "profile_details",
        "explain",
        "stats",
        "print_memory",
        "print_compilation_time",
        "print_dataframe_summary",
        "print_graph_breaks",
        "log_graph_breaks",
        "timing",
        "progress",
        "timeout",
        "per_process_memory_fraction",
        "minify",
        "verbose",
        "quiet",
        "print_fx",
        "print_aten_ops",
        "log_conv_args",
        "recompile_profiler",
        "find_batch_sizes",
        # Redundant
        "batch_size",
        "batch_size_file",
        "only",
        "diff_branch",
        "tag",
        "coverage",
        "overhead",
        "speedup_fx2trt",
        "speedup_fx2trt_fp16",
        "accuracy",
        "performance",
        "tolerance",
    ]:
        del filtered_args[k]

    event_name = "unknown"
    if args.accuracy:
        event_name = "accuracy"
    elif args.quantization:
        event_name = "quantization"
    elif args.performance:
        event_name = "performance"

    from torch._dynamo.utils import calculate_time_spent, compilation_time_metrics

    wall_time_by_phase = calculate_time_spent()
    if args.tp_size > 1 and getattr(args, "rank", 0) != 0:
        # Rank 0 reports for the tensor-parallel group.
        return wall_time_by_phase["total_wall_time"]

    open_source_signpost(
        subsystem="dynamo_benchmark",
        name=event_name,
        parameters=json.dumps(
            {
                **data,
                # TODO: Arguably the rest of these should be in the CSV too
                "suite": suite,
                # Better than using compile_times utils directly
                # NB: Externally, compilation_metrics colloquially refers to
                # the coarse-grained phase timings, even though internally
                # they are called something else
                "compilation_metrics": wall_time_by_phase,
                "agg_compilation_metrics": {
                    k: sum(v) for k, v in compilation_time_metrics.items()
                },
                "detailed_compilation_metrics": compilation_time_metrics,
                "simple_call_counter": simple_call_counter,
                # NB: args has training vs inference
                "args": filtered_args,
                "error": error,
            }
        ),
    )

    return wall_time_by_phase["total_wall_time"]


def nothing(f):
    return f


@functools.cache
def patch_torch_manual_seed():
    """Make torch manual seed deterministic. Helps with accuracy testing."""

    def deterministic_torch_manual_seed(*args, **kwargs):
        return torch.random.manual_seed(1337)

    torch.manual_seed = deterministic_torch_manual_seed


def empty_gpu_cache(device):
    """
    Explicitly empty gpu cache to avoid OOM in subsequent run.
    """

    if device not in ["cuda", "xpu", "mps", torch._C._get_privateuse1_backend_name()]:
        log.warning(
            "Trying to call the empty_gpu_cache for device: %s, which is not in list [cuda, xpu, mps, %s]",
            device,
            torch._C._get_privateuse1_backend_name(),
        )
        return

    getattr(torch, device).empty_cache()


def synchronize():
    pass


def artifact_safe_name(name):
    return name.replace("/", "_").replace("\\", "_")


def hf_inference_suffix(args):
    suffix = f"_{args.hf_inference_mode}"
    if args.tp_size > 1:
        suffix += f"_tp{args.tp_size}"
    return suffix


def gather_across_ranks(value, group):
    values = [None] * torch.distributed.get_world_size(group)
    torch.distributed.all_gather_object(values, value, group=group)
    return values


def exit_on_tensor_parallel_error(args):
    if args.tp_size > 1:
        # Peers may still be in model collectives. Skip CUDA cleanup and let
        # torchrun terminate them instead of entering another collective.
        try:
            log.exception("Tensor-parallel worker failed")
            sys.stdout.flush()
            sys.stderr.flush()
        finally:
            os._exit(1)


def tensor_parallel_identity(args):
    if args.tp_size == 1:
        return [], []
    # Model metadata has the loaded workload's dimensions; rows written without a
    # loaded model record the requested ones.
    settings = current_settings or vars(args)
    fields = [
        args.hf_inference_mode,
        args.tp_size,
        settings["prompt_length"],
        settings["decode_length"],
    ]
    return list(TP_IDENTITY_HEADERS), fields


def summarize_graph_break(filename):
    """
    Sorts and de-dupes the graphs breaks on the reason string. Note that this
    function is just a best effort to reduce the logging information. We could
    miss some graph breaks because of de-duping. We can further refine this
    function as need arises.
    """
    log_file = f"{filename.rstrip('.csv')}_graph_breaks.csv"
    if os.path.exists(log_file):
        df = pd.read_csv(log_file)
        df = df.sort_values("reason").drop_duplicates(subset="reason")

        # Specialize for multi tensor sgd as reason is not identical
        multi_tensor_sgd_row = df.loc[df["reason"].str.contains("_multi_tensor_sgd")]
        if len(multi_tensor_sgd_row):
            df = df[
                ~df["reason"].str.contains("_multi_tensor_sgd")
            ]  # Drop all sgd rows
            df = pd.concat(
                [df, pd.DataFrame([multi_tensor_sgd_row.iloc[0]])], axis=0
            )  # Add back a single row
        df.to_csv(f"{log_file.rstrip('.csv')}_deduped.csv", index=False)


def print_summary(filename, print_dataframe=False):
    if not (filename and os.path.exists(filename)):
        return
    data = pd.read_csv(filename)
    if "tag" in data.columns:
        for tag in data.tag.unique():
            print(f"\nSummary for tag={tag}:")
            print_summary_table(data[data.tag == tag], print_dataframe=print_dataframe)
    else:
        print_summary_table(data, print_dataframe=print_dataframe)
    summarize_graph_break(filename)


def print_summary_table(data, print_dataframe=False):
    if print_dataframe:
        pd.options.display.max_rows = 1000
        pd.options.display.max_columns = 1000
        pd.options.display.width = 2000
        print(data)
    width = max(map(len, data.columns))
    for col in data.columns:
        try:
            if col in ("dev", "name", "batch_size", "tag", *TP_IDENTITY_HEADERS):
                continue
            elif col in ("pct_ops", "pct_time"):
                print(col.ljust(width), f"{data[col].mean():.3%}")
            elif col in ("graphs", "graph_calls", "captured_ops", "total_ops"):
                print(col.ljust(width), f"{data[col].mean():.3f}")
            elif col in ("compilation_latency"):
                print(col.ljust(width), f"mean={data[col].mean():.3f} seconds")
            elif col in ("abs_latency", "eager_latency"):
                print(col.ljust(width), f"mean={data[col].mean():.3f} ms")
            elif col.endswith("_tokens_per_second"):
                print(col.ljust(width), f"mean={data[col].mean():.3f} tokens/s")
            elif col in ("compression_ratio"):
                print(col.ljust(width), f"mean={data[col].mean():.3f}x")
            elif col in ("accuracy"):
                pass_rate = (data[col] == "pass").mean()
                print(col.ljust(width), f"pass_rate={100 * pass_rate:.2f}%")
            else:
                cdata = data[col]
                print(
                    col.ljust(width),
                    f"gmean={gmean(cdata):.2f}x mean={cdata.mean():.3f}x",
                )
        except Exception:
            pass


def tensor_is_on_xla(tensors):
    def visit(x: torch.Tensor):
        nonlocal result
        if x.device.type == "xla":
            result = True

    result = False
    tree_map_only(torch.Tensor, visit, tensors)
    return result


def timed(
    model,
    model_iter_fn,
    example_inputs,
    times=1,
    return_result=False,
    collect_outputs=False,
    batch_size=None,
    setup_fn=None,
    group=None,
):
    # setup_fn prepares each independent request outside the measured interval.
    # With a process group, ranks start each request together and the request
    # takes as long as its slowest rank.
    use_xla = tensor_is_on_xla(example_inputs)
    synchronize()

    if batch_size:
        patch_torch_manual_seed()

    if use_xla:
        xm.mark_step()
        xm.wait_device_ops()

    def vary_batch(t: torch.Tensor, new_batch_size) -> torch.Tensor:
        for i, s in enumerate(t.size()):
            if s == batch_size:
                # If new batch is smaller, we truncate
                if new_batch_size < batch_size:
                    indexer = [slice(None)] * t.ndim
                    indexer[i] = slice(0, new_batch_size)
                    t = t[tuple(indexer)]
                # If new batch is greater, we just duplicate the last row
                # over and over until we hit the desired batch size
                elif new_batch_size > batch_size:
                    indexer = [slice(None)] * t.ndim
                    indexer[i] = -1
                    last_slice = t[tuple(indexer)].unsqueeze(i)
                    repeat_shape = list(t.shape)
                    repeat_shape[i] = new_batch_size - batch_size
                    padding = last_slice.expand(*repeat_shape)
                    t = torch.cat([t, padding], dim=i)
                break
        return t

    sync_each_request = setup_fn is not None or group is not None
    request_times = []
    # Dont collect outputs to correctly measure timing
    for i in range(times):
        # If batch_size is 1, it too often collides with other non batch size
        # dimensions resulting in errors.
        if batch_size and batch_size > 1:
            # Calculate new batch size by varying the original batch size by up to 20%
            # Ensure it's at least greater than 1
            variation = random.uniform(0.8, 1.2)
            new_batch_size = max(2, int(batch_size * variation))
            example_inputs = tree_map_only(
                torch.Tensor, lambda x: vary_batch(x, new_batch_size), example_inputs
            )
        # Put this call inside the loop to reset the seed for each iteration.
        # Don't include reset_rng_state() to correctly measure timing
        reset_rng_state(use_xla)
        if setup_fn is not None:
            setup_fn(model, example_inputs)
            synchronize()
        if group is not None:
            torch.distributed.barrier(group=group)
        t_iter_begin = time.perf_counter()
        result = model_iter_fn(model, example_inputs, collect_outputs=collect_outputs)

        # instead of calling sync on result_list, we should call mark_step.
        # In training case, result_list may be empty, but we want to
        # send all the pending graphs for compilation.
        if use_xla:
            # For the model running on regular torchxla (baseline), we need the
            # mark step to send the accumulated graph for compilation.
            #
            # For the model running with dynamo/torchxla bridge, in training case,
            # we need the mark step to send the optimizer graph out for
            # compilation.
            xm.mark_step()
        if sync_each_request:
            synchronize()
        t_iter_end = time.perf_counter()
        request_times.append(t_iter_end - t_iter_begin)

    if group is not None:
        request_times = list(map(max, *gather_across_ranks(request_times, group)))
    time_total = sum(request_times)
    if not sync_each_request:
        t_0 = time.perf_counter()
        if use_xla:
            xm.wait_device_ops()
        synchronize()
        t_1 = time.perf_counter()
        time_total += t_1 - t_0
    return (time_total, result) if return_result else time_total


@overload
def _normalize_bench_inputs(example_inputs: _D) -> tuple[tuple[()], _D]: ...


@overload
def _normalize_bench_inputs(
    example_inputs: Sequence[_T],
) -> tuple[tuple[_T, ...], dict[str, Any]]: ...


def _normalize_bench_inputs(example_inputs):
    # NOTE(bowbao): For huggingface benchmark, example_inputs are formatted as dictionary,
    # and consumed like `model(**example_inputs)`.
    # For other benchmarks, example_inputs are formatted as tuple and consumed
    # like `model(*example_inputs)`.
    if isinstance(example_inputs, dict):
        return (), example_inputs
    else:
        return tuple(example_inputs), {}


def _register_dataclass_output_as_pytree(example_outputs) -> None:
    # NOTE(angelayi): For huggingface benchmark, some example outputs are
    # formatted as a dataclass which pytree cannot consume. So we want
    # to register the pytree implementation here
    example_outputs_flat = pytree.tree_leaves(example_outputs)
    output_dataclass_types = [
        type(out) for out in example_outputs_flat if dataclasses.is_dataclass(type(out))
    ]
    for output_type in output_dataclass_types:
        from torch._export.utils import register_dataclass_as_pytree_node

        register_dataclass_as_pytree_node(
            output_type,
            serialized_type_name=f"{output_type.__module__}.{output_type.__name__}",
        )


class Stats:
    totals = collections.defaultdict(collections.Counter)

    @classmethod
    def reset_counters(cls):
        for k, v in torch._dynamo.utils.counters.items():
            cls.totals[k].update(v)
        ok = torch._dynamo.utils.counters["frames"]["ok"]
        total = torch._dynamo.utils.counters["frames"]["total"]
        torch._dynamo.utils.counters.clear()
        return ok, total

    @classmethod
    def print_summary(cls):
        for k, v in sorted(cls.totals.items()):
            lines = "\n  ".join(map(str, v.most_common(50)))
            print(f"STATS {k}\n  {lines}")

    @classmethod
    def aot_summary(cls):
        return [cls.totals["aot_autograd"]["total"], cls.totals["aot_autograd"]["ok"]]


def coverage_experiment(args, model_iter_fn, model, example_inputs, **kwargs):
    """
    Test operator/model coverage of TorchDynamo and record statistics
    taken from a profiler.  This target is mainly intended to check
    correctness.

    Writes to ./coverage.csv
    """
    profiler = Profiler()
    frozen_model_iter_fn = torch._dynamo.run(model_iter_fn)
    with profiler.prof:
        frozen_model_iter_fn(model, example_inputs)
    coverage_result = profiler.results()
    write_outputs(
        output_filename,
        (
            "dev",
            "name",
            "batch_size",
            "graphs",
            "graph_calls",
            "captured_ops",
            "total_ops",
            "pct_ops",
            "pct_time",
        ),
        [
            current_device,
            current_name,
            current_batch_size,
        ]
        + coverage_result.tocsv(),
    )
    return coverage_result


def speedup_experiment_fx2trt(args, model_iter_fn, model, example_inputs):
    """
    Measure speedups over eager using the trt inference backend. TRT backend is based fx graph
    generated by torch._dynamo.
    Writes to ./speedups_fx2trt.csv
    """
    return speedup_experiment(args, model_iter_fn, model, example_inputs)


# TODO: CompilerProfiler is deprecated, remove this
def recompile_profiler_experiment(args, model_iter_fn, model, example_inputs):
    prof = torch._dynamo.utils.CompilerProfiler()
    opt_model_iter_fn = torch._dynamo.optimize(prof, nopython=args.nopython)(
        model_iter_fn
    )
    opt_model_iter_fn(model, example_inputs)
    write_outputs(
        output_filename, ["model", "profiler report"], [current_name, prof.report()]
    )
    met = prof.get_metrics()
    guard_failures = len(met["guard_failures"])
    return [guard_failures]


def randomize_input(inputs):
    if isinstance(inputs, (list, tuple)):
        return type(inputs)([randomize_input(x) for x in inputs])
    elif isinstance(inputs, torch.Tensor):
        if inputs.dtype in (torch.float32, torch.float64):
            torch._dynamo.utils.counters["randomize_input"]["times"] += 1
            return torch.randn_like(inputs)
        elif inputs.dtype == torch.int64:
            # Note: we can not simply tune integer tensors as follows
            #   `return torch.randint_like(inputs, high=inputs.max().item())`
            # This may break some invariants between tensors.
            # E.g. in embedding lookup case, one tensor is the length
            # and another is an indices tensor.
            return inputs
        else:
            raise RuntimeError(
                f"randomize_input need support tensor of type {inputs.dtype}"
            )
    else:
        raise RuntimeError(
            f"randomize_input can not handle input of type {type(inputs)}"
        )


def maybe_mark_step(args):
    if args.trace_on_xla:
        xm.mark_step()


def latency_experiment(args, model_iter_fn, model, example_inputs, mark, **kwargs):
    """
    Measure latency on a specific backend.
    """

    timings = np.zeros((args.repeat,), np.float64)
    # if we randomize the input, we should also check the result is correct
    should_randomize_input = args.randomize_input

    import contextlib

    from torch._inductor.utils import maybe_profile

    @contextlib.contextmanager
    def maybe_mark_profile(*args, **kwargs):
        prof: torch.profiler.profile = kwargs.pop("p", None)
        mark = kwargs.pop("mark", None)
        if prof:
            with torch.profiler.record_function(mark):
                yield
        else:
            yield

    times = args.iterations_per_run

    with maybe_profile(args.export_profiler_trace, **args.profile_details) as p:
        for rep in trange(args.repeat, desc="running benchmark"):
            inputs = (
                randomize_input(copy.deepcopy(example_inputs))
                if should_randomize_input
                else example_inputs
            )
            # need call mark_step to perform the computation
            # on randomize_input. Otherwise the first call using the
            # inputs will incur high penalty then the next one.
            maybe_mark_step(args)

            with maybe_mark_profile(p=p, mark=mark):
                timings[rep], actual_output = timed(
                    model,
                    model_iter_fn,
                    inputs,
                    return_result=True,
                    times=times,
                    collect_outputs=args.collect_outputs,
                )

    if args.export_profiler_trace:
        name = args.profiler_trace_name + "_" + artifact_safe_name(model.name)
        if hasattr(args, "rank"):
            name += f"_rank_{args.rank}"
        name += ".json"
        name = os.path.join(torch._dynamo.config.base_dir, name)
        p.export_chrome_trace(name)
    return timings


# TODO: This seems to be specifically triggered by torchao testing
def latency_experiment_summary(suite_name, args, model, timings, **kwargs):
    median = np.median(timings, axis=0)
    speedup = median[0] / median[1]
    if args.dump_raw_metrics:
        np.save(
            f"{output_filename[:-4]}-raw_timings-"
            f"{artifact_safe_name(current_name)}-{current_device}.npy",
            timings,
        )

    first_headers = ["dev", "name", "batch_size"]
    first_fields = [current_device, current_name, current_batch_size]
    if "tag" in kwargs:
        first_headers.append("tag")
        first_fields.append(kwargs["tag"])
    headers = first_headers + ["speedup", "abs_latency"]
    row = first_fields + [float(speedup), median[1] * 1000]
    msg = f"{speedup:.3f}x"
    if getattr(args, "_print_latency_ms", False):
        msg = f"{median[0] * 1000:.4f} ms, {median[1] * 1000:.4f} ms, {msg}"
    if args.baseline:
        headers.extend(
            [
                "baseline",
                "speedup_vs_baseline",
            ]
        )
        df = pd.read_csv(args.baseline)
        try:
            baseline_speedup = df[df["name"] == current_name]["speedup"].item()
            row.extend([baseline_speedup, speedup / baseline_speedup])
            msg = f"{baseline_speedup:.3f}x -> {speedup:.3f}x [{speedup / baseline_speedup:.3f}x]"
        except (KeyError, ZeroDivisionError):
            row.extend(
                [
                    0.0,
                    0.0,
                ]
            )
    if "compilation_latency" in kwargs:
        headers += [
            "compilation_latency",
            "compression_ratio",
            "eager_peak_mem",
            "dynamo_peak_mem",
        ]
        row.append(kwargs["compilation_latency"])
        row.append(kwargs["compression_ratio"])
        row.append(kwargs["eager_peak_mem"])
        row.append(kwargs["dynamo_peak_mem"])

    if "cache_lookup_latency" in kwargs:
        headers.append("cache_lookup_latency")
        row.append(kwargs["cache_lookup_latency"])

    if "dynamo_stats" in kwargs:
        for k, v in kwargs["dynamo_stats"].items():
            headers.append(k)
            row.append(v)
    write_outputs(
        output_filename,
        headers,
        row,
    )
    c_headers, c_data = torch._dynamo.utils.compile_times(repr="csv", aggregate=True)
    write_outputs(
        compilation_metrics_filename(output_filename),
        first_headers + c_headers,
        first_fields + c_data,
    )

    # Hypothetically you can use this from other places, but it's currently
    # inaccessible, and when this assert fails you need to update the
    # event_name here to account for the other cases you are using this
    if not any([args.quantization, args.optimus]):
        raise AssertionError("expected args.quantization or args.optimus to be set")
    output_signpost(
        dict(zip(headers, row)),
        args,
        suite_name,
    )

    return msg


def speedup_experiment(args, model_iter_fn, model, example_inputs, **kwargs):
    """
    Measure speedups over eager.

    Writes to ./speedups.csv
    """
    timings = np.zeros((args.repeat, 2), np.float64)
    # if we randomize the input, we should also check the result is correct
    should_randomize_input = args.randomize_input

    import contextlib

    from torch._inductor.utils import maybe_profile

    @contextlib.contextmanager
    def maybe_mark_profile(*args, **kwargs):
        prof: torch.profiler.profile = kwargs.pop("p", None)
        mark = kwargs.pop("mark", None)
        if prof:
            with torch.profiler.record_function(mark):
                yield
        else:
            yield

    times = args.iterations_per_run

    # Use higher tolerance for XLA since XLA cause numerical instability when
    # graph size changes
    tolerance = args.xla_tolerance if args.trace_on_xla else 1e-4
    torch._dynamo.config.repro_tolerance = tolerance

    if args.export_aot_inductor:
        frozen_model_iter_fn = export_aot_inductor(
            model, example_inputs, args.inductor_compile_mode
        )
    elif args.export_nativert:
        frozen_model_iter_fn = export_nativert(model, example_inputs)
    elif args.aot_precompile:
        frozen_model_iter_fn = aot_precompile(model, example_inputs)
    else:
        if kwargs["compile_forward"]:
            # Compile the forward, keeping generation and cache setup outside it.
            model.forward = torch._dynamo.run(model.forward)
            frozen_model_iter_fn = model_iter_fn
        else:
            frozen_model_iter_fn = torch._dynamo.run(model_iter_fn)

    for rep in trange(args.repeat, desc="running benchmark"):
        inputs = (
            randomize_input(copy.deepcopy(example_inputs))
            if should_randomize_input
            else example_inputs
        )
        # need call mark_step to perform the computation
        # on randomize_input. Otherwise the first call using the
        # inputs will incur high penalty then the next one.
        maybe_mark_step(args)

        # interleave the runs to handle frequency scaling and load changes
        with torch.compiler.set_stance("force_eager"):
            timings[rep, 0], expected_output = timed(
                model,
                model_iter_fn,
                inputs,
                return_result=True,
                times=times,
                collect_outputs=args.collect_outputs,
                batch_size=kwargs.get("batch_size"),
                setup_fn=kwargs.get("setup_fn"),
                group=kwargs.get("tp_group"),
            )

        # call mark_step between the 2 calls to make the comparison fair.
        maybe_mark_step(args)

        timings[rep, 1], actual_output = timed(
            model,
            frozen_model_iter_fn,
            inputs,
            return_result=True,
            times=times,
            collect_outputs=args.collect_outputs,
            setup_fn=kwargs.get("setup_fn"),
            group=kwargs.get("tp_group"),
        )

    # Collect profiler trace in a separate run so that profiler overhead
    # does not pollute the wall-clock performance numbers above.
    if args.export_profiler_trace:
        inputs = example_inputs
        with maybe_profile(True, **args.profile_details) as p:
            with (
                maybe_mark_profile(p=p, mark="expected"),
                torch.compiler.set_stance("force_eager"),
            ):
                timed(
                    model,
                    model_iter_fn,
                    inputs,
                    return_result=False,
                    times=times,
                    collect_outputs=False,
                    setup_fn=kwargs.get("setup_fn"),
                    group=kwargs.get("tp_group"),
                )
            with maybe_mark_profile(p=p, mark="actual"):
                timed(
                    model,
                    frozen_model_iter_fn,
                    inputs,
                    return_result=False,
                    times=times,
                    collect_outputs=False,
                    setup_fn=kwargs.get("setup_fn"),
                    group=kwargs.get("tp_group"),
                )

        name = args.profiler_trace_name + "_" + artifact_safe_name(model.name)
        if hasattr(args, "rank"):
            name += f"_rank_{args.rank}"
        if args.export_perfdoctor and trace_handler:
            trace_handler(name, p)
        else:
            name += ".json"
            name = os.path.join(torch._dynamo.config.base_dir, name)
            p.export_chrome_trace(name)

    median = np.median(timings, axis=0)
    speedup = median[0] / median[1]
    # Timings are already reduced across a TP group, so one rank writes them.
    if args.dump_raw_metrics and (args.tp_size == 1 or args.rank == 0):
        np.save(
            f"{output_filename[:-4]}-raw_timings-"
            f"{artifact_safe_name(current_name)}-{current_device}.npy",
            timings,
        )

    first_headers = ["dev", "name", "batch_size"]
    first_fields = [current_device, current_name, current_batch_size]
    if "tag" in kwargs:
        first_headers.append("tag")
        first_fields.append(kwargs["tag"])
    tp_headers, tp_fields = tensor_parallel_identity(args)
    first_headers += tp_headers
    first_fields += tp_fields
    headers = first_headers + ["speedup", "abs_latency"]
    row = first_fields + [float(speedup), median[1] * 1000]
    msg = f"{speedup:.3f}x"
    if getattr(args, "_print_latency_ms", False):
        msg = f"{median[0] * 1000:.4f} ms, {median[1] * 1000:.4f} ms, {msg}"
    if args.baseline:
        headers.extend(
            [
                "baseline",
                "speedup_vs_baseline",
            ]
        )
        df = pd.read_csv(args.baseline)
        try:
            baseline_speedup = df[df["name"] == current_name]["speedup"].item()
            row.extend([baseline_speedup, speedup / baseline_speedup])
            msg = f"{baseline_speedup:.3f}x -> {speedup:.3f}x [{speedup / baseline_speedup:.3f}x]"
        except (KeyError, ZeroDivisionError):
            row.extend(
                [
                    0.0,
                    0.0,
                ]
            )
    if "compilation_latency" in kwargs:
        headers += [
            "compilation_latency",
            "compression_ratio",
            "eager_peak_mem",
            "dynamo_peak_mem",
        ]
        row.append(kwargs["compilation_latency"])
        row.append(kwargs["compression_ratio"])
        row.append(kwargs["eager_peak_mem"])
        row.append(kwargs["dynamo_peak_mem"])
        if "eager_peak_mem_per_rank" in kwargs:
            headers += ["eager_peak_mem_per_rank", "dynamo_peak_mem_per_rank"]
            for key in ("eager_peak_mem_per_rank", "dynamo_peak_mem_per_rank"):
                row.append(";".join(f"{mem:.3f}" for mem in kwargs[key]))

    if "cache_lookup_latency" in kwargs:
        headers.append("cache_lookup_latency")
        row.append(kwargs["cache_lookup_latency"])

    if "dynamo_stats" in kwargs:
        for k, v in kwargs["dynamo_stats"].items():
            headers.append(k)
            row.append(v)
    if kwargs.get("report_eager_latency", False):
        headers.append("eager_latency")
        row.append(median[0] * 1000)
    request_tokens = kwargs.get("request_tokens")
    if request_tokens is not None:
        for column, tokens in request_tokens.items():
            headers.append(column)
            row.append(times * tokens / median[1])
    write_outputs(
        output_filename,
        headers,
        row,
    )
    c_headers, c_data = torch._dynamo.utils.compile_times(repr="csv", aggregate=True)
    write_outputs(
        compilation_metrics_filename(output_filename),
        first_headers + c_headers,
        first_fields + c_data,
    )

    output_signpost(dict(zip(headers, row)), args, kwargs.get("suite"))

    return msg


def overhead_experiment(*args, model_iter_fn):
    """
    Measure overheads of TorchDynamo by running with no backend (only
    eager+FX), and reporting speedup/slowdown over eager.

    Writes to ./overheads.csv
    """
    return speedup_experiment(*args, model_iter_fn)


def print_fx(gm, example_inputs):
    print(gm.graph)
    return gm


def print_aten_ops(gm, example_inputs):
    from functorch.compile import aot_module

    def trace_printer(gm, _):
        print(gm.graph)
        return gm

    return aot_module(gm, fw_compiler=trace_printer, bw_compiler=trace_printer)


def baselines(models, model_iter_fn, example_inputs, args):
    """
    Common measurement code across all baseline experiments.
    """
    models = list(models)
    for idx, (name, model) in enumerate(models):
        if idx == 0:
            result0 = model_iter_fn(model, example_inputs)
        elif model is not None:
            try:
                result = model_iter_fn(model, example_inputs)
                if same(result0, result):
                    continue
                print(name, "is INCORRECT")
            except Exception:
                log.exception("error checking %s", name)
            models[idx] = (name, None)
    timings = np.zeros((args.repeat, len(models)), np.float64)
    timings.fill(1.0e10)
    for rep in range(args.repeat):
        for idx, (name, model) in enumerate(models):
            if model is not None:
                try:
                    timings[rep, idx] = timed(model, model_iter_fn, example_inputs)
                except Exception:
                    pass
    pvalue = [
        ttest_ind(timings[:, 0], timings[:, i]).pvalue
        for i in range(1, timings.shape[1])
    ]
    median = np.median(timings, axis=0)
    speedup = median[0] / median[1:]
    for idx, (name, model) in enumerate(models[1:]):
        if model is None:
            speedup[idx] = 0.0
    result = " ".join(
        [
            format_speedup(s, p, m is not None)
            for s, p, m in zip(speedup, pvalue, [m for n, m in models[1:]])
        ]
    )
    write_outputs(
        output_filename,
        ("dev", "name", "batch_size") + tuple(n for n, m in models[1:]),
        [current_device, current_name, current_batch_size]
        + [f"{x:.4f}" for x in speedup],
    )
    return result


def xla(args, model_iter_fn, model, example_inputs):
    xla_dev = xm.xla_device(devkind=current_device)
    model_xla = copy.deepcopy(model).to("cpu").to(device=xla_dev)
    example_inputs_xla = tree_map_only(
        torch.Tensor, lambda x: x.to("cpu").to(device=xla_dev), example_inputs
    )
    for _ in range(3):  # warmup
        timed(model, model_iter_fn, example_inputs)
        timed(model_xla, model_iter_fn, example_inputs_xla)
    timings = np.zeros((args.repeat, 2), np.float64)
    timings.fill(1.0e10)
    for rep in range(args.repeat):
        timings[rep, 0] = timed(model, model_iter_fn, example_inputs)
        timings[rep, 1] = timed(model_xla, model_iter_fn, example_inputs_xla)

    pvalue = ttest_ind(timings[:, 0], timings[:, 1]).pvalue
    time_baseline, time_xla = np.median(timings, axis=0)
    speedup = time_baseline / time_xla
    write_outputs(
        output_filename,
        ("dev", "name", "batch_size", "speedup", "time_baseline", "time_xla"),
        [
            current_device,
            current_name,
            current_batch_size,
            speedup,
            time_baseline,
            time_xla,
        ],
    )
    return format_speedup(speedup, pvalue)


def _produce_dynamic_shapes_for_export(path, x):
    # mark_dynamic() is ignored for export.
    # use this to produce dynamic_shapes spec instead.
    from torch.export.dynamic_shapes import Dim

    if not isinstance(x, torch.Tensor):
        return None
    return dict.fromkeys(getattr(x, "_dynamo_dynamic_indices", {}), Dim.AUTO)


class AOTInductorModelCache:
    cache: dict[weakref.ref, tuple[Any, float]] = {}

    @classmethod
    def load(cls, model, example_inputs, mode):
        import torch._inductor
        from torch.export.dynamic_shapes import _combine_args, _tree_map_with_path

        key = weakref.ref(model)
        if key not in cls.cache:
            # Register the output dataclass to pytree
            example_args, example_kwargs = _normalize_bench_inputs(example_inputs)
            with torch.no_grad():
                # copy.deepcopy is required to prevent any surprising side-effect,
                # see https://github.com/pytorch/pytorch/issues/113029
                # This will cause memory stats to be overshadowed by this eager run.
                # To fix that, memory stats will be reset later.
                example_outputs = copy.deepcopy(model)(*example_args, **example_kwargs)

            if pytree.is_namedtuple_instance(example_outputs):
                typ = type(example_outputs)
                pytree._register_namedtuple(
                    typ,
                    serialized_type_name=f"{typ.__module__}.{typ.__name__}",
                )
            else:
                _register_dataclass_output_as_pytree(example_outputs)

            combined_args = _combine_args(model, example_args, example_kwargs)
            dynamic_shapes = _tree_map_with_path(
                _produce_dynamic_shapes_for_export, combined_args
            )

            # delete example_outputs and reset memory stats here
            del example_outputs
            if current_device == "cuda":
                empty_gpu_cache(current_device)
                torch.cuda.reset_peak_memory_stats()
                pre_clone_memory_used = torch.cuda.max_memory_allocated()
            elif current_device == "hpu":
                torch.hpu.reset_peak_memory_stats()
                pre_clone_memory_used = torch.hpu.max_memory_allocated()

            # Clone the model pre-exporting.  This prevents scenarios observed in a few
            # models, where the forward pass modifies model state while exporting, and
            # FakeTensors are thus saved as model data members.  This invalidates model
            # reuse in eager mode, so it's safest to export a model clone.
            model_clone = copy.deepcopy(model)

            # Since CPU doesn't monitor max memory allocation, anything measuring peak
            # memory will miss our transient model clone on CPU anyway.
            #
            # The justification for tracking this value (in order to remove it from the
            # AOTInductor memory measurements) is that normal usage of AOTInductor would
            # not clone the model, since the eager model would be unused post-export.
            clone_memory_used = 0.0
            if current_device == "cuda":
                clone_memory_used = (
                    torch.cuda.max_memory_allocated() - pre_clone_memory_used
                ) / 1e9
            elif current_device == "hpu":
                clone_memory_used = (
                    torch.hpu.max_memory_allocated() - pre_clone_memory_used
                ) / 1e9

            inductor_configs = {}
            if mode == "max-autotune":
                inductor_configs["max_autotune"] = True
            ep = torch.export.export(
                model_clone,
                example_args,
                example_kwargs,
                dynamic_shapes=dynamic_shapes,
                strict=False,
            )
            with torch.no_grad():
                package_path = torch._inductor.aoti_compile_and_package(
                    ep, inductor_configs=inductor_configs
                )  # type: ignore[arg-type]

            cls.cache[key] = (
                torch._inductor.aoti_load_package(package_path),
                clone_memory_used,
            )

        return cls.cache[key][0]

    @classmethod
    def get_excess_memory(cls, model) -> float:
        return cls.cache.get(weakref.ref(model), (None, 0.0))[1]


class NativeRTCache:
    cache: dict[weakref.ref, Any] = {}

    @classmethod
    def load(cls, model, example_inputs):
        from torch.export.dynamic_shapes import _combine_args, _tree_map_with_path

        key = weakref.ref(model)
        if key not in cls.cache:
            example_args, example_kwargs = _normalize_bench_inputs(example_inputs)
            example_outputs = model(*example_args, **example_kwargs)
            _register_dataclass_output_as_pytree(example_outputs)

            combined_args = _combine_args(model, example_args, example_kwargs)
            dynamic_shapes = _tree_map_with_path(
                _produce_dynamic_shapes_for_export, combined_args
            )

            ep = torch.export.export(
                model, example_args, example_kwargs, dynamic_shapes=dynamic_shapes
            )
            ep = ep.run_decompositions({})
            with tempfile.NamedTemporaryFile(delete=False) as f:
                torch.export.pt2_archive._package.package_pt2(
                    f, exported_programs={"forward": ep}
                )
                filename = f.name
            cls.cache[key] = PyModelRunner(filename, "forward")

        return cls.cache[key]


def export(model, example_inputs):
    from torch.export.dynamic_shapes import _combine_args, _tree_map_with_path

    example_args, example_kwargs = _normalize_bench_inputs(example_inputs)
    example_outputs = model(*example_args, **example_kwargs)
    _register_dataclass_output_as_pytree(example_outputs)

    combined_args = _combine_args(model, example_args, example_kwargs)
    dynamic_shapes = _tree_map_with_path(
        _produce_dynamic_shapes_for_export, combined_args
    )

    # NOTE: if args.export is ever enabled for --performance mode (rather than solely
    # --accuracy), we'll need to clone the model and subtract out extra memory usage, as
    # done in AOTInductorModelCache.
    ep = torch.export.export(
        model, example_args, example_kwargs, dynamic_shapes=dynamic_shapes, strict=True
    )

    def opt_export(_, example_inputs):
        example_args, example_kwargs = _normalize_bench_inputs(example_inputs)
        return ep.module()(*example_args, **example_kwargs)

    return opt_export


def aot_precompile(model, example_inputs):
    example_args, example_kwargs = _normalize_bench_inputs(example_inputs)

    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
        save_path = f.name

    with fresh_cache(), torch._dynamo.config.patch("enable_aot_compile", True):
        compiled_fn = torch.compile(
            model,
            fullgraph=True,
            options={"guard_filter_fn": lambda guards: [False for _ in guards]},
        ).forward.aot_compile((example_args, example_kwargs))

        compiled_fn.save_compiled_function(save_path)

        torch._dynamo.reset()
        with open(save_path, "rb") as f:
            load_start_time = time.perf_counter()
            loaded_fn = torch.compiler.load_compiled_function(f)
            load_end_time = time.perf_counter()
            print(
                f"AOT Precompile loading time: {load_end_time - load_start_time} seconds"
            )

            def opt_aot_precompile(_, example_inputs, collect_outputs=False):
                example_args, example_kwargs = _normalize_bench_inputs(example_inputs)
                return loaded_fn(model, *example_args, **example_kwargs)

            return opt_aot_precompile


def export_nativert(model, example_inputs):
    optimized = NativeRTCache.load(model, example_inputs)

    def opt_nativert(_, example_inputs, collect_outputs=False):
        example_args, example_kwargs = _normalize_bench_inputs(example_inputs)
        return optimized.run(*example_args, **example_kwargs)

    return opt_nativert


def export_aot_inductor(model, example_inputs, mode):
    optimized = AOTInductorModelCache.load(model, example_inputs, mode)

    def opt_aot_inductor(_, example_inputs, collect_outputs=False):
        example_args, example_kwargs = _normalize_bench_inputs(example_inputs)
        return optimized(*example_args, **example_kwargs)

    return opt_aot_inductor


def download_retry_decorator(download_fn):
    """
    Decorator function for applying retry logic to a download function.

    The wrapped function will be called up to 5 times and raises an exception if the function fails each time.
    After each unsuccessful attempt, there is a delay before the next attempt, which is increased linearly with the number of tries.

    Usage:
    @download_retry_decorator
    def download_function(model_name: str):
        # download logic goes here
    """

    @functools.wraps(download_fn)
    def wrapper(self, *args, **kwargs) -> Any:
        tries = 0
        total_allowed_tries = MAX_DOWNLOAD_ATTEMPTS
        while tries <= total_allowed_tries:
            try:
                model = download_fn(self, *args, **kwargs)
                return model
            except Exception as e:
                tries += 1
                if tries <= total_allowed_tries:
                    wait = tries * 30
                    print(
                        f"Failed to load model: {e}. Trying again ({tries}/{total_allowed_tries}) after {wait}s"
                    )
                    time.sleep(wait)
                else:
                    raise RuntimeError(  # noqa: B904
                        f"Failed to load model '{args}' with following error(s): {str(e)}."
                    )

    return wrapper


def read_batch_size_from_file(args, filename, model_name):
    batch_size = None
    if os.path.exists("benchmarks"):
        filename = os.path.join("benchmarks", filename)
    if not os.path.exists(filename):
        raise AssertionError(f"file not found: {filename}")
    with open(filename) as f:
        lines = f.readlines()
        lines = [i.split(",") for i in lines if len(i.strip()) > 0]
        for val in lines:
            cur_name, b = val
            if model_name == cur_name:
                batch_size = int(b)
    if batch_size is None:
        log.warning("Could not find batch size for %s", model_name)
    elif batch_size == -1:
        raise RuntimeError(
            f"Batch size is unset for {model_name} in {args.batch_size_file}"
        )
    print(f"batch size: {batch_size}")
    return batch_size


class TimeOutException(Exception):
    pass


def alarm_handler(signum, frame):
    raise TimeOutException


def exit_after(s):
    """
    Decorator to raise TimeoutException if the fn is taking more than s seconds
    to run.
    """

    def outer(fn):
        def inner(*args, **kwargs):
            signal.signal(signal.SIGALRM, alarm_handler)
            signal.alarm(s)
            try:
                result = fn(*args, **kwargs)
            finally:
                signal.alarm(0)
            return result

        return inner

    return outer


def get_peak_memory():
    return torch.cuda.max_memory_allocated() / 10**9


def null_experiment(args, model_iter_fn, model, example_inputs):
    """
    A no-op experiment useful for making sure TorchBenchark alone works properly.
    """

    return []


def cast_to(dtype, model, inputs):
    # cast model and inputs to fp16
    if dtype == torch.float16:
        model = model.half()
    else:
        model = model.to(dtype)

    def cast_and_preserve_markings(x):
        if not isinstance(x, torch.Tensor) or not x.is_floating_point():
            return x
        y = x.to(dtype)
        # Preserve dynamic/unbacked markings
        copy_dynamo_tensor_attributes(x, y)
        return y

    inputs = tree_map(cast_and_preserve_markings, inputs)
    return model, inputs


def cast_to_bf16(model, inputs):
    return cast_to(torch.bfloat16, model, inputs)


def cast_to_fp16(model, inputs):
    return cast_to(torch.float16, model, inputs)


def cast_to_fp64(model, inputs):
    return cast_to(torch.float64, model, inputs)


def cast_to_fp32(model, inputs):
    return cast_to(torch.float32, model, inputs)


class DummyGradScaler:
    def scale(self, loss):
        return loss


def get_dynamo_stats():
    # TODO: consider deepcopy'ing the entire counters struct and
    # adding a helper to do subtraction on it
    return collections.Counter(
        {
            "calls_captured": torch._dynamo.utils.counters["stats"]["calls_captured"],
            "unique_graphs": torch._dynamo.utils.counters["stats"]["unique_graphs"],
            # Frames Dynamo saw but could not convert (SkipFrame / error), so
            # they fell back to running eagerly.
            "fallbacks_to_eager": (
                torch._dynamo.utils.counters["frames"]["total"]
                - torch._dynamo.utils.counters["frames"]["ok"]
            ),
            "graph_breaks": sum(torch._dynamo.utils.counters["graph_break"].values()),
            # NB: The plus removes zero counts
            "unique_graph_breaks": len(+torch._dynamo.utils.counters["graph_break"]),
            "autograd_captures": torch._dynamo.utils.counters["compiled_autograd"][
                "captures"
            ],
            "autograd_compiles": torch._dynamo.utils.counters["compiled_autograd"][
                "compiles"
            ],
            "cudagraph_skips": torch._dynamo.utils.counters["inductor"][
                "cudagraph_skips"
            ],
        }
    )


@contextmanager
def maybe_init_distributed(should_init_distributed, rank, world_size, port="6789"):
    try:
        if should_init_distributed:
            torch.cuda.set_device(rank)
            os.environ["MASTER_ADDR"] = "localhost"
            os.environ["MASTER_PORT"] = port
            torch.distributed.init_process_group(
                "nccl", rank=rank, world_size=world_size
            )
        yield
    finally:
        if should_init_distributed:
            torch.distributed.destroy_process_group()


@contextmanager
def maybe_snapshot_memory(should_snapshot_memory, suffix):
    # Enables Memory Snapshot tool for memory deep dives:
    # https://pytorch.org/blog/understanding-gpu-memory-1/
    try:
        if should_snapshot_memory:
            torch.cuda.memory._record_memory_history(max_entries=100000)
        yield
    finally:
        if should_snapshot_memory:
            try:
                suffix = artifact_safe_name(suffix)
                torch.cuda.memory._dump_snapshot(
                    os.path.join(
                        torch._dynamo.config.base_dir,
                        f"{output_filename.rstrip('.csv')}_{suffix}.pickle",
                    )
                )
            except Exception:
                log.exception("Failed to save memory snapshot")

            torch.cuda.memory._record_memory_history(enabled=None)


@dataclasses.dataclass(frozen=True)
class BenchmarkWorkload:
    # iter_fn(model, inputs, collect_outputs=True) runs one request.
    iter_fn: Callable
    # setup_fn(model, inputs) prepares each request outside the compiled and
    # timed iteration.
    setup_fn: Callable | None = None
    # Compile model.forward instead of iter_fn.
    compile_forward: bool = False
    report_eager_latency: bool = False
    # CSV throughput columns mapped to tokens per request; the reported rate
    # covers all --iterations-per-run requests.
    request_tokens: dict[str, int] | None = None
    # Performance warmup; measured iterations determine compilation latency.
    measure_iters: int = 5
    stabilization_iters: int = 0


class BenchmarkRunner:
    suite_name: str | None = None

    def __init__(self):
        self.model_iter_fn = None
        self.grad_scaler = DummyGradScaler()
        self.autocast = contextlib.nullcontext
        self.autocast_arg = {}
        self.optimizer: torch.optim.Optimizer | None = None
        self._args = None

    def setup_amp(self, current_device=None):
        if self.args.only in self.fp32_only_models:
            return

        devices = [current_device] if current_device else self.args.devices
        if self.args.amp:
            # AMP training can lead to small loss values which can underflow
            # gradient values returning in zero gradients. To solve this
            # problem, PyTorch introduces GradScaler. GradScaler is a stateful
            # structure, that scales the loss values to prevent underflow. Loss
            # values are big at the beginning of training (therefore not
            # requiring scaling), while loss value tends to be small as network
            # starts getting better (requiring scaling). GradScaler manages all
            # of this fine tuning, checking the gradients are turning to inf,
            # discarding such batches.

            # Since we are not running a long iteration, default value of
            # init_scale 65536 is going to turn all gradients to inf. Therefore,
            # we just use a init_scale of 2.0 for benchmarking purpose.

            # Disabling Gradscaler because
            #  1) Benchmark setup runs 2 iterations of fwd-bwd. So, not useful.
            #  2) Current setup shares grad_scaler for eager and dynamo model,
            #  which is bad as Gradscaler has state and can adjust the scaling
            #  factor between eager and dynamo run, making accuracy check
            #  harder.
            # self.grad_scaler = torch.amp.GradScaler(device="cuda", init_scale=2.0)
            self.autocast = functools.partial(
                torch.amp.autocast, device_type=devices[0]
            )
            if self.args.amp_dtype is None:
                if self.args.only in self.amp_dtype_bfloat16:
                    self.autocast_arg["dtype"] = torch.bfloat16
            else:
                amp_dtype = (
                    torch.float16
                    if self.args.amp_dtype == "float16"
                    else torch.bfloat16
                )
                self.autocast_arg["dtype"] = amp_dtype

    def init_optimizer(self, name, device, params):
        device_type = torch.device(device).type

        capturable_devices = {
            "cuda",
            torch._C._get_privateuse1_backend_name(),
        }

        if (
            device_type in capturable_devices
            and self.args.training
            and name not in CI_SKIP_OPTIMIZER
        ):
            use_sgd = (
                (name in CI_USE_SGD and self.args.ci)
                or name in BENCHMARK_USE_SGD
                or (
                    torch.version.hip is None
                    and self.args.backend == "inductor"
                    and self.args.accuracy
                    and name in CUDA_INDUCTOR_ACCURACY_USE_SGD
                )
            )
            if use_sgd:
                self.optimizer = torch.optim.SGD(params, lr=0.01, foreach=True)
                # Disable multi_tensor_sgd for benchmarking, there isn't a large performance benefit (~1%) to compiling
                # this optimizer because it is a single foreach add, and increases compile time.
                # After autotuning and fake tensor caching lands, we can enable, because the compile time impact will be lower.
                # Fake Tensor caching: https://github.com/pytorch/pytorch/pull/113873
                # Autotuning: https://github.com/pytorch/pytorch/issues/117447
                self.optimizer.step = torch._dynamo.disable(self.optimizer.step)
            else:
                self.optimizer = torch.optim.Adam(
                    params, lr=0.01, capturable=True, foreach=True
                )
        else:
            self.optimizer = None

    @property
    def args(self):
        return self._args

    @args.setter
    def args(self, args):
        self._args = args

    @property
    def skip_models(self):
        return set()

    @property
    def skip_models_for_cuda(self):
        return set()

    @property
    def skip_models_for_xpu(self):
        return set()

    @property
    def skip_models_for_cpu(self):
        return set()

    @property
    def skip_models_for_cpu_aarch64(self):
        return set()

    @property
    def skip_models_for_freezing_cpu(self):
        return set()

    @property
    def skip_models_for_freezing_cuda(self):
        return set()

    @property
    def slow_models(self):
        return set()

    @property
    def very_slow_models(self):
        return set()

    @property
    def non_deterministic_models(self):
        return set()

    @property
    def fp32_only_models(self):
        return set()

    @property
    def force_amp_for_fp16_bf16_models(self):
        return set()

    @property
    def force_fp16_for_bf16_models(self):
        return set()

    @property
    def amp_dtype_bfloat16(self):
        return set()

    @property
    def skip_not_suitable_for_training_models(self):
        return set()

    @property
    def failing_torchinductor_models(self):
        return set()

    @property
    def failing_fx2trt_models(self):
        return set()

    @property
    def skip_accuracy_checks_large_models_dashboard(self):
        return set()

    @property
    def skip_accuracy_check_as_eager_non_deterministic(self):
        return set()

    @property
    def skip_multiprocess_models(self):
        return set()

    @property
    def skip_models_due_to_control_flow(self):
        return set()

    @property
    def skip_models_due_to_export_not_supported(self):
        return set()

    @property
    def disable_cudagraph_models(self):
        return set()

    @property
    def guard_on_nn_module_models(self):
        return set()

    def get_tolerance_and_cosine_flag(self, is_training, current_device, name):
        raise NotImplementedError

    @property
    def equal_nan(self):
        equal_nan = True
        if self.args.float32:
            equal_nan = False
        return equal_nan

    def use_larger_multiplier_for_smaller_tensor(self, name):
        return False

    def use_iou_for_bool_accuracy(self, name):
        return False

    def get_iou_threshold(self, name):
        return 0.99

    def get_accuracy_check_runs(self, name):
        return 1

    def validate_args(self, args):
        if args.hf_inference_mode != "generate":
            raise ValueError(
                f"--hf-inference-mode={args.hf_inference_mode} requires the huggingface suite"
            )
        if args.prompt_length is not None:
            raise ValueError("--prompt-length requires the huggingface suite")
        if args.decode_length is not None:
            raise ValueError("--decode-length requires the huggingface suite")
        if args.tp_size != 1:
            raise ValueError("--tp-size requires the huggingface suite")

    def get_workload(self, example_inputs, *, is_performance=False):
        # Suites may retain a different accuracy workload, such as forward vs generate.
        return BenchmarkWorkload(self.model_iter_fn)

    @property
    def tp_group(self):
        return torch.distributed.group.WORLD if self.args.tp_size > 1 else None

    def agree_on_status(self, status):
        """
        Returns the first status other than "pass" in rank order, so that every
        rank of a TP group takes the same path, even if only one rank failed.
        """
        if self.tp_group is None:
            return status
        statuses = gather_across_ranks(status, self.tp_group)
        return next((s for s in statuses if s != "pass"), "pass")

    def get_model_metadata(self, example_inputs):
        # Override raw CLI settings with effective per-model values in result metadata.
        return {}

    def get_requested_metadata(self, model_name):
        # Like get_model_metadata, for rows written without a loaded model.
        return {}

    def iter_models(self, args):
        for model_name in self.iter_model_names(args):
            for device in args.devices:
                try:
                    yield self.load_model(
                        device,
                        model_name,
                        batch_size=args.batch_size,
                    )
                except NotImplementedError:
                    continue  # bad benchmark implementation

    def deepcopy_model(self, model):
        return copy.deepcopy(model)

    def cast_based_on_args(self, model, example_inputs):
        if self.args.float32 or self.args.only in self.fp32_only_models:
            if not self.args.float32:
                log.warning("Model %s supports float32 only", self.args.only)
            model, example_inputs = cast_to_fp32(model, example_inputs)
        elif self.args.float16:
            if self.args.only in self.force_amp_for_fp16_bf16_models:
                log.warning(
                    "Model %s does not support float16, running with amp instead",
                    self.args.only,
                )
                self.args.amp = True
                self.setup_amp()
            else:
                model, example_inputs = cast_to_fp16(model, example_inputs)
        elif self.args.bfloat16:
            if self.args.only in self.force_amp_for_fp16_bf16_models:
                log.warning(
                    "Model %s does not support bfloat16, running with amp instead",
                    self.args.only,
                )
                self.args.amp = True
                self.setup_amp()
            elif self.args.only in self.force_fp16_for_bf16_models:
                log.warning(
                    "Model %s does not support bfloat16, running with float16 instead",
                    self.args.only,
                )
                model, example_inputs = cast_to_fp16(model, example_inputs)
            else:
                model, example_inputs = cast_to_bf16(model, example_inputs)

        return model, example_inputs

    def validate_model(self, name, model, example_inputs):
        """
        Runs the eager model with example inputs to ensure that eager passes.
        """
        model = self.deepcopy_model(model)
        example_inputs = clone_inputs(example_inputs)
        model, example_inputs = self.cast_based_on_args(model, example_inputs)
        workload = self.get_workload(example_inputs)
        with self.pick_grad(name, self.args.training):
            try:
                if workload.setup_fn is not None:
                    workload.setup_fn(model, example_inputs)
                workload.iter_fn(model, example_inputs)
            except Exception as e:
                raise RuntimeError("Eager run failed") from e

    def maybe_cast(self, model, example_inputs):
        model, example_inputs = self.cast_based_on_args(model, example_inputs)
        return model, example_inputs

    def decay_batch_exp(self, batch_size, factor=0.5, divisor=2):
        out_batch_size = batch_size * factor
        if out_batch_size > divisor:
            out_batch_size = (out_batch_size + 1) // divisor * divisor
        else:
            out_batch_size = batch_size - 1
        return max(0, int(out_batch_size))

    def batch_size_finder(self, device, model_name, initial_batch_size=1024):
        batch_size = initial_batch_size
        while batch_size >= 1:
            empty_gpu_cache(device)
            try:
                device, name, model, example_inputs, _ = self.load_model(
                    device,
                    model_name,
                    batch_size,
                )
                self.model_iter_fn(model, example_inputs)
                return batch_size
            except RuntimeError as e:
                error_str = str(e)
                if "channels_last" in error_str:
                    break
            batch_size = self.decay_batch_exp(batch_size)
        return 1

    def run_n_iterations(self, mod, inputs, model_iter_fn, *, setup_fn=None):
        n = max(self.args.iterations, 1)
        for i in range(n):
            if setup_fn is not None:
                setup_fn(mod, inputs)
            result = model_iter_fn(mod, inputs, collect_outputs=i == n - 1)
        return result

    @torch._disable_dynamo(recursive=True)
    def optimizer_zero_grad(self, mod):
        if self.optimizer is not None:
            self.optimizer.zero_grad(True)
        else:
            mod.zero_grad(True)

    def optimizer_step(self):
        if self.optimizer is not None:
            self.optimizer.step()

    def get_benchmark_indices(self, length):
        start = self._args.partition_id * (length // self._args.total_partitions)
        end = (
            (self._args.partition_id + 1) * (length // self._args.total_partitions)
            if self._args.partition_id < self._args.total_partitions - 1
            else length
        )
        return start, end

    def get_fsdp_auto_wrap_policy(self, model_name: str):
        from torch.distributed.fsdp.wrap import (
            ModuleWrapPolicy,
            size_based_auto_wrap_policy,
        )

        # handcrafted wrap policy
        MODEL_FSDP_WRAP = {
            "stable_diffusion_unet": (
                "diffusers.models.transformers.transformer_2d",
                "Transformer2DModel",
            ),
            "llama_v2_7b_16h": (
                "transformers.models.llama.modeling_llama",
                "LlamaDecoderLayer",
            ),
            "nanogpt": ("torchbenchmark.models.nanogpt.model", "Block"),
        }

        if model_name not in MODEL_FSDP_WRAP:
            # default to using wrap policy based on module size
            return functools.partial(
                size_based_auto_wrap_policy, recurse=True, min_num_params=int(1e5)
            )

        module_name, class_name = MODEL_FSDP_WRAP[model_name]
        model_class = getattr(importlib.import_module(module_name), class_name)
        return ModuleWrapPolicy((model_class,))

    def deepcopy_and_maybe_parallelize(self, model):
        model = self.deepcopy_model(model)
        if self.args.ddp:
            if not torch.distributed.is_available():
                raise AssertionError(
                    "Can't use DDP without a distributed enabled build"
                )
            from torch.nn.parallel import DistributedDataParallel as DDP

            model = DDP(model, find_unused_parameters=True)
        elif self.args.fsdp:
            if not torch.distributed.is_available():
                raise AssertionError(
                    "Can't use FSDP without a distributed enabled build"
                )
            from torch.distributed.fsdp import (
                FullyShardedDataParallel as FSDP,
                MixedPrecision,
            )

            if self.args.float16:
                dtype = torch.float16
            elif self.args.bfloat16:
                dtype = torch.bfloat16
            else:
                dtype = torch.float32

            mp_policy = MixedPrecision(
                param_dtype=dtype,
                # Gradient communication precision.
                reduce_dtype=dtype,
                # Buffer precision.
                buffer_dtype=dtype,
            )

            model = FSDP(
                model,
                use_orig_params=True,
                device_id=torch.cuda.current_device()
                if self.args.devices[-1] == "cuda"
                else None,
                mixed_precision=mp_policy,
                limit_all_gathers=True,
                auto_wrap_policy=self.get_fsdp_auto_wrap_policy(self.args.only),
            )
        return model

    def _write_accuracy_row(self, status, dynamo_start_stats, tag):
        """
        Shared CSV + signpost writer for accuracy checks.
        """
        tp_headers, tp_fields = tensor_parallel_identity(self.args)
        headers = ["dev", "name", "batch_size", *tp_headers, "accuracy"]
        fields = [current_device, current_name, current_batch_size, *tp_fields, status]

        if tag is not None:
            headers.insert(3, "tag")
            fields.insert(3, tag)

        o_headers = list(headers)
        o_fields = list(fields)

        dynamo_stats = get_dynamo_stats()
        dynamo_stats.subtract(dynamo_start_stats)
        for k, v in dynamo_stats.items():
            headers.append(k)
            fields.append(v)

        total_wall_time = output_signpost(
            dict(zip(o_headers, o_fields)),
            self.args,
            self.suite_name,
        )
        headers.append("compilation_latency")
        fields.append(total_wall_time)
        write_outputs(output_filename, headers, fields)

        if self.args.print_compilation_time:
            print(f"Compilation time (from dynamo_timed): {total_wall_time}")

    def check_accuracy(
        self, name, model, example_inputs, optimize_ctx, experiment, tag
    ):
        """
        Checks accuracy.
        1) Collect the outputs with fp64 datatype. This is useful for error checking.
        2) Checks if eager itself has variations.
        """
        workload = self.get_workload(example_inputs)
        model_iter_fn = workload.iter_fn
        start_stats = get_dynamo_stats()

        def record_status(accuracy_status, dynamo_start_stats):
            """
            Records the status in the csv file
            """
            if current_name in self.non_deterministic_models:
                if accuracy_status in (
                    "pass",
                    "eager_two_runs_differ",
                    "fail_accuracy",
                ):
                    accuracy_status = "pass"

            self._write_accuracy_row(accuracy_status, dynamo_start_stats, tag)
            return accuracy_status

        if name in self.skip_accuracy_checks_large_models_dashboard:
            return record_status("pass_due_to_skip", dynamo_start_stats=start_stats)

        # Skip all accuracy check for the torchao backend
        if self.args.backend == "torchao":
            return record_status("pass_due_to_skip", dynamo_start_stats=start_stats)

        with self.pick_grad(name, self.args.training):
            # Collect the fp64 reference outputs to be used later for accuracy checking.
            fp64_outputs = None
            model_fp64 = None
            inputs_fp64 = None
            try:
                model_fp64, inputs_fp64 = cast_to_fp64(
                    self.deepcopy_and_maybe_parallelize(model),
                    clone_inputs(example_inputs),
                )
                self.init_optimizer(name, current_device, model_fp64.parameters())
                fp64_outputs = self.run_n_iterations(
                    model_fp64, inputs_fp64, model_iter_fn, setup_fn=workload.setup_fn
                )
                fp64_outputs = tree_map(
                    lambda x: x.to(torch.float64)
                    if isinstance(x, torch.Tensor) and x.is_floating_point()
                    else x,
                    fp64_outputs,
                )
            except Exception:
                exit_on_tensor_parallel_error(self.args)
                log.warning(
                    "fp64 golden ref were not generated for %s. Setting accuracy check to cosine",
                    name,
                    exc_info=True,
                )
                self.args.cosine = True
                fp64_outputs = None
            finally:
                del model_fp64, inputs_fp64
                empty_gpu_cache(current_device)

            tolerance, cos_similarity = self.get_tolerance_and_cosine_flag(
                self.args.training, current_device, name
            )

            # Cast the model to float16/float32 as necessary
            model, example_inputs = self.maybe_cast(model, example_inputs)

            # Get results of native pytorch
            reset_rng_state()
            model_copy = None
            try:
                with torch.compiler.set_stance("force_eager"):
                    model_copy = self.deepcopy_and_maybe_parallelize(model)
                    self.init_optimizer(name, current_device, model_copy.parameters())
                    correct_result = self.run_n_iterations(
                        model_copy,
                        clone_inputs(example_inputs),
                        model_iter_fn,
                        setup_fn=workload.setup_fn,
                    )
            except Exception as e:
                exit_on_tensor_parallel_error(self.args)
                accuracy_status = (
                    "eager_1st_run_OOM"
                    if isinstance(e, torch.cuda.OutOfMemoryError)
                    else "eager_1st_run_fail"
                )
                log.exception("")
                return record_status(accuracy_status, dynamo_start_stats=start_stats)
            finally:
                del model_copy
                empty_gpu_cache(current_device)

            # Rerun native pytorch
            reset_rng_state()
            model_copy = None
            try:
                with torch.compiler.set_stance("force_eager"):
                    model_copy = self.deepcopy_and_maybe_parallelize(model)
                    self.init_optimizer(name, current_device, model_copy.parameters())
                    correct_rerun_result = self.run_n_iterations(
                        model_copy,
                        clone_inputs(example_inputs),
                        model_iter_fn,
                        setup_fn=workload.setup_fn,
                    )
            except Exception as e:
                exit_on_tensor_parallel_error(self.args)
                accuracy_status = (
                    "eager_2nd_run_OOM"
                    if isinstance(e, torch.cuda.OutOfMemoryError)
                    else "eager_2nd_run_fail"
                )
                log.exception("")
                return record_status(accuracy_status, dynamo_start_stats=start_stats)
            finally:
                del model_copy
                empty_gpu_cache(current_device)

            # Two eager runs should have exactly same result, within tolerance.
            # TODO If we want the above to be true, then deterministic should be set.
            # For example, MIOpen convolutions could be implemented with non-deterministic algos.
            is_same = True
            try:
                if (
                    name not in self.skip_accuracy_check_as_eager_non_deterministic
                    and not same(
                        correct_result,
                        correct_rerun_result,
                        fp64_ref=None,
                        cos_similarity=False,
                        tol=tolerance if torch.version.hip else 0,
                        equal_nan=self.equal_nan,
                        use_larger_multiplier_for_smaller_tensor=self.use_larger_multiplier_for_smaller_tensor(
                            name
                        ),
                    )
                ):
                    is_same = False
            except Exception:
                exit_on_tensor_parallel_error(self.args)
                # Sometimes torch.allclose may throw RuntimeError
                is_same = False

            accuracy_status = self.agree_on_status(
                "pass" if is_same else "eager_two_runs_differ"
            )
            if accuracy_status != "pass":
                return record_status(accuracy_status, dynamo_start_stats=start_stats)

            correct_rerun_result = None

            # Support multiple accuracy check runs for flaky models
            accuracy_check_runs = self.get_accuracy_check_runs(name)
            pass_count = 0

            for run_idx in range(accuracy_check_runs):
                # Run with Dynamo
                reset_rng_state()
                torch._dynamo.reset()
                torch._dynamo.utils.counters.clear()
                model_copy = None
                run_passed = True

                try:
                    model_copy = self.deepcopy_and_maybe_parallelize(model)
                    self.init_optimizer(name, current_device, model_copy.parameters())
                    if (
                        self.args.export
                        or self.args.export_aot_inductor
                        or self.args.export_nativert
                        or self.args.aot_precompile
                    ):
                        # apply export on module directly
                        # no need for n iterations
                        # the logic should be the same to self.model_iter_fn (forward_pass)
                        with self.autocast(**self.autocast_arg):
                            optimized_model_iter_fn = optimize_ctx(
                                model_copy, example_inputs
                            )
                            new_result = optimized_model_iter_fn(
                                model_copy, example_inputs
                            )
                    else:
                        if workload.compile_forward:
                            model_copy.forward = optimize_ctx(model_copy.forward)
                            optimized_model_iter_fn = model_iter_fn
                        else:
                            optimized_model_iter_fn = optimize_ctx(model_iter_fn)
                        new_result = self.run_n_iterations(
                            model_copy,
                            example_inputs,
                            optimized_model_iter_fn,
                            setup_fn=workload.setup_fn,
                        )
                except Exception as e:
                    exit_on_tensor_parallel_error(self.args)
                    log.exception("")
                    print(
                        "TorchDynamo optimized model failed to run because of following error"
                    )
                    accuracy_status = (
                        "OOM"
                        if isinstance(e, torch.cuda.OutOfMemoryError)
                        else "fail_to_run"
                    )
                    return record_status(
                        accuracy_status, dynamo_start_stats=start_stats
                    )
                finally:
                    del model_copy

                if name in self.skip_accuracy_check_as_eager_non_deterministic:
                    return record_status(
                        "pass_due_to_skip", dynamo_start_stats=start_stats
                    )

                force_max_multiplier = False
                if (
                    self.args.freezing
                    and self.args.bfloat16
                    and torch._dynamo.utils.counters["inductor"]["binary_folding_conv"]
                    > 0
                ):
                    force_max_multiplier = True

                try:
                    if self.args.training and self.args.amp:
                        if process_fn := self.get_output_amp_train_process_func.get(
                            name, None
                        ):
                            correct_result = process_fn(correct_result)
                            new_result = process_fn(new_result)
                            fp64_outputs = process_fn(fp64_outputs)

                    if (
                        self.args.save_model_outputs_to
                        and self.args.compare_model_outputs_with
                        and self.args.save_model_outputs_to
                        == self.args.compare_model_outputs_with
                    ):
                        log.warning(
                            "args.save_model_outputs_to and args.compare_model_outputs_with points to the same path."
                            "Result will be undefined."
                        )

                    if self.args.save_model_outputs_to:
                        print(
                            f"Save model outputs to: {self.args.save_model_outputs_to}"
                        )
                        torch.save(new_result, self.args.save_model_outputs_to)

                    if self.args.compare_model_outputs_with:
                        print(
                            f"Load model outputs from {self.args.compare_model_outputs_with} to compare"
                        )
                        saved_result = torch.load(
                            self.args.compare_model_outputs_with, weights_only=False
                        )
                        is_bitwise_same = bitwise_same(saved_result, new_result)
                        if not is_bitwise_same:
                            print(
                                "The result is not bitwise equivalent to the previously saved result"
                            )
                            return record_status(
                                "not_bitwise_equivalent",
                                dynamo_start_stats=start_stats,
                            )

                        print(
                            "The result is bitwise equivalent to the previously saved result"
                        )
                        del saved_result

                    if not same(
                        correct_result,
                        new_result,
                        fp64_outputs,
                        equal_nan=self.equal_nan,
                        use_larger_multiplier_for_smaller_tensor=self.use_larger_multiplier_for_smaller_tensor(
                            name
                        ),
                        cos_similarity=cos_similarity,
                        tol=tolerance,
                        force_max_multiplier=force_max_multiplier,
                        use_iou_for_bool=self.use_iou_for_bool_accuracy(name),
                        iou_threshold=self.get_iou_threshold(name),
                    ):
                        run_passed = False
                except Exception:
                    exit_on_tensor_parallel_error(self.args)
                    # Sometimes torch.allclose may throw RuntimeError
                    run_passed = False

                run_passed = (
                    self.agree_on_status("pass" if run_passed else "fail_accuracy")
                    == "pass"
                )
                if run_passed:
                    pass_count += 1

                if accuracy_check_runs > 1:
                    log.info(
                        "Accuracy check run %d/%d: %s",
                        run_idx + 1,
                        accuracy_check_runs,
                        "passed" if run_passed else "failed",
                    )

            # Pass if majority of runs pass (more than half)
            is_same = pass_count > accuracy_check_runs // 2

            if accuracy_check_runs > 1:
                log.info(
                    "Accuracy check summary: %d/%d runs passed, %s",
                    pass_count,
                    accuracy_check_runs,
                    "PASS" if is_same else "FAIL",
                )

            if not is_same:
                if self.args.skip_accuracy_check:
                    accuracy_status = "pass_due_to_skip"
                else:
                    accuracy_status = "fail_accuracy"
                return record_status(accuracy_status, dynamo_start_stats=start_stats)

        return record_status(accuracy_status, dynamo_start_stats=start_stats)

    def check_batch_invariance(
        self, name, model, example_inputs, optimize_ctx, experiment, tag
    ):
        """
        Batch invariance check: run the compiled forward at N, N/2, ..., 1 and
        verify each output matches the reference sliced to that range bitwise.

        Always exercises forward-only, even under --training: batch invariance
        is a property of the forward pass; backward and optimizer step
        aggregate over the batch and are not batch-invariant by construction.
        Models with batch-dependent forward ops (e.g. BatchNorm in train mode)
        will still fail here -- that's inherent, not a harness bug.
        """
        start_stats = get_dynamo_stats()

        def record_status(status, dynamo_start_stats):
            self._write_accuracy_row(status, dynamo_start_stats, tag)
            return status

        if name in self.skip_accuracy_checks_large_models_dashboard:
            return record_status("pass_due_to_skip", dynamo_start_stats=start_stats)

        if (
            name in self.skip_accuracy_check_as_eager_non_deterministic
            or name in self.non_deterministic_models
        ):
            return record_status("pass_due_to_skip", dynamo_start_stats=start_stats)

        full_batch = current_batch_size
        if full_batch is None or full_batch < 2:
            return record_status("pass_due_to_skip", dynamo_start_stats=start_stats)

        # If no input tensor has batch as its first dim, the slicer below is a
        # no-op and the comparison would trivially pass without actually
        # exercising batch invariance. Skip rather than report a misleading pass.
        if not any(
            isinstance(x, torch.Tensor) and x.dim() > 0 and x.shape[0] == full_batch
            for x in pytree.tree_leaves(example_inputs)
        ):
            return record_status("pass_due_to_skip", dynamo_start_stats=start_stats)

        def make_slicer(target):
            def slicer(x):
                if x.dim() > 0 and x.shape[0] == full_batch:
                    return x[:target].contiguous()
                return x

            return slicer

        def run_fresh(inputs):
            # Rebuild model for every run so parameter-mutating side effects
            # (BN running stats, caches, etc.) from a prior run don't bleed
            # into the next comparison. Force eval mode regardless of
            # --training: dropout and train-mode BN are batch-size-dependent
            # by construction. Forward-only: backward/optimizer aggregate
            # over the batch and are not batch-invariant by construction.
            reset_rng_state()
            torch._dynamo.reset()
            torch._dynamo.utils.counters.clear()
            model_copy = self.deepcopy_and_maybe_parallelize(model)
            model_copy.eval()
            try:
                optimized_iter_fn = optimize_ctx(self.forward_pass)
                return self.run_n_iterations(model_copy, inputs, optimized_iter_fn)
            finally:
                del model_copy
                empty_gpu_cache(current_device)

        with self.pick_grad(name, self.args.training):
            model, example_inputs = self.maybe_cast(model, example_inputs)

            try:
                reference = run_fresh(clone_inputs(example_inputs))
            except Exception as e:
                log.exception("")
                status = (
                    "OOM"
                    if isinstance(e, torch.cuda.OutOfMemoryError)
                    else "fail_to_run"
                )
                return record_status(status, dynamo_start_stats=start_stats)

            size = full_batch // 2
            while size >= 1:
                slicer = make_slicer(size)
                sliced_inputs = tree_map_only(
                    torch.Tensor, slicer, clone_inputs(example_inputs)
                )

                try:
                    out = run_fresh(sliced_inputs)
                except Exception as e:
                    log.exception("")
                    status = (
                        "OOM"
                        if isinstance(e, torch.cuda.OutOfMemoryError)
                        else f"fail_to_run_at_batch_{size}"
                    )
                    return record_status(status, dynamo_start_stats=start_stats)

                reference_sliced = tree_map_only(torch.Tensor, slicer, reference)

                # Only compare batch-first output tensors. Aggregated outputs
                # (e.g. HuggingFace's MaskedLMOutput.loss) don't have a batch
                # dim and legitimately differ between batch sizes; comparing
                # them would produce misleading failures.
                def keep_batch_first(x):
                    return x if x.dim() > 0 and x.shape[0] == size else None

                ref_for_cmp = tree_map_only(
                    torch.Tensor, keep_batch_first, reference_sliced
                )
                out_for_cmp = tree_map_only(torch.Tensor, keep_batch_first, out)

                try:
                    is_same = bitwise_same(
                        ref_for_cmp, out_for_cmp, equal_nan=self.equal_nan
                    )
                except Exception:
                    is_same = False

                if not is_same:
                    if self.args.skip_accuracy_check:
                        return record_status(
                            "pass_due_to_skip", dynamo_start_stats=start_stats
                        )
                    return record_status(
                        f"fail_batch_invariance_at_{size}",
                        dynamo_start_stats=start_stats,
                    )

                size //= 2

        return record_status("pass", dynamo_start_stats=start_stats)

    def check_tolerance(
        self, name, model, example_inputs, optimize_ctx, base_device="cpu"
    ):
        """
        Checks tolerance based on https://pytorch.org/docs/stable/generated/torch.allclose.html.
        """
        tolerance_status = "pass"
        if name in self.skip_accuracy_checks_large_models_dashboard:
            tolerance_status = "pass_due_to_skip"
            return tolerance_status
        # Cast the model to float16/float32 as necessary
        model, example_inputs = self.maybe_cast(model, example_inputs)

        with self.pick_grad(name, self.args.training):
            # Get results of native pytorch
            reset_rng_state()
            model_copy = copy.deepcopy(model)
            model_copy = model_copy.to(base_device)
            example_inputs_copy = copy.deepcopy(example_inputs)
            example_inputs_copy = tree_map(
                lambda x: x.to(base_device), example_inputs_copy
            )
            self.init_optimizer(name, base_device, model_copy.parameters())
            correct_result = self.run_n_iterations(
                model_copy, example_inputs_copy, self.model_iter_fn
            )

            # Run with Dynamo
            # Sometime CI fails with random triton compilation failure which will be skipped for now
            # TODO: revisit this after switching to new Triton runtime
            reset_rng_state()
            torch._dynamo.reset()
            try:
                self.init_optimizer(name, current_device, model.parameters())
                optimized_model_iter_fn = optimize_ctx(self.model_iter_fn)
                new_result = self.run_n_iterations(
                    model_copy, example_inputs, optimized_model_iter_fn
                )
            except Exception:
                log.exception("")
                print(
                    "TorchDynamo optimized model failed to run because of following error"
                )
                return "fail_to_run"

            def dump_max_mean_values(tol, ref, res):
                if isinstance(ref, (list, tuple, torch.nn.ParameterList, torch.Size)):
                    for refi, resi in zip(ref, res):
                        dump_max_mean_values(tol, refi, resi)
                elif isinstance(ref, dict):
                    for k in ref:
                        dump_max_mean_values(tol, ref[k], res[k])
                elif isinstance(ref, torch.Tensor):
                    res = res.to(base_device)
                    t = torch.abs(ref - res) / (1 + torch.abs(ref))
                    tol.append(t.flatten().to(torch.float32))
                return tol

            tol = []
            dump_max_mean_values(tol, correct_result, new_result)
            tol = torch.cat(tol)
            tol = torch.tensor(tol)
            max = torch.max(tol)
            mean = torch.mean(tol)
            div = torch.std(tol)
            headers = ["dev", "name", "batch_size", "max", "mean", "std"]
            fields = [
                current_device,
                current_name,
                current_batch_size,
                max.item(),
                mean.item(),
                div.item(),
            ]
            write_outputs(output_filename, headers, fields)
        return tolerance_status

    def run_performance_test_non_alternate(
        self, name, model, example_inputs, optimize_ctx, experiment, tag=None
    ):
        "Run performance test in non-alternately."
        if experiment.func is not latency_experiment:
            raise AssertionError(
                f"Must run with latency_experiment, got {experiment.func}"
            )

        def warmup(fn, model, example_inputs, mode, niters=10):
            gc.collect()
            peak_mem = 0
            start_stats = get_dynamo_stats()
            try:
                if current_device == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                    empty_gpu_cache(current_device)
                elif current_device == "hpu":
                    torch.hpu.reset_peak_memory_stats()
                t0 = time.perf_counter()
                for _ in range(niters):
                    fn(model, example_inputs)
                t1 = time.perf_counter()
                latency = t1 - t0
                if current_device == "cuda":
                    peak_mem = get_peak_memory()
                elif current_device == "hpu":
                    peak_mem = torch.hpu.max_memory_allocated() / 10**9
                elif current_device == "cpu":
                    total = psutil.virtual_memory().total
                    percentage = psutil.Process(os.getpid()).memory_percent()
                    peak_mem = percentage * total / 10**9
            except Exception:
                exit_on_tensor_parallel_error(self.args)
                log.exception("Backend %s failed in warmup()", mode)
                write_csv_when_exception(
                    self.args, current_name, "warmup_failed", current_device
                )
                output_signpost({}, self.args, self.suite_name, error="warmup_failed")
                return sys.exit(-1)
            dynamo_stats = get_dynamo_stats()
            dynamo_stats.subtract(start_stats)
            return latency, peak_mem, dynamo_stats

        # Cast the model to float16/float32 as necessary
        model, example_inputs = self.maybe_cast(model, example_inputs)

        # Use distributed wrapping as necessary
        model = self.deepcopy_and_maybe_parallelize(model)

        if not hasattr(model, name):
            model.name = name
        self.init_optimizer(name, current_device, model.parameters())

        # The self.autocast context is needed for the model we export with aot_compile,
        # similar to what we do in the check_accuracy function
        ctx = (
            self.autocast(**self.autocast_arg)
            if self.args.export_aot_inductor
            else contextlib.nullcontext()
        )

        with self.pick_grad(name, self.args.training), ctx:
            ok, total = Stats.reset_counters()
            experiment_kwargs = {}
            if tag is not None:
                experiment_kwargs["tag"] = tag
            results = []

            with maybe_snapshot_memory(
                self.args.snapshot_memory, f"eager_{self.args.only}"
            ):
                eager_latency, eager_peak_mem, _ = warmup(
                    self.model_iter_fn, model, example_inputs, "eager"
                )
                if self.args.use_warm_peak_memory:
                    _, eager_peak_mem, _ = warmup(
                        self.model_iter_fn, model, example_inputs, "eager", niters=1
                    )

            baseline_timings = experiment(
                self.model_iter_fn,
                model,
                example_inputs,
                mark="expected",
                **experiment_kwargs,
            )

            # reset dynamo
            torch._dynamo.reset()

            if self.args.export_aot_inductor:
                optimized_model_iter_fn = optimize_ctx
            else:
                optimized_model_iter_fn = optimize_ctx(self.model_iter_fn)

            with maybe_snapshot_memory(
                self.args.snapshot_memory, f"compiled_{self.args.only}"
            ):
                dynamo_latency, dynamo_peak_mem, dynamo_stats = warmup(
                    optimized_model_iter_fn, model, example_inputs, "dynamo"
                )
                if self.args.use_warm_peak_memory:
                    _, dynamo_peak_mem, _ = warmup(
                        optimized_model_iter_fn,
                        model,
                        example_inputs,
                        "dynamo",
                        niters=1,
                    )
                # If we use warm peak memory, the AOT model loading transient memory
                # won't be present on the warm measurement.  We only have to account for
                # it when using cold memory.
                elif self.args.export_aot_inductor:
                    dynamo_peak_mem -= AOTInductorModelCache.get_excess_memory(model)

            if self.args.profile_dynamo_cache_lookup:
                with torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CPU]
                ) as prof:
                    warmup(optimized_model_iter_fn, model, example_inputs, "dynamo")

                events = list(
                    filter(
                        lambda event: "TorchDynamo Cache Lookup" in event.key,
                        prof.key_averages(),
                    )
                )
                dynamo_cache_lookup_latency = events[0].self_cpu_time_total

            compilation_time = dynamo_latency - eager_latency
            compression_ratio = (
                eager_peak_mem / dynamo_peak_mem if dynamo_peak_mem else 0.0
            )
            if self.args.print_memory:
                print(
                    f"memory: eager: {eager_peak_mem:.2f} GB, "
                    f"dynamo: {dynamo_peak_mem:.2f} GB, "
                    f"ratio: {compression_ratio:.2f}"
                )

            if self.args.print_compilation_time:
                print(f"Compilation time: {compilation_time:.2f}")

            if experiment.func is speedup_experiment:
                experiment_kwargs["compilation_latency"] = compilation_time
                experiment_kwargs["compression_ratio"] = compression_ratio
                experiment_kwargs["eager_peak_mem"] = eager_peak_mem
                experiment_kwargs["dynamo_peak_mem"] = dynamo_peak_mem
                experiment_kwargs["dynamo_stats"] = dynamo_stats
                if self.args.profile_dynamo_cache_lookup:
                    experiment_kwargs["cache_lookup_latency"] = (
                        dynamo_cache_lookup_latency
                    )

            backend_timings = experiment(
                self.model_iter_fn,
                model,
                example_inputs,
                mark="expected",
                **experiment_kwargs,
            )
            timings = np.stack((baseline_timings, backend_timings), axis=1)
            result_summary = latency_experiment_summary(
                self.suite_name, self.args, model, timings, **experiment_kwargs
            )
            results.append(result_summary)
            return " ".join(map(str, results))

    def run_performance_test(
        self,
        name,
        model,
        example_inputs,
        optimize_ctx,
        experiment,
        tag=None,
        batch_size=None,
    ):
        workload = self.get_workload(example_inputs, is_performance=True)
        model_iter_fn, setup_fn = workload.iter_fn, workload.setup_fn
        measure_iters = workload.measure_iters
        stabilization_iters = workload.stabilization_iters
        tp_group = self.tp_group
        snapshot_name = str(self.args.only)
        if tp_group is not None:
            snapshot_name += f"_rank_{self.args.rank}"

        if self.args.xla:
            with self.pick_grad(name, self.args.training):
                return experiment(
                    model_iter_fn, *self.maybe_cast(model, example_inputs)
                )

        uses_export_warmup = (
            self.args.export_aot_inductor
            or self.args.export_nativert
            or self.args.aot_precompile
        )
        # Warm the same specialization that cache-only timing will reuse.
        warmup_kwargs = (
            {"collect_outputs": self.args.collect_outputs}
            if experiment.func is speedup_experiment and not uses_export_warmup
            else {}
        )

        def warmup(
            fn, model, example_inputs, mode, measure_iters=5, stabilization_iters=0
        ):
            gc.collect()
            peak_mem = 0
            start_stats = get_dynamo_stats()
            try:
                if current_device == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                    empty_gpu_cache(current_device)
                elif current_device == "hpu":
                    torch.hpu.reset_peak_memory_stats()
                if setup_fn is None:
                    t0 = time.perf_counter()
                    for _ in range(measure_iters):
                        fn(model, example_inputs, **warmup_kwargs)
                    latency = time.perf_counter() - t0
                else:
                    latency = timed(
                        model,
                        fn,
                        example_inputs,
                        times=measure_iters,
                        setup_fn=setup_fn,
                        **warmup_kwargs,
                        group=tp_group,
                    )
                for _ in range(stabilization_iters):
                    if setup_fn is not None:
                        setup_fn(model, example_inputs)
                    fn(model, example_inputs, **warmup_kwargs)
                if setup_fn is not None:
                    synchronize()
                if current_device == "cuda":
                    peak_mem = get_peak_memory()
                elif current_device == "hpu":
                    peak_mem = torch.hpu.max_memory_allocated() / 10**9
                elif current_device == "cpu":
                    total = psutil.virtual_memory().total
                    percentage = psutil.Process(os.getpid()).memory_percent()
                    peak_mem = percentage * total / 10**9
            except Exception:
                exit_on_tensor_parallel_error(self.args)
                log.exception("Backend %s failed in warmup()", mode)
                write_csv_when_exception(
                    self.args, current_name, "warmup_failed", current_device
                )
                output_signpost({}, self.args, self.suite_name, error="warmup_failed")
                return sys.exit(-1)
            dynamo_stats = get_dynamo_stats()
            dynamo_stats.subtract(start_stats)
            return latency, peak_mem, dynamo_stats

        # Cast the model to float16/float32 as necessary
        model, example_inputs = self.maybe_cast(model, example_inputs)

        # The self.autocast context is needed for the model we export with aot_compile,
        # similar to what we do in the check_accuracy function
        ctx = (
            self.autocast(**self.autocast_arg)
            if self.args.export_aot_inductor
            else contextlib.nullcontext()
        )

        with self.pick_grad(name, self.args.training), ctx:
            ok, total = Stats.reset_counters()
            experiment_kwargs = {}
            experiment_kwargs["batch_size"] = batch_size
            experiment_kwargs["suite"] = self.suite_name
            if tag is not None:
                experiment_kwargs["tag"] = tag
            results = []
            with maybe_snapshot_memory(
                self.args.snapshot_memory, f"eager_{snapshot_name}"
            ):
                with torch.compiler.set_stance("force_eager"):
                    eager_model = self.deepcopy_and_maybe_parallelize(model)
                    if not hasattr(eager_model, name):
                        eager_model.name = name
                    self.init_optimizer(name, current_device, eager_model.parameters())
                    try:
                        eager_latency, eager_peak_mem, _ = warmup(
                            model_iter_fn,
                            eager_model,
                            example_inputs,
                            "eager",
                            measure_iters=measure_iters,
                        )
                        if self.args.use_warm_peak_memory:
                            _, eager_peak_mem, _ = warmup(
                                model_iter_fn,
                                eager_model,
                                example_inputs,
                                "eager",
                                measure_iters=1,
                            )
                    finally:
                        self.optimizer = None
                        del eager_model
                        if current_device in ("cuda", "xpu", "mps"):
                            empty_gpu_cache(current_device)

            # Use a fresh model for the compiled pass. In particular, generate()
            # can mutate model and cache state during the eager warmup.
            model = self.deepcopy_and_maybe_parallelize(model)
            if not hasattr(model, name):
                model.name = name
            self.init_optimizer(name, current_device, model.parameters())

            if uses_export_warmup:
                optimized_model_iter_fn = optimize_ctx
            else:
                if workload.compile_forward:
                    # Keep generation and cache setup outside the compiled forward.
                    model.forward = optimize_ctx(model.forward)
                    optimized_model_iter_fn = model_iter_fn
                else:
                    optimized_model_iter_fn = optimize_ctx(model_iter_fn)

            with maybe_snapshot_memory(
                self.args.snapshot_memory, f"compiled_{snapshot_name}"
            ):
                dynamo_latency, dynamo_peak_mem, dynamo_stats = warmup(
                    optimized_model_iter_fn,
                    model,
                    example_inputs,
                    "dynamo",
                    measure_iters=measure_iters,
                    stabilization_iters=stabilization_iters,
                )
                if self.args.use_warm_peak_memory:
                    _, dynamo_peak_mem, _ = warmup(
                        optimized_model_iter_fn,
                        model,
                        example_inputs,
                        "dynamo",
                        measure_iters=1,
                    )
                # If we use warm peak memory, the AOT model loading transient memory
                # won't be present on the warm measurement.  We only have to account for
                # it when using cold memory.
                elif self.args.export_aot_inductor:
                    dynamo_peak_mem -= AOTInductorModelCache.get_excess_memory(model)

            if self.args.profile_dynamo_cache_lookup:
                with torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CPU]
                ) as prof:
                    warmup(optimized_model_iter_fn, model, example_inputs, "dynamo")

                events = list(
                    filter(
                        lambda event: "TorchDynamo Cache Lookup" in event.key,
                        prof.key_averages(),
                    )
                )
                dynamo_cache_lookup_latency = events[0].self_cpu_time_total

            if tp_group is not None:
                eager_peak_mems = gather_across_ranks(eager_peak_mem, tp_group)
                dynamo_peak_mems = gather_across_ranks(dynamo_peak_mem, tp_group)
                eager_peak_mem = max(eager_peak_mems)
                dynamo_peak_mem = max(dynamo_peak_mems)

            compilation_time = dynamo_latency - eager_latency
            compression_ratio = (
                eager_peak_mem / dynamo_peak_mem if dynamo_peak_mem else 0.0
            )
            if self.args.print_memory:
                print(
                    f"memory: eager: {eager_peak_mem:.2f} GB, "
                    f"dynamo: {dynamo_peak_mem:.2f} GB, "
                    f"ratio: {compression_ratio:.2f}"
                )

            if self.args.print_compilation_time:
                print(f"Compilation time: {compilation_time:.2f}")

            if experiment.func is speedup_experiment:
                experiment_kwargs["compilation_latency"] = compilation_time
                experiment_kwargs["compression_ratio"] = compression_ratio
                experiment_kwargs["eager_peak_mem"] = eager_peak_mem
                experiment_kwargs["dynamo_peak_mem"] = dynamo_peak_mem
                experiment_kwargs["dynamo_stats"] = dynamo_stats
                if tp_group is not None:
                    experiment_kwargs["eager_peak_mem_per_rank"] = eager_peak_mems
                    experiment_kwargs["dynamo_peak_mem_per_rank"] = dynamo_peak_mems
                if self.args.profile_dynamo_cache_lookup:
                    experiment_kwargs["cache_lookup_latency"] = (
                        dynamo_cache_lookup_latency
                    )

            if experiment.func is coverage_experiment:
                ok, total = Stats.reset_counters()
                results = []
                # run with torch._dynamo few times to populate the cache
                for _ in range(3):
                    optimized_model_iter_fn(model, example_inputs)
                _, frames_second_pass = Stats.reset_counters()  # should be 0
                if frames_second_pass > 0:
                    optimized_model_iter_fn(model, example_inputs)
                    _, frames_third_pass = Stats.reset_counters()  # should be 0
                else:
                    frames_third_pass = 0

                results.append(
                    f"{ok:3}/{total:3} +{frames_third_pass} frames {compilation_time:3.0f}s"
                )

            experiment_kwargs["compile_forward"] = workload.compile_forward
            experiment_kwargs["report_eager_latency"] = workload.report_eager_latency
            if setup_fn is not None:
                experiment_kwargs["setup_fn"] = setup_fn
            request_tokens = workload.request_tokens
            if request_tokens is not None:
                experiment_kwargs["request_tokens"] = request_tokens
            if tp_group is not None:
                experiment_kwargs["tp_group"] = tp_group

            results.append(
                experiment(model_iter_fn, model, example_inputs, **experiment_kwargs)
            )
            return " ".join(map(str, results))

    def minify_model(
        self,
        name,
        model,
        example_inputs,
        optimize_ctx,
        experiment,
        tag,
    ):
        log.info("Minifying %s...", name)
        os.environ["TORCH_COMPILE_DEBUG"] = "1"
        os.environ["TORCHDYNAMO_REPRO_AFTER"] = "dynamo"
        os.environ["TORCHDYNAMO_REPRO_LEVEL"] = "4"

        self.check_accuracy(name, model, example_inputs, optimize_ctx, experiment, tag)

        if self.args.output_directory:
            repro_dir = self.args.output_directory
        else:
            repro_dir = torch._dynamo.config.base_dir

        try:
            shutil.move("repro.py", f"{repro_dir}/{artifact_safe_name(name)}_repro.py")
        except OSError:
            log.error("Could not find repro script for model %s", name)
        else:
            log.info(
                "Repro script for model %s with minified graph saved to %s",
                name,
                repro_dir,
            )

    def maybe_preserve_compile_debug(self, name, status):
        if (
            name in CI_PRESERVE_COMPILE_DEBUG
            and status in CI_PRESERVE_COMPILE_DEBUG[name]
        ):
            src_dir = torch._dynamo.utils.get_debug_dir()
            if os.path.isdir(src_dir):
                dbg_dir = os.path.join(
                    os.getcwd(), "test", "debug", "torch_compile_debug"
                )
                dst_dir = os.path.join(dbg_dir, os.path.basename(src_dir))
                try:
                    os.makedirs(dbg_dir, exist_ok=True)
                    os.rename(src_dir, dst_dir)
                    log.warning("Moved %s to %s", src_dir, dst_dir)
                except OSError:
                    log.exception("Failed to preserve %s", src_dir)

    def run_one_model(
        self,
        name,
        model,
        example_inputs,
        optimize_ctx,
        experiment,
        explain=False,
        tag=None,
        batch_size=None,
    ):
        mode = "train" if self.args.training else "eval"
        msg = f"{current_device:4} {mode:5} {current_name:34} "
        if tag:
            msg += f" {tag:26}"
        print(msg, flush=True)

        start_stats = get_dynamo_stats()

        if self.args.accuracy:
            if self.args.batch_invariant:
                status = self.check_batch_invariance(
                    name, model, example_inputs, optimize_ctx, experiment, tag
                )
            else:
                status = self.check_accuracy(
                    name, model, example_inputs, optimize_ctx, experiment, tag
                )
            print(status)
            if status == "fail_accuracy" and self.args.minify:
                self.minify_model(
                    name, model, example_inputs, optimize_ctx, experiment, tag
                )
        elif self.args.tolerance:
            status = self.check_tolerance(name, model, example_inputs, optimize_ctx)
            print(status)
        elif self.args.performance:
            if self.args.backend in ["torchao", "optimus"]:
                status = self.run_performance_test_non_alternate(
                    name, model, example_inputs, optimize_ctx, experiment, tag
                )
            else:
                status = self.run_performance_test(
                    name,
                    model,
                    example_inputs,
                    optimize_ctx,
                    experiment,
                    tag,
                    batch_size=batch_size,
                )
            print(status)
        empty_gpu_cache(current_device)

        self.maybe_preserve_compile_debug(name, status)

        if self.args.timing:
            from torch._dynamo.utils import op_count, print_time_report
            from torch.utils._stats import simple_call_counter

            print_time_report()
            stats = "STATS: "
            stats = stats + " | ".join(
                itertools.chain(
                    [f"call_* op count: {op_count}"],
                    (f"{key}:{value}" for key, value in simple_call_counter.items()),
                )
            )
            print(stats)
        stats = get_dynamo_stats()
        stats.subtract(start_stats)

        if explain:
            print(
                f"Dynamo produced {stats['unique_graphs']} graphs "
                f"covering {stats['calls_captured']} ops with "
                f"{stats['graph_breaks']} graph breaks ({stats['unique_graph_breaks']} unique)"
            )

        if explain or self.args.log_graph_breaks or self.args.print_graph_breaks:
            filename = f"{output_filename.rstrip('.csv')}_graph_breaks.csv"

            def add_double_quotes(x):
                # Delimiter because reason could have comma
                return f'"{x}"'

            for graph_break in graph_break_reasons:
                reason = add_double_quotes(graph_break.reason)
                user_stack = add_double_quotes(
                    ", ".join([str(x) for x in graph_break.user_stack])
                )

                # NB: Don't upload them to the benchmark database as they are debugging
                # information. There are also around a million records a day which is
                # wasteful to store
                write_outputs(
                    filename,
                    ["model", "reason", "user_stack"],
                    [current_name, reason, user_stack],
                    False,
                )

        if self.args.stats:
            Stats.print_summary()


def help(fn):
    return fn.__doc__


diff_branch_default = "DIFF-BRANCH-DEFAULT"


def should_diff_branch(args):
    return args.diff_branch != diff_branch_default


def parse_args(args=None):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--filter", "-k", action="append", help="filter benchmarks with regexp"
    )
    parser.add_argument(
        "--exclude", "-x", action="append", help="filter benchmarks with regexp"
    )
    parser.add_argument(
        "--exclude-exact", action="append", help="filter benchmarks with exact match"
    )
    parser.add_argument(
        "--total-partitions",
        type=int,
        default=1,
        choices=range(1, 16),
        help="Total number of partitions we want to divide the benchmark suite into",
    )
    parser.add_argument(
        "--partition-id",
        type=int,
        default=0,
        help="ID of the benchmark suite partition to be run. Used to divide CI tasks",
    )
    parser.add_argument(
        "--devices", "--device", "-d", action="append", help="cpu, cuda or hpu"
    )
    parser.add_argument("--device-index", help="CUDA device index")
    parser.add_argument(
        "--repeat", "-n", type=int, default=30, help="number of timing runs"
    )
    iterations_per_run_help = """
        Run this may iterations for each time measurement. This is mainly used for
        XLA training. We want to run multiple iterations per measurement so the
        tracing and computation for different iterations can overlap with each
        other. This makes sure we have an accurate xla baseline.
    """
    parser.add_argument(
        "--iterations-per-run", type=int, default=1, help=iterations_per_run_help
    )
    parser.add_argument(
        "--randomize-input",
        action="store_true",
        help="Whether to randomize the input values. Dimensions will be kept the same.",
    )
    parser.add_argument(
        "--threads",
        "-t",
        type=int,
        help="number of threads to use for eager and inductor",
    )
    parser.add_argument(
        "--nopython", action="store_true", help="Turn graph breaks into errors"
    )
    parser.add_argument(
        "--no-skip",
        action="store_true",
        help="run models that are in the global SKIP list",
    )
    parser.add_argument(
        "--prims-nvfuser", action="store_true", help="user prims + nvfuser backend"
    )
    parser.add_argument(
        "--dump-raw-metrics",
        action="store_true",
        help="dump raw timing metrics from speedup experiment",
    )
    parser.add_argument(
        "--log-operator-inputs",
        action="store_true",
        default=False,
    )
    parser.add_argument(
        "--channels-last",
        action="store_true",
        default=False,
        help="use channels last format",
    )
    parser.add_argument(
        "--batch-size", "--batch_size", type=int, help="batch size for benchmarking"
    )
    parser.add_argument(
        "--hf-inference-mode",
        choices=HF_INFERENCE_MODES,
        default="generate",
        help="Inference workload for registered Hugging Face generation models.",
    )
    parser.add_argument(
        "--prompt-length",
        type=int,
        help="Uniform prompt length for Hugging Face prefill and decode benchmarks (default: 1000).",
    )
    parser.add_argument(
        "--decode-length",
        type=int,
        help="Timed decode steps per request for Hugging Face decode benchmarks (default: 128).",
    )
    parser.add_argument(
        "--tp-size",
        type=int,
        default=1,
        help="Hugging Face prefill and decode tensor-parallel degree. Automatically "
        "launches one worker per GPU on one node, or CPU/Gloo workers with -dcpu "
        "on a CPU-only build. Direct torchrun launches require --only.",
    )
    parser.add_argument(
        "--iterations", type=int, default=2, help="how many iterations to run"
    )
    parser.add_argument(
        "--batch-size-file", type=str, help="String to load batch size from"
    )
    parser.add_argument("--cosine", action="store_true", help="use cosine similarity")
    parser.add_argument(
        "--freezing", action="store_true", help="turn on freezing", default=False
    )
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Enable deterministic mode (torch.use_deterministic_algorithms, cudnn.deterministic, etc.)",
    )
    parser.add_argument(
        "--batch-invariant",
        action="store_true",
        help="Check batch invariance: compare compiled forward outputs at full vs half batch "
        "size and verify they match bitwise. Only valid with --accuracy.",
    )
    parser.add_argument(
        "--inductor-config",
        "-c",
        action="append",
        help="key=value in torch._inductor.config",
    )
    parser.add_argument(
        "--ci", action="store_true", help="Flag to tell that its a CI run"
    )
    parser.add_argument(
        "--dashboard", action="store_true", help="Flag to tell that its a Dashboard run"
    )
    parser.add_argument(
        "--skip-fp64-check", action="store_true", help="skip accuracy check using fp64"
    )
    parser.add_argument(
        "--fast", "-f", action="store_true", help="skip slow benchmarks"
    )
    parser.add_argument(
        "--only",
        help="""Run just one model from torchbench. Or
        specify the path and class name of the model in format like:
        --only=path:<MODEL_FILE_PATH>,class:<CLASS_NAME>

        Due to the fact that dynamo changes current working directory,
        the path should be an absolute path.

        The class should have a method get_example_inputs to return the inputs
        for the model. An example looks like
        ```
        class LinearModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(10, 10)

            def forward(self, x):
                return self.linear(x)

            def get_example_inputs(self):
                return (torch.randn(2, 10),)
        ```
    """,
    )
    parser.add_argument(
        "--multiprocess",
        action="store_true",
        help="Create n processes based on the number of devices (distributed use case).",
    )
    parser.add_argument(
        "--ddp",
        action="store_true",
        help="Wraps model in DDP before running it, and uses dynamo DDPOptmizer (graph breaks) by default.",
    )
    parser.add_argument(
        "--fsdp",
        action="store_true",
        help="""Wraps model in FSDP before running it.
        Doesn't recursively wrap, mainly useful for checking dynamo UnspecNNModule compatibility
    """,
    )
    parser.add_argument(
        "--optimize-ddp-mode",
        type=str,
        default="ddp_optimizer",
        help="Specify the DDP optimization mode -- the value of torch._dynamo.config.optimize_ddp.",
    )
    parser.add_argument(
        "--distributed-master-port",
        default="6789",
        help="Port to bind for torch.distributed.  Use the default unless it's conflicting with another user",
    )
    parser.add_argument(
        "--dynamic-shapes",
        action="store_true",
        help="Runs a dynamic shapes version of the benchmark, if available.",
    )
    parser.add_argument(
        "--propagate-real-tensors",
        action="store_true",
        help="Capture as much data dependent as you can by unsoundly propagating real tensors",
    )
    parser.add_argument(
        "--dynamic-batch-only",
        action="store_true",
        help="Only assume batch dimension is dynamic.  Implies --dynamic-shapes",
    )
    parser.add_argument(
        "--unbacked-batch-only",
        action="store_true",
        help="Mark batch dimension as unbacked using mark_unbacked. Implies --dynamic-shapes",
    )
    parser.add_argument(
        "--compare-backed-unbacked",
        action="store_true",
        help="Run both dynamic-batch-only (backed) and unbacked-batch-only, then compare results side by side",
    )
    parser.add_argument(
        "--_print-latency-ms",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--specialize-int", action="store_true", help="Run with specialize_int=True."
    )
    parser.add_argument(
        "--use-eval-mode",
        action="store_true",
        help="sets model.eval() to reduce randomness",
    )
    parser.add_argument(
        "--skip-accuracy-check",
        action="store_true",
        help="keeps running even when accuracy fails",
    )
    parser.add_argument(
        "--generate-aot-autograd-stats",
        action="store_true",
        help="Generates AOT Autograd stats like how many graphs are sent to AOT",
    )
    parser.add_argument(
        "--inductor-settings",
        action="store_true",
        help="Use same settings as --inductor for baseline comparisons",
    )
    parser.add_argument(
        "--suppress-errors",
        action="store_true",
        help="Suppress errors instead of raising them",
    )
    parser.add_argument(
        "--output",
        help="Overrides the output filename",
    )
    parser.add_argument(
        "--output-directory",
        help="Overrides the directory to place output files.",
    )
    parser.add_argument(
        "--disable-output",
        action="store_true",
        help="Disable writing of output files, e.g., for warm-up runs",
    )
    parser.add_argument(
        "--baseline",
        help="Compare with a prior --output",
    )
    parser.add_argument(
        "--part",
        default=None,
        help="Specify the part of the model to run.",
    )
    parser.add_argument(
        "--export-profiler-trace",
        action="store_true",
        help="exports trace of kineto profiler",
    )
    parser.add_argument(
        "--profiler-trace-name",
        "--profiler_trace_name",
        help="Overwrites exported trace name",
    )
    parser.add_argument(
        "--profile-details", action="store_true", help="More detailed profiler trace."
    )
    parser.add_argument(
        "--export-perfdoctor",
        action="store_true",
        help="Export Chrome trace to perf doctor. (internal only)",
    )
    parser.add_argument(
        "--diff-branch",
        default=diff_branch_default,
        help="delta current branch against given branch.",
    )
    parser.add_argument(
        "--tag", default=None, help="Specify a tag to be included in csv files."
    )
    parser.add_argument(
        "--explain",
        action="store_true",
        help="print some graph/op statistics during the run, similar to .explain()",
    )
    parser.add_argument(
        "--stats",
        action="store_true",
        help="print graph counter stats",
    )
    parser.add_argument(
        "--use-warm-peak-memory",
        "--use_warm_peak_memory",
        action="store_true",
        help="Measure peak memory using a warm run to reduce autotuning noise",
    )
    parser.add_argument(
        "--print-memory",
        action="store_true",
        help="print extra memory statistics",
    )
    parser.add_argument(
        "--print-compilation-time",
        action="store_true",
        help="print compilation latency",
    )
    parser.add_argument(
        "--print-dataframe-summary",
        action="store_true",
        help="print dataframe result used for calculating accuracy",
    )
    parser.add_argument(
        "--disable-cudagraphs",
        action="store_true",
        help="Disables cudagraphs for Inductor",
    )
    parser.add_argument(
        "--disable-split-reductions",
        action="store_true",
        help="Disables split reductions for Inductor",
    )
    parser.add_argument(
        "--disable-persistent-reductions",
        action="store_true",
        help="Disables split reductions for Inductor",
    )
    parser.add_argument(
        "--disable-divisible-by-16",
        action="store_true",
        help="Disables divisible by 16 hint to Triton for Inductor",
    )
    parser.add_argument(
        "--inductor-compile-mode",
        default=None,
        help="torch.compile mode argument for inductor runs.",
    )
    parser.add_argument(
        "--print-graph-breaks",
        action="store_true",
        help="Show a warning whenever graph break",
    )
    parser.add_argument(
        "--log-graph-breaks",
        action="store_true",
        help="log graph breaks in a file",
    )
    parser.add_argument(
        "--trace-on-xla",
        action="store_true",
        help="Whether to trace the model on XLA or on eager device",
    )
    parser.add_argument(
        "--xla-tolerance",
        type=float,
        default=1e-2,
        help="XLA needs a loose tolerance to pass the correctness check",
    )
    parser.add_argument(
        "--collect-outputs",
        action="store_true",
        help="""Whether to collect outputs for training. Set this to true if we
        want to verify the numerical correctness of graidents. But that may
        cause time measurement not accurate""",
    )
    parser.add_argument(
        "--enable-activation-checkpointing",
        action="store_true",
        help="Enables activation checkpointing for HF models",
    )
    parser.add_argument("--timing", action="store_true", help="Emits phase timing")

    parser.add_argument(
        "--progress",
        action="store_true",
        help="Print n/k models message between each model run.",
    )

    parser.add_argument(
        "--timeout",
        type=int,
        default=2000,
        help="timeout (second) for benchmarking.",
    )

    parser.add_argument(
        "--per_process_memory_fraction",
        type=float,
        default=1,
        help="Set per-process GPU memory fraction (limit) for reducing usable size and reproducing OOMs",
    )

    parser.add_argument(
        "--no-translation-validation",
        action="store_true",
        help="Disable translation validation for accuracy builds.",
    )

    parser.add_argument(
        "--minify",
        action="store_true",
        help="Enable minification when failure is below tolerance. Save repro script for each model.",
    )

    parser.add_argument(
        "--compiled-autograd",
        action="store_true",
        help="Enables compiled autograd on compiled benchmark",
    )

    parser.add_argument(
        "--profile_dynamo_cache_lookup",
        "--profile-dynamo-cache-lookup",
        action="store_true",
        help="profiles TorchDynamo cache lookup",
    )

    parser.add_argument(
        "--snapshot-memory",
        "--snapshot_memory",
        action="store_true",
        help="Enables Memory Snapshot tool for memory deep dives: https://pytorch.org/blog/understanding-gpu-memory-1/",
    )

    parser.add_argument(
        "--retain-output",
        action="store_true",
        help="Enables appending to the already existing output file if it exists \
            instead of deleting it and creating a new one.",
    )

    parser.add_argument(
        "--caching-precompile",
        action="store_true",
        help="Enables caching precompile, serializing artifacts to DynamoCache between runs",
    )

    parser.add_argument(
        "--save-model-outputs-to",
        default="",
        help="Specify the path to save model output to so we can load later for comparison",
    )
    parser.add_argument(
        "--compare-model-outputs-with",
        default="",
        help="Specify the path for the saved model outputs to compare against",
    )

    group_latency = parser.add_mutually_exclusive_group()
    group_latency.add_argument(
        "--cold-start-latency",
        "--cold_start_latency",
        action="store_true",
        help="Use a fresh triton cachedir when running each model, to force cold-start compile.",
    )
    group_latency.add_argument(
        "--warm-start-latency",
        "--warm_start_latency",
        action="store_true",
        help="Run model(s) twice and preserve caches in between to enable a 'warm start' on the 2nd run",
    )

    group_fuser = parser.add_mutually_exclusive_group()
    # --nvfuser is now the default, keep the option to not break scripts
    group_fuser.add_argument("--nvfuser", action="store_true", help=argparse.SUPPRESS)
    group_fuser.add_argument("--nnc", action="store_true", help="enable NNC for GPUs")

    group_prec = parser.add_mutually_exclusive_group()
    group_prec.add_argument("--float16", action="store_true", help="cast model to fp16")
    group_prec.add_argument(
        "--bfloat16", action="store_true", help="cast model to bf16"
    )
    group_prec.add_argument("--float32", action="store_true", help="cast model to fp32")
    group_prec.add_argument(
        "--amp", action="store_true", help="use automatic mixed precision"
    )
    parser.add_argument(
        "--amp-dtype",
        choices=("bfloat16", "float16"),
        help="the data type used with automatic mixed precision",
    )
    group_printout = parser.add_mutually_exclusive_group()
    group_printout.add_argument(
        "--verbose", "-v", action="store_true", help="enable verbose debug printouts"
    )
    group_printout.add_argument(
        "--quiet", "-q", action="store_true", help="suppress debug printouts"
    )

    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--coverage", action="store_true", help="(default) " + help(coverage_experiment)
    )
    group.add_argument(
        "--overhead", action="store_true", help=help(overhead_experiment)
    )
    group.add_argument(
        "--speedup-fx2trt", action="store_true", help=help(speedup_experiment_fx2trt)
    )
    group.add_argument(
        "--speedup-fx2trt-fp16",
        action="store_true",
        help=help(speedup_experiment_fx2trt),
    )
    group.add_argument(
        "--print-fx",
        action="store_true",
        help="Print fx traces captured from model",
    )
    group.add_argument(
        "--print-aten-ops",
        action="store_true",
        help="Print traces of aten ops captured by AOT autograd",
    )
    group.add_argument(
        "--inductor",
        action="store_true",
        help="Measure speedup with TorchInductor",
    )
    group.add_argument(
        "--optimus",
        choices=["vertical_opt", "horizontal_opt", "all"],
        default=None,
        help="Measure speedup of Optimus with TorchInductor baseline",
    )
    group.add_argument(
        "--quantization",
        choices=[
            "int8dynamic",
            "int8weightonly",
            "int4weightonly",
            "noquant",
        ],
        default=None,
        help="Measure speedup of torchao quantization with TorchInductor baseline",
    )
    group.add_argument(
        "--export",
        action="store_true",
        help="Measure pass rate with export",
    )
    group.add_argument(
        "--export-aot-inductor",
        action="store_true",
        help="Measure pass rate with Export+AOTInductor",
    )
    group.add_argument(
        "--aot-precompile",
        action="store_true",
        help="Measure pass rate with AOT Precompile",
    )
    group.add_argument(
        "--export-nativert",
        action="store_true",
        help="Measure pass rate with Export+NativeRT",
    )
    group.add_argument(
        "--xla", action="store_true", help="Compare TorchXLA to eager PyTorch"
    )
    group.add_argument(
        "--backend",
        choices=torch._dynamo.list_backends(exclude_tags=None),
        help="measure speedup with a given backend",
    )
    group.add_argument("--nothing", action="store_true", help=help(null_experiment))
    group.add_argument(
        "--log-conv-args",
        action="store_true",
        help="Dump convolution input/weight/bias's shape/stride/dtype and other options to json",
    )
    group.add_argument(
        "--recompile-profiler",
        "--recompile_profiler",
        action="store_true",
        help="Run the dynamo recompilation profiler on each model.",
    )
    group.add_argument(
        "--find-batch-sizes",
        action="store_true",
        help="finds the largest batch size that could fit on GPUs",
    )

    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument(
        "--accuracy",
        action="store_true",
        help="Checks accuracy with small batch size and eval mode",
    )
    mode_group.add_argument(
        "--performance", action="store_true", help="Measures performance speedup"
    )
    mode_group.add_argument(
        "--tolerance",
        action="store_true",
        help="extracts the tolerance for each model with small batch size and eval mode",
    )
    run_mode_group = parser.add_mutually_exclusive_group(required=True)
    run_mode_group.add_argument(
        "--training",
        action="store_true",
        help="Performs training",
    )
    run_mode_group.add_argument(
        "--inference", action="store_true", help="Performs inference"
    )
    parsed = parser.parse_args(args)
    if parsed.inductor:
        parsed.backend = "inductor"
    elif parsed.optimus:
        parsed.backend = "optimus"
    elif parsed.quantization:
        parsed.backend = "torchao"
    if parsed.batch_invariant and not parsed.accuracy:
        parser.error("--batch-invariant requires --accuracy")
    if parsed.dashboard and parsed.performance:
        # Dashboard memory should measure the warmed model, not compile/autotune
        # transients.
        parsed.use_warm_peak_memory = True
    return parsed


def process_caching_precompile():
    """
    After every process_entry, save precompile artifacts to DynamoCache
    """
    if not torch._dynamo.config.caching_precompile:
        raise AssertionError(
            "Caching precompile should be enabled with --caching-precompile"
        )
    from torch._dynamo.precompile_context import PrecompileContext

    debug_info = PrecompileContext.save_to_dynamo_cache()
    print(
        f"Saved {len(debug_info['dynamo'])} precompile artifacts with {len(debug_info['backends'])} backends"
    )


def process_entry(rank, runner, original_dir, args):
    args.rank = rank
    with maybe_init_distributed(
        args.init_distributed,
        rank=rank,
        world_size=args.world_size,
        port=args.distributed_master_port,
    ):
        result = run(runner, args, original_dir)
        if args.caching_precompile:
            process_caching_precompile()
        return result


def tensor_parallel_backend(args):
    """Returns the process-group backend for a TP run, rejecting unusable devices."""
    devices = args.devices or (["cuda"] if torch.cuda.is_available() else ["cpu"])
    if devices == ["cuda"]:
        if torch.cuda.device_count() < args.tp_size:
            raise ValueError(
                f"--tp-size={args.tp_size} needs {args.tp_size} CUDA devices, "
                f"found {torch.cuda.device_count()}"
            )
        return "nccl"
    if devices == ["cpu"]:
        if torch.accelerator.current_accelerator() is not None:
            raise ValueError(
                "CPU tensor parallelism requires a PyTorch build without accelerator "
                "support, since Hugging Face places TP shards on the accelerator"
            )
        return "gloo"
    raise ValueError(f"--tp-size supports only -dcuda or -dcpu, got {devices}")


def is_torchrun_worker():
    # A failing worker relies on torchrun to terminate its peers. Never start
    # independent drivers inside a different launcher's worker group.
    if not torch.distributed.is_available():
        raise ValueError("--tp-size requires a build with distributed support")
    keys = ("RANK", "LOCAL_RANK", "WORLD_SIZE")
    if torch.distributed.is_torchelastic_launched():
        if not all(key in os.environ for key in keys):
            raise ValueError("incomplete torchrun rank environment")
        return True
    if any(key in os.environ for key in keys):
        raise ValueError("--tp-size requires torchrun when rank variables are set")
    return False


def tensor_parallel_entry(runner, original_dir, args):
    """Runs one torchrun worker of a single-node tensor-parallel group."""
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    if world_size != args.tp_size:
        raise ValueError(
            f"--tp-size={args.tp_size} must equal WORLD_SIZE={world_size}; "
            "only one tensor-parallel group is supported"
        )
    if int(os.environ.get("LOCAL_WORLD_SIZE", world_size)) != world_size:
        raise ValueError("--tp-size supports a single node only")
    if not args.only:
        raise ValueError(
            "torchrun workers require --only; omit torchrun to launch one worker "
            "group per selected model"
        )
    backend = tensor_parallel_backend(args)
    device_id = None
    if backend == "nccl":
        torch.cuda.set_device(local_rank)
        device_id = torch.device("cuda", local_rank)

    args.rank = rank
    args.world_size = world_size
    # Rendezvous comes from torchrun's MASTER_ADDR and MASTER_PORT.
    try:
        torch.distributed.init_process_group(backend, device_id=device_id)
        result = run(runner, args, original_dir)
    except BaseException:
        exit_on_tensor_parallel_error(args)
        raise
    torch.distributed.destroy_process_group()
    return result


def parse_inductor_config(options):
    """Parses --inductor-config KEY=VALUE options into typed config values."""
    values = {}
    for option in options or ():
        key, value = option.split("=")
        typ = type(inductor_config.__getattr__(key))
        if issubclass(typ, bool):
            if value not in ("0", "1", "True", "False"):
                raise AssertionError(f"expected bool value for {key}, got {value}")
            value = value in ("1", "True")
        elif issubclass(typ, (str, int, float)):
            value = typ(value)
        else:
            raise NotImplementedError(typ)
        values[key] = value
    return values


def run_tp_worker_group(script_args, tp_size, timeout, env, *, shutdown_timeout=30):
    """Run one supervised torchrun group and reap it before propagating an interrupt."""
    proc = None
    pending = None
    stopping = False

    def interrupt(signum):
        if signum == signal.SIGINT:
            raise KeyboardInterrupt
        raise SystemExit(128 + signum)

    def on_signal(signum, frame):
        nonlocal pending
        if pending is not None:
            return
        # Defer interrupts during startup and while reaping a timed-out group.
        pending = signum
        if proc is not None and not stopping:
            interrupt(signum)

    cmd = [
        sys.executable,
        "-P",
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nnodes=1",
        "--max-restarts=0",
        "--signals-to-handle=SIGTERM,SIGINT,SIGHUP,SIGQUIT",
        f"--shutdown-timeout={shutdown_timeout}",
        f"--nproc-per-node={tp_size}",
        *script_args,
    ]
    # Do not inherit torchrun option defaults from a parent launcher.
    env = {key: value for key, value in env.items() if not key.startswith("PET_")}
    with contextlib.ExitStack() as handlers:
        if threading.current_thread() is threading.main_thread():
            for name in ("SIGTERM", "SIGINT", "SIGHUP", "SIGQUIT"):
                sig = getattr(signal, name, None)
                if sig is None or signal.getsignal(sig) == signal.SIG_IGN:
                    continue
                previous = signal.signal(sig, on_signal)
                handlers.callback(signal.signal, sig, previous)
        try:
            # Only the driver should receive foreground interrupts. A second
            # SIGINT could otherwise interrupt torchrun while it reaps workers.
            proc = subprocess.Popen(cmd, env=env, start_new_session=True)
            if pending is not None:
                interrupt(pending)
            returncode = proc.wait(timeout=timeout)
        except BaseException as exc:
            # Let torchrun stop workers in their own sessions before escalating.
            stopping = True
            if proc is not None:
                proc.terminate()
                try:
                    # torchrun allows one grace period for the group, then
                    # one per surviving rank after SIGKILL. Allow it to exit too.
                    proc.wait(timeout=(tp_size + 1) * shutdown_timeout + 5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            if pending is not None and isinstance(exc, subprocess.TimeoutExpired):
                interrupt(pending)
            raise
    if returncode:
        raise subprocess.CalledProcessError(returncode, cmd)


def tensor_parallel_output_files(filename, performance):
    if Path(filename).suffix != ".csv":
        raise ValueError(f"expected a .csv output file, got {filename}")
    paths = [Path(filename)]
    if performance:
        paths.append(Path(compilation_metrics_filename(filename)))
    return [p for path in paths for p in (path, path.with_suffix(".json"))]


def run_model_subprocess(name, script_args, args, env, suite):
    """Run one benchmark subprocess or worker group and report its failures."""
    is_tp = args.tp_size > 1
    check_output = is_tp and output_filename is not None and not disable_output

    previous = {}

    def restore_reports():
        for path, content in previous.items():
            if content is None:
                path.unlink(missing_ok=True)
            else:
                path.write_bytes(content)

    if check_output:
        # output_csv can rewrite earlier rows when the header changes.
        # Keep the small reports for completed models until this group exits.
        previous = {
            p: p.read_bytes() if p.exists() else None
            for p in tensor_parallel_output_files(output_filename, args.performance)
        }
        csv_path = Path(output_filename)
        previous_csv = (previous[csv_path] or b"").decode()
        previous_rows = sum(
            1 for _ in csv.DictReader(previous_csv.splitlines(keepends=True))
        )
    status = None
    timeout = args.timeout * (2 if should_diff_branch(args) else 1)
    try:
        if is_tp:
            run_tp_worker_group(script_args, args.tp_size, timeout, env)
        else:
            subprocess.check_call(
                [sys.executable, *script_args], timeout=timeout, env=env
            )
    except subprocess.TimeoutExpired:
        status = "timeout"
    except subprocess.CalledProcessError as exc:
        log.error("Benchmark for %s exited with code %s", name, exc.returncode)
        status = "worker_failed"
    except BaseException:
        restore_reports()
        raise

    # A non-TP worker reports its own execution failures. A TP worker may
    # have exited immediately to avoid hanging peers in a collective.
    needs_failure_row = not is_tp and status == "timeout"
    if check_output:
        rows = []
        if status is None and csv_path.exists():
            with csv_path.open() as f:
                rows = list(csv.DictReader(f))[previous_rows:]
        if not rows:
            status = status or "missing_result"
        elif len(rows) != 1 or rows[0].get("name") != name:
            status = status or "invalid_results"
        elif args.accuracy:
            # Reported statuses, including fail_accuracy, are results for
            # check_accuracy.py to judge against a baseline.
            if not rows[0].get("accuracy"):
                status = status or "invalid_results"
        elif args.performance:
            try:
                values = [float(rows[0][key]) for key in ("speedup", "abs_latency")]
                valid = all(np.isfinite(value) and value > 0 for value in values)
            except (KeyError, ValueError, TypeError):
                valid = False
            if not valid:
                status = status or "performance_failed"
        if status is not None:
            # A worker can report a pass and then crash. Never publish that
            # pass or let malformed output become a future accuracy baseline.
            restore_reports()
            needs_failure_row = True

    if needs_failure_row:
        write_csv_when_exception(args, name, status)
    if status is not None and (is_tp or needs_failure_row):
        output_signpost({"name": name}, args, suite, error=status)
        log.error("Benchmark failed for %s: %s", name, status)
    return status is None


def maybe_fresh_cache(args):
    cache_dir_assigned = "TORCHINDUCTOR_CACHE_DIR" in os.environ
    if not cache_dir_assigned and (
        args.cold_start_latency or args.warm_start_latency or args.ci
    ):
        return fresh_cache()
    else:
        return contextlib.nullcontext()


def main(runner, original_dir=None, args=None):
    if original_dir:
        os.chdir(original_dir)
    args = parse_args() if not args else parse_args(args)
    runner.validate_args(args)
    if args.baseline:
        args.baseline = os.path.abspath(args.baseline)

    if should_diff_branch(args):
        import git

        # We do this here so we error out earlier if there's an issue
        repo = git.Repo()
        if repo.is_dirty():
            raise RuntimeError(
                "--diff-branch called on dirty branch. Commit, stash, or reset."
            )
        main_branch = repo.active_branch.name
        if main_branch == args.diff_branch:
            raise RuntimeError(
                f"--diff-branch: current branch is same as {args.diff_branch} branch, what are you diffing?"
            )

    with maybe_fresh_cache(args):
        if args.caching_precompile:
            os.environ["TORCH_CACHING_PRECOMPILE"] = "1"
            torch._dynamo.config.caching_precompile = True

        args.init_distributed = args.only and args.multiprocess
        if args.tp_size > 1 and is_torchrun_worker():
            tensor_parallel_entry(runner, original_dir, args)
        elif args.init_distributed:
            # NB: Do NOT query device count before CUDA initialization; we're
            # going to overwrite CUDA_VISIBLE_DEVICES and this will result in
            # https://github.com/pytorch/pytorch/issues/107300
            device_count = torch.cuda.device_count()
            if device_count <= 1:
                log.warning(
                    "The use multiprocess flag is set but there are <= 1 devices available."
                )
            # multiprocess path
            args.world_size = device_count
            mp.spawn(
                process_entry, args=(runner, original_dir, args), nprocs=device_count
            )
        elif args.only and args.warm_start_latency:
            # Warm start mode. Enable FX graph caching and perform back-to-back runs in
            # separate processes (but ensure the inductor cache is preserved across runs).
            env = os.environ.copy()
            env["TORCHINDUCTOR_FX_GRAPH_CACHE"] = "1"
            cmd = [sys.executable] + sys.argv
            cmd.remove("--warm-start-latency")

            print(f"Performing cold-start run for {args.only}")
            warmup_cmd = cmd + ["--repeat=1", "--disable-output"]
            subprocess.check_call(warmup_cmd, timeout=args.timeout, env=env)

            print(f"Performing warm-start run for {args.only}")
            subprocess.check_call(cmd, timeout=args.timeout, env=env)
        else:
            # single process path just uses the main process
            args.world_size = 1
            if args.compare_backed_unbacked:
                _run_compare_backed_unbacked(runner, args)
            else:
                process_entry(0, runner, original_dir, args)


def _run_compare_backed_unbacked(runner, args):
    """Run backed and unbacked per-model, alternating, and compare speedup."""
    import re
    import subprocess

    def print_comparison(all_results):
        print(f"\n{'=' * 80}", flush=True)
        print("COMPARISON", flush=True)
        print(f"{'=' * 80}", flush=True)
        print(
            f"  {'model':<40s} {'backed_ms':>10s} {'unbacked_ms':>11s} {'diff':>8s}",
            flush=True,
        )
        print(f"  {'-' * 40} {'-' * 10} {'-' * 11} {'-' * 8}", flush=True)
        for name, modes in all_results.items():
            b_ms = modes.get("backed_ms")
            u_ms = modes.get("unbacked_ms")
            if b_ms is not None and u_ms is not None:
                ms_diff_pct = (u_ms - b_ms) / b_ms * 100
                print(
                    f"  {name:<40s} {b_ms:>10.3f} {u_ms:>11.3f} {ms_diff_pct:>+7.1f}%",
                    flush=True,
                )
            elif b_ms is not None:
                print(
                    f"  {name:<40s} {b_ms:>10.3f} {'N/A':>11s} {'N/A':>8s}", flush=True
                )
            elif u_ms is not None:
                print(
                    f"  {name:<40s} {'N/A':>10s} {u_ms:>11.3f} {'N/A':>8s}", flush=True
                )
            else:
                backed = (
                    "FAILED" if "backed" not in modes else f"{modes['backed']:.3f}x"
                )
                unbacked = (
                    "FAILED" if "unbacked" not in modes else f"{modes['unbacked']:.3f}x"
                )
                print(
                    f"  {name:<40s} {backed:>10s} {unbacked:>11s} {'N/A':>8s}",
                    flush=True,
                )
        print(f"{'=' * 80}", flush=True)

    # Build base command, stripping --compare-backed-unbacked, --only, --filter and their values
    # Handles both space-separated (--filter VALUE) and equals-separated (--filter=VALUE) forms
    filtered = []
    skip_next = False
    for a in sys.argv:
        if a == "--compare-backed-unbacked":
            continue
        if skip_next:
            skip_next = False
            continue
        if a == "--only" or a.startswith("--only="):
            if "=" not in a:
                skip_next = True
            continue
        if a == "--filter" or a.startswith("--filter="):
            if "=" not in a:
                skip_next = True
            continue
        filtered.append(a)
    base_cmd = [sys.executable, "-B"] + filtered

    # Get model list from runner
    runner.args = args
    args.filter = args.filter or [r"."]
    args.exclude = args.exclude or [r"^$"]
    args.exclude_exact = args.exclude_exact or []
    models = list(runner.iter_model_names(args))

    if args.only:
        models = [args.only]

    all_results = {}
    for model in models:
        print(f"\n--- {model} ---", flush=True)
        for mode, flag in [
            ("backed", "--dynamic-batch-only"),
            ("unbacked", "--unbacked-batch-only"),
        ]:
            cmd = base_cmd + ["--only", model, flag, "--_print-latency-ms"]
            print(f"  {mode}...", end=" ", flush=True)
            try:
                proc = subprocess.Popen(
                    cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
                )
                stdout, stderr = proc.communicate(timeout=600)
            except subprocess.TimeoutExpired:
                proc.kill()
                print("TIMEOUT", flush=True)
                continue
            except Exception as e:
                print(f"ERROR ({e})", flush=True)
                continue

            speedup_match = re.search(r"(\d+\.\d+)x", stdout)
            latency_match = re.search(r"([\d.]+) ms, ([\d.]+) ms,", stdout)
            if speedup_match:
                speedup = float(speedup_match.group(1))
                eager_ms = float(latency_match.group(1)) if latency_match else None
                compiled_ms = float(latency_match.group(2)) if latency_match else None
                extra = ""
                if eager_ms and compiled_ms:
                    extra = f" (eager={eager_ms:.3f} ms, compiled={compiled_ms:.3f} ms)"
                print(f"{speedup:.3f}x{extra}", flush=True)
                if model not in all_results:
                    all_results[model] = {}
                all_results[model][mode] = speedup
                if eager_ms is not None:
                    all_results[model][f"{mode}_eager_ms"] = eager_ms
                if compiled_ms is not None:
                    all_results[model][f"{mode}_ms"] = compiled_ms
            else:
                err_match = re.search(
                    r"(Error|Exception|Traceback).*", stdout + stderr, re.IGNORECASE
                )
                if err_match:
                    print("FAILED", flush=True)
                else:
                    print("SKIP", flush=True)

        # Print running diff for this model
        if (
            model in all_results
            and "backed_ms" in all_results[model]
            and "unbacked_ms" in all_results[model]
        ):
            b_ms = all_results[model]["backed_ms"]
            u_ms = all_results[model]["unbacked_ms"]
            ms_diff_pct = (u_ms - b_ms) / b_ms * 100
            print(
                f"  => diff: {ms_diff_pct:+.1f}% ({b_ms:.3f} ms vs {u_ms:.3f} ms)",
                flush=True,
            )
        elif (
            model in all_results
            and "backed" in all_results[model]
            and "unbacked" in all_results[model]
        ):
            b = all_results[model]["backed"]
            u = all_results[model]["unbacked"]
            diff_pct = (u - b) / b * 100
            print(f"  => diff: {diff_pct:+.1f}% (ratio-based, no ms data)", flush=True)

    print_comparison(all_results)


def write_csv_when_exception(args, name: str, status: str, device=None):
    print(status)
    placeholder_batch_size = 0
    devices = [device] if device is not None else args.devices
    tp_headers, tp_fields = tensor_parallel_identity(args)
    if args.tag is not None and (args.accuracy or args.performance):
        tp_headers.insert(0, "tag")
        tp_fields.insert(0, args.tag)
    if args.accuracy:
        headers = ["dev", "name", "batch_size", *tp_headers, "accuracy"]
        rows = [
            [device, name, placeholder_batch_size, *tp_fields, status]
            for device in devices
        ]
    elif args.performance:
        headers = ["dev", "name", "batch_size", *tp_headers, "speedup", "abs_latency"]
        rows = [
            [device, name, placeholder_batch_size, *tp_fields, 0.0, 0.0]
            for device in devices
        ]
    else:
        headers = []
        rows = [[device, name, placeholder_batch_size, 0.0] for device in devices]

    for row in rows:
        write_outputs(output_filename, headers, row)


def setup_determinism(args):
    if args.only is not None and args.only not in {
        "alexnet",
        "Background_Matting",
        "pytorch_CycleGAN_and_pix2pix",
        "pytorch_unet",
        "Super_SloMo",
        "vgg16",
        # https://github.com/pytorch/pytorch/issues/96724
        "Wav2Vec2ForCTC",
        "Wav2Vec2ForPreTraining",
        "sam",
        "sam_fast",
        "resnet50_quantized_qat",
        "mobilenet_v2_quantized_qat",
        "detectron2_maskrcnn",
        "detectron2_maskrcnn_r_101_c4",
        "detectron2_maskrcnn_r_101_fpn",
        "detectron2_maskrcnn_r_50_c4",
        "detectron2_maskrcnn_r_50_fpn",
        "detectron2_fasterrcnn_r_101_c4",
        "detectron2_fasterrcnn_r_101_dc5",
        "detectron2_fasterrcnn_r_101_fpn",
        "detectron2_fasterrcnn_r_50_c4",
        "detectron2_fasterrcnn_r_50_dc5",
        "detectron2_fasterrcnn_r_50_fpn",
    }:
        # some of the models do not support use_deterministic_algorithms
        torch.use_deterministic_algorithms(True)

    if args.devices == ["rocm"]:
        torch.use_deterministic_algorithms(True, warn_only=True)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.mkldnn.deterministic = True
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(False)
    patch_torch_manual_seed()


def setup_batch_invariant(args):
    if not torch.cuda.is_available():
        return
    setup_determinism(args)
    inductor_config.batch_invariant = True
    inductor_config.triton.cudagraphs = False
    torch.backends.cuda.preferred_blas_library("cublaslt")
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = (False, False)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = (False, False)


@torch._dynamo.config.patch(nested_graph_breaks=True)
def run(runner, args, original_dir=None):
    # Pass the parsed args object to benchmark runner object
    torch._dynamo.reset()
    runner.args = args

    args.filter = args.filter or [r"."]
    args.exclude = args.exclude or [r"^$"]
    args.exclude_exact = args.exclude_exact or []

    if args.dynamic_batch_only:
        args.dynamic_shapes = True
        torch._dynamo.config.assume_static_by_default = True
    if args.unbacked_batch_only:
        args.dynamic_shapes = True
        torch._dynamo.config.assume_static_by_default = True
    if args.dynamic_shapes:
        if not args.dynamic_batch_only and not args.unbacked_batch_only:
            torch._dynamo.config.assume_static_by_default = False
    if args.compiled_autograd:
        torch._dynamo.config.compiled_autograd = True
    if args.propagate_real_tensors:
        # TODO: Separate flag for data dependent
        torch._dynamo.config.capture_scalar_outputs = True
        torch._dynamo.config.capture_dynamic_output_shape_ops = True
        torch._functorch.config.fake_tensor_propagate_real_tensors = True
    if args.specialize_int:
        torch._dynamo.config.specialize_int = True
    if args.ci:
        if args.accuracy:
            # Run fewer iterations when checking accuracy
            args.repeat = min(args.repeat, 2)

            # Set translation validation on by default on CI accuracy runs.
            torch.fx.experimental._config.translation_validation = True

    if args.ddp:
        if not args.training:
            raise AssertionError("DDP benchmark requires --training mode")
        torch._dynamo.config.optimize_ddp = args.optimize_ddp_mode
        if args.only == "dlrm":
            log.error(
                "DLRM+DDP is unsupported as it requires sharding the embedding layer separately from DDP"
            )
            return sys.exit(-1)
    if args.deterministic and not args.accuracy:
        setup_determinism(args)

    if args.accuracy:
        # Use small batch size. We use >1 batch size to ensure we test
        # batch_norm type of operators that work on batch dims.
        # TODO - Go through the failures for batch size = 2
        if args.batch_size is None:
            if args.batch_invariant:
                if runner.suite_name == "huggingface":
                    args.batch_size = 8
                elif runner.suite_name == "torchbench":
                    args.batch_size = 8
                else:
                    args.batch_size = 16
            elif runner.suite_name == "huggingface":
                args.batch_size = 1
            elif runner.suite_name == "torchbench":
                args.batch_size = 4
            else:
                # Larger batch size of TIMM models to have stable batch_norm
                if runner.suite_name != "timm_models":
                    raise AssertionError(
                        f"expected runner.suite_name to be 'timm_models', got {runner.suite_name}"
                    )
                args.batch_size = 8

        # Remove sources of randomness
        if runner.suite_name not in ("timm_models", "huggingface"):
            # TODO - Using train mode for timm_models and HF models. Move to train mode for Torchbench as well.
            args.use_eval_mode = True
        inductor_config.fallback_random = True

        setup_determinism(args)
        if args.batch_invariant:
            setup_batch_invariant(args)

        if args.only is not None and args.only in {
            "nvidia_deeprecommender",
        }:
            # These seem unhappy with numerics of larger cuBLASLt workspace
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False

        if (
            torch.version.hip is not None
            and args.training
            and args.only is not None
            and args.only
            in {
                "DistillGPT2",
            }
        ):
            # With the harness-wide fallback_random=True, inductor falls back
            # to ATen rng for the dropout decomposition. That fallback Philox
            # path indexes randoms by flat element offset, whereas eager ROCm
            # rng indexes by (thread_id, intra_thread_iter), so the two produce
            # different dropout masks for the same seed and trip DistillGPT2's
            # tight accuracy tolerance (observed on ROCm/gfx942). Setting
            # fallback_random=False re-enables inductor's replace_random passes,
            # which align the masks with eager on that backend. Leave CUDA on
            # the default fallback path; the Triton RNG path is not
            # eager-equivalent there and regresses A100 DistillGPT2 accuracy.
            inductor_config.fallback_random = False

        # Some models e.g. yolov3 assert batch size on n_gpus
        if (
            "CUDA_VISIBLE_DEVICES" not in os.environ
            and not args.multiprocess
            and args.tp_size == 1
        ):
            args.device_index = "0"

        # Stricter check to disable fallbacks
        args.suppress_errors = False

        if not args.disable_cudagraphs:
            runner.skip_models.update(
                {
                    # xfail: https://github.com/pytorch/pytorch/issues/145773
                    "llama",
                    "cm3leon_generate",
                    "modded_nanogpt",
                }
            )

    if args.device_index is not None:
        if args.multiprocess:
            print("Cannot specify both --device_index and --multiprocess")
            return sys.exit(-1)
        os.environ["CUDA_VISIBLE_DEVICES"] = args.device_index

    elif args.performance:
        # Ensure that we test on real scenarios
        args.use_eval_mode = False

    if args.partition_id > args.total_partitions or args.partition_id < 0:
        print("Invalid partition id")
        return sys.exit(-1)

    if not args.devices:
        accelerator = torch.accelerator.current_accelerator(check_available=True)
        if accelerator is not None and accelerator.type in {
            "cuda",
            torch._C._get_privateuse1_backend_name(),
        }:
            args.devices = [accelerator.type]
        else:
            log.warning("No supported accelerator is available, using CPU")
            args.devices = ["cpu"]

    if args.devices != ["cpu"]:
        global synchronize

        device_type = torch.device(args.devices[0]).type
        privateuse1_backend = torch._C._get_privateuse1_backend_name()

        if device_type == "cuda" and HAS_CUDA:
            synchronize = torch.cuda.synchronize
        elif device_type == "xpu" and HAS_XPU:
            synchronize = torch.xpu.synchronize
        elif device_type == privateuse1_backend:
            synchronize = torch.get_device_module(device_type).synchronize

    if args.nnc:
        torch._C._jit_override_can_fuse_on_cpu(True)
        torch._C._jit_override_can_fuse_on_gpu(True)
        torch._C._jit_set_texpr_fuser_enabled(True)
        torch._C._jit_set_nvfuser_enabled(False)

    if args.threads:
        torch.set_num_threads(args.threads)

    if args.verbose:
        torch._logging.set_logs(dynamo=logging.DEBUG)

    if args.print_graph_breaks:
        torch._logging.set_logs(graph_breaks=True)

    if args.quiet:
        torch._logging.set_logs(dynamo=logging.ERROR)

    torch._dynamo.config.suppress_errors = args.suppress_errors

    if args.training:
        runner.model_iter_fn = runner.forward_and_backward_pass
        runner.skip_models.update(runner.skip_not_suitable_for_training_models)
    else:
        runner.model_iter_fn = runner.forward_pass

    if args.fast:
        runner.skip_models.update(runner.slow_models)

    if args.devices == ["cpu"]:
        arch = platform.machine()
        runner.skip_models.update(runner.skip_models_for_cpu)
        if arch == "aarch64":
            runner.skip_models.update(runner.skip_models_for_cpu_aarch64)
    elif args.devices == ["cuda"]:
        runner.skip_models.update(runner.skip_models_for_cuda)
    elif args.devices == ["xpu"]:
        runner.skip_models.update(runner.skip_models_for_xpu)

    if not args.multiprocess:
        runner.skip_models.update(runner.skip_multiprocess_models)

    if args.freezing:
        if args.devices == ["cpu"]:
            runner.skip_models.update(runner.skip_models_for_freezing_cpu)
        elif args.devices == ["cuda"]:
            runner.skip_models.update(runner.skip_models_for_freezing_cuda)

    if args.no_skip:
        runner.skip_models.clear()

    experiment = null_experiment
    global \
        current_name, \
        current_device, \
        current_batch_size, \
        output_filename, \
        disable_output, \
        optimize_ctx
    optimize_ctx = contextlib.nullcontext()

    # Only rank 0 writes the TP group's reduced results.
    disable_output = args.disable_output or (
        args.tp_size > 1 and getattr(args, "rank", 0) != 0
    )

    if args.overhead:
        optimize_ctx = torch._dynamo.optimize(dummy_fx_compile, nopython=args.nopython)
        experiment = speedup_experiment
        output_filename = "overheads.csv"
    elif args.inductor:
        inductor_config.debug = args.verbose
        if args.threads:
            inductor_config.cpp.threads = args.threads

        optimize_ctx = functools.partial(
            torch.compile,
            backend="inductor",
            fullgraph=args.nopython,
            mode=args.inductor_compile_mode,
        )
        experiment = speedup_experiment
        output_filename = "inductor.csv"
        if args.tp_size > 1 and args.accuracy:
            output_filename = "accuracy_inductor.csv"
    elif args.export:
        optimize_ctx = export
        experiment = speedup_experiment
        output_filename = "export.csv"
    elif args.aot_precompile:
        optimize_ctx = aot_precompile
        experiment = speedup_experiment
        output_filename = "aot_precompile.csv"
    elif args.export_nativert:
        optimize_ctx = export_nativert
        experiment = speedup_experiment
        output_filename = "export_nativert.csv"
    elif args.xla:
        (dev,) = args.devices
        os.environ["PJRT_DEVICE"] = {"cuda": "GPU", "cpu": "CPU"}[dev]
        torch._dynamo.mark_dynamic = MagicMock()
        experiment = xla
        output_filename = "xla.csv"
    elif args.prims_nvfuser:
        optimize_ctx = torch._dynamo.optimize("prims_nvfuser", nopython=args.nopython)
        experiment = speedup_experiment
        backend_str = "prims_nvfuser"
        output_filename = f"accuracy_aot_{backend_str}.csv"
    elif args.print_fx:
        optimize_ctx = torch._dynamo.optimize(
            print_fx,
            nopython=args.nopython,
        )
    elif args.print_aten_ops:
        optimize_ctx = torch._dynamo.optimize(
            print_aten_ops,
            nopython=args.nopython,
        )
    elif args.nothing:
        optimize_ctx = nothing
        experiment = speedup_experiment
        output_filename = "nothing.csv"
    elif args.backend or args.export_aot_inductor:
        if args.export_aot_inductor:
            if args.training:
                raise AssertionError("AOTInductor only supports inference")
            optimize_ctx = functools.partial(
                export_aot_inductor, mode=args.inductor_compile_mode
            )

            # AOTInductor doesn't support control flow yet
            runner.skip_models.update(runner.skip_models_due_to_control_flow)
            runner.skip_models.update(runner.skip_models_due_to_export_not_supported)
        elif args.backend == "torchao":
            if "cuda" not in args.devices:
                raise AssertionError(
                    f"Quantization requires CUDA device, got devices={args.devices}"
                )
            if not args.bfloat16:
                raise AssertionError("Quantization requires dtype bfloat16")
            try:
                from torchao_backend import setup_baseline, torchao_optimize_ctx
            except ImportError:
                try:
                    from .torchao_backend import setup_baseline, torchao_optimize_ctx
                except ImportError:
                    from userbenchmark.dynamo.dynamobench.torchao_backend import (
                        setup_baseline,
                        torchao_optimize_ctx,
                    )

            setup_baseline()
            baseline_ctx = functools.partial(
                torch.compile,
                backend="inductor",
                fullgraph=args.nopython,
                mode=args.inductor_compile_mode,
            )
            model_iter_fn = baseline_ctx(runner.model_iter_fn)

            # needed to avoid CUDAGraph fast-path warning / inconsistent timing when prior
            # outputs still require backward (see torch._inductor.cudagraph_trees)
            def model_iter_fn_and_mark_step(*args, **kwargs):
                torch.compiler.cudagraph_mark_step_begin()
                model_iter_fn(*args, **kwargs)

            runner.model_iter_fn = model_iter_fn_and_mark_step
            optimize_ctx = torchao_optimize_ctx(args.quantization)
        elif args.backend == "optimus":
            from .optimus import get_baseline_ctx, get_optimus_optimize_ctx

            baseline_ctx = get_baseline_ctx(
                nopython=args.nopython, inductor_compile_mode=args.inductor_compile_mode
            )
            runner.model_iter_fn = baseline_ctx(runner.model_iter_fn)
            optimize_ctx = get_optimus_optimize_ctx(
                args.optimus, args.nopython, args.inductor_compile_mode
            )
        else:
            optimize_ctx = torch._dynamo.optimize(args.backend, nopython=args.nopython)
        experiment = (
            speedup_experiment
            if args.backend not in ["torchao", "optimus"]
            else latency_experiment
        )
        if args.accuracy:
            output_filename = f"accuracy_{args.backend}.csv"
        elif args.tolerance:
            output_filename = f"tolerance_{args.backend}.csv"
        else:
            output_filename = f"speedup_{args.backend}.csv"
    elif args.recompile_profiler:
        output_filename = "recompile_profiler_log.csv"
        experiment = recompile_profiler_experiment
    else:
        optimize_ctx = torch._dynamo.optimize(
            fx_insert_profiling, nopython=args.nopython
        )
        experiment = coverage_experiment
        output_filename = "coverage.csv"

    if args.only in runner.disable_cudagraph_models:
        args.disable_cudagraphs = True

    if (
        args.inductor
        or args.backend == "inductor"
        or args.export_aot_inductor
        or args.backend == "optimus"
    ):
        inductor_config.triton.cudagraphs = not args.disable_cudagraphs
        inductor_config.triton.persistent_reductions = (
            not args.disable_persistent_reductions
        )
        inductor_config.split_reductions = not args.disable_split_reductions
        inductor_config.triton.divisible_by_16 = not args.disable_divisible_by_16
        if args.inference:
            inductor_config.freezing = args.freezing
        for key, value in parse_inductor_config(args.inductor_config).items():
            inductor_config.__setattr__(key, value)

    runner.setup_amp()

    if args.output:
        output_filename = args.output
    elif args.hf_inference_mode != "generate" and output_filename:
        stem, ext = os.path.splitext(output_filename)
        output_filename = f"{stem}{hf_inference_suffix(args)}{ext}"

    if output_filename:
        if args.output_directory:
            output_filename = os.path.join(args.output_directory, output_filename)
        else:
            output_filename = os.path.join(
                torch._dynamo.config.base_dir, output_filename
            )

    if args.find_batch_sizes and args.only:
        for device in args.devices:
            batch_size = runner.batch_size_finder(device, args.only)
            print(args.only, batch_size)
            write_outputs(output_filename, [], [args.only, batch_size])
        return

    should_profile_details = args.profile_details
    args.profile_details = {}
    if args.export_profiler_trace:
        if should_profile_details:
            device_activity = {
                "cuda": torch.profiler.ProfilerActivity.CUDA,
                "xpu": torch.profiler.ProfilerActivity.XPU,
            }
            activities = [torch.profiler.ProfilerActivity.CPU]
            for dev in args.devices:
                if dev in device_activity:
                    activities.append(device_activity[dev])
            args.profile_details = {
                "record_shapes": True,
                "profile_memory": True,
                "with_stack": True,
                "activities": activities,
            }

        if args.profiler_trace_name is None:
            if args.backend:
                args.profiler_trace_name = args.backend
            elif args.inductor:
                args.profiler_trace_name = "inductor"
            else:
                args.profiler_trace_name = "profile"
            if args.hf_inference_mode != "generate":
                args.profiler_trace_name += hf_inference_suffix(args)
        else:
            args.profiler_trace_name = args.profiler_trace_name

    if args.no_translation_validation:
        # Overwrite 'translation_validation' config, if specified.
        torch.fx.experimental._config.translation_validation = False

    experiment = functools.partial(experiment, args)

    if args.only and should_diff_branch(args):
        import git

        repo = git.Repo()
        main_branch = repo.active_branch.name
        try:
            # Adding diff-branch again to the args will override previous value
            call_args = (
                [sys.executable] + sys.argv + [f"--diff-branch={diff_branch_default}"]
            )
            # Run for main branch
            subprocess.check_call(call_args + [f"--tag={main_branch}"])
            # Run for comparison branch
            repo.git.checkout(args.diff_branch)
            subprocess.check_call(call_args + [f"--tag={args.diff_branch}"])
        finally:
            # Go back to main branch
            repo.git.checkout(main_branch)
    elif args.only and (args.tp_size == 1 or is_torchrun_worker()):
        model_name = args.only
        for device in args.devices:
            batch_size = args.batch_size
            if args.batch_size_file:
                batch_size = read_batch_size_from_file(
                    args, args.batch_size_file, model_name
                )
            if model_specified_by_path(args.only):
                model, example_inputs = load_model_from_path(args.only)
                name = model.__class__.__name__
                model = model.to(device=device)
                example_inputs = tree_map_only(
                    torch.Tensor, lambda x: x.to(device=device), example_inputs
                )
            else:
                name = model_name
                try:
                    with tqdm(desc="loading model"):
                        extra_args = []
                        if hasattr(args, "rank") and hasattr(args, "world_size"):
                            extra_args += [
                                "--rank",
                                str(args.rank),
                                "--world_size",
                                str(args.world_size),
                            ]

                        if args.part:
                            (
                                device,
                                name,
                                model,
                                example_inputs,
                                batch_size,
                            ) = runner.load_model(
                                device,
                                model_name,
                                batch_size=batch_size,
                                part=args.part,
                                extra_args=extra_args,
                            )
                        else:
                            if args.fsdp:
                                # Always load model on cpu for fsdp
                                # When initializing FSDP, we will use the cuda device if args.cuda is set
                                (
                                    _,
                                    name,
                                    model,
                                    example_inputs,
                                    batch_size,
                                ) = runner.load_model(
                                    "cpu",
                                    model_name,
                                    batch_size=batch_size,
                                    extra_args=extra_args,
                                )
                            else:
                                (
                                    device,
                                    name,
                                    model,
                                    example_inputs,
                                    batch_size,
                                ) = runner.load_model(
                                    device,
                                    model_name,
                                    batch_size=batch_size,
                                    extra_args=extra_args,
                                )
                except Exception as e:
                    exit_on_tensor_parallel_error(args)
                    import traceback

                    mode = "train" if args.training else "eval"
                    print(f"{device:4} {mode:5} {name:34} ")
                    print(traceback.format_exc())
                    status = (
                        "model_fail_to_load"
                        if isinstance(e, NotImplementedError)
                        else "eager_fail_to_run"
                    )
                    write_csv_when_exception(args, name, status, device)
                    # NB: current_name/current_device not set, so pass
                    # explicitly
                    output_signpost(
                        {"name": name, "dev": device},
                        args,
                        runner.suite_name,
                        error=status,
                    )
                    continue  # bad benchmark implementation

            if args.trace_on_xla:
                xla_dev = xm.xla_device()
                model = model.to(device=xla_dev)
                example_inputs = tree_map_only(
                    torch.Tensor, lambda x: x.to(device=xla_dev), example_inputs
                )

            current_name = name
            current_device = device
            current_batch_size = batch_size
            set_current_metadata(
                args, model_metadata=runner.get_model_metadata(example_inputs)
            )
            set_model_name(name)

            # Look for stuff that looks like batch size, and mark it dynamic.
            # Better integration would integrate directly with benchmark suite
            # but cannot conveniently do this
            # NB: This must be done late enough so that we don't do more
            # conversions on the inputs
            # NB: Assumes only the first batch-y like dimension is the batch
            marked = False

            def detect_and_mark_batch(t, use_unbacked=False):
                nonlocal marked
                for i, s in enumerate(t.size()):
                    if s == batch_size:
                        if use_unbacked:
                            # Use duck_shape_id="batch" so all batch dimensions
                            # share the same unbacked symbol
                            torch._dynamo.decorators.mark_unbacked(
                                t, i, shape_id="batch", hint_override=batch_size, min=1
                            )
                        else:
                            torch._dynamo.maybe_mark_dynamic(t, i)
                        marked = True
                        break

            if (
                (args.dynamic_batch_only or args.unbacked_batch_only)
                and batch_size > 1
                and model_name not in CI_SKIP_DYNAMIC_BATCH_ONLY
            ):
                mark_fn = functools.partial(
                    detect_and_mark_batch, use_unbacked=args.unbacked_batch_only
                )
                tree_map_only(torch.Tensor, mark_fn, example_inputs)
                if not marked:
                    raise AssertionError(
                        f"nothing in example_inputs had a dim with {batch_size}"
                    )

            if args.log_operator_inputs:
                workload = runner.get_workload(example_inputs)
                log_operator_inputs(
                    model,
                    example_inputs,
                    workload.iter_fn,
                    name,
                    args,
                    setup_fn=workload.setup_fn,
                )
                continue

            if args.per_process_memory_fraction != 1:
                torch.cuda.set_per_process_memory_fraction(
                    args.per_process_memory_fraction
                )
            model, example_inputs = runner.cast_based_on_args(model, example_inputs)
            runner.setup_amp(current_device)
            guard_ctx = contextlib.nullcontext()
            if name in runner.guard_on_nn_module_models:
                guard_ctx = torch._dynamo.config.patch(guard_nn_modules=True)

            with guard_ctx:
                runner.run_one_model(
                    name,
                    model,
                    example_inputs,
                    optimize_ctx,
                    experiment,
                    explain=args.explain,
                    tag=args.tag,
                    batch_size=batch_size if args.dynamic_batch_only else None,
                )
        if args.generate_aot_autograd_stats:
            stats_file = output_filename.split(".csv")[0] + "_stats.csv"
            write_outputs(
                stats_file,
                ("dev", "name", "batch_size", "total_aot_graphs", "ok_aot_graphs"),
                [
                    current_device,
                    current_name,
                    current_batch_size,
                    *Stats.aot_summary(),
                ],
            )
    else:
        metrics.purge_old_log_files()
        is_tp = args.tp_size > 1
        if (
            output_filename
            and not disable_output
            and not args.retain_output
            and not args.only
        ):
            output_files = [output_filename]
            if is_tp:
                output_files = tensor_parallel_output_files(
                    output_filename, args.performance
                )
            for filename in output_files:
                if os.path.exists(filename):
                    os.unlink(filename)
        if original_dir:
            os.chdir(original_dir)
        if args.only:
            model_names = [args.only]
        else:
            model_names = list(runner.iter_model_names(args))
        nmodels = len(model_names)
        failed = False
        for i, name in enumerate(model_names):
            current_name = name
            if args.progress:
                print(f"Running model {i + 1}/{nmodels}", flush=True)
            if is_tp:
                set_current_metadata(
                    args, model_metadata=runner.get_requested_metadata(name)
                )
            env = os.environ.copy()
            if args.ci and name in CI_PRESERVE_COMPILE_DEBUG:
                env["TORCH_COMPILE_DEBUG"] = "1"
            script_args = sys.argv if args.only else [*sys.argv, f"--only={name}"]
            if not run_model_subprocess(
                name, script_args, args, env, runner.suite_name
            ):
                failed = True
        if not disable_output:
            print_summary(output_filename, print_dataframe=args.print_dataframe_summary)
        if is_tp and failed:
            raise SystemExit(1)


def log_operator_inputs(
    model, example_inputs, model_iter_fn, name, args, *, setup_fn=None
):
    mode = "training" if args.training else "eval"
    output = os.path.join(
        os.path.dirname(output_filename), f"{artifact_safe_name(name)}_{mode}.txt"
    )

    # TODO - add option for coalescing inputs over multiple runs
    if os.path.exists(output):
        print(f"Skipping {name}, {output} already exists")
        return

    print(f"Running {name}")
    try:
        from .microbenchmarks.operator_inp_utils import OperatorInputsMode
    except ImportError:
        from microbenchmarks.operator_inp_utils import OperatorInputsMode

    operator_mode = OperatorInputsMode()
    fake_tensor_mode = FakeTensorMode()

    with torch._subclasses.fake_tensor.FakeCopyMode(fake_tensor_mode):
        model_fake = copy.deepcopy(model)
        example_inputs_fake = copy.deepcopy(example_inputs)
    try:
        with fake_tensor_mode:
            if setup_fn is not None:
                setup_fn(model_fake, example_inputs_fake)
            with operator_mode:
                model_iter_fn(model_fake, example_inputs_fake, collect_outputs=False)
    except Exception as e:
        print(f"{name} failed to run with fake tensors, trying real. Exception: {e}")
        operator_mode = OperatorInputsMode()
        try:
            if setup_fn is not None:
                setup_fn(model, example_inputs)
            with operator_mode:
                model_iter_fn(model, example_inputs, collect_outputs=False)
        except Exception as e2:
            print(f"{name} failed to run with real. Exception: {e2}")
            raise

    print(f"Writing output to {output}")
    operator_mode.log_to_file(output)


if __name__ == "__main__":
    raise RuntimeError(
        f"You shouldn't run {sys.argv[0]} directly, instead try timm_model.py, torchbench.py or huggingface.py"
    )
