r"""
This module exposes a TunableOp interface.

Some operations, such as GEMMs, could be implemented using more than one library
or more than one technique. For example, a GEMM could be implemented for CUDA or
ROCm using either the blas or blasLt libraries. Further, ROCm's rocblas and
hipblaslt libraries allow the user to query for all possible algorithms and then
choose one. How does one know which implementation is the fastest and should be
chosen? That's what TunableOp provides.

Enabling TunableOp and Tuning Separately
========================================

The TunableOp feature is enabled separately from enabling the tuning phase
itself. Enabling TunableOp means that PyTorch will replace any standard
operators with their Tunable implementations. Any call to a TunableOp first
checks whether it has already been tuned for the given operator inputs. If so,
it will immediately call the tuned operation; no further tuning will take place
even when the tuning setting is enabled. Instead if no tuning result is found,
and tuning is enabled, the TunableOp will benchmark every registered
implementation of that operator for the given set of inputs and select the
fastest.

File Input and Output
=====================

The first time any TunableOp is invoked, the internal database of tuned
operations will be prepared by attempting to read the results from the given
file. The default filename is 'tunableop_results.csv'. To support tuning when
multiple GPUs are used across multiple processes, the GPU device ordinal is
automatically inserted into the filename to avoid multiple processes overwriting
the same file.

If tuning is enabled and new tunings are discovered during the course of your
workload, it will also write out to this same filename with all tunings, both
the ones it read in at startup as well as the new ones found at runtime. This
can be used, for example, to build up a tunings file across many workloads by
reusing the same file. The output file is automatically created when the
application terminates. This behavior can be controlled by the C++ and Python
APIs but not the environment variables.

Assuming you specified a filename, you'll end up with a CSV file with contents
like so::

  Validator,PT_VERSION,2.2.0
  Validator,ROCM_VERSION,6.0.0.0-12969-1544e39
  Validator,HIPBLASLT_VERSION,0.6.0-a9c5cc7
  Validator,ROCBLAS_VERSION,4.0.0-72e57364-dirty
  GemmTunableOp_float_NT,nt_25088_4096_64,Gemm_Hipblaslt_1219,1.262
  GemmTunableOp_float_NT,nt_4096_4096_64,Gemm_Rocblas_1216,0.033

Note the "Validator" lines. If you change a library version, or ROCm version, or
PyTorch version, TunableOp will detect this and reject the tunings file because
the prior tunings are likely affected by other software changes.

The remaining lines are the tuned solutions for each TunableOp encountered
during your execution. Each line consists of 4 comma-separated fields: operator
name, operator parameters, solution name, and average execution time. The
execution time is an optional field. The CSV file can be edited, but with
caution. For example, the solution name (field 3) can be changed to "Default"
and it will fall back to the original PyTorch untuned implementation. Or, in the
case of ROCm's hipBLAS or hipBLASLt libraries, if you know the specific solution
index you can override the solution that TunableOp selected by replacing the
value. The operator name and parameters (fields 1 and 2) are internally named
and should not be modified. In the case of GemmTunableOp, field 1 indicates the
datatype and whether the inputs are transposed (T) or not (N) and field 2
indicates the M, N, K input shapes.

There is an option to enable verbose output but it is only recommended for
debugging purposes. This will produce a lot of diagnostic messages but may be
useful to see if TunableOp is being used at all. Otherwise, TunableOp is
completely silent, besides file output, unless there is a warning or error
during its use. The verbose option is only available by setting the environment
variable PYTORCH_TUNABLEOP_VERBOSE=1.

A Note on Tuning Behavior, Warmup, and Cache Effects
====================================================

Tuning an operator consists of iterating through the list or registered
implementations and profiling each one. The profile is established by running a
single implementation in a loop multiple times and taking the average execution
time. There is also an optional warmup phase prior to tuning that can help with
reaching stable power states by the hardware. During tuning of a workload the
various hardware caches will more likely produce hits than when not tuning.
There are options for flushing the instruction cache and rotate the input tensors
which might help produce a more faithful profile of the tuned operator as if the
operator were run within a larger workload instead of in a tight, repetitive loop.

By default, each possible solution for a given operator will be run for either
100 iterations or as many iterations that can be run within 30ms, whichever is
smaller, and its average execution will be calculated. The fastest solution
among all that were successfully profiled will be chosen. A profile might fail
if the given solution doesn't achieve the same accuracy as the default
implementation or if the solution returns an error code.

CUDA cuBLASLt support uses the TunableOp result cache and profiling machinery
to time a configurable number of cuBLASLt heuristic candidates.

Current Tunable Operators
=========================

TunableGemm for ROCm
--------------------

Any call to at::cuda::blas::gemm() or ::bgemm() will be routed through TunableOp
when enabled. Calling gemm() for a given set of input arguments
(transa, transb, m, n, k) on ROCm will attempt to use the fastest available
implementation across both rocblas and hipblaslt. On CUDA, TunableGemm registers
cuBLASLt heuristic candidates for GEMM paths that already use cuBLASLt.

cuBLASLt Heuristic Tuning for CUDA
----------------------------------

The number of cuBLASLt heuristic candidates is controlled by
set_cublaslt_requested_algo_count() or
PYTORCH_TUNABLEOP_CUBLASLT_REQUESTED_ALGO_COUNT, which defaults to 8. If this
count is 1, only the top cuBLASLt heuristic candidate is available.

A tuned cuBLASLt solution is only used if the current reduced-precision and
split-K reduction settings
(``torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction`` and
``torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction``) allow
its reduction scheme. Otherwise TunableOp warns once and falls back to the
untuned implementation. To use tuned solutions under stricter settings, tune
under those settings.

Offline Tuning
==============

Motivation
----------
There are several use cases for offline tuning.

One use case involves a workload with a high-memory utilization, where regular tuning might lead to running out of memory.

Another use case is for compute-intensive workloads. In such cases, it is more resource-efficient to collect
the GEMMs for the workload once and then tune repeatedly with different tuning parameters or libraries.

Workflow
--------
There are basically two steps:
1) Set the environment variables to collect the untuned GEMM and this will generate ``tunableop_untuned0.csv``:

.. code-block:: bash

   export PYTORCH_TUNABLEOP_ENABLED=1
   export PYTORCH_TUNABLEOP_TUNING=0
   export PYTORCH_TUNABLEOP_RECORD_UNTUNED=1
   ...

2) Run a Python script that reads the ``tunableop_untuned0.csv`` and generates the ``tunableop_results0.csv``, like this:

.. code-block:: python

   import torch.cuda.tunable as tunable
   import os

   os.putenv("PYTORCH_TUNABLEOP_ENABLED", "1")
   os.putenv("PYTORCH_TUNABLEOP_TUNING", "1")
   os.putenv("PYTORCH_TUNABLEOP_RECORD_UNTUNED", "0")
   tunable.tune_gemm_in_file("tunableop_untuned0.csv")


It is also possible to take multiple untuned files and distribute the GEMMs for tuning to multiple GPUs
within a single node. In the first step, the GEMMs are first gathered and duplicate GEMMs are eliminated.
Next, the GEMMs are distributed to different GPUs for tuning. After all GEMMs are tuned, the results from
all the GPUs are then gathered into a single file whose base filename has ``_full0`` appended to it
(for example ``tunableop_results_full0.csv``). Finally, this new file, containing the gathered results, will be
duplicated N times, once for each GPU as convenience to the user will run the workload with the tuned
configuration on N GPUs.

.. code-block:: python

   if __name__ == "__main__":
       num_gpus = 8  # number of GPUs that will be used during the tuning process
       tunable.mgpu_tune_gemm_in_file("tunableop_untuned?.csv", num_gpus)

Note that the usage of the ``mgpu_tune_gemm_in_file`` API is different from its single GPU counterpart
(``tune_gemm_in_file``). The body of the Python script that calls the API must be wrapped in ``main()`` as shown
due to the use of concurrent futures module. The argument to ``mgpu_tune_gemm_in_file`` must contain a wild card
expression (``?`` or ``*``) to generate the list of untuned files containing the GEMMs to be processed. The ``num_gpus``
must between 1 and the total number of GPUs available.

Tuning Context
==============

The behavior of TunableOp is currently manipulated through environment
variables, the C++ interface of at::cuda::tunable::getTuningContext(), or the
torch.cuda.tunable python interfaces. The environment variables take precedence
over any setting you manipulate using the C++ or Python APIs. In a process that
uses managed TunableOp (see :func:`is_managed`), the settings that enable
TunableOp, tuning, recording or a results file no longer apply: each call's
binding decides whether TunableOp results are used.

Environment Variable Interface
------------------------------
Environment variables are cached the first time they are read. You cannot use the
environment variable interface programmatically since the settings become fixed.
Use the C++ or Python APIs instead.

"""

import contextlib
import glob
import multiprocessing as mp
import os
import shutil
import warnings
from collections.abc import Iterator
from typing import NamedTuple

import torch


_DYN_M_BIT = 1 << 0
_DYN_N_BIT = 1 << 1
_DYN_K_BIT = 1 << 2
_DYN_BATCH_BIT = 1 << 3


__all__ = [
    "enable",
    "is_enabled",
    "is_managed",
    "tuning_enable",
    "tuning_is_enabled",
    "record_untuned_enable",
    "record_untuned_is_enabled",
    "wildcard_fallback_enable",
    "wildcard_fallback_is_enabled",
    "set_max_tuning_duration",
    "get_max_tuning_duration",
    "set_max_tuning_iterations",
    "get_max_tuning_iterations",
    "set_cublaslt_requested_algo_count",
    "get_cublaslt_requested_algo_count",
    "dynamic_dims_mask",
    "set_filename",
    "get_filename",
    "get_results",
    "get_validators",
    "read_file",
    "tune_gemm_in_file",
    "mgpu_tune_gemm_in_file",
    "set_rotating_buffer_size",
    "get_rotating_buffer_size",
    "set_numerical_check_tolerances",
]


def enable(val: bool = True) -> None:
    r"""This is the big on/off switch for all TunableOp implementations."""
    torch._C._cuda_tunableop_enable(val)  # type: ignore[attr-defined]


def is_enabled() -> bool:
    r"""Returns whether the TunableOp feature is enabled."""
    return torch._C._cuda_tunableop_is_enabled()  # type: ignore[attr-defined]


def is_managed() -> bool:
    r"""Returns whether this process uses managed TunableOp.

    .. warning::
        Managed mode is experimental and may change without notice.

    Managed mode is turned on from C++ by a serving process with
    ``at::InitializeManagedTunableOp()`` and cannot be turned off. Once it is
    on, each call's binding decides whether TunableOp results are used, and
    :func:`is_enabled` reports the current thread's binding. The setters that
    enable TunableOp, tuning, recording, wildcard fallback or a results file,
    and the ``PYTORCH_TUNABLEOP_*`` environment variables with the same
    effect, no longer apply to any call. :func:`read_file` still loads rows
    into the process-wide table, which managed calls never read. Logging and
    the variables that select rocBLAS or hipBLASLt candidates still apply.
    """
    return torch._C._cuda_tunableop_is_managed()  # type: ignore[attr-defined]


def tuning_enable(val: bool = True) -> None:
    r"""Enable tuning of TunableOp implementations.

    When enabled, if a tuned entry isn't found, run the tuning step and record
    the entry.
    """
    torch._C._cuda_tunableop_tuning_enable(val)  # type: ignore[attr-defined]


def tuning_is_enabled() -> bool:
    r"""Returns whether TunableOp implementations can be tuned."""
    return torch._C._cuda_tunableop_tuning_is_enabled()  # type: ignore[attr-defined]


def record_untuned_enable(val: bool = True) -> None:
    r"""Enable recording untuned TunableOp operations for offline tuning.

    When enabled, if a tuned entry isn't found, write it to the untuned file.
    """
    torch._C._cuda_record_untuned_enable(val)  # type: ignore[attr-defined]


def record_untuned_is_enabled() -> bool:
    r"""Returns whether TunableOp operations are recorded for offline tuning."""
    return torch._C._cuda_record_untuned_is_enabled()  # type: ignore[attr-defined]


def wildcard_fallback_enable(val: bool = True) -> None:
    r"""Enable wildcard fallback for TunableOp runtime dispatch.

    When enabled and a concrete signature misses, the runtime scans persisted
    wildcard entries for a token-pattern match. When disabled (the default),
    only exact concrete lookups are performed, matching pre-wildcard behavior.

    Also settable via ``PYTORCH_TUNABLEOP_WILDCARD_FALLBACK=1``.
    """
    torch._C._cuda_tunableop_wildcard_fallback_enable(val)  # type: ignore[attr-defined]


def wildcard_fallback_is_enabled() -> bool:
    r"""Returns whether wildcard fallback is enabled for TunableOp dispatch."""
    return torch._C._cuda_tunableop_wildcard_fallback_is_enabled()  # type: ignore[attr-defined]


# The four helpers below drive the compile-time two-phase flow and are private:
# the setters are called only by Inductor orchestration, and these Python
# queries only by tests. The value they carry is read back on the C++ side
# through TuningContext::IsNearestMatchEnabled/IsRecordBorrowedEnabled, not
# through these. They are deliberately absent from __all__ and from
# docs/source/cuda.tunable.md -- promoting them would commit us to a supported
# contract for what is an internal compile-time mechanism.
def _nearest_match_enable(val: bool = True) -> None:
    r"""Allow a compile-time reuse pass to borrow a tuned solution.

    Setting it records an intent in the tuning context, and dispatch acts on
    it: with tuning disabled, a shape with no exact match borrows from a
    neighbour, benchmarks the borrow against the default and records the
    verdict. Leave it off outside a reuse pass -- while it is on, every such
    miss costs a nearest-match scan and a benchmark.

    Borrowing means reusing the solution tuned for a shape identical except in
    one free dimension (M, N or batch count), rounded up. A borrow is a guess
    and is expected to be benchmarked before it is trusted.

    Borrowing requires recording: it is off whenever _record_borrowed_enable
    is, since a borrow nothing records leaves runtime on the default kernel
    while the pass measured the donor. So this setter does not round-trip --
    _nearest_match_is_enabled() still reads False after setting it while
    recording is off. Either PYTORCH_TUNABLEOP_NEAREST_MATCH_ENABLED=0 or
    PYTORCH_TUNABLEOP_RECORD_BORROWED_ENABLED=0 forces this off for the process.
    """
    torch._C._cuda_tunableop_nearest_match_enable(val)  # type: ignore[attr-defined]


def _nearest_match_is_enabled() -> bool:
    r"""Whether a reuse pass may borrow: the setting, both env kill switches,
    and the record-borrowed gate, since borrowing requires recording.
    """
    return torch._C._cuda_tunableop_nearest_match_is_enabled()  # type: ignore[attr-defined]


def _record_borrowed_enable(val: bool = True) -> None:
    r"""Let a compile-time reuse pass borrow a solution and keep the verdict.

    Companion to _nearest_match_enable, and the master switch of the two: with
    it off nothing is borrowed at all, because _nearest_match_is_enabled()
    reads it. It also suppresses the untuned record for a shape a borrow is
    about to cover. What it does not do is gate the write: a borrow that gets
    validated is always persisted, because a reuse pass runs with tuning off
    and the ordinary write path would otherwise skip it.

    Setting PYTORCH_TUNABLEOP_RECORD_BORROWED_ENABLED=0 forces this off for the
    process and cannot be overridden here.
    """
    torch._C._cuda_tunableop_record_borrowed_enable(val)  # type: ignore[attr-defined]


def _record_borrowed_is_enabled() -> bool:
    r"""Returns the reuse pass's recording setting, with the env kill switch
    applied. Gates borrowing as well -- see _nearest_match_is_enabled.
    """
    return torch._C._cuda_tunableop_record_borrowed_is_enabled()  # type: ignore[attr-defined]


def set_max_tuning_duration(duration: int) -> None:
    r"""Set max time in milliseconds to spend tuning a given solution.

    If both max tuning duration and iterations are set, the smaller of the two
    will be honored. At minimum 1 tuning iteration will always be run.
    """
    torch._C._cuda_tunableop_set_max_tuning_duration(duration)  # type: ignore[attr-defined]


def get_max_tuning_duration() -> int:
    r"""Get max time to spend tuning a given solution."""
    return torch._C._cuda_tunableop_get_max_tuning_duration()  # type: ignore[attr-defined]


def set_max_tuning_iterations(iterations: int) -> None:
    r"""Set max number of iterations to spend tuning a given solution.

    If both max tuning duration and iterations are set, the smaller of the two
    will be honored. At minimum 1 tuning iteration will always be run.
    """
    torch._C._cuda_tunableop_set_max_tuning_iterations(iterations)  # type: ignore[attr-defined]


def get_max_tuning_iterations() -> int:
    r"""Get max iterations to spend tuning a given solution."""
    return torch._C._cuda_tunableop_get_max_tuning_iterations()  # type: ignore[attr-defined]


def set_cublaslt_requested_algo_count(count: int) -> None:
    r"""Set the number of cuBLASLt heuristic algorithms to request on CUDA.

    Values less than 1 are clamped to 1.
    """
    torch._C._cuda_tunableop_set_cublaslt_requested_algo_count(count)  # type: ignore[attr-defined]


def get_cublaslt_requested_algo_count() -> int:
    r"""Get the number of cuBLASLt heuristic algorithms requested on CUDA."""
    get_count = (
        torch._C._cuda_tunableop_get_cublaslt_requested_algo_count  # type: ignore[attr-defined]
    )
    return get_count()


def _pack_dynamic_dims_mask(
    M: bool = False,
    N: bool = False,
    K: bool = False,
    BATCH: bool = False,
) -> int:
    r"""Pack four per-dim flags into the single byte mask used by C++."""
    bits = 0
    if M:
        bits |= _DYN_M_BIT
    if N:
        bits |= _DYN_N_BIT
    if K:
        bits |= _DYN_K_BIT
    if BATCH:
        bits |= _DYN_BATCH_BIT
    return bits


def _push_dynamic_dims_mask(
    M: bool = False,
    N: bool = False,
    K: bool = False,
    BATCH: bool = False,
) -> object:
    r"""Push a per-call dynamic-dims mask onto the thread-local TunableOp stack.

    Returns an opaque handle (PyCapsule) that must be passed to
    :func:`pop_dynamic_dims_mask`. Handles must be popped in reverse push order,
    and on the same thread that pushed them. The stack is thread-local and
    unsynchronized, so neither is checked: an out-of-order pop drops whichever
    entry is on top rather than this one, and a handle released on another
    thread (e.g. by the garbage collector) warns and skips its pop, leaving the
    owner's entry in place. Prefer the :func:`dynamic_dims_mask` context
    manager, which keeps push and pop paired and on one thread, unless you need
    raw push/pop semantics.

    The mask wildcards the named GEMM dims when computing the TunableOp
    DynamicSignature; tuned entries seeded under the wildcard key will be
    reused by subsequent shapes that differ only in the dynamic dim(s).
    """
    bits = _pack_dynamic_dims_mask(M=M, N=N, K=K, BATCH=BATCH)
    return torch._C._cuda_tunableop_push_dynamic_dims_mask(bits)


def _pop_dynamic_dims_mask(handle: object) -> None:
    torch._C._cuda_tunableop_pop_dynamic_dims_mask(handle)


@contextlib.contextmanager
def dynamic_dims_mask(
    M: bool = False,
    N: bool = False,
    K: bool = False,
    BATCH: bool = False,
) -> Iterator[None]:
    r"""Context manager that wraps a scope with a per-call dynamic-dims mask.

    Each TunableOp GEMM call inside the scope uses the given mask when
    computing its wildcard signature; outside the scope the legacy
    concrete-only behavior applies.
    """
    handle = _push_dynamic_dims_mask(M=M, N=N, K=K, BATCH=BATCH)
    try:
        yield
    finally:
        _pop_dynamic_dims_mask(handle)


def set_filename(filename: str, insert_device_ordinal: bool = False) -> None:
    r"""Set the filename to use for input/output of tuning results.

    If :attr:`insert_device_ordinal` is ``True`` then the current device ordinal
    will be added to the given filename automatically. This can be used in a
    1-process-per-gpu scenario to ensure all processes write to a separate file.
    """
    torch._C._cuda_tunableop_set_filename(filename, insert_device_ordinal)  # type: ignore[attr-defined]


def get_filename() -> str:
    r"""Get the results filename."""
    return torch._C._cuda_tunableop_get_filename()  # type: ignore[attr-defined]


def get_results() -> tuple[str, str, str, float]:
    r"""Return all TunableOp results."""
    return torch._C._cuda_tunableop_get_results()  # type: ignore[attr-defined]


def get_validators() -> tuple[str, str]:
    r"""Return the TunableOp validators."""
    return torch._C._cuda_tunableop_get_validators()  # type: ignore[attr-defined]


def read_file(filename: str | None = None) -> bool:
    r"""Read results from a TunableOp CSV file.

    If :attr:`filename` is not given, ``get_filename()`` is called.
    """
    if filename is None:
        filename = get_filename()
    return torch._C._cuda_tunableop_read_file(filename)  # type: ignore[attr-defined]


def set_rotating_buffer_size(buffer_size: int) -> None:
    r"""Set rotating buffer size to this value in MB, if the buffer size is greater than zero.

    If less than zero, query L2 cache size. If equal to zero, means deactivate rotating buffer.
    """
    return torch._C._cuda_tunableop_set_rotating_buffer_size(buffer_size)  # type: ignore[attr-defined]


def get_rotating_buffer_size() -> int:
    r"""Get the rotating buffer size in bytes.

    A negative value passed to :func:`set_rotating_buffer_size` resolves to the
    L2 cache size, which is what this returns in that case.
    """
    return torch._C._cuda_tunableop_get_rotating_buffer_size()  # type: ignore[attr-defined]


def set_numerical_check_tolerances(
    enable: bool, atol: float = 1e-5, rtol: float = 1e-5
) -> None:
    r"""Set the atol and rtol values in numeric check"""
    return torch._C._cuda_tunableop_set_numerical_check_tolerances(enable, atol, rtol)  # type: ignore[attr-defined]


def _clear_all() -> None:
    r"""Drop all in-memory tuning results and close the results file. Testing
    only: lets a test start from an empty results manager instead of relying on
    globally disjoint shapes."""
    torch._C._cuda_tunableop_clear_all()  # type: ignore[attr-defined]


def tune_gemm_in_file(filename: str) -> None:
    r"""tune GEMM in file."""

    if not is_enabled():
        raise AssertionError("TunableOp is not enabled")
    if not tuning_is_enabled():
        raise AssertionError("Tuning is not enabled")

    deviceid = torch.cuda.current_device()

    with open(filename) as file:
        for line in file:
            if line.startswith(("Gemm", "ScaledGemm")):
                _process_single_offline_gemm(line, deviceid)


def _gather_unique_untuned_gemm_from_files(filename_pattern: str) -> set[str]:
    r"""Process multiple untuned results file and return a set with duplicates removed."""
    unique_gemm_entries = set()  # set will avoid duplicates

    for file_path in glob.glob(filename_pattern):
        with open(file_path) as file:
            for line in file:
                if line.startswith(("Gemm", "ScaledGemm")):
                    unique_gemm_entries.add(line)

    return unique_gemm_entries


def _gather_tunableop_results() -> None:
    r"""Gather results from multiple tunableop results file and create a single file."""
    gemm_lines = set()
    validator_lines = []

    # Need to allow for the possibility that results filename was
    # set with the Python API instead of with environment variable.
    # Also possible that results filename was not set at all.
    # There are several test cases to check, but ultimately we
    # need a glob-able expression
    results_filename = get_filename()  # Note empty string could be returned here

    if (
        results_filename is not None and results_filename != ""
    ):  # Case were the Python API was used to set the filename
        dot_pos = results_filename.find(".")
        if dot_pos != -1 and dot_pos > 0:
            # Replace the character just to the left of the dot
            filename_pattern = (
                results_filename[: dot_pos - 1] + "?" + results_filename[dot_pos:]
            )
        else:
            filename_pattern = ""  # Needed to make linter happy
    else:  # Case where the environment variable was used to set the filename.
        results_filename_env = os.getenv("PYTORCH_TUNABLEOP_FILENAME")
        if results_filename_env is None or results_filename_env == "":
            filename_pattern = "tunableop_results?.csv"
        elif "%d" in results_filename_env:
            filename_pattern = results_filename_env.replace("%d", "?")
        else:
            filename_pattern = results_filename_env.replace(".", "?.")

    if "?" not in filename_pattern:
        raise AssertionError(
            f"filename_pattern must contain '?', got {filename_pattern!r}"
        )

    FirstFile = False
    matching_files = glob.glob(filename_pattern)
    num_matching_files = len(matching_files)
    for file_path in matching_files:
        with open(file_path) as file:
            for line in file:
                if line.startswith("Validator"):
                    if not (FirstFile):
                        # Only read Validator from first file
                        validator_lines.append(line)
                else:
                    gemm_lines.add(line)

        FirstFile = True

    output_file = filename_pattern.replace("?", "_full0")

    with open(output_file, "w") as out_file:
        for line in validator_lines:
            out_file.write(line)
        for line in gemm_lines:
            out_file.write(line)

    # Create num_matching_copies of the results file
    for i in range(1, num_matching_files):
        duplicate_file = output_file.replace("0", str(i))
        shutil.copy(output_file, duplicate_file)


def _create_matrices(
    m: int,
    n: int,
    k: int,
    lda: int,
    ldb: int,
    ldc: int,
    transA: bool,
    transB: bool,
    dtypeA: torch.dtype,
    deviceid: str,
    dtypeB: torch.dtype | None = None,
    randn: bool = True,
    subMatrix: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Helper function for _process_single_offline_gemm.
    Creates matrices that are then consumed by one of the Torch GEMM APIs.
    """
    # Fill parameters set for use with ScaledGEMM
    fillA = 0.25
    fillB = 0.75

    if dtypeB is None:
        dtypeB = dtypeA

    if subMatrix:
        # User reference for understanding leading dimension:
        # https://github.com/Reference-LAPACK/lapack/blob/master/BLAS/SRC/dgemm.f
        # TO DO: According to lines 108 - 133, there is no lower bound on rowsA,
        # but there is a restriction on rowsB. Using this formula for now as it
        # seems to work for all UTs.
        rowsA = rowsB = max(ldc, k)

        if randn:
            matA = torch.randn(rowsA, lda, dtype=dtypeA, device=deviceid)
            matB = torch.randn(rowsB, ldb, dtype=dtypeB, device=deviceid)
        else:
            matA = torch.full((rowsA, lda), fillA, dtype=dtypeA, device=deviceid)
            matB = torch.full((rowsB, ldb), fillB, dtype=dtypeB, device=deviceid)

        subA = matA[:k, :m].t() if transA else matA[:m, :k]
        subB = matB[:n, :k].t() if transB else matB[:k, :n]
        return subA, subB
    else:
        if randn:
            matA = (
                torch.rand(k, m, dtype=dtypeA, device=deviceid).t()
                if transA
                else torch.rand(m, k, dtype=dtypeA, device=deviceid)
            )
            matB = (
                torch.rand(n, k, dtype=dtypeB, device=deviceid).t()
                if transB
                else torch.rand(k, n, dtype=dtypeB, device=deviceid)
            )
        else:
            matA = (
                torch.full((k, m), fillA, dtype=dtypeA, device=deviceid).t()
                if transA
                else torch.full((m, k), fillA, dtype=dtypeA, device=deviceid)
            )
            matB = (
                torch.full((n, k), fillB, dtype=dtypeB, device=deviceid).t()
                if transB
                else torch.full((k, n), fillB, dtype=dtypeB, device=deviceid)
            )
        return matA, matB


def _create_batch_matrices(
    m: int,
    n: int,
    k: int,
    b: int,
    lda: int,
    ldb: int,
    ldc: int,
    transA: bool,
    transB: bool,
    dtype: torch.dtype,
    deviceid: str,
    subMatrix: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Helper function for _process_single_offline_gemm.
    Creates batch matrices that are then consumed by one of the Torch GEMM APIs.
    Similar to _create_matrices but for 3D batch matrices.
    """
    if subMatrix:
        # User reference for understanding leading dimension:
        # https://github.com/Reference-LAPACK/lapack/blob/master/BLAS/SRC/dgemm.f
        # TO DO: According to lines 108 - 133, there is no lower bound on rowsA,
        # but there is a restriction on rowsB. Using this formula for now as it
        # seems to work for all UTs.
        rowsA = rowsB = max(ldc, k)

        matA = torch.randn(b, rowsA, lda, dtype=dtype, device=deviceid)
        matB = torch.randn(b, rowsB, ldb, dtype=dtype, device=deviceid)

        subA = matA[:b, :k, :m].transpose(1, 2) if transA else matA[:b, :m, :k]
        subB = matB[:b, :n, :k].transpose(1, 2) if transB else matB[:b, :k, :n]
        return subA, subB
    else:
        matA = (
            torch.rand(b, k, m, dtype=dtype, device=deviceid)
            if transA
            else torch.rand(b, m, k, dtype=dtype, device=deviceid)
        )
        matB = (
            torch.rand(b, n, k, dtype=dtype, device=deviceid)
            if transB
            else torch.rand(b, k, n, dtype=dtype, device=deviceid)
        )
        matA = matA.transpose(1, 2) if transA else matA
        matB = matB.transpose(1, 2) if transB else matB
        return matA, matB


def _get_dtype_from_string(
    dtype_string: str, dtype_dict: dict[str, torch.dtype], field_name: str
) -> torch.dtype:
    dtype = dtype_dict.get(dtype_string)
    if dtype is None:
        raise TypeError(f"{field_name} must be a torch.dtype, but got {dtype_string}")
    return dtype


class _ScaledGemmOptions(NamedTuple):
    dtypeA: torch.dtype
    dtypeB: torch.dtype
    dtypeC: torch.dtype
    rowwise: bool
    bias_dtype: torch.dtype | None
    use_fast_accum: bool


def _parse_cuda_scaled_gemm_fields(tokens: list[str]) -> dict[str, str]:
    labels = ("a", "b", "c", "as", "bs", "ast", "bst", "dscale", "fast", "bias")
    label_set = set(labels)
    fields: dict[str, str] = {}

    i = 8
    for label in labels:
        if i >= len(tokens) or tokens[i] != label:
            got = tokens[i] if i < len(tokens) else None
            raise AssertionError(f"expected {label!r} at index {i}, got {got!r}")
        i += 1

        value_start = i
        while i < len(tokens) and tokens[i] not in label_set:
            i += 1
        if i == value_start:
            raise AssertionError(f"expected value for {label!r}")
        fields[label] = "_".join(tokens[value_start:i])

    if i != len(tokens):
        raise AssertionError(f"unexpected CUDA scaled GEMM fields: {tokens[i:]}")

    return fields


def _parse_cuda_scaled_gemm_options(
    tokens: list[str], dtype_dict: dict[str, torch.dtype]
) -> _ScaledGemmOptions:
    fields = _parse_cuda_scaled_gemm_fields(tokens)

    if fields["dscale"] != "0":
        raise AssertionError(
            "offline tuning for CUDA scaled GEMM with dscale is not supported"
        )

    if fields["ast"] != fields["bst"]:
        raise AssertionError(
            "offline tuning only supports matching CUDA scaled GEMM scaling types"
        )
    if fields["ast"] not in ("0", "1"):
        raise AssertionError(
            "offline tuning only supports CUDA tensorwise and rowwise scaled GEMM"
        )
    if fields["fast"] not in ("0", "1"):
        raise AssertionError("expected CUDA scaled GEMM fast field to be 0 or 1")

    bias_dtype = (
        None
        if fields["bias"] == "None"
        else _get_dtype_from_string(fields["bias"], dtype_dict, "bias_dtype")
    )
    return _ScaledGemmOptions(
        # cublasCommonArgs represents a row-major result as B.T @ A.T, so
        # its A and B operands are the second and first _scaled_mm inputs.
        dtypeA=_get_dtype_from_string(fields["b"], dtype_dict, "dtypeA"),
        dtypeB=_get_dtype_from_string(fields["a"], dtype_dict, "dtypeB"),
        dtypeC=_get_dtype_from_string(fields["c"], dtype_dict, "dtypeC"),
        rowwise=fields["ast"] == "1",
        bias_dtype=bias_dtype,
        use_fast_accum=fields["fast"] == "1",
    )


def _parse_rocm_scaled_gemm_options(
    tokens: list[str],
    dtype_dict: dict[str, torch.dtype],
    dtypeA: torch.dtype | None,
    dtypeB: torch.dtype | None,
    dtypeC: torch.dtype | None,
) -> _ScaledGemmOptions:
    if tokens[8] != "rw":
        raise AssertionError(f"expected 'rw' at index 8, got {tokens[8]!r}")

    if tokens[10] != "bias":
        raise AssertionError(f"expected 'bias' at index 10, got {tokens[10]!r}")

    # Make linter happy
    if dtypeA is None or not isinstance(dtypeA, torch.dtype):
        raise TypeError(f"dtype must be a torch.dtype, but got {dtypeA}")
    if dtypeB is None or not isinstance(dtypeB, torch.dtype):
        raise TypeError(f"dtype must be a torch.dtype, but got {dtypeB}")
    if dtypeC is None or not isinstance(dtypeC, torch.dtype):
        raise TypeError(f"dtype must be a torch.dtype, but got {dtypeC}")

    bias_dtype = (
        None
        if tokens[11] == "None"
        else _get_dtype_from_string(tokens[11], dtype_dict, "bias_dtype")
    )
    return _ScaledGemmOptions(
        # cublasCommonArgs represents a row-major result as B.T @ A.T, so
        # its A and B operands (AT and BT in the op signature) are the second
        # and first scaled_mm inputs.
        dtypeA=dtypeB,
        dtypeB=dtypeA,
        dtypeC=dtypeC,
        rowwise=tokens[9] == "1",
        bias_dtype=bias_dtype,
        use_fast_accum=False,
    )


def _process_single_offline_gemm(untuned_gemm_line: str, gpu_id: int) -> None:
    r"""Process a single untuned GEMM."""

    deviceid = "cuda:" + str(gpu_id)
    torch.cuda.set_device(deviceid)

    dtype_dict = {
        "Float": torch.float32,
        "float": torch.float32,
        "tf32": torch.float32,
        "double": torch.float64,
        "BFloat16": torch.bfloat16,
        "Half": torch.half,
        "c10::complex<double>": torch.complex128,
        "c10::complex<float>": torch.complex64,
        "Float8_e4m3fn": torch.float8_e4m3fn,
        "Float8_e5m2": torch.float8_e5m2,
        "Float8_e4m3fnuz": torch.float8_e4m3fnuz,
        "Float8_e5m2fnuz": torch.float8_e5m2fnuz,
    }

    untuned_gemm = untuned_gemm_line.strip().split(",")[:]

    underscore_count = untuned_gemm[0].count("_")

    # Initialize dtype to make linter happy
    dtype = None
    dtypeA = None
    dtypeB = None
    dtypeC = None

    # Extract BLAS parameters
    if underscore_count == 2:
        [op_sig, data_type, layout] = untuned_gemm[0].split("_")
        transB = layout[0] == "T"
        transA = layout[1] == "T"
        dtype = dtype_dict.get(data_type)
        if data_type == "tf32":
            torch.backends.cuda.matmul.allow_tf32 = True
        else:
            torch.backends.cuda.matmul.allow_tf32 = False

    else:  # ScaledGEMM
        count = untuned_gemm[0].count("_")
        if count not in [6, 7]:
            raise AssertionError(f"count must be 6 or 7, got {count}")
        untuned_gemm_temp = untuned_gemm[0].split("_")
        # dtypeC = might not be FP8 type, keep track
        # of the number of underscores
        op_sig = untuned_gemm_temp[0]
        data_typeA = untuned_gemm_temp[1] + "_" + untuned_gemm_temp[2]
        data_typeB = untuned_gemm_temp[3] + "_" + untuned_gemm_temp[4]
        if count == 7:
            data_typeC = untuned_gemm_temp[5] + "_" + untuned_gemm_temp[6]
        else:
            data_typeC = untuned_gemm_temp[5]
        transB = untuned_gemm_temp[count][0] == "T"
        transA = untuned_gemm_temp[count][1] == "T"
        dtypeA = dtype_dict.get(data_typeA)
        dtypeB = dtype_dict.get(data_typeB)
        dtypeC = dtype_dict.get(data_typeC)

    untuned_gemm_temp = untuned_gemm[1].split("_")
    [n, m, k] = [int(g) for g in untuned_gemm_temp[1:4]]
    if op_sig == "GemmStridedBatchedTunableOp":
        if untuned_gemm_temp[6] != "ld":
            raise AssertionError(
                f"expected 'ld' at index 6, got {untuned_gemm_temp[6]!r}"
            )
        [ldb, lda, ldc] = [int(g) for g in untuned_gemm_temp[7:10]]
    else:
        if untuned_gemm_temp[4] != "ld":
            raise AssertionError(
                f"expected 'ld' at index 4, got {untuned_gemm_temp[4]!r}"
            )
        [ldb, lda, ldc] = [int(g) for g in untuned_gemm_temp[5:8]]

    # Detect subMatrix case
    # A GEMM is "tight" (not a sub-matrix) only when each leading dimension
    # equals its expected contiguous value for the given transpose layout.
    # Checking mere membership in {n, m, k} is wrong: a padded leading
    # dimension can coincidentally equal one of n/m/k (e.g. lda == n), which
    # silently rewrites the requested shape and tunes the wrong GEMM.
    # See https://github.com/ROCm/TheRock/issues/5553
    lda_tight = m if transA else k
    ldb_tight = k if transB else n
    ldc_tight = n
    if lda == lda_tight and ldb == ldb_tight and ldc == ldc_tight:
        subMatrix = False
    else:
        subMatrix = True

    if op_sig == "GemmTunableOp":
        # Warnings for unsupported cases:
        if m == 1 or n == 1 or k == 1:
            if (not transA) and (not transB):
                pass  # case is supported
            elif transA and n == 1:
                pass  # case is supported
            else:
                warnings.warn(
                    "Offline tuning is not supported for this GEMM. Use online tuning instead. "
                    + f"Skipped tuning for: {untuned_gemm[1]}",
                    stacklevel=2,
                )
                return

        # Resolve linter issue
        if dtype is None or not isinstance(dtype, torch.dtype):
            raise TypeError(f"dtype must be a torch.dtype, but got {dtype}")

        matA, matB = _create_matrices(
            m, n, k, lda, ldb, ldc, transA, transB, dtype, deviceid, subMatrix=subMatrix
        )
        torch.mm(matA, matB)

    elif op_sig == "GemmStridedBatchedTunableOp":
        # Warnings for unsupported cases:
        if m == 1 or n == 1 or k == 1:
            warnings.warn(
                "Offline tuning is not supported for this GEMM. Use online tuning instead. "
                + f"Skipped tuning for: {untuned_gemm[1]}",
                stacklevel=2,
            )
            return

        [b] = [int(g) for g in untuned_gemm_temp[5:6]]

        # Resolve linter issue
        if dtype is None or not isinstance(dtype, torch.dtype):
            raise TypeError(f"dtype must be a torch.dtype, but got {dtype}")

        matA, matB = _create_batch_matrices(
            m,
            n,
            k,
            b,
            lda,
            ldb,
            ldc,
            transA,
            transB,
            dtype,
            deviceid,
            subMatrix=subMatrix,
        )
        torch.bmm(matA, matB)
    elif op_sig == "ScaledGemmTunableOp":
        # Only combination supported by PyTorch
        if transB is not True:
            raise AssertionError(
                f"transB must be True for ScaledGemmTunableOp, got {transB}"
            )
        if transA is not False:
            raise AssertionError(
                f"transA must be False for ScaledGemmTunableOp, got {transA}"
            )

        if torch.version.hip:
            scaled_gemm_options = _parse_rocm_scaled_gemm_options(
                untuned_gemm_temp, dtype_dict, dtypeA, dtypeB, dtypeC
            )
        else:
            scaled_gemm_options = _parse_cuda_scaled_gemm_options(
                untuned_gemm_temp, dtype_dict
            )

        matA, matB = _create_matrices(
            m,
            n,
            k,
            lda,
            ldb,
            ldc,
            transA,
            transB,
            scaled_gemm_options.dtypeA,
            deviceid,
            dtypeB=scaled_gemm_options.dtypeB,
            randn=False,
            subMatrix=subMatrix,
        )

        if scaled_gemm_options.rowwise:
            scaleA = (
                torch.ones((1, m), device=deviceid)
                if transA
                else torch.ones((m, 1), device=deviceid)
            )
            scalingTypeA = torch.nn.functional.ScalingType.RowWise
            scaleB = (
                torch.ones((1, n), device=deviceid)
                if transB
                else torch.ones((n, 1), device=deviceid)
            )
            scalingTypeB = torch.nn.functional.ScalingType.RowWise
        else:
            scaleA = torch.tensor(0.8, device=deviceid)
            scaleB = torch.tensor(0.9, device=deviceid)
            scalingTypeA = torch.nn.functional.ScalingType.TensorWise
            scalingTypeB = torch.nn.functional.ScalingType.TensorWise

        kwargs = {
            "scale_a": scaleA,
            "scale_recipe_a": scalingTypeA,
            "scale_b": scaleB,
            "scale_recipe_b": scalingTypeB,
            "output_dtype": scaled_gemm_options.dtypeC,
            "use_fast_accum": scaled_gemm_options.use_fast_accum,
        }
        if scaled_gemm_options.bias_dtype is not None:
            fillbias = 0.10
            kwargs["bias"] = (
                torch.full(
                    (n,),
                    fillbias,
                    dtype=scaled_gemm_options.bias_dtype,
                    device=deviceid,
                )
                if transB
                else torch.full(
                    (m,),
                    fillbias,
                    dtype=scaled_gemm_options.bias_dtype,
                    device=deviceid,
                )
            )
        torch.nn.functional.scaled_mm(matA, matB, **kwargs)

    elif op_sig == "GemmAndBiasTunableOp":
        # y = x*A^T + b
        if transA == transB:
            raise AssertionError(
                f"transA and transB must differ for GemmAndBiasTunableOp, got transA={transA}, transB={transB}"
            )

        # Resolve linter issue
        if dtype is None or not isinstance(dtype, torch.dtype):
            raise TypeError(f"dtype must be a torch.dtype, but got {dtype}")

        bias = torch.rand(n, dtype=dtype, device=deviceid)

        X, matA = _create_matrices(
            m, n, k, lda, ldb, ldc, transA, transB, dtype, deviceid, subMatrix=subMatrix
        )
        # A key carries a labelled "_act_<name>" token when _addmm_activation set
        # an epilogue, and a trailing "_bias_None" when the call reached the Lt
        # path without a 1-D bias; on CUDA either can appear without the other.
        # Replay has to reproduce both or it tunes a different key and leaves
        # the recorded one unfilled. The "act" label is what says an epilogue is
        # there at all.
        tokens = untuned_gemm_temp
        no_bias = tokens[-2:] == ["bias", "None"]
        if no_bias:
            tokens = tokens[:-2]
        epilogue = tokens[-1] if len(tokens) > 1 and tokens[-2] == "act" else None
        if epilogue not in (None, "RELU", "GELU"):
            warnings.warn(
                f"error: unknown epilogue {epilogue}. "
                + f"Skipped tuning for: {untuned_gemm[1]}",
                stacklevel=2,
            )
            return

        if no_bias:
            # Every self that reaches this path without being 1-D leaves the
            # bias null, and for one epilogue they share a key. On CUDA a
            # contiguous (1, n) is the shape to replay with because it gets
            # there with or without an epilogue, while any other 2-D self
            # needs one. ROCm never records such a key.
            addmm_self = torch.rand(1, n, dtype=dtype, device=deviceid)
        else:
            addmm_self = bias

        if epilogue is not None:
            torch._addmm_activation(addmm_self, X, matA, use_gelu=(epilogue == "GELU"))
        elif no_bias:
            torch.addmm(addmm_self, X, matA)
        else:
            matA = matA.t()
            torch.nn.functional.linear(X, matA, bias)
    else:
        warnings.warn(f"error: unknown op {op_sig}", stacklevel=2)


def _process_offline_gemms(untuned_gemm_lines: list[str], gpu_id: int) -> None:
    r"""Process multiple untuned GEMMs on a single GPU."""
    _check_tuning_assertions()
    for line in untuned_gemm_lines:
        _process_single_offline_gemm(line, gpu_id)


def _check_tuning_assertions() -> None:
    r"""Helper function for multi-GPU tuning case. Need to check that TunableOp feature
    is enabled and that tuning is enabled.
    """

    if is_enabled() is False:
        warnings.warn("TunableOp was disabled. Trying to enable now.", stacklevel=2)
        enable(True)
    if is_enabled() is not True:
        raise AssertionError("is_enabled() must be True")
    if tuning_is_enabled() is not True:
        raise AssertionError("tuning_is_enabled() must be True")
    if record_untuned_is_enabled() is not False:
        raise AssertionError("record_untuned_is_enabled() must be False")


def mgpu_tune_gemm_in_file(filename_pattern: str, num_gpus: int) -> None:
    r"""Process one or more files and distribute work over one or more GPUs."""
    unique_gemm_entries = _gather_unique_untuned_gemm_from_files(filename_pattern)

    total_gpus = torch.cuda.device_count()

    if not (1 <= num_gpus <= total_gpus):
        raise AssertionError(
            f"num_gpus must be between 1 and {total_gpus}, got {num_gpus}"
        )

    mp_context = mp.get_context("spawn")

    gemm_entries_by_gpu: list[list[str]] = [[] for _ in range(num_gpus)]

    # GEMM are assigned to GPUs in a round robin manner
    for h, line in enumerate(unique_gemm_entries):
        gemm_entries_by_gpu[h % num_gpus].append(line)

    processes = []
    for h, entries in enumerate(gemm_entries_by_gpu):
        if not entries:
            continue
        # TunableOp initializes its output filename once per process, so keep
        # each spawned process bound to a single GPU.
        process = mp_context.Process(target=_process_offline_gemms, args=(entries, h))
        process.start()
        processes.append((h, process))

    failed_processes = []
    for h, process in processes:
        process.join()
        if process.exitcode != 0:
            failed_processes.append((h, process.exitcode))

    if failed_processes:
        raise RuntimeError(f"offline tuning processes failed: {failed_processes}")

    torch.cuda.synchronize()

    _gather_tunableop_results()
