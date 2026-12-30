"""
ROCm Multi-Architecture Support Utilities
Compile LLVM IR to multi-arch bundles that HIP can load automatically.
"""

import functools
import logging
import os
import re
import shlex
import subprocess

import torch
from torch._inductor import config
from torch._inductor.utils import rocm_gfx_arch
from torch._utils import IS_WINDOWS
from torch.utils.cpp_extension import _join_rocm_home, ROCM_HOME


log = logging.getLogger(__name__)


def _rocm_llvm_tool(name: str) -> str:
    # The Windows ROCm SDK keeps LLVM in lib/llvm/bin.
    if IS_WINDOWS:
        return _join_rocm_home("lib", "llvm", "bin", name + ".exe")
    return _join_rocm_home("llvm", "bin", name)


def get_rocm_compiler() -> str:
    """
    Get path to ROCm's clang compiler.
    Uses PyTorch's ROCM_HOME detection.

    Returns:
        Path to clang compiler

    Raises:
        RuntimeError: If ROCm is not found
    """
    if ROCM_HOME is None:
        raise RuntimeError(
            "ROCm installation not found. "
            "PyTorch was not built with ROCm support or ROCM_HOME is not set."
        )

    # ROCm's clang is at <ROCM_HOME>/llvm/bin/clang
    clang_path = _rocm_llvm_tool("clang")

    if not os.path.exists(clang_path):
        raise RuntimeError(
            f"ROCm clang not found at {clang_path}. ROCM_HOME is set to {ROCM_HOME}"
        )

    return clang_path


def get_rocm_bundler() -> str:
    """
    Get path to clang-offload-bundler.
    Uses PyTorch's ROCM_HOME detection.

    Returns:
        Path to bundler

    Raises:
        RuntimeError: If bundler is not found
    """
    if ROCM_HOME is None:
        raise RuntimeError(
            "ROCm installation not found. "
            "PyTorch was not built with ROCm support or ROCM_HOME is not set."
        )

    # Bundler is at <ROCM_HOME>/llvm/bin/clang-offload-bundler
    bundler_path = _rocm_llvm_tool("clang-offload-bundler")

    if not os.path.exists(bundler_path):
        raise RuntimeError(
            f"clang-offload-bundler not found at {bundler_path}. "
            f"ROCM_HOME is set to {ROCM_HOME}"
        )

    return bundler_path


def get_rocm_target_archs() -> list[str]:
    archs = config.aot_inductor.multi_arch_kernel_targets
    if archs:
        return archs

    env_archs = os.environ.get("PYTORCH_ROCM_ARCH", "").strip()
    if env_archs:
        archs = [arch.strip() for arch in env_archs.replace(";", ",").split(",")]
        archs = [arch for arch in archs if arch]
        if archs:
            # Ensure current device arch is included
            if torch.cuda.is_available():
                for dev_idx in range(torch.cuda.device_count()):
                    current_arch = torch.cuda.get_device_properties(
                        dev_idx
                    ).gcnArchName.split(":")[0]
                    if current_arch not in archs:
                        archs.append(current_arch)
            return archs

    return torch.cuda.get_arch_list()


def get_aoti_rocm_target_archs() -> list[str]:
    """Return the effective ROCm target architectures for AOTI compilation."""
    if config.aot_inductor.emit_multi_arch_kernel:
        return get_rocm_target_archs()
    arch = rocm_gfx_arch()
    return [arch] if arch else []


@functools.cache
def _rocm_clang_reads_disjoint_flag() -> bool:
    """
    Whether ROCm's clang reads alias scope domains that carry the `i1` flag for
    disjoint scopes.

    The flag became the second entry of a domain in llvm/llvm-project#218768.
    A clang from before that change rejects a domain that has the flag, and a
    clang from after it rejects a domain that does not.
    """
    llvm_ir = (
        "define void @f(ptr %p) {\n  store i8 0, ptr %p, !alias.scope !2\n  ret void\n}\n"
        '!0 = !{!"domain", i1 false}\n!1 = !{!"scope", !0}\n!2 = !{!1}\n'
    )
    cmd = [get_rocm_compiler(), "-x", "ir", "-", "-emit-llvm", "-S", "-o", os.devnull]
    result = subprocess.run(cmd, input=llvm_ir, capture_output=True, text=True)
    return result.returncode == 0


def _sanitize_llvm_ir_for_rocm(llvm_ir_path: str) -> str:
    """
    Sanitize LLVM IR to be compatible with ROCm's clang.

    Triton's LLVM (upstream) may emit attributes and metadata that ROCm's
    older clang does not yet support. Only strips attributes confirmed to
    cause parse errors — preserves all others to maintain correct codegen.

    Currently strips:
        - nocreateundeforpoison: function attribute (upstream LLVM, not in ROCm)
        - dwarfAddressSpace: debug metadata field (upstream LLVM, not in ROCm)
        - i1 false in an alias scope domain: the flag for disjoint scopes, only
          for a clang that does not read it. False is what a domain means
          without the flag.

    Returns:
        Path to sanitized .ll file, or original path if no changes needed.
    """
    with open(llvm_ir_path) as f:
        content = f.read()

    sanitized = content
    sanitized = re.sub(r"\bnocreateundeforpoison\b\s*", "", sanitized)
    sanitized = re.sub(r",\s*dwarfAddressSpace:\s*\d+", "", sanitized)
    domain = re.compile(
        r'^(!\d+ = (?:distinct )?!\{(?:!"[^"\n]*"|!\d+)), i1 false(?=, !")',
        re.MULTILINE,
    )
    if domain.search(sanitized) and not _rocm_clang_reads_disjoint_flag():
        sanitized = domain.sub(r"\1", sanitized)

    if sanitized == content:
        return llvm_ir_path

    sanitized_path = llvm_ir_path + ".sanitized.ll"
    with open(sanitized_path, "w") as f:
        f.write(sanitized)

    log.debug(
        "Sanitized LLVM IR for ROCm clang compatibility: %s -> %s",
        llvm_ir_path,
        sanitized_path,
    )
    return sanitized_path


def compile_llvm_ir_to_code_object(
    llvm_ir_path: str, output_path: str, target_arch: str
) -> bool:
    """
    Compile unbundled LLVM IR to a single-arch code object.

    Args:
        llvm_ir_path: Path to .ll file
        output_path: Where to write .hsaco file
        target_arch: Target architecture (e.g., 'gfx90a')

    Returns:
        True if successful

    Raises:
        subprocess.CalledProcessError: If clang fails
    """
    if not os.path.exists(llvm_ir_path):
        return False

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    try:
        clang = get_rocm_compiler()
    except RuntimeError:
        return False

    # Sanitize LLVM IR to remove attributes unsupported by ROCm's clang
    llvm_ir_path = _sanitize_llvm_ir_for_rocm(llvm_ir_path)

    # Using clang and not hipcc since we are not compiling source code
    # Instead we use the LLVM IR (.ll) provided by triton
    cmd = [
        clang,
        "-O3",
        "-target",
        "amdgcn-amd-amdhsa",
        f"-mcpu={target_arch}",
        llvm_ir_path,
        "-o",
        output_path,
    ]

    subprocess.run(cmd, capture_output=True, text=True, check=True)

    if not os.path.exists(output_path):
        return False

    return True


def create_multiarch_bundle(code_objects: dict, output_bundle_path: str) -> bool:
    """
    Bundle multiple architecture code objects into a single multi-arch bundle.

    Uses clang-offload-bundler to create a fat binary that HIP runtime can load.
    The runtime automatically selects the correct architecture at load time.

    Args:
        code_objects: Dict mapping architecture to code object path
        output_bundle_path: Path for output bundle

    Returns:
        True if successful
    """
    if not code_objects:
        return False

    os.makedirs(os.path.dirname(output_bundle_path), exist_ok=True)

    try:
        bundler = get_rocm_bundler()
    except RuntimeError:
        return False

    # Build targets and inputs lists for clang-offload-bundler
    targets = ["host-x86_64-unknown-linux-gnu"]

    # We include a dummy host entry to satisfy the bundler format
    inputs = [os.devnull]

    for arch, path in sorted(code_objects.items()):
        if not os.path.exists(path):
            continue
        # hipv4 = HIP version 4 code object format
        # amdgcn-amd-amdhsa = target triple for ROCm/HSA runtime
        # arch = specific GPU (gfx90a, gfx942, etc.)
        targets.append(f"hipv4-amdgcn-amd-amdhsa--{arch}")
        inputs.append(path)

    if len(inputs) == 1:  # Only host, no device code
        return False

    cmd = [
        bundler,
        "--type=o",
        # CRITICAL: HIP runtime expects 4096-byte alignment for loading bundles
        # Without this, hipModuleLoadData gives segmentation fault
        "-bundle-align=4096",  # CRITICAL: Required by HIP runtime!
        f"--targets={','.join(targets)}",
    ]

    for input_file in inputs:
        cmd.append(f"--input={input_file}")

    cmd.append(f"--output={output_bundle_path}")

    try:
        subprocess.run(cmd, capture_output=True, text=True, check=True)

        if not os.path.exists(output_bundle_path):
            return False

        return True

    except subprocess.CalledProcessError as e:
        log.debug("%s failed:\n%s", shlex.join(e.cmd), e.stderr)
        return False


def compile_multiarch_bundle_from_llvm_ir(
    llvm_ir_path: str,
    output_bundle_path: str,
    target_archs: list[str] | None = None,
    kernel_name: str | None = None,
) -> bool:
    """
    Complete workflow: LLVM IR → multiple code objects → bundle.

    This is the main entry point for multi-arch compilation.

    Args:
        llvm_ir_path: Path to .ll file
        output_bundle_path: Where to write bundle
        target_archs: Optional list of architectures
        kernel_name: Kernel name for messages (default: the .ll file's name)

    Returns:
        True if successful

    Raises:
        RuntimeError: If clang fails for every architecture; the message has
            the first failure's command and output
    """
    if target_archs is None:
        # Get architectures from environment variable or config
        target_archs = get_rocm_target_archs()

    # Step 1: Compile LLVM IR to code object for each architecture
    code_objects = {}
    clang_errors = []
    temp_dir = os.path.dirname(output_bundle_path)
    ir_name = os.path.splitext(os.path.basename(llvm_ir_path))[0]
    if kernel_name is None:
        kernel_name = ir_name

    for arch in target_archs:
        # Create temporary single-architecture code object
        # Format: ir_name_gfx90a.co, ir_name_gfx942.co, etc.
        co_path = os.path.join(temp_dir, f"{ir_name}_{arch}.co")

        # Compile with clang backend: LLVM IR → GPU machine code
        try:
            if compile_llvm_ir_to_code_object(llvm_ir_path, co_path, arch):
                code_objects[arch] = co_path
        except subprocess.CalledProcessError as e:
            # The IR verifier repeats its message for every use: keep each line once.
            stderr = "\n".join(dict.fromkeys(e.stderr.splitlines()))
            message = f"{shlex.join(e.cmd)} failed:\n{stderr}"
            log.debug("%s", message)
            clang_errors.append((e, message))

    if not code_objects:
        if clang_errors:
            error, message = clang_errors[0]
            raise RuntimeError(
                f"Kernel {kernel_name} could not be compiled for any target. {message}"
            ) from error
        return False

    # Step 2: Bundle all code objects together
    # Uses clang-offload-bundler to create fat binary
    success = create_multiarch_bundle(code_objects, output_bundle_path)

    left_out = [arch for arch in target_archs if arch not in code_objects]
    if success and left_out:
        log.debug("Kernel %s was not compiled for %s", kernel_name, ", ".join(left_out))
        torch._logging.warning_once(
            log,
            "Some Triton kernels could not be compiled for %s, so the AOTInductor "
            "package has no code for them on those GPUs. To build only for the GPUs "
            "you need, set aot_inductor.multi_arch_kernel_targets. Run with "
            "TORCH_LOGS=+torch._inductor.rocm_multiarch_utils for details.",
            ", ".join(left_out),
        )

    # Step 3: Clean up temporary single-arch code objects
    # The bundle contains all the code, so intermediates are no longer needed
    for co_path in code_objects.values():
        try:
            os.remove(co_path)
        except Exception:
            pass

    return success
